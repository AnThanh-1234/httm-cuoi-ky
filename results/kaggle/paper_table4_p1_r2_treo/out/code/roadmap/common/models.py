"""Các kiến trúc dùng cho lộ trình, cùng khung Llama (RMSNorm, RoPE, SwiGLU) như mục 3.3 của paper.

| arch          | Mỗi khối                                         | Tương ứng trong paper                     |
|---------------|--------------------------------------------------|-------------------------------------------|
| transformer   | full attention → SwiGLU                          | Transformer++                             |
| swa           | SWA → SwiGLU                                     | đối chứng không có bộ nhớ dài hạn         |
| lmm           | bộ nhớ → SwiGLU                                  | Titans (LMM), chỉ có bộ nhớ               |
| mal           | bộ nhớ → SWA → SwiGLU                            | Titans (MAL), Hình 6 (kiểu Samba)         |
| mag           | (SWA ‖ bộ nhớ) → trộn bằng cổng → SwiGLU         | Titans (MAG), Hình 5, công thức (11)–(13) |
| mac           | MemoryAsContextTransformer của titans-pytorch    | Titans (MAC), Hình 2 (thư viện ngoài)     |
| mac_lm        | MAC chuẩn Hình 2 trên cùng khung LM (RoPE/SwiGLU)| Titans (MAC), Hình 2 (đồng khung LMM/MAL) |

Loại bộ nhớ chọn bằng MemCfg.kind: "titans", "ttt_linear", "ttt_mlp". Ví dụ arch="lmm" + kind="ttt_linear" là mô hình chỉ có
bộ nhớ TTT-Linear. Persistent memory (`n_persist` token học được, mục 2.3) được nối vào đầu chuỗi và bị bỏ khỏi đầu ra; SWA
luôn nhìn thấy các token này.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn

from roadmap.common.layers import MACAttention, SWA, FullAttention, SwiGLU
from roadmap.common.memory import MemCfg, MemoryMixer, add_qkv_conv, make_neural_memory  # noqa: F401
from roadmap.common.titans_patch import disable_decay, fix_memory_params

ARCHS = ("transformer", "swa", "lmm", "mal", "mag", "mac", "mac_lm")


@dataclass
class LMCfg:
    vocab: int
    arch: str = "lmm"
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    window: int = 64              # cửa sổ SWA (paper: 2048); với MAC là segment_len (paper: 512)
    n_persist: int = 0            # persistent memory (paper: 128)
    n_longterm: int = 16          # chỉ dùng cho MAC: số token đọc từ bộ nhớ dài hạn (paper: 256)
    mem: MemCfg = field(default_factory=MemCfg)

    def to_dict(self):
        d = asdict(self)
        d["mem"] = self.mem.to_dict()
        return d

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d["mem"] = MemCfg(**d["mem"])
        return LMCfg(**d)


class Block(nn.Module):
    def __init__(self, cfg: LMCfg):
        super().__init__()
        d, a = cfg.d_model, cfg.arch
        self.arch = a
        self.n1, self.n3 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d) if a == "mal" else None  # MAL: chuẩn hoá lại giữa bộ nhớ và SWA
        self.attn = self.mem = None
        if a == "transformer":
            self.attn = FullAttention(d, cfg.n_heads)
        elif a in ("swa", "mal", "mag"):
            self.attn = SWA(d, cfg.n_heads, cfg.window)
        elif a == "mac_lm":
            self.attn = MACAttention(d, cfg.n_heads, cfg.window)
        if a in ("lmm", "mal", "mag", "mac_lm"):
            self.mem = MemoryMixer(d, cfg.mem)
        if a == "mag":  # chuẩn hoá hai nhánh bằng trọng số vector học được rồi trộn phi tuyến (mục 3.2)
            self.gy, self.gm = nn.RMSNorm(d), nn.RMSNorm(d)
            self.gate_out = nn.Linear(d, d, bias=False)
        elif a == "mac_lm":  # cổng đầu ra y ⊗ M(x) kiểu Hình 2, khởi tạo gần đồng nhất để hội tụ mượt
            self.gm = nn.RMSNorm(d)
            self.gate_out = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.gate_out.weight)
        self.ff = SwiGLU(d)

    def forward(self, x, n_prefix):
        h = self.n1(x)
        if self.arch == "mag":
            y = self.attn(h, n_prefix)
            m = self.mem(h)
            x = x + self.gate_out(self.gy(y) * torch.sigmoid(self.gm(m)))
        elif self.arch == "mac_lm":
            m = self.mem(h)
            y = self.attn(h, m, n_prefix)
            x = x + y * (1.0 + torch.tanh(self.gate_out(self.gm(m))))
        else:
            if self.mem is not None:
                x = x + self.mem(h)
                if self.n2 is not None:
                    h = self.n2(x)
            if self.attn is not None:
                x = x + self.attn(h, n_prefix)
        return x + self.ff(self.n3(x))


class LM(nn.Module):
    def __init__(self, cfg: LMCfg):
        super().__init__()
        assert cfg.arch in ARCHS and cfg.arch != "mac"
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.persist = nn.Parameter(torch.randn(cfg.n_persist, cfg.d_model) * 0.02) if cfg.n_persist else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)

    def forward(self, ids):
        x = self.emb(ids)
        P = 0
        if self.persist is not None:
            P = self.persist.shape[0]
            x = torch.cat([self.persist[None].expand(x.shape[0], -1, -1).to(x.dtype), x], 1)
        for b in self.blocks:
            x = b(x, P)
        return self.head(self.norm(x[:, P:]))


class MACLM(nn.Module):
    """Bọc MemoryAsContextTransformer (titans-pytorch) để có cùng giao diện ids → logits.

    Khác biệt so với LM: không hỗ trợ conv (titans-pytorch không có); dùng attention theo segment và positional embedding
    riêng của thư viện; đặt num_residual_streams = 1 để tắt hyper-connections (paper không có).
    """

    def __init__(self, cfg: LMCfg):
        super().__init__()
        from titans_pytorch import MemoryAsContextTransformer, MemoryMLP

        self.cfg = cfg
        m = cfg.mem
        assert m.kind == "titans", "MAC chỉ có bản Titans"
        self.net = MemoryAsContextTransformer(
            num_tokens=cfg.vocab, dim=cfg.d_model, depth=cfg.n_layers, segment_len=cfg.window,
            num_persist_mem_tokens=cfg.n_persist, num_longterm_mem_tokens=cfg.n_longterm,
            neural_memory_segment_len=m.chunk, neural_memory_batch_size=m.batch,
            neural_memory_model=MemoryMLP(cfg.d_model // m.heads, depth=m.depth, expansion_factor=m.expansion),
            neural_memory_kwargs=dict(heads=m.heads, dim_head=cfg.d_model // m.heads, momentum=m.momentum,
                                      default_step_transform_max_lr=m.inner_lr_cap, qk_rmsnorm=True,
                                      max_grad_norm=1.0, init_decay_bias=m.init_decay_bias),
            heads=cfg.n_heads, dim_head=cfg.d_model // cfg.n_heads, num_residual_streams=1,
            sliding_window_attn=True, use_flex_attn=False)
        fix_memory_params(self.net)
        if (m.conv and m.conv_mode == "qkv") or not m.decay:
            from titans_pytorch import NeuralMemory
            for mod in self.net.modules():
                if isinstance(mod, NeuralMemory):
                    if m.conv and m.conv_mode == "qkv":
                        add_qkv_conv(mod, k=4)
                    if not m.decay:
                        disable_decay(mod)

    def forward(self, ids):
        return self.net(ids)


def build_model(cfg: LMCfg) -> nn.Module:
    return MACLM(cfg) if cfg.arch == "mac" else LM(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# Các biến thể có tên dùng chung cho bước 1, 3, 3b, 4 (đều tạo từ một LMCfg gốc).
def variant_cfg(base: LMCfg, name: str) -> LMCfg:
    """Tạo cấu hình theo tên biến thể. Tên gồm phần kiến trúc và các hậu tố ablation, ví dụ:
    lmm, lmm_linear, lmm_noconv, lmm_nomom, lmm_nodecay, lmm_nopersist, lmm_d3 (L_M = 3), mal, mag, mac,
    ttt_lmm (bộ nhớ TTT-Linear), ttt_mal, tttmlp_lmm, swa, transformer.
    """
    d = base.to_dict()
    cfg = LMCfg.from_dict(d)
    parts = name.split("_")
    if parts[0] in ("ttt", "tttmlp"):
        cfg.mem.kind = "ttt_linear" if parts[0] == "ttt" else "ttt_mlp"
        parts = parts[1:]
    if len(parts) >= 2 and f"{parts[0]}_{parts[1]}" in ARCHS:
        cfg.arch = f"{parts[0]}_{parts[1]}"
        parts = parts[2:]
    else:
        cfg.arch = parts[0]
        parts = parts[1:]
    assert cfg.arch in ARCHS, name
    for p in parts:
        if p == "linear":
            cfg.mem.depth = 1
        elif p.startswith("d") and p[1:].isdigit():
            cfg.mem.depth = int(p[1:])
        elif p == "noconv":
            cfg.mem.conv = False
        elif p == "nomom":
            cfg.mem.momentum = False
        elif p == "nodecay":
            cfg.mem.decay = False
        elif p == "nopersist":
            cfg.n_persist = 0
        else:
            raise ValueError(f"hậu tố không hợp lệ '{p}' trong {name}")
    return cfg
