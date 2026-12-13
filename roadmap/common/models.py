"""Các kiến trúc dùng cho lộ trình, cùng khung Llama (RMSNorm, RoPE, SwiGLU) như mục 3.3 của paper.

| arch          | Mỗi khối                                         | Tương ứng trong paper                     |
|---------------|--------------------------------------------------|-------------------------------------------|
| transformer   | full attention → SwiGLU                          | Transformer++                             |
| swa           | SWA → SwiGLU                                     | đối chứng không có bộ nhớ dài hạn         |
| lmm           | bộ nhớ → SwiGLU                                  | Titans (LMM), chỉ có bộ nhớ               |
| mal           | bộ nhớ → SWA → SwiGLU                            | Titans (MAL), Hình 6 (kiểu Samba)         |
| mag           | (SWA ‖ bộ nhớ) → trộn bằng cổng → SwiGLU         | Titans (MAG), Hình 5, công thức (11)–(13) |
| mac_lm        | MAC đúng pt. 21–25 (tuần tự theo segment, ghi y_t)| Titans (MAC), Hình 2 (đồng khung LMM/MAL) |

Loại bộ nhớ chọn bằng MemCfg.kind: "titans", "ttt_linear", "ttt_mlp". Ví dụ arch="lmm" + kind="ttt_linear" là mô hình chỉ có
bộ nhớ TTT-Linear. Persistent memory (`n_persist` token học được, mục 2.3) được nối vào đầu chuỗi và bị bỏ khỏi đầu ra; SWA
luôn nhìn thấy các token này.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from roadmap.common.fast_memory import FastNeuralMemory
from roadmap.common.layers import MACAttention, SWA, FullAttention, SwiGLU
from roadmap.common.memory import MemCfg, MemoryMixer

ARCHS = ("transformer", "swa", "lmm", "mal", "mag", "mac_lm")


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
        # checkpoint trước 13/12 không có token_read: khi đó bộ nhớ đọc bằng trọng số đầu chunk
        d["mem"] = MemCfg(**{"token_read": False, **d["mem"]})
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
            if a == "mac_lm":
                assert isinstance(self.mem.mem, FastNeuralMemory), "mac_lm cần bộ nhớ fast (đọc/ghi theo segment)"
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
            x = x + self.mac(h, n_prefix)
        else:
            if self.mem is not None:
                x = x + self.mem(h)
                if self.n2 is not None:
                    h = self.n2(x)
            if self.attn is not None:
                x = x + self.attn(h, n_prefix)
        return x + self.ff(self.n3(x))


    def mac(self, h, P):
        """Titans MAC đúng phương trình 21–25 của paper, tuần tự theo segment độ dài W (trong mỗi segment bộ nhớ vẫn song
        song theo chunk):
            h_t = M*_{t-1}(q_t)                         đọc bằng trạng thái sau segment trước, không cập nhật
            y_t = Attn([persistent ‖ h_t ‖ S(t)])       (MACAttention.segment)
            M_t = M_{t-1}(y_t)                          ghi đầu ra attention vào bộ nhớ
            o_t = y_t ⊗ M*(y_t)                         cổng đầu ra; M*(y_t) truy xuất theo chunk trong lúc ghi (nhân quả)
        Cổng dùng dạng y·(1 + tanh(W·norm(m))) khởi tạo W = 0 (ban đầu là đồng nhất) để hội tụ ổn định."""
        mem, att = self.mem.mem, self.attn
        B, T, _ = h.shape
        W = att.w
        q, k, v = att.project(h)
        hx = h[:, P:]
        qm = mem.query(hx)
        state = mem.init_state(B, qm.dtype)
        outs = [att.prefix(q, k, v, P)] if P else []
        for s in range(0, T - P, W):
            r = mem.read(qm[:, :, s:s + W], state, h.dtype)
            y = att.segment(q, k, v, P, s, r)
            m, state = mem.write(y, state)
            outs.append(y * (1.0 + torch.tanh(self.gate_out(self.gm(m)))))
        return torch.cat(outs, 1)


class LM(nn.Module):
    def __init__(self, cfg: LMCfg):
        super().__init__()
        assert cfg.arch in ARCHS, cfg.arch
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.persist = nn.Parameter(torch.randn(cfg.n_persist, cfg.d_model) * 0.02) if cfg.n_persist else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        self.block_ckpt = False       # bật bằng set_memory_saving(): checkpoint cả block, không lưu activation từng lớp

    def forward(self, ids, return_hidden: bool = False):
        x = self.emb(ids)
        P = 0
        if self.persist is not None:
            P = self.persist.shape[0]
            x = torch.cat([self.persist[None].expand(x.shape[0], -1, -1).to(x.dtype), x], 1)
        ckpt = self.block_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            x = checkpoint(b, x, P, use_reentrant=False) if ckpt else b(x, P)
        h = self.norm(x[:, P:])
        return h if return_hidden else self.head(h)


def set_memory_saving(model: nn.Module, on: bool = True):
    """Chế độ tiết kiệm bộ nhớ khi train (để tăng micro-batch: phần đệ quy theo chunk của bộ nhớ tốn thời gian gần như cố
    định mỗi bước, nên nhiều chuỗi hơn mỗi bước ≈ nhiều tok/s hơn). Checkpoint từng block; tắt checkpoint bên trong
    FastNeuralMemory để tổng số lần tính lại forward của bộ nhớ không đổi (2 lần); loss tính theo đoạn (lm_loss)."""
    if isinstance(model, LM):
        model.block_ckpt = on
        for mod in model.modules():
            if isinstance(mod, FastNeuralMemory):
                mod.use_checkpoint = not on
    return model


def lm_loss(model: nn.Module, ids: torch.Tensor, chunk_tokens: int = 8192):
    """Loss dự đoán token kế tiếp (trung bình trên mọi token). Nếu mô hình ở chế độ tiết kiệm bộ nhớ, tính head + cross-entropy
    theo từng đoạn chunk_tokens token có checkpoint: không giữ cả tensor logits (B, T, 32000) float32 (vài chục GB)."""
    tgt = ids[:, 1:]
    if not (isinstance(model, LM) and model.block_ckpt):
        logits = model(ids[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
    h = model(ids[:, :-1], return_hidden=True)
    h, tgt = h.reshape(-1, h.shape[-1]), tgt.reshape(-1)

    def part(hc, tc):
        return F.cross_entropy(model.head(hc).float(), tc, reduction="sum")

    grad = torch.is_grad_enabled()
    total = sum(checkpoint(part, h[i:i + chunk_tokens], tgt[i:i + chunk_tokens], use_reentrant=False) if grad
                else part(h[i:i + chunk_tokens], tgt[i:i + chunk_tokens]) for i in range(0, h.shape[0], chunk_tokens))
    return total / tgt.numel()


def build_model(cfg: LMCfg) -> nn.Module:
    return LM(cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# Các biến thể có tên dùng chung cho bước 1, 3, 3b, 4 (đều tạo từ một LMCfg gốc).
def variant_cfg(base: LMCfg, name: str) -> LMCfg:
    """Tạo cấu hình theo tên biến thể. Tên gồm phần kiến trúc và các hậu tố ablation, ví dụ:
    lmm, lmm_linear, lmm_noconv, lmm_nomom, lmm_nodecay, lmm_nopersist, lmm_d3 (L_M = 3), mal, mag, mac_lm,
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
