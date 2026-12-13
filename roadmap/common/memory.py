"""Bộ nhớ dài hạn dùng chung: Titans (NeuralMemory của titans-pytorch) hoặc TTT (TTTMem của web/reference/ttt_core.py).

Mọi lớp bộ nhớ có cùng giao diện `forward(x: (B, T, d)) -> (B, T, d)`.

Ghi chú về độ sát với paper (mục 3.3, Phụ lục E.1):
- Bộ nhớ MLP L_M lớp, expansion 4, GELU, có residual và LayerNorm: titans-pytorch làm đúng như vậy (MemoryMLP + ResidualNorm
  mặc định, `mem_model_norm_add_residual=True`).
- Chunk 16 và cập nhật trọng số mỗi 16 token (`batch=16`) như paper. A2 phải dùng 32 vì giới hạn bộ nhớ của T4.
- Conv1D kích thước 4: paper đặt SAU phép chiếu q, k, v. titans-pytorch không có chỗ chèn conv sau phép chiếu, nên ở đây conv
  được đặt TRƯỚC bộ nhớ (lên đầu vào chung của q, k, v). Đây là phép xấp xỉ; ghi rõ khi báo cáo ablation "w/o conv".
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch.nn as nn

from roadmap.common import env  # noqa: F401  (đường dẫn ttt_core và bản vá cắt norm cứng)
from roadmap.common.fast_memory import FastNeuralMemory
from roadmap.common.layers import CausalDepthwiseConv
from roadmap.common.titans_patch import disable_decay, fix_memory_params
from titans_pytorch import NeuralMemory
from ttt_core import TTTMem


@dataclass
class MemCfg:
    kind: str = "titans"          # titans | ttt_linear | ttt_mlp
    heads: int = 4
    depth: int = 2                # L_M (số lớp MLP của bộ nhớ); 1 = bộ nhớ tuyến tính
    expansion: float = 4.0
    chunk: int = 16               # chunk tính θ, η, α (Titans) và kích thước lô (TTT)
    batch: int = 16               # số token mỗi lần cập nhật trọng số bộ nhớ (Titans)
    momentum: bool = True
    decay: bool = True
    conv: bool = False
    conv_mode: str = "pre"        # "pre" (trước bộ nhớ, tương thích cũ) | "qkv" (sau chiếu q, k, v như mục 3.3 paper)
    inner_lr_cap: float = 0.1     # θ_t = cap·sigmoid(·)
    init_decay_bias: float = -5.0 # α_t ban đầu ≈ 0,0067
    w_cap: float = 0.0            # chỉ impl fast: chặn norm trọng số bộ nhớ ở w_cap lần lúc khởi tạo (0: tắt)
    state_grad_clip: float = 0.0  # chỉ impl fast: chặn norm grad của trạng thái bộ nhớ ở mỗi ranh giới chunk (0: tắt)
    token_read: bool = True       # chỉ impl fast: token đọc bằng M_t cộng dồn trong chunk (paper mục 3.2; mặc định từ 13/12).
                                  # False: đọc bằng trọng số đầu chunk như titans-pytorch (các kết quả trước 13/12)
    impl: str = "lib"             # lib: NeuralMemory của titans-pytorch | fast: FastNeuralMemory (song song theo chunk)

    def to_dict(self):
        return asdict(self)


def add_qkv_conv(mem: NeuralMemory, k: int = 4) -> None:
    """Chèn CausalDepthwiseConv sau mỗi phép chiếu to_queries, to_keys, to_values (đúng mục 3.3 của paper)."""
    for attr in ("to_queries", "to_keys", "to_values"):
        proj = getattr(mem, attr, None)
        if proj is None:
            continue
        lin = next((m for m in proj.modules() if isinstance(m, nn.Linear)), None)
        if lin is not None:
            setattr(mem, attr, nn.Sequential(proj, CausalDepthwiseConv(lin.out_features, k=k)))


def make_neural_memory(d: int, cfg: MemCfg, **extra) -> NeuralMemory:
    mem = NeuralMemory(dim=d, chunk_size=cfg.chunk, batch_size=cfg.batch, heads=cfg.heads, dim_head=d // cfg.heads,
                       momentum=cfg.momentum, default_step_transform_max_lr=cfg.inner_lr_cap,
                       default_model_kwargs=dict(depth=cfg.depth, expansion_factor=cfg.expansion),
                       qk_rmsnorm=True, max_grad_norm=1.0, init_decay_bias=cfg.init_decay_bias, **extra)
    fix_memory_params(mem)
    if cfg.conv and cfg.conv_mode == "qkv":
        add_qkv_conv(mem, k=4)
    if not cfg.decay:
        disable_decay(mem)
    return mem


class MemoryMixer(nn.Module):
    def __init__(self, d: int, cfg: MemCfg):
        super().__init__()
        self.cfg = cfg
        fast = cfg.kind == "titans" and cfg.impl == "fast"
        use_pre_conv = cfg.conv and not fast and (cfg.kind != "titans" or cfg.conv_mode != "qkv")
        self.conv = CausalDepthwiseConv(d) if use_pre_conv else None
        if fast:  # conv luôn đặt sau phép chiếu q, k, v (mục 3.3); batch = chunk như paper
            self.mem = FastNeuralMemory(d, cfg.heads, depth=cfg.depth, expansion=cfg.expansion, chunk=cfg.chunk,
                                        momentum=cfg.momentum, decay=cfg.decay, conv=cfg.conv,
                                        lr_cap=cfg.inner_lr_cap, init_decay_bias=cfg.init_decay_bias,
                                        w_cap=cfg.w_cap, state_grad_clip=cfg.state_grad_clip,
                                        token_read=cfg.token_read)
        elif cfg.kind == "titans":
            self.mem = make_neural_memory(d, cfg)
        elif cfg.kind in ("ttt_linear", "ttt_mlp"):
            self.mem = TTTMem(d, cfg.heads, d // cfg.heads, block=cfg.chunk, kind=cfg.kind.split("_")[1])
        else:
            raise ValueError(f"không biết loại bộ nhớ {cfg.kind}")

    def forward(self, x):
        if self.conv is not None:
            x = self.conv(x)
        if isinstance(self.mem, FastNeuralMemory):
            r = self.mem(x)
        elif self.cfg.kind == "titans":
            r, _ = self.mem(x)
        else:
            r, _, _ = self.mem(x)
        return r
