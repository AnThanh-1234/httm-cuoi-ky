"""Bộ nhớ dài hạn dùng chung: Titans (FastNeuralMemory, roadmap/common/fast_memory.py) hoặc TTT (TTTMem của
web/reference/ttt_core.py). Mọi lớp bộ nhớ có cùng giao diện `forward(x: (B, T, d)) -> (B, T, d)`.

Bộ nhớ Titans là bản song song theo chunk của mục 3.2 (paper): MLP L_M lớp, expansion 4, chunk 16, conv kích thước 4 đặt sau
phép chiếu q, k, v (mục 3.3). Cả 3 thí nghiệm dùng bản này (`--mem_impl fast`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch.nn as nn

from roadmap.common import env  # noqa: F401  (đường dẫn tới ttt_core)
from roadmap.common.fast_memory import FastNeuralMemory
from roadmap.common.layers import CausalDepthwiseConv
from ttt_core import TTTMem


@dataclass
class MemCfg:
    kind: str = "titans"          # titans | ttt_linear | ttt_mlp
    heads: int = 4
    depth: int = 2                # L_M (số lớp MLP của bộ nhớ); 1 = bộ nhớ tuyến tính
    expansion: float = 4.0
    chunk: int = 16               # chunk tính θ, η, α (Titans) và kích thước lô (TTT)
    batch: int = 16               # số token mỗi lần cập nhật trọng số bộ nhớ (bản fast dùng batch = chunk như paper)
    momentum: bool = True
    decay: bool = True
    conv: bool = False
    conv_mode: str = "pre"        # Titans luôn đặt conv sau chiếu q, k, v; TTT: conv trước bộ nhớ
    inner_lr_cap: float = 0.1     # θ_t = cap·sigmoid(·)
    init_decay_bias: float = -5.0 # α_t ban đầu ≈ 0,0067
    w_cap: float = 0.0            # chặn norm trọng số bộ nhớ ở w_cap lần lúc khởi tạo (0: tắt)
    state_grad_clip: float = 0.0  # chặn norm grad của trạng thái bộ nhớ ở mỗi ranh giới chunk (0: tắt)
    token_read: bool = True       # token đọc bằng M_t cộng dồn trong chunk (paper mục 3.2; mặc định từ 13/12).
                                  # False: đọc bằng trọng số đầu chunk như titans-pytorch (các kết quả trước 13/12)
    impl: str = "fast"            # chỉ còn "fast" (FastNeuralMemory); giữ trường để đọc checkpoint/JSON cũ

    def to_dict(self):
        return asdict(self)


class MemoryMixer(nn.Module):
    def __init__(self, d: int, cfg: MemCfg):
        super().__init__()
        self.cfg = cfg
        self.conv = CausalDepthwiseConv(d) if cfg.conv and cfg.kind != "titans" else None
        if cfg.kind == "titans":  # conv luôn đặt sau phép chiếu q, k, v (mục 3.3); batch = chunk như paper
            self.mem = FastNeuralMemory(d, cfg.heads, depth=cfg.depth, expansion=cfg.expansion, chunk=cfg.chunk,
                                        momentum=cfg.momentum, decay=cfg.decay, conv=cfg.conv,
                                        lr_cap=cfg.inner_lr_cap, init_decay_bias=cfg.init_decay_bias,
                                        w_cap=cfg.w_cap, state_grad_clip=cfg.state_grad_clip,
                                        token_read=cfg.token_read)
        elif cfg.kind in ("ttt_linear", "ttt_mlp"):
            self.mem = TTTMem(d, cfg.heads, d // cfg.heads, block=cfg.chunk, kind=cfg.kind.split("_")[1])
        else:
            raise ValueError(f"không biết loại bộ nhớ {cfg.kind}")

    def forward(self, x):
        if self.conv is not None:
            x = self.conv(x)
        if isinstance(self.mem, FastNeuralMemory):
            return self.mem(x)
        r, _, _ = self.mem(x)
        return r
