"""Bản vá cắt norm cứng cho titans-pytorch 0.6.0 (cùng logic với notebooks/src/sniah_model.py).

`softclamp_grad_norm(g, c)` của thư viện trả về tanh(2‖g‖/c)·c/2 + c/2, nên khi ‖g‖ → 0 kết quả vẫn là c/2: mọi chunk đều bị
ghi với độ lớn ≥ c/2 và tốc độ ghi θ mất tác dụng (xem result/mlp-kv-probe). Thư viện gọi hàm này qua tên toàn cục của module
neural_memory, nên thay tên đó là đủ, kể cả cho NeuralMemory bên trong MemoryAsContextTransformer.

Mặc định của lộ trình là cắt cứng `g·min(1, c/‖g‖)`. Đặt MODE["clip"] = "soft" để tái hiện hành vi gốc của thư viện.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import titans_pytorch.neural_memory as _tnm
from titans_pytorch import NeuralMemory

_SOFTCLAMP = _tnm.softclamp_grad_norm
MODE = {"clip": "hard"}
CALLS = {"soft": 0, "hard": 0}  # bằng chứng trong output rằng bản vá thật sự được gọi


def _grad_clip(t, max_value):
    if MODE["clip"] == "soft":
        CALLS["soft"] += 1
        return _SOFTCLAMP(t, max_value)
    CALLS["hard"] += 1
    if t.numel() == 0:
        return t
    n = t.flatten(1).norm(dim=-1).clamp_min(1e-12)
    return t * (max_value / n).clamp(max=1.0).view(-1, *[1] * (t.dim() - 1))


_tnm.softclamp_grad_norm = _grad_clip


class DecayCap(nn.Module):
    """Giới hạn trên của hệ số quên: sigmoid(out) ≤ cap. cap = 0 nghĩa là bỏ weight decay (ablation "w/o weight decay")."""

    def __init__(self, cap):
        super().__init__()
        self.cap = float(cap)

    def forward(self, x):
        # tính ở float32: trong fp16, 1 - 1e-7 làm tròn thành 1 và logit thành +inf
        y = torch.logit((self.cap * torch.sigmoid(x.float())).clamp(1e-7, 1 - 1e-7))
        return y.to(x.dtype)


def fix_memory_params(module: nn.Module) -> None:
    """Tham số bộ nhớ của NeuralMemory được tạo bằng repeat theo head (stride 0); clone lại để optimizer ghi được."""
    for m in module.modules():
        if isinstance(m, NeuralMemory):
            for i, p in enumerate(m.memory_model_parameters):
                m.memory_model_parameters[i] = nn.Parameter(p.detach().clone().contiguous())


def disable_decay(mem: NeuralMemory) -> None:
    mem.to_decay_factor.append(DecayCap(0.0))
