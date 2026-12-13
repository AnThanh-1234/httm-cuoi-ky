"""Đối chứng Bảng 1. CUDA dùng các phép quét theo chunk của fla-core.

Chỉ bản tham chiếu CPU cho kiểm thử chuỗi ngắn mới lặp theo token. Cả hai
đường dùng cùng trọng số và khởi tạo trạng thái 0 cho từng chuỗi độc lập.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _decay_params(heads: int):
    # softplus(dt_bias) ban đầu phân bố đều theo log trong [0.001, 0.1].
    dt = torch.empty(heads).uniform_(math.log(0.001), math.log(0.1)).exp()
    bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
    log_a = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
    log_a._no_weight_decay = bias._no_weight_decay = True
    return log_a, bias


def _conv_silu(conv: nn.Conv1d, x):
    if x.is_cuda:
        from fla.modules.causal_conv1d import causal_conv1d

        return causal_conv1d(x.contiguous(), conv.weight.squeeze(1), conv.bias, activation="silu",
                             backend="triton")[0]
    return F.silu(conv(x.transpose(1, 2))[..., :x.size(1)].transpose(1, 2))


def _reference_scan(q, k, v, g=None, beta=None):
    """q,k,v có dạng (B,T,H,D). g là log hệ số quên, beta là tốc độ ghi Delta."""
    batch, length, heads, dim = q.shape
    state = q.new_zeros(batch, heads, dim, v.size(-1))
    if beta is not None:
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(dim)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    out = []
    for i in range(length):
        if g is not None:
            state = state * g[:, i, :, None, None].exp()
        key, value = k[:, i, :, :, None], v[:, i]
        if beta is not None:
            value = beta[:, i, :, None] * (value - (state * key).sum(-2))
        state = state + key * value.unsqueeze(-2)
        out.append((state * q[:, i, :, :, None]).sum(-2))
    return torch.stack(out, dim=1)


def mamba2_scan_kernel():
    """Chọn phép quét SSD trước forward để autograd dùng đúng kernel backward."""
    from fla.ops.simple_gla import chunk_simple_gla, fused_chunk_simple_gla
    from fla.utils import IS_NVIDIA_HOPPER, TRITON_ABOVE_3_4_0, TRITON_ABOVE_3_7_1

    # FLA #640: chunk_bwd_dqkwg có thể tính sai gradient khi g khác None.
    # fused_chunk có kernel backward riêng, giữ nguyên hệ số quên và scale.
    if IS_NVIDIA_HOPPER and TRITON_ABOVE_3_4_0 and not TRITON_ABOVE_3_7_1:
        return fused_chunk_simple_gla
    return chunk_simple_gla


def _scan(q, k, v, g=None, beta=None):
    if not q.is_cuda:
        return _reference_scan(q, k, v, g, beta)
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Các kernel FLA trên GPU cần --amp bf16 (hoặc fp16).")
    if beta is None:
        kernel = mamba2_scan_kernel()
        return kernel(q, k, v, g=g, scale=1.0)[0]
    if g is None:
        from fla.ops.delta_rule import chunk_delta_rule

        return chunk_delta_rule(q, k, v, beta=beta, use_qk_l2norm_in_kernel=True)[0]
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0]


class Mamba2Mixer(nn.Module):
    """Mamba-2 SSD, expand=2, một nhóm B,C, skip D theo head, gate trước RMSNorm."""

    def __init__(self, d: int, heads: int, state_size: int = 64):
        super().__init__()
        self.heads, self.inner, self.state_size = heads, 2 * d, state_size
        channels = self.inner + 2 * state_size
        self.in_proj = nn.Linear(d, self.inner + channels + heads, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, 4, padding=3, groups=channels)
        self.A_log, self.dt_bias = _decay_params(heads)
        self.D = nn.Parameter(torch.ones(heads))
        self.D._no_weight_decay = True
        self.norm = nn.RMSNorm(self.inner, eps=1e-5)
        self.out_proj = nn.Linear(self.inner, d, bias=False)

    def forward(self, h):
        z, xbc, dt = self.in_proj(h).split([self.inner, self.conv1d.in_channels, self.heads], -1)
        x, b, c = _conv_silu(self.conv1d, xbc).split([self.inner, self.state_size, self.state_size], -1)
        x = x.unflatten(-1, (self.heads, -1))
        dt = F.softplus(dt.float() + self.dt_bias)
        g = -self.A_log.float().exp() * dt
        # SSD: S_t = exp(A·dt_t) S_{t-1} + B_t (dt_t·x_t)^T, y_t = C_t^T S_t + D·x_t.
        # Dùng phép quét vô hướng của FLA với q=C, k=B và hệ số bằng 1.
        q, k = (t.unsqueeze(2).expand(-1, -1, self.heads, -1).contiguous() for t in (c, b))
        y = _scan(q, k, (x * dt.unsqueeze(-1)).to(x.dtype), g=g)
        y = y + self.D[:, None] * x
        return self.out_proj(self.norm(y.flatten(-2) * F.silu(z)))


class DeltaMixer(nn.Module):
    """DeltaNet và Gated DeltaNet với conv nhân quả trên QKV và chuẩn hóa L2 cho Q,K."""

    def __init__(self, d: int, heads: int, gated: bool):
        super().__init__()
        self.heads, self.d, self.gated = heads, d, gated
        self.v_dim = 2 * d if gated else d
        channels = 2 * d + self.v_dim
        self.qkv = nn.Linear(d, channels, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, 4, padding=3, groups=channels, bias=False)
        self.b_proj = nn.Linear(d, heads, bias=False)
        if gated:
            self.a_proj = nn.Linear(d, heads, bias=False)
            self.A_log, self.dt_bias = _decay_params(heads)
            self.g_proj = nn.Linear(d, self.v_dim, bias=False)
        self.norm = nn.RMSNorm(self.v_dim // heads, eps=1e-5)
        self.out_proj = nn.Linear(self.v_dim, d, bias=False)

    def forward(self, h):
        qkv = _conv_silu(self.conv1d, self.qkv(h))
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in qkv.split([self.d, self.d, self.v_dim], -1))
        beta = self.b_proj(h).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(h).float() + self.dt_bias) if self.gated else None
        y = self.norm(_scan(q, k, v, g=g, beta=beta)).flatten(-2)
        if self.gated:
            y = y * F.silu(self.g_proj(h))
        return self.out_proj(y)
