"""Các lớp cơ bản: RoPE, sliding window attention (có tiền tố persistent memory), full attention, SwiGLU, conv nhân quả.

SWA giữ nguyên cách tính theo khối của notebooks/src/sniah_model.py (mỗi khối W token nhìn chính nó và khối trước, mask để mỗi
token chỉ thấy W token gần nhất), thêm tuỳ chọn `n_prefix`: các token persistent ở đầu chuỗi luôn được mọi query nhìn thấy,
giống "SW-Attn với tiền tố" ở mục 3.2 (Hình 4b) của paper.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope(x, base=10000.0):
    T, d = x.shape[-2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = torch.arange(T, device=x.device).float()[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class SWA(nn.Module):
    def __init__(self, d, heads, window):
        super().__init__()
        self.h, self.w = heads, window
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, n_prefix: int = 0):
        B, T, D = x.shape
        W, H, P = self.w, self.h, n_prefix
        q, k, v = self.qkv(x).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        if P:
            pq, pk, pv = q[:, :, :P], k[:, :, :P], v[:, :, :P]
            q, k, v = q[:, :, P:], k[:, :, P:], v[:, :, P:]
        Tm = T - P
        pad = (-Tm) % W
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        n = (Tm + pad) // W
        q, k, v = (t.reshape(B, H, n, W, -1) for t in (q, k, v))
        shift = lambda t: torch.cat([torch.zeros_like(t[:, :, :1]), t[:, :, :-1]], 2)  # noqa: E731
        kk, vv = torch.cat([shift(k), k], 3), torch.cat([shift(v), v], 3)
        i = torch.arange(W, device=x.device)[:, None]
        j = torch.arange(2 * W, device=x.device)[None]
        rel = (j - W) - i
        m = (rel <= 0) & (rel > -W)
        mask = m.expand(n, W, 2 * W).clone()
        mask[0] &= (j >= W)
        if P:
            kk = torch.cat([pk[:, :, None].expand(B, H, n, P, pk.shape[-1]), kk], 3)
            vv = torch.cat([pv[:, :, None].expand(B, H, n, P, pv.shape[-1]), vv], 3)
            mask = torch.cat([torch.ones(n, W, P, dtype=torch.bool, device=x.device), mask], -1)
        y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask[None, None])
        y = y.reshape(B, H, n * W, -1)[:, :, :Tm]
        if P:
            yp = F.scaled_dot_product_attention(pq, pk, pv, is_causal=True)
            y = torch.cat([yp, y], 2)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class MACAttention(nn.Module):
    """Attention theo ngữ cảnh bộ nhớ (Titans MAC, Hình 2 paper) dùng cùng khung RoPE/SDPA của LM.

    Mỗi token trong khối độ dài W nhìn thấy:
      1. Toàn bộ P token persistent ở đầu chuỗi;
      2. Các token truy xuất từ bộ nhớ dài hạn `m` trong cùng khối với mặt nạ nhân quả `jm <= i`
         (bảo toàn tuyệt đối tính nhân quả vì `m = mem(h)` đã nhân quả);
      3. Cửa sổ trượt nhân quả W token gần nhất của chuỗi đầu vào `x` (tránh đứt ngữ cảnh ở ranh giới khối).
    """

    def __init__(self, d, heads, window):
        super().__init__()
        self.h, self.w = heads, window
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.m_norm = nn.RMSNorm(d)
        self.m_kv = nn.Linear(d, 2 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, m, n_prefix: int = 0):
        B, T, D = x.shape
        W, H, P = self.w, self.h, n_prefix
        dh = D // H
        q, k, v = self.qkv(x).view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)
        mk, mv = self.m_kv(self.m_norm(m)).view(B, T, 2, H, dh).permute(2, 0, 3, 1, 4)
        q, k, mk = rope(q), rope(k), rope(mk)
        if P:
            pq, pk, pv = q[:, :, :P], k[:, :, :P], v[:, :, :P]
            q, k, v = q[:, :, P:], k[:, :, P:], v[:, :, P:]
            mk, mv = mk[:, :, P:], mv[:, :, P:]
        Tm = T - P
        pad = (-Tm) % W
        if pad:
            q, k, v, mk, mv = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v, mk, mv))
        n = (Tm + pad) // W
        q, k, v, mk, mv = (t.reshape(B, H, n, W, dh) for t in (q, k, v, mk, mv))
        shift = lambda t: torch.cat([torch.zeros_like(t[:, :, :1]), t[:, :, :-1]], 2)  # noqa: E731
        kk_x, vv_x = torch.cat([shift(k), k], 3), torch.cat([shift(v), v], 3)
        i = torch.arange(W, device=x.device)[:, None]
        j = torch.arange(2 * W, device=x.device)[None]
        rel = (j - W) - i
        mask_x = ((rel <= 0) & (rel > -W)).expand(n, W, 2 * W).clone()
        mask_x[0] &= (j >= W)
        jm = torch.arange(W, device=x.device)[None]
        mask_m = (jm <= i).expand(n, W, W)
        kk = torch.cat([mk, kk_x], 3)
        vv = torch.cat([mv, vv_x], 3)
        mask = torch.cat([mask_m, mask_x], -1)
        if P:
            kk = torch.cat([pk[:, :, None].expand(B, H, n, P, dh), kk], 3)
            vv = torch.cat([pv[:, :, None].expand(B, H, n, P, dh), vv], 3)
            mask = torch.cat([torch.ones(n, W, P, dtype=torch.bool, device=x.device), mask], -1)
        y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask[None, None])
        y = y.reshape(B, H, n * W, dh)[:, :, :Tm]
        if P:
            yp = F.scaled_dot_product_attention(pq, pk, pv, is_causal=True)
            y = torch.cat([yp, y], 2)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class FullAttention(nn.Module):
    """Attention nhân quả đầy đủ (Transformer). Không có mask tường minh nên PyTorch dùng được kernel FlashAttention trên GPU."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, n_prefix: int = 0):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    """MLP của khung Llama mà paper dùng (mục 3.3)."""

    def __init__(self, d, mult=4):
        super().__init__()
        h = int(2 * mult * d / 3)
        h = (h + 7) // 8 * 8
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


class CausalDepthwiseConv(nn.Module):
    """Conv1D nhân quả theo từng kênh, kích thước 4 (mục 3.3 của paper dùng sau phép chiếu q, k, v)."""

    def __init__(self, d, k=4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, groups=d, bias=True)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, 0, -1] = 1.0  # khởi tạo như phép đồng nhất
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):  # hỗ trợ cả (B, T, d) lẫn (B, H, T, d_h), an toàn khi chunk rỗng T = 0
        if x.ndim == 4:
            if x.shape[2] == 0:
                return x
            B, H, T, dh = x.shape
            y = x.permute(0, 1, 3, 2).reshape(B, H * dh, T)
            y = self.conv(F.pad(y, (self.k - 1, 0)))
            return y.reshape(B, H, dh, T).permute(0, 1, 3, 2)
        if x.shape[1] == 0:
            return x
        y = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return self.conv(y).transpose(1, 2)
