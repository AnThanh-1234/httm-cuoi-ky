"""Bộ nhớ dài hạn Titans (LMM) cài lại theo dạng song song theo chunk của paper (mục 3.2, Hình 1), nhanh và ít bộ nhớ hơn
NeuralMemory của titans-pytorch.

Công thức (paper, phương trình 13–14), với chunk b token và gradient lấy tại trọng số đầu chunk M_{t'}:
    ℓ(M; x_t) = ‖M(k_t) − v_t‖²
    S_t = η_t·S_{t−1} − θ_t·∇ℓ(M_{t'}; x_t)          (surprise có momentum)
    M_t = (1 − α_t)·M_{t−1} + S_t                    (quên có cổng)
    y_t = M_{t'}(q_t)                                (truy xuất, không cập nhật; dùng trạng thái đầu chunk nên nhân quả)
Vì θ, η, α chỉ phụ thuộc x, hệ số của mọi token trong mọi chunk tính song song một lần (tích luỹ trong log). Gradient của bộ
nhớ MLP là tổng các tích ngoài δ_i·h_iᵀ nên tổng có trọng số của cả chunk là một phép nhân ma trận; không tạo gradient riêng
của từng token. Chỉ phần nối các chunk là tuần tự (T/b bước), giống paper.

Chi tiết theo paper / titans-pytorch:
- q, k, v: chiếu tuyến tính, Conv1D nhân quả kích thước 4 sau phép chiếu, SiLU, chuẩn hoá L2 cho q và k (mục 4.1).
- Bộ nhớ: MLP L_M lớp (L_M = 1 là tuyến tính), GELU, expansion 4, trọng số khởi đầu là tham số học được, riêng mỗi head.
- θ_t = cap·sigmoid(·), η_t = sigmoid(·), α_t = sigmoid(· + bias) với bias −5 (α ban đầu ≈ 0,0067).
- Cắt norm cứng gradient từng token (‖∇ℓ‖_F ≤ max_grad_norm), cùng ý với bản vá của roadmap (clip_calls.soft = 0). Norm
  Frobenius của tích ngoài là ‖δ‖·‖h‖ nên cắt không tốn thêm.
- Tắt momentum: S_t = −θ_t∇ℓ. Tắt decay: α_t = 0.
- Phần đệ quy chạy bằng float32 (tắt autocast), các phần còn lại theo autocast của mô hình.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from roadmap.common.layers import CausalDepthwiseConv

_SQRT_2PI = math.sqrt(2 * math.pi)


def gelu_grad(z):
    return 0.5 * (1 + torch.erf(z / math.sqrt(2))) + z * torch.exp(-0.5 * z * z) / _SQRT_2PI


def chunk_coeffs(theta, eta, beta, momentum: bool):
    """Hệ số đóng của đệ quy trong mỗi chunk. Đầu vào (..., b). Trả về
    A (...,): hệ số của M_0 trong M_b;  a0 (...,): hệ số của S_0 trong M_b;  wM (..., b): trọng số của θ_i·g_i trong M_b
    (đã nhân θ);  eS (...,), wS (..., b): tương tự cho S_b."""
    lb = torch.log(beta.clamp_min(1e-30))
    Cb = lb.cumsum(-1)
    A = Cb[..., -1].exp()
    F_ = (Cb[..., -1:] - Cb).exp()                                     # ∏_{j=s+1}^{b} β_j
    if not momentum:
        z = torch.zeros_like(A)
        return A, z, theta * F_, z, torch.zeros_like(theta)
    le = torch.log(eta.clamp_min(1e-30))
    Ce = le.cumsum(-1)
    b = theta.shape[-1]
    tril = torch.ones(b, b, dtype=torch.bool, device=theta.device).tril()
    E = (Ce[..., :, None] - Ce[..., None, :]).masked_fill(~tril, float("-inf")).exp()   # E[s, i] = ∏_{j=i+1}^{s} η_j
    wM = theta * torch.einsum("...s,...si->...i", F_, E)
    a0 = (F_ * Ce.exp()).sum(-1)
    eS = Ce[..., -1].exp()
    wS = theta * (Ce[..., -1:] - Ce).exp()
    return A, a0, wM, eS, wS


def mlp_forward(Ws, x):
    """x (B,H,n,in); Ws[l] (B,H,out,in) hoặc (H,out,in). Trả về đầu ra, danh sách đầu vào từng lớp và tiền kích hoạt."""
    hs, zs = [], []
    h = x
    for l, W in enumerate(Ws):
        hs.append(h)
        z = h @ W.transpose(-1, -2)
        zs.append(z)
        h = F.gelu(z) if l < len(Ws) - 1 else z
    return h, hs, zs


class FastNeuralMemory(nn.Module):
    def __init__(self, d: int, heads: int, depth: int = 2, expansion: float = 4.0, chunk: int = 16,
                 momentum: bool = True, decay: bool = True, conv: bool = True, lr_cap: float = 0.1,
                 init_decay_bias: float = -5.0, max_grad_norm: float = 1.0, use_checkpoint: bool = True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.b = heads, d // heads, chunk
        self.momentum, self.decay, self.lr_cap, self.max_grad_norm = momentum, decay, lr_cap, max_grad_norm
        self.use_checkpoint = use_checkpoint
        self.to_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = CausalDepthwiseConv(3 * d, k=4) if conv else None
        self.to_gates = nn.Linear(d, 3 * heads)
        nn.init.zeros_(self.to_gates.weight)
        with torch.no_grad():
            self.to_gates.bias.zero_()
            self.to_gates.bias[2 * heads:] = init_decay_bias
        dims = [self.dh] + [int(self.dh * expansion)] * (depth - 1) + [self.dh]
        self.W0 = nn.ParameterList([nn.Parameter(torch.randn(heads, o, i) / math.sqrt(i)) for i, o in zip(dims[:-1], dims[1:])])
        self.out_norm = nn.RMSNorm(self.dh)
        self.to_out = nn.Linear(d, d, bias=False)

    # ----- phần tuần tự theo chunk (float32) -----
    def _recur(self, q, k, v, theta, eta, beta):
        B, H, T, dh = q.shape
        b = self.b
        n = T // b
        q, k, v = (t.reshape(B, H, n, b, dh) for t in (q, k, v))
        A, a0, wM, eS, wS = chunk_coeffs(theta.reshape(B, H, n, b), eta.reshape(B, H, n, b),
                                         beta.reshape(B, H, n, b), self.momentum)
        Ws = [W.to(q.dtype).unsqueeze(0).expand(B, -1, -1, -1) for W in self.W0]
        Ss = [torch.zeros_like(W) for W in Ws] if self.momentum else None
        outs = []
        for c in range(n):
            qc, kc, vc = q[:, :, c], k[:, :, c], v[:, :, c]
            out, hs, zs = mlp_forward(Ws, torch.cat([qc, kc], 2))
            outs.append(out[:, :, :b])
            hs = [h[:, :, b:] for h in hs]
            zs = [z[:, :, b:] for z in zs]
            delta = 2 * (out[:, :, b:] - vc)
            deltas = [None] * len(Ws)
            for l in range(len(Ws) - 1, -1, -1):
                deltas[l] = delta
                if l:
                    delta = (delta @ Ws[l]) * gelu_grad(zs[l - 1])
            sq = sum(dl.square().sum(-1) * hl.square().sum(-1) for dl, hl in zip(deltas, hs))      # ‖g_i‖² (B,H,b)
            scale = (self.max_grad_norm / (sq + 1e-12).sqrt()).clamp(max=1.0) if self.max_grad_norm else 1.0
            wm = (wM[:, :, c] * scale).unsqueeze(-1)
            newW = []
            for l, W in enumerate(Ws):
                G = (deltas[l] * wm).transpose(-1, -2) @ hs[l]
                Wn = A[:, :, c, None, None] * W - G
                if self.momentum:
                    Wn = Wn + a0[:, :, c, None, None] * Ss[l]
                newW.append(Wn)
            if self.momentum:
                ws = (wS[:, :, c] * scale).unsqueeze(-1)
                Ss = [eS[:, :, c, None, None] * S - (dl * ws).transpose(-1, -2) @ hl for S, dl, hl in zip(Ss, deltas, hs)]
            Ws = newW
        return torch.stack(outs, 2).reshape(B, H, T, dh)

    def _forward(self, x):
        B, T, D = x.shape
        H, dh, b = self.h, self.dh, self.b
        pad = (-T) % b
        qkv = self.to_qkv(x)
        if self.conv is not None:
            qkv = self.conv(qkv)
        qkv = F.silu(qkv)
        ft = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        gates = self.to_gates(x).to(ft)
        if pad:
            qkv = F.pad(qkv, (0, 0, 0, pad))
            gates = F.pad(gates, (0, 0, 0, pad))
        Tp = T + pad
        q, k, v = qkv.to(ft).view(B, Tp, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        g = gates.view(B, Tp, 3, H).permute(2, 0, 3, 1)                 # (3, B, H, Tp)
        theta = self.lr_cap * torch.sigmoid(g[0])
        eta = torch.sigmoid(g[1])
        beta = 1 - torch.sigmoid(g[2]) if self.decay else torch.ones_like(theta)
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self._recur(q, k, v, theta, eta, beta)
        y = self.out_norm(y[:, :, :T].to(x.dtype))
        return self.to_out(y.transpose(1, 2).reshape(B, T, D))

    def forward(self, x):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)
