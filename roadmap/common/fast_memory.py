"""Bộ nhớ dài hạn Titans (LMM) cài lại theo dạng song song theo chunk của paper (mục 3.2, Hình 1), nhanh và ít bộ nhớ hơn
NeuralMemory của titans-pytorch.

Công thức (paper, phương trình 13–14), với chunk b token và gradient lấy tại trọng số đầu chunk M_{t'}:
    M(x) = x + LayerNorm(MLP(x))                     (ResidualNorm như mục 3.1 / titans-pytorch; ẩn vuông có residual)
    ℓ(M; x_t) = mean((M(k_t) − v_t)²)                (trung bình theo chiều dh như default_loss_fn của titans-pytorch)
    S_t = η_t·S_{t−1} − θ_t·∇ℓ(M_{t'}; x_t)          (surprise có momentum, η_t ≤ eta_cap)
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


_LN_EPS = 1e-5


def mlp_forward(Ws, x):
    """x (B,H,n,in); Ws[l] (B,H,out,in) hoặc (H,out,in).
    MLP L_M lớp với residual trên các lớp ẩn vuông (0 < l < L_M - 1) và ResidualNorm ngoài cùng:
        M(x) = x + LayerNorm(u)
    Trả về (out, hs, zs, u_hat, r) để chunk_step tính backward giải tích chính xác."""
    hs, zs = [], []
    h = x
    L = len(Ws)
    for l, W in enumerate(Ws):
        hs.append(h)
        z = h @ W.transpose(-1, -2)
        zs.append(z)
        if l == L - 1:
            h = z
        elif l == 0:
            h = F.gelu(z)
        else:
            h = h + F.gelu(z)
    ub = h - h.mean(-1, keepdim=True)
    r = (ub.square().mean(-1, keepdim=True) + _LN_EPS).sqrt()
    u_hat = ub / r
    return x + u_hat, hs, zs, u_hat, r


def chunk_step(Ws, Ss, qc, kc, vc, Ac, a0c, wMc, eSc, wSc, max_grad_norm: float, momentum: bool):
    """Một chunk của đệ quy: đọc bằng trọng số đầu chunk, gradient (cắt norm từng token) lấy tại trọng số đầu chunk, rồi cập
    nhật M và S theo hệ số đóng. Ws/Ss: list trọng số / momentum (B,H,out,in). Trả về (đầu ra truy xuất, Ws mới, Ss mới)."""
    b = qc.shape[2]
    dh = qc.shape[-1]
    out, hs, zs, u_hat, r = mlp_forward(Ws, torch.cat([qc, kc], 2))
    hs = [h[:, :, b:] for h in hs]
    zs = [z[:, :, b:] for z in zs]
    u_hat_k = u_hat[:, :, b:]
    r_k = r[:, :, b:]
    # ℓ = mean((M(k) - v)^2) → ∂ℓ/∂M(k) = (2 / dh) * (M(k) - v)
    g = (2.0 / dh) * (out[:, :, b:] - vc)
    # backward qua M(k) = k + LayerNorm(u)
    g = (g - g.mean(-1, keepdim=True) - (g * u_hat_k).mean(-1, keepdim=True) * u_hat_k) / r_k
    L = len(Ws)
    deltas = [None] * L
    for l in range(L - 1, -1, -1):
        if l == L - 1:
            delta_l = g
            deltas[l] = delta_l
            if l > 0:
                g = delta_l @ Ws[l]
        elif l == 0:
            deltas[0] = g * gelu_grad(zs[0])
        else:
            delta_l = g * gelu_grad(zs[l])
            deltas[l] = delta_l
            g = g + delta_l @ Ws[l]
    # ‖g_i‖_F = sqrt(sum_l (‖δ_l‖_2 · ‖h_l‖_2)^2); tránh bình phương trước sqrt để không tràn float32, detach scale khi BPTT
    norms = [dl.norm(dim=-1) * hl.norm(dim=-1) for dl, hl in zip(deltas, hs)]
    gnorm = torch.linalg.vector_norm(torch.stack(norms, dim=0), dim=0)
    scale = (max_grad_norm / (gnorm + 1e-12)).clamp(max=1.0).detach() if max_grad_norm else torch.ones_like(gnorm)
    wm = (wMc * scale).unsqueeze(-1)
    newW = []
    for l, W in enumerate(Ws):
        Wn = Ac[:, :, None, None] * W - (deltas[l] * wm).transpose(-1, -2) @ hs[l]
        if momentum:
            Wn = Wn + a0c[:, :, None, None] * Ss[l]
        newW.append(Wn)
    if momentum:
        ws = (wSc * scale).unsqueeze(-1)
        Ss = [eSc[:, :, None, None] * S - (dl * ws).transpose(-1, -2) @ hl for S, dl, hl in zip(Ss, deltas, hs)]
    return out[:, :, :b], newW, Ss


_COMPILED = None


def _compiled_step():
    """Bản compile của chunk_step. Mỗi tổ hợp (batch, số head, độ sâu, có momentum…) là một lần biên dịch riêng; một tiến trình
    train/đánh giá nhiều mô hình (ablation 5 biến thể, đánh giá 4 độ sâu ở 4 độ dài) vượt giới hạn mặc định 8 lần biên dịch lại
    và crash (paper-fig3-depth, 12/12), nên nâng giới hạn. Nếu vẫn lỗi thì _recur quay về bản eager."""
    global _COMPILED
    if _COMPILED is None:
        import torch._dynamo
        cfg = torch._dynamo.config
        for name, value in (("recompile_limit", 512), ("cache_size_limit", 512), ("accumulated_recompile_limit", 4096),
                            ("accumulated_cache_size_limit", 4096)):
            if hasattr(cfg, name):
                setattr(cfg, name, max(getattr(cfg, name), value))
        _COMPILED = torch.compile(chunk_step, dynamic=False, fullgraph=True)
    return _COMPILED


_COMPILE_FAILED = False


class FastNeuralMemory(nn.Module):
    def __init__(self, d: int, heads: int, depth: int = 2, expansion: float = 4.0, chunk: int = 16,
                 momentum: bool = True, decay: bool = True, conv: bool = True, lr_cap: float = 0.01,
                 eta_cap: float = 0.95, init_decay_bias: float = -5.0, max_grad_norm: float = 1.0,
                 use_checkpoint: bool = True, compile_step: bool = True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.b = heads, d // heads, chunk
        self.momentum, self.decay, self.lr_cap, self.eta_cap = momentum, decay, lr_cap, eta_cap
        self.max_grad_norm = max_grad_norm
        self.use_checkpoint, self.compile_step = use_checkpoint, compile_step
        self.to_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv = CausalDepthwiseConv(3 * d, k=4) if conv else None
        self.to_gates = nn.Linear(d, 3 * heads)
        nn.init.zeros_(self.to_gates.weight)
        with torch.no_grad():
            self.to_gates.bias.zero_()
            self.to_gates.bias[2 * heads:] = init_decay_bias
        dims = [self.dh] + [int(self.dh * expansion)] * (depth - 1) + [self.dh]
        ws = []
        for l, (i, o) in enumerate(zip(dims[:-1], dims[1:])):
            scale = (0.5 / math.sqrt(i * max(1, depth - 2))) if (0 < l < depth - 1) else (1.0 / math.sqrt(i))
            ws.append(nn.Parameter(torch.randn(heads, o, i) * scale))
        self.W0 = nn.ParameterList(ws)
        self.out_norm = nn.RMSNorm(self.dh)
        self.to_out = nn.Linear(d, d, bias=False)

    # ----- trạng thái bộ nhớ (dùng cho MAC: đọc / ghi theo từng segment, mang trạng thái qua các segment) -----
    def init_state(self, B: int, dtype=torch.float32):
        """Trạng thái đầu (Ws, Ss): trọng số MLP bộ nhớ khởi đầu và momentum 0, mỗi phần tử (B,H,out,in)."""
        Ws = [W.to(dtype).unsqueeze(0).expand(B, -1, -1, -1).contiguous() for W in self.W0]   # cùng stride mọi chunk
        Ss = [torch.zeros_like(W) for W in Ws] if self.momentum else [torch.zeros((), device=Ws[0].device) for _ in Ws]
        return Ws, Ss

    def _ft(self, x):
        return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype

    def query(self, x):
        """q của bộ nhớ cho cả chuỗi (chiếu, conv nhân quả, SiLU, chuẩn hoá L2), (B,H,T,dh) float32."""
        B, T, D = x.shape
        qkv = self.to_qkv(x)
        if self.conv is not None:
            qkv = self.conv(qkv)
        q = F.silu(qkv[..., :D]).to(self._ft(x)).view(B, T, self.h, self.dh).transpose(1, 2)
        return F.normalize(q, dim=-1)

    def read(self, q, state, out_dtype):
        """Truy xuất M*(q) bằng trạng thái cho trước, không cập nhật (paper phương trình 21). q (B,H,T,dh) → (B,T,D)."""
        B, H, T, dh = q.shape
        with torch.autocast(device_type=q.device.type, enabled=False):
            y = mlp_forward(state[0], q)[0]
        y = self.out_norm(y.to(out_dtype))
        return self.to_out(y.transpose(1, 2).reshape(B, T, H * dh))

    def write(self, x, state):
        """Ghi x vào bộ nhớ bắt đầu từ `state` (song song theo chunk như forward) và truy xuất theo chunk (nhân quả).
        Trả về (đầu ra truy xuất (B,T,D), trạng thái mới). Có checkpoint như forward khi train. Nếu T không chia hết cho
        chunk thì token đệm cũng được ghi, nên chỉ để đoạn cuối chuỗi có độ dài lẻ (trạng thái sau đó không dùng nữa)."""
        Ws, Ss = state
        nW = len(Ws)

        def f(x, *flat):
            out, (W2, S2) = self._forward(x, (list(flat[:nW]), list(flat[nW:])))
            return (out, *W2, *S2)

        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            res = checkpoint(f, x, *Ws, *Ss, use_reentrant=False)
        else:
            res = f(x, *Ws, *Ss)
        return res[0], (list(res[1:1 + nW]), list(res[1 + nW:]))

    # ----- phần tuần tự theo chunk (float32) -----
    def _recur(self, q, k, v, theta, eta, beta, state=None):
        B, H, T, dh = q.shape
        b = self.b
        n = T // b
        q, k, v = (t.reshape(B, H, n, b, dh) for t in (q, k, v))
        A, a0, wM, eS, wS = chunk_coeffs(theta.reshape(B, H, n, b), eta.reshape(B, H, n, b),
                                         beta.reshape(B, H, n, b), self.momentum)
        Ws, Ss = state if state is not None else self.init_state(B, q.dtype)
        global _COMPILE_FAILED
        step = chunk_step
        if q.is_cuda and self.compile_step and not _COMPILE_FAILED:
            # Phần tuần tự (T/b chunk) bị giới hạn bởi số kernel nhỏ phải khởi chạy, không phải bởi FLOP: torch.compile gộp các
            # phép theo từng phần tử của một chunk thành ít kernel hơn (cả lúc forward lẫn backward).
            step = _compiled_step()
        outs = []
        for c in range(n):
            args = (Ws, Ss, q[:, :, c], k[:, :, c], v[:, :, c], A[:, :, c], a0[:, :, c], wM[:, :, c], eS[:, :, c], wS[:, :, c],
                    self.max_grad_norm, self.momentum)
            if step is chunk_step:
                out, Ws, Ss = step(*args)
            else:
                try:
                    out, Ws, Ss = step(*args)
                except Exception as e:  # lỗi của torch.compile (vd. vượt giới hạn biên dịch lại): chạy tiếp bằng eager
                    if not type(e).__module__.startswith("torch._"):
                        raise
                    print(f"[fast_memory] torch.compile lỗi ({type(e).__name__}), chuyển sang eager", flush=True)
                    _COMPILE_FAILED = True
                    step = chunk_step
                    out, Ws, Ss = step(*args)
            outs.append(out)
        return torch.stack(outs, 2).reshape(B, H, T, dh), (Ws, Ss)

    def _forward(self, x, state=None):
        """state=None: chạy từ trạng thái đầu, trả về đầu ra. Có state: trả về (đầu ra, trạng thái mới)."""
        B, T, D = x.shape
        H, dh, b = self.h, self.dh, self.b
        pad = (-T) % b
        qkv = self.to_qkv(x)
        if self.conv is not None:
            qkv = self.conv(qkv)
        qkv = F.silu(qkv)
        ft = self._ft(x)
        gates = self.to_gates(x).to(ft)
        if pad:
            qkv = F.pad(qkv, (0, 0, 0, pad))
            gates = F.pad(gates, (0, 0, 0, pad))
        Tp = T + pad
        q, k, v = qkv.to(ft).view(B, Tp, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        g = gates.view(B, Tp, 3, H).permute(2, 0, 3, 1)                 # (3, B, H, Tp)
        theta = self.lr_cap * torch.sigmoid(g[0])
        eta = self.eta_cap * torch.sigmoid(g[1])
        beta = 1 - torch.sigmoid(g[2]) if self.decay else torch.ones_like(theta)
        with torch.autocast(device_type=x.device.type, enabled=False):
            y, new_state = self._recur(q, k, v, theta, eta, beta, state)
        y = self.out_norm(y[:, :, :T].to(x.dtype))
        y = self.to_out(y.transpose(1, 2).reshape(B, T, D))
        return y if state is None else (y, new_state)

    def forward(self, x):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)
