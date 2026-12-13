"""Bộ nhớ dài hạn Titans (LMM) cài lại theo dạng song song theo chunk của paper (mục 3.2, Hình 1), nhanh và ít bộ nhớ hơn
NeuralMemory của titans-pytorch.

Công thức (paper, phương trình 13–14), với chunk b token và gradient lấy tại trọng số đầu chunk M_{t'}:
    ℓ(M; x_t) = ‖M(k_t) − v_t‖²
    S_t = η_t·S_{t−1} − θ_t·∇ℓ(M_{t'}; x_t)          (surprise có momentum)
    M_t = (1 − α_t)·M_{t−1} + S_t                    (quên có cổng)
    y_t = M_{t'}(q_t)                                (truy xuất bằng trạng thái đầu chunk, như titans-pytorch; mặc định)
    y_t = M_t(q_t)                                   (token_read=True: M_t gồm cập nhật của token 1..t trong chunk, paper)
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


def token_coeffs(theta, eta, beta, momentum: bool):
    """Hệ số đóng tại MỌI vị trí s trong chunk (không chỉ cuối chunk), để đọc bằng M_s thay vì M_{t'}. Đầu vào (..., b). Trả về
    As (..., b): hệ số của M_0 trong M_s;  a0s (..., b): hệ số của S_0 trong M_s;  C (..., b, b): C[s, i] = trọng số của g_i
    trong M_s (đã nhân θ_i, bằng 0 khi i > s). Hàng cuối trùng với chunk_coeffs."""
    b = theta.shape[-1]
    tril = torch.ones(b, b, dtype=torch.bool, device=theta.device).tril()
    Cb = torch.log(beta.clamp_min(1e-30)).cumsum(-1)
    As = Cb.exp()
    Fm = (Cb[..., :, None] - Cb[..., None, :]).masked_fill(~tril, float("-inf")).exp()     # Fm[s, r] = ∏_{j=r+1}^{s} β_j
    if not momentum:
        return As, torch.zeros_like(As), Fm * theta[..., None, :]
    Ce = torch.log(eta.clamp_min(1e-30)).cumsum(-1)
    E = (Ce[..., :, None] - Ce[..., None, :]).masked_fill(~tril, float("-inf")).exp()      # E[r, i] = ∏_{j=i+1}^{r} η_j
    C = (Fm @ E) * theta[..., None, :]
    a0s = (Fm * Ce.exp()[..., None, :]).sum(-1)
    return As, a0s, C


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


def chunk_step(Ws, Ss, qc, kc, vc, Ac, a0c, wMc, eSc, wSc, max_grad_norm: float, momentum: bool, w_cap: float = 0.0,
               tok=None):
    """Một chunk của đệ quy: gradient (cắt norm từng token) lấy tại trọng số đầu chunk, rồi cập nhật M và S theo hệ số đóng.
    Đọc: tok=None → bằng trọng số đầu chunk M_{t'} (như titans-pytorch); tok=(As, a0s, C) → token s đọc bằng M_s đã cộng dồn
    cập nhật của các token 1..s trong chunk (paper mục 3.2). Ws/Ss: list (B,H,out,in). Trả về (đầu ra, Ws mới, Ss mới)."""
    b = qc.shape[2]
    if tok is None:
        out, hs, zs = mlp_forward(Ws, torch.cat([qc, kc], 2))
        y, out = out[:, :, :b], out[:, :, b:]
        hs = [h[:, :, b:] for h in hs]
        zs = [z[:, :, b:] for z in zs]
    else:
        out, hs, zs = mlp_forward(Ws, kc)
    delta = 2 * (out - vc)
    deltas = [None] * len(Ws)
    for l in range(len(Ws) - 1, -1, -1):
        deltas[l] = delta
        if l:
            delta = (delta @ Ws[l]) * gelu_grad(zs[l - 1])
    sq = sum(dl.square().sum(-1) * hl.square().sum(-1) for dl, hl in zip(deltas, hs))      # ‖g_i‖² (B,H,b)
    scale = (max_grad_norm / (sq + 1e-12).sqrt()).clamp(max=1.0) if max_grad_norm else torch.ones_like(sq)
    if tok is not None:
        # W^l_s = As_s·W^l + a0s_s·S^l − Σ_{i≤s} C[s,i]·scale_i·δ^l_i h^l_iᵀ, nên với đầu vào u_s của lớp l:
        # z_s = As_s·(W u_s) + a0s_s·(S u_s) − Σ_i (C[s,i]·scale_i·⟨h_i, u_s⟩)·δ_i  (một phép nhân ma trận b×b như attention)
        As, a0s, C = tok
        Cs = C * scale[:, :, None, :]
        u = qc
        for l, W in enumerate(Ws):
            z = As[..., None] * (u @ W.transpose(-1, -2)) - ((u @ hs[l].transpose(-1, -2)) * Cs) @ deltas[l]
            if momentum:
                z = z + a0s[..., None] * (u @ Ss[l].transpose(-1, -2))
            u = F.gelu(z) if l < len(Ws) - 1 else z
        y = u
    wm = (wMc * scale).unsqueeze(-1)
    newW = []
    for l, W in enumerate(Ws):
        Wn = Ac[:, :, None, None] * W - (deltas[l] * wm).transpose(-1, -2) @ hs[l]
        if momentum:
            Wn = Wn + a0c[:, :, None, None] * Ss[l]
        if w_cap:
            # 12/12: chặn norm Frobenius của trọng số bộ nhớ ở w_cap·√out (= w_cap lần độ lớn lúc khởi tạo randn/√in).
            # Không chặn thì W lớn dần qua các chunk; với L_M = 4, δ lan ngược qua tích các W tràn fp32 → forward ra NaN.
            lim = w_cap * math.sqrt(Wn.shape[-2])
            nrm = torch.linalg.vector_norm(Wn, dim=(-2, -1), keepdim=True)
            Wn = Wn * (lim / (nrm + 1e-6)).clamp(max=1.0)
        newW.append(Wn)
    if momentum:
        ws = (wSc * scale).unsqueeze(-1)
        Ss = [eSc[:, :, None, None] * S - (dl * ws).transpose(-1, -2) @ hl for S, dl, hl in zip(Ss, deltas, hs)]
    return y, newW, Ss


class _ClipGrad(torch.autograd.Function):
    """Đồng nhất ở forward; ở backward chặn norm Frobenius của grad theo từng (batch, head) ở mức `c`."""

    @staticmethod
    def forward(ctx, x, c):
        ctx.c = c
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        nrm = torch.linalg.vector_norm(g, dim=(-2, -1), keepdim=True)
        return g * (ctx.c / (nrm + 1e-12)).clamp(max=1.0), None


def _clip_grad(x, c):
    return _ClipGrad.apply(x, c) if x.requires_grad else x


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
                 momentum: bool = True, decay: bool = True, conv: bool = True, lr_cap: float = 0.1,
                 init_decay_bias: float = -5.0, max_grad_norm: float = 1.0, use_checkpoint: bool = True,
                 compile_step: bool = True, w_cap: float = 0.0, state_grad_clip: float = 0.0,
                 token_read: bool = True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.b = heads, d // heads, chunk
        self.momentum, self.decay, self.lr_cap, self.max_grad_norm = momentum, decay, lr_cap, max_grad_norm
        self.use_checkpoint, self.compile_step, self.w_cap = use_checkpoint, compile_step, w_cap
        self.state_grad_clip = state_grad_clip
        # 13/12: token_read=True → mỗi token đọc bằng M_s (cộng dồn cập nhật trong chunk, đúng paper mục 3.2). Mặc định True từ 13/12;
        # False = đọc bằng trọng số đầu chunk như titans-pytorch: các token cùng chunk không thấy nhau qua bộ nhớ, nên LMM thuần kẹt
        # ở Selective Copy (16 vị trí trả lời input giống hệt nhau → cùng một đầu ra).
        self.token_read = token_read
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
        tk = None
        if self.token_read:
            tk = token_coeffs(theta.reshape(B, H, n, b), eta.reshape(B, H, n, b), beta.reshape(B, H, n, b), self.momentum)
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
                    self.max_grad_norm, self.momentum, self.w_cap,
                    None if tk is None else (tk[0][:, :, c], tk[1][:, :, c], tk[2][:, :, c]))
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
            if self.state_grad_clip and torch.is_grad_enabled() and c < n - 1:
                # 12/12: clip grad theo thời gian. Grad lan ngược qua n chunk của vòng cập nhật bộ nhớ bị nhân lên ở mỗi chunk
                # (bộ nhớ càng sâu càng nặng): MAC θ 0,1 và fig3c L_M = 4 (θ 0,01) ra grad inf dù loss hữu hạn. Chặn norm grad
                # của trạng thái (W, S) ở mỗi ranh giới chunk, theo từng (batch, head) — giống clip trong truncated BPTT.
                Ws = [_clip_grad(W, self.state_grad_clip) for W in Ws]
                if self.momentum:
                    Ss = [_clip_grad(S, self.state_grad_clip) for S in Ss]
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
        eta = torch.sigmoid(g[1])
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
