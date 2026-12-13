"""Cải tiến 1 — quên về M_0 (anchored forgetting) cho bộ nhớ Titans.

Paper (phương trình 13–14):   M_t = (1 − α_t)·M_{t−1} + S_t            (quên về 0, như cổng quên của LSTM)
Đề xuất:                       M_t = M_0 + (1 − α_t)·(M_{t−1} − M_0) + S_t

M_0 là trọng số khởi đầu học được của bộ nhớ (`FastNeuralMemory.W0`, kiến thức nền học từ toàn bộ dữ liệu train). Quên về 0
co cả M_0 lẫn phần ghi từ ngữ cảnh theo cùng hệ số ∏(1 − α): một α phải vừa dọn ngữ cảnh cũ (chuỗi dài, cần α > 0) vừa giữ
M_0 (chuỗi ngắn, cần α ≈ 0). Quên về M_0 chỉ co phần ghi từ ngữ cảnh (M − M_0), M_0 không bị đụng tới. Không thêm tham số.
Tắt decay (α = 0) thì hai công thức trùng nhau.

Trong dạng song song theo chunk của roadmap/common/fast_memory.py, với A = ∏β trên chunk và As = ∏β tới vị trí s:
    cập nhật:  W_mới = A·W + (1 − A)·W_0 + a0·S − Σ wM_i·g_i
    đọc token: z_s   = As·(u W ᵀ) + (1 − As)·(u W_0ᵀ) + a0s·(u Sᵀ) − Σ_i C[s,i]·⟨h_i, u⟩·δ_i
Gradient vẫn lấy tại trọng số đầu chunk như bản gốc. Kiểm tra: roadmap/tests/test_anchored_memory.py so với cập nhật tuần tự
từng token.

Dùng: `anchor_model(model)` đổi mọi FastNeuralMemory trong mô hình sang AnchoredMemory (cùng tham số, chỉ đổi phép cập nhật).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from roadmap.common import fast_memory as fm
from roadmap.common.fast_memory import FastNeuralMemory, chunk_coeffs, gelu_grad, mlp_forward, token_coeffs


def chunk_step_anchored(Ws, Ss, W0s, qc, kc, vc, Ac, a0c, wMc, eSc, wSc, max_grad_norm: float, momentum: bool,
                        w_cap: float = 0.0, tok=None):
    """Như fm.chunk_step, thêm W0s (list (H,out,in)): phần decay chỉ co (W − W0)."""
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
    sq = sum(dl.square().sum(-1) * hl.square().sum(-1) for dl, hl in zip(deltas, hs))
    scale = (max_grad_norm / (sq + 1e-12).sqrt()).clamp(max=1.0) if max_grad_norm else torch.ones_like(sq)
    if tok is not None:
        As, a0s, C = tok
        Cs = C * scale[:, :, None, :]
        u = qc
        for l, (W, W0) in enumerate(zip(Ws, W0s)):
            z = (As[..., None] * (u @ W.transpose(-1, -2)) + (1 - As)[..., None] * (u @ W0.transpose(-1, -2))
                 - ((u @ hs[l].transpose(-1, -2)) * Cs) @ deltas[l])
            if momentum:
                z = z + a0s[..., None] * (u @ Ss[l].transpose(-1, -2))
            u = F.gelu(z) if l < len(Ws) - 1 else z
        y = u
    wm = (wMc * scale).unsqueeze(-1)
    newW = []
    for l, (W, W0) in enumerate(zip(Ws, W0s)):
        A = Ac[:, :, None, None]
        Wn = A * W + (1 - A) * W0 - (deltas[l] * wm).transpose(-1, -2) @ hs[l]
        if momentum:
            Wn = Wn + a0c[:, :, None, None] * Ss[l]
        if w_cap:
            lim = w_cap * math.sqrt(Wn.shape[-2])
            nrm = torch.linalg.vector_norm(Wn, dim=(-2, -1), keepdim=True)
            Wn = Wn * (lim / (nrm + 1e-6)).clamp(max=1.0)
        newW.append(Wn)
    if momentum:
        ws = (wSc * scale).unsqueeze(-1)
        Ss = [eSc[:, :, None, None] * S - (dl * ws).transpose(-1, -2) @ hl for S, dl, hl in zip(Ss, deltas, hs)]
    return y, newW, Ss


_COMPILED = None


def _compiled_step():
    global _COMPILED
    if _COMPILED is None:
        fm._compiled_step()                      # nâng giới hạn biên dịch lại của dynamo như bản gốc
        _COMPILED = torch.compile(chunk_step_anchored, dynamic=False, fullgraph=True)
    return _COMPILED


class AnchoredMemory(FastNeuralMemory):
    """FastNeuralMemory với quên về M_0. Cùng tham số; chỉ _recur khác."""

    def _recur(self, q, k, v, theta, eta, beta, state=None):
        B, H, T, dh = q.shape
        b = self.b
        n = T // b
        q, k, v = (t.reshape(B, H, n, b, dh) for t in (q, k, v))
        th, et, be = (t.reshape(B, H, n, b) for t in (theta, eta, beta))
        A, a0, wM, eS, wS = chunk_coeffs(th, et, be, self.momentum)
        tk = token_coeffs(th, et, be, self.momentum) if self.token_read else None
        Ws, Ss = state if state is not None else self.init_state(B, q.dtype)
        W0s = [W.to(q.dtype) for W in self.W0]
        step = chunk_step_anchored
        if q.is_cuda and self.compile_step and not fm._COMPILE_FAILED:
            step = _compiled_step()
        outs = []
        for c in range(n):
            args = (Ws, Ss, W0s, q[:, :, c], k[:, :, c], v[:, :, c], A[:, :, c], a0[:, :, c], wM[:, :, c], eS[:, :, c],
                    wS[:, :, c], self.max_grad_norm, self.momentum, self.w_cap,
                    None if tk is None else (tk[0][:, :, c], tk[1][:, :, c], tk[2][:, :, c]))
            if step is chunk_step_anchored:
                out, Ws, Ss = step(*args)
            else:
                try:
                    out, Ws, Ss = step(*args)
                except Exception as e:  # lỗi torch.compile: chạy tiếp bằng eager như bản gốc
                    if not type(e).__module__.startswith("torch._"):
                        raise
                    print(f"[anchored_memory] torch.compile lỗi ({type(e).__name__}), chuyển sang eager", flush=True)
                    fm._COMPILE_FAILED = True
                    step = chunk_step_anchored
                    out, Ws, Ss = step(*args)
            if self.state_grad_clip and torch.is_grad_enabled() and c < n - 1:
                Ws = [fm._clip_grad(W, self.state_grad_clip) for W in Ws]
                if self.momentum:
                    Ss = [fm._clip_grad(S, self.state_grad_clip) for S in Ss]
            outs.append(out)
        return torch.stack(outs, 2).reshape(B, H, T, dh), (Ws, Ss)


def anchor_model(model):
    """Đổi mọi FastNeuralMemory (đúng lớp, không phải lớp con) trong `model` sang AnchoredMemory. Trả về số bộ nhớ đã đổi."""
    n = 0
    for m in model.modules():
        if type(m) is FastNeuralMemory:
            m.__class__ = AnchoredMemory
            n += 1
    return n
