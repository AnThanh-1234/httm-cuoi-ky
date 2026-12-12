"""So FastNeuralMemory với cài đặt ngây thơ: gradient từng token bằng autograd, đệ quy S/M chạy từng token."""
try:
    import pytest
except ImportError:  # cho phép chạy trực tiếp `python -m roadmap.tests.test_fast_memory` không cần pytest
    class _Stub:
        class mark:
            @staticmethod
            def parametrize(*_a, **_kw):
                return lambda fn: fn
    pytest = _Stub()
import torch
import torch.nn.functional as F

from roadmap.common.fast_memory import FastNeuralMemory, mlp_forward


def naive(mem: FastNeuralMemory, x):
    B, T, D = x.shape
    H, dh, b = mem.h, mem.dh, mem.b
    qkv = mem.to_qkv(x)
    if mem.conv is not None:
        qkv = mem.conv(qkv)
    qkv = F.silu(qkv)
    q, k, v = qkv.view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    g = mem.to_gates(x).view(B, T, 3, H).permute(2, 0, 3, 1)
    theta, eta = mem.lr_cap * torch.sigmoid(g[0]), mem.eta_cap * torch.sigmoid(g[1])
    alpha = torch.sigmoid(g[2]) if mem.decay else torch.zeros_like(theta)
    Ws = [W.unsqueeze(0).expand(B, -1, -1, -1).clone() for W in mem.W0]
    Ss = [torch.zeros_like(W) for W in Ws]
    ys = torch.zeros(B, H, T, dh)
    for c0 in range(0, T, b):
        W_start = [W.clone() for W in Ws]
        for t in range(c0, min(c0 + b, T)):
            ys[:, :, t] = mlp_forward(W_start, q[:, :, t:t + 1])[0][:, :, 0]
            Wp = [W.detach().clone().requires_grad_(True) for W in W_start]
            out = mlp_forward(Wp, k[:, :, t:t + 1].detach())[0]
            loss = (out - v[:, :, t:t + 1].detach()).square().mean(dim=-1).sum()
            grads = torch.autograd.grad(loss, Wp)          # tổng trên batch/head độc lập nên grad từng phần tử đúng
            n = torch.sqrt(sum(gr.square().sum((-1, -2)) for gr in grads))       # (B, H)
            s = (mem.max_grad_norm / (n + 1e-12)).clamp(max=1.0) if mem.max_grad_norm else torch.ones_like(n)
            for l in range(len(Ws)):
                gl = grads[l] * s[..., None, None]
                th = theta[:, :, t, None, None]
                if mem.momentum:
                    Ss[l] = eta[:, :, t, None, None] * Ss[l] - th * gl
                    step = Ss[l]
                else:
                    step = -th * gl
                Ws[l] = (1 - alpha[:, :, t, None, None]) * Ws[l] + step
    y = mem.out_norm(ys)
    return mem.to_out(y.transpose(1, 2).reshape(B, T, D))


@pytest.mark.parametrize("depth,momentum,decay,clip,T", [
    (1, True, True, 0.0, 32), (2, True, True, 1.0, 40), (3, True, True, 1.0, 37),
    (4, True, True, 1.0, 32), (3, False, True, 1.0, 37),
    (2, True, False, 0.05, 48), (2, False, False, 0.0, 16),
])
def test_matches_naive(depth, momentum, decay, clip, T):
    torch.manual_seed(0)
    mem = FastNeuralMemory(32, heads=2, depth=depth, chunk=8, momentum=momentum, decay=decay, max_grad_norm=clip,
                           use_checkpoint=False).double()
    with torch.no_grad():  # cổng khác 0 để mọi hệ số đều có tác dụng
        mem.to_gates.weight.normal_(0, 0.5)
        mem.to_gates.bias[4:] = -1.0
        mem.conv.conv.weight.normal_(0, 0.3)
    torch.set_default_dtype(torch.float64)
    try:
        x = torch.randn(2, T, 32)
        ref = naive(mem, x)
        fast = mem._forward(x)
    finally:
        torch.set_default_dtype(torch.float32)
    torch.testing.assert_close(fast, ref, rtol=1e-6, atol=1e-8)


def test_causal_and_backward():
    torch.manual_seed(1)
    mem = FastNeuralMemory(32, heads=2, chunk=8)
    x1 = torch.randn(1, 40, 32)
    x2 = x1.clone()
    x2[:, 20:] += 1.0
    y1, y2 = mem(x1), mem(x2)
    assert (y1[:, :20] - y2[:, :20]).abs().max() < 1e-6
    mem.train()
    x = torch.randn(2, 40, 32, requires_grad=True)
    mem(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mem.parameters())


def test_write_state_split_matches_full():
    """Ghi hai nửa nối tiếp (mang trạng thái) cho cùng kết quả và trạng thái như ghi cả chuỗi (conv khởi tạo đồng nhất)."""
    torch.manual_seed(2)
    mem = FastNeuralMemory(32, heads=2, chunk=8).double()
    x = torch.randn(2, 48, 32, dtype=torch.float64)
    y_full, (W_full, _) = mem._forward(x, mem.init_state(2, torch.float64))
    torch.testing.assert_close(y_full, mem._forward(x))
    y1, s1 = mem.write(x[:, :24], mem.init_state(2, torch.float64))
    y2, (W2, _) = mem.write(x[:, 24:], s1)
    torch.testing.assert_close(torch.cat([y1, y2], 1), y_full)
    for a, b in zip(W2, W_full):
        torch.testing.assert_close(a, b)


def test_mac_lm_causal_and_memory_crosses_segments():
    from roadmap.common.models import LMCfg, MemCfg, build_model, variant_cfg
    torch.manual_seed(0)
    base = LMCfg(vocab=50, d_model=32, n_layers=1, n_heads=2, window=16, n_persist=4,
                 mem=MemCfg(heads=2, conv=True, chunk=8, impl="fast"))
    m = build_model(variant_cfg(base, "mac_lm")).double().eval()
    torch.nn.init.normal_(m.blocks[0].gate_out.weight, std=0.1)
    ids = torch.randint(0, 50, (1, 48))
    for t in (3, 17, 40):
        ids2 = ids.clone()
        ids2[:, t] = (ids[:, t] + 1) % 50
        with torch.no_grad():
            d = (m(ids) - m(ids2)).abs().amax(-1)[0]
        assert d[:t].max() == 0                      # nhân quả
        if t == 3:
            assert d[16:].max() > 1e-4               # attention chỉ trong segment: ảnh hưởng tới segment sau là qua bộ nhớ


def verify_depth_stability(device: str = "cpu"):
    """Kiểm tra khớp giải tích với autograd và độ ổn định gradient cho L_M = 1..4 (kể cả seq_len=2048 trên GPU)."""
    for depth in (1, 2, 3, 4):
        test_matches_naive(depth, True, True, 1.0, 32)
    test_causal_and_backward()
    test_write_state_split_matches_full()
    seq_len = 2048 if device == "cuda" else 128
    for depth in (1, 2, 3, 4):
        torch.manual_seed(0)
        mem = FastNeuralMemory(256, heads=8, depth=depth, expansion=4.0, chunk=16, lr_cap=0.01,
                               use_checkpoint=(device == "cuda"), compile_step=False).to(device)
        opt = torch.optim.AdamW(mem.parameters(), lr=5e-4, weight_decay=0.1)
        gnorms = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            x = torch.randn(2, seq_len, 256, device=device)
            y = mem(x)
            loss = y.square().mean()
            assert torch.isfinite(loss), f"depth={depth} loss không hữu hạn"
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(mem.parameters(), 1.0).item()
            assert torch.isfinite(torch.tensor(gn)), f"depth={depth} grad không hữu hạn"
            gnorms.append(round(gn, 4))
            opt.step()
        print(f"[verify_fast_memory] depth={depth} seq_len={seq_len} OK | gnorms={gnorms}", flush=True)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    verify_depth_stability(dev)
    print("ALL FAST_MEMORY CHECKS PASSED", flush=True)
