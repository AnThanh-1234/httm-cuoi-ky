"""Kiểm tra kernel SSD trên chuỗi ngắn trước khi đo tốc độ Mamba-2."""
import torch

from roadmap.common.recurrent import _reference_scan, mamba2_scan_kernel


def check_mamba2_scan(heads, head_dim):
    kernel = mamba2_scan_kernel()
    print(f"Mamba-2 SSD: {kernel.__name__}", flush=True)
    rng = torch.Generator().manual_seed(7)
    # Đi qua nhiều chunk 64 token, gồm cả chunk cuối chỉ có 3 token.
    shape = (1, 131, heads)
    q, k, v, dy = [torch.randn(*shape, d, generator=rng).bfloat16() for d in (64, 64, head_dim, head_dim)]
    g = -0.2 * torch.rand(*shape, generator=rng)
    cpu = [t.float().requires_grad_() for t in (q, k, v, g)]
    gpu = [t.detach().cuda().requires_grad_() for t in (q, k, v, g)]
    ref = _reference_scan(*cpu)
    out = kernel(*gpu[:3], g=gpu[3], scale=1.0)[0]
    expected = (ref, *torch.autograd.grad(ref, cpu, dy.float()))
    actual = (out, *torch.autograd.grad(out, gpu, dy.cuda()))
    for name, a, b in zip(("output", "dq", "dk", "dv", "dg"), expected, actual):
        err = (a.detach() - b.detach().float().cpu()).norm() / a.detach().norm().clamp_min(1e-8)
        if not err < 0.06:  # chặn cả NaN/Inf
            raise RuntimeError(f"Mamba-2 {kernel.__name__}: sai số tương đối {name} = {err.item():.4g}")
    print("Mamba-2 SSD OK: đầu ra và gradient khớp bản tham chiếu CPU.", flush=True)
