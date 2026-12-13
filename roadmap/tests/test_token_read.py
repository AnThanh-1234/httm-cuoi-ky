"""token_read=True phải cho đúng y_s = M_s(q_s), với M_s tính tuần tự từng token (gradient lấy tại trọng số đầu chunk):
    S_s = η_s·S_{s−1} − θ_s·clip(∇ℓ(M_{t'}; x_s)),   M_s = β_s·M_{s−1} + S_s."""
import pytest
import torch
import torch.nn.functional as F

from roadmap.common.fast_memory import FastNeuralMemory, mlp_forward


def reference(mem: FastNeuralMemory, x):
    B, T, D = x.shape
    H, dh, b = mem.h, mem.dh, mem.b
    qkv = F.silu(mem.conv(mem.to_qkv(x)) if mem.conv is not None else mem.to_qkv(x))
    q, k, v = qkv.view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    g = mem.to_gates(x).view(B, T, 3, H).permute(2, 0, 3, 1)
    theta, eta = mem.lr_cap * torch.sigmoid(g[0]), torch.sigmoid(g[1])
    beta = 1 - torch.sigmoid(g[2]) if mem.decay else torch.ones_like(theta)
    Ws, Ss = mem.init_state(B, x.dtype)
    ys = []
    for c0 in range(0, T, b):
        W0 = [W.detach().clone().requires_grad_(True) for W in Ws]
        grads = []
        for s in range(c0, c0 + b):        # gradient từng token tại trọng số đầu chunk, cắt norm
            out = mlp_forward(W0, k[:, :, s:s + 1])[0]
            loss = (out - v[:, :, s:s + 1]).square().sum()
            gs = torch.autograd.grad(loss, W0)
            nrm = torch.sqrt(sum(gl.square().sum((-2, -1)) for gl in gs))
            sc = (mem.max_grad_norm / (nrm + 1e-12)).clamp(max=1.0)[..., None, None]
            grads.append([gl * sc for gl in gs])
        for j, s in enumerate(range(c0, c0 + b)):
            th, et, be = (t[:, :, s, None, None] for t in (theta, eta, beta))
            if mem.momentum:
                Ss = [et * S - th * gl for S, gl in zip(Ss, grads[j])]
                Ws = [be * W + S for W, S in zip(Ws, Ss)]
            else:
                Ws = [be * W - th * gl for W, gl in zip(Ws, grads[j])]
            ys.append(mlp_forward(Ws, q[:, :, s:s + 1])[0])
    y = torch.cat(ys, 2)
    y = mem.out_norm(y)
    return mem.to_out(y.transpose(1, 2).reshape(B, T, D))


@pytest.mark.parametrize("depth,momentum,decay", [(1, True, True), (2, True, True), (2, False, True), (3, True, False)])
def test_token_read_matches_sequential(depth, momentum, decay):
    torch.manual_seed(0)
    mem = FastNeuralMemory(32, heads=2, depth=depth, chunk=4, momentum=momentum, decay=decay, lr_cap=0.5,
                           use_checkpoint=False, compile_step=False, token_read=True).double()
    with torch.no_grad():   # cổng khác hằng số để hệ số θ, η, β thay đổi theo token
        mem.to_gates.weight.normal_(0, 0.5)
    x = torch.randn(2, 12, 32, dtype=torch.float64)
    with torch.no_grad():
        got = mem(x)
    want = reference(mem, x).detach()
    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7), (got - want).abs().max()


def test_token_read_distinguishes_positions_in_chunk():
    """Đầu vào giống hệt nhau trong một chunk: đọc đầu chunk cho cùng đầu ra; đọc theo token thì khác nhau."""
    torch.manual_seed(0)
    x = torch.randn(1, 16, 32)
    x[:, 8:] = x[:, 8:9]                     # chunk thứ 2 toàn một vector
    outs = {}
    for tr in (False, True):
        torch.manual_seed(1)
        mem = FastNeuralMemory(32, heads=2, depth=2, chunk=8, conv=False, use_checkpoint=False, compile_step=False,
                               token_read=tr, lr_cap=0.5)
        with torch.no_grad():
            outs[tr] = mem(x)[0, 8:]
    assert (outs[False] - outs[False][:1]).abs().max() < 1e-6
    assert (outs[True] - outs[True][:1]).abs().max() > 1e-4
