"""AnchoredMemory (roadmap/cai_tien) phải khớp phép cập nhật tuần tự từng token, gradient lấy tại trọng số đầu chunk:
    S_s = η_s·S_{s−1} − θ_s·clip(∇ℓ(M_{t'}; x_s)),   M_s = M_0 + β_s·(M_{s−1} − M_0) + S_s
và trùng bản gốc khi tắt decay."""
import pytest
import torch
import torch.nn.functional as F

from roadmap.cai_tien.anchored_memory import AnchoredMemory, anchor_model
from roadmap.common.fast_memory import FastNeuralMemory, mlp_forward


def reference(mem, x, anchored=True):
    B, T, D = x.shape
    H, dh, b = mem.h, mem.dh, mem.b
    qkv = F.silu(mem.conv(mem.to_qkv(x)) if mem.conv is not None else mem.to_qkv(x))
    q, k, v = qkv.view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    g = mem.to_gates(x).view(B, T, 3, H).permute(2, 0, 3, 1)
    theta, eta = mem.lr_cap * torch.sigmoid(g[0]), torch.sigmoid(g[1])
    beta = 1 - torch.sigmoid(g[2]) if mem.decay else torch.ones_like(theta)
    Ws, Ss = mem.init_state(B, x.dtype)
    M0 = [W.clone() for W in Ws]
    ys = []
    for c0 in range(0, T, b):
        Wc = [W.detach().clone().requires_grad_(True) for W in Ws]
        if not mem.token_read:
            ys.append(mlp_forward(Wc, q[:, :, c0:c0 + b])[0].detach())
        grads = []
        for s in range(c0, c0 + b):
            out = mlp_forward(Wc, k[:, :, s:s + 1])[0]
            loss = (out - v[:, :, s:s + 1]).square().sum()
            gs = torch.autograd.grad(loss, Wc)
            nrm = torch.sqrt(sum(gl.square().sum((-2, -1)) for gl in gs))
            sc = (mem.max_grad_norm / (nrm + 1e-12)).clamp(max=1.0)[..., None, None]
            grads.append([gl * sc for gl in gs])
        for j, s in enumerate(range(c0, c0 + b)):
            th, et, be = (t[:, :, s, None, None] for t in (theta, eta, beta))
            base = [(M + be * (W - M)) if anchored else be * W for W, M in zip(Ws, M0)]
            if mem.momentum:
                Ss = [et * S - th * gl for S, gl in zip(Ss, grads[j])]
                Ws = [w + S for w, S in zip(base, Ss)]
            else:
                Ws = [w - th * gl for w, gl in zip(base, grads[j])]
            if mem.token_read:
                ys.append(mlp_forward(Ws, q[:, :, s:s + 1])[0])
    y = mem.out_norm(torch.cat(ys, 2))
    return mem.to_out(y.transpose(1, 2).reshape(B, T, D))


def make(depth, momentum, decay, token_read, cls=AnchoredMemory):
    torch.manual_seed(0)
    mem = cls(32, heads=2, depth=depth, chunk=4, momentum=momentum, decay=decay, lr_cap=0.5, init_decay_bias=-1.0,
              use_checkpoint=False, compile_step=False, token_read=token_read).double()
    with torch.no_grad():   # cổng khác hằng số; decay lớn (bias −1) để phần M_0 thấy rõ
        mem.to_gates.weight.normal_(0, 0.5)
    return mem


@pytest.mark.parametrize("depth,momentum,decay,token_read", [
    (1, True, True, True), (2, True, True, True), (2, False, True, True), (3, True, True, True),
    (2, True, True, False), (2, True, False, True)])
def test_anchored_matches_sequential(depth, momentum, decay, token_read):
    mem = make(depth, momentum, decay, token_read)
    x = torch.randn(2, 12, 32, dtype=torch.float64)
    with torch.no_grad():
        got = mem(x)
    want = reference(mem, x).detach()
    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7), (got - want).abs().max()


def test_anchored_differs_from_original_with_decay_and_equal_without():
    x = torch.randn(2, 12, 32, dtype=torch.float64)
    for decay, same in ((True, False), (False, True)):
        a, o = make(2, True, decay, True), make(2, True, decay, True, cls=FastNeuralMemory)
        o.load_state_dict(a.state_dict())
        with torch.no_grad():
            diff = (a(x) - o(x)).abs().max()
        assert (diff < 1e-12) == same, (decay, diff)


def test_anchor_model_swaps_class_and_keeps_params():
    from roadmap.common.models import LMCfg, MemCfg, build_model
    cfg = LMCfg(vocab=50, arch="lmm", d_model=32, n_layers=2, n_heads=2, window=8, n_persist=2, n_longterm=2,
                mem=MemCfg(heads=2, depth=2, chunk=4, batch=4, conv=True, conv_mode="qkv", impl="fast"))
    model = build_model(cfg)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert anchor_model(model) == 2
    assert all(type(m) is AnchoredMemory for m in model.modules() if isinstance(m, FastNeuralMemory))
    after = model.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    ids = torch.randint(0, 50, (2, 16))
    loss = model(ids).float().logsumexp(-1).mean()
    loss.backward()                                     # gradient chảy về W0 qua cả trạng thái đầu lẫn phần neo
    assert all(p.grad is not None for n, p in model.named_parameters() if n.endswith("W0.0"))
