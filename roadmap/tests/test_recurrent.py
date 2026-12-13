"""Kiểm tra các đối chứng Bảng 1, không tải dữ liệu hay gọi Modal."""
import copy

import pytest
import torch
from torch.nn import functional as F

from roadmap.common.models import (RECURRENT_ARCHS, LMCfg, adamw_params, build_model,
                                   count_params, lm_loss, set_memory_saving, variant_cfg)
from roadmap.common.recurrent import _reference_scan


@pytest.mark.parametrize("name,depth,params", [
    ("mamba2", 12, 9_602_320), ("deltanet", 6, 9_391_936), ("gated_deltanet", 6, 9_791_536),
])
def test_tiny(name, depth, params):
    base = LMCfg(vocab=32000, d_model=128, n_heads=4, n_layers=6, n_persist=128)
    cfg = variant_cfg(base, name)
    assert cfg.n_layers == depth and cfg.n_persist == 0
    assert base.n_layers == 6 and base.n_persist == 128
    model = build_model(cfg)
    assert count_params(model) == params
    opt = torch.optim.AdamW(adamw_params(model), weight_decay=0.1)
    for group in opt.param_groups:
        for p in group["params"]:
            assert group["weight_decay"] == (0.0 if getattr(p, "_no_weight_decay", False) else 0.1)


@pytest.mark.parametrize("name", RECURRENT_ARCHS)
def test_lm_causal_train_reload(name):
    torch.manual_seed(32)
    cfg = variant_cfg(LMCfg(vocab=80, d_model=32, n_layers=1, n_heads=2), name)
    model = build_model(cfg)
    ids = torch.randint(cfg.vocab, (2, 19))
    expected = model(ids)
    torch.testing.assert_close(model(ids[:, :8]), expected[:, :8])
    loss = lm_loss(set_memory_saving(model), ids, chunk_tokens=13)
    torch.testing.assert_close(loss, F.cross_entropy(expected[:, :-1].transpose(1, 2), ids[:, 1:]))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    torch.optim.AdamW(adamw_params(model)).step()
    reloaded = build_model(LMCfg.from_dict(cfg.to_dict()))
    reloaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(reloaded.eval()(ids), model.eval()(ids))


def test_delta_writes_error_after_decay():
    # Với key đơn vị lặp lại, beta=1 ghi đè giá trị cũ.
    q = k = torch.ones(1, 2, 1, 1, dtype=torch.double)
    v = torch.tensor([4., 10.], dtype=torch.double).view_as(q)
    beta = torch.tensor([1., 0.5], dtype=torch.double).view(1, 2, 1)
    g = torch.full_like(beta, 0.25).log()
    # 0.25 * 4 + 0.5 * (10 - 0.25 * 4) = 5.5
    for forget, rate, target in [(g, None, 11.), (None, beta, 7.), (g, beta, 5.5)]:
        y = _reference_scan(q, k, v, g=forget, beta=rate)
        assert y.flatten().tolist() == pytest.approx([4., target], abs=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="cần GPU bf16")
@pytest.mark.parametrize("name", RECURRENT_ARCHS)
def test_fla_vs_cpu(name):
    pytest.importorskip("fla")
    torch.manual_seed(7)
    cfg = variant_cfg(LMCfg(vocab=64, d_model=128, n_layers=1, n_heads=4), name)
    ref = build_model(cfg).blocks[0].mem
    gpu = copy.deepcopy(ref).cuda()
    x = torch.randn(2, 131, 128, requires_grad=True)
    x_gpu = x.detach().cuda().requires_grad_()
    y = ref(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_gpu = gpu(x_gpu)
    grad = torch.randn_like(y)
    y.backward(grad)
    y_gpu.backward(grad.cuda())
    for a, b in [(y, y_gpu), (x.grad, x_gpu.grad)]:
        assert (b.float().cpu() - a).norm() < 0.06 * a.norm()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gpu.parameters())
