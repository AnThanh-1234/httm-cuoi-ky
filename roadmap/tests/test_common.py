"""Kiểm tra phần dùng chung của lộ trình. Chạy: python -m pytest roadmap/tests -q"""
import pytest
import torch
import torch.nn.functional as F

from roadmap.common import env  # noqa: F401
from roadmap.common.layers import SWA, rope
from roadmap.common.models import ARCHS, LMCfg, MemCfg, build_model, variant_cfg
from roadmap.common.stats import paired_diff


def _swa_reference(m: SWA, x, P):
    """Attention đầy đủ với mask tường minh: token tiền tố luôn thấy được; phần chính chỉ thấy W token gần nhất (nhân quả)."""
    B, T, D = x.shape
    q, k, v = m.qkv(x).view(B, T, 3, m.h, D // m.h).permute(2, 0, 3, 1, 4)
    q, k = rope(q), rope(k)
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None]
    causal = j <= i
    pre = j < P
    win = (i - j < m.w) & (j >= P)
    mask = causal & (pre | win)
    mask[:P] = causal[:P] & pre[:P]  # token tiền tố chỉ nhìn nhau
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
    return m.o(y.transpose(1, 2).reshape(B, T, D))


@pytest.mark.parametrize("P,T", [(0, 37), (3, 37), (4, 64)])
def test_swa_matches_reference(P, T):
    torch.manual_seed(0)
    m = SWA(16, 2, 8)
    x = torch.randn(2, T, 16)
    assert torch.allclose(m(x, P), _swa_reference(m, x, P), atol=1e-5)


VARIANTS = ["transformer", "swa", "lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay", "lmm_nopersist",
            "lmm_d3", "mal", "mag", "mac_lm", "ttt_lmm", "ttt_mal", "tttmlp_lmm"]


@pytest.mark.parametrize("name", VARIANTS)
def test_variants_forward_backward(name):
    base = LMCfg(vocab=50, d_model=32, n_layers=2, n_heads=2, window=8, n_persist=4, n_longterm=4,
                 mem=MemCfg(heads=2, conv=True))
    m = build_model(variant_cfg(base, name))
    out = m(torch.randint(0, 50, (2, 40)))
    assert out.shape == (2, 40, 50) and torch.isfinite(out).all()
    out.float().logsumexp(-1).mean().backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None and not n.endswith("freqs")]
    assert not missing, missing


def test_variant_names():
    base = LMCfg(vocab=10, mem=MemCfg(conv=True), n_persist=8)
    c = variant_cfg(base, "ttt_lmm_nopersist")
    assert c.mem.kind == "ttt_linear" and c.arch == "lmm" and c.n_persist == 0
    assert variant_cfg(base, "lmm_d4").mem.depth == 4
    assert set(ARCHS) >= {"lmm", "mal", "mag", "mac_lm"}
    with pytest.raises(ValueError):
        variant_cfg(base, "lmm_xyz")


def test_paired_diff():
    r = paired_diff([1] * 50 + [0] * 50, [0] * 100)
    assert r["verdict"] == "hơn" and abs(r["diff"] - 0.5) < 1e-9
