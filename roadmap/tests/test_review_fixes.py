"""Test cho các sửa theo REVIEW_COMMIT_697c799.md."""
from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch

from roadmap.common import env  # noqa: F401  (áp bản vá, thêm web/reference vào sys.path)
from roadmap.common.titans_patch import DecayCap


def test_decaycap_fp16_finite():
    x = torch.linspace(-30, 30, 101).half()
    for cap in (0.0, 0.002, 1.0):
        y = DecayCap(cap)(x)
        assert y.dtype == torch.float16
        assert torch.isfinite(y).all(), cap


def test_fuzzy_recall_keys_unambiguous():
    from roadmap.b3b_mad import mad_tasks
    k0, k1, _, _ = mad_tasks._kv_vocab(8)
    rng = np.random.default_rng(0)
    for _ in range(200):
        keys = mad_tasks.distinct_keys(rng, 8, k0, k1, 3)
        assert len(set(keys)) == 8
        for i, a in enumerate(keys):
            for j, b in enumerate(keys):
                if i != j:
                    assert a[:len(b)] != b, (a, b)
    for seed in range(10):
        _, _, mask = mad_tasks.fuzzy_recall(np.random.default_rng(seed), 4)
        assert mask.any()


transformers = pytest.importorskip("transformers")


def _tiny():
    from roadmap.b7_qwen_ruler import qwen_ruler as q
    a = argparse.Namespace(smoke=True, model="", dtype="float32", max_full=32768)
    lm, enc, dec, _ = q.load_backbone(a)
    return q, a, lm, enc, dec


def test_b7_backbone_frozen():
    _, _, lm, _, _ = _tiny()
    assert not any(p.requires_grad for p in lm.parameters())


def test_b7_full_eval_kv_cache_matches_engine():
    """full_eval dùng KV cache phải cho cùng điểm với Engine.score('full') của web (tính lại toàn chuỗi mỗi ứng viên),
    và chuỗi sinh tham lam phải trùng với greedy không cache."""
    import memlm
    q, a, lm, enc, dec = _tiny()
    gen = q.RulerGen(enc, q.load_essay_tokens(enc, "fallback"))
    eng = memlm.Engine(lm, enc, dec, {}, q.DEVICE)
    for t, seed in (("s1", 1), ("s3", 2), ("s2", 3)):
        it = gen.sample(t, 512, np.random.default_rng(seed), "test", 4)
        s, g = q.full_eval(lm, enc, dec, it, a, 6)
        rows = eng.score("full", it["prompt"], [" " + c for c in it["candidates"]], None, context_ids=it["ctx"], mean=True)
        ref = {r["candidate"].strip(): r["logp_mean"] for r in rows}
        np.testing.assert_allclose(s, [ref[c] for c in it["candidates"]], atol=1e-4)
        ids = it["ctx"] + enc(it["prompt"].rstrip())
        out = []
        with torch.no_grad():
            for _ in range(6):
                nxt = int(lm(input_ids=torch.tensor([ids + out])).logits[0, -1].argmax())
                out.append(nxt)
        assert g == dec(out)
