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
    from roadmap.tn3_mad import mad_tasks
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
