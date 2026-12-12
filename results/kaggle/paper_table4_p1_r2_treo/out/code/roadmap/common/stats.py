"""Thống kê dùng chung: khoảng tin cậy bootstrap và so sánh theo cặp trên cùng mẫu test."""
from __future__ import annotations

import numpy as np


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [0.0, 0.0]
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def paired_diff(a, b, n=2000, seed=0):
    """a, b: kết quả 0/1 (hoặc số thực) trên CÙNG các mẫu. Trả về hiệu trung bình a − b, CI 95% và kết luận."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    d = a - b
    lo, hi = boot_ci(d, n, seed)
    verdict = "hơn" if lo > 0 else ("thua" if hi < 0 else "ngang")
    return dict(diff=float(d.mean()), ci=[lo, hi], verdict=verdict)
