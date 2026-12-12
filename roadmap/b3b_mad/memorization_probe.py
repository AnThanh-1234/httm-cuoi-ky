"""Chẩn đoán vì sao LMM gần như không học được bài memorization của MAD (Bảng 10: 9,7% so với 83,5% của paper).

Dữ liệu tự sinh, cùng định dạng mad-lab (không chạy code mad-lab): đầu vào [k, INSERT] lặp 16 lần, đích [bỏ qua, v] với ánh xạ
k -> v cố định trên toàn bộ dữ liệu; 256 mẫu train, 1.280 val, 1.280 test, vocab 256. Ở vị trí INSERT mô hình phải lấy token k
ngay trước đó rồi tra ra v. Train và chọn epoch theo val bằng đúng hàm train_eval của run_madlab.

Các biến thể (--runs, mỗi phần tử model:epochs:lr[:patch]):
  patch = no_ttl     bộ nhớ không học lúc chạy (lr_cap = 0, M luôn là W0): việc cập nhật bộ nhớ có phá phần đã học không
  patch = conv_rand  conv nhân quả trước bộ nhớ khởi tạo mặc định thay vì đồng nhất: đường lấy token trước có bị chặn không

Chạy:
  python -m roadmap.b3b_mad.memorization_probe --runs lmm:50:1e-3 lmm:200:1e-3 lmm:50:1e-3:conv_rand transformer:50:1e-3
"""
from __future__ import annotations

import argparse
import json
import time
import types

import numpy as np

from roadmap.b3b_mad import run_madlab as R
from roadmap.common import layers
from roadmap.common.env import dump_json
from roadmap.common.fast_memory import FastNeuralMemory

V, L = 256, 32
INS = V - 1


class MemorizationTask:
    task = "memorization"
    vocab = V + 1

    def __init__(self, seed=12345):
        self.kv = np.random.default_rng(seed).integers(0, V - 1, size=V - 1)
        self.train, self.val, self.test = self._make(256, 1), self._make(1280, 2), self._make(1280, 3)

    def _make(self, n, seed):
        k = np.random.default_rng(seed).integers(0, V - 1, size=(n, L // 2))
        x = np.stack([k, np.full_like(k, INS)], -1).reshape(n, L)
        y = np.stack([np.full_like(k, -100), self.kv[k]], -1).reshape(n, L)
        return x, y

    def batches(self, split, B, rng=None):
        x, y = getattr(self, split)
        idx = rng.permutation(len(x)) if rng is not None else np.arange(len(x))
        for i in range(0, len(x), B):
            xb, yb = x[idx[i:i + B]], y[idx[i:i + B]]
            m = yb != -100
            yield xb, np.where(m, yb, 0), m


_ORIG_MEM, _ORIG_CONV = FastNeuralMemory.__init__, layers.CausalDepthwiseConv.__init__


def apply_patch(patch):
    FastNeuralMemory.__init__, layers.CausalDepthwiseConv.__init__ = _ORIG_MEM, _ORIG_CONV
    if patch == "no_ttl":
        def mem_init(self, *a, **k):
            k["lr_cap"] = 0.0
            _ORIG_MEM(self, *a, **k)
        FastNeuralMemory.__init__ = mem_init
    elif patch == "conv_rand":
        def conv_init(self, d, k=4):
            _ORIG_CONV(self, d, k)
            self.conv.reset_parameters()
        layers.CausalDepthwiseConv.__init__ = conv_init
    elif patch:
        raise ValueError(f"không biết patch {patch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["lmm:50:1e-3", "transformer:50:1e-3"])
    ap.add_argument("--out", default="memorization_probe.json")
    a = ap.parse_args()
    task = MemorizationTask()
    results = []
    for spec in a.runs:
        model, epochs, lr, *rest = spec.split(":")
        patch = rest[0] if rest else None
        apply_patch(patch)
        args = types.SimpleNamespace(d_model=128, n_layers=2, heads=4, window=32, n_persist=16, chunk=16, short_chunk=4,
                                     mem_impl="fast", epochs=int(epochs), batch=128, n_val_checks=10)
        t = time.time()
        r, n = R.train_eval(args, model, task, float(lr), 0.0, 0)
        row = dict(run=spec, model=model, epochs=int(epochs), lr=float(lr), patch=patch, params=n,
                   minutes=round((time.time() - t) / 60, 2), **r)
        results.append(row)
        print(json.dumps(row), flush=True)
        dump_json(dict(task="memorization (định dạng mad-lab, tự sinh)", results=results), a.out)
    apply_patch(None)
    print(f"\n{'run':32s} {'val':>7s} {'test':>7s} {'epoch':>6s}")
    for r in results:
        print(f"{r['run']:32s} {100 * r['val']:6.1f}% {100 * r['test']:6.1f}% {r['epoch']:6d}")


if __name__ == "__main__":
    main()
