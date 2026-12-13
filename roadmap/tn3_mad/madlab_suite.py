"""Bảng 10: dữ liệu MAD sinh bằng CODE CHÍNH THỨC mad-lab (github.com/athms/mad-lab, commit 0f49a45), cấu hình "baseline"
của từng tác vụ (configs/tasks/*.yml) và giao thức train của mad-lab:
- tập train CỐ ĐỊNH num_train_examples mẫu (12.800; memorization 256), tập test 1.280 mẫu sinh với is_training=False;
- thêm tập VAL 1.280 mẫu (sinh như test, seed khác) để chọn epoch và lr × wd; test chỉ dùng để báo cáo (mad-lab gốc chọn
  theo chính tập test, ở đây tách ra để tránh rò rỉ);
- lúc train, các tác vụ truy xuất học dự đoán mọi token kế tiếp (mad-lab trả về inputs dịch 1 làm target), lúc test chỉ chấm
  các vị trí trả lời (target khác -100); compression dùng khung autoencoder (lấy trạng thái cuối, giải mã cả chuỗi);
- batch 128, 200 epoch, quét lr {1e-4, 5e-4, 1e-3} × weight decay {0, 0,1} (make_benchmark_mad_configs).

Paper Titans báo điểm trung bình trên mọi mức độ khó (baseline + "changes"); ở đây mặc định chỉ chạy mức baseline để vừa
GPU Kaggle (đặt --levels all để chạy đủ).

Cần mad-lab trong sys.path: `git clone https://github.com/athms/mad-lab` rồi đặt MADLAB_DIR (mặc định ./mad-lab).
"""
from __future__ import annotations

import os
import sys

import numpy as np

# cấu hình baseline + changes chép từ mad-lab/configs/tasks/*.yml
CONFIGS = {
    "compression": dict(fn="generate_compression_instance", base=dict(vocab_size=16, seq_len=32, num_train_examples=12800),
                        changes=dict(vocab_size=[32, 64, 128], seq_len=[64, 128, 256],
                                     num_train_examples=[6400, 3200, 1600, 800])),
    "in_context_recall": dict(fn="generate_in_context_recall_instance",
                              base=dict(vocab_size=16, seq_len=128, num_train_examples=12800,
                                        multi_query=True, noise_vocab_size=0),
                              changes=dict(vocab_size=[32, 64, 128], seq_len=[256, 512, 1024],
                                           num_train_examples=[6400, 3200, 1600, 800])),
    "noisy_recall": dict(fn="generate_noisy_in_context_recall_instance",
                         base=dict(vocab_size=32, noise_vocab_size=16, seq_len=128, num_train_examples=12800,
                                   multi_query=True, frac_noise=0.2),
                         changes=dict(vocab_size=[48, 80, 144], seq_len=[256, 512, 1024],
                                      num_train_examples=[6400, 3200, 1600, 800], frac_noise=[0.4, 0.6, 0.8])),
    "fuzzy_recall": dict(fn="generate_fuzzy_in_context_recall_instance",
                         base=dict(vocab_size=16, seq_len=128, num_train_examples=12800, multi_query=True,
                                   k_motif_size=3, v_motif_size=3),
                         changes=dict(vocab_size=[32, 64, 128], seq_len=[256, 512, 1024],
                                      num_train_examples=[6400, 3200, 1600, 800])),
    "selective_copy": dict(fn="generate_selective_copying_instance",
                           base=dict(vocab_size=16, seq_len=256, num_tokens_to_copy=16, num_train_examples=12800),
                           changes=dict(vocab_size=[32, 64, 128], seq_len=[512, 1024],
                                        num_train_examples=[6400, 3200, 1600, 800], num_tokens_to_copy=[32, 64, 96])),
    "memorization": dict(fn="generate_memorization_instance", base=dict(vocab_size=256, seq_len=32, num_train_examples=256),
                         changes=dict(vocab_size=[512, 1024, 2048, 4096, 8192])),
}
NUM_TEST = 1280
LRS, WDS = [1e-4, 5e-4, 1e-3], [0.0, 0.1]


def import_madlab():
    d = os.environ.get("MADLAB_DIR", "mad-lab")
    if d not in sys.path:
        sys.path.insert(0, d)
    from mad.data import instances  # noqa: E402
    return instances


def levels(task: str, which: str = "baseline"):
    """Danh sách cấu hình: baseline, hoặc baseline + mỗi thay đổi một tham số (đúng cách make_benchmark_mad_configs)."""
    c = CONFIGS[task]
    out = [dict(c["base"])]
    if which == "all":
        for k, vs in c["changes"].items():
            for v in vs:
                out.append({**c["base"], k: v})
    return out


class MadlabTask:
    """Tập train/test cố định của một cấu hình. train: (ids, tgt, mask) với mask = tgt != -100."""

    def __init__(self, task: str, cfg: dict, seed: int = 12345):
        inst = import_madlab()
        fn = getattr(inst, CONFIGS[task]["fn"])
        self.task, self.cfg = task, cfg
        kw = {k: v for k, v in cfg.items() if k != "num_train_examples"}
        if task == "memorization":
            kw["kv_map"] = inst.generate_kv_map(vocab_size=cfg["vocab_size"] - 1, k_motif_size=1, v_motif_size=1, seed=seed)
        rng_tr, rng_te, rng_va = (np.random.default_rng(seed + i) for i in range(3))
        self.train = self._make(fn, kw, cfg["num_train_examples"], rng_tr, True)
        self.test = self._make(fn, kw, NUM_TEST, rng_te, False)
        self.val = self._make(fn, kw, NUM_TEST, rng_va, False)
        self.vocab = cfg["vocab_size"] + (1 if task == "memorization" else 0)

    @staticmethod
    def _make(fn, kw, n, rng, is_training):
        xs, ys = zip(*(fn(rng=rng, is_training=is_training, **kw) for _ in range(n)))
        x, y = np.stack(xs).astype(np.int64), np.stack(ys).astype(np.int64)
        return x, y

    def batches(self, split: str, B: int, rng=None):
        x, y = {"train": self.train, "val": self.val, "test": self.test}[split]
        idx = rng.permutation(len(x)) if rng is not None else np.arange(len(x))
        for i in range(0, len(x), B):
            j = idx[i:i + B]
            xb, yb = x[j], y[j]
            mask = yb != -100
            yield xb, np.where(mask, yb, 0), mask
