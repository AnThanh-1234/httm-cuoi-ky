"""Dữ liệu S-NIAH tổng hợp của Bước A (chép từ notebooks/src/titans_sniah_mechanism.py, tham số hoá theo cửa sổ attention).

Từ vựng: token đặc biệt, 64 token khoá, 256 "từ" cho văn bản, 16 token nhiễu, 10 chữ số, 16 ký tự hex (VOCAB = 384).
- Needle: `NEEDLE KEY k1 k2 VAL v1 … vm END`. Câu hỏi cuối chuỗi: `QUERY KEY k1 k2 VAL`, mô hình phải sinh `v1 … vm`.
- pk: haystack là một câu nhiễu lặp lại (như "The grass is green…" của RULER), giá trị 5 chữ số.
- n:  haystack là văn bản sinh từ xích Markov trên 256 từ, giá trị 7 chữ số.
- w:  cùng haystack văn bản, giá trị 8 ký tự hex (giống UUID).
- mk: như n nhưng có 4 needle khác khoá; câu hỏi chọn một khoá, 3 needle còn lại là nhiễu cạnh tranh.
Needle luôn nằm trước `2·window` token cuối, nên attention cục bộ không nhìn thấy nó.
"""
from __future__ import annotations

import numpy as np
import torch

PAD, NEEDLE, KEYM, VALM, QUERY, END = range(6)
KEY0, NKEY = 16, 64
WORD0, NWORD = KEY0 + NKEY, 256
NOISE0, NNOISE = WORD0 + NWORD, 16
DIG0, HEX0 = NOISE0 + NNOISE, NOISE0 + NNOISE + 10
VOCAB = 384
VALUE_SPEC = {"pk": (DIG0, 10, 5), "n": (DIG0, 10, 7), "w": (HEX0, 16, 8), "mk": (DIG0, 10, 7)}
N_NEEDLES = {"pk": 1, "n": 1, "w": 1, "mk": 4}
NOISE_SENT = np.arange(NOISE0, NOISE0 + NNOISE)
TASKS = ["pk", "n", "w", "mk"]


def build_essay(n_tokens, seed=7):
    """Văn bản giả: xích Markov bậc 1, mỗi từ có 8 từ kế tiếp với xác suất kiểu Zipf (cố định theo seed)."""
    r = np.random.default_rng(seed)
    succ = r.integers(0, NWORD, size=(NWORD, 8))
    p = 1.0 / np.arange(1, 9)
    p /= p.sum()
    choice = r.choice(8, size=n_tokens, p=p)
    out = np.empty(n_tokens, dtype=np.int64)
    w = 0
    for i in range(n_tokens):
        w = succ[w, choice[i]]
        out[i] = w
    return out + WORD0


class SniahSynth:
    def __init__(self, window: int, essay_tokens: int = 4_000_000):
        self.window = window
        self.essay = build_essay(essay_tokens)

    def sample(self, task, L, rng):
        """Trả về (ids[L], answer_mask[L], depth). answer_mask đánh dấu vị trí token đáp án (dịch 1 như LM)."""
        v0, nv, vlen = VALUE_SPEC[task]
        k = N_NEEDLES[task]
        keys = set()
        while len(keys) < k:
            keys.add(tuple(rng.integers(KEY0, KEY0 + NKEY, size=2)))
        keys = list(keys)
        vals = [rng.integers(v0, v0 + nv, size=vlen) for _ in range(k)]
        tgt = int(rng.integers(0, k))
        query = np.array([QUERY, KEYM, *keys[tgt], VALM])
        answer = vals[tgt]
        H = L - (len(query) + vlen + 1)
        if task == "pk":
            hay = np.resize(NOISE_SENT, H)
        else:
            s = int(rng.integers(0, len(self.essay) - H))
            hay = self.essay[s:s + H].copy()
        needles = [np.array([NEEDLE, KEYM, *keys[i], VALM, *vals[i], END]) for i in range(k)]
        nl = len(needles[0])
        limit = H - 2 * self.window - nl
        assert limit > k * nl, f"L={L} quá ngắn so với cửa sổ {self.window}"
        while True:
            pos = np.sort(rng.integers(0, limit, size=k))
            if k == 1 or np.all(np.diff(pos) > nl):
                break
        order = rng.permutation(k)
        for p, i in zip(pos, order):
            hay[p:p + nl] = needles[i]
        ids = np.concatenate([hay, query, answer, [END]])
        mask = np.zeros(L, dtype=bool)
        a0 = H + len(query)
        mask[a0:a0 + vlen] = True
        depth = float(pos[list(order).index(tgt)] / max(1, limit))
        return ids, mask, depth

    def batch(self, tasks, L, rng):
        out = [self.sample(t, L, rng) for t in tasks]
        ids = torch.tensor(np.stack([o[0] for o in out]))
        mask = torch.tensor(np.stack([o[1] for o in out]))
        return ids, mask, [o[2] for o in out]
