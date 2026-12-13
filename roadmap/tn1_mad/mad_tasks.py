"""Bộ sinh dữ liệu kiểu MAD (Mechanistic Architecture Design, Poli và cộng sự 2024), dùng cho Bước 3b (đối chiếu Bảng 10).

ĐÂY LÀ BẢN TỰ CÀI theo mô tả tác vụ của MAD, chưa đối chiếu với code chính thức (github.com/athms/mad-lab). Độ dài chuỗi, từ
vựng và cách chấm có thể khác bản gốc, nên KHÔNG so số tuyệt đối với Bảng 10; chỉ so thứ hạng giữa các mô hình. Nếu cần số
so được, thay module này bằng bộ sinh của mad-lab và giữ nguyên run_mad.py.

Các tác vụ truy xuất dùng 8 khoá + 8 giá trị (từ vựng tác vụ 16, như mặc định của MAD), chuỗi 128 token. Đã kiểm tra: Transformer
2 lớp d 64 học được truy xuất trong ngữ cảnh lên 100% sau khoảng 1.200 bước (batch 32); với 16 khoá thì sau 2.500 bước vẫn ở
mức đoán mò, nên đừng tăng số khoá nếu không tăng số bước train.

Mỗi hàm sinh trả về (ids[B, T], target[B, T], mask[B, T]): mô hình đọc ids, phải dự đoán target ở các vị trí mask = True.
Riêng "compression" trả về thêm tokens gốc để giải mã (xem run_mad.py).
"""
from __future__ import annotations

import numpy as np
import torch

# Từ vựng chung cho mọi tác vụ (đủ lớn cho tác vụ ghi nhớ)
PAD, BLANK, COPY, COMPRESS, NOISE0 = 0, 1, 2, 3, 4
N_NOISE = 12
BASE = NOISE0 + N_NOISE           # 16
VOCAB = 1024


def _kv_vocab(n):                 # nửa đầu là khoá, nửa sau là giá trị
    return BASE, BASE + n, BASE + n, BASE + 2 * n


def in_context_recall(rng, B, T=128, n_kv=8, noise_p=0.0):
    """Dãy cặp khoá–giá trị; ánh xạ khoá → giá trị ngẫu nhiên theo từng chuỗi. Chấm ở vị trí giá trị khi khoá đã xuất hiện
    trước đó trong chuỗi. noise_p > 0: chèn token nhiễu giữa các cặp (noisy recall)."""
    k0, k1, v0, v1 = _kv_vocab(n_kv)
    ids = np.full((B, T), PAD, dtype=np.int64)
    tgt = np.zeros((B, T), dtype=np.int64)
    mask = np.zeros((B, T), dtype=bool)
    for b in range(B):
        mapping = rng.permutation(np.arange(v0, v1))[: k1 - k0]
        seen, t = set(), 0
        while t < T - 1:
            if noise_p and rng.random() < noise_p:
                ids[b, t] = NOISE0 + rng.integers(0, N_NOISE)
                t += 1
                continue
            k = int(rng.integers(0, k1 - k0))
            ids[b, t], ids[b, t + 1] = k0 + k, mapping[k]
            if k in seen:
                tgt[b, t] = mapping[k]   # dự đoán token kế tiếp (giá trị) tại vị trí khoá
                mask[b, t] = True
            seen.add(k)
            t += 2
    return ids, tgt, mask


def noisy_recall(rng, B, T=128, n_kv=8):
    return in_context_recall(rng, B, T, n_kv, noise_p=0.3)


def distinct_keys(rng, n, k0, k1, max_len):
    """n khoá (chuỗi 1–max_len token trong [k0, k1)), phân biệt và không khoá nào là tiền tố của khoá khác, để mỗi khoá
    chỉ ứng với một giá trị (tránh nhãn mơ hồ)."""
    keys = []
    while len(keys) < n:
        k = tuple(int(t) for t in rng.integers(k0, k1, size=rng.integers(1, max_len + 1)))
        if all(k[:len(o)] != o and o[:len(k)] != k for o in keys):
            keys.append(k)
    return keys


def fuzzy_recall(rng, B, T=128, n_kv=8, max_len=3):
    """Khoá và giá trị là chuỗi 1–max_len token; chấm mọi token của giá trị khi khoá đã xuất hiện trước đó."""
    k0, k1, v0, v1 = _kv_vocab(n_kv)
    ids = np.full((B, T), PAD, dtype=np.int64)
    tgt = np.zeros((B, T), dtype=np.int64)
    mask = np.zeros((B, T), dtype=bool)
    for b in range(B):
        n_pairs = 8
        keys = distinct_keys(rng, n_pairs, k0, k1, max_len)
        vals = [tuple(rng.integers(v0, v1, size=rng.integers(1, max_len + 1))) for _ in range(n_pairs)]
        seen, t = set(), 0
        while True:
            i = int(rng.integers(0, n_pairs))
            k, v = keys[i], vals[i]
            if t + len(k) + len(v) > T:
                break
            ids[b, t:t + len(k)] = k
            t += len(k)
            for j, tok in enumerate(v):
                ids[b, t + j] = tok
                if i in seen:
                    tgt[b, t + j - 1] = tok
                    mask[b, t + j - 1] = True
            t += len(v)
            seen.add(i)
    return ids, tgt, mask


def selective_copy(rng, B, T=256, n_copy=16, n_tok=16):
    """n_copy token nằm rải rác giữa các token BLANK; sau token COPY, mô hình phải chép lại đúng thứ tự."""
    L = T - n_copy - 1
    ids = np.full((B, T), BLANK, dtype=np.int64)
    tgt = np.zeros((B, T), dtype=np.int64)
    mask = np.zeros((B, T), dtype=bool)
    for b in range(B):
        toks = rng.integers(BASE, BASE + n_tok, size=n_copy)
        pos = np.sort(rng.choice(L, size=n_copy, replace=False))
        ids[b, pos] = toks
        ids[b, L] = COPY
        ids[b, L + 1:] = toks          # tại COPY dự đoán toks[0], tại toks[i] dự đoán toks[i+1]
        tgt[b, L:L + n_copy] = toks
        mask[b, L:L + n_copy] = True
    return ids, tgt, mask


def compression(rng, B, T=32, n_tok=16):
    """Chuỗi ngẫu nhiên rồi token COMPRESS. Trạng thái ẩn tại COMPRESS được giải mã (bằng một MLP nhỏ) thành toàn bộ chuỗi."""
    toks = rng.integers(BASE, BASE + n_tok, size=(B, T - 1))
    ids = np.concatenate([toks, np.full((B, 1), COMPRESS)], 1)
    return ids, toks, None


class Memorization:
    """Ánh xạ khoá → giá trị cố định cho TOÀN BỘ dữ liệu (không đổi theo chuỗi): mô hình phải ghi nhớ vào trọng số."""

    def __init__(self, n_keys=256, seed=1234):
        r = np.random.default_rng(seed)
        self.k0, self.v0, self.n = BASE, BASE + n_keys, n_keys
        self.mapping = self.v0 + r.permutation(n_keys)

    def __call__(self, rng, B, T=32):
        ids = np.zeros((B, T), dtype=np.int64)
        tgt = np.zeros((B, T), dtype=np.int64)
        mask = np.zeros((B, T), dtype=bool)
        k = rng.integers(0, self.n, size=(B, T // 2))
        ids[:, 0::2] = self.k0 + k
        ids[:, 1::2] = self.mapping[k]
        tgt[:, 0::2] = self.mapping[k]
        mask[:, 0::2] = True
        return ids, tgt, mask


TASKS = {
    "compression": compression,
    "in_context_recall": in_context_recall,
    "noisy_recall": noisy_recall,
    "fuzzy_recall": fuzzy_recall,
    "selective_copy": selective_copy,
    "memorization": Memorization(),
}

# Bộ v2: giữ nguyên các tác vụ truy xuất/nén, chỉnh selective_copy T=192 (gấp 12x window 16)
# và tăng memorization lên 2.048 cặp khoá–giá trị (tránh trần 100% ở mọi mô hình, sát Bảng 10 ~81–84%).
VOCAB_V2 = 4200
TASKS_V2 = {
    "compression": compression,
    "in_context_recall": in_context_recall,
    "noisy_recall": noisy_recall,
    "fuzzy_recall": fuzzy_recall,
    "selective_copy": lambda rng, B: selective_copy(rng, B, T=192, n_copy=16, n_tok=16),
    "memorization": Memorization(n_keys=2048, seed=1234),
}


def to_torch(*arrs, device="cpu"):
    return [None if a is None else torch.as_tensor(a, device=device) for a in arrs]
