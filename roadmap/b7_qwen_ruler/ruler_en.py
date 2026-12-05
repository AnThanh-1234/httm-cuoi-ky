"""Bộ sinh S-NIAH tiếng Anh theo mẫu của RULER (Hsieh và cộng sự 2024), dùng cho Bước 7.

Paper Titans (Bảng 2) dùng ba tác vụ S-NIAH của RULER. Ở đây sinh lại theo mẫu câu của RULER:
  s1   niah_single_1: haystack là câu nhiễu lặp lại, giá trị là số 7 chữ số
  s2   niah_single_2: haystack là văn bản thật (essay), giá trị là số 7 chữ số
  s3   niah_single_3: haystack là văn bản thật, giá trị là UUID
  mk1  niah_multikey_1: như s2 nhưng có thêm 3 kim nhiễu với khoá khác (không có trong Bảng 2, dùng để kiểm tra thêm)

Mẫu câu (theo RULER):
  mở đầu  "Some special magic numbers are hidden within the following text. Make sure to memorize it. I will quiz you
           about the numbers afterwards."
  kim     "One of the special magic numbers for {key} is: {value}."
  câu hỏi "What is the special magic number for {key} mentioned in the provided text? The special magic number for {key}
           mentioned in the provided text is"
Câu hỏi kết thúc bằng phần đầu của câu trả lời, nên mô hình base (chưa instruct) cũng chỉ cần nối tiếp bằng đáp án.

Khác RULER:
  - Haystack essay của RULER là các bài của Paul Graham. Ở đây mặc định dùng WikiText-103 (`Salesforce/wikitext`), hoặc
    một file văn bản bất kỳ (--essay_file). Khi chạy smoke dùng đoạn văn có sẵn trong file này.
  - Khoá là cặp tính từ-danh từ lấy từ danh sách cố định, chia đôi: nửa cho train, nửa cho test (RULER dùng từ ngẫu nhiên).
  - Kim được chèn ở ranh giới token (RULER chèn ở ranh giới câu).
"""
from __future__ import annotations

import uuid

import numpy as np

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
FALLBACK_ESSAY = (
    "The best way to get startup ideas is not to try to think of them. Instead you should look for problems, preferably "
    "problems you have yourself. The very best ideas tend to have three things in common: they are something the founders "
    "themselves want, that they themselves can build, and that few others realize are worth doing. Many cities were built "
    "near rivers because water made trade and farming easier. Over centuries, the roads that connected these cities grew "
    "into networks that carried people, goods and ideas across whole continents. Writing is a way of thinking, and a "
    "draft often shows the writer what they actually believe. Scientists test their ideas against careful observation, "
    "and a single surprising result can change how a whole field sees the world. ")

ADJ = ["abundant", "brave", "calm", "dusty", "eager", "fancy", "gentle", "hollow", "icy", "jolly", "keen", "lively",
       "mighty", "narrow", "odd", "proud", "quiet", "rapid", "silent", "tidy", "vast", "wild", "young", "zealous",
       "bitter", "crisp", "faint", "grand", "humble", "loyal", "mellow", "noble"]
NOUN = ["mattress", "lantern", "harbor", "violin", "meadow", "pencil", "glacier", "falcon", "teapot", "canyon", "ribbon",
        "orchard", "compass", "blanket", "tunnel", "pebble", "island", "garden", "rocket", "saddle", "window", "anchor",
        "basket", "castle", "feather", "hammer", "jacket", "kettle", "ladder", "mirror", "needle", "parrot"]

TASKS = ["s1", "s2", "s3", "mk1"]
N_DISTRACT = {"s1": 0, "s2": 0, "s3": 0, "mk1": 3}


def keys_for(split: str):
    """Train dùng nửa đầu danh sách tính từ, test/val dùng nửa sau, nên khoá lúc test chưa từng xuất hiện khi train."""
    half = len(ADJ) // 2
    adj = ADJ[:half] if split == "train" else ADJ[half:]
    return [f"{a}-{n}" for a in adj for n in NOUN]


def make_value(task: str, rng) -> str:
    if task == "s3":
        return str(uuid.UUID(bytes=rng.bytes(16), version=4))
    return str(int(rng.integers(1_000_000, 10_000_000)))


def texts(task: str):
    kind = "uuid" if task == "s3" else "number"
    intro = (f"Some special magic {kind}s are hidden within the following text. Make sure to memorize it. "
             f"I will quiz you about the {kind}s afterwards.\n")
    needle = " One of the special magic {kind}s for {key} is: {value}. "
    query = ("\nWhat is the special magic {kind} for {key} mentioned in the provided text? "
             "The special magic {kind} for {key} mentioned in the provided text is")
    return kind, intro, needle, query


class RulerGen:
    """Sinh mẫu S-NIAH có độ dài ngữ cảnh đúng `L` token (không tính câu hỏi).

    `encode(str) -> list[int]`. `essay_tokens`: dict split -> mảng token văn bản thật (train lấy từ split train, test/val từ
    split khác), để haystack lúc test chưa từng được nhìn thấy khi train adapter.
    """

    def __init__(self, encode, essay_tokens: dict):
        self.encode = encode
        self.essay = {k: np.asarray(v, dtype=np.int64) for k, v in essay_tokens.items()}
        self.noise = np.asarray(encode(NOISE), dtype=np.int64)

    def _hay(self, task, n, rng, split):
        if task == "s1":
            off = int(rng.integers(0, len(self.noise)))
            return np.resize(np.roll(self.noise, -off), n)
        src = self.essay["train" if split == "train" else "test"]
        if len(src) <= n:
            return np.resize(src, n)
        s = int(rng.integers(0, len(src) - n))
        return src[s:s + n]

    def sample(self, task: str, L: int, rng, split: str = "test", n_cands: int = 4, depth: float | None = None):
        kind, intro, needle_t, query_t = texts(task)
        keys = keys_for(split)
        k = 1 + N_DISTRACT[task]
        chosen = [keys[i] for i in rng.choice(len(keys), size=k, replace=False)]
        vals = []
        while len(vals) < k:
            v = make_value(task, rng)
            if v not in vals:
                vals.append(v)
        intro_ids = np.asarray(self.encode(intro), dtype=np.int64)
        needles = [np.asarray(self.encode(needle_t.format(kind=kind, key=chosen[i], value=vals[i])), dtype=np.int64)
                   for i in range(k)]
        H = L - len(intro_ids) - sum(len(x) for x in needles)
        assert H > 0, f"L={L} quá ngắn"
        hay = self._hay(task, H, rng, split)
        # kim chính (chỉ số 0) đặt ở độ sâu `depth` (0 = đầu, 1 = cuối); kim nhiễu đặt ngẫu nhiên
        d0 = float(rng.random()) if depth is None else float(depth)
        cuts = [int(round(d0 * H))] + [int(rng.integers(0, H + 1)) for _ in range(k - 1)]
        order = np.argsort(cuts, kind="stable")
        parts, prev = [intro_ids], 0
        for i in order:
            parts += [hay[prev:cuts[i]], needles[i]]
            prev = cuts[i]
        parts.append(hay[prev:])
        ctx = np.concatenate(parts)
        assert len(ctx) == L
        gold = vals[0]
        cands = [gold] + vals[1:]
        while len(cands) < n_cands:
            v = make_value(task, rng)
            if v not in cands:
                cands.append(v)
        cands = cands[:n_cands]
        rng.shuffle(cands)
        prompt = query_t.format(kind=kind, key=chosen[0])
        return dict(task=task, L=L, ctx=ctx.tolist(), prompt=prompt, gold=gold, candidates=cands, key=chosen[0],
                    depth=d0)


def load_essay_tokens(encode, source: str, essay_file: str | None = None, max_chars: int = 20_000_000):
    """Trả về {"train": token, "test": token}. source: wikitext | file | fallback."""
    if source == "fallback":
        t = encode(FALLBACK_ESSAY * 40)
        return {"train": t, "test": t}
    if source == "file":
        text = open(essay_file, encoding="utf-8").read()[:max_chars]
        cut = int(len(text) * 0.9)
        return {"train": encode(text[:cut]), "test": encode(text[cut:])}
    from datasets import load_dataset
    out = {}
    for split, hf_split in (("train", "train"), ("test", "test")):
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=hf_split)
        buf, n = [], 0
        for row in ds:
            line = row["text"]
            if line.strip() and not line.strip().startswith("="):
                buf.append(line.strip())
                n += len(line)
                if n > (max_chars if split == "train" else max_chars // 10):
                    break
        out[split] = encode(" ".join(buf))
    return out
