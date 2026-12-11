"""Bảng 2: S-NIAH của RULER (PK, N, W) zero-shot trên checkpoint pretrain, độ dài 2K, 4K, 8K, 16K.

Dữ liệu theo RULER: S-NIAH-PK = niah_single_1 (haystack là câu nhiễu lặp lại, giá trị 7 chữ số), S-NIAH-N = niah_single_2
(haystack là essay Paul Graham, giá trị 7 chữ số), S-NIAH-W = niah_single_3 (essay, giá trị UUID). Mẫu câu lấy từ
roadmap/b7_qwen_ruler/ruler_en.py (đã chép đúng câu mở đầu, kim, câu hỏi của RULER). Essay Paul Graham lấy từ repo
gkamradt/LLMTest_NeedleInAHaystack (bộ essay mà RULER và NIAH gốc dùng).

Chấm: RULER sinh greedy rồi kiểm tra giá trị có trong đầu ra. Ở đây chấm "greedy exact match" bằng một lượt forward duy nhất
(teacher forcing): đúng khi argmax tại mọi vị trí của đáp án đều trùng token đáp án, tức greedy sinh ra đúng giá trị ngay sau
câu hỏi. Chặt hơn RULER một chút (RULER chấp nhận giá trị xuất hiện ở bất kỳ đâu trong đầu ra) nhưng rẻ hơn hàng chục lần.

Chạy:
  python -m roadmap.paper_eval.ruler_sniah --ckpts out/run_mal/ckpt.pt --tokenizer data/fineweb/tokenizer.json --n 50
  python -m roadmap.paper_eval.ruler_sniah --smoke
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from roadmap.b7_qwen_ruler.ruler_en import RulerGen
from roadmap.common.env import DEVICE, dump_json
from roadmap.common.stats import boot_ci
from roadmap.common.tokenization import encode_pair

PG_ZIP = "https://github.com/gkamradt/LLMTest_NeedleInAHaystack/archive/refs/heads/main.zip"
TASKS = {"pk": "s1", "n": "s2", "w": "s3"}


def load_pg_essays(cache: Path) -> str:
    f = cache / "paul_graham_essays.txt"
    if not f.exists():
        cache.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(PG_ZIP, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = sorted(n for n in z.namelist() if "PaulGrahamEssays/" in n and n.endswith(".txt"))
            assert names, "zip không có PaulGrahamEssays/*.txt"
            f.write_text("\n\n".join(z.read(n).decode("utf-8", "ignore") for n in names), encoding="utf-8")
    return f.read_text(encoding="utf-8")


@torch.no_grad()
def score(model, seqs, n_ans, batch_tokens, pad_id=0):
    """seqs: list mảng token (đã gồm đáp án ở cuối), độ dài có thể khác nhau; n_ans: số token đáp án. Trả về list 0/1.
    Gộp batch bằng cách ĐỆM PHẢI tới chuỗi dài nhất: mô hình nhân quả nên token đệm phía sau không ảnh hưởng vị trí trước
    nó, và không cắt mất phần đầu ngữ cảnh (kim đặt ở độ sâu 0 vẫn còn nguyên)."""
    out = []
    L = max(len(s) for s in seqs)
    bs = max(1, batch_tokens // L)
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        Lb = max(len(s) for s in chunk)
        x = torch.full((len(chunk), Lb), pad_id, dtype=torch.long)
        for r, s in enumerate(chunk):
            x[r, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64))
        x = x.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(x[:, :-1])
        for r, s in enumerate(chunk):
            n, k = len(s), n_ans[i + r]
            pred = logits[r, n - 1 - k:n - 1].argmax(-1)      # logits[j] dự đoán token j + 1
            out.append(float((pred == x[r, n - k:n]).all()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=[])
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--lens", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--n", type=int, default=50, help="số mẫu mỗi (tác vụ, độ dài)")
    ap.add_argument("--batch_tokens", type=int, default=65536)
    ap.add_argument("--cache", default="/tmp/ruler_cache")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from roadmap.b4_pretrain.eval_ppl_length import load_model

    if a.smoke:
        from roadmap.b4_pretrain.prepare_data import load_hf_tokenizer
        from roadmap.common.models import LMCfg, MemCfg, build_model
        tok, _ = load_hf_tokenizer("llama2")
        m = build_model(LMCfg(vocab=tok.get_vocab_size(), arch="mal", d_model=32, n_layers=1, n_heads=2, window=16,
                              mem=MemCfg(heads=2, impl="fast", conv=True))).to(DEVICE).eval()
        models = {"smoke": m}
        a.lens, a.n = [512, 1024], 3
    else:
        tok = Tokenizer.from_file(a.tokenizer)
        models = {}
        for p in a.ckpts:
            m, ck = load_model(p)
            models[ck["args"]["model"]] = m
    bos = tok.token_to_id("<s>") or 1

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    essay = enc(load_pg_essays(Path(a.cache)))
    gen = RulerGen(enc, {"train": essay, "test": essay})
    print(f"essay Paul Graham: {len(essay)} token", flush=True)

    samples = {}
    for t in a.tasks:
        for L in a.lens:
            rng = np.random.default_rng(1000 + 10 * list(TASKS).index(t) + a.lens.index(L))
            seqs, n_ans = [], []
            for _ in range(a.n):
                ex = gen.sample(TASKS[t], L, rng, "test")
                q, ans = encode_pair(enc, ex["prompt"], " " + ex["gold"])
                if not ans:
                    raise ValueError("Đáp án RULER không có token để chấm.")
                seqs.append(np.array([bos] + ex["ctx"] + q + ans, dtype=np.int64))
                n_ans.append(len(ans))
            samples[(t, L)] = (seqs, n_ans)          # giữ nguyên độ dài từng mẫu; score() đệm phải khi gộp batch

    summary, t0 = {}, time.time()
    for name, m in models.items():
        summary[name] = {}
        for (t, L), (seqs, n_ans) in samples.items():
            hits = score(m, seqs, n_ans, a.batch_tokens)
            mu, (lo, hi) = float(np.mean(hits)), boot_ci(hits)
            summary[name][f"{t}@{L}"] = dict(em=100 * mu, ci=[100 * lo, 100 * hi], n=len(hits))
            print(f"  {name:12s} S-NIAH-{t.upper():2s} {L:6d}: {100 * mu:5.1f}%", flush=True)
    out = Path(a.out) if a.out else Path("ruler_sniah.json")
    dump_json(dict(paper_ref="Bảng 2 (bản PDF NeurIPS), RULER S-NIAH zero-shot", config=vars(a), minutes=(time.time() - t0) / 60,
                   summary=summary), out)


if __name__ == "__main__":
    main()
