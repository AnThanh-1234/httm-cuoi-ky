"""Bước 4a: chuẩn bị dữ liệu pretrain và tokenizer.

Nguồn (--source):
  wiki_vi      Wikipedia tiếng Việt (HF `wikimedia/wikipedia`, cấu hình `20231101.vi`). Phương án chính, hợp đề tài.
  fineweb_edu  FineWeb-Edu (HF `HuggingFaceFW/fineweb-edu`, `sample-10BT`), giống dữ liệu Bảng 1 của paper.
  pile_unc     `monology/pile-uncopyrighted`, gần dữ liệu Hình 3 của paper (bản gốc The Pile không còn phân phối).
  text_dir     các file .txt trong --text_dir (mỗi file một tài liệu).
  synthetic    văn bản giả sinh ngẫu nhiên, chỉ để chạy thử (--smoke).
--mix_en_frac > 0: trộn thêm tài liệu FineWeb-Edu tiếng Anh để tokenizer có tiếng Anh (cần nếu định làm Bước 6, BABILong).

Đầu ra trong --out:
  tokenizer.json   BPE byte-level, mặc định 16K từ (không dùng tokenizer Qwen 151K vì sẽ chiếm phần lớn tham số mô hình nhỏ)
  train.bin        token uint16 nối liền, mỗi tài liệu kết thúc bằng <|eos|>
  val.bin          khoảng 0,5% tài liệu (chọn theo hash, ổn định)
  long_val.bin + long_val.json   các tài liệu val dài ≥ --long_min token (dùng đo perplexity theo độ dài, Hình 3)
  meta.json

Chạy:
  python -m roadmap.b4_pretrain.prepare_data --source wiki_vi --max_tokens 300000000 --out data/wiki_vi
  python -m roadmap.b4_pretrain.prepare_data --source wiki_vi --mix_en_frac 0.2 --out data/wiki_vi_en
  python -m roadmap.b4_pretrain.prepare_data --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from roadmap.common.env import default_out

EOS, PAD = "<|eos|>", "<|pad|>"


def iter_source(name, text_dir=None, seed=0):
    if name == "synthetic":
        r = np.random.default_rng(seed)
        syll = ["ba", "ca", "da", "ma", "na", "la", "ta", "xin", "chào", "việt", "nam", "học", "máy", "bộ", "nhớ",
                "dài", "hạn", "the", "memory", "model", "is", "long", "a", "of"]
        while True:
            n = int(r.integers(50, 3000))
            yield " ".join(r.choice(syll, size=n)) + "."
    if name == "text_dir":
        for p in sorted(Path(text_dir).glob("**/*.txt")):
            yield p.read_text(encoding="utf-8")
        return
    from datasets import load_dataset
    if name == "wiki_vi":
        ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
    elif name == "fineweb_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    elif name == "pile_unc":
        ds = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True)
    else:
        raise ValueError(name)
    for ex in ds:
        if ex.get("text"):
            yield ex["text"]


def mixed_docs(a):
    main = iter_source(a.source, a.text_dir)
    if a.mix_en_frac <= 0:
        yield from main
        return
    en = iter_source("synthetic" if a.source == "synthetic" else "fineweb_edu", seed=1)
    r = np.random.default_rng(0)
    while True:  # mỗi tài liệu là tiếng Anh với xác suất mix_en_frac; dừng khi hết nguồn chính
        try:
            yield next(en) if r.random() < a.mix_en_frac else next(main)
        except StopIteration:
            return


def is_val(doc: str, frac: float) -> bool:
    h = int(hashlib.md5(doc[:200].encode("utf-8", "ignore")).hexdigest()[:8], 16)
    return (h % 10_000) < frac * 10_000


def train_tokenizer(docs, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[PAD, EOS],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(docs, trainer=trainer)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="wiki_vi", choices=["wiki_vi", "fineweb_edu", "pile_unc", "text_dir", "synthetic"])
    ap.add_argument("--text_dir", default=None)
    ap.add_argument("--mix_en_frac", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=300_000_000)
    ap.add_argument("--vocab", type=int, default=16_000)
    ap.add_argument("--tok_train_docs", type=int, default=100_000, help="số tài liệu đầu tiên dùng để train tokenizer")
    ap.add_argument("--val_frac", type=float, default=0.005)
    ap.add_argument("--long_min", type=int, default=4096)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.source, a.max_tokens, a.vocab, a.tok_train_docs, a.val_frac, a.long_min = "synthetic", 400_000, 512, 200, 0.1, 1024
        a.mix_en_frac = a.mix_en_frac or 0.0
    out = Path(a.out) if a.out else default_out("b4_pretrain") / ("data_smoke" if a.smoke else f"data_{a.source}")
    out.mkdir(parents=True, exist_ok=True)

    print("train tokenizer trên", a.tok_train_docs, "tài liệu đầu…", flush=True)
    tok = train_tokenizer(itertools.islice(mixed_docs(a), a.tok_train_docs), a.vocab)
    tok.save(str(out / "tokenizer.json"))
    eos = tok.token_to_id(EOS)
    assert tok.get_vocab_size() < 65535

    f_train, f_val, f_long = (open(out / n, "wb") for n in ("train.bin", "val.bin", "long_val.bin"))
    n_train = n_val = n_long = n_docs = 0
    long_index = []
    batch = []

    def flush(batch):
        nonlocal n_train, n_val, n_long
        for doc, enc in zip(batch, tok.encode_batch(batch)):
            ids = np.array(enc.ids + [eos], dtype=np.uint16)
            if is_val(doc, a.val_frac):
                ids.tofile(f_val)
                n_val += len(ids)
                if len(ids) >= a.long_min:
                    long_index.append([n_long, len(ids)])
                    ids.tofile(f_long)
                    n_long += len(ids)
            else:
                ids.tofile(f_train)
                n_train += len(ids)

    for doc in mixed_docs(a):
        batch.append(doc)
        n_docs += 1
        if len(batch) == 256:
            flush(batch)
            batch = []
            if n_docs % 25_600 == 0:
                print(f"  {n_docs} tài liệu, {n_train / 1e6:.1f}M token train", flush=True)
            if n_train >= a.max_tokens:
                break
    if batch:
        flush(batch)
    for f in (f_train, f_val, f_long):
        f.close()
    json.dump(long_index, open(out / "long_val.json", "w"))
    meta = dict(source=a.source, mix_en_frac=a.mix_en_frac, vocab=tok.get_vocab_size(), eos=eos, pad=tok.token_to_id(PAD),
                docs=n_docs, train_tokens=n_train, val_tokens=n_val, long_val_docs=len(long_index),
                long_val_tokens=n_long, long_min=a.long_min)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
