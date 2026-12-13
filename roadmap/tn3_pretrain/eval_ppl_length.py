"""Bước 4c: perplexity theo độ dài chuỗi. Đối chiếu Hình 3/7 (độ sâu bộ nhớ) và cột perplexity của Bảng 1/6.

Với mỗi độ dài L, lấy --n_windows cửa sổ L token từ các tài liệu dài của tập --split (mặc định test: long_test.bin, mỗi
cửa sổ nằm trong một tài liệu); nếu không đủ tài liệu dài thì lấy từ test.bin nối liền (ghi rõ trong kết quả). Tập val chỉ
dùng để chọn checkpoint (pretrain.py lưu ckpt_best.pt theo val). Dữ liệu cũ không có test.bin: chạy với --split val. Báo:
  ppl_all   perplexity trên mọi token của cửa sổ
  ppl_tail  perplexity trên 25% token cuối (phần được hưởng lợi nhiều nhất từ ngữ cảnh dài)
Mọi mô hình dùng cùng các cửa sổ (seed cố định), nên so sánh được theo cặp.

Chạy:
  python -m roadmap.tn3_pretrain.eval_ppl_length --data data/wiki_vi --ckpts out/run_lmm_d1/ckpt.pt out/run_lmm_d2/ckpt.pt
  python -m roadmap.tn3_pretrain.eval_ppl_length --smoke
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, build_model
from roadmap.common.titans_patch import CALLS


def load_model(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = LMCfg.from_dict(ck["cfg"])
    m = build_model(cfg).to(DEVICE)
    m.load_state_dict(ck["model"])
    return m.eval(), ck


def has_split(data_dir: Path, split: str) -> bool:
    return (Path(data_dir) / f"{split}.bin").exists()


def windows_for(data_dir: Path, L: int, n: int, seed=0, split: str = "val"):
    """Cửa sổ L+1 token từ tập `split` (val: để chọn checkpoint; test: để báo cáo)."""
    data_dir = Path(data_dir)
    if not has_split(data_dir, split):
        raise FileNotFoundError(f"{data_dir} không có {split}.bin; tạo lại dữ liệu bằng prepare_data (có --test_frac)")
    rng = np.random.default_rng(seed + L)
    li = data_dir / f"long_{split}.json"
    idx = json.load(open(li)) if li.exists() else []
    long = np.memmap(data_dir / f"long_{split}.bin", dtype=np.uint16, mode="r") if idx else None
    cands = [(s, ln) for s, ln in idx if ln >= L + 1]
    if len(cands) >= max(4, n // 4):
        picks = [cands[i] for i in rng.integers(0, len(cands), size=n)]
        out = [long[s + o:s + o + L + 1] for s, ln in picks for o in [int(rng.integers(0, ln - L))]]
        return np.stack(out).astype(np.int64), "long_docs"
    flat = np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")
    s = rng.integers(0, len(flat) - L - 1, size=n)
    return np.stack([flat[i:i + L + 1] for i in s]).astype(np.int64), f"concatenated_{split}"


AMP = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def unique_names(entries):
    """entries: list (model, mem_depth, path). Tên duy nhất cho mỗi checkpoint; nhiều checkpoint cùng mô hình (vd. LMM với
    L_M = 1..4 ở Hình 3) không được ghi đè nhau: thêm _d<L_M>, nếu vẫn trùng thì dùng tên thư mục run."""
    models = [m for m, _, _ in entries]
    names = [m if models.count(m) == 1 else f"{m}_d{d}" for m, d, _ in entries]
    bases = [n if names.count(n) == 1 else Path(p).parent.name or n
             for n, (_, _, p) in zip(names, entries)]
    used = set()
    result = []
    for base in bases:
        name, suffix = base, 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        result.append(name)
    return result


@torch.no_grad()
def ppl_at(model, x, bs, amp=None):
    nll_all, nll_tail, n_all, n_tail = 0.0, 0.0, 0, 0
    for i in range(0, len(x), bs):
        b = torch.from_numpy(x[i:i + bs]).to(DEVICE)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None and DEVICE == "cuda"):
            logits = model(b[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), b[:, 1:], reduction="none")
        T = nll.shape[1]
        nll_all += nll.sum().item()
        n_all += nll.numel()
        nll_tail += nll[:, int(0.75 * T):].sum().item()
        n_tail += nll[:, int(0.75 * T):].numel()
    return math.exp(nll_all / n_all), math.exp(nll_tail / n_tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--ckpts", nargs="+", default=None)
    ap.add_argument("--lens", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--n_windows", type=int, default=64)
    ap.add_argument("--split", default="test", choices=["val", "test"], help="báo cáo trên test; val chỉ để chọn")
    ap.add_argument("--eval_tokens", type=int, default=32768, help="số token mỗi batch đánh giá")
    ap.add_argument("--amp", choices=list(AMP), default="none", help="bf16 trên A100/H100; T4 nên để none")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        root = default_out("tn3_pretrain")
        a.data = a.data or str(root / "data_smoke")
        a.ckpts = a.ckpts or [str(p) for p in sorted(root.glob("run_*_smoke/ckpt.pt"))]
        a.lens, a.n_windows, a.eval_tokens = [128, 256], 4, 1024
    data = Path(a.data)
    rows = []
    for path in a.ckpts:
        model, ck = load_model(path)
        name, label = str(path), Path(path).parent.name   # tên cuối cùng đặt sau vòng lặp (unique_names)
        row = dict(ckpt=name, model=ck["args"]["model"], mem_depth=ck["args"].get("mem_depth"),
                   step=ck["step"], done=ck["done"], by_len={})
        rows.append(row)
        for L in a.lens:
            x, src = windows_for(data, L, a.n_windows, split=a.split)
            try:
                pa, pt = ppl_at(model, x, max(1, a.eval_tokens // L), AMP[a.amp])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row["by_len"][str(L)] = "OOM"
                print(f"{label:12s} L={L:6d} OOM", flush=True)
                continue
            row["by_len"][str(L)] = dict(ppl_all=pa, ppl_tail=pt, source=src)
            print(f"{label:12s} L={L:6d} ppl={pa:8.2f}  ppl_25%_cuối={pt:8.2f}  ({src})", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    names = unique_names([(r["model"], r["mem_depth"], r["ckpt"]) for r in rows])
    res = dict(zip(names, rows))
    out = a.out or default_out("tn3_pretrain") / ("ppl_length_smoke.json" if a.smoke else "ppl_length.json")
    dump_json(dict(paper_ref="Hình 3/7, Bảng 1/6 (bản PDF NeurIPS)", lens=a.lens, n_windows=a.n_windows, split=a.split, amp=a.amp,
                   clip_calls=dict(CALLS), results=res), out)


if __name__ == "__main__":
    main()
