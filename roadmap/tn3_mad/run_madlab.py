"""Bảng 10 theo giao thức mad-lab chính thức (xem madlab_suite.py): tập train cố định, train nhiều epoch, quét lr × wd.
Chọn epoch và (lr, wd) theo độ chính xác trên tập VAL; chỉ báo độ chính xác TEST của lựa chọn đó. Độ chính xác = tỉ lệ token
trả lời đúng trên toàn tập (như mad/metrics.py).

Mô hình 2 khối, d_model 128 (đúng cỡ mặc định của MAD). Paper so Titans (LMM) với Transformer và Gated DeltaNet; ở đây thêm
MAL, TTT-Linear và SWA làm đối chứng (Gated DeltaNet cần thư viện fla, chạy trên GPU Ampere trở lên, nên không có trên T4).

Chạy:
  git clone https://github.com/athms/mad-lab && export MADLAB_DIR=mad-lab
  python -m roadmap.tn3_mad.run_madlab --models lmm transformer --epochs 200      # đúng mad-lab (rất lâu)
  python -m roadmap.tn3_mad.run_madlab --smoke
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from roadmap.tn3_mad.madlab_suite import CONFIGS, LRS, WDS, MadlabTask, levels
from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, MemCfg, build_model, count_params, variant_cfg
from roadmap.common.train_utils import cosine_lambda


class WithHidden(nn.Module):
    """Lấy trạng thái ẩn cuối (sau RMSNorm cuối) bằng hook, dùng cho tác vụ nén."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self._h = None
        model.norm.register_forward_hook(lambda m, i, o: setattr(self, "_h", o))

    def forward(self, ids):
        logits = self.model(ids)
        return logits, self._h


class CompressionDecoder(nn.Module):
    """MLP giải mã: (trạng thái ẩn tại COMPRESS, vị trí i) → token thứ i."""

    def __init__(self, d, length, vocab):
        super().__init__()
        self.pos = nn.Embedding(length, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, vocab))

    def forward(self, h):  # h: (B, d)
        return self.mlp(h[:, None] + self.pos.weight[None])


def task_chunk(a, seq_len):
    """Bộ nhớ chỉ đọc trọng số ở đầu chunk, nên token trong cùng chunk không thấy nhau qua bộ nhớ. Với chuỗi ngắn (compression:
    32 token, chunk 16) token cuối dùng để giải mã chỉ thấy nửa đầu chuỗi → điểm LMM/MAL/TTT bị dìm oan. Chuỗi ≤ 4 chunk
    dùng --short_chunk."""
    return a.chunk if seq_len > 4 * a.chunk else min(a.chunk, a.short_chunk)


def train_eval(a, model_name, data: MadlabTask, lr, wd, seed):
    torch.manual_seed(seed)
    seq_len = data.train[0].shape[1]
    chunk = task_chunk(a, seq_len)
    base = LMCfg(vocab=data.vocab, arch="lmm", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads,
                 window=min(a.window, seq_len), n_persist=a.n_persist, n_longterm=16,
                 mem=MemCfg(heads=a.heads, depth=2, expansion=4.0, chunk=chunk, batch=chunk, conv=True,
                            conv_mode="qkv", impl=a.mem_impl, token_read=a.mem_token_read))
    model = WithHidden(build_model(variant_cfg(base, model_name))).to(DEVICE)
    params = list(model.parameters())
    comp = data.task == "compression"
    dec = CompressionDecoder(a.d_model, seq_len, data.vocab).to(DEVICE) if comp else None
    if dec is not None:
        params += list(dec.parameters())
    steps = a.epochs * -(-len(data.train[0]) // a.batch)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(max(1, steps // 50), steps, min_ratio=0.0))
    rng = np.random.default_rng(seed)

    def forward(ids, tgt, mask):
        logits, h = model(ids)
        if comp:
            out = dec(h[:, -1])
            return F.cross_entropy(out.reshape(-1, data.vocab).float(), tgt.reshape(-1)), out.argmax(-1), torch.ones_like(mask)
        lp = logits.float()
        return F.cross_entropy(lp[mask], tgt[mask]), lp.argmax(-1), mask

    @torch.no_grad()
    def accuracy(split):
        model.eval()
        hit = tot = 0
        for ids, tgt, mask in data.batches(split, a.batch):
            ids, tgt, mask = (torch.from_numpy(t).to(DEVICE) for t in (ids, tgt, mask))
            _, pred, m = forward(ids, tgt, mask)
            hit += int(((pred == tgt) & m).sum())
            tot += int(m.sum())
        model.train()
        return hit / max(tot, 1)

    mods = [model] + ([dec] if dec is not None else [])
    best = dict(val=-1.0, epoch=-1, state=None)
    val_every = max(1, a.epochs // a.n_val_checks)
    model.train()
    for ep in range(a.epochs):
        for ids, tgt, mask in data.batches("train", a.batch, rng):
            ids, tgt, mask = (torch.from_numpy(t).to(DEVICE) for t in (ids, tgt, mask))
            loss, _, _ = forward(ids, tgt, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        if (ep + 1) % val_every == 0 or ep == a.epochs - 1:
            v = accuracy("val")
            if v > best["val"]:
                best = dict(val=v, epoch=ep + 1,
                            state=[{k: t.detach().to("cpu", copy=True) for k, t in m.state_dict().items()} for m in mods])
    for m, st in zip(mods, best["state"]):
        m.load_state_dict(st)
    test = accuracy("test")
    n_params = count_params(model.model)
    del model, dec, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(val=best["val"], test=test, epoch=best["epoch"], chunk=chunk), n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lmm", "mal", "ttt_lmm", "transformer", "swa"])
    ap.add_argument("--tasks", nargs="+", default=list(CONFIGS))
    ap.add_argument("--levels", choices=["baseline", "all"], default="baseline")
    ap.add_argument("--lrs", type=float, nargs="+", default=LRS)
    ap.add_argument("--wds", type=float, nargs="+", default=WDS)
    ap.add_argument("--epochs", type=int, default=200, help="mad-lab: 200")
    ap.add_argument("--batch", type=int, default=128, help="mad-lab: 128")
    ap.add_argument("--n_val_checks", type=int, default=10, help="số lần đo val trong quá trình train để chọn epoch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=32, help="SWA ngắn hơn chuỗi để không thành full attention")
    ap.add_argument("--n_persist", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--short_chunk", type=int, default=4, help="chunk cho chuỗi ≤ 4×chunk (compression: 32 token)")
    ap.add_argument("--mem_impl", choices=["fast"], default="fast")
    ap.add_argument("--mem_token_read", action=argparse.BooleanOptionalAction, default=True,
                    help="bộ nhớ fast: token đọc bằng M_t cộng dồn trong chunk (paper mục 3.2; mặc định). "
                         "--no-mem_token_read: đọc bằng trọng số đầu chunk như titans-pytorch (kết quả trước 13/12)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if min(a.chunk, a.short_chunk) < 1:
        ap.error("--chunk và --short_chunk phải lớn hơn 0")
    if a.smoke:
        a.d_model, a.heads, a.n_persist, a.epochs, a.batch = 32, 2, 4, 1, 64
        a.lrs, a.wds, a.tasks, a.models = [1e-3], [0.0], ["compression", "in_context_recall", "memorization"], ["lmm", "transformer"]
    out = a.out or default_out("tn3_mad") / ("madlab_smoke.json" if a.smoke else "madlab.json")

    rows, t0 = [], time.time()
    for task in a.tasks:
        for li, cfg in enumerate(levels(task, a.levels)):
            data = MadlabTask(task, cfg, seed=12345 + li)
            for m in a.models:
                best = None
                for lr, wd in itertools.product(a.lrs, a.wds):
                    r, n_params = train_eval(a, m, data, lr, wd, a.seed)
                    print(f"{task:18s} lvl{li} {m:12s} lr={lr:g} wd={wd:g} val={100 * r['val']:5.1f}% "
                          f"(epoch {r['epoch']}) ({(time.time() - t0) / 60:.1f} phút)", flush=True)
                    if best is None or r["val"] > best["val_acc"]:          # chọn theo VAL, không nhìn test
                        best = dict(task=task, level=li, cfg=cfg, model=m, val_acc=r["val"], acc=r["test"],
                                    epoch=r["epoch"], lr=lr, wd=wd, params=n_params, chunk=r["chunk"])
                print(f"{task:18s} lvl{li} {m:12s} → chọn lr={best['lr']:g} wd={best['wd']:g} epoch {best['epoch']} "
                      f"theo val; TEST = {100 * best['acc']:5.1f}%", flush=True)
                rows.append(best)
            summary = {}
            for r in rows:
                summary.setdefault(r["task"], {}).setdefault(r["model"], []).append(r["acc"])
            summary = {t: {m: 100 * float(np.mean(v)) for m, v in d.items()} for t, d in summary.items()}
            dump_json(dict(paper_ref="Bảng 10 (bản PDF NeurIPS), dữ liệu mad-lab chính thức", config=vars(a),
                           selection="epoch và (lr, wd) chọn theo val; summary là độ chính xác test",
                           madlab_commit="0f49a452b84ca0d13f8eb9c1ffa649032376fb1b", eval_split="test",
                           summary=summary, runs=rows), out)
    print(f"\n{'tác vụ':18s} " + " ".join(f"{m:>12s}" for m in a.models))
    for t, d in summary.items():
        print(f"{t:18s} " + " ".join(f"{d.get(m, float('nan')):12.1f}" for m in a.models))


if __name__ == "__main__":
    main()
