"""Bước 3b: benchmark tổng hợp kiểu MAD. Đối chiếu Bảng 10 (Phụ lục G.8) của paper (bản PDF).

Paper so Titans (LMM) với Transformer và Gated DeltaNet trên: nén, truy xuất trong ngữ cảnh (có nhiễu), truy xuất mờ, sao chép
chọn lọc, ghi nhớ. Ở đây: Titans LMM, TTT-Linear (thay cho Gated DeltaNet, không có sẵn), Transformer, chỉ SWA; tuỳ chọn MAL
và MAC. Mô hình nhỏ 2 lớp, d_model 128 (MAD vốn thiết kế cho quy mô nhỏ).

Lưu ý: bộ sinh dữ liệu là bản tự cài (xem mad_tasks.py), nên chỉ so thứ hạng, không so số tuyệt đối với Bảng 10.

Chạy:
  python -m roadmap.b3b_mad.run_mad                               # mặc định: 4 mô hình × 6 tác vụ × 3 seed
  python -m roadmap.b3b_mad.run_mad --models lmm transformer --tasks in_context_recall
  python -m roadmap.b3b_mad.run_mad --smoke
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from roadmap.b3b_mad.mad_tasks import TASKS, TASKS_V2, VOCAB, VOCAB_V2, to_torch
from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, MemCfg, build_model, count_params, variant_cfg
from roadmap.common.stats import boot_ci
from roadmap.common.titans_patch import CALLS
from roadmap.common.train_utils import cosine_lambda


class WithHidden(nn.Module):
    """Lấy trạng thái ẩn cuối (sau RMSNorm cuối) bằng hook, dùng cho tác vụ nén."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        norm = model.net.norm if hasattr(model, "net") else model.norm
        self._h = None
        norm.register_forward_hook(lambda m, i, o: setattr(self, "_h", o))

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


def run_one(a, model_name, task, seed, tasks_map, vocab):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = tasks_map[task]
    ids0, toks0, _ = gen(rng, 1)
    seq_len = ids0.shape[1]
    ch = a.short_chunk if (a.short_chunk and seq_len <= 64) else a.chunk
    base = LMCfg(vocab=vocab, arch="lmm", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads, window=a.window,
                 n_persist=a.n_persist, n_longterm=16,
                 mem=MemCfg(heads=a.heads, depth=2, expansion=4.0, chunk=ch, batch=ch,
                            conv=True, conv_mode=a.conv_mode))
    cfg = variant_cfg(base, model_name)
    model = WithHidden(build_model(cfg)).to(DEVICE)
    dec = None
    params = list(model.parameters())
    if task == "compression":
        dec = CompressionDecoder(a.d_model, toks0.shape[1], vocab).to(DEVICE)
        params += list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(a.steps // 20, a.steps))

    def loss_and_acc(ids, tgt, mask):
        logits, h = model(ids)
        if task == "compression":
            out = dec(h[:, -1])
            loss = F.cross_entropy(out.reshape(-1, vocab).float(), tgt.reshape(-1))
            correct = (out.argmax(-1) == tgt).float()
            return loss, correct.mean(1)
        lp = logits.float()
        loss = F.cross_entropy(lp[mask], tgt[mask])
        tok_acc = ((lp.argmax(-1) == tgt) & mask).float().sum(1) / mask.float().sum(1).clamp_min(1)
        return loss, tok_acc

    t0 = time.time()
    for step in range(a.steps):
        ids, tgt, mask = to_torch(*gen(rng, a.batch), device=DEVICE)
        loss, _ = loss_and_acc(ids, tgt, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % max(1, a.steps // 10) == 0:
            print(f"  [{model_name} {task} s{seed}] bước {step} loss={loss.item():.3f}", flush=True)

    model.eval()
    erng = np.random.default_rng(99_000 + seed)  # tập test cố định theo seed, giống nhau cho mọi mô hình
    accs = []
    with torch.no_grad():
        for _ in range(a.n_eval // a.batch):
            ids, tgt, mask = to_torch(*gen(erng, a.batch), device=DEVICE)
            accs += loss_and_acc(ids, tgt, mask)[1].tolist()
    n_params = count_params(model.model)
    del model, dec, opt, sched
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(model=model_name, task=task, seed=seed, chunk=ch, acc=float(np.mean(accs)), per_sample=accs,
                minutes=(time.time() - t0) / 60, params=n_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["v1", "v2"], default="v1")
    ap.add_argument("--models", nargs="+", default=["lmm", "ttt_lmm", "transformer", "swa"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=32, help="SWA; nhỏ hơn độ dài chuỗi để SWA không gian lận")
    ap.add_argument("--n_persist", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16, help="chunk/batch cho bộ nhớ dài hạn")
    ap.add_argument("--short_chunk", type=int, default=None, help="chunk nhỏ hơn cho chuỗi ngắn <=64 (compression/memorization)")
    ap.add_argument("--conv_mode", choices=["pre", "qkv"], default="pre")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--n_eval", type=int, default=1024)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.d_model, a.heads, a.window, a.n_persist = 32, 2, 16, 4
        a.steps, a.batch, a.n_eval, a.seeds = 3, 4, 8, [0]
        if a.models == ["lmm", "ttt_lmm", "transformer", "swa"]:
            a.models = ["lmm", "mal", "transformer", "mac"]

    tasks_map = TASKS_V2 if a.suite == "v2" else TASKS
    vocab = VOCAB_V2 if a.suite == "v2" else VOCAB
    out = a.out or default_out("b3b_mad") / ("mad_smoke.json" if a.smoke else f"mad{'_v2' if a.suite == 'v2' else ''}.json")

    rows = []
    for task in a.tasks:
        for m in a.models:
            for s in a.seeds:
                r = run_one(a, m, task, s, tasks_map, vocab)
                rows.append(r)
                print(f"{task:18s} {m:12s} s{s} acc={r['acc']:.3f} ({r['minutes']:.1f}m)", flush=True)
        # Lưu sau mỗi tác vụ
        summary = {}
        for t in a.tasks:
            for m in a.models:
                xs = [x for r in rows if r["task"] == t and r["model"] == m for x in r["per_sample"]]
                if xs:
                    summary.setdefault(t, {})[m] = dict(acc=float(np.mean(xs)), ci=boot_ci(xs))
        dump_json(dict(paper_ref="Bảng 10 (bản PDF NeurIPS)", suite=a.suite,
                       note="v2: đồng bộ chunk nhỏ cho chuỗi ngắn, conv qkv, wd=0.01, memorization 2048 cặp"
                       if a.suite == "v2" else "bộ sinh dữ liệu tự cài, chưa đối chiếu mad-lab",
                       config=vars(a), clip_calls=dict(CALLS), summary=summary, runs=rows), out)

    print(f"\n{'tác vụ':18s} " + " ".join(f"{m:>12s}" for m in a.models))
    for task in a.tasks:
        line = [f"{100 * summary[task][m]['acc']:12.1f}" for m in a.models]
        print(f"{task:18s} " + " ".join(line))


if __name__ == "__main__":
    main()
