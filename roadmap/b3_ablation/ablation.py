"""Bước 3: ablation với cắt norm cứng. Đối chiếu Bảng 4 (mục 4.5) và kiến trúc ở Hình 2 (MAC), 5 (MAG), 6 (MAL).

Giống paper: lấy LMM (chỉ có bộ nhớ) đầy đủ thành phần làm gốc, mỗi lần đổi đúng một thành phần:
  lmm            gốc: bộ nhớ MLP 2 lớp + conv + momentum + weight decay + persistent memory
  lmm_linear     bộ nhớ tuyến tính thay cho bộ nhớ sâu
  lmm_noconv     bỏ convolution (lưu ý: conv của mình đặt trước bộ nhớ, paper đặt sau q, k, v; xem common/memory.py)
  lmm_nomom      bỏ momentum
  lmm_nodecay    bỏ weight decay (cơ chế quên)
  lmm_nopersist  bỏ persistent memory
  mac, mag, mal  thêm attention theo 3 cách (+Attn trong Bảng 4)
Đối chứng thêm (không có trong Bảng 4): ttt_lmm, ttt_mal (bộ nhớ TTT-Linear), swa (không có bộ nhớ dài hạn).

Khác paper: dữ liệu là S-NIAH tổng hợp của Bước A (train 256–4.096, test 1K–16K), không phải mô hình ngôn ngữ, nên không có
cột perplexity và suy luận; cột "ngữ cảnh dài" của paper đo bằng BABILong, ở đây đo bằng S-NIAH. So THỨ TỰ đóng góp và chiều
tác động, không so số tuyệt đối.

Chạy (mỗi lệnh có thể là một kernel Kaggle riêng; gộp kết quả bằng --merge):
  python -m roadmap.b3_ablation.ablation --variants lmm lmm_linear lmm_noconv lmm_nomom --seeds 0 1 --part p1
  python -m roadmap.b3_ablation.ablation --variants lmm_nodecay lmm_nopersist mac mag --seeds 0 1 --part p2
  python -m roadmap.b3_ablation.ablation --variants mal ttt_lmm ttt_mal swa --seeds 0 1 --part p3
  python -m roadmap.b3_ablation.ablation --merge out/ablation_p1.json out/ablation_p2.json out/ablation_p3.json
  python -m roadmap.b3_ablation.ablation --smoke
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, MemCfg, build_model, count_params, variant_cfg
from roadmap.common.sniah_synth import TASKS, VOCAB, SniahSynth
from roadmap.common.stats import boot_ci, paired_diff
from roadmap.common.titans_patch import CALLS
from roadmap.common.train_utils import MicroStepper, cosine_lambda

ALL_VARIANTS = ["lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay", "lmm_nopersist",
                "mac", "mag", "mal", "ttt_lmm", "ttt_mal", "swa"]
BASE = "lmm"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=ALL_VARIANTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--part", default="all")
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n_persist", type=int, default=16, help="paper: 128, thu nhỏ theo d_model")
    ap.add_argument("--n_longterm", type=int, default=16, help="MAC; paper: 256")
    ap.add_argument("--mem_batch", type=int, default=16, help="paper: 16; nếu OOM liên tục thì dùng 32")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--tokens_per_step", type=int, default=16384)
    ap.add_argument("--train_lens", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--lm_weight", type=float, default=0.05)
    ap.add_argument("--eval_lens", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--eval_tokens", type=int, default=32768)
    ap.add_argument("--max_minutes", type=float, default=60, help="ngân sách thời gian train mỗi (biến thể, seed)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="*", default=None, help="gộp các file kết quả thành bảng kiểu Bảng 4")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.d_model, a.heads, a.window, a.n_persist, a.n_longterm = 32, 2, 16, 4, 4
        a.steps, a.warmup, a.tokens_per_step, a.train_lens = 6, 2, 1024, [128, 256]
        a.eval_lens, a.n_eval, a.eval_tokens, a.max_minutes = [256, 512], 4, 2048, 5
        a.seeds = [0]
        if a.variants == ALL_VARIANTS:
            a.variants = ["lmm", "lmm_nodecay", "mac", "ttt_lmm", "swa"]
    return a


def base_cfg(a):
    return LMCfg(vocab=VOCAB, arch="lmm", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads, window=a.window,
                 n_persist=a.n_persist, n_longterm=a.n_longterm,
                 mem=MemCfg(heads=a.heads, depth=2, expansion=4.0, chunk=16, batch=a.mem_batch, conv=True))


def answer_loss(model, ids, mask, lm_weight):
    logits = model(ids)
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = ids[:, 1:]
    nll = -lp.gather(-1, tgt[..., None])[..., 0]
    m = mask[:, 1:].float()
    ans = (nll * m).sum() / m.sum().clamp_min(1)
    acc = ((lp.argmax(-1) == tgt).float() * m).sum() / m.sum().clamp_min(1)
    return ans + lm_weight * nll.mean(), dict(answer_loss=ans.item(), answer_tok_acc=acc.item())


def lens_allowed(step, total, lens):
    k = 1 + int(len(lens) * min(1.0, 1.5 * step / max(1, total)))
    return lens[:min(k, len(lens))]


def train_one(a, data, name, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    random.seed(seed)
    cfg = variant_cfg(base_cfg(a), name)
    model = build_model(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(a.warmup, a.steps))
    stepper = MicroStepper(model, opt, sched)
    log, t0, step = [], time.time(), 0
    for step in range(a.steps):
        L = int(rng.choice(lens_allowed(step, a.steps, a.train_lens)))
        B = max(1, a.tokens_per_step // L)
        ids, mask, _ = data.batch(list(rng.choice(TASKS, size=B)), L, rng)
        info = stepper.step((ids.to(DEVICE), mask.to(DEVICE)),
                            lambda i, m: answer_loss(model, i, m, a.lm_weight), step)
        if info is None:
            print("  loss không hữu hạn, bỏ batch")
            continue
        if step % 50 == 0 or step == a.steps - 1:
            el = (time.time() - t0) / 60
            log.append(dict(step=step, L=L, minutes=el, **info))
            print(f"  [{name} s{seed}] bước {step:5d} L={L:5d} loss_đáp_án={info['answer_loss']:.3f} "
                  f"acc_token={info['answer_tok_acc']:.3f} | {el:.1f} phút", flush=True)
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"  dừng sớm do hết ngân sách {a.max_minutes} phút ở bước {step}")
            break
    model.eval()
    return model, cfg, dict(steps_done=step + 1, steps_target=a.steps, minutes=(time.time() - t0) / 60, log=log,
                            oom_events=stepper.oom_events, params=count_params(model))


@torch.no_grad()
def eval_cell(a, data, model, task, L):
    rng = np.random.default_rng(10_000 + TASKS.index(task) * 100 + a.eval_lens.index(L))  # cùng mẫu cho mọi biến thể
    res = []
    bs = max(1, a.eval_tokens // L)
    for s in range(0, a.n_eval, bs):
        b = min(bs, a.n_eval - s)
        ids, mask, _ = data.batch([task] * b, L, rng)
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        try:
            pred = model(ids)[:, :-1].argmax(-1)
        except torch.cuda.OutOfMemoryError:  # thử lại từng chuỗi một; vẫn OOM thì ô này ghi "OOM"
            torch.cuda.empty_cache()
            try:
                pred = torch.cat([model(ids[i:i + 1])[:, :-1].argmax(-1) for i in range(b)])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return "OOM"
        ok = ((pred == ids[:, 1:]) | ~mask[:, 1:]).all(-1)
        res += ok.int().tolist()
    return res


def run(a):
    data = SniahSynth(a.window, essay_tokens=200_000 if a.smoke else 4_000_000)
    raw, info = {}, {}
    for name in a.variants:
        for seed in a.seeds:
            model, cfg, ti = train_one(a, data, name, seed)
            cells = {}
            for task in TASKS:
                for L in a.eval_lens:
                    r = eval_cell(a, data, model, task, L)
                    cells[f"{task}@{L}"] = r
                    print(f"    {name} s{seed} {task}@{L}: " + ("OOM" if r == "OOM" else f"{np.mean(r):.3f}"), flush=True)
            raw.setdefault(name, {})[str(seed)] = cells
            info.setdefault(name, {})[str(seed)] = dict(cfg=cfg.to_dict(), **ti)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    out = a.out or default_out("b3_ablation") / (f"ablation_{a.part}{'_smoke' if a.smoke else ''}.json")
    dump_json(dict(paper_ref="Bảng 4 (bản PDF NeurIPS)", config={k: v for k, v in vars(a).items() if k != "merge"},
                   train_lens=a.train_lens, eval_lens=a.eval_lens, tasks=TASKS, clip_calls=dict(CALLS),
                   raw=raw, train_info=info), out)
    return out


def merge(paths, out=None):
    """Gộp các phần, so theo cặp với biến thể gốc (cùng seed, cùng mẫu test), in bảng kiểu Bảng 4."""
    raw, info, meta = {}, {}, None
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        meta = meta or d
        for k, v in d["raw"].items():
            raw.setdefault(k, {}).update(v)
        for k, v in d["train_info"].items():
            info.setdefault(k, {}).update(v)
    train_max = max(meta["train_lens"])
    ood = [c for c in next(iter(next(iter(raw.values())).values())) if int(c.split("@")[1]) > train_max]

    def flat(name, cells=None, like=None):
        """Nối kết quả các ô; bỏ ô "OOM". like: chỉ lấy các ô mà biến thể `like` cũng có số (để so theo cặp)."""
        out = []
        for seed in sorted(raw[name]):
            for c, r in sorted(raw[name][seed].items()):
                if r == "OOM" or (cells is not None and c not in cells):
                    continue
                if like is not None and raw[like].get(seed, {}).get(c) in (None, "OOM"):
                    continue
                out += r
        return out

    rows = []
    for name in raw:
        allv, oodv = flat(name), flat(name, ood)
        row = dict(variant=name, acc_all=float(np.mean(allv)), ci_all=boot_ci(allv),
                   acc_ood=float(np.mean(oodv)) if oodv else None,
                   final_answer_loss=float(np.mean([i["log"][-1]["answer_loss"] for i in info[name].values()])),
                   steps_done=[i["steps_done"] for i in info[name].values()])
        if BASE in raw and name != BASE and set(raw[name]) == set(raw[BASE]):
            row["vs_base"] = paired_diff(flat(name, like=BASE), flat(BASE, like=name), seed=1)
        row["oom_cells"] = sorted({c for sd in raw[name].values() for c, r in sd.items() if r == "OOM"})
        rows.append(row)
    print(f"\n{'biến thể':16s} {'mọi ô':>8s} {'ngoài độ dài train':>20s} {'loss đáp án':>12s}  so với {BASE}")
    for r in rows:
        vs = r.get("vs_base")
        vs_s = f"{vs['diff']:+.3f} [{vs['ci'][0]:+.3f}, {vs['ci'][1]:+.3f}] {vs['verdict']}" if vs else ""
        ood_s = f"{r['acc_ood']:.3f}" if r["acc_ood"] is not None else "—"
        print(f"{r['variant']:16s} {r['acc_all']:8.3f} {ood_s:>20s} {r['final_answer_loss']:12.3f}  {vs_s}")
    out = out or default_out("b3_ablation") / "ablation_merged.json"
    dump_json(dict(paper_ref="Bảng 4 (bản PDF NeurIPS)", base=BASE, ood_cells=ood, summary=rows, raw=raw,
                   train_info=info), out)


if __name__ == "__main__":
    args = get_args()
    if args.merge is not None:
        merge(args.merge, args.out)
    else:
        path = run(args)
        if args.smoke:
            merge([path], default_out("b3_ablation") / "ablation_merged_smoke.json")
