"""Bước 3 v2: Ablation đúng giao thức Cột 1 Bảng 4 của paper (Language Modeling PPL ↓ + ngoại suy độ dài OOD).

Khắc phục 3 lệch giao thức của Bước 3 v1 (S-NIAH tổng hợp):
1. Đánh giá trực tiếp trên Language Modeling (Wiki Vi + FineWeb-Edu, cùng dữ liệu Bước 4), nơi weight decay (quên chủ đề cũ),
   momentum (tích luỹ bất ngờ theo cụm từ), bộ nhớ sâu L_M=2, persistent memory và +Attention đều có vai trò thực tế như Bảng 4.
2. Đặt Conv1D sau phép chiếu q, k, v (`conv_mode="qkv"`, đúng mục 3.3 paper) và bật Conv1D cho cả `MAC` (bỏ confounder thiếu conv).
3. Dùng đúng `mem_batch=16` như paper và chạy đa seed (mặc định 2 seed), so sánh theo cặp NLL từng cửa sổ validation.

Chạy:
  python -m roadmap.tn2_ablation.ablation_lm --data /tmp/data --out /kaggle/working/ablation_lm_v2.json
  python -m roadmap.tn2_ablation.ablation_lm --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.tn1_pretrain.eval_ppl_length import windows_for
from roadmap.tn1_pretrain.pretrain import Windows, lm_loss
from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, MemCfg, build_model, count_params, variant_cfg
from roadmap.common.stats import paired_diff
from roadmap.common.titans_patch import CALLS
from roadmap.common.train_utils import MicroStepper, cosine_lambda

ALL_VARIANTS = [
    "lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay", "lmm_nopersist",
    "mac", "mag", "mal", "ttt_lmm", "swa", "transformer",
]
BASE = "lmm"


@torch.no_grad()
def eval_windows_nll(model, x: np.ndarray, eval_tokens: int):
    """Trả về (nll_all_per_window, nll_tail_per_window) — mỗi phần tử là NLL trung bình của một cửa sổ để so theo cặp."""
    L = x.shape[1] - 1
    bs = max(1, eval_tokens // L)
    nll_all, nll_tail = [], []
    for i in range(0, len(x), bs):
        b = torch.from_numpy(x[i:i + bs]).to(DEVICE)
        try:
            logits = model(b[:, :-1])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # thử lại từng chuỗi một
            per_a, per_t = [], []
            for j in range(len(b)):
                bj = b[j:j + 1]
                lg = model(bj[:, :-1])
                nl = F.cross_entropy(lg.float().transpose(1, 2), bj[:, 1:], reduction="none")
                T = nl.shape[1]
                per_a.append(nl.mean().item())
                per_t.append(nl[:, int(0.75 * T):].mean().item())
            nll_all += per_a
            nll_tail += per_t
            continue
        nl = F.cross_entropy(logits.float().transpose(1, 2), b[:, 1:], reduction="none")
        T = nl.shape[1]
        nll_all += nl.mean(dim=1).tolist()
        nll_tail += nl[:, int(0.75 * T):].mean(dim=1).tolist()
    return nll_all, nll_tail


def summarize(raw, info, eval_lens):
    rows = []
    for name in raw:
        row = dict(variant=name, params=next(iter(info[name].values()))["params"],
                   minutes=float(np.mean([i["minutes"] for i in info[name].values()])),
                   tok_per_s=float(np.mean([i["tok_per_s"] for i in info[name].values()])),
                   by_len={})
        for L in eval_lens:
            k = str(L)
            a_all = [v for sd in sorted(raw[name]) if raw[name][sd].get(k) != "OOM" for v in raw[name][sd][k]["nll_all"]]
            a_tail = [v for sd in sorted(raw[name]) if raw[name][sd].get(k) != "OOM" for v in raw[name][sd][k]["nll_tail"]]
            if not a_all:
                row["by_len"][k] = "OOM"
                continue
            cell = dict(nll_all=float(np.mean(a_all)), ppl_all=math.exp(min(20.0, float(np.mean(a_all)))),
                        nll_tail=float(np.mean(a_tail)), ppl_tail=math.exp(min(20.0, float(np.mean(a_tail)))))
            if BASE in raw and name != BASE:
                b_all = [v for sd in sorted(raw[name])
                         if sd in raw[BASE] and raw[name][sd].get(k) != "OOM" and raw[BASE][sd].get(k) != "OOM"
                         for v in raw[BASE][sd][k]["nll_all"]]
                m_all = [v for sd in sorted(raw[name])
                         if sd in raw[BASE] and raw[name][sd].get(k) != "OOM" and raw[BASE][sd].get(k) != "OOM"
                         for v in raw[name][sd][k]["nll_all"]]
                if b_all and len(b_all) == len(m_all):
                    # Đảo dấu: diff_nll_gain = nll(base) - nll(variant) > 0 nghĩa là variant TỐT HƠN base (PPL thấp hơn)
                    cell["vs_base_nll_gain"] = paired_diff(b_all, m_all, seed=1)
                    cell["delta_ppl_all"] = cell["ppl_all"] - math.exp(min(20.0, float(np.mean(b_all))))
                b_tail = [v for sd in sorted(raw[name])
                          if sd in raw[BASE] and raw[name][sd].get(k) != "OOM" and raw[BASE][sd].get(k) != "OOM"
                          for v in raw[BASE][sd][k]["nll_tail"]]
                m_tail = [v for sd in sorted(raw[name])
                          if sd in raw[BASE] and raw[name][sd].get(k) != "OOM" and raw[BASE][sd].get(k) != "OOM"
                          for v in raw[name][sd][k]["nll_tail"]]
                if b_tail and len(b_tail) == len(m_tail):
                    cell["vs_base_tail_gain"] = paired_diff(b_tail, m_tail, seed=1)
                    cell["delta_ppl_tail"] = cell["ppl_tail"] - math.exp(min(20.0, float(np.mean(b_tail))))
            row["by_len"][k] = cell
        rows.append(row)
    return rows


@torch.no_grad()
def check_causality(model, vocab: int, seq_len: int = 48):
    """Kiểm tra tính nhân quả chặt: đổi nửa sau chuỗi không làm thay đổi logits nửa đầu."""
    model.eval()
    cut = seq_len // 2
    g = torch.Generator().manual_seed(0)
    x1 = torch.randint(0, vocab, (1, seq_len), generator=g).to(DEVICE)
    x2 = x1.clone()
    x2[:, cut:] = (x2[:, cut:] + 1) % vocab
    y1, y2 = model(x1), model(x2)
    diff = (y1[:, :cut] - y2[:, :cut]).abs().max().item()
    assert diff < 1e-4, f"Rò rỉ tương lai! max_diff={diff:.3e}"
    return diff


def merge_files(paths: list[str], out: Path):
    raw, info, calls, cfg0, eval_lens = {}, {}, {"soft": 0, "hard": 0}, None, None
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        cfg0 = cfg0 or d.get("config")
        eval_lens = eval_lens or d["config"]["eval_lens"]
        for k, v in d.get("clip_calls", {}).items():
            calls[k] = calls.get(k, 0) + v
        for name, seeds in d["raw"].items():
            raw.setdefault(name, {}).update(seeds)
        for name, seeds in d["train_info"].items():
            info.setdefault(name, {}).update(seeds)
    summary = summarize(raw, info, eval_lens)
    dump_json(dict(paper_ref="Bảng 4 Cột 1 — Language Modeling PPL ↓ (bản PDF NeurIPS)",
                   config=cfg0, merged_from=paths, clip_calls=calls,
                   summary=summary, raw=raw, train_info=info), out)
    print(f"Đã gộp {len(paths)} file → {out} ({len(summary)} biến thể)")
    return summary, eval_lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--variants", nargs="+", default=ALL_VARIANTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n_persist", type=int, default=16)
    ap.add_argument("--n_longterm", type=int, default=16)
    ap.add_argument("--mem_batch", type=int, default=16)
    ap.add_argument("--mem_impl", choices=["lib", "fast"], default="lib")
    ap.add_argument("--conv_mode", choices=["pre", "qkv"], default="qkv")
    ap.add_argument("--mem_grad_clip", type=float, default=0.0,
                    help="chặn norm grad của trạng thái bộ nhớ ở mỗi chunk (clip theo thời gian; 0: tắt); chống grad inf với bộ nhớ sâu")
    ap.add_argument("--mem_token_read", action=argparse.BooleanOptionalAction, default=True,
                    help="bộ nhớ fast: token đọc bằng M_t cộng dồn trong chunk (paper mục 3.2; mặc định). "
                         "--no-mem_token_read: đọc bằng trọng số đầu chunk như titans-pytorch (kết quả trước 13/12)")
    ap.add_argument("--mem_w_cap", type=float, default=0.0,
                    help="chặn norm trọng số bộ nhớ ở N lần lúc khởi tạo (0: tắt); chống forward ra NaN với bộ nhớ sâu")
    ap.add_argument("--inner_lr_cap", type=float, default=0.1,
                    help="trần lr θ của bộ nhớ; 0,1 làm grad lan ngược qua vòng cập nhật bộ nhớ nổ ra NaN (MAC, 12/12), "
                         "0,01 = mặc định titans-pytorch")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--batch_tokens", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=3_000_000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval_lens", type=int, nargs="+", default=[1024, 2048])
    ap.add_argument("--n_windows", type=int, default=48)
    ap.add_argument("--eval_split", choices=["val", "test"], default="test",
                    help="tập báo cáo; checkpoint luôn chọn theo val (dữ liệu cũ không có test.bin: dùng val)")
    ap.add_argument("--val_every", type=int, default=0, help="đo val mỗi bao nhiêu bước để chọn checkpoint (0: 10 lần)")
    ap.add_argument("--val_windows", type=int, default=16)
    ap.add_argument("--eval_tokens", type=int, default=4096)
    ap.add_argument("--out", default=None)
    ap.add_argument("--merge", nargs="+", default=None, help="gộp nhiều file JSON từ các phiên chạy song song")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.merge:
        out = Path(a.out) if a.out else default_out("tn2_ablation") / "ablation_lm_merged.json"
        merge_files(a.merge, out)
        return

    if a.smoke:
        root = default_out("tn1_pretrain")
        a.data = a.data or str(root / "data_smoke")
        a.d_model, a.heads, a.window, a.n_persist, a.n_longterm = 32, 2, 16, 4, 4
        a.seq_len, a.batch_tokens, a.tokens = 128, 512, 512 * 4
        a.eval_lens, a.n_windows, a.eval_tokens = [128, 256], 4, 1024
        a.seeds = [0]
        if a.variants == ALL_VARIANTS:
            a.variants = ["lmm", "lmm_noconv", "mac_lm", "mag", "mal", "ttt_lmm", "swa"]

    data_dir = Path(a.data)
    meta = json.load(open(data_dir / "meta.json", encoding="utf-8"))
    eval_sets = {L: windows_for(data_dir, L, a.n_windows if L <= a.seq_len else max(4, a.n_windows // 2), split=a.eval_split)
                 for L in a.eval_lens}
    val_set = windows_for(data_dir, a.seq_len, a.val_windows, seed=777, split="val")[0]   # chỉ để chọn checkpoint
    out = Path(a.out) if a.out else default_out("tn2_ablation") / ("ablation_lm_smoke.json" if a.smoke else "ablation_lm_v2.json")

    base = LMCfg(vocab=meta["vocab"], arch="lmm", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads,
                 window=a.window, n_persist=a.n_persist, n_longterm=a.n_longterm,
                 mem=MemCfg(heads=a.heads, depth=2, expansion=4.0, chunk=16, batch=a.mem_batch,
                            conv=True, conv_mode=a.conv_mode, impl=a.mem_impl, inner_lr_cap=a.inner_lr_cap, w_cap=a.mem_w_cap,
                            state_grad_clip=a.mem_grad_clip, token_read=a.mem_token_read))

    steps = max(1, a.tokens // a.batch_tokens)
    B = max(1, a.batch_tokens // a.seq_len)
    raw, info = {}, {}

    for name in a.variants:
        for seed in a.seeds:
            torch.manual_seed(seed)
            cfg = variant_cfg(base, name)
            model = build_model(cfg).to(DEVICE)
            if a.smoke:
                cdiff = check_causality(model, meta["vocab"], seq_len=48)
                print(f"  [causal OK] {name:14s} max_diff={cdiff:.2e}", flush=True)
                model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(int(a.warmup_frac * steps), steps, min_ratio=0.1))
            stepper = MicroStepper(model, opt, sched)
            train = Windows(data_dir / "train.bin", a.seq_len, seed=100 * seed + 7)

            t0, tok_seen, log = time.time(), 0, []
            val_every = a.val_every or max(1, steps // 10)
            best = dict(loss=float("inf"), step=-1, state=None)
            for step in range(steps):
                x = train.batch(B).to(DEVICE)
                st = stepper.step((x,), lambda bx: lm_loss(model, bx), step)
                tok_seen += B * a.seq_len
                if st is None:
                    continue
                if (step + 1) % val_every == 0 or step == steps - 1:
                    model.eval()
                    vl = float(np.mean(eval_windows_nll(model, val_set, a.eval_tokens)[0]))
                    model.train()
                    if vl < best["loss"]:
                        best = dict(loss=vl, step=step + 1,
                                    state={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
                    log.append(dict(step=step + 1, val_loss=vl))
                if step % max(1, steps // 5) == 0 or step == steps - 1:
                    el = time.time() - t0
                    log.append(dict(step=step, loss=st["loss"], tok_per_s=tok_seen / max(el, 1e-6)))
                    print(f"  [{name:14s} s{seed}] bước {step:4d}/{steps} loss={st['loss']:.3f} "
                          f"ppl={math.exp(min(20.0, st['loss'])):.1f} | {tok_seen / max(el, 1e-6):.0f} tok/s", flush=True)
            el = time.time() - t0
            if best["state"] is not None:
                model.load_state_dict(best["state"])       # checkpoint chọn theo val
            print(f"    [chọn] {name:14s} s{seed}: checkpoint bước {best['step']} (val loss {best['loss']:.4f}); "
                  f"báo cáo trên {a.eval_split}", flush=True)
            model.eval()

            cells = {}
            for L in a.eval_lens:
                xw, src = eval_sets[L]
                try:
                    na, nt = eval_windows_nll(model, xw, a.eval_tokens)
                    cells[str(L)] = dict(nll_all=na, nll_tail=nt, source=src)
                    print(f"    [eval] {name:14s} s{seed} L={L:5d} ppl={math.exp(min(20.0, np.mean(na))):7.2f} "
                          f"ppl_tail={math.exp(min(20.0, np.mean(nt))):7.2f} ({src})", flush=True)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    cells[str(L)] = "OOM"
                    print(f"    [eval] {name:14s} s{seed} L={L:5d} OOM", flush=True)

            raw.setdefault(name, {})[str(seed)] = cells
            info.setdefault(name, {})[str(seed)] = dict(
                cfg=cfg.to_dict(), params=count_params(model), steps=steps, selected_step=best["step"],
                selected_val_loss=best["loss"], eval_split=a.eval_split,
                minutes=el / 60, tok_per_s=tok_seen / max(el, 1e-6),
                oom_events=stepper.oom_events, skipped_steps=stepper.skipped, rollbacks=stepper.rollbacks, log=log)

            del model, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Ghi kết quả sau mỗi (biến thể, seed) để không mất tiến độ nếu phiên dừng sớm
            summary = summarize(raw, info, a.eval_lens)
            dump_json(dict(paper_ref="Bảng 4 Cột 1 — Language Modeling PPL ↓ (bản PDF NeurIPS)",
                           config=vars(a), clip_calls=dict(CALLS), summary=summary, raw=raw, train_info=info), out)

    print(f"\n{'biến thể':16s}" + "".join(f"{'PPL@' + str(L):>12s}" for L in a.eval_lens) + f"  so với {BASE}@{a.eval_lens[0]}")
    for r in summarize(raw, info, a.eval_lens):
        cols = []
        for L in a.eval_lens:
            c = r["by_len"][str(L)]
            cols.append(f"{'OOM':>12s}" if c == "OOM" else f"{c['ppl_all']:12.2f}")
        c0 = r["by_len"][str(a.eval_lens[0])]
        vs = c0.get("vs_base_nll_gain") if isinstance(c0, dict) else None
        vs_s = f"Δppl={c0['delta_ppl_all']:+.2f} ({vs['verdict']})" if vs else ""
        print(f"{r['variant']:16s}" + "".join(cols) + f"  {vs_s}")


if __name__ == "__main__":
    main()
