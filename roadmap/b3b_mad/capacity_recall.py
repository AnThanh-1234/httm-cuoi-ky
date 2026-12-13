"""Bài ép dung lượng bộ nhớ (kiểm chứng mục 3.1 của paper: bộ nhớ sâu biểu diễn được nhiều liên kết hơn bộ nhớ tuyến tính).

Giả thuyết (ghi TRƯỚC khi chạy):
  H1. Truy hồi N cặp key-value (kiểu MQAR): bộ nhớ tuyến tính (Linear, L_M = 1) là ma trận d_h × d_h mỗi head (d_h = 32)
      nên chỉ lưu sạch khoảng d_h cặp; khi N vượt xa d_h độ chính xác của Linear phải sụp nhanh hơn LMM (MLP 2 lớp).
  H2. Ghi đè (cùng một key được ghi nhiều lần với giá trị mới, hỏi giá trị mới nhất): bỏ decay (−Decay) không xoá được
      liên kết cũ nên phải kém LMM.
  H3. Hybrid MAC / MAL / MAG ≥ LMM (có thêm attention cửa sổ ngắn).
Mọi kết quả đều được báo cáo, kể cả khi ngược giả thuyết.

Dữ liệu sinh ngẫu nhiên mới ở mỗi bước (không có tập train cố định nên không học thuộc được); val/test cố định, chọn checkpoint
theo val, báo test. Chấm điểm chỉ ở các vị trí hỏi.

  capacity N: k1 v1 k2 v2 … kN vN | q1 a1 … qQ aQ      (N key khác nhau, Q = min(N, 64) câu hỏi về các key ngẫu nhiên đã ghi)
  overwrite : W lần ghi từ P key (mỗi key được ghi lại ~W/P lần, giá trị mới ngẫu nhiên) | hỏi P key, đáp án = giá trị cuối

Chạy:
  python -m roadmap.b3b_mad.capacity_recall --variants lmm lmm_linear --out cap.json
  python -m roadmap.b3b_mad.capacity_recall --smoke
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, MemCfg, build_model, count_params, variant_cfg
from roadmap.common.train_utils import cosine_lambda

N_KEYS, N_VALS = 256, 64           # token: key 0..255, value 256..319 (đổi bằng --n_vals)
VOCAB = N_KEYS + N_VALS
MAX_Q = 64


def level_list(names):
    out = []
    for s in names:
        if s.startswith("cap"):
            out.append(dict(name=s, kind="capacity", n=int(s[3:])))
        elif s.startswith("ow"):            # ow32x256: 32 key, 256 lần ghi
            p, w = s[2:].split("x")
            out.append(dict(name=s, kind="overwrite", p=int(p), w=int(w)))
        else:
            raise ValueError(s)
    return out


def make_batch(lv, B, rng):
    """Trả về ids (B, T), tgt (B, T), mask (B, T): mask đúng ở vị trí câu hỏi, tgt là value cần đoán (token kế tiếp)."""
    if lv["kind"] == "capacity":
        n = lv["n"]
        q = min(n, MAX_Q)
        keys = np.argsort(rng.random((B, N_KEYS)), axis=1)[:, :n]                    # n key khác nhau
        vals = N_KEYS + rng.integers(0, N_VALS, (B, n))
        qi = np.argsort(rng.random((B, n)), axis=1)[:, :q]                             # hỏi q key khác nhau
        ctx = np.stack([keys, vals], 2).reshape(B, 2 * n)
        qk = np.take_along_axis(keys, qi, 1)
        qv = np.take_along_axis(vals, qi, 1)
    else:
        p, w = lv["p"], lv["w"]
        q = p
        pool = np.argsort(rng.random((B, N_KEYS)), axis=1)[:, :p]
        # mỗi key xuất hiện đều w/p lần, thứ tự ngẫu nhiên
        slots = np.argsort(rng.random((B, w)), axis=1) % p
        keys = np.take_along_axis(pool, slots, 1)
        vals = N_KEYS + rng.integers(0, N_VALS, (B, w))
        ctx = np.stack([keys, vals], 2).reshape(B, 2 * w)
        last = np.zeros((B, p), dtype=np.int64)
        for t in range(w):                                                             # giá trị cuối của mỗi key
            last[np.arange(B), slots[:, t]] = vals[:, t]
        qi = np.argsort(rng.random((B, p)), axis=1)
        qk = np.take_along_axis(pool, qi, 1)
        qv = np.take_along_axis(last, qi, 1)
    qa = np.stack([qk, qv], 2).reshape(B, 2 * q)
    ids = np.concatenate([ctx, qa], 1).astype(np.int64)
    tgt = np.zeros_like(ids)
    mask = np.zeros(ids.shape, dtype=bool)
    pos = ctx.shape[1] + 2 * np.arange(q)                                              # vị trí key hỏi → đoán value kế tiếp
    tgt[:, pos] = qv
    mask[:, pos] = True
    return ids, tgt, mask


def fixed_set(lv, n, seed, B=128):
    rng = np.random.default_rng(seed)
    return [make_batch(lv, min(B, n - i), rng) for i in range(0, n, B)]


def build(a, variant, seq_len):
    chunk = a.chunk
    base = LMCfg(vocab=VOCAB, arch="lmm", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads,
                 window=min(a.window, seq_len), n_persist=a.n_persist, n_longterm=16,
                 mem=MemCfg(heads=a.heads, depth=2, expansion=4.0, chunk=chunk, batch=chunk, conv=True, conv_mode="qkv",
                            impl="fast", inner_lr_cap=a.inner_lr_cap, state_grad_clip=a.mem_grad_clip,
                            token_read=a.mem_token_read))
    return build_model(variant_cfg(base, variant)).to(DEVICE)


@torch.no_grad()
def accuracy(model, batches):
    model.eval()
    hit = tot = 0
    for ids, tgt, mask in batches:
        ids, tgt, mask = (torch.from_numpy(t).to(DEVICE) for t in (ids, tgt, mask))
        pred = model(ids).float().argmax(-1)
        hit += int(((pred == tgt) & mask).sum())
        tot += int(mask.sum())
    model.train()
    return hit / max(tot, 1)


def run_one(a, variant, lv, cap_s, seed):
    torch.manual_seed(seed)
    probe = make_batch(lv, 1, np.random.default_rng(0))[0]
    T = probe.shape[1]
    model = build(a, variant, T)
    val = fixed_set(lv, a.n_eval, 1000 + seed)
    test = fixed_set(lv, a.n_eval, 2000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(max(1, a.steps // 20), a.steps, min_ratio=0.0))
    rng = np.random.default_rng(seed)
    every = max(1, a.steps // a.n_val_checks)
    best = dict(val=-1.0, step=-1, state=None)
    t0, done, curve, nonfinite = time.time(), 0, [], 0
    model.train()
    for step in range(a.steps):
        ids, tgt, mask = (torch.from_numpy(t).to(DEVICE) for t in make_batch(lv, a.batch, rng))
        logits = model(ids).float()
        loss = F.cross_entropy(logits[mask], tgt[mask])
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            nonfinite += 1
            sched.step()
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        done = step + 1
        over = time.time() - t0 > cap_s
        if done % every == 0 or done == a.steps or over:
            v = accuracy(model, val)
            curve.append([done, round(v, 4), round(float(loss), 4)])
            if v > best["val"]:
                best = dict(val=v, step=done, state={k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()})
        if over:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    acc = accuracy(model, test)
    res = dict(variant=variant, level=lv["name"], seq_len=T, val=best["val"], test=acc, best_step=best["step"],
               steps_done=done, steps_planned=a.steps, hit_time_cap=done < a.steps, nonfinite=nonfinite,
               minutes=(time.time() - t0) / 60, params=count_params(model), curve=curve)
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["lmm", "lmm_linear"])
    ap.add_argument("--levels", nargs="+", default=["cap16", "cap32", "cap64", "cap128", "cap256", "ow32x256"])
    ap.add_argument("--n_vals", type=int, default=64, help="số giá trị khác nhau (đoán mò = 1/n_vals)")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--n_eval", type=int, default=1024)
    ap.add_argument("--n_val_checks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4, help="d_h = d_model / heads = 32: dung lượng lý thuyết của Linear")
    ap.add_argument("--window", type=int, default=32, help="cửa sổ attention của hybrid, ngắn hơn chuỗi để buộc dùng bộ nhớ")
    ap.add_argument("--n_persist", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--inner_lr_cap", type=float, default=0.1)
    ap.add_argument("--mem_grad_clip", type=float, default=1.0)
    ap.add_argument("--mem_token_read", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--budget_h", type=float, default=9.5, help="tổng giờ cho cả job (chốt an toàn)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global N_VALS, VOCAB
    N_VALS, VOCAB = a.n_vals, N_KEYS + a.n_vals
    if a.smoke:
        a.d_model, a.heads, a.n_persist, a.steps, a.batch, a.n_eval, a.n_val_checks = 32, 2, 4, 3, 8, 16, 1
        a.levels = ["cap16", "ow8x32"]
    out = a.out or default_out("b3b_mad") / ("capacity_smoke.json" if a.smoke else "capacity.json")
    levels = level_list(a.levels)
    rows, t0 = [], time.time()
    total = len(levels) * len(a.variants)
    for lv in levels:
        for v in a.variants:
            # chốt an toàn giới hạn 12 giờ của Kaggle: giờ còn lại chia đều cho các lượt còn lại (bình thường không chạm tới)
            cap_s = (a.budget_h * 3600 - (time.time() - t0)) / (total - len(rows))
            r = run_one(a, v, lv, cap_s, a.seed)
            rows.append(r)
            print(f"{lv['name']:10s} {v:14s} test={100 * r['test']:5.1f}% val={100 * r['val']:5.1f}% (bước {r['best_step']}/"
                  f"{r['steps_done']}{' — hết giờ' if r['hit_time_cap'] else ''}, {r['minutes']:.1f} phút; tổng "
                  f"{(time.time() - t0) / 60:.0f} phút)", flush=True)
            summary = {}
            for x in rows:
                summary.setdefault(x["variant"], {})[x["level"]] = 100 * x["test"]
            dump_json(dict(experiment="Ép dung lượng bộ nhớ (MQAR + ghi đè)", config=vars(a), eval_split="test",
                           selection="checkpoint chọn theo val; summary là độ chính xác test ở vị trí hỏi (%)",
                           summary=summary, runs=rows), out)
    print("\n" + f"{'biến thể':14s} " + " ".join(f"{lv['name']:>9s}" for lv in levels))
    for v, d in summary.items():
        print(f"{v:14s} " + " ".join(f"{d.get(lv['name'], float('nan')):9.1f}" for lv in levels))


if __name__ == "__main__":
    main()
