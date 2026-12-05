"""Tóm tắt Titans v5 read+canary và so v4/v3."""
import csv
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = [
    ("Titans v5 read+canary", os.path.join(HERE, "titans", "output")),
    ("Titans v4 pair", os.path.join(ROOT, "tinyllama_sanity_v4_pair", "titans", "output")),
    ("Titans v3", os.path.join(ROOT, "tinyllama_sanity_v3", "titans", "output")),
]


def ci(xs):
    return f"[{xs[0]:+.3f},{xs[1]:+.3f}]" if xs else "-"


def corr(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx * dy else float("nan")


for name, out in RUNS:
    print(f"\n{'=' * 84}\n{name}\n{'=' * 84}")
    p = os.path.join(out, "eval_titans.json")
    if not os.path.exists(p):
        print("CHƯA CÓ:", p)
        continue
    e = json.load(open(p, encoding="utf-8"))
    cfg = e.get("cfg", {})
    print("cfg:", {k: cfg.get(k) for k in ["ans_repeat", "event_repeat", "prior_reg", "paired_write",
                                            "read_sup_lambda", "canary_p", "freeze_answer_write", "out_init_std",
                                            "gate_init", "tbptt"]})
    print("gate:", e.get("retrieval_gate"))
    for tset, conds in e.get("retrieval", {}).items():
        for cond, byd in conds.items():
            print(f"\n-- {tset}/{cond} --")
            print(f"{'d':>3} {'window':>15} {'reset':>15} {'memory':>15} {'full':>15} {'mem-win CI':>18} {'mem-res CI':>18}")
            for d, cell in sorted(byd.items(), key=lambda kv: int(kv[0])):
                def cs(k):
                    v = cell.get(k)
                    return f"{v['top1']:.2f}/{v['gold_logp']:.2f}" if v else "-"
                print(f"{d:>3} {cs('window'):>15} {cs('reset'):>15} {cs('memory'):>15} {cs('full'):>15} "
                      f"{ci(cell.get('memory_minus_window', {}).get('top1_ci95')):>18} "
                      f"{ci(cell.get('memory_minus_reset', {}).get('top1_ci95')):>18}")
    lp = os.path.join(out, "train_titans.log.json")
    if os.path.exists(lp):
        a = json.load(open(lp, encoding="utf-8")).get("train_loss_answer", [])
        if a:
            print(f"loss đáp án: đầu30={statistics.mean(a[:30]):.3f} | cuối30={statistics.mean(a[-30:]):.3f} | min={min(a):.3f}")
    print("eval_loss:", {k: round(v, 4) for k, v in e.get("eval_loss", {}).items()})
    cp = os.path.join(out, "eval_titans_items.csv")
    if os.path.exists(cp):
        by = {}
        for r in csv.DictReader(open(cp, encoding="utf-8")):
            if r["tset"] == "id" and r["cond"] == "clean":
                by.setdefault((int(r["distance"]), int(r["i"])), {})[r["mode"]] = float(r["gold_lp"])
        pairs = [v for v in by.values() if {"memory", "reset", "full"} <= v.keys()]
        print(f"corr n={len(pairs)} | mem/full={corr([p['memory'] for p in pairs], [p['full'] for p in pairs]):+.3f}"
              f" | reset/full={corr([p['reset'] for p in pairs], [p['full'] for p in pairs]):+.3f}"
              f" | mem/reset={corr([p['memory'] for p in pairs], [p['reset'] for p in pairs]):+.3f}")
