"""Tóm tắt v9b full 3000 bước (KV) và so sánh với v8 hard sanity."""
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = [
    ("v9b KV full 3000", os.path.join(HERE, "titans", "output")),
    ("v8 KV hard sanity 300", os.path.join(ROOT, "tinyllama_sanity_v8_hard", "titans", "output")),
]


def ci(xs):
    return f"[{xs[0]:+.3f},{xs[1]:+.3f}]" if xs else "-"


def corr(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    dx = sum((a - mx) ** 2 for a in x) ** 0.5
    dy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (dx * dy) if dx * dy else float("nan")


for name, out in RUNS:
    print(f"\n{'=' * 86}\n{name}\n{'=' * 86}")
    p = os.path.join(out, "eval_titans.json")
    if not os.path.exists(p):
        print("CHƯA CÓ:", p)
        continue
    e = json.load(open(p, encoding="utf-8"))
    print("cfg:", {k: e.get("cfg", {}).get(k) for k in ["full_run", "hard_sanity", "event_repeat", "kv_tail", "tbptt", "max_steps"]})
    print("gate:", e.get("retrieval_gate"))
    for tset, conds in e.get("retrieval", {}).items():
        for cond, byd in conds.items():
            print(f"\n-- {tset}/{cond} --")
            print(f"{'d':>3} {'window':>14} {'reset':>14} {'memory':>14} {'full':>14} {'mem-win CI':>18} {'mem-res CI':>18}")
            for d, cell in sorted(byd.items(), key=lambda kv: int(kv[0])):
                def cs(k):
                    v = cell.get(k)
                    return f"{v['top1']:.2f}/{v['gold_logp']:.2f}" if v else "-"
                print(f"{d:>3} {cs('window'):>14} {cs('reset'):>14} {cs('memory'):>14} {cs('full'):>14} "
                      f"{ci(cell.get('memory_minus_window', {}).get('top1_ci95')):>18} "
                      f"{ci(cell.get('memory_minus_reset', {}).get('top1_ci95')):>18}")
    lp = os.path.join(out, "train_titans.log.json")
    if os.path.exists(lp):
        a = json.load(open(lp, encoding="utf-8")).get("train_loss_answer", [])
        if a:
            print(f"loss đáp án: n={len(a)} | đầu30={statistics.mean(a[:30]):.3f} "
                  f"| cuối30={statistics.mean(a[-30:]):.3f} | min={min(a):.3f}")
    print("eval_loss:", {k: round(v, 4) for k, v in e.get("eval_loss", {}).items()})
    cp = os.path.join(out, "eval_titans_items.csv")
    if os.path.exists(cp):
        by = {}
        for r in csv.DictReader(open(cp, encoding="utf-8")):
            if r["tset"] == "id" and r["cond"] == "clean":
                by.setdefault((int(r["distance"]), int(r["i"])), {})[r["mode"]] = float(r["gold_lp"])
        pairs = [v for v in by.values() if {"memory", "reset", "full"} <= v.keys()]
        if pairs:
            print(f"corr n={len(pairs)} | mem/full={corr([p['memory'] for p in pairs], [p['full'] for p in pairs]):+.3f}"
                  f" | mem/reset={corr([p['memory'] for p in pairs], [p['reset'] for p in pairs]):+.3f}")
