"""Tóm tắt v7 hybrid: memory (fast-weight + KV) vs fw_only (chỉ fast-weight), so v6/v5."""
import csv
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = [
    ("v7 hybrid (mem vs fw_only)", os.path.join(HERE, "titans", "output")),
    ("v6 KV explicit", os.path.join(ROOT, "tinyllama_sanity_v6_kv", "titans", "output")),
    ("v5 read+canary", os.path.join(ROOT, "tinyllama_sanity_v5_readcanary", "titans", "output")),
]


def ci(xs):
    return f"[{xs[0]:+.3f},{xs[1]:+.3f}]" if xs else "-"


for name, out in RUNS:
    print(f"\n{'=' * 90}\n{name}\n{'=' * 90}")
    p = os.path.join(out, "eval_titans.json")
    if not os.path.exists(p):
        print("CHƯA CÓ:", p)
        continue
    e = json.load(open(p, encoding="utf-8"))
    cfg = e.get("cfg", {})
    print("cfg:", {k: cfg.get(k) for k in ["hybrid_kv", "kv_tail", "paired_write", "read_sup_lambda",
                                           "canary_p", "prior_reg", "tbptt"]})
    print("gate:", e.get("retrieval_gate"))
    for tset, conds in e.get("retrieval", {}).items():
        for cond, byd in conds.items():
            print(f"\n-- {tset}/{cond} --")
            header = f"{'d':>3} {'window':>14} {'reset':>14} {'memory':>14} {'fw_only':>14} {'full':>14} {'mem-win CI':>18} {'mem-res CI':>18}"
            print(header)
            for d, cell in sorted(byd.items(), key=lambda kv: int(kv[0])):
                def cs(k):
                    v = cell.get(k)
                    return f"{v['top1']:.2f}/{v['gold_logp']:.2f}" if v else "-"
                print(f"{d:>3} {cs('window'):>14} {cs('reset'):>14} {cs('memory'):>14} {cs('fw_only'):>14} {cs('full'):>14} "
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
                by[(int(r["distance"]), int(r["i"]))].setdefault("_top1", {})[r["mode"]] = float(r["top1"])
        pairs = [v for v in by.values() if {"memory", "reset", "full"} <= v.keys()]
        if pairs:
            def corr(x, y):
                n = len(x)
                mx, my = sum(x) / n, sum(y) / n
                dx = sum((a - mx) ** 2 for a in x) ** 0.5
                dy = sum((b - my) ** 2 for b in y) ** 0.5
                return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (dx * dy) if dx * dy else float("nan")
            print(f"corr n={len(pairs)} | mem/full={corr([p['memory'] for p in pairs], [p['full'] for p in pairs]):+.3f}"
                  f" | mem/reset={corr([p['memory'] for p in pairs], [p['reset'] for p in pairs]):+.3f}")
        fw = [v for v in by.values() if "fw_only" in v]
        if fw:
            print(f"fw_only top-1: {sum(v['_top1']['fw_only'] for v in fw) / len(fw):.3f}"
                  f" | memory top-1: {sum(v['_top1']['memory'] for v in fw) / len(fw):.3f}"
                  f" | reset top-1: {sum(v['_top1']['reset'] for v in fw) / len(fw):.3f} (n={len(fw)})")
