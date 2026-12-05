"""Tương quan logP(gold) giữa memory / reset / full, ghép theo item."""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = [
    ("v4 pair", os.path.join(HERE, "titans", "output", "eval_titans_items.csv")),
    ("v3", os.path.join(ROOT, "tinyllama_sanity_v3", "titans", "output", "eval_titans_items.csv")),
    ("v2", os.path.join(ROOT, "tinyllama_sanity_v2", "titans", "output", "eval_titans_items.csv")),
]


def corr(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx * dy else float("nan")


for name, path in RUNS:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by = {}
    for r in rows:
        if r["tset"] != "id" or r["cond"] != "clean":
            continue
        by.setdefault((int(r["distance"]), int(r["i"])), {})[r["mode"]] = float(r["gold_lp"])
    pairs = [v for v in by.values() if {"memory", "reset", "full"} <= v.keys()]
    print(f"{name:8s} n={len(pairs):3d} | corr(mem,full)={corr([p['memory'] for p in pairs], [p['full'] for p in pairs]):+.3f}"
          f" | corr(reset,full)={corr([p['reset'] for p in pairs], [p['full'] for p in pairs]):+.3f}"
          f" | corr(mem,reset)={corr([p['memory'] for p in pairs], [p['reset'] for p in pairs]):+.3f}")
