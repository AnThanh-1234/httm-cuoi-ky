"""Ghép output hai kernel Bước A2 thành web/docs/sniah_a2_results.json, kèm so sánh theo cặp Titans − biến thể khác.

Usage: python notebooks/merge_a2.py <part.json> <part.json> [<part.json> ...] [--out out.json]
Mẫu test sinh từ cùng seed và cùng dữ liệu ở cả hai kernel, nên mỗi câu hỏi khớp nhau theo chỉ số.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEST_OF = {"mqar": "capacity", "niah": "real_text", "overwrite": "overwrite"}


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [0.0, 0.0]
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def merge(parts: list[dict]) -> dict:
    cfg = parts[0]["config"]
    for p in parts[1:]:
        assert p["config"] == cfg, ("hai kernel có cấu hình khác nhau (mem_batch/train_lens/batch...), không ghép theo cặp được: "
                                    f"{ {k: (p['config'].get(k), cfg.get(k)) for k in cfg if p['config'].get(k) != cfg.get(k)} }")
    raw, stale, gating, traces, train, logs = {}, {}, {}, {}, {}, {}
    for p in parts:
        raw.update(p["raw"]); stale.update(p["stale"]); gating.update(p["gating"]); traces.update(p["traces"]); train.update(p["train"])
        logs.update(p["train_logs"])
    order = ["titans", "titans_lowbias", "titans_surprise", "titans_mask", "titans_hc", "titans_mask_hc", "linear", "no_momentum", "no_decay", "ttt_linear", "swa_only"]
    variants = [v for v in order if v in raw] + sorted(v for v in raw if v not in order)
    cells = [tuple(c) for c in cfg["eval_cells"]]
    key = lambda c: f"{c[0]}|{c[1]}|{c[2]}"
    seeds = sorted(raw[variants[0]])

    def per_q(v, c, src=raw):
        return np.mean([src[v][s][key(c)] for s in seeds], 0)

    rows, paired = [], []
    for v in variants:
        for i, c in enumerate(cells):
            pooled = sum((raw[v][s][key(c)] for s in seeds), [])
            st = sum((stale[v][s][key(c)] for s in seeds), [])
            rows.append(dict(variant=v, test=TEST_OF[c[0]], task=c[0], length=c[1], param=c[2], n=len(pooled),
                             acc=float(np.mean(pooled)), ci95=boot(pooled, seed=i),
                             per_seed=[float(np.mean(raw[v][s][key(c)])) for s in seeds],
                             stale=float(np.mean(st)) if c[0] == "overwrite" else None))
    if "titans" in raw:
        for o in variants:
            if o == "titans":
                continue
            for i, c in enumerate(cells):
                d = per_q("titans", c) - per_q(o, c)
                paired.append(dict(other=o, task=c[0], length=c[1], param=c[2], diff=float(d.mean()), ci95=boot(d, seed=100 + i)))
    paired_ttt = []                   # các biến thể Titans − TTT-Linear (để xem bản đã sửa đứng ở đâu so với TTT)
    if "ttt_linear" in raw:
        for o in variants:
            if o in ("ttt_linear", "swa_only"):
                continue
            for i, c in enumerate(cells):
                d = per_q(o, c) - per_q("ttt_linear", c)
                paired_ttt.append(dict(variant=o, task=c[0], length=c[1], param=c[2], diff=float(d.mean()), ci95=boot(d, seed=300 + i)))
    hardest = {"capacity": max((c for c in cells if c[0] == "mqar"), key=lambda c: c[2]),
               "real_text": max((c for c in cells if c[0] == "niah"), key=lambda c: c[1]),
               "overwrite": max((c for c in cells if c[0] == "overwrite"), key=lambda c: (c[1], c[2]))}
    verdicts = {}
    for t, c in (hardest.items() if "titans" in raw else []):
        vs = {p["other"]: p for p in paired if (p["task"], p["length"], p["param"]) == c}
        verdicts[t] = dict(cell=list(c), titans_acc=next(r["acc"] for r in rows if r["variant"] == "titans" and (r["task"], r["length"], r["param"]) == c),
                           beats=[o for o, p in vs.items() if p["ci95"][0] > 0],
                           loses_to=[o for o, p in vs.items() if p["ci95"][1] < 0],
                           ties=[o for o, p in vs.items() if p["ci95"][0] <= 0 <= p["ci95"][1]])
    health, warnings = {}, []
    chance = float(np.log(10))           # đáp án là chuỗi chữ số: đoán ngẫu nhiên ≈ ln 10 ≈ 2,30 nat/token
    for v in variants:
        if v == "swa_only":
            continue
        per = []
        for s_ in seeds:
            t = train[v][s_]; lg = logs[v][s_]
            fl = float(np.mean([x["answer_loss"] for x in lg[-5:]])) if lg else float("nan")
            per.append(dict(seed=s_, steps_done=t["steps_done"], effective_steps=t.get("effective_steps", t["steps_done"]),
                            oom_events=t.get("oom_events", 0), dropped_lens=t.get("dropped_lens", []), final_loss=fl))
            if per[-1]["effective_steps"] < 0.9 * cfg["train_steps"]:
                warnings.append(f"{v} seed {s_}: chỉ {per[-1]['effective_steps']}/{cfg['train_steps']} bước hiệu dụng (hết giờ hoặc OOM)")
            if per[-1]["dropped_lens"]:
                warnings.append(f"{v} seed {s_}: độ dài {per[-1]['dropped_lens']} bị loại vì OOM")
            if not fl < 0.9 * chance:
                warnings.append(f"{v} seed {s_}: loss cuối {fl:.2f} gần mức đoán ngẫu nhiên ({chance:.2f}), mô hình chưa học nên kết quả không nói gì về cơ chế")
        health[v] = per
    return dict(source="Bước A2 · các trường hợp Titans nên thắng (dung lượng, văn bản thật, ghi đè)",
                config=cfg, variants=variants, seeds=seeds, results=rows, paired_vs_titans=paired, paired_vs_ttt=paired_ttt, verdicts=verdicts,
                gating=gating, traces=traces, train=train, health=health, warnings=warnings,
                comparable=not warnings, probe={p['part']: p.get('probe', {}) for p in parts},
                minutes_total={p["part"]: p["minutes_total"] for p in parts})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # console Windows (cp932/cp1252) không in được tiếng Việt
    args = sys.argv[1:]
    out = ROOT / "web" / "docs" / "sniah_a2_results.json"
    if "--out" in args:
        i = args.index("--out"); out = Path(args[i + 1]); args = args[:i] + args[i + 2:]
    ins = [json.loads(Path(a).read_text(encoding="utf-8")) for a in args]
    res = merge(ins)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("đã ghi", out)
    for t, v in res["verdicts"].items():
        print(t, v)
    print("CÓ THỂ SO SÁNH:", res["comparable"])
    for w in res["warnings"]:
        print("  CẢNH BÁO:", w)
