"""Tóm tắt Titans sanity v3 và so với v1/v2."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = [
    ("Titans v3", os.path.join(HERE, "titans", "output"), "eval_titans.json", "train_titans.log.json"),
    ("Titans v2", os.path.join(ROOT, "tinyllama_sanity_v2", "titans", "output"), "eval_titans.json", "train_titans.log.json"),
    ("Titans v1", os.path.join(ROOT, "tinyllama_sanity", "titans", "output"), "eval_titans.json", "train_titans.log.json"),
]


def ci(xs):
    return f"[{xs[0]:+.3f},{xs[1]:+.3f}]" if xs else "-"


for name, out, ef, lf in RUNS:
    print(f"\n{'=' * 82}\n{name}\n{'=' * 82}")
    p = os.path.join(out, ef)
    if not os.path.exists(p):
        print("CHƯA CÓ:", p)
        continue
    e = json.load(open(p, encoding="utf-8"))
    cfg = e.get("cfg", {})
    print("cfg:", {k: cfg.get(k) for k in ["ans_lambda", "ans_repeat", "event_repeat", "prior_reg",
                                           "freeze_answer_write", "out_init_std", "gate_init", "tbptt", "sanity_only"]})
    print("write speed:", {k: v for k, v in cfg.get("spec", {}).items() if "LR" in k or "CAP" in k})
    print(f"steps={e.get('train_steps')} sanity={e.get('sanity_only')} gate={e.get('retrieval_gate')}")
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
    lp = os.path.join(out, lf)
    if os.path.exists(lp):
        a = json.load(open(lp, encoding="utf-8")).get("train_loss_answer", [])
        if a:
            print(f"loss đáp án: đầu30={statistics.mean(a[:30]):.3f} | cuối30={statistics.mean(a[-30:]):.3f} | min={min(a):.3f}")
    print("eval_loss:", {k: round(v, 4) for k, v in e.get("eval_loss", {}).items()})
