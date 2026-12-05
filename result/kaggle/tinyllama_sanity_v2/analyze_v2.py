"""Tóm tắt sanity v2 và so với v1."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(os.path.dirname(HERE), "tinyllama_sanity")
RUNS = {
    "TTT-MLP v2": (HERE, "ttt", "eval_ttt_mlp.json", "train_ttt_mlp.log.json"),
    "Titans v2": (HERE, "titans", "eval_titans.json", "train_titans.log.json"),
}
V1_RUNS = {
    "TTT-MLP v1": (os.path.join(V1, "ttt", "output"), "eval_ttt_mlp.json", "train_ttt_mlp.log.json"),
    "Titans v1": (os.path.join(V1, "titans", "output"), "eval_titans.json", "train_titans.log.json"),
}


def ci(xs):
    if not xs:
        return "-"
    return f"[{xs[0]:+.3f},{xs[1]:+.3f}]"


def show(name, out, eval_file, log_file):
    print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
    p = os.path.join(out, eval_file)
    if not os.path.exists(p):
        print("CHƯA CÓ:", p)
        return None
    e = json.load(open(p, encoding="utf-8"))
    cfg = e.get("cfg", {})
    keys = ["ans_lambda", "ans_repeat", "freeze_answer_write", "out_init_std", "gate_init",
            "tbptt", "seed", "sanity_only"]
    print("cfg:", {k: cfg.get(k) for k in keys})
    spec = cfg.get("spec", {})
    print("write speed:", {k: v for k, v in spec.items() if "LR" in k or "CAP" in k})
    print(f"steps={e.get('train_steps')} sanity={e.get('sanity_only')} memory={e.get('memory')}")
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
    print("retrieval_gate:", e.get("retrieval_gate"))
    ans = None
    lp = os.path.join(out, log_file)
    if os.path.exists(lp):
        d = json.load(open(lp, encoding="utf-8"))
        a = d.get("train_loss_answer", [])
        if a:
            ans = statistics.mean(a[-30:])
            print(f"loss đáp án: đầu30={statistics.mean(a[:30]):.3f} | cuối30={ans:.3f} | min={min(a):.3f} | n={len(a)}")
        w = d.get("train_loss_wiki", [])
        if w:
            print("loss wiki (10 cuối):", round(statistics.mean(w[-10:]), 4))
    return ans


print("#" * 78 + "\nSANITY V2\n" + "#" * 78)
for name, (base, sub, ef, lf) in RUNS.items():
    show(name, os.path.join(base, sub, "output"), ef, lf)

print("\n" + "#" * 78 + "\nSO SÁNH V1 (để tiện đối chiếu)\n" + "#" * 78)
for name, (out, ef, lf) in V1_RUNS.items():
    show(name, out, ef, lf)
