"""Tóm tắt kết quả sanity 300 bước của 2 kernel TinyLlama memory."""
import json
import os
import statistics

BASE = os.path.dirname(os.path.abspath(__file__))
RUNS = {
    "TTT-MLP": (os.path.join(BASE, "ttt", "output"), "eval_ttt_mlp.json", "train_ttt_mlp.log.json"),
    "Titans": (os.path.join(BASE, "titans", "output"), "eval_titans.json", "train_titans.log.json"),
}


def fmt_ci(xs):
    if not xs:
        return "-"
    lo, hi = xs
    return f"[{lo:+.3f},{hi:+.3f}]"


for name, (out, eval_file, log_file) in RUNS.items():
    print(f"\n{'=' * 72}\n{name}\n{'=' * 72}")
    p = os.path.join(out, eval_file)
    if not os.path.exists(p):
        print("CHƯA CÓ", p)
        continue
    e = json.load(open(p, encoding="utf-8"))
    print(f"steps={e.get('train_steps')} sanity={e.get('sanity_only')} memory={e.get('memory')}")
    S = e.get("retrieval", {})
    for tset, conds in S.items():
        for cond, byd in conds.items():
            print(f"\n-- {tset}/{cond} --")
            print(f"{'d':>3} {'window':>15} {'reset':>15} {'memory':>15} {'full':>15} {'mem-win CI':>18} {'mem-res CI':>18}")
            for d, cell in sorted(byd.items(), key=lambda kv: int(kv[0])):
                def cellstr(k):
                    v = cell.get(k)
                    return f"{v['top1']:.2f}/{v['gold_logp']:.2f}" if v else "-"
                mw = cell.get("memory_minus_window", {})
                mr = cell.get("memory_minus_reset", {})
                print(f"{d:>3} {cellstr('window'):>15} {cellstr('reset'):>15} {cellstr('memory'):>15} "
                      f"{cellstr('full'):>15} {fmt_ci(mw.get('top1_ci95')):>18} {fmt_ci(mr.get('top1_ci95')):>18}")
    print("retrieval_gate:", e.get("retrieval_gate"))

    lp = os.path.join(out, log_file)
    if os.path.exists(lp):
        d = json.load(open(lp, encoding="utf-8"))
        a = d.get("train_loss_answer", [])
        print(f"loss đáp án: đầu30={statistics.mean(a[:30]):.3f} | cuối30={statistics.mean(a[-30:]):.3f} "
              f"| min={min(a):.3f} | n={len(a)}")
        print("loss wiki (10 bước cuối):", round(statistics.mean(d.get("train_loss_wiki", [])[-10:]), 4))
