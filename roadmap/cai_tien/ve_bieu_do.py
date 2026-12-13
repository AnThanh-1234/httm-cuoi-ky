"""Vẽ biểu đồ và in bảng kết quả cải tiến "quên về M_0" từ results/cai_tien/s*/caitien_anchor_s*.json (mọi seed có sẵn).

    python -m roadmap.cai_tien.ve_bieu_do

Ghi results/charts/cai_tien_anchor.png:
- trái: PPL test theo độ dài, LMM gốc (quên về 0) so với LMM + quên về M_0;
- phải: chênh lệch NLL theo cặp cửa sổ (quên về M_0 − LMM gốc), CI 95% bootstrap; dưới 0 là cải tiến tốt hơn.
In bảng Markdown (PPL, chênh lệch theo cặp, tiêu chí) để chép vào roadmap/cai_tien/README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from roadmap.common.stats import boot_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "cai_tien"
OUT = ROOT / "results" / "charts" / "cai_tien_anchor.png"
NAMES = {"lmm": "LMM gốc (quên về 0)", "lmm_anchor": "LMM + quên về M₀ (cải tiến)", "lmm_nodecay": "−Decay (không quên)"}
COLOR = {"lmm": "#2560ae", "lmm_anchor": "#e8772e"}
INK, INK2 = "#1f1f1f", "#666666"


def load():
    runs = {}
    for p in sorted(RES.glob("s*/caitien_anchor_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        seed = str(d["config"]["seeds"][0])
        runs[seed] = d
    return runs


def ppl(d, v, L):
    return {r["variant"]: r for r in d["summary"]}[v]["by_len"][str(L)]["ppl_all"]


def nll(d, v, seed, L):
    return np.asarray(d["raw"][v][seed][str(L)]["nll_all"], dtype=float)


def lab(L):
    return f"{L // 1024}K"


def main():
    runs = load()
    assert runs, f"chưa có kết quả trong {RES}"
    seeds = sorted(runs)
    lens = runs[seeds[0]]["config"]["eval_lens"]
    xs = np.arange(len(lens))

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "grid.color": "#e7e7e7", "legend.frameon": False,
                         "savefig.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"wspace": 0.28})

    # trái: PPL, trung bình các seed (chấm nhỏ = từng seed)
    for v in ("lmm", "lmm_anchor"):
        per = np.array([[ppl(runs[s], v, L) for L in lens] for s in seeds])
        m = per.mean(0)
        a.plot(xs, m, color=COLOR[v], lw=2, marker="o", ms=8, mec="white", mew=2, label=NAMES[v], zorder=3)
        if len(seeds) > 1:
            for row in per:
                a.scatter(xs, row, color=COLOR[v], s=14, alpha=0.45, zorder=2, lw=0)
        for j, (x, y) in enumerate(zip(xs, m)):
            dip = 0 < j < len(m) - 1 and y < m[j - 1] and y < m[j + 1]      # đáy chữ V: nhãn đặt dưới để không đè đường
            up = v == "lmm" and not dip
            a.annotate(f"{y:.1f}", (x, y), xytext=(0, 9 if up else -15), textcoords="offset points",
                       ha="center", fontsize=9, color=INK)
    a.set_xticks(xs, [lab(L) for L in lens])
    a.set_xlabel("Độ dài ngữ cảnh khi đánh giá (train ở 1K)")
    a.set_ylabel("PPL test ↓")
    a.grid(axis="y")
    lo, hi = a.get_ylim()
    a.set_ylim(lo - 4, hi + 4)
    a.legend(loc="upper left", fontsize=9)
    sub = "seed " + ", ".join(seeds) + (" (đường = trung bình)" if len(seeds) > 1 else "")
    a.set_title("PPL theo độ dài ngữ cảnh", loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=18)
    a.text(0, 1.01, sub, transform=a.transAxes, fontsize=9, color=INK2, va="bottom")

    # phải: ΔNLL theo cặp cửa sổ, CI 95%
    w = 0.8 / len(seeds)
    for i, s in enumerate(seeds):
        d = runs[s]
        diffs = [nll(d, "lmm_anchor", s, L) - nll(d, "lmm", s, L) for L in lens]
        mean = np.array([x.mean() for x in diffs])
        ci = np.array([boot_ci(x) for x in diffs])
        pos = xs - 0.4 + w * (i + 0.5)
        b.bar(pos, mean, width=w * 0.85, color=COLOR["lmm_anchor"], alpha=1.0 if i == 0 else 0.6, zorder=3,
              label=f"seed {s}")
        b.errorbar(pos, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], fmt="none", ecolor=INK, elinewidth=1.2,
                   capsize=3, zorder=4)
        for x, y, lo_, dd in zip(pos, mean, ci[:, 0], diffs):
            b.annotate(f"{(np.exp(y) - 1) * 100:+.1f}%\n{int((dd < 0).sum())}/{len(dd)}", (x, lo_), xytext=(0, -26),
                       textcoords="offset points", ha="center", fontsize=8, color=INK)
    b.axhline(0, color="#9a9a9a", lw=1)
    b.set_xticks(xs, [lab(L) for L in lens])
    b.set_xlabel("Độ dài ngữ cảnh")
    b.set_ylabel("ΔNLL (cải tiến − gốc) ↓")
    b.grid(axis="y")
    lo, hi = b.get_ylim()
    b.set_ylim(lo * 1.45, max(hi, 0.01))
    if len(seeds) > 1:
        b.legend(loc="lower left", fontsize=9)
    b.set_title("Chênh lệch theo cặp cửa sổ test", loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=18)
    b.text(0, 1.01, "thanh lỗi: CI 95% bootstrap · nhãn: % đổi PPL, số cửa sổ cải tiến thắng", transform=b.transAxes,
           fontsize=9, color=INK2, va="bottom")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print("đã ghi", OUT.relative_to(ROOT))

    # bảng Markdown
    for s in seeds:
        d = runs[s]
        vs = [v for v in NAMES if v in d["raw"]]
        print(f"\n**Seed {s}: PPL test ↓**\n")
        print("| Biến thể | " + " | ".join(lab(L) for L in lens) + " |")
        print("|---|" + "---:|" * len(lens))
        for v in vs:
            row = [ppl(d, v, L) for L in lens]
            best = [min(ppl(d, u, L) for u in vs) for L in lens]
            print(f"| {NAMES[v]} | " + " | ".join(f"**{x:.2f}**" if x == bb else f"{x:.2f}" for x, bb in zip(row, best)) + " |")
        print(f"\n**Seed {s}: chênh lệch NLL theo cặp cửa sổ (cải tiến − đối chứng), CI 95%**\n")
        print("| So với | " + " | ".join(lab(L) for L in lens) + " |")
        print("|---|" + "---|" * len(lens))
        for ref in ("lmm", "lmm_nodecay"):
            if ref not in d["raw"]:
                continue
            cells = []
            for L in lens:
                x = nll(d, "lmm_anchor", s, L) - nll(d, ref, s, L)
                lo_, hi_ = boot_ci(x)
                cells.append(f"{x.mean():+.3f} [{lo_:+.3f}; {hi_:+.3f}], thắng {int((x < 0).sum())}/{len(x)}")
            print(f"| {NAMES[ref]} | " + " | ".join(cells) + " |")
        ok_lmm = all(ppl(d, "lmm_anchor", L) < ppl(d, "lmm", L) for L in lens)
        ok_nd = all(ppl(d, "lmm_anchor", L) <= ppl(d, "lmm_nodecay", L) for L in lens if L <= 4096)
        print(f"\nTiêu chí seed {s}: thấp hơn LMM ở mọi độ dài: {'ĐẠT' if ok_lmm else 'KHÔNG'}; "
              f"≤ −Decay ở 1K–4K: {'ĐẠT' if ok_nd else 'KHÔNG'}")


if __name__ == "__main__":
    main()
