"""Vẽ đồ thị và bảng số cho 3 thí nghiệm của nhóm, đọc từ results/tn*/.

- TN1: Bảng 10 (MAD). Mỗi mô hình lấy bản tốt nhất (LMM/MAL đọc theo token; LMM/TTT-LMM 200 epoch).
- TN3: Bảng 4 (ablation LM). MAG, MAL, MAC và LMM (bộ nhớ đơn thuần) ở 1K/4K/8K.
- TN5: Bảng 1 (pretrain LM trên Modal). PPL test theo độ dài 1K–16K và 9 tác vụ suy luận zero-shot.

Chạy: python -m roadmap.ve_ket_qua
Kết quả: results/charts/*.png và results/KET_QUA.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CHARTS = RES / "charts"

# Bảng màu phân loại, gán theo thứ tự cố định (đã kiểm tra mù màu và độ tách màu)
C1, C2, C3, C4, C5, C6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
RAMP = ["#84b9f3", "#2370cd", "#0e3d7e"]          # thứ bậc 1K → 4K → 8K: một sắc xanh, nhạt → đậm
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def vn(x, nd=1):
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def title(ax, text, sub):
    ax.set_title(text, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10 + 13 * (sub.count("\n") + 1))
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom", linespacing=1.3)


# ================= TN1: Bảng 10 (MAD) =================
T10_TASKS = ["compression", "in_context_recall", "noisy_recall", "fuzzy_recall", "selective_copy", "memorization"]
T10_NAMES = ["Compres-\nsion", "ICR", "Noisy\nICR", "Fuzzy\nICR", "Selective\nCopy", "Memori-\nzation"]
# Paper, Bảng 10: trung bình mọi mức khó. ICR và Noisy ICR chung một cột (100).
T10_PAPER = {"Transformer": [49.4, 100, 100, 48.2, 95.9, 83.8], "Titans (LMM)": [49.6, 100, 100, 49.7, 99.4, 83.5],
             "Gated DeltaNet": [44.8, 100, 100, 32.5, 96.2, 81.7]}
TN1 = RES / "tn1_mad"


def t10_one(name):
    d = load(TN1 / name / f"{name}.json")
    m = next(iter(next(iter(d["summary"].values()))))
    return {t: v[m] for t, v in d["summary"].items()}


def t10_ours():
    """Bản tốt nhất của mỗi mô hình, % đúng trên tập test (chọn cấu hình theo val)."""
    out = {"Transformer": t10_one("paper_table10_transformer"), "SWA": t10_one("paper_table10_swa"),
           "MAL": t10_one("paper_table10_mal_tr"), "TTT-LMM": t10_one("paper_table10_ttt_lmm200")}
    lmm = {}
    for part in "abc":                                      # LMM 200 epoch chạy thành 3 kernel, chia theo tác vụ
        lmm.update(t10_one(f"paper_table10_lmm_tr_{part}"))
    # Fuzzy ICR: chọn theo val trên cả lưới lr (1e-3 ở phần b, thêm 1e-4 và 5e-4)
    runs = []
    for name in ("paper_table10_lmm_tr_b", "paper_table10_fuzzy_lr1e4", "paper_table10_fuzzy_lr5e4"):
        runs += [r for r in load(TN1 / name / f"{name}.json")["runs"] if r["task"] == "fuzzy_recall"]
    lmm["fuzzy_recall"] = 100 * max(runs, key=lambda r: r["val_acc"])["acc"]
    out["Titans LMM"] = lmm
    order = ["Transformer", "Titans LMM", "MAL", "SWA", "TTT-LMM"]
    return {m: [out[m][t] for t in T10_TASKS] for m in order}


def grouped(ax, groups, series, colors):
    n = len(series)
    w = 0.8 / n
    for i, ((name, vals), c) in enumerate(zip(series, colors)):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        ax.bar(xs, vals, width=w - 0.02, color=c, label=name, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Độ chính xác (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=n, fontsize=9)


def chart_tn1(ours):
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [6, 5]})
    grouped(a, T10_NAMES, list(ours.items()), [C1, C2, C3, C4, C5])
    title(a, "Của nhóm", "Mức baseline, d_model 128 × 2 lớp; bản tốt nhất mỗi mô hình\n"
                         "(LMM/MAL đọc theo token; LMM/TTT-LMM 200 epoch)")
    p5 = [0, 1, 3, 4, 5]
    grouped(b, [T10_NAMES[i] if i != 1 else "(Noisy)\nICR" for i in p5],
            [(m, [v[i] for i in p5]) for m, v in T10_PAPER.items()], [C1, C2, C6])
    title(b, "Paper (Bảng 10)", "Trung bình mọi mức khó\nICR và Noisy ICR chung một cột")
    fig.tight_layout(w_pad=3)
    fig.savefig(CHARTS / "tn1_mad.png")
    plt.close(fig)


# ================= TN3: Bảng 4 (ablation LM) =================
T4_VARIANTS = [("mag", "MAG"), ("mal", "MAL"), ("mac_lm", "MAC"), ("lmm", "LMM")]
T4_PAPER = {"mag": 25.70, "mal": 25.91, "mac_lm": 26.67, "lmm": 27.01}
T4_LENS = ["1024", "4096", "8192"]


def t4_ours():
    rows = {r["variant"]: r for r in load(RES / "tn3_ablation" / "ablation_lm_v3.json")["summary"]}
    return {v: [rows[v]["by_len"][L]["ppl_all"] for L in T4_LENS] for v, _ in T4_VARIANTS}


def chart_tn3(ours):
    """Biểu đồ chấm: chênh lệch giữa các biến thể chỉ vài %, cột từ 0 sẽ che mất nên dùng chấm trên trục không từ 0."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [3, 2]})
    ys = list(range(len(T4_VARIANTS)))[::-1]
    for y, (v, _) in zip(ys, T4_VARIANTS):
        a.plot([min(ours[v]), max(ours[v])], [y, y], color=GRID, lw=2, zorder=1)
    for j, (L, c) in enumerate(zip(("1K", "4K", "8K"), RAMP)):
        a.scatter([ours[v][j] for v, _ in T4_VARIANTS], ys, s=70, color=c, edgecolor="white", linewidth=2,
                  zorder=3, label=L)
    for y, (v, _) in zip(ys, T4_VARIANTS):
        a.text(ours[v][2] + 2, y, vn(ours[v][2]), va="center", fontsize=8.5, color=INK2)
    a.set_yticks(ys, [n for _, n in T4_VARIANTS])
    a.set_xlabel("Perplexity ↓ (thấp hơn là tốt hơn)")
    a.grid(axis="y", visible=False)
    a.set_xlim(None, max(max(v) for v in ours.values()) + 10)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, title="Độ dài ngữ cảnh", fontsize=9,
             title_fontsize=9)
    title(a, "Của nhóm", "~4,6M tham số, 15M token Wikipedia tiếng Việt + 20% tiếng Anh, tập val (tài liệu dài)")
    b.scatter([T4_PAPER[v] for v, _ in T4_VARIANTS], ys, s=70, color=C1, edgecolor="white", linewidth=2, zorder=3)
    for y, (v, _) in zip(ys, T4_VARIANTS):
        b.text(T4_PAPER[v] + 0.06, y, vn(T4_PAPER[v], 2), va="center", fontsize=8.5, color=INK2)
    b.set_yticks(ys, [n for _, n in T4_VARIANTS])
    b.set_xlim(25.3, 27.4)
    b.set_xlabel("Perplexity ↓")
    b.grid(axis="y", visible=False)
    title(b, "Paper (Bảng 4)", "≥170M tham số, 15B token FineWeb-Edu")
    fig.tight_layout(w_pad=3)
    fig.savefig(CHARTS / "tn3_ablation.png")
    plt.close(fig)


# ================= TN5: Bảng 1 (pretrain LM) =================
TN5 = RES / "tn5_pretrain"
# Thứ tự, màu và kiểu đường theo hình TN5 của nhóm: Titans và Transformer++ nổi bật, các đối chứng còn lại màu nhạt
TN5_MODELS = [("transformer", "Transformer++", "#d62728"), ("mag", "Titans (MAG)", "#1f77b4"),
              ("lmm", "Titans (LMM)", "#009e73"), ("mamba2", "Mamba-2", "#9a9a9a"),
              ("deltanet", "DeltaNet", "#b0b0b0"), ("gated_deltanet", "Gated DeltaNet", "#bcbd22")]
TN5_STYLE = {"transformer": dict(ls="-", marker="s", lw=2.2), "mag": dict(ls="-", marker="o", lw=2.2),
             "lmm": dict(ls="--", marker="^", lw=2.2), "mamba2": dict(ls=":", marker="d", lw=1.4),
             "deltanet": dict(ls="-.", marker="v", lw=1.4), "gated_deltanet": dict(ls=":", marker="x", lw=1.4)}
TN5_LABEL = {"lmm": "Titans LMM", "mag": "Titans MAG", "transformer": "Transformer++"}   # nhãn cuối đường ở panel (b)
TN5_LENS = ["1024", "2048", "4096", "8192", "16384"]
TABLE1_COLS = ["Wiki. ppl", "LMB. ppl", "LMB. acc", "PIQA", "Hella.", "Wino.", "ARC-e", "ARC-c", "SIQA", "BoolQ", "Avg."]


def tn5_ppl():
    out = {}
    for m, *_ in TN5_MODELS:
        r = next(iter(load(TN5 / f"test_ppl_{m}.json")["results"].values()))
        out[m] = [r["by_len"][L]["ppl_all"] for L in TN5_LENS]
    return out


def tn5_table1():
    return {m: load(TN5 / f"table1_{m}.json")["table1"] for m, *_ in TN5_MODELS}


def chart_tn5(ppl):
    xs = list(range(len(TN5_LENS)))
    labels = ["1K", "2K", "4K", "8K", "16K"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    for ax in (a, b):
        ax.grid(True, ls="--", color="#d9d9d9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(True)
    for m, name, c in TN5_MODELS:
        a.plot(xs, ppl[m], color=c, ms=6, label=name, **TN5_STYLE[m])
    a.axvline(1, color="#9a9a9a", ls="--", lw=1)
    a.text(1.08, a.get_ylim()[0] + 0.07 * (a.get_ylim()[1] - a.get_ylim()[0]), "Mốc 2K\n(đáy PPL)", fontsize=8.5,
           color=INK2, va="bottom")
    a.set_xticks(xs, labels)
    a.set_xlabel("Độ dài ngữ cảnh (tokens)")
    a.set_ylabel("Perplexity (thấp hơn là tốt hơn ↓)")
    a.set_title("(a) FineWeb Test PPL gốc theo độ dài ngữ cảnh", fontsize=11, fontweight="bold", color=INK)
    k = 1                                                   # chuẩn hoá tại 2K
    for m, name, c in TN5_MODELS:
        rel = [100 * (ppl[m][k] - p) / ppl[m][k] for p in ppl[m][k:]]   # âm = PPL tăng so với 2K
        b.plot(xs[k:], rel, color=c, ms=6, label=name, **TN5_STYLE[m])
        if m in TN5_LABEL:
            b.text(xs[-1] + 0.08, rel[-1], f"{TN5_LABEL[m]} ({vn(rel[-1])}%)", va="center", fontsize=9,
                   fontweight="bold", color=c)
    b.axhline(0, color="#9a9a9a", ls="--", lw=1)
    b.set_xticks(xs[k:], labels[k:])
    b.set_xlim(k - 0.15, xs[-1] + 1.05)
    b.set_xlabel("Độ dài ngữ cảnh ngoại suy (tokens)")
    b.set_ylabel("Suy giảm PPL tương đối so với mốc 2K (%)")
    b.set_title("(b) Độ dốc suy thoái khi kéo dài ngữ cảnh (chuẩn hóa tại 2K)", fontsize=11, fontweight="bold",
                color=INK)
    handles, names = a.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04), fontsize=9.5)
    fig.tight_layout(w_pad=3, rect=(0, 0.04, 1, 1))
    fig.savefig(CHARTS / "tn5_ppl_do_dai.png")
    plt.close(fig)


# ================= Bảng số (KET_QUA.md) =================
def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def write_md(t10, t4, ppl, t1):
    L = ["# Kết quả 3 thí nghiệm", "",
         "File này được tạo bởi `python -m roadmap.ve_ket_qua` từ số liệu trong `results/tn*/`. Đừng sửa tay.", ""]
    L += ["## TN1. Bảng 10: MAD (Kaggle T4)", "", "![TN1](charts/tn1_mad.png)", "",
          "Độ chính xác (%) trên tập test, mức baseline của mỗi tác vụ (paper lấy trung bình mọi mức khó). "
          "Dữ liệu sinh bằng code chính thức mad-lab.", ""]
    L += md_table(["Mô hình", *[n.replace("-\n", "").replace("\n", " ") for n in T10_NAMES]],
                  [[m, *[vn(x) for x in v]] for m, v in t10.items()])
    L += ["", "Paper (Bảng 10):", ""]
    L += md_table(["Mô hình", "Compression", "(Noisy) ICR", "Fuzzy ICR", "Selective Copy", "Memorization"],
                  [[m, *[vn(v[i]) for i in (0, 1, 3, 4, 5)]] for m, v in T10_PAPER.items()])
    L += ["", "## TN3. Bảng 4: ablation trên mô hình ngôn ngữ (Kaggle T4)", "", "![TN3](charts/tn3_ablation.png)", "",
          "Perplexity ↓ trên tài liệu dài của tập val. Dữ liệu: Wikipedia tiếng Việt + 20% tiếng Anh "
          "(dataset Kaggle `titans-b4-wiki-vi-en`), không phải FineWeb-Edu như paper.", ""]
    L += md_table(["Biến thể", "1K", "4K", "8K", "Paper"],
                  [[n, *[vn(x) for x in t4[v]], vn(T4_PAPER[v], 2)] for v, n in T4_VARIANTS])
    L += ["", "## TN5. Bảng 1: pretrain mô hình ngôn ngữ (Modal H100)", "", "![TN5](charts/tn5_ppl_do_dai.png)", "",
          "Perplexity ↓ trên tập test FineWeb-Edu theo độ dài ngữ cảnh:", ""]
    L += md_table(["Mô hình", "1K", "2K", "4K", "8K", "16K"],
                  [[n, *[vn(x, 2) for x in ppl[m]]] for m, n, _ in TN5_MODELS])
    L += ["", "Zero-shot trên 9 tác vụ (lm-evaluation-harness). Cột accuracy và Avg. tính theo %, Avg. là trung bình "
          "8 cột accuracy:", ""]
    L += md_table(["Mô hình", *TABLE1_COLS],
                  [[n, *[vn(t1[m][c], 2) for c in TABLE1_COLS]] for m, n, _ in TN5_MODELS])
    (RES / "KET_QUA.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    t10, t4, ppl, t1 = t10_ours(), t4_ours(), tn5_ppl(), tn5_table1()
    chart_tn1(t10)
    chart_tn3(t4)
    chart_tn5(ppl)
    write_md(t10, t4, ppl, t1)
    print("đã ghi", ", ".join(str(p.relative_to(ROOT)) for p in sorted(CHARTS.glob("*.png"))), "và results/KET_QUA.md")


if __name__ == "__main__":
    main()
