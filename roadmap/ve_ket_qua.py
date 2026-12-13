"""Vẽ đồ thị và bảng số cho 3 thí nghiệm của nhóm, đọc từ results/tn*/.

- TN1: Bảng 1 (pretrain LM trên Modal). Transformer++ và Titans (MAG): PPL test theo độ dài 1K–16K, tác vụ suy luận zero-shot.
- TN2: Bảng 4 (ablation LM). MAG, MAL, MAC và LMM (bộ nhớ đơn thuần) ở 1K/2K/4K, FineWeb-Edu + tokenizer Llama 2.
- TN3: Bảng 10 (MAD). Mỗi mô hình lấy bản tốt nhất (LMM/MAL đọc theo token; LMM/TTT-LMM 200 epoch).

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


# ================= TN3: Bảng 10 (MAD) =================
T10_TASKS = ["compression", "in_context_recall", "noisy_recall", "fuzzy_recall", "selective_copy", "memorization"]
T10_NAMES = ["Compres-\nsion", "ICR", "Noisy\nICR", "Fuzzy\nICR", "Selective\nCopy", "Memori-\nzation"]
# Paper, Bảng 10: trung bình mọi mức khó. ICR và Noisy ICR chung một cột (100).
T10_PAPER = {"Transformer": [49.4, 100, 100, 48.2, 95.9, 83.8], "Titans (LMM)": [49.6, 100, 100, 49.7, 99.4, 83.5]}
# Gated DeltaNet của Bảng 10 nhóm không chạy nên không đưa vào
TN3 = RES / "tn3_mad"


def t10_one(name):
    d = load(TN3 / name / f"{name}.json")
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
        runs += [r for r in load(TN3 / name / f"{name}.json")["runs"] if r["task"] == "fuzzy_recall"]
    lmm["fuzzy_recall"] = 100 * max(runs, key=lambda r: r["val_acc"])["acc"]
    out["Titans LMM"] = lmm
    order = ["Transformer", "Titans LMM", "MAL", "SWA", "TTT-LMM"]
    return {m: [out[m][t] for t in T10_TASKS] for m in order}


# Style của ảnh MAD (charts.py của nhóm): chữ Segoe UI, tiêu đề trái đậm, phụ đề xám, chú giải dưới trục
TN3_RC = {"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": "#191919", "axes.edgecolor": "#c2c2c2",
          "axes.labelcolor": "#666666", "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
          "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e7e7e7", "savefig.dpi": 140}
TN3_COLOR = {"Transformer": "#257de0", "Titans LMM": "#f47230", "Titans (LMM)": "#f47230", "MAL": "#00b894",
             "SWA": "#f2a600", "TTT-LMM": "#ee7fac"}


def grouped(ax, tasks, series, head, sub):
    n = len(series)
    width = 0.8 / n
    for i, (name, vals) in enumerate(series):
        xs = [t + (i - (n - 1) / 2) * width for t in range(len(tasks))]
        ax.bar(xs, vals, width=width, color=TN3_COLOR[name], edgecolor="white", linewidth=1.2, label=name)
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Độ chính xác (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=n, fontsize=9, handlelength=1, columnspacing=1.2)
    ax.set_title(head, pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color="#666666", fontsize=9, va="bottom")


def chart_tn3(ours):
    """Trên: Transformer và Titans LMM của Bảng 10 — paper (trái), của nhóm (phải). Dưới: mọi mô hình nhóm đã chạy.
    Gated DeltaNet của Bảng 10 nhóm không chạy nên không vẽ."""
    tasks5 = ["Compression", "(Noisy) ICR", "Fuzzy ICR", "Selective\nCopy", "Memorization"]
    tasks6 = ["Compression", "ICR", "Noisy ICR", "Fuzzy ICR", "Selective\nCopy", "Memorization"]
    to5 = lambda v: [v[0], (v[1] + v[2]) / 2, v[3], v[4], v[5]]   # paper gộp ICR + Noisy ICR thành một cột
    paper = [("Transformer", T10_PAPER["Transformer"]), ("Titans LMM", T10_PAPER["Titans (LMM)"])]
    with plt.rc_context(TN3_RC):
        fig = plt.figure(figsize=(14, 9.6))
        gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.16)
        grouped(fig.add_subplot(gs[0, 0]), tasks5, [(m, to5(v)) for m, v in paper],
                "(a) Paper (Table 10)", "Trung bình mọi mức khó")
        grouped(fig.add_subplot(gs[0, 1]), tasks5,
                [("Transformer", to5(ours["Transformer"])), ("Titans LMM", to5(ours["Titans LMM"]))],
                "(b) Của nhóm — cùng 2 mô hình", "Mức baseline mỗi tác vụ (d_model 128 × 2 lớp); (Noisy) ICR = TB hai tác vụ")
        grouped(fig.add_subplot(gs[1, :]), tasks6, [(m, ours[m]) for m in ("Transformer", "Titans LMM", "MAL", "SWA", "TTT-LMM")],
                "(c) Của nhóm — tất cả mô hình đã chạy",
                "Cùng giao thức; MAL, SWA, TTT-LMM là mô hình nhóm chạy thêm (không có trong Bảng 10)")
        fig.savefig(CHARTS / "tn3_mad.png")
        plt.close(fig)


# ================= TN2: Bảng 4 (ablation LM) =================
T4_VARIANTS = [("mag", "MAG"), ("mal", "MAL"), ("mac_lm", "MAC"), ("lmm", "LMM")]
T4_PAPER = {"mag": 25.70, "mal": 25.91, "mac_lm": 26.67, "lmm": 27.01}
T4_LENS = ["1024", "2048", "4096"]


def t4_ours():
    # p1t: các biến thể LMM; p2t: MAG, MAL, MAC (cùng dữ liệu, cùng cấu hình, chỉ chia 2 notebook cho vừa 12 giờ Kaggle)
    rows = {}
    for part in ("p1t", "p2t"):
        rows.update({r["variant"]: r for r in load(RES / "tn2_ablation" / part / f"paper_table4_{part}.json")["summary"]})
    return {v: [rows[v]["by_len"][L]["ppl_all"] for L in T4_LENS] for v, _ in T4_VARIANTS}


TN2_LEN_COLOR = ["#173a6e", "#2560ae", "#138a7a"]                 # 1K, 2K, 4K
TN2_PAPER_COLOR = "#e8772e"   # một màu cam cho cả panel paper: không trùng màu 1K/2K/4K bên trái
TN2_BG, TN2_EDGE, TN2_TITLE = "#f6f8fc", "#d5dce8", "#173a6e"


def tn2_axes(ax):
    ax.set_facecolor(TN2_BG)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(TN2_EDGE)
    ax.grid(axis="y", color="#dfe4ee", lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, labelsize=11)
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")
        t.set_color(TN2_TITLE)


def chart_tn2(ours):
    names = [n for _, n in T4_VARIANTS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.45, 1]})
    w = 0.25
    for j, (L, c) in enumerate(zip(("1K", "2K", "4K"), TN2_LEN_COLOR)):
        xs = [g + (j - 1) * (w + 0.02) for g in range(len(T4_VARIANTS))]
        vals = [ours[v][j] for v, _ in T4_VARIANTS]
        a.bar(xs, vals, width=w, color=c, label=L, zorder=3)
        for x, y in zip(xs, vals):                          # như ảnh: làm tròn từ số 2 chữ số của báo cáo
            a.text(x, y + 0.4, f"{round(y, 2):.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                   color="#1f1f1f")
    a.set_xticks(range(len(names)), names)
    a.set_ylim(105, 138)
    a.set_yticks(range(105, 136, 5))
    tn2_axes(a)
    a.set_title("Kết quả tái hiện (PPL ↓)", loc="center", fontsize=11, fontweight="bold", color=TN2_TITLE, pad=24)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9, handlelength=1.2, frameon=False)
    pv = [T4_PAPER[v] for v, _ in T4_VARIANTS]
    b.bar(range(len(names)), pv, width=0.62, color=TN2_PAPER_COLOR, zorder=3)
    for x, y in enumerate(pv):
        b.text(x, y + 0.04, f"{y:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1f1f1f")
    b.set_xticks(range(len(names)), names)
    b.set_ylim(24, 27.6)
    b.set_yticks([24, 24.5, 25, 25.5, 26, 26.5, 27, 27.5], ["24", "24.5", "25", "25.5", "26", "26.5", "27", "27.5"])
    tn2_axes(b)
    b.set_title("Paper Bảng 4 (PPL ↓)", loc="center", fontsize=11, fontweight="bold", color=TN2_TITLE, pad=24)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.08, wspace=0.12)   # hai panel cùng chiều cao
    fig.savefig(CHARTS / "tn2_ablation.png")
    plt.close(fig)


# ================= TN1: Bảng 1 (pretrain LM) =================
TN1 = RES / "tn1_pretrain"
# Transformer++ và Titans (MAG), preset tiny trên Modal (kết quả gốc của Tùng, res/ trên nhánh paper-repro-results)
TN1_MODELS = [("transformer", "Transformer++", "#d62728"), ("mag", "Titans (MAG)", "#1f77b4")]
TN1_STYLE = {"transformer": dict(ls="-", marker="s", lw=2.2), "mag": dict(ls="-", marker="o", lw=2.2)}
TN1_LABEL = {"mag": "Titans MAG", "transformer": "Transformer++"}   # nhãn cuối đường ở panel (b)
TN1_LENS = ["1024", "2048", "4096", "8192", "16384"]
# Cột như bảng "Kết quả 9 bài benchmark" của nhóm: (khoá trong table1_*.json, tiêu đề, khoá trong TN1_PAPER)
TN1_COLS = [("PIQA", "PIQA acc ↑"), ("Hella.", "Hella. acc_norm ↑"), ("Wino.", "Wino. acc ↑"), ("ARC-e", "ARC-e acc ↑"),
            ("ARC-c", "ARC-c acc_norm ↑"), ("SIQA", "SIQA acc ↑")]
# Paper, Bảng 1, dòng 760M tham số / 30B token (cùng số với web/frontend/src/PaperResults.tsx)
TN1_PAPER = {"transformer": {"PIQA": 66.92, "Hella.": 42.19, "Wino.": 51.95, "ARC-e": 60.38, "ARC-c": 32.46, "SIQA": 39.51},
             "mag": {"PIQA": 70.25, "Hella.": 48.94, "Wino.": 52.89, "ARC-e": 68.23, "ARC-c": 36.19, "SIQA": 40.38}}


def tn1_ppl():
    out = {}
    for m, *_ in TN1_MODELS:
        r = next(iter(load(TN1 / f"test_ppl_{m}.json")["results"].values()))
        out[m] = [r["by_len"][L]["ppl_all"] for L in TN1_LENS]
    return out


def tn1_table1():
    return {m: load(TN1 / f"table1_{m}.json")["table1"] for m, *_ in TN1_MODELS}


def chart_tn1(ppl):
    xs = list(range(len(TN1_LENS)))
    labels = ["1K", "2K", "4K", "8K", "16K"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    for ax in (a, b):
        ax.grid(True, ls="--", color="#d9d9d9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(True)
    for m, name, c in TN1_MODELS:
        a.plot(xs, ppl[m], color=c, ms=6, label=name, **TN1_STYLE[m])
    a.axvline(1, color="#9a9a9a", ls="--", lw=1)
    a.text(1.08, a.get_ylim()[0] + 0.07 * (a.get_ylim()[1] - a.get_ylim()[0]), "Mốc 2K\n(đáy PPL)", fontsize=8.5,
           color=INK2, va="bottom")
    a.set_xticks(xs, labels)
    a.set_xlabel("Độ dài ngữ cảnh (tokens)")
    a.set_ylabel("Perplexity (thấp hơn là tốt hơn ↓)")
    a.set_title("(a) FineWeb Test PPL gốc theo độ dài ngữ cảnh", fontsize=11, fontweight="bold", color=INK)
    k = 1                                                   # chuẩn hoá tại 2K
    for m, name, c in TN1_MODELS:
        rel = [100 * (ppl[m][k] - p) / ppl[m][k] for p in ppl[m][k:]]   # âm = PPL tăng so với 2K
        b.plot(xs[k:], rel, color=c, ms=6, label=name, **TN1_STYLE[m])
        if m in TN1_LABEL:
            b.text(xs[-1] + 0.08, rel[-1], f"{TN1_LABEL[m]} ({vn(rel[-1])}%)", va="center", fontsize=9,
                   fontweight="bold", color=c)
    b.axhline(0, color="#9a9a9a", ls="--", lw=1)
    b.set_xticks(xs[k:], labels[k:])
    b.set_xlim(k - 0.15, xs[-1] + 1.05)
    b.set_xlabel("Độ dài ngữ cảnh ngoại suy (tokens)")
    b.set_ylabel("Suy giảm PPL tương đối so với mốc 2K (%)")
    b.set_title("(b) Độ dốc suy thoái khi kéo dài ngữ cảnh (chuẩn hóa tại 2K)", fontsize=11, fontweight="bold",
                color=INK)
    handles, names = a.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=9.5)
    fig.tight_layout(w_pad=3, rect=(0, 0.04, 1, 1))
    fig.savefig(CHARTS / "tn1_ppl_do_dai.png")
    plt.close(fig)


# ================= Bảng số (KET_QUA.md) =================
def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def bold_best(vals, higher=True):
    """In đậm giá trị tốt nhất của một hàng/cột (như bảng của nhóm); hoà thì in đậm cả hai."""
    best = max(vals) if higher else min(vals)
    return [f"**{vn(v, 2)}**" if round(v, 2) == round(best, 2) else vn(v, 2) for v in vals]


def write_md(t10, t4, ppl, t1):
    L = ["# Kết quả 3 thí nghiệm", "",
         "File này được tạo bởi `python -m roadmap.ve_ket_qua` từ số liệu trong `results/tn*/`. Đừng sửa tay.", ""]
    names = [n for _, n, _ in TN1_MODELS]
    L += ["## TN1. Bảng 1: pretrain mô hình ngôn ngữ và suy luận (Modal H100)", "", "![TN1](charts/tn1_ppl_do_dai.png)", "",
          "Transformer++ và Titans (MAG), preset `tiny` (d_model 128, 6 lớp, khoảng 10M tham số), FineWeb-Edu sample-10BT, "
          "tokenizer Llama 2 32K, 3.050 bước. Zero-shot bằng lm-evaluation-harness, độ chính xác theo %:", ""]
    cols = [list(zip(*[[t1[m][k] for k, _ in TN1_COLS] for m, *_ in TN1_MODELS]))][0]
    cells = [bold_best(list(c)) for c in cols]                   # so theo từng cột
    L += md_table(["Mô hình", *[h for _, h in TN1_COLS]], [[n, *[c[i] for c in cells]] for i, n in enumerate(names)])
    L += ["", "Paper (Bảng 1, 760M tham số / 30B token):", ""]
    cols = list(zip(*[[TN1_PAPER[m][k] for k, _ in TN1_COLS] for m, *_ in TN1_MODELS]))
    cells = [bold_best(list(c)) for c in cols]
    L += md_table(["Mô hình", *[h for _, h in TN1_COLS]], [[n, *[c[i] for c in cells]] for i, n in enumerate(names)])
    L += ["", "Perplexity ↓ trên tập test FineWeb-Edu theo độ dài ngữ cảnh:", ""]
    L += md_table(["Context length", *names],
                  [[f"{int(Lx):,}".replace(",", "."), *bold_best([ppl[m][i] for m, *_ in TN1_MODELS], higher=False)]
                   for i, Lx in enumerate(TN1_LENS)])
    L += ["", "## TN2. Bảng 4: ablation trên mô hình ngôn ngữ (Kaggle T4)", "", "![TN2](charts/tn2_ablation.png)", "",
          "Perplexity ↓ trên tập test (checkpoint chọn theo val). Dữ liệu như paper: FineWeb-Edu sample-10BT, tokenizer "
          "Llama 2 32K, 30M token train. Mô hình d_model 256 × 4 lớp, chuỗi train 1024; bộ nhớ θ ≤ 0,01, clip grad trạng "
          "thái bộ nhớ, đọc bộ nhớ theo token. Notebook `paper_table4_p1t` (LMM) và `paper_table4_p2t` (MAG, MAL, MAC).", ""]
    L += md_table(["Biến thể", "1K", "2K", "4K", "Paper"],
                  [[n, *[vn(round(x, 2)) for x in t4[v]], vn(T4_PAPER[v], 2)] for v, n in T4_VARIANTS])
    L += ["", "## TN3. Bảng 10: MAD (Kaggle T4)", "", "![TN3](charts/tn3_mad.png)", "",
          "Độ chính xác (%) trên tập test, mức baseline của mỗi tác vụ (paper lấy trung bình mọi mức khó). "
          "Dữ liệu sinh bằng code chính thức mad-lab.", ""]
    L += md_table(["Mô hình", *[n.replace("-\n", "").replace("\n", " ") for n in T10_NAMES]],
                  [[m, *[vn(x) for x in v]] for m, v in t10.items()])
    L += ["", "Paper (Bảng 10):", ""]
    L += md_table(["Mô hình", "Compression", "(Noisy) ICR", "Fuzzy ICR", "Selective Copy", "Memorization"],
                  [[m, *[vn(v[i]) for i in (0, 1, 3, 4, 5)]] for m, v in T10_PAPER.items()])
    (RES / "KET_QUA.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    t10, t4, ppl, t1 = t10_ours(), t4_ours(), tn1_ppl(), tn1_table1()
    chart_tn1(ppl)
    chart_tn2(t4)
    chart_tn3(t10)
    write_md(t10, t4, ppl, t1)
    print("đã ghi", ", ".join(str(p.relative_to(ROOT)) for p in sorted(CHARTS.glob("*.png"))), "và results/KET_QUA.md")


if __name__ == "__main__":
    main()
