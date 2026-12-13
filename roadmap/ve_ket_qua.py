"""Vẽ đồ thị và bảng số cho 3 thí nghiệm của nhóm, đọc từ results/tn*/.

- TN1: Bảng 10 (MAD). Mỗi mô hình lấy bản tốt nhất (LMM/MAL đọc theo token; LMM/TTT-LMM 200 epoch).
- TN2: Bảng 4 (ablation LM). MAG, MAL, MAC và LMM (bộ nhớ đơn thuần) ở 1K/4K/8K.
- TN3: Bảng 1 (pretrain LM trên Modal). PPL test theo độ dài 1K–16K và 9 tác vụ suy luận zero-shot.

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


# Style của ảnh TN1 (charts.py của nhóm): chữ Segoe UI, tiêu đề trái đậm, phụ đề xám, chú giải dưới trục
TN1_RC = {"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": "#191919", "axes.edgecolor": "#c2c2c2",
          "axes.labelcolor": "#666666", "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
          "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e7e7e7", "savefig.dpi": 140}
TN1_COLOR = {"Transformer": "#257de0", "Titans LMM": "#f47230", "Titans (LMM)": "#f47230", "MAL": "#00b894",
             "SWA": "#f2a600", "TTT-LMM": "#ee7fac", "Gated DeltaNet": "#6a4ce2"}


def grouped(ax, tasks, series, head, sub):
    """Cột nhóm; giá trị None = mô hình nhóm không chạy (để trống, ghi chú trên trục)."""
    n = len(series)
    width = 0.8 / n
    for i, (name, vals) in enumerate(series):
        xs = [t + (i - (n - 1) / 2) * width for t in range(len(tasks))]
        miss = vals is None
        ax.bar(xs, [0] * len(tasks) if miss else vals, width=width, color=TN1_COLOR[name], edgecolor="white",
               linewidth=1.2, label=f"{name} (nhóm không chạy)" if miss else name)
        if miss:
            for x in xs:
                ax.text(x, 2, "không chạy", rotation=90, ha="center", va="bottom", fontsize=7.5, color="#999999")
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Độ chính xác (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=n, fontsize=9, handlelength=1, columnspacing=1.2)
    ax.set_title(head, pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color="#666666", fontsize=9, va="bottom")


def chart_tn1(ours):
    """Trên: 3 mô hình của Bảng 10 — paper (trái) và của nhóm (phải). Dưới: mọi mô hình nhóm đã chạy."""
    tasks5 = ["Compression", "(Noisy) ICR", "Fuzzy ICR", "Selective\nCopy", "Memorization"]
    tasks6 = ["Compression", "ICR", "Noisy ICR", "Fuzzy ICR", "Selective\nCopy", "Memorization"]
    to5 = lambda v: [v[0], (v[1] + v[2]) / 2, v[3], v[4], v[5]]   # paper gộp ICR + Noisy ICR thành một cột
    paper = [("Transformer", T10_PAPER["Transformer"]), ("Titans LMM", T10_PAPER["Titans (LMM)"]),
             ("Gated DeltaNet", T10_PAPER["Gated DeltaNet"])]
    with plt.rc_context(TN1_RC):
        fig = plt.figure(figsize=(14, 9.6))
        gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.16)
        grouped(fig.add_subplot(gs[0, 0]), tasks5, [(m, to5(v)) for m, v in paper],
                "(a) Paper (Table 10)", "Trung bình mọi mức khó")
        grouped(fig.add_subplot(gs[0, 1]), tasks5,
                [("Transformer", to5(ours["Transformer"])), ("Titans LMM", to5(ours["Titans LMM"])),
                 ("Gated DeltaNet", None)],
                "(b) Của nhóm — cùng 3 mô hình", "Mức baseline mỗi tác vụ (d_model 128 × 2 lớp); (Noisy) ICR = TB hai tác vụ")
        grouped(fig.add_subplot(gs[1, :]), tasks6, [(m, ours[m]) for m in ("Transformer", "Titans LMM", "MAL", "SWA", "TTT-LMM")],
                "(c) Của nhóm — tất cả mô hình đã chạy",
                "Cùng giao thức; MAL, SWA, TTT-LMM là mô hình nhóm chạy thêm (không có trong Bảng 10)")
        fig.savefig(CHARTS / "tn1_mad.png")
        plt.close(fig)


# ================= TN3: Bảng 4 (ablation LM) =================
T4_VARIANTS = [("mag", "MAG"), ("mal", "MAL"), ("mac_lm", "MAC"), ("lmm", "LMM")]
T4_PAPER = {"mag": 25.70, "mal": 25.91, "mac_lm": 26.67, "lmm": 27.01}
T4_LENS = ["1024", "4096", "8192"]


def t4_ours():
    rows = {r["variant"]: r for r in load(RES / "tn2_ablation" / "ablation_lm_v3.json")["summary"]}
    return {v: [rows[v]["by_len"][L]["ppl_all"] for L in T4_LENS] for v, _ in T4_VARIANTS}


TN2_LEN_COLOR = ["#173a6e", "#2560ae", "#138a7a"]                 # 1K, 4K, 8K
TN2_PAPER_COLOR = "#e8772e"   # một màu cam cho cả panel paper: không trùng màu 1K/4K/8K bên trái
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
    for j, (L, c) in enumerate(zip(("1K", "4K", "8K"), TN2_LEN_COLOR)):
        xs = [g + (j - 1) * (w + 0.02) for g in range(len(T4_VARIANTS))]
        vals = [ours[v][j] for v, _ in T4_VARIANTS]
        a.bar(xs, vals, width=w, color=c, label=L, zorder=3)
        for x, y in zip(xs, vals):                          # như ảnh: làm tròn từ số 2 chữ số của báo cáo
            a.text(x, y + 1.2, f"{round(y, 2):.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                   color="#1f1f1f")
    a.set_xticks(range(len(names)), names)
    a.set_ylim(160, 272)
    a.set_yticks(range(160, 261, 20))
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


# ================= TN3: Bảng 1 (pretrain LM) =================
TN3 = RES / "tn3_pretrain"
# Thứ tự, màu và kiểu đường theo hình TN3 của nhóm: Titans và Transformer++ nổi bật, các đối chứng còn lại màu nhạt
TN3_MODELS = [("transformer", "Transformer++", "#d62728"), ("mag", "Titans (MAG)", "#1f77b4"),
              ("lmm", "Titans (LMM)", "#009e73"), ("mamba2", "Mamba-2", "#9a9a9a"),
              ("deltanet", "DeltaNet", "#b0b0b0"), ("gated_deltanet", "Gated DeltaNet", "#bcbd22")]
TN3_STYLE = {"transformer": dict(ls="-", marker="s", lw=2.2), "mag": dict(ls="-", marker="o", lw=2.2),
             "lmm": dict(ls="--", marker="^", lw=2.2), "mamba2": dict(ls=":", marker="d", lw=1.4),
             "deltanet": dict(ls="-.", marker="v", lw=1.4), "gated_deltanet": dict(ls=":", marker="x", lw=1.4)}
TN3_LABEL = {"lmm": "Titans LMM", "mag": "Titans MAG", "transformer": "Transformer++"}   # nhãn cuối đường ở panel (b)
TN3_LENS = ["1024", "2048", "4096", "8192", "16384"]
TABLE1_COLS = ["Wiki. ppl", "LMB. ppl", "LMB. acc", "PIQA", "Hella.", "Wino.", "ARC-e", "ARC-c", "SIQA", "BoolQ", "Avg."]


def tn3_ppl():
    out = {}
    for m, *_ in TN3_MODELS:
        r = next(iter(load(TN3 / f"test_ppl_{m}.json")["results"].values()))
        out[m] = [r["by_len"][L]["ppl_all"] for L in TN3_LENS]
    return out


def tn3_table1():
    return {m: load(TN3 / f"table1_{m}.json")["table1"] for m, *_ in TN3_MODELS}


def chart_tn3(ppl):
    xs = list(range(len(TN3_LENS)))
    labels = ["1K", "2K", "4K", "8K", "16K"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    for ax in (a, b):
        ax.grid(True, ls="--", color="#d9d9d9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(True)
    for m, name, c in TN3_MODELS:
        a.plot(xs, ppl[m], color=c, ms=6, label=name, **TN3_STYLE[m])
    a.axvline(1, color="#9a9a9a", ls="--", lw=1)
    a.text(1.08, a.get_ylim()[0] + 0.07 * (a.get_ylim()[1] - a.get_ylim()[0]), "Mốc 2K\n(đáy PPL)", fontsize=8.5,
           color=INK2, va="bottom")
    a.set_xticks(xs, labels)
    a.set_xlabel("Độ dài ngữ cảnh (tokens)")
    a.set_ylabel("Perplexity (thấp hơn là tốt hơn ↓)")
    a.set_title("(a) FineWeb Test PPL gốc theo độ dài ngữ cảnh", fontsize=11, fontweight="bold", color=INK)
    k = 1                                                   # chuẩn hoá tại 2K
    for m, name, c in TN3_MODELS:
        rel = [100 * (ppl[m][k] - p) / ppl[m][k] for p in ppl[m][k:]]   # âm = PPL tăng so với 2K
        b.plot(xs[k:], rel, color=c, ms=6, label=name, **TN3_STYLE[m])
        if m in TN3_LABEL:
            b.text(xs[-1] + 0.08, rel[-1], f"{TN3_LABEL[m]} ({vn(rel[-1])}%)", va="center", fontsize=9,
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
    fig.savefig(CHARTS / "tn3_ppl_do_dai.png")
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
    L += ["", "## TN2. Bảng 4: ablation trên mô hình ngôn ngữ (Kaggle T4)", "", "![TN2](charts/tn2_ablation.png)", "",
          "Perplexity ↓ trên tài liệu dài của tập val. Dữ liệu: Wikipedia tiếng Việt + 20% tiếng Anh "
          "(dataset Kaggle `titans-b4-wiki-vi-en`), không phải FineWeb-Edu như paper.", ""]
    L += md_table(["Biến thể", "1K", "4K", "8K", "Paper"],
                  [[n, *[vn(round(x, 2)) for x in t4[v]], vn(T4_PAPER[v], 2)] for v, n in T4_VARIANTS])
    L += ["", "## TN3. Bảng 1: pretrain mô hình ngôn ngữ (Modal H100)", "", "![TN3](charts/tn3_ppl_do_dai.png)", "",
          "Perplexity ↓ trên tập test FineWeb-Edu theo độ dài ngữ cảnh:", ""]
    L += md_table(["Mô hình", "1K", "2K", "4K", "8K", "16K"],
                  [[n, *[vn(x, 2) for x in ppl[m]]] for m, n, _ in TN3_MODELS])
    L += ["", "Zero-shot trên 9 tác vụ (lm-evaluation-harness). Cột accuracy và Avg. tính theo %, Avg. là trung bình "
          "8 cột accuracy:", ""]
    L += md_table(["Mô hình", *TABLE1_COLS],
                  [[n, *[vn(t1[m][c], 2) for c in TABLE1_COLS]] for m, n, _ in TN3_MODELS])
    (RES / "KET_QUA.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    t10, t4, ppl, t1 = t10_ours(), t4_ours(), tn3_ppl(), tn3_table1()
    chart_tn1(t10)
    chart_tn2(t4)
    chart_tn3(ppl)
    write_md(t10, t4, ppl, t1)
    print("đã ghi", ", ".join(str(p.relative_to(ROOT)) for p in sorted(CHARTS.glob("*.png"))), "và results/KET_QUA.md")


if __name__ == "__main__":
    main()
