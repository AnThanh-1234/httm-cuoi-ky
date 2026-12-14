"""Sinh biểu đồ so sánh Ablation bản mới nhất p1t + p2t (FineWeb-Edu 30M tok, ~20M params,
θ ≤ 0.01 + clip grad + đọc bộ nhớ theo token trong chunk) với Paper Bảng 4.

Nguồn số liệu tái hiện (branch `origin/paper-repro`, ngày 13/12/2026):
- `results/kaggle/paper_table4_p2t/paper_table4_p2t.json`:
  - MAG : 1K = 114.41, 2K = 120.00, 4K = 114.77
  - MAL : 1K = 115.60, 2K = 121.21, 4K = 116.80
  - MAC : 1K = 118.81, 2K = 122.77, 4K = 119.24
- `results/kaggle/paper_table4_p1t/paper_table4_p1t.json`:
  - LMM : 1K = 127.61, 2K = 133.18, 4K = 129.12

Nguồn Paper Bảng 4 (5479_Titans_Learning_to_Memori.pdf, trang 10, cột Language Modeling PPL ↓):
- MAG : 25.70
- MAL : 25.91
- MAC : 26.67
- LMM : 27.01
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "report_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FONT_DIR = Path(r"C:\Windows\Fonts")
SS = 2

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
NAVY = "#16325C"
AXIS_TXT = "#475569"
BAR_VAL = "#0F172A"

C_1K = "#1B3B6F"
C_2K = "#2B62B5"
C_4K = "#22857C"
C_PAPER = "#D67638"


def load_font(size: float, style: str = "regular") -> ImageFont.FreeTypeFont:
    mapping = {
        "regular": "segoeui.ttf",
        "bold": "segoeuib.ttf",
        "semibold": "seguisb.ttf",
    }
    p = FONT_DIR / mapping.get(style, "segoeui.ttf")
    if not p.exists():
        p = FONT_DIR / "arial.ttf"
    return ImageFont.truetype(str(p), int(round(size * SS)))


def draw_top_rounded_bar(
    d: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r: float,
    fill: str,
) -> None:
    s = lambda v: int(round(v * SS))
    ix0, iy0, ix1, iy1 = s(x0), s(y0), s(x1), s(y1)
    ir = min(s(r), max(0, (ix1 - ix0) // 2), max(0, (iy1 - iy0) // 2))
    if iy1 <= iy0:
        return
    if ir <= 1:
        d.rectangle([ix0, iy0, ix1, iy1], fill=fill)
        return
    d.rounded_rectangle([ix0, iy0, ix1, iy1], radius=ir, fill=fill)
    d.rectangle([ix0, max(iy0 + ir, iy1 - ir), ix1, iy1], fill=fill)


def render_chart(
    out_path: Path,
    models: list[str],
    repro_data: dict[str, tuple[float, float, float]],
    paper_data: dict[str, float],
    left_ymin: float,
    left_ymax: float,
    left_ticks: list[float],
    right_ymin: float,
    right_ymax: float,
    right_ticks: list[float],
    left_title: str = "Kết quả tái hiện (PPL ↓)",
) -> None:
    W, H = 1200, 480
    img = Image.new("RGB", (W * SS, H * SS), BG)
    d = ImageDraw.Draw(img)
    s = lambda v: int(round(v * SS))

    f_title = load_font(17.5, "bold")
    f_legend = load_font(12.5, "bold")
    f_tick = load_font(11.5, "regular")
    f_xlabel = load_font(14.5, "bold")
    f_val_l = load_font(11.0, "bold")
    f_val_r = load_font(12.5, "bold")

    top_y = 74
    bot_y = 432
    lx0, lx1 = 62, 706
    rx0, rx1 = 772, 1166

    d.text((s((lx0 + lx1) / 2), s(26)), left_title, font=f_title, fill=NAVY, anchor="mm")
    d.text((s((rx0 + rx1) / 2), s(26)), "Paper Bảng 4 (PPL ↓)", font=f_title, fill=NAVY, anchor="mm")

    legend_items = [("1K", C_1K), ("2K", C_2K), ("4K", C_4K)]
    leg_y = 53
    leg_cx = (lx0 + lx1) / 2
    item_w = 64
    start_x = leg_cx - (len(legend_items) * item_w) / 2 + 12
    for idx, (lbl, col) in enumerate(legend_items):
        bx = start_x + idx * item_w
        d.rounded_rectangle([s(bx), s(leg_y - 6), s(bx + 18), s(leg_y + 6)], radius=s(3), fill=col)
        d.text((s(bx + 24), s(leg_y)), lbl, font=f_legend, fill=NAVY, anchor="lm")

    for x0, x1 in ((lx0, lx1), (rx0, rx1)):
        d.rectangle([s(x0), s(top_y), s(x1), s(bot_y)], fill=PANEL_BG, outline=BORDER, width=s(1))

    def ly_map(val: float) -> float:
        return bot_y - (val - left_ymin) / (left_ymax - left_ymin) * (bot_y - top_y)

    for tv in left_ticks:
        yy = ly_map(tv)
        if top_y + 2 <= yy <= bot_y - 2:
            d.line([s(lx0 + 1), s(yy), s(lx1 - 1), s(yy)], fill=GRID, width=s(1))
        d.line([s(lx0 - 5), s(yy), s(lx0), s(yy)], fill=BORDER, width=s(1))
        d.text((s(lx0 - 10), s(yy)), f"{int(tv)}", font=f_tick, fill=AXIS_TXT, anchor="rm")

    n = len(models)
    pad_x = 34
    usable_w = (lx1 - lx0) - 2 * pad_x
    group_step = usable_w / n
    bar_w = 36
    bar_gap = 5
    group_w = 3 * bar_w + 2 * bar_gap
    cols = (C_1K, C_2K, C_4K)

    for i, m in enumerate(models):
        gx_center = lx0 + pad_x + (i + 0.5) * group_step
        gx0 = gx_center - group_w / 2
        vals = repro_data[m]
        for j, (v, col) in enumerate(zip(vals, cols)):
            bx0 = gx0 + j * (bar_w + bar_gap)
            bx1 = bx0 + bar_w
            by0 = ly_map(v)
            draw_top_rounded_bar(d, bx0, by0, bx1, bot_y - 1, r=4.5, fill=col)
            d.text((s((bx0 + bx1) / 2), s(by0 - 7)), f"{v:.1f}", font=f_val_l, fill=BAR_VAL, anchor="mb")
        d.text((s(gx_center), s(bot_y + 22)), m, font=f_xlabel, fill=NAVY, anchor="mm")

    def ry_map(val: float) -> float:
        return bot_y - (val - right_ymin) / (right_ymax - right_ymin) * (bot_y - top_y)

    for tv in right_ticks:
        yy = ry_map(tv)
        if top_y + 2 <= yy <= bot_y - 2:
            d.line([s(rx0 + 1), s(yy), s(rx1 - 1), s(yy)], fill=GRID, width=s(1))
        d.line([s(rx0 - 5), s(yy), s(rx0), s(yy)], fill=BORDER, width=s(1))
        d.text((s(rx0 - 10), s(yy)), f"{tv:g}", font=f_tick, fill=AXIS_TXT, anchor="rm")

    r_pad = 24
    r_usable = (rx1 - rx0) - 2 * r_pad
    r_step = r_usable / n
    r_bar_w = 56
    for i, m in enumerate(models):
        cx = rx0 + r_pad + (i + 0.5) * r_step
        v = paper_data[m]
        by0 = ry_map(v)
        draw_top_rounded_bar(d, cx - r_bar_w / 2, by0, cx + r_bar_w / 2, bot_y - 1, r=4.5, fill=C_PAPER)
        d.text((s(cx), s(by0 - 8)), f"{v:.2f}", font=f_val_r, fill=BAR_VAL, anchor="mb")
        d.text((s(cx), s(bot_y + 22)), m, font=f_xlabel, fill=NAVY, anchor="mm")

    for x0, x1 in ((lx0, lx1), (rx0, rx1)):
        d.rectangle([s(x0), s(top_y), s(x1), s(bot_y)], outline=BORDER, width=s(1))

    img.save(out_path, "PNG", optimize=True)
    print("Saved:", out_path)


def main() -> None:
    # Bản mới nhất (p1t + p2t trên origin/paper-repro, 13/12/2026):
    # FineWeb-Edu 30M tok, Llama 2 32K, ~20–22M params, θ ≤ 0.01 + clip + đọc theo token
    repro_latest = {
        "MAG": (114.41, 120.00, 114.77),
        "MAL": (115.60, 121.21, 116.80),
        "MAC": (118.81, 122.77, 119.24),
        "LMM": (127.61, 133.18, 129.12),
    }
    paper_t4 = {
        "MAG": 25.70,
        "MAL": 25.91,
        "MAC": 26.67,
        "LMM": 27.01,
    }

    render_chart(
        out_path=OUT_DIR / "tn3_ablation_p2_4models.png",
        models=["MAG", "MAL", "MAC", "LMM"],
        repro_data=repro_latest,
        paper_data=paper_t4,
        left_ymin=105,
        left_ymax=138,
        left_ticks=[105, 110, 115, 120, 125, 130, 135],
        right_ymin=24.0,
        right_ymax=27.6,
        right_ticks=[24.0, 24.5, 25.0, 25.5, 26.0, 26.5, 27.0, 27.5],
    )


if __name__ == "__main__":
    main()
