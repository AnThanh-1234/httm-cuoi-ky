"""Sinh bộ 4 biểu đồ PNG chất lượng cao (2x supersampling) trực quan hóa kết quả
benchmark `tiny` (FineWeb-Edu 100M, 3.050 bước, H100) và đối chiếu trực tiếp với
Paper Titans (NeurIPS 2025 — Bảng 1, Bảng 2, Bảng 6, Hình 3, Hình 10).

Chạy:
    python roadmap/generate_tiny_h100_charts.py

Kết quả:
    roadmap/report_charts/tiny_h100/fig1_lm_reasoning_vs_paper.png
    roadmap/report_charts/tiny_h100/fig2_fineweb_ppl_length_vs_paper.png
    roadmap/report_charts/tiny_h100/fig3_throughput_h100_vs_paper.png
    roadmap/report_charts/tiny_h100/fig4_sniah_and_summary_vs_paper.png
"""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "report_charts" / "tiny_h100"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path(r"C:\Windows\Fonts")
SS = 2  # 2x supersampling

# Clean academic publication palette (consistent with roadmap/generate_report_charts.py)
BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
INK = "#0F172A"
MUTED = "#475569"
SUBTLE = "#94A3B8"

GREEN_BG = "#F0FDF4"
GREEN_BD = "#16A34A"
GREEN_TXT = "#15803D"

RED_BG = "#FEF2F2"
RED_BD = "#DC2626"
RED_TXT = "#B91C1C"

AMBER_BG = "#FFFBEB"
AMBER_BD = "#D97706"
AMBER_TXT = "#B45309"

BLUE_BG = "#EFF6FF"
BLUE_BD = "#2563EB"
BLUE_TXT = "#1D4ED8"

# Consistent model colors across all 4 figures
MODEL_COLORS = {
    "Transformer++": "#7C3AED",   # Violet
    "Mamba-2": "#EA580C",         # Orange
    "DeltaNet": "#D97706",        # Amber
    "Gated DeltaNet": "#0D9488",  # Teal
    "Titans (LMM)": "#2563EB",    # Royal Blue
    "Titans (MAG)": "#DC2626",    # Crimson / Highlight hybrid
}
MODEL_MARKERS = {
    "Transformer++": "triangle",
    "Mamba-2": "square",
    "DeltaNet": "diamond",
    "Gated DeltaNet": "circle",
    "Titans (LMM)": "square",
    "Titans (MAG)": "circle",
}
MODELS = [
    "Transformer++",
    "Mamba-2",
    "DeltaNet",
    "Gated DeltaNet",
    "Titans (LMM)",
    "Titans (MAG)",
]

# ==================== DATA ====================

# Our tiny run (FineWeb-Edu 100M, 3,050 steps)
TINY_T1 = {
    "Transformer++":  {"wiki": 2053.59, "lmb_ppl": 1681236.16, "lmb_acc": 0.0, "piqa": 52.72, "hella": 25.20, "wino": 52.09, "arce": 28.28, "arcc": 23.21, "siqa": 34.03, "boolq": 37.83, "avg": 31.67},
    "Mamba-2":        {"wiki": 1635.22, "lmb_ppl": 1253242.23, "lmb_acc": 0.0, "piqa": 52.67, "hella": 24.99, "wino": 50.51, "arce": 27.02, "arcc": 24.66, "siqa": 34.75, "boolq": 38.93, "avg": 31.69},
    "DeltaNet":       {"wiki": 1752.95, "lmb_ppl": 1480340.00, "lmb_acc": 0.0, "piqa": 52.39, "hella": 25.49, "wino": 51.38, "arce": 26.89, "arcc": 21.93, "siqa": 34.19, "boolq": 37.83, "avg": 31.26},
    "Gated DeltaNet": {"wiki": 1380.00, "lmb_ppl": 973824.42,  "lmb_acc": 0.0, "piqa": 52.56, "hella": 25.25, "wino": 49.72, "arce": 28.62, "arcc": 22.53, "siqa": 34.60, "boolq": 37.83, "avg": 31.39},
    "Titans (LMM)":   {"wiki": 2629.78, "lmb_ppl": 1987838.25, "lmb_acc": 0.0, "piqa": 52.67, "hella": 25.22, "wino": 51.07, "arce": 26.98, "arcc": 23.12, "siqa": 34.34, "boolq": 37.83, "avg": 31.40},
    "Titans (MAG)":   {"wiki": 1836.64, "lmb_ppl": 1437686.41, "lmb_acc": 0.0, "piqa": 52.72, "hella": 25.31, "wino": 52.33, "arce": 26.47, "arcc": 23.21, "siqa": 33.52, "boolq": 37.83, "avg": 31.42},
}

# Paper Table 6 (400M / 15B tokens, p.35) & Table 1 / Table 6 (760M / 30B tokens, p.8 & p.35)
PAPER_400M = {
    "Transformer++":  {"wiki": 30.63, "lmb_ppl": 37.37, "avg": 45.64},
    "Mamba-2":        {"wiki": 26.34, "lmb_ppl": 33.19, "avg": 46.91},
    "DeltaNet":       {"wiki": 27.69, "lmb_ppl": 44.04, "avg": 45.57},
    "Gated DeltaNet": {"wiki": 25.47, "lmb_ppl": 29.24, "avg": 47.26},
    "Titans (LMM)":   {"wiki": 25.03, "lmb_ppl": 28.99, "avg": 47.83},
    "Titans (MAG)":   {"wiki": 23.59, "lmb_ppl": 27.81, "avg": 48.60},
}
PAPER_760M = {
    "Transformer++":  {"wiki": 25.21, "lmb_ppl": 27.64, "avg": 48.69},
    "Mamba-2":        {"wiki": 22.94, "lmb_ppl": 28.37, "avg": 48.34},
    "DeltaNet":       {"wiki": 24.37, "lmb_ppl": 24.60, "avg": 48.97},
    "Gated DeltaNet": {"wiki": 21.18, "lmb_ppl": 22.09, "avg": 49.69},
    "Titans (LMM)":   {"wiki": 20.04, "lmb_ppl": 21.96, "avg": 51.56},
    "Titans (MAG)":   {"wiki": 18.61, "lmb_ppl": 19.86, "avg": 52.50},
}

# FineWeb test ppl_all by length
FW_LENS = ["1K", "2K", "4K", "8K", "16K"]
TINY_FINEWEB = {
    "Transformer++":  [216.50, 209.33, 212.02, 226.95, 250.01],
    "Mamba-2":        [171.59, 159.50, 165.07, 167.71, 173.14],
    "DeltaNet":       [185.51, 172.57, 176.22, 179.17, 183.64],
    "Gated DeltaNet": [150.44, 139.68, 144.70, 146.03, 151.04],
    "Titans (LMM)":   [264.01, 255.50, 259.22, 268.63, 273.41],
    "Titans (MAG)":   [197.89, 192.07, 194.70, 203.18, 207.34],
}

# Throughput on H100 (tok/s, BF16, 32,768 tok/batch)
TP_LENS = ["2K", "4K", "8K", "16K"]
TINY_H100_TP = {
    "Transformer++":  [1036810, 980178, 881294, 745140],
    "Mamba-2":        [718724,  667373, 578176, 467815],
    "DeltaNet":       [992471,  897880, 956673, 908463],
    "Gated DeltaNet": [878282,  868014, 846365, 793908],
    "Titans (LMM)":   [21513,   11043,  5486,   2769],
    "Titans (MAG)":   [17631,   9129,   4634,   2330],
}

# Paper Figure 10 (p. 36) digitized values (in 10^3 tokens/sec)
PAPER_FIG10_TP = {
    "Transformer++":  [49.8, 42.4, 35.2, 24.0],
    "Mamba-2":        [42.6, 42.4, 42.4, 42.4],
    "Gated DeltaNet": [41.0, 40.0, 39.8, 39.7],
    "Titans (MAG)":   [36.3, 36.2, 36.1, 35.9],
    "Titans (LMM)":   [35.3, 35.3, 35.2, 35.2],
}

# Paper Table 2 (p. 8) S-NIAH zero-shot (%)
PAPER_SNIAH_PK = {
    "Mamba-2":          [98.6, 61.4, 31.0, 5.4],
    "DeltaNet":         [96.8, 98.8, 98.6, 71.4],
    "Gated DeltaNet*":  [99.2, 97.8, 97.4, 98.4],  # Gated DeltaNet-H2*
    "Titans (LMM)":     [99.8, 98.4, 98.2, 96.2],
    "Titans (MAG)":     [99.4, 98.0, 97.4, 97.4],
}
PAPER_SNIAH_N = {
    "Mamba-2":          [98.4, 55.8, 14.2, 0.0],
    "DeltaNet":         [47.2, 15.4, 12.8, 5.4],
    "Gated DeltaNet*":  [98.0, 97.8, 96.2, 95.8],
    "Titans (LMM)":     [100.0, 99.8, 93.4, 80.2],
    "Titans (MAG)":     [99.2, 98.8, 97.2, 98.6],
}


# ==================== DRAWING PRIMITIVES ====================

def load_font(size: float, style: str = "regular") -> ImageFont.FreeTypeFont:
    mapping = {
        "regular": "segoeui.ttf",
        "bold": "segoeuib.ttf",
        "semibold": "seguisb.ttf",
        "italic": "segoeuii.ttf",
    }
    p = FONT_DIR / mapping.get(style, "segoeui.ttf")
    if not p.exists():
        p = FONT_DIR / "arial.ttf"
    return ImageFont.truetype(str(p), int(round(size * SS)))


class Canvas:
    def __init__(self, w: int, h: int, bg: str = BG):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * SS, h * SS), bg)
        self.d = ImageDraw.Draw(self.img)

    def s(self, v: float) -> int:
        return int(round(v * SS))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1.0, radius=0):
        box = [self.s(x0), self.s(y0), self.s(x1), self.s(y1)]
        if radius > 0:
            self.d.rounded_rectangle(box, radius=self.s(radius), fill=fill, outline=outline, width=max(1, self.s(width)))
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=max(1, self.s(width)))

    def line(self, x0, y0, x1, y1, fill=INK, width=2.0, dashed=False):
        w_px = max(1, self.s(width))
        if not dashed:
            self.d.line([self.s(x0), self.s(y0), self.s(x1), self.s(y1)], fill=fill, width=w_px)
        else:
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                return
            dash, gap = 7.0, 5.0
            n = int(dist / (dash + gap)) + 1
            for i in range(n):
                t0 = (i * (dash + gap)) / dist
                t1 = min(1.0, (i * (dash + gap) + dash) / dist)
                if t0 < 1.0:
                    self.d.line(
                        [self.s(x0 + dx * t0), self.s(y0 + dy * t0),
                         self.s(x0 + dx * t1), self.s(y0 + dy * t1)],
                        fill=fill, width=w_px,
                    )

    def polyline(self, pts, fill=BLUE_BD, width=2.5, dashed=False):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            self.line(x0, y0, x1, y1, fill=fill, width=width, dashed=dashed)

    def circle(self, cx, cy, r, fill=BLUE_BD, outline=BG, width=1.5):
        self.d.ellipse(
            [self.s(cx - r), self.s(cy - r), self.s(cx + r), self.s(cy + r)],
            fill=fill, outline=outline, width=max(1, self.s(width)),
        )

    def marker(self, cx, cy, r, kind="circle", fill=BLUE_BD, outline=BG):
        if kind == "circle":
            self.circle(cx, cy, r, fill=fill, outline=outline)
        elif kind == "square":
            self.rect(cx - r, cy - r, cx + r, cy + r, fill=fill, outline=outline, width=1.2)
        elif kind == "diamond":
            pts = [
                (self.s(cx), self.s(cy - r * 1.25)),
                (self.s(cx + r * 1.25), self.s(cy)),
                (self.s(cx), self.s(cy + r * 1.25)),
                (self.s(cx - r * 1.25), self.s(cy)),
            ]
            self.d.polygon(pts, fill=fill, outline=outline)
        elif kind == "triangle":
            pts = [
                (self.s(cx), self.s(cy - r * 1.25)),
                (self.s(cx + r * 1.2), self.s(cy + r)),
                (self.s(cx - r * 1.2), self.s(cy + r)),
            ]
            self.d.polygon(pts, fill=fill, outline=outline)

    def text(self, x, y, txt, size=14, style="regular", fill=INK, anchor="la", line_gap=1.25):
        f = load_font(size, style)
        if "\n" not in txt:
            self.d.text((self.s(x), self.s(y)), txt, font=f, fill=fill, anchor=anchor)
            return
        lines = txt.split("\n")
        step = size * line_gap
        if anchor.endswith("b"):
            y0 = y - step * (len(lines) - 1)
        elif anchor.endswith("m"):
            y0 = y - step * (len(lines) - 1) / 2.0
        else:
            y0 = y
        for idx, ln in enumerate(lines):
            self.d.text((self.s(x), self.s(y0 + idx * step)), ln, font=f, fill=fill, anchor=anchor)

    def vtext(self, cx, cy, txt, size=12, style="semibold", fill=MUTED):
        f = load_font(size, style)
        bbox = f.getbbox(txt)
        tw, th = bbox[2] - bbox[0] + 10, bbox[3] - bbox[1] + 10
        tmp = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.text((5 - bbox[0], 5 - bbox[1]), txt, font=f, fill=fill)
        rot = tmp.rotate(90, expand=True)
        px = self.s(cx) - rot.width // 2
        py = self.s(cy) - rot.height // 2
        self.img.paste(rot, (px, py), rot)

    def header(self, title: str, subtitle: str):
        self.text(32, 22, title, size=22, style="bold", fill=INK)
        self.text(32, 54, subtitle, size=12.5, style="regular", fill=MUTED)
        self.line(32, 80, self.w - 32, 80, fill=GRID, width=1.5)

    def footer(self, note: str):
        self.text(32, self.h - 24, note, size=10.5, style="italic", fill=MUTED, anchor="lm")

    def callout(self, x0, y0, x1, y1, title: str, lines: list[str], bg=BLUE_BG, bd=BLUE_BD, title_c=BLUE_TXT):
        self.rect(x0, y0, x1, y1, fill=bg, outline=bd, width=1.4, radius=8)
        self.text(x0 + 12, y0 + 10, title, size=11.5, style="bold", fill=title_c)
        cy = y0 + 30
        for ln in lines:
            self.text(x0 + 12, cy, ln, size=10.8, style="regular", fill=INK)
            cy += 17

    def legend_row(self, items: list[tuple[str, str, str, bool]], x_start: float, y: float, spacing: float = 170):
        x = x_start
        for label, color, kind, dashed in items:
            self.line(x, y, x + 22, y, fill=color, width=2.5, dashed=dashed)
            self.marker(x + 11, y, 4.5, kind=kind, fill=color)
            self.text(x + 30, y, label, size=11.5, style="semibold", fill=INK, anchor="lm")
            x += spacing

    def save(self, path: Path):
        out = self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        out.save(path, dpi=(300, 300))
        print(f"Saved: {path}")


# ==================== FIG 1: TABLE 1 LM & COMMONSENSE vs PAPER ====================

def draw_fig1():
    c = Canvas(1620, 780)
    c.header(
        "Hình 1. Mô hình hóa ngôn ngữ (WikiText PPL) & Suy luận thường thức — Tiny H100 vs Paper Titans",
        "Preset tiny (FineWeb-Edu 100M, 3.050 bước) đối chiếu Paper Bảng 6 (400M / 15B tok) và Bảng 1 (760M / 30B tok)",
    )

    # Order models by Paper 760M Wiki PPL descending (worst -> best) or fixed canonical order
    order = ["Transformer++", "DeltaNet", "Mamba-2", "Gated DeltaNet", "Titans (LMM)", "Titans (MAG)"]

    # --- Panel A: Tiny H100 WikiText PPL (horizontal bars) ---
    ax0, ay0, ax1, ay1 = 32, 98, 545, 590
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((ax0 + ax1) / 2, ay0 + 16, "A. Thực nghiệm Tiny (100M tok) — WikiText PPL ↓", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((ax0 + ax1) / 2, ay0 + 36, "Thấp hơn là tốt hơn • Thứ hạng 4 baseline khớp 100% paper", size=10.8, style="italic", fill=MUTED, anchor="ma")

    px0, py0, px1, py1 = ax0 + 130, ay0 + 70, ax1 - 32, ay1 - 58
    max_v = 3000.0
    # Vertical gridlines
    for tick in [0, 500, 1000, 1500, 2000, 2500, 3000]:
        tx = px0 + (tick / max_v) * (px1 - px0)
        c.line(tx, py0, tx, py1, fill=GRID, width=1.0)
        c.text(tx, py1 + 10, f"{tick:,}".replace(",", "."), size=10, style="regular", fill=MUTED, anchor="ma")
    c.text((px0 + px1) / 2, py1 + 32, "WikiText Perplexity ↓", size=11, style="semibold", fill=MUTED, anchor="ma")

    # Tiny ranks for wiki ppl
    tiny_ranks = {m: i + 1 for i, m in enumerate(sorted(order, key=lambda k: TINY_T1[k]["wiki"]))}
    n = len(order)
    step_y = (py1 - py0) / n
    bar_h = 30
    for i, m in enumerate(order):
        cy = py0 + (i + 0.5) * step_y
        val = TINY_T1[m]["wiki"]
        bx1 = px0 + (val / max_v) * (px1 - px0)
        col = MODEL_COLORS[m]
        c.text(px0 - 10, cy, m, size=11.5, style="bold" if "Titans" in m else "semibold", fill=INK, anchor="rm")
        c.rect(px0, cy - bar_h / 2, bx1, cy + bar_h / 2, fill=col, outline=col, radius=4)
        rk = tiny_ranks[m]
        lbl = f"{val:,.1f} (#{rk})".replace(",", ".")
        if val > 2250:
            c.text(bx1 - 8, cy, lbl, size=10.5, style="bold", fill=BG, anchor="rm")
        else:
            c.text(bx1 + 6, cy, lbl, size=10.5, style="bold", fill=INK, anchor="lm")
    c.line(px0, py0, px0, py1, fill=MUTED, width=1.2)

    # --- Panel B: Paper WikiText PPL (400M & 760M grouped horizontal bars) ---
    bx0, by0, bx1, by1 = 565, 98, 1080, 590
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((bx0 + bx1) / 2, by0 + 16, "B. Paper Titans — WikiText PPL ↓ (400M & 760M)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((bx0 + bx1) / 2, by0 + 36, "Bảng 6 (15B tok) & Bảng 1 (30B tok) • Titans MAG #1, LMM #2", size=10.8, style="italic", fill=MUTED, anchor="ma")

    q0, qy0, q1, qy1 = bx0 + 130, by0 + 70, bx1 - 36, by1 - 58
    max_p = 36.0
    for tick in [0, 10, 20, 30]:
        tx = q0 + (tick / max_p) * (q1 - q0)
        c.line(tx, qy0, tx, qy1, fill=GRID, width=1.0)
        c.text(tx, qy1 + 10, str(tick), size=10, style="regular", fill=MUTED, anchor="ma")
    c.text((q0 + q1) / 2, qy1 + 32, "WikiText Perplexity ↓ (Nhạt: 400M/15B • Đậm: 760M/30B)", size=10.5, style="semibold", fill=MUTED, anchor="ma")

    p760_ranks = {m: i + 1 for i, m in enumerate(sorted(order, key=lambda k: PAPER_760M[k]["wiki"]))}
    for i, m in enumerate(order):
        cy = qy0 + (i + 0.5) * step_y
        v400 = PAPER_400M[m]["wiki"]
        v760 = PAPER_760M[m]["wiki"]
        col = MODEL_COLORS[m]
        c.text(q0 - 10, cy, m, size=11.5, style="bold" if "Titans" in m else "semibold", fill=INK, anchor="rm")
        # 400M bar (top, lighter tint via outline + light fill)
        bh = 16
        x400 = q0 + (v400 / max_p) * (q1 - q0)
        x760 = q0 + (v760 / max_p) * (q1 - q0)
        c.rect(q0, cy - bh - 2, x400, cy - 2, fill="#CBD5E1", outline=col, width=1.2, radius=3)
        c.text(x400 + 6, cy - bh / 2 - 2, f"{v400:.2f}", size=9.8, style="regular", fill=MUTED, anchor="lm")
        # 760M bar (bottom, solid color)
        c.rect(q0, cy + 2, x760, cy + bh + 2, fill=col, outline=col, width=1.0, radius=3)
        rk = p760_ranks[m]
        c.text(x760 + 6, cy + bh / 2 + 2, f"{v760:.2f} (#{rk})", size=10.2, style="bold", fill=INK, anchor="lm")
    c.line(q0, qy0, q0, qy1, fill=MUTED, width=1.2)

    # --- Panel C: Commonsense Avg Acc (%) Tiny vs Paper 400M vs Paper 760M ---
    cx0, cy0, cx1, cy1 = 1100, 98, 1588, 590
    c.rect(cx0, cy0, cx1, cy1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((cx0 + cx1) / 2, cy0 + 16, "C. Suy luận thường thức — Avg. Accuracy ↑ (%)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((cx0 + cx1) / 2, cy0 + 36, "TB 8 tác vụ • Tiny nằm sát ngưỡng đoán ngẫu nhiên (~30,8%)", size=10.8, style="italic", fill=MUTED, anchor="ma")

    rx0, ry0, rx1, ry1 = cx0 + 54, cy0 + 72, cx1 - 24, cy1 - 84
    ymin, ymax = 25.0, 56.0

    def map_y(v):
        return ry1 - ((v - ymin) / (ymax - ymin)) * (ry1 - ry0)

    for tick in [25, 30, 35, 40, 45, 50, 55]:
        ty = map_y(tick)
        c.line(rx0, ty, rx1, ty, fill=GRID, width=1.0)
        c.text(rx0 - 8, ty, f"{tick}%", size=10, style="regular", fill=MUTED, anchor="rm")
    c.vtext(cx0 + 16, (ry0 + ry1) / 2, "Avg. Accuracy (%)", size=11, style="semibold", fill=MUTED)

    # Random floor line (~30.77%)
    yrnd = map_y(30.77)
    c.line(rx0, yrnd, rx1, yrnd, fill=RED_BD, width=1.6, dashed=True)
    c.text(rx1 - 4, yrnd + 12, "Ngưỡng ngẫu nhiên (~30,8%)", size=9.8, style="bold", fill=RED_TXT, anchor="rm")

    # 3 x-positions: Tiny (100M), Paper 400M (15B), Paper 760M (30B)
    xs = [rx0 + 48, (rx0 + rx1) / 2, rx1 - 48]
    xlabels = ["Tiny (Dự án)\n100M tok", "Paper 400M\n15B tok", "Paper 760M\n30B tok"]
    for x, xl in zip(xs, xlabels):
        c.line(x, ry0, x, ry1, fill=GRID, width=1.0, dashed=True)
        for j, part in enumerate(xl.split("\n")):
            c.text(x, ry1 + 12 + j * 15, part, size=10.2, style="bold" if j == 0 else "regular", fill=INK if j == 0 else MUTED, anchor="ma")

    # Plot slope lines for all 6 models
    end_offsets = {
        "Titans (MAG)": -6,
        "Titans (LMM)": 4,
        "Gated DeltaNet": -4,
        "DeltaNet": -1,
        "Transformer++": 5,
        "Mamba-2": 13,
    }
    for m in order:
        col = MODEL_COLORS[m]
        vals = [TINY_T1[m]["avg"], PAPER_400M[m]["avg"], PAPER_760M[m]["avg"]]
        pts = [(xs[i], map_y(vals[i])) for i in range(3)]
        lw = 3.0 if "Titans" in m else 2.2
        c.polyline(pts, fill=col, width=lw, dashed=(m == "Transformer++"))
        for i, (px, py) in enumerate(pts):
            c.marker(px, py, 4.8 if "Titans" in m else 4.0, kind=MODEL_MARKERS[m], fill=col)
        # Label right side cleanly
        ly = pts[2][1] + end_offsets[m]
        c.text(xs[2] + 9, ly, f"{vals[2]:.1f}%", size=9.8, style="bold", fill=col, anchor="lm")

    # Highlight cluster at Tiny (placed cleanly below the random line on the left)
    c.text(xs[0], map_y(28.0), "Tiny: 31,3–31,7%\n(LMB acc = 0%)", size=9.6, style="bold", fill=RED_TXT, anchor="ma")

    # Legend at bottom of Panel C
    leg_y1 = cy1 - 32
    leg_y2 = cy1 - 14
    short_names = [
        ("TF++", "Transformer++"),
        ("Mamba-2", "Mamba-2"),
        ("DeltaNet", "DeltaNet"),
        ("Gated DN", "Gated DeltaNet"),
        ("Titans LMM", "Titans (LMM)"),
        ("Titans MAG", "Titans (MAG)"),
    ]
    for idx, (sn, m) in enumerate(short_names):
        col = MODEL_COLORS[m]
        lx = cx0 + 22 + (idx % 3) * 154
        ly = leg_y1 if idx < 3 else leg_y2
        c.line(lx, ly, lx + 16, ly, fill=col, width=2.4, dashed=(m == "Transformer++"))
        c.marker(lx + 8, ly, 3.6, kind=MODEL_MARKERS[m], fill=col)
        c.text(lx + 22, ly, sn, size=10.2, style="semibold", fill=INK, anchor="lm")

    # --- Bottom Synthesis Callout Cards ---
    c.callout(
        32, 608, 795, 738,
        "ĐIỂM KHỚP VỚI PAPER (BẢNG 1 & BẢNG 6)",
        [
            "• Thứ hạng cả 4 baseline khớp tuyệt đối 100%: Gated DeltaNet < Mamba-2 < DeltaNet < Transformer++ (PPL ↓).",
            "• Titans (MAG) vượt trội Titans (LMM) (−30,2% Wiki PPL, −27,7% LMB PPL) và thắng Transformer++ (−10,6% Wiki PPL).",
            "• Xu hướng cùng chiều trên cả WikiText PPL, LAMBADA PPL và FineWeb test PPL.",
        ],
        bg=GREEN_BG, bd=GREEN_BD, title_c=GREEN_TXT,
    )
    c.callout(
        815, 608, 1588, 738,
        "ĐIỂM LỆCH SO VỚI PAPER & NGUYÊN NHÂN QUY MÔ (100M vs 15B–30B TOKENS)",
        [
            "• Thứ hạng Titans tụt xuống #4 (MAG) và #6 (LMM) thay vì #1–#2 như paper: ở 3.050 bước, MLP bộ nhớ sâu hội tụ chậm hơn RNN tuyến tính.",
            "• Commonsense Avg. (31,3–31,7%) nằm sát sàn đoán ngẫu nhiên: LMB acc = 0%, Hella ≈ 25%, 5/6 mô hình sụp về 1 lớp trên BoolQ (37,83%).",
            "• Ngân sách 100M token nhỏ hơn 150×–300× so với paper nên chưa qua ngưỡng nổi lên (emergence) cho suy luận zero-shot.",
        ],
        bg=AMBER_BG, bd=AMBER_BD, title_c=AMBER_TXT,
    )

    c.footer("Nguồn: Kết quả benchmark tiny H100 (FineWeb-Edu 100M, 3.050 bước) & Paper Titans NeurIPS 2025 (Bảng 1 trang 8, Bảng 6 trang 35).")
    c.save(OUT_DIR / "fig1_lm_reasoning_vs_paper.png")


# ==================== FIG 2: FINEWEB PPL vs SEQUENCE LENGTH ====================

def draw_fig2():
    c = Canvas(1620, 740)
    c.header(
        "Hình 2. FineWeb Test Perplexity theo độ dài chuỗi (1K → 16K) & Độ bền ngoại suy",
        "Đánh giá ppl_all ở 1K–16K • Đối chiếu khả năng giữ ổn định ngữ cảnh dài với Paper Titans (Mục 4.4, Hình 3)",
    )

    # --- Panel A: Absolute FineWeb PPL across 1K..16K ---
    ax0, ay0, ax1, ay1 = 32, 98, 820, 588
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((ax0 + ax1) / 2, ay0 + 16, "A. FineWeb Test Perplexity (ppl_all ↓) theo độ dài ngữ cảnh", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((ax0 + ax1) / 2, ay0 + 36, "Mọi mô hình đạt đáy tại 2K; Transformer++ tăng vọt mạnh nhất từ 4K → 16K", size=10.8, style="italic", fill=MUTED, anchor="ma")

    px0, py0, px1, py1 = ax0 + 68, ay0 + 70, ax1 - 150, ay1 - 56
    ymin, ymax = 125.0, 290.0

    def map_ya(v):
        return py1 - ((v - ymin) / (ymax - ymin)) * (py1 - py0)

    for tick in [140, 160, 180, 200, 220, 240, 260, 280]:
        ty = map_ya(tick)
        c.line(px0, ty, px1, ty, fill=GRID, width=1.0)
        c.text(px0 - 10, ty, str(tick), size=10.5, style="regular", fill=MUTED, anchor="rm")
    c.vtext(ax0 + 20, (py0 + py1) / 2, "FineWeb Perplexity (ppl_all ↓)", size=11.5, style="semibold", fill=MUTED)

    xs = [px0 + i * (px1 - px0) / (len(FW_LENS) - 1) for i in range(len(FW_LENS))]
    for i, lbl in enumerate(FW_LENS):
        c.line(xs[i], py0, xs[i], py1, fill=GRID, width=1.0, dashed=(lbl != "2K"))
        c.text(xs[i], py1 + 12, lbl, size=11, style="bold" if lbl == "2K" else "semibold", fill=BLUE_TXT if lbl == "2K" else INK, anchor="ma")
    c.text((px0 + px1) / 2, py1 + 34, "Độ dài chuỗi đánh giá (token)", size=11, style="semibold", fill=MUTED, anchor="ma")

    # Highlight 2K vertical reference
    c.line(xs[1], py0, xs[1], py1, fill=BLUE_BD, width=1.3, dashed=True)
    c.text(xs[1], py0 - 6, "Đáy PPL (2K)", size=9.8, style="bold", fill=BLUE_TXT, anchor="mb")

    # End label y-offsets to avoid overlap
    end_adj_a = {
        "Titans (LMM)": 0,
        "Transformer++": 0,
        "Titans (MAG)": 0,
        "DeltaNet": -2,
        "Mamba-2": 3,
        "Gated DeltaNet": 0,
    }
    for m in MODELS:
        col = MODEL_COLORS[m]
        vals = TINY_FINEWEB[m]
        pts = [(xs[i], map_ya(vals[i])) for i in range(len(vals))]
        c.polyline(pts, fill=col, width=3.0 if m in ("Titans (MAG)", "Transformer++", "Gated DeltaNet") else 2.4, dashed=(m == "Transformer++"))
        for px, py in pts:
            c.marker(px, py, 4.6, kind=MODEL_MARKERS[m], fill=col)
        ly = pts[-1][1] + end_adj_a[m]
        c.text(px1 + 10, ly, f"{m} ({vals[-1]:.1f})", size=10.5, style="bold", fill=col, anchor="lm")

    # --- Panel B: Relative Drift Δ% from 2K baseline (2K -> 16K) ---
    bx0, by0, bx1, by1 = 840, 98, 1588, 588
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((bx0 + bx1) / 2, by0 + 16, "B. Độ trôi Perplexity tương đối khi ngoại suy (Δ% so với mốc 2K ↓)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((bx0 + bx1) / 2, by0 + 36, "KHỚP MẠNH LUẬN ĐIỂM PAPER: Toàn bộ mô hình hồi quy/bộ nhớ bền gấp ~2,4× Transformer++", size=10.8, style="italic", fill=GREEN_TXT, anchor="ma")

    qx0, qy0, qx1, qy1 = bx0 + 68, by0 + 70, bx1 - 155, by1 - 56
    dmin, dmax = -1.5, 22.0

    def map_yb(v):
        return qy1 - ((v - dmin) / (dmax - dmin)) * (qy1 - qy0)

    for tick in [0, 5, 10, 15, 20]:
        ty = map_yb(tick)
        c.line(qx0, ty, qx1, ty, fill=GRID, width=1.0)
        c.text(qx0 - 10, ty, f"+{tick}%" if tick > 0 else "0%", size=10.5, style="regular", fill=MUTED, anchor="rm")
    c.line(qx0, map_yb(0), qx1, map_yb(0), fill=MUTED, width=1.3)
    c.vtext(bx0 + 20, (qy0 + qy1) / 2, "Mức tăng PPL so với 2K (Δ% ↓)", size=11.5, style="semibold", fill=MUTED)

    ext_lens = ["2K", "4K", "8K", "16K"]
    qxs = [qx0 + i * (qx1 - qx0) / (len(ext_lens) - 1) for i in range(len(ext_lens))]
    for i, lbl in enumerate(ext_lens):
        c.line(qxs[i], qy0, qxs[i], qy1, fill=GRID, width=1.0, dashed=True)
        c.text(qxs[i], qy1 + 12, lbl, size=11, style="semibold", fill=INK, anchor="ma")
    c.text((qx0 + qx1) / 2, qy1 + 34, "Độ dài chuỗi ngoại suy (token)", size=11, style="semibold", fill=MUTED, anchor="ma")

    # Shaded green stability band (+6% to +9% at 16K)
    c.rect(qx0, map_yb(9.2), qx1, map_yb(5.8), fill="#DCFCE7", outline=None)
    c.text(qx0 + 8, map_yb(9.0) + 12, "Vùng ổn định của 5 mô hình RNN/Titans (+6,4% → +8,6% tại 16K)", size=9.8, style="semibold", fill=GREEN_TXT, anchor="lm")

    # Custom end label positions for Panel B so all 5 clustered curves are legible
    b_end_y_override = {
        "Transformer++": map_yb(19.43),
        "Mamba-2":       map_yb(8.55) - 22,
        "Gated DeltaNet": map_yb(8.13) - 6,
        "Titans (MAG)":  map_yb(7.95) + 10,
        "Titans (LMM)":  map_yb(7.01) + 25,
        "DeltaNet":      map_yb(6.41) + 40,
    }
    for m in MODELS:
        col = MODEL_COLORS[m]
        raw = TINY_FINEWEB[m][1:]  # 2K, 4K, 8K, 16K
        base = raw[0]
        drifts = [(v - base) / base * 100.0 for v in raw]
        pts = [(qxs[i], map_yb(drifts[i])) for i in range(len(drifts))]
        c.polyline(pts, fill=col, width=3.0 if m in ("Transformer++", "Titans (MAG)", "Titans (LMM)") else 2.2, dashed=(m == "Transformer++"))
        for px, py in pts:
            c.marker(px, py, 4.5, kind=MODEL_MARKERS[m], fill=col)
        ly = b_end_y_override[m]
        # subtle leader line if offset
        if abs(ly - pts[-1][1]) > 4:
            c.line(qx1 + 2, pts[-1][1], qx1 + 10, ly, fill=col, width=1.0)
        c.text(qx1 + 13, ly, f"{m} (+{drifts[-1]:.1f}%)", size=10.2, style="bold", fill=col, anchor="lm")

    # Callout inside Panel B comparing Transformer++ gap
    c.callout(
        qx0 + 14, qy0 + 12, qx0 + 345, qy0 + 102,
        "Ngoại suy 2K → 16K (So với Paper Hình 3)",
        [
            "• Transformer++ sụp +19,4% (+40,7 PPL).",
            "• Titans MAG chỉ trôi +8,0%, nới rộng khoảng cách",
            "  thắng Transformer++ từ −17,3 (2K) lên −42,7 PPL (16K).",
        ],
        bg=BG, bd=GREEN_BD, title_c=GREEN_TXT,
    )

    # Bottom summary strip
    c.callout(
        32, 606, 1588, 704,
        "ĐỐI CHIẾU VỚI PAPER HÌNH 3 (TRANG 9 & 34 — PERPLEXITY THEO ĐỘ DÀI CHUỖI)",
        [
            "• Điểm khớp: Toàn bộ mô hình trạng thái cố định / bộ nhớ dài hạn (DeltaNet +6,4%, Titans LMM +7,0%, Titans MAG +8,0%, Gated DeltaNet +8,1%, Mamba-2 +8,6%) chống suy thoái OOD tốt gấp ~2,4 lần Transformer++ (+19,4%).",
            "• Điểm khác quy mô: Trong Hình 3 của paper (170M–760M trên The Pile), Titans LMM (L_M ≥ 2) giữ PPL phẳng hoặc giảm khi chuỗi dài tới 16K–32K; ở quy mô tiny (100M tok), mọi mô hình vẫn tăng nhẹ sau 2K nhưng ổn định hơn hẳn attention toàn phần.",
        ],
        bg=BLUE_BG, bd=BLUE_BD, title_c=BLUE_TXT,
    )

    c.footer("Nguồn: FineWeb test perplexity (ppl_all) từ lần chạy tiny H100 & Paper Titans NeurIPS 2025 (Mục 4.4, Hình 3 trang 9).")
    c.save(OUT_DIR / "fig2_fineweb_ppl_length_vs_paper.png")


# ==================== FIG 3: H100 THROUGHPUT vs PAPER FIG 10 ====================

def draw_fig3():
    c = Canvas(1620, 740)
    c.header(
        "Hình 3. Throughput huấn luyện theo độ dài chuỗi — Paper (Hình 10) vs Thực nghiệm H100 (Tiny)",
        "H100 BF16, ngân sách 32.768 token/batch (fwd + bwd) • Đối chiếu trực tiếp Paper Hình 10 (trang 36)",
    )

    # --- Panel A: Paper Figure 10 ---
    ax0, ay0, ax1, ay1 = 32, 98, 795, 588
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((ax0 + ax1) / 2, ay0 + 16, "A. Paper Titans — Hình 10 (Kernel song song + FlashAttention)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((ax0 + ax1) / 2, ay0 + 36, "Đọc từ Hình 10 (trang 36 PDF) • Đơn vị: nghìn token/giây (thang tuyến tính)", size=10.8, style="italic", fill=MUTED, anchor="ma")

    px0, py0, px1, py1 = ax0 + 68, ay0 + 70, ax1 - 145, ay1 - 56
    ymin, ymax = 20.0, 54.0

    def map_ya(v):
        return py1 - ((v - ymin) / (ymax - ymin)) * (py1 - py0)

    for tick in [25, 30, 35, 40, 45, 50]:
        ty = map_ya(tick)
        c.line(px0, ty, px1, ty, fill=GRID, width=1.0)
        c.text(px0 - 10, ty, f"{tick}k", size=10.5, style="regular", fill=MUTED, anchor="rm")
    c.vtext(ax0 + 20, (py0 + py1) / 2, "Throughput (×10³ token/giây ↑)", size=11.5, style="semibold", fill=MUTED)

    xs = [px0 + i * (px1 - px0) / (len(TP_LENS) - 1) for i in range(len(TP_LENS))]
    for i, lbl in enumerate(TP_LENS):
        c.line(xs[i], py0, xs[i], py1, fill=GRID, width=1.0, dashed=True)
        c.text(xs[i], py1 + 12, lbl, size=11, style="semibold", fill=INK, anchor="ma")
    c.text((px0 + px1) / 2, py1 + 34, "Độ dài chuỗi L (token)", size=11, style="semibold", fill=MUTED, anchor="ma")

    p10_offsets = {
        "Mamba-2": 0,
        "Gated DeltaNet": 0,
        "Titans (MAG)": -6,
        "Titans (LMM)": 8,
        "Transformer++": 0,
    }
    for m, vals in PAPER_FIG10_TP.items():
        col = MODEL_COLORS[m]
        pts = [(xs[i], map_ya(vals[i])) for i in range(len(vals))]
        c.polyline(pts, fill=col, width=2.8 if "Titans" in m or m == "Transformer++" else 2.3, dashed=(m == "Transformer++"))
        for px, py in pts:
            c.marker(px, py, 4.6, kind=MODEL_MARKERS[m], fill=col)
        ly = pts[-1][1] + p10_offsets[m]
        c.text(px1 + 10, ly, f"{m} ({vals[-1]:.1f}k)", size=10.2, style="bold", fill=col, anchor="lm")

    c.callout(
        px0 + 160, py0 + 6, px1 - 8, py0 + 92,
        "Xu hướng chuẩn của Paper (Hình 10)",
        [
            "• Titans & RNN gần như PHẲNG (2K → 16K).",
            "• Titans chỉ chậm hơn Mamba2/GDN ~10–15%.",
            "• Transformer++ rơi −52%, tụt dưới tất cả ở 8K–16K.",
        ],
        bg=GREEN_BG, bd=GREEN_BD, title_c=GREEN_TXT,
    )

    # --- Panel B: Our H100 Tiny Run (Log scale Y) ---
    bx0, by0, bx1, by1 = 815, 98, 1588, 588
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((bx0 + bx1) / 2, by0 + 16, "B. Thực nghiệm H100 (Tiny, BF16) — Thang Log₁₀", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((bx0 + bx1) / 2, by0 + 36, "Fused kernels (DeltaNet/GDN) tái hiện điểm cắt TF++; Titans PyTorch tuần tự giảm 1/2 mỗi lần ×2 L", size=10.5, style="italic", fill=RED_TXT, anchor="ma")

    qx0, qy0, qx1, qy1 = bx0 + 72, by0 + 70, bx1 - 150, by1 - 56
    log_min, log_max = math.log10(1500.0), math.log10(1600000.0)

    def map_yb(v):
        lv = math.log10(v)
        return qy1 - ((lv - log_min) / (log_max - log_min)) * (qy1 - qy0)

    for tick, tlbl in [(2000, "2k"), (5000, "5k"), (10000, "10k"), (30000, "30k"), (100000, "100k"), (300000, "300k"), (1000000, "1M")]:
        ty = map_yb(tick)
        c.line(qx0, ty, qx1, ty, fill=GRID, width=1.0)
        c.text(qx0 - 10, ty, tlbl, size=10.5, style="regular", fill=MUTED, anchor="rm")
    c.vtext(bx0 + 20, (qy0 + qy1) / 2, "Throughput H100 (token/giây, thang log ↑)", size=11.5, style="semibold", fill=MUTED)

    qxs = [qx0 + i * (qx1 - qx0) / (len(TP_LENS) - 1) for i in range(len(TP_LENS))]
    for i, lbl in enumerate(TP_LENS):
        c.line(qxs[i], qy0, qxs[i], qy1, fill=GRID, width=1.0, dashed=True)
        c.text(qxs[i], qy1 + 12, lbl, size=11, style="semibold", fill=INK, anchor="ma")
    c.text((qx0 + qx1) / 2, qy1 + 34, "Độ dài chuỗi L (token) • 32.768 token/batch", size=11, style="semibold", fill=MUTED, anchor="ma")

    h100_end_offsets = {
        "DeltaNet": -9,
        "Gated DeltaNet": 2,
        "Transformer++": 14,
        "Mamba-2": 4,
        "Titans (LMM)": -8,
        "Titans (MAG)": 9,
    }
    for m in MODELS:
        col = MODEL_COLORS[m]
        vals = TINY_H100_TP[m]
        pts = [(qxs[i], map_yb(vals[i])) for i in range(len(vals))]
        c.polyline(pts, fill=col, width=2.8 if "Titans" in m or m in ("DeltaNet", "Transformer++") else 2.3, dashed=(m == "Transformer++"))
        for px, py in pts:
            c.marker(px, py, 4.6, kind=MODEL_MARKERS[m], fill=col)
        ly = pts[-1][1] + h100_end_offsets[m]
        v_end = vals[-1]
        v_str = f"{v_end/1000:.0f}k" if v_end >= 10000 else f"{v_end/1000:.2f}k"
        c.text(qx1 + 10, ly, f"{m} ({v_str})", size=10.2, style="bold", fill=col, anchor="lm")

    # Gap vertical bracket arrow between Gated DeltaNet and Titans MAG at 16K
    gx = qxs[3] - 18
    y_top = map_yb(793908) + 6
    y_bot = map_yb(2330) - 6
    c.line(gx, y_top, gx, y_bot, fill=RED_BD, width=1.8, dashed=True)
    c.text(gx - 8, (y_top + y_bot) / 2, "Chậm hơn 341×–390×\n(tại 16K)", size=10.2, style="bold", fill=RED_TXT, anchor="rm")

    # Callout inside Panel B (middle empty log band 28k–320k)
    c.callout(
        qx0 + 10, map_yb(315000), qx0 + 372, map_yb(25000),
        "Hai nhóm hiệu năng tách biệt trên H100",
        [
            "• Nhóm Kernel tối ưu (468k–1,04M tok/s): DeltaNet (−8,5%)",
            "  và Gated DeltaNet (−9,6%) phẳng và vượt TF++ tại 8K–16K",
            "  → KHỚP điểm cắt của Paper Hình 10!",
            "• Titans LMM/MAG (21,5k → 2,3k): quét chunk tuần tự PyTorch",
            "  nên giảm đúng 1/2 mỗi khi L gấp đôi (−87%) → NGƯỢC Hình 10.",
        ],
        bg=RED_BG, bd=RED_BD, title_c=RED_TXT,
    )

    # Bottom bar
    c.callout(
        32, 606, 1588, 704,
        "PHÂN TÍCH NGUYÊN NHÂN KỸ THUẬT (KHỚP vs NGƯỢC HÌNH 10)",
        [
            "• Khớp với Paper: DeltaNet & Gated DeltaNet (dùng kernel Triton/FLA song song theo chunk) giữ throughput gần như bất biến khi L tăng 8× (2K→16K) và vượt mặt Transformer++ (−28,1%) từ mốc 8K trở đi.",
            "• Ngược với Paper: Cài đặt Titans chưa có parallel scan / fused Triton kernel nên độ phức tạp thời gian theo chiều dài chuỗi bị nghẽn bởi vòng lặp tuần tự giữa các chunk (tỷ lệ nghịch 1/L), kéo tốc độ xuống 2,3k–2,8k tok/s ở 16K.",
        ],
        bg=AMBER_BG, bd=AMBER_BD, title_c=AMBER_TXT,
    )

    c.footer("Nguồn: Đo throughput BF16 (32.768 tok/batch, fwd+bwd) trên H100 & Paper Titans NeurIPS 2025 (Hình 10, trang 36).")
    c.save(OUT_DIR / "fig3_throughput_h100_vs_paper.png")


def draw_fig3_10e3():
    """Vẽ throughput hoàn toàn theo đơn vị 10^3 token/giây (thang tuyến tính như Paper Hình 10)
    kèm khung phóng to riêng cho Titans (0–25 ×10^3 token/giây) để thấy rõ cả hai nhóm."""
    c = Canvas(1620, 740)
    c.header(
        "Hình 3b. Throughput huấn luyện theo đơn vị 10³ token/giây — Paper (Hình 10) vs H100 (Tiny)",
        "Cùng đơn vị trục tung 10³ token/giây (thang tuyến tính) như Paper Hình 10 • Kèm khung phóng to vùng Titans (0–25 ×10³ tok/s)",
    )

    # --- Panel A: Paper Figure 10 (10^3 tok/s, linear) ---
    ax0, ay0, ax1, ay1 = 32, 98, 760, 588
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((ax0 + ax1) / 2, ay0 + 16, "A. Paper Titans — Hình 10 (10³ token/giây)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((ax0 + ax1) / 2, ay0 + 36, "Đọc từ Hình 10 (trang 36 PDF) • Trục tung: 10³ token/giây (tuyến tính)", size=10.8, style="italic", fill=MUTED, anchor="ma")

    px0, py0, px1, py1 = ax0 + 68, ay0 + 70, ax1 - 148, ay1 - 56
    ymin, ymax = 20.0, 54.0

    def map_ya(v):
        return py1 - ((v - ymin) / (ymax - ymin)) * (py1 - py0)

    for tick in [25, 30, 35, 40, 45, 50]:
        ty = map_ya(tick)
        c.line(px0, ty, px1, ty, fill=GRID, width=1.0)
        c.text(px0 - 10, ty, str(tick), size=10.5, style="regular", fill=MUTED, anchor="rm")
    c.vtext(ax0 + 20, (py0 + py1) / 2, "Throughput (10³ token/giây ↑)", size=11.5, style="semibold", fill=MUTED)

    xs = [px0 + i * (px1 - px0) / 3.0 for i in range(4)]
    for i, lbl in enumerate(TP_LENS):
        c.line(xs[i], py0, xs[i], py1, fill=GRID, width=1.0, dashed=True)
        c.text(xs[i], py1 + 12, lbl, size=11, style="semibold", fill=INK, anchor="ma")
    c.text((px0 + px1) / 2, py1 + 34, "Độ dài chuỗi L (token)", size=11, style="semibold", fill=MUTED, anchor="ma")

    p10_offsets = {"Mamba-2": 0, "Gated DeltaNet": 0, "Titans (MAG)": -6, "Titans (LMM)": 8, "Transformer++": 0}
    for m, vals in PAPER_FIG10_TP.items():
        col = MODEL_COLORS[m]
        pts = [(xs[i], map_ya(vals[i])) for i in range(4)]
        c.polyline(pts, fill=col, width=2.8 if "Titans" in m or m == "Transformer++" else 2.2, dashed=(m == "Transformer++"))
        for px, py in pts:
            c.marker(px, py, 4.6, kind=MODEL_MARKERS[m], fill=col)
        c.text(px1 + 10, pts[-1][1] + p10_offsets[m], f"{m} ({vals[-1]:.1f})", size=10.2, style="bold", fill=col, anchor="lm")

    # --- Panel B: H100 Tiny (10^3 tok/s, linear 0..1100) + Inset Zoom (0..25) ---
    bx0, by0, bx1, by1 = 780, 98, 1588, 588
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((bx0 + bx1) / 2, by0 + 16, "B. Thực nghiệm H100 Tiny (10³ token/giây — Thang tuyến tính)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((bx0 + bx1) / 2, by0 + 36, "BF16, 32.768 token/batch • DeltaNet & GDN cắt vượt Transformer++ ở 8K–16K; Titans nằm sát đáy", size=10.6, style="italic", fill=MUTED, anchor="ma")

    qx0, qy0, qx1, qy1 = bx0 + 72, by0 + 70, bx1 - 165, by1 - 56
    hmin, hmax = 0.0, 1120.0

    def map_yb(v_k):
        return qy1 - ((v_k - hmin) / (hmax - hmin)) * (qy1 - qy0)

    for tick in [0, 200, 400, 600, 800, 1000]:
        ty = map_yb(tick)
        c.line(qx0, ty, qx1, ty, fill=GRID, width=1.0)
        c.text(qx0 - 10, ty, f"{tick:,}".replace(",", "."), size=10.5, style="regular", fill=MUTED, anchor="rm")
    c.vtext(bx0 + 20, (qy0 + qy1) / 2, "Throughput H100 (10³ token/giây ↑)", size=11.5, style="semibold", fill=MUTED)

    qxs = [qx0 + i * (qx1 - qx0) / 3.0 for i in range(4)]
    for i, lbl in enumerate(TP_LENS):
        c.line(qxs[i], qy0, qxs[i], qy1, fill=GRID, width=1.0, dashed=True)
        c.text(qxs[i], qy1 + 12, lbl, size=11, style="semibold", fill=INK, anchor="ma")
    c.text((qx0 + qx1) / 2, qy1 + 34, "Độ dài chuỗi L (token)", size=11, style="semibold", fill=MUTED, anchor="ma")

    # Draw all 6 models in 10^3 tok/s
    lin_end_offsets = {
        "DeltaNet": -4,
        "Gated DeltaNet": 0,
        "Transformer++": 5,
        "Mamba-2": 0,
        "Titans (LMM)": -9,
        "Titans (MAG)": 7,
    }
    for m in MODELS:
        col = MODEL_COLORS[m]
        vals_k = [v / 1000.0 for v in TINY_H100_TP[m]]
        pts = [(qxs[i], map_yb(vals_k[i])) for i in range(4)]
        c.polyline(pts, fill=col, width=2.8 if "Titans" in m or m in ("DeltaNet", "Transformer++") else 2.3, dashed=(m == "Transformer++"))
        for px, py in pts:
            c.marker(px, py, 4.5, kind=MODEL_MARKERS[m], fill=col)
        v_end = vals_k[-1]
        v_str = f"{v_end:.1f}" if v_end >= 50 else f"{v_end:.2f}"
        c.text(qx1 + 10, pts[-1][1] + lin_end_offsets[m], f"{m} ({v_str})", size=10.2, style="bold", fill=col, anchor="lm")

    # Value labels on Transformer++ & DeltaNet at 2K to show crossover clearly
    c.text(qxs[0] + 6, map_yb(1036.81) - 10, "1.036,8", size=9.6, style="bold", fill=MODEL_COLORS["Transformer++"], anchor="lb")
    c.text(qxs[0] + 6, map_yb(992.47) + 14, "992,5", size=9.6, style="bold", fill=MODEL_COLORS["DeltaNet"], anchor="lt")

    # Zoomed inset box for Titans (0..25 ×10^3 tok/s) placed cleanly in empty middle band (120..440)
    ix0, iy0, ix1, iy1 = qx0 + 26, map_yb(435), qx0 + 385, map_yb(105)
    c.rect(ix0, iy0, ix1, iy1, fill=BG, outline=RED_BD, width=1.4, radius=7)
    c.text(ix0 + 12, iy0 + 10, "Phóng to Titans (0 – 25 × 10³ token/giây)", size=10.5, style="bold", fill=RED_TXT)
    zx0, zy0, zx1, zy1 = ix0 + 44, iy0 + 34, ix1 - 86, iy1 - 24
    zmax = 25.0

    def map_z(v_k):
        return zy1 - (v_k / zmax) * (zy1 - zy0)

    for zt in [0, 10, 20]:
        ty = map_z(zt)
        c.line(zx0, ty, zx1, ty, fill=GRID, width=0.9)
        c.text(zx0 - 6, ty, str(zt), size=9.2, style="regular", fill=MUTED, anchor="rm")
    zxs = [zx0 + i * (zx1 - zx0) / 3.0 for i in range(4)]
    for i, lbl in enumerate(TP_LENS):
        c.line(zxs[i], zy0, zxs[i], zy1, fill=GRID, width=0.8, dashed=True)
        c.text(zxs[i], zy1 + 8, lbl, size=9.2, style="semibold", fill=INK, anchor="ma")
    for m, yoff in [("Titans (LMM)", -6), ("Titans (MAG)", 8)]:
        col = MODEL_COLORS[m]
        vk = [v / 1000.0 for v in TINY_H100_TP[m]]
        pts = [(zxs[i], map_z(vk[i])) for i in range(4)]
        c.polyline(pts, fill=col, width=2.4)
        for i, (px, py) in enumerate(pts):
            c.marker(px, py, 3.8, kind=MODEL_MARKERS[m], fill=col)
            if i in (0, 1, 2):
                dx = 12 if i == 0 else 2
                c.text(px + dx, py + (-11 if m == "Titans (LMM)" else 11), f"{vk[i]:.1f}", size=8.8, style="bold", fill=col, anchor="mm")
        c.text(zx1 + 6, pts[-1][1] + yoff, f"{m.replace('Titans ','')} ({vk[-1]:.2f})", size=9.2, style="bold", fill=col, anchor="lm")

    # Dashed connector from inset bottom-right to Titans floor at 4K–8K
    c.line(ix0 + 180, iy1, qxs[1], map_yb(11.04) - 6, fill=RED_BD, width=1.2, dashed=True)

    # Bottom takeaway strip
    c.callout(
        32, 606, 1588, 704,
        "SO SÁNH TRỰC TIẾP TRÊN CÙNG ĐƠN VỊ 10³ TOKEN/GIÂY (THANG TUYẾN TÍNH)",
        [
            "• Nhóm Kernel tối ưu trên H100 (DeltaNet 992,5→908,5; Gated DeltaNet 878,3→793,9; Transformer++ 1.036,8→745,1; Mamba-2 718,7→467,8 ×10³ tok/s) chạy nhanh gấp ~20× so với paper nhờ cỡ mô hình tiny, đồng thời tái hiện đúng điểm cắt DeltaNet/GDN vượt Transformer++ từ 8K.",
            "• Titans (LMM 21,51→2,77 và MAG 17,63→2,33 ×10³ tok/s) nằm sát trục hoành khi vẽ tuyến tính cùng nhóm baseline (chậm hơn 41× ở 2K đến 390× ở 16K) và giảm đúng 1/2 mỗi khi độ dài L tăng gấp đôi — trái ngược đường nằm ngang ~35–36 ×10³ tok/s trong Hình 10 của paper.",
        ],
        bg=BLUE_BG, bd=BLUE_BD, title_c=BLUE_TXT,
    )

    c.footer("Nguồn: Throughput huấn luyện H100 (BF16, 32.768 tok/batch, fwd+bwd) & Paper Titans NeurIPS 2025 (Hình 10, trang 36) — Đơn vị: 10³ token/giây.")
    c.save(OUT_DIR / "fig3_throughput_10e3_vs_paper.png")


# ==================== FIG 4: S-NIAH & OVERALL COMPARISON MATRIX ====================

def draw_fig4():
    c = Canvas(1620, 790)
    c.header(
        "Hình 4. RULER S-NIAH Zero-Shot (Bảng 2) & Bảng tổng hợp đối chiếu Tiny H100 với Paper Titans",
        "Trái: S-NIAH-PK & S-NIAH-N (Paper Bảng 2 vs Tiny = 0%) • Phải: Ma trận tổng hợp khớp / lệch trên cả 4 hạng mục",
    )

    # --- Panel A: Paper Table 2 S-NIAH-PK & S-NIAH-N vs Tiny (0%) ---
    ax0, ay0, ax1, ay1 = 32, 98, 860, 742
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((ax0 + ax1) / 2, ay0 + 16, "A. RULER S-NIAH Zero-Shot — Paper Bảng 2 vs Tiny H100 (0,00%)", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((ax0 + ax1) / 2, ay0 + 36, "Độ chính xác khớp chuỗi tuyệt đối (%) • Ở Tiny 100M, cả 6/6 mô hình đều đạt 0,00% trên mọi ô", size=10.8, style="italic", fill=MUTED, anchor="ma")

    # Two sub-axes stacked inside Panel A: Top = S-NIAH-PK, Bottom = S-NIAH-N
    sub_specs = [
        ("S-NIAH-PK (Passkey)", PAPER_SNIAH_PK, ay0 + 78, ay0 + 306),
        ("S-NIAH-N (Number)",   PAPER_SNIAH_N,  ay0 + 368, ay0 + 590),
    ]
    sniah_colors = {
        "Mamba-2": MODEL_COLORS["Mamba-2"],
        "DeltaNet": MODEL_COLORS["DeltaNet"],
        "Gated DeltaNet*": MODEL_COLORS["Gated DeltaNet"],
        "Titans (LMM)": MODEL_COLORS["Titans (LMM)"],
        "Titans (MAG)": MODEL_COLORS["Titans (MAG)"],
    }
    sniah_markers = {
        "Mamba-2": "square",
        "DeltaNet": "diamond",
        "Gated DeltaNet*": "circle",
        "Titans (LMM)": "square",
        "Titans (MAG)": "circle",
    }

    for stitle, sdata, sy0, sy1 in sub_specs:
        sx0, sx1 = ax0 + 68, ax1 - 155
        c.text(sx0, sy0 - 18, stitle, size=11.8, style="bold", fill=INK, anchor="lm")

        def map_sy(v):
            return sy1 - (v / 105.0) * (sy1 - sy0)

        for tick in [0, 25, 50, 75, 100]:
            ty = map_sy(tick)
            c.line(sx0, ty, sx1, ty, fill=GRID, width=1.0)
            c.text(sx0 - 10, ty, f"{tick}%", size=10, style="regular", fill=MUTED, anchor="rm")

        sxs = [sx0 + i * (sx1 - sx0) / 3.0 for i in range(4)]
        for i, lbl in enumerate(TP_LENS):
            c.line(sxs[i], sy0, sxs[i], sy1, fill=GRID, width=1.0, dashed=True)
            c.text(sxs[i], sy1 + 10, lbl, size=10.5, style="semibold", fill=INK, anchor="ma")

        # Plot Paper lines
        end_adj = (
            {"Gated DeltaNet*": -10, "Titans (MAG)": 2, "Titans (LMM)": 14, "DeltaNet": 0, "Mamba-2": -8}
            if "PK" in stitle
            else {"Titans (MAG)": -10, "Gated DeltaNet*": 4, "Titans (LMM)": 0, "DeltaNet": -12, "Mamba-2": -2}
        )
        for m, vals in sdata.items():
            col = sniah_colors[m]
            pts = [(sxs[i], map_sy(vals[i])) for i in range(4)]
            c.polyline(pts, fill=col, width=2.6 if "Titans" in m else 2.1, dashed=(m == "Gated DeltaNet*"))
            for px, py in pts:
                c.marker(px, py, 4.2, kind=sniah_markers[m], fill=col)
            ly = pts[-1][1] + end_adj[m]
            c.text(sx1 + 8, ly, f"{m} ({vals[-1]:.1f}%)", size=9.8, style="bold", fill=col, anchor="lm")

        # Plot Tiny 0% flat bar across bottom
        y0_line = map_sy(0)
        c.line(sx0, y0_line, sx1, y0_line, fill=RED_BD, width=3.5)
        for px in sxs:
            c.marker(px, y0_line, 4.5, kind="triangle", fill=RED_BD)
        c.text(sx1 + 8, y0_line + 12, "Tiny 6/6 mô hình (0,0%)", size=9.8, style="bold", fill=RED_TXT, anchor="lm")

    c.text(ax0 + 24, ay1 - 24, "*Paper Bảng 2 báo cáo biến thể hybrid Gated DeltaNet-H2* (không có Gated DeltaNet thuần hay Transformer++).", size=9.8, style="italic", fill=MUTED)

    # --- Panel B: Structured Comparison Summary Matrix ---
    bx0, by0, bx1, by1 = 880, 98, 1588, 742
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2, radius=8)
    c.text((bx0 + bx1) / 2, by0 + 16, "B. Tổng hợp đối chiếu 4 hạng mục: Tiny H100 vs Paper Titans", size=13.5, style="bold", fill=INK, anchor="ma")
    c.text((bx0 + bx1) / 2, by0 + 36, "Phân loại mức độ nhất quán thực nghiệm & nguyên nhân chính", size=10.8, style="italic", fill=MUTED, anchor="ma")

    cards = [
        (
            "1. Language Modeling PPL (Bảng 1)",
            "KHỚP 1 PHẦN",
            AMBER_BG, AMBER_BD, AMBER_TXT,
            [
                "• Khớp 100% thứ hạng 4 baseline: Gated DeltaNet < Mamba-2 < DeltaNet < TF++.",
                "• Khớp quan hệ nội bộ Titans: MAG (1.837) thắng sâu LMM (2.630) & TF++ (2.054).",
                "• Lệch: Titans đứng #4/#6 thay vì #1/#2 (do 3.050 bước quá ngắn cho MLP bộ nhớ).",
            ],
        ),
        (
            "2. Commonsense & RULER S-NIAH (Bảng 1 & 2)",
            "CHƯA ĐẠT NGƯỠNG",
            RED_BG, RED_BD, RED_TXT,
            [
                "• Commonsense Avg. 31,3–31,7% (sát sàn ngẫu nhiên ~30,8%); LMB acc = 0%.",
                "• 5/6 mô hình sụp BoolQ về đúng 37,83% (chỉ đoán 1 lớp thiểu số).",
                "• S-NIAH zero-shot = 0,00% toàn bảng (paper 80–99%): cần dữ liệu lớn gấp >100×.",
            ],
        ),
        (
            "3. Ngoại suy FineWeb 1K → 16K (vs Hình 3)",
            "KHỚP MẠNH",
            GREEN_BG, GREEN_BD, GREEN_TXT,
            [
                "• Transformer++ suy thoái nặng nhất: +19,4% từ 2K → 16K (209,3 → 250,0).",
                "• Cả 5 mô hình RNN/Titans trôi chỉ +6,4% đến +8,6% (bền gấp ~2,4× TF++).",
                "• Titans (MAG) mở rộng lợi thế trước TF++ từ −17,3 PPL (2K) lên −42,7 PPL (16K).",
            ],
        ),
        (
            "4. Throughput H100 2K → 16K (vs Hình 10)",
            "KHỚP BASELINE / NGƯỢC TITANS",
            AMBER_BG, AMBER_BD, AMBER_TXT,
            [
                "• Khớp Hình 10: DeltaNet (−8,5%) & Gated DeltaNet (−9,6%) phẳng và vượt TF++ ở 8K–16K.",
                "• Ngược Hình 10: Titans LMM/MAG giảm 1/2 mỗi khi ×2 L (21,5k → 2,3k tok/s).",
                "• Khoảng cách 41× (2K) → 390× (16K) do thiếu kernel song song / Triton tối ưu.",
            ],
        ),
    ]

    cy = by0 + 62
    card_h = 114
    gap = 10
    for title, badge, bg, bd, txt_c, lines in cards:
        c.rect(bx0 + 18, cy, bx1 - 18, cy + card_h, fill=BG, outline=bd, width=1.5, radius=8)
        # Left accent bar
        c.rect(bx0 + 18, cy, bx0 + 25, cy + card_h, fill=bd, outline=bd, radius=2)
        c.text(bx0 + 36, cy + 12, title, size=11.8, style="bold", fill=INK)
        # Badge pill
        bw = len(badge) * 6.8 + 20
        c.rect(bx1 - 30 - bw, cy + 8, bx1 - 30, cy + 29, fill=bg, outline=bd, width=1.1, radius=10)
        c.text(bx1 - 30 - bw / 2, cy + 18.5, badge, size=9.2, style="bold", fill=txt_c, anchor="mm")
        ly = cy + 40
        for ln in lines:
            c.text(bx0 + 36, ly, ln, size=10.3, style="regular", fill=INK)
            ly += 22
        cy += card_h + gap

    # Bottom recommendation box inside Panel B
    c.rect(bx0 + 18, cy + 2, bx1 - 18, by1 - 16, fill=BLUE_BG, outline=BLUE_BD, width=1.2, radius=8)
    c.text(bx0 + 32, cy + 14, "Hàm ý thực nghiệm:", size=10.8, style="bold", fill=BLUE_TXT)
    c.text(bx0 + 146, cy + 14, "Ở quy mô tiny (100M tok), Perplexity & độ trôi theo chiều dài (Hình 2) phản ánh đúng kiến trúc;", size=10.1, style="regular", fill=INK)
    c.text(bx0 + 32, cy + 36, "muốn tái hiện Bảng 1/2 cần tăng mạnh dữ liệu train (>1B–15B tok), còn để khớp Hình 10 cần cài đặt Triton / parallel scan cho Titans.", size=10.1, style="regular", fill=INK)

    c.footer("Nguồn: Tổng hợp 4 bảng benchmark tiny H100 & Paper Titans NeurIPS 2025 (Bảng 1, 2, 6; Hình 3, 10).")
    c.save(OUT_DIR / "fig4_sniah_and_summary_vs_paper.png")


if __name__ == "__main__":
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig3_10e3()
    draw_fig4()
    print("All 5 charts generated successfully!")
