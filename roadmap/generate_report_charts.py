"""Sinh bộ 8 biểu đồ PNG chất lượng cao (2x supersampling) đối chiếu thực nghiệm dự án với 10 thực nghiệm trong paper Titans (NeurIPS 2025).

Chạy:
    python roadmap/generate_report_charts.py

Kết quả:
    roadmap/report_charts/fig01_*.png ... fig08_*.png
"""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "report_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path(r"C:\Windows\Fonts")
SS = 2  # 2x supersampling for crisp anti-aliased rendering

# Palette (clean publication theme)
BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"
INK = "#0F172A"
MUTED = "#475569"
SUBTLE = "#94A3B8"

BLUE = "#2563EB"      # Titans LMM / primary
TEAL = "#0D9488"      # Titans MAL / hybrid
INDIGO = "#4F46E5"    # Titans MAC
CYAN = "#0891B2"      # Titans MAG
ORANGE = "#EA580C"    # TTT-Linear
AMBER = "#D97706"     # TTT-MLP / warning
VIOLET = "#7C3AED"    # Transformer
SLATE = "#64748B"     # SWA
GREEN = "#16A34A"     # Khớp paper
RED = "#DC2626"       # Ngược paper / OOM / phân kỳ
ROSE = "#E11D48"


def load_font(size: int, style: str = "regular") -> ImageFont.FreeTypeFont:
    mapping = {
        "regular": "segoeui.ttf",
        "bold": "segoeuib.ttf",
        "semibold": "seguisb.ttf",
        "italic": "segoeuii.ttf",
    }
    p = FONT_DIR / mapping.get(style, "segoeui.ttf")
    if not p.exists():
        p = FONT_DIR / "arial.ttf"
    return ImageFont.truetype(str(p), size * SS)


class Canvas:
    def __init__(self, w: int, h: int, bg: str = BG):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * SS, h * SS), bg)
        self.d = ImageDraw.Draw(self.img)

    def s(self, v: float) -> int:
        return int(round(v * SS))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1, radius=0):
        box = [self.s(x0), self.s(y0), self.s(x1), self.s(y1)]
        if radius > 0:
            self.d.rounded_rectangle(box, radius=self.s(radius), fill=fill, outline=outline, width=self.s(width))
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=self.s(width))

    def line(self, x0, y0, x1, y1, fill=INK, width=2, dashed=False):
        if not dashed:
            self.d.line([self.s(x0), self.s(y0), self.s(x1), self.s(y1)], fill=fill, width=self.s(width))
        else:
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                return
            dash, gap = 7, 5
            n = int(dist / (dash + gap)) + 1
            for i in range(n):
                t0 = (i * (dash + gap)) / dist
                t1 = min(1.0, (i * (dash + gap) + dash) / dist)
                if t0 < 1.0:
                    self.d.line([self.s(x0 + dx * t0), self.s(y0 + dy * t0),
                                 self.s(x0 + dx * t1), self.s(y0 + dy * t1)], fill=fill, width=self.s(width))

    def polyline(self, pts, fill=BLUE, width=2.5, dashed=False):
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            self.line(x0, y0, x1, y1, fill=fill, width=width, dashed=dashed)

    def circle(self, cx, cy, r, fill=BLUE, outline=BG, width=1.5):
        self.d.ellipse([self.s(cx - r), self.s(cy - r), self.s(cx + r), self.s(cy + r)],
                       fill=fill, outline=outline, width=self.s(width))

    def marker(self, cx, cy, r, kind="circle", fill=BLUE, outline=BG):
        if kind == "circle":
            self.circle(cx, cy, r, fill=fill, outline=outline)
        elif kind == "square":
            self.rect(cx - r, cy - r, cx + r, cy + r, fill=fill, outline=outline, width=1.2)
        elif kind == "diamond":
            pts = [(self.s(cx), self.s(cy - r * 1.25)), (self.s(cx + r * 1.25), self.s(cy)),
                   (self.s(cx), self.s(cy + r * 1.25)), (self.s(cx - r * 1.25), self.s(cy))]
            self.d.polygon(pts, fill=fill, outline=outline)
        elif kind == "triangle":
            pts = [(self.s(cx), self.s(cy - r * 1.25)), (self.s(cx + r * 1.2), self.s(cy + r)),
                   (self.s(cx - r * 1.2), self.s(cy + r))]
            self.d.polygon(pts, fill=fill, outline=outline)
        elif kind == "cross":
            self.line(cx - r, cy - r, cx + r, cy + r, fill=fill, width=2.5)
            self.line(cx - r, cy + r, cx + r, cy - r, fill=fill, width=2.5)

    def text(self, x, y, txt, size=14, style="regular", fill=INK, anchor="la"):
        f = load_font(size, style)
        self.d.text((self.s(x), self.s(y)), txt, font=f, fill=fill, anchor=anchor)

    def text_w(self, txt, size=14, style="regular") -> float:
        f = load_font(size, style)
        bbox = self.d.textbbox((0, 0), txt, font=f)
        return (bbox[2] - bbox[0]) / SS

    def badge(self, x, y, txt, bg_fill, fg_fill=BG, size=12, pad_x=10, pad_y=4):
        tw = self.text_w(txt, size=size, style="semibold")
        h = size + pad_y * 2
        self.rect(x, y, x + tw + pad_x * 2, y + h, fill=bg_fill, radius=h / 2)
        self.text(x + pad_x, y + h / 2, txt, size=size, style="semibold", fill=fg_fill, anchor="lm")
        return tw + pad_x * 2

    def header(self, title: str, subtitle: str):
        self.text(36, 22, title, size=22, style="bold", fill=INK)
        self.text(36, 54, subtitle, size=13, style="regular", fill=MUTED)
        self.line(36, 78, self.w - 36, 78, fill=GRID, width=1.5)

    def footer(self, note: str):
        self.text(36, self.h - 22, note, size=11, style="italic", fill=MUTED, anchor="lm")

    def save(self, name: str):
        out = OUT_DIR / name
        resized = self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        resized.save(out, format="PNG", optimize=True)
        print(f"Đã tạo {out.name} ({self.w}x{self.h})")


# ==============================================================================
# FIG 01: Tổng quan độ phủ 10 thực nghiệm trong Paper Titans (NeurIPS 2025)
# ==============================================================================
def make_fig01():
    c = Canvas(1560, 820)
    c.header(
        "Hình 1: Bản đồ đối chiếu 10 thực nghiệm của Paper Titans (NeurIPS 2025) với thực nghiệm hiện tại",
        "Đánh giá mức độ bao phủ, trạng thái chạy và chiều kết luận (khớp / ngược paper) tính đến 08/12/2026"
    )

    # KPI cards
    kpis = [
        ("10", "Thực nghiệm trong paper", "Mục 4.2–4.5 & Phụ lục G", "#EFF6FF", BLUE),
        ("6 / 10", "Đã có thực nghiệm mới (07–08/12)", "Bước 1, 2, 3, 3b, 4, 7 (PR #2)", "#ECFDF5", GREEN),
        ("4 / 6", "Khớp một phần hoặc đúng chiều", "Bước 1 (H8), 2 (vs TTT-MLP), 3, 3b (vs SWA)", "#F0FDFA", TEAL),
        ("1 / 10", "Chờ checkpoint Bước 4", "Bước 6 (BABILong) & Bước 5 (S-NIAH 0-shot)", "#FFFBEB", AMBER),
        ("3 / 10", "Ngoài phạm vi hiện tại", "Chuỗi thời gian, DNA, In-Context Recall", "#F1F5F9", SLATE),
    ]
    kx = 36
    kw = (1560 - 72 - 16 * 4) / 5
    for val, lbl, sub, bg_f, acc in kpis:
        c.rect(kx, 94, kx + kw, 174, fill=bg_f, outline=BORDER, width=1, radius=10)
        c.rect(kx, 94, kx + 6, 174, fill=acc, radius=3)
        c.text(kx + 18, 102, val, size=24, style="bold", fill=acc)
        c.text(kx + 18, 134, lbl, size=13, style="semibold", fill=INK)
        c.text(kx + 18, 154, sub, size=11, style="regular", fill=MUTED)
        kx += kw + 16

    # Table
    cols = [
        ("#", 36, 42),
        ("Thực nghiệm trong Paper (NeurIPS PDF)", 78, 330),
        ("Thực nghiệm ở dự án", 408, 250),
        ("Trạng thái", 658, 185),
        ("So với Paper", 843, 185),
        ("Tóm tắt kết quả chính hiện tại", 1028, 496),
    ]
    ty = 194
    c.rect(36, ty, 1524, ty + 38, fill="#0F172A", radius=6)
    for title, x, _ in cols:
        c.text(x + 10, ty + 19, title, size=13, style="semibold", fill="#FFFFFF", anchor="lm")

    rows = [
        ("1", "LM & suy luận thường thức (§4.2, Bảng 1, 6)", "Bước 4 (25M, 15M tok Wiki Vi+En)",
         ("Đang chạy lại", "#FEF3C7", "#92400E"), ("Chưa kết luận", "#FEF3C7", "#92400E"),
         "mal phân kỳ ở lr=1e-3 (ppl 1.920); swa/ttt_mal/tf đạt 100–105. Đang thử lr=3e-4"),
        ("2", "S-NIAH / RULER 2K–128K (§4.3, Bảng 2, 3)", "Bước 3 (tổng hợp), Bước 7 (Qwen+adapter)",
         ("Đã chạy (lệch GT)", "#DBEAFE", "#1E40AF"), ("Khớp B3 / Lỗi B7", "#FEF3C7", "#92400E"),
         "B3: MAL 47,6% (PK 89%, N 70% ở 16K) >> TTT 18,1% (khớp); B7: adapter 0% EM (lỗi thiết kế)"),
        ("3", "Độ sâu bộ nhớ L_M=1..4 (§4.4, Hình 3, 7)", "Bước 2 (dung lượng KV cùng P)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Ngược (độ sâu)", "#FEE2E2", "#991B1B"),
         "Cùng P: L=2 > L=3 > L=4 (ngược H3/7); nhưng Titans L=2 >> TTT-MLP (+25..46đ, khớp)"),
        ("4", "Ablation thành phần (§4.5, Bảng 4)", "Bước 3 (12 biến thể, 1 seed)",
         ("Hoàn thành (1s)", "#DCFCE7", "#166534"), ("Khớp 1 phần", "#DBEAFE", "#1E40AF"),
         "Khớp: bỏ Conv sụp 0%, MAL>LMM, Titans>>TTT. Ngược: bỏ mom/persist/decay > LMM"),
        ("5", "Tốc độ theo L & L_M (§G.3–4, Hình 8, 10)", "Bước 1 (T4) + Bước 2 (CPU)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Khớp H8 / Ngược H10", "#FEE2E2", "#991B1B"),
         "Khớp H8 (sâu hơn → chậm hơn). Ngược H10: titans-pytorch OOM nặng, giảm 1/2 khi 2x L"),
        ("6", "Synthetic MAD (§G.8, Bảng 10)", "Bước 3b (6 tác vụ, 3 seed)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Ngược (vs TTT)", "#FEE2E2", "#991B1B"),
         "Titans >> SWA ở copy/recall (92% vs 25%), nhưng TTT-Linear ≥ Titans ở 4/6 tác vụ"),
        ("7", "BABILong 2K–10M (§G.1, Hình 9)", "Bước 6 (đã có code, ≤16K)",
         ("Chưa chạy", "#F1F5F9", "#475569"), ("Chờ Bước 4", "#F1F5F9", "#475569"),
         "Cần checkpoint Titans pretrain hợp lệ từ Bước 4 (và chạy Bước 5 S-NIAH zero-shot)"),
        ("8", "Dự báo chuỗi thời gian (§G.5, Bảng 7)", "Không thuộc lộ trình",
         ("Ngoài phạm vi", "#F8FAFC", "#64748B"), ("—", "#F8FAFC", "#64748B"),
         "ETT, ECL, Traffic, Weather — ngoài phạm vi so sánh bộ nhớ ngôn ngữ"),
        ("9", "Mô hình hóa chuỗi DNA (§G.6, Bảng 8)", "Không thuộc lộ trình",
         ("Ngoài phạm vi", "#F8FAFC", "#64748B"), ("—", "#F8FAFC", "#64748B"),
         "GenomicsBenchmarks — ngoài phạm vi so sánh bộ nhớ ngôn ngữ"),
        ("10", "In-Context Recall thực (§G.7, Bảng 9)", "Không thuộc lộ trình",
         ("Ngoài phạm vi", "#F8FAFC", "#64748B"), ("—", "#F8FAFC", "#64748B"),
         "SWDE, NQ, DROP, FDA, SQUAD, TQA — đòi hỏi LLM pretrain quy mô lớn"),
    ]

    rh = 54
    y = ty + 42
    for idx, (num, pname, ours, st, cmp_b, note) in enumerate(rows):
        row_bg = "#FFFFFF" if idx % 2 == 0 else "#F8FAFC"
        c.rect(36, y, 1524, y + rh, fill=row_bg, outline="#E2E8F0", width=1)
        c.text(cols[0][1] + 12, y + rh / 2, num, size=13, style="bold", fill=MUTED, anchor="lm")
        c.text(cols[1][1] + 10, y + rh / 2, pname, size=12.5, style="semibold", fill=INK, anchor="lm")
        c.text(cols[2][1] + 10, y + rh / 2, ours, size=12, style="regular", fill=INK, anchor="lm")
        c.badge(cols[3][1] + 10, y + 14, st[0], st[1], st[2], size=11, pad_x=10, pad_y=4)
        c.badge(cols[4][1] + 10, y + 14, cmp_b[0], cmp_b[1], cmp_b[2], size=11, pad_x=10, pad_y=4)
        c.text(cols[5][1] + 10, y + rh / 2, note, size=11.5, style="regular", fill=MUTED, anchor="lm")
        y += rh

    c.footer("Nguồn: Paper Titans (NeurIPS 2025, 5479_Titans_Learning_to_Memori.pdf) & chỉ các thực nghiệm mới nhất trong PR #2 (07–08/12/2026, result/roadmap/).")
    c.save("fig01_overview_10_experiments.png")


# ==============================================================================
# FIG 02: Bước 1 Throughput vs Paper Hình 10 & Hình 8
# ==============================================================================
def make_fig02():
    c = Canvas(1560, 740)
    c.header(
        "Hình 2: Tốc độ huấn luyện theo độ dài chuỗi — Paper (Hình 10) vs Thực nghiệm Bước 1 (T4)",
        "Paper dùng kernel song song tối ưu (tốc độ ổn định theo L); titans-pytorch chạy tuần tự (giảm 1/2 khi L gấp đôi, OOM sớm)"
    )

    # Left panel: Paper Fig 10 (estimated from Figure 10, p.36 NeurIPS PDF)
    lx0, ly0, lx1, ly1 = 96, 140, 725, 555
    c.rect(lx0, ly0, lx1, ly1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((lx0 + lx1) / 2, 108, "A. Paper Titans — Hình 10 (Kernel song song, A100/H100)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((lx0 + lx1) / 2, 127, "Đọc gần đúng từ đồ thị Hình 10 (trang 36 PDF) • Đơn vị: nghìn token/giây", size=11, style="italic", fill=MUTED, anchor="mm")

    paper_lens = ["2K", "4K", "8K", "16K"]
    y_min_p, y_max_p = 20, 55
    for yv in [25, 30, 35, 40, 45, 50]:
        py = ly1 - (yv - y_min_p) / (y_max_p - y_min_p) * (ly1 - ly0)
        c.line(lx0, py, lx1, py, fill=GRID, width=1)
        c.text(lx0 - 10, py, f"{yv}k", size=12, fill=MUTED, anchor="rm")
    for i, lbl in enumerate(paper_lens):
        px = lx0 + 55 + i * (lx1 - lx0 - 110) / 3
        c.line(px, ly0, px, ly1, fill=GRID, width=1, dashed=True)
        c.text(px, ly1 + 16, lbl, size=12, style="semibold", fill=INK, anchor="mt")
    c.text((lx0 + lx1) / 2, ly1 + 42, "Độ dài chuỗi (Sequence Length)", size=12, style="semibold", fill=MUTED, anchor="mt")
    c.text(36, (ly0 + ly1) / 2, "tok/s", size=12, style="semibold", fill=MUTED, anchor="lm")

    paper_series = [
        ("Transformer++", [51.0, 41.5, 34.5, 24.0], VIOLET, "triangle", True),
        ("Mamba2", [42.5, 42.5, 42.5, 42.5], SLATE, "square", True),
        ("Titans (MAL)", [40.8, 40.8, 40.8, 40.5], TEAL, "circle", False),
        ("Titans (MAG)", [39.5, 39.5, 39.5, 39.5], CYAN, "diamond", False),
        ("Titans (LMM)", [36.5, 36.5, 36.2, 36.0], BLUE, "square", False),
        ("Titans (MAC)", [35.0, 35.0, 35.0, 35.0], INDIGO, "triangle", False),
    ]
    for name, vals, col, mk, dsh in paper_series:
        pts = [(lx0 + 55 + i * (lx1 - lx0 - 110) / 3,
                ly1 - (v - y_min_p) / (y_max_p - y_min_p) * (ly1 - ly0)) for i, v in enumerate(vals)]
        c.polyline(pts, fill=col, width=2.8, dashed=dsh)
        for px, py in pts:
            c.marker(px, py, 5, kind=mk, fill=col)

    # Callout on paper panel
    c.rect(lx0 + 230, ly0 + 18, lx1 - 16, ly0 + 94, fill="#ECFDF5", outline=GREEN, width=1.2, radius=8)
    c.text(lx0 + 242, ly0 + 30, "Xu hướng Paper (Hình 10):", size=12, style="bold", fill="#166534")
    c.text(lx0 + 242, ly0 + 50, "Tốc độ Titans gần như phẳng theo L;", size=11.5, fill="#166534")
    c.text(lx0 + 242, ly0 + 68, "MAL nhanh hơn cả Mamba2 & LMM.", size=11.5, fill="#166534")

    # Legend left
    ly_leg = 618
    for idx, (name, _, col, mk, _) in enumerate(paper_series):
        row, col_i = divmod(idx, 3)
        x = lx0 + col_i * 210
        y = ly_leg + row * 28
        c.line(x, y, x + 22, y, fill=col, width=3)
        c.marker(x + 11, y, 4.5, kind=mk, fill=col)
        c.text(x + 30, y, name, size=12, style="semibold", fill=INK, anchor="lm")

    # Right panel: Our Step 1 (log10 tok/s, d128 2 layers, T4)
    rx0, ry0, rx1, ry1 = 860, 140, 1510, 555
    c.rect(rx0, ry0, rx1, ry1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((rx0 + rx1) / 2, 108, "B. Thực nghiệm Bước 1 — T4 (d128, 2 lớp, thang log)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((rx0 + rx1) / 2, 127, "Cố định 16.384 token/batch • Ở d384 (6 lớp), MỌI mô hình Titans đều OOM ở mọi độ dài", size=11, style="italic", fill=RED, anchor="mm")

    our_lens = ["1K", "2K", "4K", "8K", "16K"]
    lmin, lmax = 3.0, 5.8  # 1k to ~630k
    for exp, lbl in [(3, "1k"), (3.5, "3.2k"), (4, "10k"), (4.5, "32k"), (5, "100k"), (5.5, "316k")]:
        py = ry1 - (exp - lmin) / (lmax - lmin) * (ry1 - ry0)
        c.line(rx0, py, rx1, py, fill=GRID, width=1)
        c.text(rx0 - 10, py, lbl, size=11.5, fill=MUTED, anchor="rm")
    for i, lbl in enumerate(our_lens):
        px = rx0 + 50 + i * (rx1 - rx0 - 100) / 4
        c.line(px, ry0, px, ry1, fill=GRID, width=1, dashed=True)
        c.text(px, ry1 + 16, lbl, size=12, style="semibold", fill=INK, anchor="mt")
    c.text((rx0 + rx1) / 2, ry1 + 42, "Độ dài chuỗi (Sequence Length)", size=12, style="semibold", fill=MUTED, anchor="mt")

    our_series = [
        ("SWA", [437154, 437478, 434806, 434194, 429801], SLATE, "square", False),
        ("Transformer", [338974, 259867, 166412, 97182, 52862], VIOLET, "triangle", False),
        ("TTT-Linear", [33161, 16522, 8348, 4170, 2187], ORANGE, "circle", False),
        ("TTT-MLP", [20897, 10548, 5330, 2644, 1361], AMBER, "diamond", True),
        ("Titans L=1 (lmm_d1)", [10663, 5282, 2619, 1305, None], BLUE, "square", False),
        ("Titans L=2 (lmm)", [7119, None, None, None, None], RED, "circle", False),
    ]

    def x_pos(i):
        return rx0 + 50 + i * (rx1 - rx0 - 100) / 4

    def y_pos(val):
        return ry1 - (math.log10(val) - lmin) / (lmax - lmin) * (ry1 - ry0)

    for name, vals, col, mk, dsh in our_series:
        pts = [(x_pos(i), y_pos(v)) for i, v in enumerate(vals) if v is not None]
        if len(pts) > 1:
            c.polyline(pts, fill=col, width=2.8, dashed=dsh)
        for px, py in pts:
            c.marker(px, py, 5, kind=mk, fill=col)

    # Mark OOM points explicitly (placed cleanly below lines to avoid collisions)
    c.marker(x_pos(1), y_pos(2000), 6, kind="cross", fill=RED)
    c.text(x_pos(1) + 12, y_pos(2000), "OOM từ 2K (lmm/mal/mag)", size=10.5, style="bold", fill=RED, anchor="lm")
    c.text(x_pos(0) + 10, y_pos(7119) + 18, "7,1k (11,3 GB)", size=10.5, style="semibold", fill=RED, anchor="lm")

    c.marker(x_pos(4), y_pos(1050), 6, kind="cross", fill=BLUE)
    c.text(x_pos(4) - 12, y_pos(1050), "OOM 16K", size=10.5, style="bold", fill=BLUE, anchor="rm")

    # Peak VRAM annotation for lmm_d1
    c.rect(rx0 + 250, ry0 + 182, rx1 - 14, ry0 + 260, fill="#FEF2F2", outline=RED, width=1.2, radius=8)
    c.text(rx0 + 262, ry0 + 195, "Ngược Hình 10 & tốn VRAM theo L:", size=11.5, style="bold", fill="#991B1B")
    c.text(rx0 + 262, ry0 + 216, "• Tốc độ giảm đúng 1/2 mỗi khi L gấp đôi", size=11, fill="#991B1B")
    c.text(rx0 + 262, ry0 + 235, "• VRAM đỉnh lmm_d1: 1,8→2,9→5,0→9,2 GB", size=11, fill="#991B1B")

    # Legend right
    for idx, (name, _, col, mk, _) in enumerate(our_series):
        row, col_i = divmod(idx, 3)
        x = rx0 + col_i * 218
        y = ly_leg + row * 28
        c.line(x, y, x + 22, y, fill=col, width=3)
        c.marker(x + 11, y, 4.5, kind=mk, fill=col)
        c.text(x + 30, y, name, size=12, style="semibold", fill=INK, anchor="lm")

    c.footer("Nguồn: Paper Hình 10 (trang 36) & result/roadmap/b1/throughput_d128.json, throughput_d384.json (clip_calls.soft = 0).")
    c.save("fig02_b1_throughput_vs_paper.png")


# ==============================================================================
# FIG 03: Bước 2 Dung lượng theo độ sâu (vs Paper Hình 3/7 & Hình 8)
# ==============================================================================
def make_fig03():
    c = Canvas(1560, 740)
    c.header(
        "Hình 3: Ảnh hưởng độ sâu bộ nhớ L_M (Bước 2) — Đối chiếu Paper Hình 3/7 và Hình 8",
        "Cùng ngân sách tham số P = 32.768: Titans 2 lớp thắng TTT-MLP (khớp cơ chế), nhưng tăng sâu L=2→4 lại giảm dung lượng (ngược Hình 3/7)"
    )

    Ns = [32, 64, 128, 256, 512, 1024]

    # Panel A: E=1 (1 lượt ghi)
    ax0, ay0, ax1, ay1 = 88, 145, 555, 535
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Dung lượng ghi 1 lượt (E = 1, P = 32.768)", size=14, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 130, "Tỉ lệ đọc đúng (%), TB 3 seed • D = 64", size=11, style="italic", fill=MUTED, anchor="mm")

    # Panel B: E=4 (4 lượt ghi)
    bx0, by0, bx1, by1 = 625, 145, 1092, 535
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Dung lượng ghi 4 lượt (E = 4, P = 32.768)", size=14, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 130, "Tỉ lệ đọc đúng (%), TB 3 seed • D = 64", size=11, style="italic", fill=MUTED, anchor="mm")

    e1_data = [
        ("Titans L=2", [90.6, 76.6, 52.1, 26.3, 16.8, 13.2], BLUE, "circle", False),
        ("Titans L=3", [57.3, 28.6, 23.4, 5.9, 3.6, 2.6], CYAN, "square", False),
        ("Titans L=4", [35.4, 21.4, 14.3, 5.6, 2.2, 0.7], INDIGO, "triangle", False),
        ("TTT-MLP", [44.8, 28.1, 34.4, 26.4, 18.2, 13.3], ORANGE, "diamond", True),
    ]
    e4_data = [
        ("Titans L=2", [100.0, 100.0, 98.7, 99.0, 94.7, 63.6], BLUE, "circle", False),
        ("Titans L=3", [97.9, 96.9, 99.5, 93.0, 71.9, 35.7], CYAN, "square", False),
        ("Titans L=4", [100.0, 96.4, 85.7, 58.3, 30.1, 13.2], INDIGO, "triangle", False),
        ("TTT-MLP", [96.9, 99.5, 95.6, 88.7, 80.3, 59.2], ORANGE, "diamond", True),
    ]

    for (x0, y0, x1, y1), series in [((ax0, ay0, ax1, ay1), e1_data), ((bx0, by0, bx1, by1), e4_data)]:
        for yv in [0, 25, 50, 75, 100]:
            py = y1 - (yv / 100) * (y1 - y0)
            c.line(x0, py, x1, py, fill=GRID, width=1)
            c.text(x0 - 8, py, f"{yv}%", size=11, fill=MUTED, anchor="rm")
        for i, n in enumerate(Ns):
            px = x0 + 34 + i * (x1 - x0 - 68) / 5
            c.line(px, y0, px, y1, fill=GRID, width=1, dashed=True)
            c.text(px, y1 + 14, str(n), size=11.5, style="semibold", fill=INK, anchor="mt")
        c.text((x0 + x1) / 2, y1 + 38, "Số cặp khóa–giá trị N", size=11.5, style="semibold", fill=MUTED, anchor="mt")
        for name, vals, col, mk, dsh in series:
            pts = [(x0 + 34 + i * (x1 - x0 - 68) / 5, y1 - (v / 100) * (y1 - y0)) for i, v in enumerate(vals)]
            c.polyline(pts, fill=col, width=2.8, dashed=dsh)
            for px, py in pts:
                c.marker(px, py, 4.5, kind=mk, fill=col)

    # Key value annotations
    c.text(ax0 + 44, ay1 - 0.906 * (ay1 - ay0) - 10, "91%", size=11, style="bold", fill=BLUE)
    c.text(ax0 + 46, ay1 - 0.448 * (ay1 - ay0) - 8, "45%", size=11, style="bold", fill=ORANGE)
    c.text(bx0 + 34 + 4 * (bx1 - bx0 - 68) / 5 - 4, by1 - 0.947 * (by1 - by0) - 14, "95%", size=11, style="bold", fill=BLUE, anchor="mb")
    c.text(bx0 + 34 + 4 * (bx1 - bx0 - 68) / 5 + 10, by1 - 0.803 * (by1 - by0) - 14, "80%", size=11, style="bold", fill=ORANGE)
    c.text(bx0 + 34 + 4 * (bx1 - bx0 - 68) / 5 - 12, by1 - 0.301 * (by1 - by0) + 10, "30% (L=4)", size=10.5, style="bold", fill=INDIGO, anchor="rt")

    # Callout boxes under A & B
    c.rect(ax0, 592, bx1, 690, fill="#F8FAFC", outline=BORDER, width=1.2, radius=8)
    # Legend inside top of callout
    for idx, (name, _, col, mk, dsh) in enumerate(e1_data):
        lx = ax0 + 22 + idx * 185
        ly = 612
        c.line(lx, ly, lx + 24, ly, fill=col, width=3, dashed=dsh)
        c.marker(lx + 12, ly, 4.5, kind=mk, fill=col)
        c.text(lx + 32, ly, name, size=12, style="semibold", fill=INK, anchor="lm")
    c.text(ax0 + 22, 638, "• KHỚP cơ chế (vs TTT-MLP): cùng kiến trúc 2 lớp & cùng P, Titans thắng TTT-MLP (+46đ ở E=1, N=32; +15đ ở E=4, N=512).", size=11.5, style="semibold", fill="#166534")
    c.text(ax0 + 22, 660, "• NGƯỢC Hình 3/7 (độ sâu): paper tăng L_M=1→4 (không giữ cố định P) giảm perplexity; khi giữ cố định P, L=2 > L=3 > L=4.", size=11.5, style="semibold", fill="#991B1B")

    # Panel C: Write time per token (CPU) vs Paper Fig 8
    cx0, cy0, cx1, cy1 = 1155, 145, 1524, 535
    c.rect(cx0, cy0, cx1, cy1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((cx0 + cx1) / 2, 110, "C. Thời gian ghi / token (CPU)", size=14, style="bold", fill=INK, anchor="mm")
    c.text((cx0 + cx1) / 2, 130, "Đối chiếu chiều Hình 8 (sâu → chậm hơn)", size=11, style="italic", fill=MUTED, anchor="mm")

    times = [
        ("TTT-Linear\n(P=4K)", 0.084, ORANGE),
        ("TTT-MLP\n(P=32K)", 0.138, AMBER),
        ("Titans L=1\n(P=4K)", 0.840, CYAN),
        ("Titans L=2\n(P=32K)", 1.154, BLUE),
        ("Titans L=3\n(P=32K)", 1.701, INDIGO),
        ("Titans L=4\n(P=32K)", 1.664, "#312E81"),
    ]
    max_t = 2.0
    for yv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        py = cy1 - (yv / max_t) * (cy1 - cy0)
        c.line(cx0, py, cx1, py, fill=GRID, width=1)
        c.text(cx0 - 6, py, f"{yv:.1f}", size=10.5, fill=MUTED, anchor="rm")
    bw = 36
    gap = (cx1 - cx0 - 30 - bw * len(times)) / (len(times) - 1)
    for i, (lbl, val, col) in enumerate(times):
        bx = cx0 + 15 + i * (bw + gap)
        bh = (val / max_t) * (cy1 - cy0)
        c.rect(bx, cy1 - bh, bx + bw, cy1, fill=col, radius=4)
        c.text(bx + bw / 2, cy1 - bh - 6, f"{val:.2f}", size=10.5, style="bold", fill=col, anchor="mb")
        lines = lbl.split("\n")
        c.text(bx + bw / 2, cy1 + 10, lines[0], size=9.5, style="semibold", fill=INK, anchor="mt")
        c.text(bx + bw / 2, cy1 + 24, lines[1], size=9, fill=MUTED, anchor="mt")

    c.rect(cx0, 592, cx1, 690, fill="#EFF6FF", outline=BLUE, width=1.2, radius=8)
    c.text(cx0 + 14, 606, "Paper Hình 8 (tham khảo):", size=11.5, style="bold", fill="#1E40AF")
    c.text(cx0 + 14, 626, "L=1 (~43k) > L=2 (~40k) >", size=11, fill="#1E3A8A")
    c.text(cx0 + 14, 644, "L=3 (~38k) > L=4 (~30k tok/s).", size=11, fill="#1E3A8A")
    c.text(cx0 + 14, 664, "Titans chậm hơn TTT 7–12x (CPU).", size=10.5, style="italic", fill=MUTED)

    c.footer("Nguồn: Paper Hình 3/7 (trang 9, 34), Hình 8 (trang 36) & result/roadmap/b2/run_full.log (capacity_depth.json).")
    c.save("fig03_b2_depth_capacity_vs_paper.png")


# ==============================================================================
# FIG 04: Bước 3 Ablation vs Paper Bảng 4 (Diverging Delta Chart)
# ==============================================================================
def make_fig04():
    c = Canvas(1560, 820)
    c.header(
        "Hình 4: Ablation các thành phần Titans — Paper Bảng 4 vs Thực nghiệm Bước 3 (12 biến thể)",
        "So sánh độ chênh lệch (Δ điểm %) so với mô hình gốc LMM • Xanh: khớp chiều paper | Đỏ/Cam: ngược chiều paper"
    )

    # Order of variants (matching Table 4 + baselines)
    items = [
        ("+Attn (MAC)", +5.27, -27.3, "97,95%", "15,8%", False),
        ("+Attn (MAL)", +4.23, +4.6, "96,91%", "47,6%", True),
        ("+Attn (MAG)", +4.02, -11.5, "96,70%", "31,5%", False),
        ("w/o Persistent Mem", -0.19, +10.4, "92,49%", "53,4%", False),
        ("w/o Convolution", -2.40, -43.0, "90,28%", "0,0%", True),
        ("w/o Momentum", -5.56, +11.8, "87,12%", "54,8%", False),
        ("w/o Weight Decay", -7.08, +5.1, "85,60%", "48,1%", False),
        ("Linear Memory (L=1)", -7.34, +2.9, "85,34%", "45,9%", False),
        ("TTT-Linear (đối chứng)", None, -24.9, "—", "18,1%", True),
        ("TTT-MAL (đối chứng)", None, -40.7, "—", "2,3%", True),
        ("SWA window 64 (đối chứng)", None, -43.0, "—", "0,0%", True),
    ]

    # Panel headers
    px0, px1 = 270, 815     # Paper delta axis: [-10, +8]
    ox0, ox1 = 875, 1510    # Ours delta axis: [-50, +20]
    y_top, y_bot = 158, 708
    rh = (y_bot - y_top) / len(items)

    c.rect(px0, y_top, px1, y_bot, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.rect(ox0, y_top, ox1, y_bot, fill=PANEL_BG, outline=BORDER, width=1.2)

    c.text((px0 + px1) / 2, 108, "A. Paper Bảng 4 — Long Context (BABILong)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((px0 + px1) / 2, 130, "Gốc LMM = 92,68% • Mọi hybrid đều (+), mọi bỏ thành phần đều (−)", size=11.5, style="italic", fill=MUTED, anchor="mm")

    c.text((ox0 + ox1) / 2, 108, "B. Thực nghiệm Bước 3 — S-NIAH tổng hợp (1K–16K, 1 seed)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ox0 + ox1) / 2, 130, "Gốc LMM = 43,0% (OOD 8K–16K: 32,4%) • d128, 2 lớp, 1.500 bước", size=11.5, style="italic", fill=MUTED, anchor="mm")

    # Zero lines & grid
    def p_x(v):
        return px0 + (v - (-10.0)) / (8.0 - (-10.0)) * (px1 - px0)

    def o_x(v):
        return ox0 + (v - (-50.0)) / (20.0 - (-50.0)) * (ox1 - ox0)

    for v in [-8, -6, -4, -2, 0, 2, 4, 6]:
        xx = p_x(v)
        c.line(xx, y_top, xx, y_bot, fill=INK if v == 0 else GRID, width=1.8 if v == 0 else 1)
        c.text(xx, y_bot + 14, f"{v:+d}%" if v != 0 else "0 (LMM)", size=10.5, style="semibold" if v == 0 else "regular", fill=INK if v == 0 else MUTED, anchor="mt")

    for v in [-40, -30, -20, -10, 0, 10]:
        xx = o_x(v)
        c.line(xx, y_top, xx, y_bot, fill=INK if v == 0 else GRID, width=1.8 if v == 0 else 1)
        c.text(xx, y_bot + 14, f"{v:+d}%" if v != 0 else "0 (LMM)", size=10.5, style="semibold" if v == 0 else "regular", fill=INK if v == 0 else MUTED, anchor="mt")

    for i, (lbl, pd, od, pabs, oabs, matches) in enumerate(items):
        cy = y_top + i * rh + rh / 2
        if i > 0:
            c.line(36, y_top + i * rh, 1510, y_top + i * rh, fill="#EDF2F7", width=1)
        is_ctrl = pd is None
        c.text(px0 - 12, cy, lbl, size=12, style="italic" if is_ctrl else "semibold", fill=MUTED if is_ctrl else INK, anchor="rm")

        # Paper bar
        if pd is not None:
            bx0, bx1 = (p_x(0), p_x(pd)) if pd >= 0 else (p_x(pd), p_x(0))
            col = TEAL if pd >= 0 else BLUE
            c.rect(bx0, cy - 13, bx1, cy + 13, fill=col, radius=4)
            if pd >= 0:
                c.text(bx1 + 6, cy, f"{pd:+.2f} ({pabs})", size=10.5, style="semibold", fill=col, anchor="lm")
            else:
                c.text(bx0 - 6, cy, f"{pd:+.2f} ({pabs})", size=10.5, style="semibold", fill=col, anchor="rm")
        else:
            c.text((px0 + p_x(0)) / 2, cy, "(không có trong Bảng 4)", size=10.5, style="italic", fill=SUBTLE, anchor="mm")

        # Our bar
        bx0, bx1 = (o_x(0), o_x(od)) if od >= 0 else (o_x(od), o_x(0))
        if is_ctrl:
            col = SLATE if "SWA" in lbl else ORANGE
        else:
            col = GREEN if matches else RED
        c.rect(bx0, cy - 13, bx1, cy + 13, fill=col, radius=4)
        if od >= 0:
            c.text(bx1 + 6, cy, f"{od:+.1f} ({oabs})", size=10.5, style="bold", fill=col, anchor="lm")
        else:
            # Place label inside or right of 0 if bar reaches far left
            if bx0 - ox0 > 115:
                c.text(bx0 - 6, cy, f"{od:+.1f} ({oabs})", size=10.5, style="bold", fill=col, anchor="rm")
            else:
                c.text(bx0 + 8, cy, f"{od:+.1f} ({oabs})", size=10.5, style="bold", fill="#FFFFFF", anchor="lm")

    # Legend & caveat box at bottom
    c.rect(36, 742, 1524, 786, fill="#F8FAFC", outline=BORDER, width=1, radius=8)
    leg_items = [
        (GREEN, "Khớp chiều paper (MAL > LMM; bỏ Conv sụp 0%)"),
        (RED, "Ngược chiều paper (bỏ Mom/Persist/Decay/Linear > LMM; MAG/MAC < LMM*)"),
        (ORANGE, "Đối chứng TTT (thua xa Titans)"),
        (SLATE, "Đối chứng SWA (0%)"),
    ]
    lx = 52
    for col, txt in leg_items:
        c.rect(lx, 757, lx + 14, 771, fill=col, radius=3)
        c.text(lx + 20, 764, txt, size=11.5, style="semibold", fill=INK, anchor="lm")
        lx += c.text_w(txt, size=11.5, style="semibold") + 42

    c.footer("*Lưu ý: MACLM (titans-pytorch) không có lớp Conv, trong khi bỏ Conv làm sụp hoàn toàn trên S-NIAH tổng hợp. Bước 3 mới chạy 1 seed (cần thêm seed để chốt).")
    c.save("fig04_b3_ablation_vs_paper.png")


# ==============================================================================
# FIG 05: S-NIAH theo độ dài 1K–16K — Paper Bảng 2 vs Bước 3 mới (PK & N)
# ==============================================================================
def make_fig05():
    c = Canvas(1560, 740)
    c.header(
        "Hình 5: Truy xuất S-NIAH theo độ dài 1K–16K — Paper (Bảng 2) vs Bước 3 mới (08/12)",
        "Trên S-NIAH tổng hợp (train ≤4K, test tới 16K, cắt norm cứng), Titans MAL & LMM vượt xa TTT-Linear và SWA — khớp xu hướng Bảng 2"
    )

    panels = [
        (76, 150, 515, 530, "A. Paper Bảng 2 (RULER, zero-shot)", "S-NIAH-N (văn bản thật, số) • 2K–16K", ["2K", "4K", "8K", "16K"],
         [
             ("Titans (MAC)", [99.6, 98.2, 97.6, 97.4], INDIGO, "triangle", False),
             ("Titans (MAL)", [99.8, 98.1, 96.8, 96.4], TEAL, "circle", False),
             ("Titans (LMM)", [100.0, 99.8, 93.4, 80.2], BLUE, "square", False),
             ("TTT", [60.2, 36.6, 10.2, 4.4], ORANGE, "diamond", True),
             ("Mamba2", [98.4, 55.8, 14.2, 0.0], SLATE, "square", True),
         ], None),
        (580, 150, 1019, 530, "B. Bước 3 — S-NIAH-PK (passkey, 08/12)", "Train ≤4K, 8K–16K là ngoài độ dài train", ["1K", "2K", "4K", "8K", "16K"],
         [
             ("Titans (MAL)", [100.0, 100.0, 99.0, 96.0, 89.0], TEAL, "circle", False),
             ("Titans (LMM)", [96.0, 96.0, 94.0, 83.0, 60.0], BLUE, "square", False),
             ("Titans (MAG)", [93.0, 89.0, 88.0, 85.5, 61.0], CYAN, "diamond", False),
             ("Titans (MAC*)", [83.5, 76.5, 59.5, 3.0, 0.0], INDIGO, "triangle", True),
             ("TTT-Linear", [75.5, 75.5, 65.5, 52.0, 41.0], ORANGE, "diamond", True),
             ("SWA (win 64)", [0.0, 0.0, 0.0, 0.0, 0.0], SLATE, "square", True),
         ], 2),
        (1084, 150, 1524, 530, "C. Bước 3 — S-NIAH-N (số trong nhiễu, 08/12)", "Train ≤4K, 8K–16K là ngoài độ dài train", ["1K", "2K", "4K", "8K", "16K"],
         [
             ("Titans (MAL)", [94.5, 95.5, 90.5, 86.5, 70.0], TEAL, "circle", False),
             ("Titans (LMM)", [71.0, 73.0, 68.5, 55.0, 39.0], BLUE, "square", False),
             ("Titans (MAG)", [60.0, 56.0, 53.0, 33.0, 6.5], CYAN, "diamond", False),
             ("Titans (MAC*)", [45.5, 34.5, 11.5, 0.5, 0.0], INDIGO, "triangle", True),
             ("TTT-Linear", [21.0, 19.5, 11.5, 0.5, 0.0], ORANGE, "diamond", True),
             ("SWA (win 64)", [0.0, 0.0, 0.0, 0.0, 0.0], SLATE, "square", True),
         ], 2),
    ]

    for x0, y0, x1, y1, title, sub, xlabs, series, ood_idx in panels:
        c.rect(x0, y0, x1, y1, fill=PANEL_BG, outline=BORDER, width=1.2)
        c.text((x0 + x1) / 2, 110, title, size=14, style="bold", fill=INK, anchor="mm")
        c.text((x0 + x1) / 2, 130, sub, size=11, style="italic", fill=MUTED, anchor="mm")

        # OOD shading for panels B & C
        if ood_idx is not None:
            sx = x0 + 30 + (ood_idx + 0.5) * (x1 - x0 - 60) / (len(xlabs) - 1)
            c.rect(sx, y0 + 1, x1 - 1, y1 - 1, fill="#FFF7ED")
            c.line(sx, y0, sx, y1, fill=AMBER, width=1.5, dashed=True)
            c.text((sx + x1) / 2, y0 + 14, "OOD (>4K)", size=10.5, style="bold", fill="#B45309", anchor="mm")

        for yv in [0, 25, 50, 75, 100]:
            py = y1 - (yv / 100) * (y1 - y0)
            c.line(x0, py, x1, py, fill=GRID, width=1)
            c.text(x0 - 8, py, f"{yv}%", size=10.5, fill=MUTED, anchor="rm")
        for i, lbl in enumerate(xlabs):
            px = x0 + 30 + i * (x1 - x0 - 60) / (len(xlabs) - 1)
            c.line(px, y0, px, y1, fill=GRID, width=1, dashed=True)
            c.text(px, y1 + 14, lbl, size=11.5, style="semibold", fill=INK, anchor="mt")

        for name, vals, col, mk, dsh in series:
            pts = [(x0 + 30 + i * (x1 - x0 - 60) / (len(xlabs) - 1), y1 - (v / 100) * (y1 - y0)) for i, v in enumerate(vals)]
            c.polyline(pts, fill=col, width=2.8, dashed=dsh)
            for px, py in pts:
                c.marker(px, py, 4.5, kind=mk, fill=col)

        # Panel legend below x-axis
        for idx, (name, vals, col, mk, dsh) in enumerate(series):
            col_i = idx % 2
            row_i = idx // 2
            lx = x0 + col_i * 222
            ly = 588 + row_i * 26
            c.line(lx, ly, lx + 20, ly, fill=col, width=2.8, dashed=dsh)
            c.marker(lx + 10, ly, 4, kind=mk, fill=col)
            c.text(lx + 26, ly, name, size=11, style="semibold", fill=INK, anchor="lm")

    # End labels
    c.text(508, 530 - 0.974 * 380 - 12, "97%", size=10.5, style="bold", fill=INDIGO, anchor="rm")
    c.text(508, 530 - 0.802 * 380 + 12, "80%", size=10.5, style="bold", fill=BLUE, anchor="rm")
    c.text(508, 530 - 0.044 * 380 - 12, "4,4%", size=10.5, style="bold", fill=ORANGE, anchor="rm")

    c.text(1012, 530 - 0.89 * 380 - 10, "89%", size=10.5, style="bold", fill=TEAL, anchor="rm")
    c.text(1012, 530 - 0.60 * 380 + 14, "60%", size=10.5, style="bold", fill=BLUE, anchor="rm")
    c.text(1012, 530 - 0.41 * 380 - 10, "41%", size=10.5, style="bold", fill=ORANGE, anchor="rm")

    c.text(1516, 530 - 0.70 * 380 - 10, "70%", size=10.5, style="bold", fill=TEAL, anchor="rm")
    c.text(1516, 530 - 0.39 * 380 - 10, "39%", size=10.5, style="bold", fill=BLUE, anchor="rm")
    c.text(1516, 530 - 0.00 * 380 - 12, "0%", size=10.5, style="bold", fill=ORANGE, anchor="rm")

    c.footer("Nguồn: Paper Bảng 2 (trang 8) & thực nghiệm Bước 3 ngày 08/12/2026 (result/roadmap/b3/b3-ablation-k*.log; *MACLM không có lớp Conv).")
    c.save("fig05_sniah_extrapolation_vs_paper.png")


# ==============================================================================
# FIG 06: Bước 3b MAD vs Paper Bảng 10
# ==============================================================================
def make_fig06():
    c = Canvas(1560, 740)
    c.header(
        "Hình 6: Benchmark tổng hợp MAD — Paper Bảng 10 vs Thực nghiệm Bước 3b (3 seed)",
        "Titans vượt SWA rõ rệt ở Selective Copy & Recall, nhưng TTT-Linear bằng hoặc hơn Titans ở 4/6 tác vụ (không khớp vị trí dẫn đầu của Bảng 10)"
    )

    # Panel A: Paper Table 10 (5 columns)
    ax0, ay0, ax1, ay1 = 80, 155, 670, 540
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 112, "A. Paper Bảng 10 — MAD Benchmark (%)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 133, "Titans dẫn đầu hầu hết các tác vụ (kể cả Transformer)", size=11.5, style="italic", fill=MUTED, anchor="mm")

    p_tasks = ["Compression", "(Noisy) ICR", "Fuzzy ICR", "Selective\nCopy", "Memoriz."]
    p_models = [
        ("Titans", [49.6, 100.0, 49.7, 99.4, 83.5], BLUE),
        ("Transformers", [49.4, 100.0, 48.2, 95.9, 83.8], VIOLET),
        ("Gated DeltaNet", [44.8, 100.0, 32.5, 96.2, 81.7], TEAL),
    ]

    for yv in [0, 25, 50, 75, 100]:
        py = ay1 - (yv / 100) * (ay1 - ay0)
        c.line(ax0, py, ax1, py, fill=GRID, width=1)
        c.text(ax0 - 8, py, f"{yv}%", size=11, fill=MUTED, anchor="rm")

    gw = (ax1 - ax0 - 24) / len(p_tasks)
    bw = 24
    for ti, tname in enumerate(p_tasks):
        gx = ax0 + 12 + ti * gw
        start_x = gx + (gw - bw * 3 - 8) / 2
        for mi, (mname, vals, col) in enumerate(p_models):
            v = vals[ti]
            bx = start_x + mi * (bw + 4)
            bh = (v / 100) * (ay1 - ay0)
            c.rect(bx, ay1 - bh, bx + bw, ay1, fill=col, radius=3)
            c.text(bx + bw / 2, ay1 - bh - 5, f"{v:.0f}" if v >= 99.5 else f"{v:.1f}", size=9.5, style="bold", fill=col, anchor="mb")
        lines = tname.split("\n")
        for li, line in enumerate(lines):
            c.text(gx + gw / 2, ay1 + 12 + li * 14, line, size=11, style="semibold", fill=INK, anchor="mt")

    # Panel B: Our Step 3b (6 tasks, 4 models)
    bx0, by0, bx1, by1 = 740, 155, 1524, 540
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 112, "B. Thực nghiệm Bước 3b — MAD tự cài (d128, 2 lớp, 3.000 bước, 3 seed)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 133, "Chỉ so thứ hạng (bộ sinh dữ liệu tự cài) • Transformer chưa hội tụ ở ICR/Noisy", size=11.5, style="italic", fill=MUTED, anchor="mm")

    o_tasks = ["Compression", "In-Context\nRecall", "Noisy\nRecall", "Fuzzy\nRecall", "Selective\nCopy", "Memoriz."]
    o_models = [
        ("Titans (LMM)", [22.5, 97.4, 97.9, 96.4, 92.2, 100.0], BLUE),
        ("TTT-Linear", [30.6, 100.0, 100.0, 86.2, 99.3, 100.0], ORANGE),
        ("Transformer*", [32.6, 67.2, 32.4, 99.7, 93.2, 100.0], VIOLET),
        ("SWA (win 32)", [32.6, 97.2, 71.8, 86.8, 24.6, 100.0], SLATE),
    ]

    for yv in [0, 25, 50, 75, 100]:
        py = by1 - (yv / 100) * (by1 - by0)
        c.line(bx0, py, bx1, py, fill=GRID, width=1)
        c.text(bx0 - 8, py, f"{yv}%", size=11, fill=MUTED, anchor="rm")

    gw2 = (bx1 - bx0 - 20) / len(o_tasks)
    bw2 = 22
    for ti, tname in enumerate(o_tasks):
        gx = bx0 + 10 + ti * gw2
        start_x = gx + (gw2 - bw2 * 4 - 9) / 2
        for mi, (mname, vals, col) in enumerate(o_models):
            v = vals[ti]
            bx = start_x + mi * (bw2 + 3)
            bh = (v / 100) * (by1 - by0)
            c.rect(bx, by1 - bh, bx + bw2, by1, fill=col, radius=3)
            v_lbl = "100" if v >= 99.95 else f"{v:.1f}"
            c.text(bx + bw2 / 2, ay1 - bh - 5, v_lbl, size=8.5, style="bold", fill=col, anchor="mb")
        lines = tname.split("\n")
        for li, line in enumerate(lines):
            c.text(gx + gw2 / 2, by1 + 12 + li * 14, line, size=11, style="semibold", fill=INK, anchor="mt")

    # Legends & summary box
    c.rect(80, 592, 1524, 692, fill="#F8FAFC", outline=BORDER, width=1.2, radius=8)
    lx = 100
    for name, _, col in p_models:
        c.rect(lx, 608, lx + 14, 622, fill=col, radius=3)
        c.text(lx + 20, 615, f"Paper: {name}", size=11.5, style="semibold", fill=INK, anchor="lm")
        lx += 195
    lx = 760
    for name, _, col in o_models:
        c.rect(lx, 608, lx + 14, 622, fill=col, radius=3)
        c.text(lx + 20, 615, name, size=11.5, style="semibold", fill=INK, anchor="lm")
        lx += 185

    c.text(100, 642, "• Khớp 1 phần: Titans vượt SWA rõ rệt ở Selective Copy (92,2% vs 24,6%) và Noisy Recall (97,9% vs 71,8%).", size=11.5, style="semibold", fill="#166534")
    c.text(100, 664, "• Ngược Bảng 10: TTT-Linear ≥ Titans ở 4/6 tác vụ (100% ICR/Noisy, 99,3% Copy); Titans kém nhất ở Compression (22,5%). *Transformer chưa train đủ.", size=11.5, style="semibold", fill="#991B1B")

    c.footer("Nguồn: Paper Bảng 10 (trang 38) & result/roadmap/b3b/mad.json, b3b-mad.log (clip_calls.soft = 0, hard = 2.714.400).")
    c.save("fig06_b3b_mad_vs_paper.png")


# ==============================================================================
# FIG 07: Bước 4 Pretrain LM (15M token) vs Paper Bảng 1
# ==============================================================================
def make_fig07():
    c = Canvas(1560, 740)
    c.header(
        "Hình 7: Pretrain mô hình ngôn ngữ (Bước 4, 15M token) vs Paper Bảng 1 (760M / 30B)",
        "SWA, TTT-MAL và Transformer hội tụ mượt về val ppl 100–105; Titans MAL phân kỳ tại bước 60 ở lr=1e-3 (đang chạy lại với lr=3e-4)"
    )

    b4 = {
        "swa": {
            "train": [(0, 9.864), (20, 7.666), (40, 7.703), (60, 6.559), (80, 6.292), (100, 5.811), (120, 5.946), (140, 5.778), (160, 5.861), (180, 5.609), (200, 5.739), (220, 5.684), (240, 5.643), (260, 5.57), (280, 5.06), (300, 5.423), (320, 5.231), (340, 5.24), (360, 5.243), (380, 5.048), (400, 5.327), (420, 4.872), (440, 4.902), (460, 4.914), (480, 5.248), (500, 5.006), (520, 4.989), (540, 4.704), (560, 4.9), (580, 4.744), (600, 4.546), (620, 4.849), (640, 4.994), (660, 4.919), (680, 4.542), (700, 4.656), (720, 4.882), (740, 4.533), (760, 4.868), (780, 4.212), (800, 4.631), (820, 4.714), (840, 4.452), (860, 4.491), (880, 4.55), (900, 4.549)],
            "val_ppl": 100.09, "col": SLATE, "label": "SWA (22,9M) — Val PPL 100,1 (15p)"
        },
        "ttt_mal": {
            "train": [(0, 9.845), (20, 7.672), (40, 7.65), (60, 6.658), (80, 6.378), (100, 5.87), (120, 6.017), (140, 5.816), (160, 5.923), (180, 5.658), (200, 5.807), (220, 5.76), (240, 5.723), (260, 5.636), (280, 5.107), (300, 5.481), (320, 5.294), (340, 5.304), (360, 5.3), (380, 5.106), (400, 5.382), (420, 4.909), (440, 4.949), (460, 4.962), (480, 5.308), (500, 5.046), (520, 5.04), (540, 4.744), (560, 4.938), (580, 4.788), (600, 4.584), (620, 4.867), (640, 5.02), (660, 4.967), (680, 4.55), (700, 4.696), (720, 4.911), (740, 4.574), (760, 4.91), (780, 4.226), (800, 4.655), (820, 4.755), (840, 4.464), (860, 4.511), (880, 4.578), (900, 4.589)],
            "val_ppl": 102.53, "col": ORANGE, "label": "TTT-MAL (26,6M) — Val PPL 102,5 (5,9h)"
        },
        "transformer": {
            "train": [(0, 9.864), (20, 7.664), (40, 7.743), (60, 6.629), (80, 6.35), (100, 5.85), (120, 5.977), (140, 5.82), (160, 5.91), (180, 5.664), (200, 5.803), (220, 5.728), (240, 5.69), (260, 5.627), (280, 5.137), (300, 5.474), (320, 5.29), (340, 5.307), (360, 5.299), (380, 5.115), (400, 5.39), (420, 4.916), (440, 4.972), (460, 4.977), (480, 5.301), (500, 5.059), (520, 5.028), (540, 4.756), (560, 4.95), (580, 4.806), (600, 4.604), (620, 4.905), (640, 5.045), (660, 4.972), (680, 4.599), (700, 4.715), (720, 4.932), (740, 4.588), (760, 4.913), (780, 4.266), (800, 4.685), (820, 4.765), (840, 4.499), (860, 4.538), (880, 4.603), (900, 4.605)],
            "val_ppl": 105.21, "col": VIOLET, "label": "Transformer (22,9M) — Val PPL 105,2 (14p)"
        },
        "mal": {
            "train": [(0, 9.824), (20, 8.118), (40, 7.993), (60, 10.315), (80, 9.158), (100, 7.45), (120, 7.523), (140, 7.765), (160, 7.734), (180, 7.71), (200, 7.807), (220, 7.916), (240, 7.999), (260, 7.783), (280, 7.357), (300, 7.636), (320, 7.768), (340, 7.641), (360, 7.714), (380, 7.631), (400, 7.776), (420, 7.457), (440, 7.673), (460, 7.633), (480, 7.911), (500, 7.818), (520, 7.644), (540, 7.593), (560, 7.737), (580, 7.499), (600, 7.583), (620, 7.659), (640, 7.808), (660, 7.781), (680, 7.61), (700, 7.532), (720, 7.677), (740, 7.542), (760, 7.678), (780, 7.335), (800, 7.644), (820, 7.572), (840, 7.315), (860, 7.511), (880, 7.439), (900, 7.737)],
            "val_ppl": 1920.07, "col": RED, "label": "Titans MAL (27,9M) — PHÂN KỲ, PPL 1.920 (9,6h)"
        },
    }

    # Panel A: Training Loss Curve
    ax0, ay0, ax1, ay1 = 84, 150, 930, 540
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Đường cong Train Loss — Bước 4 (d384, 6 lớp, 15M token, lr=1e-3)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 131, "Wikipedia tiếng Việt + 20% FineWeb-Edu, BPE 16K • mem_batch=64 (lệch paper 16)", size=11.5, style="italic", fill=MUTED, anchor="mm")

    ymin, ymax = 3.8, 10.8
    for yv in [4, 5, 6, 7, 8, 9, 10]:
        py = ay1 - (yv - ymin) / (ymax - ymin) * (ay1 - ay0)
        c.line(ax0, py, ax1, py, fill=GRID, width=1)
        c.text(ax0 - 8, py, f"{yv:.0f}", size=11.5, fill=MUTED, anchor="rm")
    for xv in [0, 150, 300, 450, 600, 750, 900]:
        px = ax0 + 20 + (xv / 915) * (ax1 - ax0 - 40)
        c.line(px, ay0, px, ay1, fill=GRID, width=1, dashed=True)
        c.text(px, ay1 + 14, str(xv), size=11.5, style="semibold", fill=INK, anchor="mt")
    c.text((ax0 + ax1) / 2, ay1 + 38, "Bước optimizer (16.384 token/bước, tổng 915 bước = 15M token)", size=11.5, style="semibold", fill=MUTED, anchor="mt")

    def sx(step):
        return ax0 + 20 + (step / 915) * (ax1 - ax0 - 40)

    def sy(loss):
        return ay1 - (loss - ymin) / (ymax - ymin) * (ay1 - ay0)

    for k in ["transformer", "ttt_mal", "swa", "mal"]:
        pts = [(sx(st), sy(lo)) for st, lo in b4[k]["train"]]
        c.polyline(pts, fill=b4[k]["col"], width=3.0 if k == "mal" else 2.2)

    # Spike callout at step 60
    sp_x, sp_y = sx(60), sy(10.315)
    c.circle(sp_x, sp_y, 6, fill=RED, outline="#FFFFFF", width=2)
    c.rect(sp_x + 28, sp_y - 8, sp_x + 330, sp_y + 58, fill="#FEF2F2", outline=RED, width=1.2, radius=8)
    c.line(sp_x + 7, sp_y, sp_x + 28, sp_y + 12, fill=RED, width=1.8)
    c.text(sp_x + 40, sp_y + 6, "Bước 60: MAL vọt lên 10,32!", size=12, style="bold", fill="#991B1B")
    c.text(sp_x + 40, sp_y + 25, "Warmup chỉ 18 bước lên lr=1e-3 → kẹt ở mức", size=11, fill="#991B1B")
    c.text(sp_x + 40, sp_y + 41, "gần unigram (~7,6) tới hết 9,6 giờ GPU.", size=11, fill="#991B1B")

    # Legend below Panel A
    for idx, k in enumerate(["swa", "ttt_mal", "transformer", "mal"]):
        col_i = idx % 2
        row_i = idx // 2
        lx = ax0 + col_i * 430
        ly = 608 + row_i * 30
        c.line(lx, ly, lx + 24, ly, fill=b4[k]["col"], width=3.5)
        c.text(lx + 32, ly, b4[k]["label"], size=12, style="semibold", fill=b4[k]["col"] if k == "mal" else INK, anchor="lm")

    # Panel B: Paper Table 1 (760M / 30B, WikiText PPL ↓)
    bx0, by0, bx1, by1 = 1005, 150, 1524, 540
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Paper Bảng 1 — WikiText PPL ↓ (760M / 30B)", size=14.5, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 131, "Thấp hơn là tốt hơn • Titans vượt mọi baseline & TTT", size=11.5, style="italic", fill=MUTED, anchor="mm")

    paper_t1 = [
        ("Titans (MAG)", 18.61, CYAN),
        ("Titans (MAL)", 19.07, TEAL),
        ("Gated DeltaNet-H2", 19.88, SLATE),
        ("Titans (MAC)", 19.93, INDIGO),
        ("Titans (LMM)", 20.04, BLUE),
        ("Samba", 20.63, SLATE),
        ("TTT", 24.17, ORANGE),
        ("Transformer++", 25.21, VIOLET),
        ("Mamba", 28.12, "#94A3B8"),
    ]
    rh = (by1 - by0 - 24) / len(paper_t1)
    max_ppl = 31.0
    for i, (mname, ppl, col) in enumerate(paper_t1):
        cy = by0 + 12 + i * rh + rh / 2
        c.text(bx0 + 148, cy, mname, size=11.5, style="bold" if "Titans" in mname else "regular", fill=INK, anchor="rm")
        bar_x0 = bx0 + 158
        bar_w = (ppl / max_ppl) * (bx1 - bar_x0 - 58)
        c.rect(bar_x0, cy - 11, bar_x0 + bar_w, cy + 11, fill=col, radius=4)
        c.text(bar_x0 + bar_w + 6, cy, f"{ppl:.2f}", size=11, style="bold" if "Titans" in mname else "regular", fill=col, anchor="lm")

    c.rect(bx0, 594, bx1, 672, fill="#FFFBEB", outline=AMBER, width=1.2, radius=8)
    c.text(bx0 + 14, 608, "Trạng thái đối chiếu Bảng 1:", size=12, style="bold", fill="#92400E")
    c.text(bx0 + 14, 629, "• Chưa thể kết luận Titans vs baseline vì MAL phân kỳ.", size=11, fill="#92400E")
    c.text(bx0 + 14, 648, "• Đang chạy lại với lr=3e-4, warmup 10% (gần paper 4e-4).", size=11, fill="#92400E")

    c.footer("Nguồn: Paper Bảng 1 (trang 8) & result/roadmap/b4/run_{swa,ttt_mal,transformer,mal}/log.json (mal clip_calls.soft = 0, hard = 4,39M).")
    c.save("fig07_b4_pretrain_vs_paper.png")


# ==============================================================================
# FIG 08: Bước 7 Qwen2.5-0.5B + Adapter RULER & Chẩn đoán nguyên nhân
# ==============================================================================
def make_fig08():
    c = Canvas(1560, 740)
    c.header(
        "Hình 8: Bước 7 — Qwen2.5-0.5B + Adapter bộ nhớ trên RULER (1K–8K) & Chẩn đoán thất bại",
        "Qwen đọc đủ ngữ cảnh đạt 99–100% EM, nhưng cả hai adapter ở mức đoán mò (~25% Top-1) do tín hiệu học yếu — không phải lỗi kỹ thuật"
    )

    lens = ["1K", "2K", "4K", "8K"]
    # Panel A: Top-1 & EM across 1K-8K
    ax0, ay0, ax1, ay1 = 86, 150, 760, 535
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Độ chính xác trên RULER s1–s3 (600 mẫu test)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 131, "Exact Match (nét liền) và Top-1 trong 4 ứng viên (nét đứt)", size=11.5, style="italic", fill=MUTED, anchor="mm")

    for yv in [0, 25, 50, 75, 100]:
        py = ay1 - (yv / 100) * (ay1 - ay0)
        c.line(ax0, py, ax1, py, fill=AMBER if yv == 25 else GRID, width=1.5 if yv == 25 else 1, dashed=(yv == 25))
        c.text(ax0 - 8, py, f"{yv}%", size=11, fill=AMBER if yv == 25 else MUTED, anchor="rm")
    c.text(ax1 - 10, ay1 - 0.25 * (ay1 - ay0) - 10, "Ngưỡng đoán mò 4 chọn 1 (25%)", size=10.5, style="bold", fill="#B45309", anchor="rb")

    for i, lbl in enumerate(lens):
        px = ax0 + 60 + i * (ax1 - ax0 - 120) / 3
        c.line(px, ay0, px, ay1, fill=GRID, width=1, dashed=True)
        c.text(px, ay1 + 14, lbl, size=12, style="semibold", fill=INK, anchor="mt")

    b7_series = [
        ("Qwen full — EM (cận trên)", [100, 100, 99, 99], GREEN, "circle", False),
        ("Titans adapter — Top-1", [21, 27, 25, 23], BLUE, "square", True),
        ("TTT-Linear adapter — Top-1", [21, 29, 22, 23], ORANGE, "diamond", True),
        ("Window (chỉ câu hỏi) — Top-1", [23, 27, 23, 22], SLATE, "triangle", True),
        ("Titans / TTT / Window — EM", [0, 0, 0, 0], RED, "cross", False),
    ]
    for name, vals, col, mk, dsh in b7_series:
        pts = [(ax0 + 60 + i * (ax1 - ax0 - 120) / 3, ay1 - (v / 100) * (ay1 - ay0)) for i, v in enumerate(vals)]
        c.polyline(pts, fill=col, width=2.8, dashed=dsh)
        for px, py in pts:
            c.marker(px, py, 5, kind=mk, fill=col)

    for idx, (name, _, col, mk, dsh) in enumerate(b7_series):
        col_i = idx % 2
        row_i = idx // 2
        lx = ax0 + col_i * 340
        ly = 588 + row_i * 27
        c.line(lx, ly, lx + 22, ly, fill=col, width=2.8, dashed=dsh)
        c.marker(lx + 11, ly, 4.5, kind=mk, fill=col)
        c.text(lx + 30, ly, name, size=11.5, style="semibold", fill=INK, anchor="lm")

    # Panel B: Diagnostic breakdown (diagnose.py)
    bx0, by0, bx1, by1 = 830, 150, 1524, 535
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Chẩn đoán kỹ thuật (diagnose.py trên CPU)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 131, "Bộ nhớ CÓ ghi & đọc (Δr = 32–70%), nhưng thông tin đó KHÔNG ảnh hưởng logP đáp án", size=11.5, style="italic", fill=MUTED, anchor="mm")

    diag_metrics = [
        ("‖gate·out(r)‖ / ‖h‖\n(độ lớn cộng vào h)", 95.3, 95.7, "%"),
        ("‖r(ctx)−r(rỗng)‖ / ‖r(rỗng)‖\n(đầu ra r đổi theo ctx)", 31.7, 70.0, "%"),
        ("‖Δ(gate·out(r))‖ / ‖h‖\n(phần cộng thay đổi)", 16.5, 41.3, "%"),
        ("Ảnh hưởng |ΔlogP|\n(giá trị thật ≈ 0,003)", 0.254, 0.332, "logp"),
    ]
    for yv in [0, 25, 50, 75, 100]:
        py = by1 - (yv / 100) * (by1 - by0)
        c.line(bx0, py, bx1, py, fill=GRID, width=1)
        c.text(bx0 - 8, py, f"{yv}%", size=10.5, fill=MUTED, anchor="rm")

    gw = (bx1 - bx0 - 30) / len(diag_metrics)
    bw = 38
    for i, (lbl, tv, tttv, unit) in enumerate(diag_metrics):
        gx = bx0 + 15 + i * gw
        sx0 = gx + (gw - bw * 2 - 10) / 2
        for j, (v, col) in enumerate([(tv, BLUE), (tttv, ORANGE)]):
            bx = sx0 + j * (bw + 10)
            bh = max(4, (v / 100) * (by1 - by0))
            c.rect(bx, by1 - bh, bx + bw, by1, fill=col, radius=4)
            vtxt = f"{v:.1f}%" if unit == "%" else f"{v/100:.4f}".replace(".", ",")
            c.text(bx + bw / 2, by1 - bh - 6, vtxt, size=10, style="bold", fill=col, anchor="mb")
        for li, line in enumerate(lbl.split("\n")):
            c.text(gx + gw / 2, by1 + 10 + li * 14, line, size=10.5, style="semibold" if li == 0 else "regular", fill=INK if li == 0 else MUTED, anchor="mt")

    # Legend & conclusion box below Panel B
    c.rect(bx0, 586, bx1, 692, fill="#EFF6FF", outline=BLUE, width=1.2, radius=8)
    c.rect(bx0 + 16, 600, bx0 + 30, 614, fill=BLUE, radius=3)
    c.text(bx0 + 36, 607, "Titans adapter", size=11.5, style="bold", fill=INK, anchor="lm")
    c.rect(bx0 + 170, 600, bx0 + 184, 614, fill=ORANGE, radius=3)
    c.text(bx0 + 190, 607, "TTT-Linear adapter", size=11.5, style="bold", fill=INK, anchor="lm")
    c.text(bx0 + 16, 626, "• Không lỗi đồ thị/hook: gradient tới bộ nhớ bình thường; fresh test (1 segment) vẫn cho", size=11, fill="#1E3A8A")
    c.text(bx0 + 16, 645, "  loss có ngữ cảnh = loss rỗng (1,99 vs 1,99 ≈ ln 10). Điểm nghẽn nằm ở thiết kế adapter,", size=11, fill="#1E3A8A")
    c.text(bx0 + 16, 664, "  không phải bằng chứng Titans hay TTT kém (Qwen full đã đạt 99–100%).", size=11, style="semibold", fill="#1E40AF")

    c.footer("Nguồn: result/roadmap/b7/qwen_ruler.json, diagnose.json, diagnose_rsens_fresh.json (clip_calls.soft = 0, backbone_unchanged = True).")
    c.save("fig08_b7_qwen_ruler_diag.png")


def main():
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07()
    make_fig08()
    print(f"\nHoàn tất 8 biểu đồ tại: {OUT_DIR}")


if __name__ == "__main__":
    main()
