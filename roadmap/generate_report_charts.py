"""Sinh bộ 9 biểu đồ PNG chất lượng cao (2x supersampling) đối chiếu thực nghiệm dự án với 10 thực nghiệm trong paper Titans (NeurIPS 2025).

Chạy:
    python roadmap/generate_report_charts.py

Kết quả:
    roadmap/report_charts/fig01_*.png ... fig09_*.png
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

    def vtext(self, cx, cy, txt, size=11.5, style="semibold", fill=MUTED):
        """Vẽ nhãn trục tung Oy xoay 90° ngược chiều kim đồng hồ, căn giữa tại (cx, cy)."""
        f = load_font(size, style)
        bbox = self.d.textbbox((0, 0), txt, font=f)
        tw, th = bbox[2] - bbox[0] + 12, bbox[3] - bbox[1] + 12
        tmp = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.text((6 - bbox[0], 6 - bbox[1]), txt, font=f, fill=fill)
        rot = tmp.rotate(90, expand=True)
        px = self.s(cx) - rot.width // 2
        py = self.s(cy) - rot.height // 2
        self.img.paste(rot, (px, py), rot)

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
        "Đánh giá mức độ bao phủ, trạng thái chạy và chiều kết luận (sau tối ưu v2/v3 cho Bước 2, 3, 3b) tính đến 11/12/2026"
    )

    # KPI cards
    kpis = [
        ("10", "Thực nghiệm trong paper", "Mục 4.2–4.5 & Phụ lục G", "#EFF6FF", BLUE),
        ("6 / 10", "Đã hoàn thành (07–11/12)", "Bước 1, 2v2, 3v3, 3bv2, 4/4c, 5, 7", "#ECFDF5", GREEN),
        ("5 / 6", "Khớp cốt lõi / phần lớn", "B3v3(B1&B4), B3bv2(B10), B3v1(B2), B2v2(H8)", "#F0FDFA", TEAL),
        ("1 / 10", "Còn lại sẵn sàng chạy", "Bước 6 (BABILong) từ ckpt mal 318 MB", "#FFFBEB", AMBER),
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
        ("1", "LM & suy luận thường thức (§4.2, Bảng 1, 6)", "Bước 3v3 (15M, mb=16) + B4/4c (mb=64)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Khớp B3v3 & B4c", "#DCFCE7", "#166534"),
         "B3v3 (15M, W=256): MAC/MAL/MAG (196–199 @4K) >> SWA 209, TTT 226, TF 229 (8K: 234 vs 290)"),
        ("2", "S-NIAH / RULER 2K–128K (§4.3, Bảng 2, 3)", "Bước 3v1 (tổng hợp), B5 (0-shot), B7",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Khớp B3 / ~25% B5,7", "#FEF3C7", "#92400E"),
         "B3v1 khớp (MAL 89%/70% @16K); B5 0-shot VI: cả 3 0% EM (~25–30% rank); B7: lỗi adapter"),
        ("3", "Độ sâu bộ nhớ L_M=1..4 (§4.4, Hình 3, 7)", "Bước 2v2 (KV rộng cố định + LM 256–4K)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Ngược L_M / Khớp vs TTT", "#FEE2E2", "#991B1B"),
         "Ngược H3/7: LM ra d1>d2>d3>d4, KV ra L2≈L3>L4 (chỉ khớp L2..4>L1 ở KV & 4 độ sâu thắng TTT)"),
        ("4", "Ablation thành phần (§4.5, Bảng 4)", "Bước 3v3 (LM 15M, W=256, 1K–8K) + v2",
         ("Hoàn thành (v3)", "#DCFCE7", "#166534"), ("Khớp 6/8 (tail 7/8)", "#DCFCE7", "#166534"),
         "MAC/MAL/MAG +7,6..+8,8% > LMM; Conv −11,2%, Linear −3,7% (−7,8%@8K), Mom tail −2,6%"),
        ("5", "Tốc độ theo L & L_M (§G.3–4, Hình 8, 10)", "Bước 1 (T4) + Bước 2v2 (GPU T4)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Khớp H8 / Ngược H10", "#FEF3C7", "#92400E"),
         "Khớp 100% H8 trên T4 (d1 4500 → d4 1127 tok/s, 0 OOM). Ngược H10: titans-pytorch tuần tự"),
        ("6", "Synthetic MAD (§G.8, Bảng 10)", "Bước 3b v2 (5 mô hình, 2 seed, ch=4/8)",
         ("Hoàn thành", "#DCFCE7", "#166534"), ("Khớp Bảng 10 (MAL #1)", "#DCFCE7", "#166534"),
         "Titans MAL #1 TB 86,5% (100% ICR/Noisy, 99,6% Fuzzy, 98,2% Copy), vượt TTT (81,2%) & SWA"),
        ("7", "BABILong 2K–10M (§G.1, Hình 9)", "Bước 6 (đã có code, ≤16K)",
         ("Chưa chạy", "#F1F5F9", "#475569"), ("Sẵn sàng chạy", "#FEF3C7", "#92400E"),
         "Đã hoàn tất Bước 4c & 5; ckpt mal (318 MB) sẵn sàng nếu chạy tiếp Bước 6 (≤16K)"),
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

    c.footer("Nguồn: Paper Titans (NeurIPS 2025, 5479_Titans_Learning_to_Memori.pdf) & toàn bộ thực nghiệm lộ trình 07–11/12/2026 (result/roadmap/: b1..b7, b4_lr, b4c_b5, b2_v2, b3_v2, b3_v3, b3b_v2).")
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
    c.text((lx0 + lx1) / 2, ly1 + 42, "Độ dài chuỗi L (token)", size=12, style="semibold", fill=MUTED, anchor="mt")
    c.vtext(26, (ly0 + ly1) / 2, "Thông lượng (×10³ token/giây)", size=11.5, style="semibold", fill=MUTED)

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
    c.text((rx0 + rx1) / 2, ry1 + 42, "Độ dài chuỗi L (token)", size=12, style="semibold", fill=MUTED, anchor="mt")
    c.vtext(782, (ry0 + ry1) / 2, "Thông lượng (token/giây, thang log)", size=11.5, style="semibold", fill=MUTED)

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
# FIG 03: Bước 2 v2 — Độ sâu bộ nhớ L_M=1..4 (KV cố định độ rộng + LM Nhóm B + Hình 8)
# ==============================================================================
def make_fig03():
    c = Canvas(1560, 740)
    c.header(
        "Hình 3: Ảnh hưởng độ sâu bộ nhớ L_M = 1..4 (Bước 2 v2) — Đối chiếu Paper Hình 3/7 và Hình 8",
        "Ngược chiều sâu Hình 3/7 (LM: d1 tốt hơn d2..d4; KV: L=2≈3 > L=4) • Khớp ở: KV phi tuyến L=2..4 >> L=1, cả 4 độ sâu thắng TTT & khớp 100% Hình 8"
    )

    # Panel A: 2A Fixed-width KV Capacity (E=4, h=128)
    ax0, ay0, ax1, ay1 = 92, 145, 546, 526
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Bước 2A — KV cố định độ rộng (h=128, E=4)", size=14, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 130, "Tỉ lệ đọc đúng (%), TB 3 seed • Không bóp cổ chai như v1", size=11, style="italic", fill=MUTED, anchor="mm")
    c.vtext(24, (ay0 + ay1) / 2, "Tỉ lệ đọc đúng (%)", size=11.5, style="semibold", fill=MUTED)

    Ns = [64, 128, 256, 512, 1024]
    xs_a = [ax0 + 34 + i * (ax1 - ax0 - 68) / 4 for i in range(5)]
    for yv in [0, 25, 50, 75, 100]:
        py = ay1 - (yv / 100) * (ay1 - ay0)
        c.line(ax0, py, ax1, py, fill=GRID, width=1)
        c.text(ax0 - 8, py, f"{yv}%", size=11, fill=MUTED, anchor="rm")
    for x, n in zip(xs_a, Ns):
        c.line(x, ay0, x, ay1, fill=GRID, width=1, dashed=True)
        c.text(x, ay1 + 14, str(n), size=11.5, style="semibold", fill=INK, anchor="mt")
    c.text((ax0 + ax1) / 2, ay1 + 38, "Số cặp khoá–giá trị N (cặp)", size=11.5, style="semibold", fill=MUTED, anchor="mt")

    kv_series = [
        ("Titans L=2 (h=128)", [99.5, 98.7, 97.1, 72.1, 36.7], BLUE, "circle", False),
        ("Titans L=3 (h=128)", [96.9, 99.5, 93.0, 71.9, 35.7], CYAN, "square", False),
        ("Titans L=4 (h=128)", [97.9, 94.3, 76.2, 52.5, 28.5], INDIGO, "triangle", False),
        ("TTT-MLP (h=128)", [96.4, 86.2, 73.0, 57.4, 30.7], ORANGE, "diamond", True),
        ("Titans L=1 (tuyến tính)", [97.9, 94.0, 77.2, 34.0, 9.6], TEAL, "square", True),
        ("TTT-Linear", [100.0, 96.9, 70.2, 30.6, 9.8], SLATE, "diamond", True),
    ]
    for name, vals, col, mk, dsh in kv_series:
        pts = [(x, ay1 - (v / 100) * (ay1 - ay0)) for x, v in zip(xs_a, vals)]
        c.polyline(pts, fill=col, width=2.6, dashed=dsh)
        for px, py in pts:
            c.marker(px, py, 4.2, kind=mk, fill=col)

    c.text(xs_a[3], ay1 - 0.721 * (ay1 - ay0) - 12, "72%", size=10.5, style="bold", fill=BLUE, anchor="mb")
    c.text(xs_a[3] + 10, ay1 - 0.574 * (ay1 - ay0) - 6, "57%", size=10, style="bold", fill=ORANGE, anchor="lm")
    c.text(xs_a[3] - 10, ay1 - 0.306 * (ay1 - ay0) + 6, "31–34% (L=1)", size=10, style="bold", fill=SLATE, anchor="rm")

    # Panel B: 2B LM Depth PPL vs Length (256 -> 4K, ppl_tail ↓)
    bx0, by0, bx1, by1 = 638, 145, 1096, 526
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Bước 2B — LM Nhóm B: ppl_tail ↓ theo L (Hình 3/7)", size=14, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 130, "d128, 2 lớp, mem_batch=16, conv qkv, 3M tok (train L=1K)", size=11, style="italic", fill=MUTED, anchor="mm")
    c.vtext(574, (by0 + by1) / 2, "Perplexity 25% cuối (PPL ↓)", size=11, style="semibold", fill=MUTED)

    xlabs_b = ["256", "512", "1K", "2K", "4K"]
    xs_b = [bx0 + 34 + i * (bx1 - bx0 - 115) / 4 for i in range(5)]
    ymin_b, ymax_b = 750.0, 1290.0
    def syb(v):
        return by1 - (v - ymin_b) / (ymax_b - ymin_b) * (by1 - by0)

    for yv in [800, 900, 1000, 1100, 1200]:
        py = syb(yv)
        c.line(bx0, py, bx1, py, fill=GRID, width=1)
        c.text(bx0 - 8, py, str(yv), size=10.5, fill=MUTED, anchor="rm")
    for x, lbl in zip(xs_b, xlabs_b):
        c.line(x, by0, x, by1, fill=GRID, width=1, dashed=True)
        c.text(x, by1 + 14, lbl, size=11.5, style="semibold", fill=INK, anchor="mt")
    c.text((bx0 + bx1) / 2, by1 + 38, "Độ dài chuỗi đánh giá L (token)", size=11.5, style="semibold", fill=MUTED, anchor="mt")

    lm_series = [
        ("TTT-Linear", [899.8, 996.0, 1020.6, 1108.8, 1252.7], ORANGE, "diamond", True),
        ("Titans LMM d1", [791.4, 892.9, 912.0, 1004.6, 1028.0], TEAL, "square", False),
        ("Titans LMM d2", [823.6, 895.2, 938.1, 1036.3, 1036.2], BLUE, "circle", False),
        ("Titans LMM d3", [823.2, 916.5, 937.4, 1042.2, 1056.1], CYAN, "square", False),
        ("Titans LMM d4", [856.6, 936.2, 974.3, 1061.5, 1071.2], INDIGO, "triangle", False),
    ]
    for name, vals, col, mk, dsh in lm_series:
        pts = [(x, syb(v)) for x, v in zip(xs_b, vals)]
        c.polyline(pts, fill=col, width=2.7, dashed=dsh)
        for px, py in pts:
            c.marker(px, py, 4.2, kind=mk, fill=col)

    c.text(xs_b[-1] + 8, syb(1252.7), "1.253 (TTT)", size=10, style="bold", fill=ORANGE, anchor="lm")
    c.text(xs_b[-1] + 8, syb(1071.2) - 4, "1.071 (d4)", size=9.8, style="bold", fill=INDIGO, anchor="lm")
    c.text(xs_b[-1] + 8, syb(1036.2) + 2, "1.036 (d2)", size=9.8, style="bold", fill=BLUE, anchor="lm")
    c.text(xs_b[-1] + 8, syb(1028.0) + 14, "1.028 (d1)", size=9.8, style="bold", fill=TEAL, anchor="lm")

    # Legend & takeaway box under A & B
    c.rect(ax0, 590, bx1, 692, fill="#F8FAFC", outline=BORDER, width=1.2, radius=8)
    leg_b2 = [
        ("Titans L=1 (d1)", TEAL, "square", False),
        ("Titans L=2 (d2)", BLUE, "circle", False),
        ("Titans L=3 (d3)", CYAN, "square", False),
        ("Titans L=4 (d4)", INDIGO, "triangle", False),
        ("TTT-MLP / TTT-Linear", ORANGE, "diamond", True),
    ]
    lx = ax0 + 18
    for name, col, mk, dsh in leg_b2:
        c.line(lx, 610, lx + 20, 610, fill=col, width=2.8, dashed=dsh)
        c.marker(lx + 10, 610, 4, kind=mk, fill=col)
        c.text(lx + 26, 610, name, size=11, style="semibold", fill=INK, anchor="lm")
        lx += c.text_w(name, size=11, style="semibold") + 52
    c.text(ax0 + 18, 636, "• NGƯỢC chiều sâu Hình 3/7: Paper càng sâu càng tốt (L4 > L3 > L2 > L1), còn ở quy mô 4,5M/3M tok: LM ra d1 > d2 > d3 > d4; KV ra L=2 ≈ L=3 > L=4.", size=10.8, style="bold", fill="#991B1B")
    c.text(ax0 + 18, 660, "• KHỚP 1 phần: Trên KV, bộ nhớ sâu L=2..4 vượt tuyến tính L=1 (+38đ); trên LM cả 4 độ sâu Titans đều thắng TTT tới −225 PPL (lmm_d2 phẳng 2K→4K).", size=10.8, style="semibold", fill="#166534")

    # Panel C: 2B Training Throughput on GPU T4 (Paper Fig 8 — 100% match!)
    cx0, cy0, cx1, cy1 = 1178, 145, 1524, 526
    c.rect(cx0, cy0, cx1, cy1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((cx0 + cx1) / 2, 110, "C. Throughput GPU T4 (Hình 8)", size=14, style="bold", fill=INK, anchor="mm")
    c.text((cx0 + cx1) / 2, 130, "tok/s khi train LM Nhóm B • 0 OOM!", size=11, style="italic", fill=GREEN, anchor="mm")
    c.vtext(1126, (cy0 + cy1) / 2, "Thông lượng train (token/giây)", size=11, style="semibold", fill=MUTED)

    t_bars = [
        ("L_M=1\n(d1)", 4500, TEAL),
        ("L_M=2\n(d2)", 3332, BLUE),
        ("L_M=3\n(d3)", 1329, CYAN),
        ("L_M=4\n(d4)", 1127, INDIGO),
    ]
    max_tps = 5200
    for yv in [0, 1000, 2000, 3000, 4000, 5000]:
        py = cy1 - (yv / max_tps) * (cy1 - cy0)
        c.line(cx0, py, cx1, py, fill=GRID, width=1)
        c.text(cx0 - 6, py, f"{yv // 1000}k" if yv else "0", size=10.5, fill=MUTED, anchor="rm")
    bw = 54
    gap = (cx1 - cx0 - 44 - bw * len(t_bars)) / (len(t_bars) - 1)
    for i, (lbl, val, col) in enumerate(t_bars):
        bx = cx0 + 22 + i * (bw + gap)
        bh = (val / max_tps) * (cy1 - cy0)
        c.rect(bx, cy1 - bh, bx + bw, cy1, fill=col, radius=5)
        c.text(bx + bw / 2, cy1 - bh - 6, f"{val:,}".replace(",", "."), size=10.8, style="bold", fill=col, anchor="mb")
        lines = lbl.split("\n")
        c.text(bx + bw / 2, cy1 + 8, lines[0], size=10.5, style="bold", fill=INK, anchor="mt")
        c.text(bx + bw / 2, cy1 + 22, lines[1], size=9.5, fill=MUTED, anchor="mt")
    c.text((cx0 + cx1) / 2, cy1 + 40, "Độ sâu bộ nhớ L_M (số lớp MLP)", size=11, style="semibold", fill=MUTED, anchor="mt")

    c.rect(cx0, 590, cx1, 692, fill="#ECFDF5", outline=GREEN, width=1.2, radius=8)
    c.text(cx0 + 14, 604, "KHỚP 100% HÌNH 8 (GPU T4):", size=11.5, style="bold", fill="#166534")
    c.text(cx0 + 14, 626, "Giảm đơn điệu 4.500 → 1.127 tok/s", size=11, style="semibold", fill="#166534")
    c.text(cx0 + 14, 646, "từ L=1→4 (0 OOM, mem_batch=16).", size=10.5, fill=INK)
    c.text(cx0 + 14, 666, "Paper H8: ~43k → ~30k tok/s (kernel).", size=10.2, style="italic", fill=MUTED)

    c.footer("Nguồn: Paper Hình 3/7/8 & result/roadmap/b2_v2/{capacity_depth_fixed_width.json, lm_depth_ppl.json, run_lmm_d*/log.json} (clip_calls.soft = 0).")
    c.save("fig03_b2_depth_capacity_vs_paper.png")


# ==============================================================================
# FIG 04: Bước 3 v3 LM Ablation (15M tok, W=256, 4K) vs Paper Bảng 4 Cột 1 LM (cùng chiều %!)
# ==============================================================================
def make_fig04():
    c = Canvas(1560, 825)
    c.header(
        "Hình 4: Ablation Bước 3 v3 trên Language Modeling (15M tok, W=256, MAC chuẩn LM) vs Paper Bảng 4",
        "Cùng thước đo % cải thiện PPL so với gốc LMM ở cả 2 bảng: sang PHẢI (+%) = TỐT HƠN LMM • sang TRÁI (−%) = KÉM HƠN LMM"
    )

    # (label, paper_lm_pct_gain, our_4k_pct_gain, paper_ppl, our_note, kind)
    # Paper Bảng 4 Cột 1 (LM ppl ↓): LMM = 27.01; Δ% = (27.01 - ppl) / 27.01 * 100
    # Bước 3 v3 @4K (LM ppl ↓): LMM = 215.30; Δ% = (215.30 - ppl) / 215.30 * 100
    items = [
        ("+Attn (MAC — mac_lm)", +1.26, +8.82, "26,67", "+8,8% (196,3 #1)", "titans"),
        ("+Attn (MAL)", +4.07, +8.52, "25,91", "+8,5% (197,0)", "titans"),
        ("+Attn (MAG)", +4.85, +7.56, "25,70", "+7,6% (199,0)", "titans"),
        ("LMM đầy đủ (gốc)", 0.00, 0.00, "27,01", "Gốc 0% (PPL 215,3)", "base"),
        ("w/o Persistent Mem", -2.30, +0.54, "27,63", "+0,5% ngang (1K: −0,1%)", "ablation_rev"),
        ("Linear Memory (L=1)", -5.48, -3.68, "28,49", "−3,7%* (8K: −7,8%)", "ablation_ok"),
        ("w/o Convolution (qkv)", -6.37, -11.23, "28,73", "−11,2%* (PPL 239,5)", "ablation_ok"),
        ("w/o Momentum", -7.29, -0.34, "28,98", "−0,3% (tail −2,6%*)", "ablation_ok"),
        ("w/o Weight Decay", -7.52, +0.55, "29,04", "+0,6% (lệch nhẹ)", "ablation_rev"),
        ("SWA W=256 (đối chứng)", None, +2.81, "—", "+2,8% (209,2 · thua hybrid)", "ctrl_swa"),
        ("TTT-Linear (đối chứng)", None, -5.01, "—", "−5,0%* (226,1)", "ctrl_ttt"),
        ("Transformer++ (đối chứng)", None, -6.31, "—", "−6,3%* (8K: −12,1%)", "ctrl_tf"),
    ]

    px0, px1 = 270, 795     # Paper LM % axis: [-13, +10]
    ox0, ox1 = 845, 1510    # Ours 4K % axis: [-16, +16]
    y_top, y_bot = 162, 686
    rh = (y_bot - y_top) / len(items)

    c.rect(px0, y_top, px1, y_bot, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.rect(ox0, y_top, ox1, y_bot, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text(px0 - 12, y_top - 6, "Biến thể mô hình (trục Oy)", size=10.2, style="bold", fill=MUTED, anchor="rb")

    c.text((px0 + px1) / 2, 106, "A. Paper Bảng 4 — Cột 1 LM (% cải thiện PPL vs LMM)", size=14.2, style="bold", fill=INK, anchor="mm")
    c.text((px0 + px1) / 2, 127, "Gốc LMM = 27,01 PPL • ← Kém hơn LMM  |  Tốt hơn LMM →", size=11.0, style="italic", fill=MUTED, anchor="mm")

    c.text((ox0 + ox1) / 2, 106, "B. Bước 3 v3 — % Cải thiện PPL@4K vs LMM (15M tok, W=256)", size=14.2, style="bold", fill=INK, anchor="mm")
    c.text((ox0 + ox1) / 2, 127, "Gốc LMM = 215,30 PPL • Dấu * = có ý nghĩa thống kê CI 95%", size=11.0, style="italic", fill=MUTED, anchor="mm")

    def p_x(v):
        return px0 + (v - (-13.0)) / (10.0 - (-13.0)) * (px1 - px0)

    def o_x(v):
        vc = min(max(v, -16.0), 16.0)
        return ox0 + (vc - (-16.0)) / (16.0 - (-16.0)) * (ox1 - ox0)

    # Direction guide labels right above top border
    c.text(p_x(-6.5), y_top - 6, "← Kém hơn", size=10, style="semibold", fill=MUTED, anchor="mb")
    c.text(p_x(+5.0), y_top - 6, "Tốt hơn →", size=10, style="semibold", fill=TEAL, anchor="mb")
    c.text(o_x(-8.0), y_top - 6, "← Kém hơn LMM (PPL cao hơn)", size=10, style="semibold", fill=RED, anchor="mb")
    c.text(o_x(+8.0), y_top - 6, "Tốt hơn LMM (PPL thấp hơn) →", size=10, style="semibold", fill=TEAL, anchor="mb")

    for v in [-10, -5, 0, 5]:
        xx = p_x(v)
        c.line(xx, y_top, xx, y_bot, fill=INK if v == 0 else GRID, width=1.8 if v == 0 else 1)
        c.text(xx, y_bot + 10, f"{v:+d}%" if v != 0 else "0%", size=10.5, style="semibold" if v == 0 else "regular", fill=INK if v == 0 else MUTED, anchor="mt")
    c.text((px0 + px1) / 2, y_bot + 28, "Mức cải thiện PPL LM so với LMM (%)", size=11, style="semibold", fill=MUTED, anchor="mt")

    for v in [-15, -10, -5, 0, 5, 10, 15]:
        xx = o_x(v)
        c.line(xx, y_top, xx, y_bot, fill=INK if v == 0 else GRID, width=1.8 if v == 0 else 1)
        c.text(xx, y_bot + 10, f"{v:+d}%" if v != 0 else "0%", size=10.5, style="semibold" if v == 0 else "regular", fill=INK if v == 0 else MUTED, anchor="mt")
    c.text((ox0 + ox1) / 2, y_bot + 28, "Mức cải thiện PPL@4K so với LMM (%)", size=11, style="semibold", fill=MUTED, anchor="mt")

    col_map = {
        "titans": TEAL,
        "base": BLUE,
        "ablation_ok": GREEN,
        "ablation_rev": AMBER,
        "ctrl_tf": VIOLET,
        "ctrl_ttt": ORANGE,
        "ctrl_swa": SLATE,
    }

    for i, (lbl, pd, og, pppl, onote, kind) in enumerate(items):
        cy = y_top + i * rh + rh / 2
        if i > 0:
            c.line(36, y_top + i * rh, 1510, y_top + i * rh, fill="#EDF2F7", width=1)
        is_ctrl = pd is None
        c.text(px0 - 12, cy, lbl, size=11.5, style="bold" if kind == "base" else ("italic" if is_ctrl else "semibold"),
               fill=BLUE if kind == "base" else (MUTED if is_ctrl else INK), anchor="rm")

        # Panel A: Paper LM bar
        if pd is not None:
            if pd == 0.0:
                c.text(p_x(0) + 8, cy, f"Gốc 0% ({pppl})", size=10.0, style="bold", fill=BLUE, anchor="lm")
            else:
                bx0_p, bx1_p = (p_x(0), p_x(pd)) if pd >= 0 else (p_x(pd), p_x(0))
                col_p = TEAL if pd >= 0 else BLUE
                c.rect(bx0_p, cy - 11, bx1_p, cy + 11, fill=col_p, radius=4)
                txt_p = f"{pd:+.2f}% ({pppl})".replace(".", ",")
                if pd >= 0:
                    c.text(bx1_p + 6, cy, txt_p, size=9.8, style="semibold", fill=col_p, anchor="lm")
                else:
                    c.text(bx0_p - 6, cy, txt_p, size=9.8, style="semibold", fill=col_p, anchor="rm")
        else:
            c.text((px0 + p_x(0)) / 2, cy, "(đối chứng Bảng 1)", size=10.0, style="italic", fill=SUBTLE, anchor="mm")

        # Panel B: Ours diverging % bar around 0% (LMM)
        col_o = col_map[kind]
        if kind == "base":
            c.text(o_x(0) + 8, cy, onote, size=10.0, style="bold", fill=BLUE, anchor="lm")
        elif og >= 0:
            bx0_o, bx1_o = o_x(0), max(o_x(0) + 4, o_x(og))
            c.rect(bx0_o, cy - 11, bx1_o, cy + 11, fill=col_o, radius=4)
            c.text(bx1_o + 6, cy, onote, size=9.8, style="bold", fill=col_o, anchor="lm")
        else:
            bx0_o, bx1_o = min(o_x(0) - 4, o_x(og)), o_x(0)
            c.rect(bx0_o, cy - 11, bx1_o, cy + 11, fill=col_o, radius=4)
            if og < -9.0:
                c.text(bx0_o + 8, cy, onote, size=9.8, style="bold", fill="#FFFFFF", anchor="lm")
            else:
                c.text(bx0_o - 6, cy, onote, size=9.8, style="bold", fill=col_o, anchor="rm")

    # Summary box at bottom
    c.rect(36, 738, 1524, 795, fill="#ECFDF5", outline=GREEN, width=1.2, radius=8)
    c.text(52, 751, "• KHỚP 6/8 HÀNG BẢNG 4 Ở 4K (tail@4K: 7/8): Cả 3 hybrid (+Attn MAC +8,8% #1, MAL +8,5%, MAG +7,6%) vượt xa LMM; bỏ Conv (−11,2%), Linear (−3,7% / −7,8%@8K) & Mom (tail −2,6%) đều giảm đúng chiều.", size=10.7, style="bold", fill="#166534")
    c.text(52, 773, "• CỘNG HƯỞNG BẢNG 1: Titans hybrid (196–199) thắng CẢ LMM (215,3) LẪN SWA (209,2), TTT (226,1) & Transformer++ (228,9; 8K: 290,4). Còn lệch nhẹ: w/o Decay (+0,6%) & Persist (+0,5% ngang).", size=10.4, fill=INK)

    c.footer("Nguồn: Paper Bảng 4 Cột 1 (trang 10) & result/roadmap/b3_v3/ablation_lm_v3.json (d128, 2 lớp, 15M tok, W=256, mem_batch=16, conv qkv, 0 OOM, clip_calls.soft = 0, hard = 6,85M).")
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
        (88, 150, 514, 520, "A. Paper Bảng 2 (RULER, zero-shot)", "S-NIAH-N (văn bản thật, số) • 2K–16K", ["2K", "4K", "8K", "16K"],
         [
             ("Titans (MAC)", [99.6, 98.2, 97.6, 97.4], INDIGO, "triangle", False),
             ("Titans (MAL)", [99.8, 98.1, 96.8, 96.4], TEAL, "circle", False),
             ("Titans (LMM)", [100.0, 99.8, 93.4, 80.2], BLUE, "square", False),
             ("TTT", [60.2, 36.6, 10.2, 4.4], ORANGE, "diamond", True),
             ("Mamba2", [98.4, 55.8, 14.2, 0.0], SLATE, "square", True),
         ], None, 24),
        (596, 150, 1022, 520, "B. Bước 3 — S-NIAH-PK (passkey, 08/12)", "Train ≤4K, 8K–16K là ngoài độ dài train", ["1K", "2K", "4K", "8K", "16K"],
         [
             ("Titans (MAL)", [100.0, 100.0, 99.0, 96.0, 89.0], TEAL, "circle", False),
             ("Titans (LMM)", [96.0, 96.0, 94.0, 83.0, 60.0], BLUE, "square", False),
             ("Titans (MAG)", [93.0, 89.0, 88.0, 85.5, 61.0], CYAN, "diamond", False),
             ("Titans (MAC*)", [83.5, 76.5, 59.5, 3.0, 0.0], INDIGO, "triangle", True),
             ("TTT-Linear", [75.5, 75.5, 65.5, 52.0, 41.0], ORANGE, "diamond", True),
             ("SWA (win 64)", [0.0, 0.0, 0.0, 0.0, 0.0], SLATE, "square", True),
         ], 2, 536),
        (1100, 150, 1524, 520, "C. Bước 3 — S-NIAH-N (số trong nhiễu, 08/12)", "Train ≤4K, 8K–16K là ngoài độ dài train", ["1K", "2K", "4K", "8K", "16K"],
         [
             ("Titans (MAL)", [94.5, 95.5, 90.5, 86.5, 70.0], TEAL, "circle", False),
             ("Titans (LMM)", [71.0, 73.0, 68.5, 55.0, 39.0], BLUE, "square", False),
             ("Titans (MAG)", [60.0, 56.0, 53.0, 33.0, 6.5], CYAN, "diamond", False),
             ("Titans (MAC*)", [45.5, 34.5, 11.5, 0.5, 0.0], INDIGO, "triangle", True),
             ("TTT-Linear", [21.0, 19.5, 11.5, 0.5, 0.0], ORANGE, "diamond", True),
             ("SWA (win 64)", [0.0, 0.0, 0.0, 0.0, 0.0], SLATE, "square", True),
         ], 2, 1044),
    ]

    for x0, y0, x1, y1, title, sub, xlabs, series, ood_idx, vy_x in panels:
        c.rect(x0, y0, x1, y1, fill=PANEL_BG, outline=BORDER, width=1.2)
        c.text((x0 + x1) / 2, 110, title, size=14, style="bold", fill=INK, anchor="mm")
        c.text((x0 + x1) / 2, 130, sub, size=11, style="italic", fill=MUTED, anchor="mm")
        c.vtext(vy_x, (y0 + y1) / 2, "Độ chính xác Exact Match (%)", size=11, style="semibold", fill=MUTED)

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
            c.text(px, y1 + 12, lbl, size=11.5, style="semibold", fill=INK, anchor="mt")
        c.text((x0 + x1) / 2, y1 + 34, "Độ dài ngữ cảnh L (token)", size=11, style="semibold", fill=MUTED, anchor="mt")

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
    c.text(508, 520 - 0.974 * 370 - 12, "97%", size=10.5, style="bold", fill=INDIGO, anchor="rm")
    c.text(508, 520 - 0.802 * 370 + 12, "80%", size=10.5, style="bold", fill=BLUE, anchor="rm")
    c.text(508, 520 - 0.044 * 370 - 12, "4,4%", size=10.5, style="bold", fill=ORANGE, anchor="rm")

    c.text(1014, 520 - 0.89 * 370 - 10, "89%", size=10.5, style="bold", fill=TEAL, anchor="rm")
    c.text(1014, 520 - 0.60 * 370 + 14, "60%", size=10.5, style="bold", fill=BLUE, anchor="rm")
    c.text(1014, 520 - 0.41 * 370 - 10, "41%", size=10.5, style="bold", fill=ORANGE, anchor="rm")

    c.text(1516, 520 - 0.70 * 370 - 10, "70%", size=10.5, style="bold", fill=TEAL, anchor="rm")
    c.text(1516, 520 - 0.39 * 370 - 10, "39%", size=10.5, style="bold", fill=BLUE, anchor="rm")
    c.text(1516, 520 - 0.00 * 370 - 12, "0%", size=10.5, style="bold", fill=ORANGE, anchor="rm")

    c.footer("Nguồn: Paper Bảng 2 (trang 8) & thực nghiệm Bước 3 ngày 08/12/2026 (result/roadmap/b3/b3-ablation-k*.log; *MACLM không có lớp Conv).")
    c.save("fig05_sniah_extrapolation_vs_paper.png")


# ==============================================================================
# FIG 06: Bước 3b v2 MAD vs Paper Bảng 10
# ==============================================================================
def make_fig06():
    c = Canvas(1560, 740)
    c.header(
        "Hình 6: Benchmark tổng hợp MAD — Paper Bảng 10 vs Thực nghiệm Bước 3b v2 (2 seed, chunk=4/8, conv q/k/v)",
        "KHỚP BẢNG 10: Titans (MAL) đứng #1 tổng thể (TB 86,5%), dẫn đầu hoặc đồng hạng nhất ở 5/6 tác vụ, vượt TTT-Linear (81,2%), Transformer & SWA"
    )

    # Panel A: Paper Table 10 (5 columns)
    ax0, ay0, ax1, ay1 = 88, 155, 646, 526
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 112, "A. Paper Bảng 10 — MAD Benchmark (%)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 133, "Titans dẫn đầu hầu hết các tác vụ (kể cả Transformer)", size=11.5, style="italic", fill=MUTED, anchor="mm")
    c.vtext(26, (ay0 + ay1) / 2, "Độ chính xác (%)", size=11.5, style="semibold", fill=MUTED)

    p_tasks = ["Compression", "(Noisy) ICR", "Fuzzy ICR", "Selective\nCopy", "Memoriz."]
    p_models = [
        ("Titans", [49.6, 100.0, 49.7, 99.4, 83.5], TEAL),
        ("Transformers", [49.4, 100.0, 48.2, 95.9, 83.8], VIOLET),
        ("Gated DeltaNet", [44.8, 100.0, 32.5, 96.2, 81.7], BLUE),
    ]

    for yv in [0, 25, 50, 75, 100]:
        py = ay1 - (yv / 100) * (ay1 - ay0)
        c.line(ax0, py, ax1, py, fill=GRID, width=1)
        c.text(ax0 - 8, py, f"{yv}%", size=11, fill=MUTED, anchor="rm")

    gw = (ax1 - ax0 - 20) / len(p_tasks)
    bw = 23
    for ti, tname in enumerate(p_tasks):
        gx = ax0 + 10 + ti * gw
        start_x = gx + (gw - bw * 3 - 8) / 2
        for mi, (mname, vals, col) in enumerate(p_models):
            v = vals[ti]
            bx = start_x + mi * (bw + 4)
            bh = (v / 100) * (ay1 - ay0)
            c.rect(bx, ay1 - bh, bx + bw, ay1, fill=col, radius=3)
            c.text(bx + bw / 2, ay1 - bh - 5, f"{v:.0f}" if v >= 99.5 else f"{v:.1f}", size=9.2, style="bold", fill=col, anchor="mb")
        lines = tname.split("\n")
        for li, line in enumerate(lines):
            c.text(gx + gw / 2, ay1 + 8 + li * 13, line, size=10.8, style="semibold", fill=INK, anchor="mt")
    c.text((ax0 + ax1) / 2, ay1 + 40, "Tác vụ MAD (Paper)", size=11, style="semibold", fill=MUTED, anchor="mt")

    # Panel B: Our Step 3b v2 (6 tasks, 5 models)
    bx0, by0, bx1, by1 = 724, 155, 1524, 526
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 112, "B. Thực nghiệm Bước 3b v2 — MAD (d128, 2 lớp, chunk=4/8, conv qkv, 2 seed)", size=14.5, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 133, "Titans (MAL) TB 86,5% (#1) > TTT-Linear 81,2% > Titans (LMM) 76,9% > Transformer* 62,2% > SWA 54,5%", size=11.2, style="italic", fill="#166534", anchor="mm")
    c.vtext(668, (by0 + by1) / 2, "Độ chính xác (%)", size=11.5, style="semibold", fill=MUTED)

    o_tasks = ["Compression", "In-Context\nRecall", "Noisy\nRecall", "Fuzzy\nRecall", "Selective\nCopy", "Memoriz."]
    o_models = [
        ("Titans (MAL)", [21.1, 100.0, 100.0, 99.6, 98.2, 100.0], TEAL),
        ("Titans (LMM)", [18.4, 99.1, 99.0, 73.2, 71.6, 100.0], BLUE),
        ("TTT-Linear", [16.5, 100.0, 100.0, 77.4, 93.5, 100.0], ORANGE),
        ("Transformer*", [15.4, 18.4, 14.7, 94.8, 70.0, 100.0], VIOLET),
        ("SWA (W=16)", [22.5, 77.3, 73.9, 47.5, 6.0, 100.0], SLATE),
    ]

    for yv in [0, 25, 50, 75, 100]:
        py = by1 - (yv / 100) * (by1 - by0)
        c.line(bx0, py, bx1, py, fill=GRID, width=1)
        c.text(bx0 - 8, py, f"{yv}%", size=11, fill=MUTED, anchor="rm")

    gw2 = (bx1 - bx0 - 16) / len(o_tasks)
    bw2 = 19
    for ti, tname in enumerate(o_tasks):
        gx = bx0 + 8 + ti * gw2
        start_x = gx + (gw2 - bw2 * 5 - 12) / 2
        for mi, (mname, vals, col) in enumerate(o_models):
            v = vals[ti]
            bx = start_x + mi * (bw2 + 3)
            bh = (v / 100) * (by1 - by0)
            c.rect(bx, by1 - bh, bx + bw2, by1, fill=col, radius=3)
            v_lbl = "100" if v >= 99.95 else (f"{v:.0f}" if v >= 10 else f"{v:.1f}")
            c.text(bx + bw2 / 2, by1 - bh - 4, v_lbl, size=8.0, style="bold", fill=col, anchor="mb")
        lines = tname.split("\n")
        for li, line in enumerate(lines):
            c.text(gx + gw2 / 2, by1 + 8 + li * 13, line, size=10.8, style="semibold", fill=INK, anchor="mt")
    c.text((bx0 + bx1) / 2, by1 + 40, "Tác vụ MAD (Bước 3b v2)", size=11, style="semibold", fill=MUTED, anchor="mt")

    # Legends & summary box
    c.rect(80, 592, 1524, 692, fill="#ECFDF5", outline=GREEN, width=1.2, radius=8)
    lx = 98
    for name, _, col in p_models:
        c.rect(lx, 608, lx + 14, 622, fill=col, radius=3)
        c.text(lx + 20, 615, f"Paper: {name}", size=11, style="semibold", fill=INK, anchor="lm")
        lx += 188
    lx = 716
    for name, _, col in o_models:
        c.rect(lx, 608, lx + 14, 622, fill=col, radius=3)
        c.text(lx + 20, 615, name, size=11, style="semibold", fill=INK, anchor="lm")
        lx += 158

    c.text(98, 642, "• KHỚP BẢNG 10: Sửa lỗi chunk=16 (đổi sang chunk=4 cho T=32, chunk=8 cho T=128–192) + conv q/k/v → Titans (MAL) dẫn đầu 5/6 tác vụ (99,6% Fuzzy, 98,2% Copy, 100% ICR/Noisy).", size=11.3, style="bold", fill="#166534")
    c.text(98, 665, "• Cả MAL (21,1%) lẫn LMM (18,4%) đều thắng TTT-Linear (16,5%) & Transformer (15,4%) ở Compression. *Transformer chưa hình thành induction head ở 2.200 bước (batch=32).", size=10.8, fill=INK)

    c.footer("Nguồn: Paper Bảng 10 (trang 38) & result/roadmap/b3b_v2/mad_v2.json (2 seed, clip_calls.soft = 0, hard = 5,57M).")
    c.save("fig06_b3b_mad_vs_paper.png")


# ==============================================================================
# FIG 07: Bước 4 Pretrain LM (15M token, lr=1e-3 vs lr=3e-4) vs Paper Bảng 1
# ==============================================================================
def make_fig07():
    c = Canvas(1560, 740)
    c.header(
        "Hình 7: Pretrain LM 15M token (Bước 4: lr=1e-3 vs lr=3e-4) vs Paper Bảng 1",
        "Hạ lr=3e-4 & warmup 10% chữa dứt điểm phân kỳ cho Titans MAL (PPL 1.920 → 265,7), nhưng vẫn kém SWA (190,2) & Transformer (197,0) — ngược Bảng 1"
    )

    curves = {
        "mal_1e3": {
            "train": [(0, 9.824), (20, 8.118), (40, 7.993), (60, 10.315), (80, 9.158), (100, 7.45), (120, 7.523), (140, 7.765), (160, 7.734), (180, 7.71), (200, 7.807), (220, 7.916), (240, 7.999), (260, 7.783), (280, 7.357), (300, 7.636), (320, 7.768), (340, 7.641), (360, 7.714), (380, 7.631), (400, 7.776), (420, 7.457), (440, 7.673), (460, 7.633), (480, 7.911), (500, 7.818), (520, 7.644), (540, 7.593), (560, 7.737), (580, 7.499), (600, 7.583), (620, 7.659), (640, 7.808), (660, 7.781), (680, 7.61), (700, 7.532), (720, 7.677), (740, 7.542), (760, 7.678), (780, 7.335), (800, 7.644), (820, 7.572), (840, 7.315), (860, 7.511), (880, 7.439), (900, 7.737)],
            "col": RED, "w": 2.2, "dashed": True, "label": "Titans MAL (lr=1e-3) — PHÂN KỲ, PPL 1.920"
        },
        "mal_3e4": {
            "train": [(0, 9.824), (20, 9.35), (40, 8.616), (60, 7.777), (80, 7.478), (100, 7.186), (120, 7.439), (140, 7.599), (160, 7.215), (180, 7.097), (200, 7.373), (220, 6.957), (240, 6.752), (260, 6.36), (280, 6.496), (300, 6.327), (320, 6.44), (340, 6.091), (360, 6.208), (380, 6.073), (400, 6.232), (420, 5.904), (440, 6.068), (460, 5.87), (480, 6.135), (500, 6.099), (520, 6.106), (540, 5.782), (560, 5.907), (580, 6.093), (600, 5.777), (620, 5.982), (640, 5.864), (660, 5.416), (680, 5.737), (700, 5.473), (720, 5.875), (740, 5.585), (760, 5.742), (780, 5.852), (800, 5.644), (820, 5.65), (840, 5.689), (860, 5.548), (880, 5.646), (900, 5.612)],
            "col": BLUE, "w": 3.2, "dashed": False, "label": "Titans MAL (lr=3e-4) — Hội tụ, PPL 265,7 (9,5h)"
        },
        "tf_3e4": {
            "train": [(0, 9.864), (20, 9.535), (40, 8.656), (60, 7.743), (80, 7.426), (100, 6.976), (120, 6.88), (140, 6.644), (160, 6.613), (180, 6.375), (200, 6.473), (220, 6.412), (240, 6.272), (260, 6.2), (280, 5.725), (300, 6.065), (320, 5.871), (340, 5.836), (360, 5.888), (380, 5.728), (400, 6.034), (420, 5.448), (440, 5.585), (460, 5.626), (480, 5.927), (500, 5.66), (520, 5.6), (540, 5.369), (560, 5.564), (580, 5.447), (600, 5.232), (620, 5.53), (640, 5.678), (660, 5.638), (680, 5.314), (700, 5.369), (720, 5.588), (740, 5.239), (760, 5.598), (780, 4.944), (800, 5.419), (820, 5.412), (840, 5.101), (860, 5.197), (880, 5.267), (900, 5.327)],
            "col": VIOLET, "w": 2.4, "dashed": False, "label": "Transformer (lr=3e-4) — Val PPL 197,0 (15p)"
        },
        "swa_3e4": {
            "train": [(0, 9.864), (20, 9.551), (40, 8.663), (60, 7.745), (80, 7.444), (100, 6.987), (120, 6.879), (140, 6.625), (160, 6.594), (180, 6.355), (200, 6.446), (220, 6.405), (240, 6.26), (260, 6.188), (280, 5.7), (300, 6.046), (320, 5.849), (340, 5.822), (360, 5.868), (380, 5.705), (400, 6.003), (420, 5.42), (440, 5.554), (460, 5.591), (480, 5.903), (500, 5.638), (520, 5.571), (540, 5.337), (560, 5.533), (580, 5.412), (600, 5.193), (620, 5.501), (640, 5.648), (660, 5.612), (680, 5.268), (700, 5.335), (720, 5.555), (740, 5.202), (760, 5.568), (780, 4.887), (800, 5.378), (820, 5.375), (840, 5.062), (860, 5.158), (880, 5.228), (900, 5.285)],
            "col": TEAL, "w": 2.4, "dashed": False, "label": "SWA (lr=3e-4) — Val PPL 190,2 (14p)"
        },
        "swa_1e3": {
            "train": [(0, 9.864), (20, 7.666), (40, 7.703), (60, 6.559), (80, 6.292), (100, 5.811), (120, 5.946), (140, 5.778), (160, 5.861), (180, 5.609), (200, 5.739), (220, 5.684), (240, 5.643), (260, 5.57), (280, 5.06), (300, 5.423), (320, 5.231), (340, 5.24), (360, 5.243), (380, 5.048), (400, 5.327), (420, 4.872), (440, 4.902), (460, 4.914), (480, 5.248), (500, 5.006), (520, 4.989), (540, 4.704), (560, 4.9), (580, 4.744), (600, 4.546), (620, 4.849), (640, 4.994), (660, 4.919), (680, 4.542), (700, 4.656), (720, 4.882), (740, 4.533), (760, 4.868), (780, 4.212), (800, 4.631), (820, 4.714), (840, 4.452), (860, 4.491), (880, 4.55), (900, 4.549)],
            "col": SUBTLE, "w": 1.8, "dashed": True, "label": "SWA (lr=1e-3, đợt 1) — Val PPL 100,1 (tham chiếu)"
        },
    }

    # Panel A: Training Loss Curve
    ax0, ay0, ax1, ay1 = 92, 150, 930, 530
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Đường cong Train Loss — Bước 4 (d384, 6 lớp, 15M token)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 131, "Nét liền: đợt 2 (lr=3e-4, warmup 10%) • Nét đứt: đợt 1 (lr=1e-3, warmup 2%) • mem_batch=64", size=11.5, style="italic", fill=MUTED, anchor="mm")
    c.vtext(28, (ay0 + ay1) / 2, "Cross-Entropy Loss (nats ↓)", size=11.5, style="semibold", fill=MUTED)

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

    for k in ["swa_1e3", "mal_1e3", "tf_3e4", "swa_3e4", "mal_3e4"]:
        pts = [(sx(st), sy(lo)) for st, lo in curves[k]["train"]]
        c.polyline(pts, fill=curves[k]["col"], width=curves[k]["w"], dashed=curves[k]["dashed"])

    # Spike callout at step 60
    sp_x, sp_y = sx(60), sy(10.315)
    c.circle(sp_x, sp_y, 5.5, fill=RED, outline="#FFFFFF", width=2)
    c.rect(sp_x + 28, sp_y - 10, sp_x + 372, sp_y + 64, fill="#FEF2F2", outline=RED, width=1.2, radius=8)
    c.line(sp_x + 7, sp_y, sp_x + 28, sp_y + 12, fill=RED, width=1.6)
    c.text(sp_x + 40, sp_y + 4, "Đợt 1 (lr=1e-3): MAL vọt lên 10,32 tại bước 60!", size=11.5, style="bold", fill="#991B1B")
    c.text(sp_x + 40, sp_y + 24, "Đợt 2 (lr=3e-4): hết phân kỳ, giảm đều về 5,58", size=11, style="semibold", fill="#1E40AF")
    c.text(sp_x + 40, sp_y + 42, "nhưng vẫn chậm hơn SWA/Transformer ~0,33 loss.", size=10.5, fill=MUTED)

    # Legend below Panel A
    leg_keys = ["mal_3e4", "swa_3e4", "tf_3e4", "mal_1e3", "swa_1e3"]
    for idx, k in enumerate(leg_keys):
        col_i = idx % 2
        row_i = idx // 2
        lx = ax0 + col_i * 435
        ly = 594 + row_i * 26
        c.line(lx, ly, lx + 24, ly, fill=curves[k]["col"], width=3.0, dashed=curves[k]["dashed"])
        c.text(lx + 32, ly, curves[k]["label"], size=11.2, style="semibold", fill=curves[k]["col"] if k in ("mal_3e4", "mal_1e3") else INK, anchor="lm")

    # Panel B Top: Our Step 4 lr=3e-4 Val PPL ↓ (apples-to-apples)
    bx0, bx1 = 1000, 1524
    bt0, bt1 = 150, 315
    c.rect(bx0, bt0, bx1, bt1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Đối chiếu Val PPL ↓ — Bước 4 (lr=3e-4) vs Paper Bảng 1", size=14.5, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 131, "Thấp hơn là tốt hơn • Thứ hạng ngược chiều nhau", size=11.5, style="italic", fill=MUTED, anchor="mm")
    c.text(bx0 + 14, bt0 + 16, "Thực nghiệm Bước 4 (cùng lr=3e-4, 15M token, 23–28M):", size=11.5, style="bold", fill=INK)

    ours_t1 = [
        ("SWA (22,9M)", 190.24, TEAL),
        ("Transformer (22,9M)", 197.01, VIOLET),
        ("Titans MAL (27,9M)", 265.73, BLUE),
    ]
    for i, (mname, ppl, col) in enumerate(ours_t1):
        cy = bt0 + 52 + i * 32
        c.text(bx0 + 150, cy, mname, size=11.5, style="bold" if "Titans" in mname else "semibold", fill=INK, anchor="rm")
        bar_x0 = bx0 + 160
        bar_w = (ppl / 310.0) * (bx1 - bar_x0 - 70)
        c.rect(bar_x0, cy - 11, bar_x0 + bar_w, cy + 11, fill=col, radius=4)
        c.text(bar_x0 + bar_w + 8, cy, f"{ppl:.1f}", size=11.5, style="bold", fill=col, anchor="lm")
    c.text(bx0 + 14, bt1 - 14, "→ Ngược Bảng 1: MAL cao hơn SWA +75,5 PPL (chậm hơn 40x). Đợt 1 lr=1e-3: swa 100,1 / ttt_mal 102,5.", size=10, style="italic", fill=RED)

    # Panel B Bottom: Paper Table 1 (760M / 30B, WikiText PPL ↓)
    bb0, bb1 = 335, 672
    c.rect(bx0, bb0, bx1, bb1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text(bx0 + 14, bb0 + 18, "Paper Bảng 1 — WikiText PPL ↓ (760M / 30B token):", size=11.5, style="bold", fill=INK)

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
    rh = (bb1 - (bb0 + 36) - 10) / len(paper_t1)
    max_ppl = 31.0
    for i, (mname, ppl, col) in enumerate(paper_t1):
        cy = bb0 + 38 + i * rh + rh / 2
        c.text(bx0 + 150, cy, mname, size=11, style="bold" if "Titans" in mname else "regular", fill=INK, anchor="rm")
        bar_x0 = bx0 + 160
        bar_w = (ppl / max_ppl) * (bx1 - bar_x0 - 58)
        c.rect(bar_x0, cy - 10, bar_x0 + bar_w, cy + 10, fill=col, radius=4)
        c.text(bar_x0 + bar_w + 6, cy, f"{ppl:.2f}", size=10.8, style="bold" if "Titans" in mname else "regular", fill=col, anchor="lm")

    c.footer("Nguồn: Paper Bảng 1 (trang 8), result/roadmap/b4/ (lr=1e-3) & result/roadmap/b4_lr/ (lr=3e-4; mal clip_calls.soft = 0, hard = 3,85M + 557K probe).")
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
    ax0, ay0, ax1, ay1 = 92, 150, 756, 520
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Độ chính xác trên RULER s1–s3 (600 mẫu test)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 131, "Exact Match (nét liền) và Top-1 trong 4 ứng viên (nét đứt)", size=11.5, style="italic", fill=MUTED, anchor="mm")
    c.vtext(26, (ay0 + ay1) / 2, "Độ chính xác EM / Top-1 (%)", size=11.5, style="semibold", fill=MUTED)

    for yv in [0, 25, 50, 75, 100]:
        py = ay1 - (yv / 100) * (ay1 - ay0)
        c.line(ax0, py, ax1, py, fill=AMBER if yv == 25 else GRID, width=1.5 if yv == 25 else 1, dashed=(yv == 25))
        c.text(ax0 - 8, py, f"{yv}%", size=11, fill=AMBER if yv == 25 else MUTED, anchor="rm")
    c.text(ax1 - 10, ay1 - 0.25 * (ay1 - ay0) - 10, "Ngưỡng đoán mò 4 chọn 1 (25%)", size=10.5, style="bold", fill="#B45309", anchor="rb")

    for i, lbl in enumerate(lens):
        px = ax0 + 60 + i * (ax1 - ax0 - 120) / 3
        c.line(px, ay0, px, ay1, fill=GRID, width=1, dashed=True)
        c.text(px, ay1 + 12, lbl, size=12, style="semibold", fill=INK, anchor="mt")
    c.text((ax0 + ax1) / 2, ay1 + 36, "Độ dài ngữ cảnh L (token)", size=11.5, style="semibold", fill=MUTED, anchor="mt")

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
    bx0, by0, bx1, by1 = 838, 150, 1524, 520
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Chẩn đoán kỹ thuật (diagnose.py trên CPU)", size=15, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 131, "Bộ nhớ CÓ ghi & đọc (Δr = 32–70%), nhưng thông tin đó KHÔNG ảnh hưởng logP đáp án", size=11.5, style="italic", fill=MUTED, anchor="mm")
    c.vtext(784, (by0 + by1) / 2, "Tỉ lệ tương đối (%)", size=11.5, style="semibold", fill=MUTED)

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
            c.text(gx + gw / 2, by1 + 8 + li * 13, line, size=10.2, style="semibold" if li == 0 else "regular", fill=INK if li == 0 else MUTED, anchor="mt")
    c.text((bx0 + bx1) / 2, by1 + 40, "Chỉ số chẩn đoán kỹ thuật", size=11, style="semibold", fill=MUTED, anchor="mt")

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


# ==============================================================================
# FIG 09: Bước 4c (PPL theo độ dài 512–16K) & Bước 5 (S-NIAH zero-shot 2K–16K)
# ==============================================================================
def make_fig09():
    c = Canvas(1560, 740)
    c.header(
        "Hình 9: Bước 4c (PPL theo độ dài 512–16K) & Bước 5 (S-NIAH zero-shot tiếng Việt 2K–16K)",
        "Trên checkpoint Bước 4 (lr=3e-4, 15M token): MAL ổn định ngoại suy 2K→16K hơn Transformer++ (+7,6% vs +34,8% tail), nhưng S-NIAH 0-shot ở mức đoán mò (~25–30%)"
    )

    # Panel A: Bước 4c PPL vs Length (512..16K)
    ax0, ay0, ax1, ay1 = 92, 150, 756, 518
    c.rect(ax0, ay0, ax1, ay1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((ax0 + ax1) / 2, 110, "A. Bước 4c — Perplexity theo độ dài 512 → 16K (32 cửa sổ/L)", size=14.5, style="bold", fill=INK, anchor="mm")
    c.text((ax0 + ax1) / 2, 131, "Nét liền: ppl_tail (25% cuối) • Nét đứt: ppl_all • Train ở L=2K (4K–16K là OOD)", size=11.2, style="italic", fill=MUTED, anchor="mm")
    c.vtext(26, (ay0 + ay1) / 2, "Perplexity (PPL ↓)", size=11.5, style="semibold", fill=MUTED)

    xlabs_4c = ["512", "1K", "2K", "4K", "8K", "16K"]
    xs_4c = [ax0 + 36 + i * (ax1 - ax0 - 155) / 5 for i in range(6)]
    # OOD shading (>2K)
    ood_x = (xs_4c[2] + xs_4c[3]) / 2
    c.rect(ood_x, ay0 + 1, ax1 - 1, ay1 - 1, fill="#FFF7ED")
    c.line(ood_x, ay0, ood_x, ay1, fill=AMBER, width=1.5, dashed=True)
    c.text((ood_x + ax1) / 2, ay0 + 15, "Ngoại suy OOD (>2K train)", size=10.5, style="bold", fill="#B45309", anchor="mm")

    ymin, ymax = 140.0, 305.0
    def sy4(v):
        return ay1 - (v - ymin) / (ymax - ymin) * (ay1 - ay0)

    for yv in [150, 180, 210, 240, 270, 300]:
        py = sy4(yv)
        c.line(ax0, py, ax1, py, fill=GRID, width=1)
        c.text(ax0 - 8, py, str(yv), size=11, fill=MUTED, anchor="rm")
    for x, lbl in zip(xs_4c, xlabs_4c):
        c.line(x, ay0, x, ay1, fill=GRID, width=1, dashed=True)
        c.text(x, ay1 + 12, lbl, size=11.5, style="semibold", fill=INK, anchor="mt")
    c.text((ax0 + ax1) / 2, ay1 + 34, "Độ dài chuỗi đánh giá L (token)", size=11.2, style="semibold", fill=MUTED, anchor="mt")

    ppl_data = [
        ("Titans MAL (27,9M)", [239.77, 248.51, 267.49, 277.57, 289.96, 287.80],
         [256.80, 246.37, 221.47, 251.58, 267.36, 268.90], BLUE, "circle", "+7,6%"),
        ("Transformer++ (22,9M)", [177.97, 182.67, 193.08, 207.11, 225.82, 260.22],
         [185.15, 182.71, 159.77, 185.23, 202.63, 220.46], VIOLET, "triangle", "+34,8%"),
        ("SWA W=512 (22,9M)", [171.44, 176.97, 185.56, 193.31, 198.83, 192.39],
         [178.81, 176.53, 152.53, 176.36, 187.68, 184.71], TEAL, "square", "+3,7%"),
    ]
    for name, tail_v, all_v, col, mk, dlt in ppl_data:
        pts_all = [(x, sy4(v)) for x, v in zip(xs_4c, all_v)]
        pts_tail = [(x, sy4(v)) for x, v in zip(xs_4c, tail_v)]
        c.polyline(pts_all, fill=col, width=1.8, dashed=True)
        c.polyline(pts_tail, fill=col, width=3.0, dashed=False)
        for px, py in pts_tail:
            c.marker(px, py, 4.8, kind=mk, fill=col)

    # Right end labels (ppl_tail at 16K + delta 2K->16K)
    c.text(xs_4c[-1] + 10, sy4(287.80) - 2, "287,8 (+7,6%)", size=10.5, style="bold", fill=BLUE, anchor="lm")
    c.text(xs_4c[-1] + 10, sy4(260.22) + 2, "260,2 (+34,8%)", size=10.5, style="bold", fill=RED, anchor="lm")
    c.text(xs_4c[-1] + 10, sy4(192.39), "192,4 (+3,7%)", size=10.5, style="bold", fill=TEAL, anchor="lm")

    # Legend & takeaway below Panel A
    c.rect(ax0, 578, ax1, 694, fill="#F8FAFC", outline=BORDER, width=1.2, radius=8)
    lx = ax0 + 16
    for name, _, _, col, mk, _ in ppl_data:
        c.line(lx, 598, lx + 20, 598, fill=col, width=3.0)
        c.marker(lx + 10, 598, 4, kind=mk, fill=col)
        c.text(lx + 26, 598, name, size=11, style="semibold", fill=INK, anchor="lm")
        lx += 218
    c.text(ax0 + 16, 622, "• Khớp 1 phần (ngoại suy): từ 2K → 16K, Transformer++ vọt +34,8% (193 → 260 tail)", size=11, style="semibold", fill="#166534")
    c.text(ax0 + 16, 642, "  trong khi Titans MAL giữ phẳng 8K→16K (290 → 288, chỉ +7,6% so với 2K).", size=11, fill="#166534")
    c.text(ax0 + 16, 664, "• Ngược Bảng 1 / Hình 3: PPL MAL vẫn cao nhất ở mọi L và chưa giảm khi L tăng (15M tok).", size=11, style="semibold", fill="#991B1B")

    # Panel B: Bước 5 S-NIAH Zero-shot Vietnamese (2K..16K) vs Paper Table 2
    bx0, by0, bx1, by1 = 838, 150, 1524, 518
    c.rect(bx0, by0, bx1, by1, fill=PANEL_BG, outline=BORDER, width=1.2)
    c.text((bx0 + bx1) / 2, 110, "B. Bước 5 — S-NIAH zero-shot tiếng Việt (2K–16K) vs Paper Bảng 2", size=14.5, style="bold", fill=INK, anchor="mm")
    c.text((bx0 + bx1) / 2, 131, "Gộp 3 tác vụ pk/n/w (60 mẫu/L, 240 mẫu/mô hình, 4 ứng viên) • min_gap=1024 (> SWA 512)", size=11.2, style="italic", fill=MUTED, anchor="mm")
    c.vtext(784, (by0 + by1) / 2, "Độ chính xác rank_mean / EM (%)", size=11.2, style="semibold", fill=MUTED)

    xlabs_5 = ["2K", "4K", "8K", "16K"]
    xs_5 = [bx0 + 56 + i * (bx1 - bx0 - 150) / 3 for i in range(4)]

    for yv in [0, 25, 50, 75, 100]:
        py = by1 - (yv / 100) * (by1 - by0)
        c.line(bx0, py, bx1, py, fill=AMBER if yv == 25 else GRID, width=1.6 if yv == 25 else 1, dashed=(yv == 25))
        c.text(bx0 - 8, py, f"{yv}%", size=11, fill=AMBER if yv == 25 else MUTED, anchor="rm")
    c.text(bx0 + 14, by1 - 0.25 * (by1 - by0) + 10, "Đoán mò 4 chọn 1 (25%)", size=10.2, style="bold", fill="#B45309", anchor="lt")

    for x, lbl in zip(xs_5, xlabs_5):
        c.line(x, by0, x, by1, fill=GRID, width=1, dashed=True)
        c.text(x, by1 + 12, lbl, size=11.5, style="semibold", fill=INK, anchor="mt")
    c.text((bx0 + bx1) / 2, by1 + 34, "Độ dài ngữ cảnh L (token)", size=11.2, style="semibold", fill=MUTED, anchor="mt")

    b5_series = [
        ("Paper Bảng 2: Titans MAL (S-NIAH-N, EM)", [99.8, 98.1, 96.8, 96.4], GREEN, "diamond", True),
        ("Bước 5: Titans MAL — rank_mean (TB 30,0%)", [33.3, 20.0, 36.7, 30.0], BLUE, "circle", False),
        ("Bước 5: Transformer++ — rank_mean (TB 27,9%)", [28.3, 23.3, 36.7, 23.3], VIOLET, "triangle", False),
        ("Bước 5: SWA mù kim — rank_mean (TB 27,9%)", [30.0, 20.0, 38.3, 23.3], SLATE, "square", True),
        ("Bước 5: Cả 3 mô hình — Exact Match (0,0%)", [0.0, 0.0, 0.0, 0.0], RED, "cross", False),
    ]
    for name, vals, col, mk, dsh in b5_series:
        pts = [(x, by1 - (v / 100) * (by1 - by0)) for x, v in zip(xs_5, vals)]
        c.polyline(pts, fill=col, width=2.8, dashed=dsh)
        for px, py in pts:
            c.marker(px, py, 4.8, kind=mk, fill=col)

    c.text(xs_5[-1] + 10, by1 - 0.964 * (by1 - by0), "96,4%", size=10.5, style="bold", fill=GREEN, anchor="lm")
    c.text(xs_5[-1] + 10, by1 - 0.300 * (by1 - by0) - 4, "30,0%", size=10.5, style="bold", fill=BLUE, anchor="lm")
    c.text(xs_5[-1] + 10, by1 - 0.233 * (by1 - by0) + 6, "23,3%", size=10.5, style="bold", fill=VIOLET, anchor="lm")
    c.text(xs_5[-1] + 10, by1 - 0.000 * (by1 - by0) - 8, "0,0% EM", size=10.5, style="bold", fill=RED, anchor="lm")

    # Legend & conclusion box below Panel B
    c.rect(bx0, 578, bx1, 694, fill="#FEF2F2", outline=RED, width=1.2, radius=8)
    for idx, (name, _, col, mk, dsh) in enumerate(b5_series[:4]):
        ci, ri = idx % 2, idx // 2
        lx = bx0 + 14 + ci * 340
        ly = 595 + ri * 22
        c.line(lx, ly, lx + 18, ly, fill=col, width=2.6, dashed=dsh)
        c.marker(lx + 9, ly, 3.8, kind=mk, fill=col)
        c.text(lx + 24, ly, name, size=10.2, style="semibold", fill=INK, anchor="lm")
    c.text(bx0 + 14, 642, "• Kết luận B5: Cả 3 mô hình đều EM=0%, rank≈25–30% (MAL vs SWA: +2,1% CI [−3,3%, +7,5%]).", size=10.8, style="bold", fill="#991B1B")
    c.text(bx0 + 14, 663, "• Kể cả Transformer++ (thấy kim ở 2K) cũng ~27,9% → 15M token chưa đủ hình thành zero-shot QA.", size=10.8, fill="#7F1D1D")

    c.footer("Nguồn: Paper Bảng 2 & result/roadmap/b4c_b5/{ppl_length.json, sniah_vi.json} (0 OOM tới 16K; clip_calls.soft = 0, hard = 285K & 2,09M).")
    c.save("fig09_b4c_b5_eval_vs_paper.png")


def main():
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07()
    make_fig08()
    make_fig09()
    print(f"\nHoàn tất 9 biểu đồ tại: {OUT_DIR}")


if __name__ == "__main__":
    main()
