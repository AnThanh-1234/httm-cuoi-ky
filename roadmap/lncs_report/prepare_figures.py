"""Tạo 4 hình minh họa chuẩn Springer LNCS (khổ rộng 12,2 cm) hoàn toàn từ mã và JSON trong roadmap/.

- Hình 1: Đường cong toán học softclamp_grad_norm vs cắt norm cứng + sơ đồ 3 biến thể MAC/MAG/MAL.
- Hình 2: % cải thiện/suy giảm PPL@4K & PPL@8K so với LMM (đọc trực tiếp từ result/roadmap/b3_v3/ablation_lm_v3.json).
- Hình 3: Truy xuất S-NIAH-PK và S-NIAH-N 1K–16K (đọc trực tiếp từ result/roadmap/b3/ablation_merged.json).
- Hình 4: Benchmark MAD 6 tác vụ + Trung bình (đọc trực tiếp từ result/roadmap/b3b_v2/mad_v2.json).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "result" / "roadmap"
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    if bold and italic:
        candidates = ["segoeuiz.ttf", "arialbi.ttf"]
    elif bold:
        candidates = ["segoeuib.ttf", "arialbd.ttf"]
    elif italic:
        candidates = ["segoeuii.ttf", "ariali.ttf"]
    else:
        candidates = ["segoeui.ttf", "arial.ttf"]
    for name in candidates:
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def draw_dashed_line(draw: ImageDraw.ImageDraw, pts, fill, width=4, dash=14, gap=9):
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist == 0:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + dash, dist)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                fill=fill,
                width=width,
            )
            pos += dash + gap


def draw_arrow(draw: ImageDraw.ImageDraw, x0, y0, x1, y1, fill="#334155", width=3, head=11):
    draw.line([(x0, y0), (x1, y1)], fill=fill, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    p1 = (x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
    p2 = (x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
    draw.polygon([(x1, y1), p1, p2], fill=fill)


def draw_box(draw, xy, text, fill, outline, font, text_color="#0F172A", radius=10):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=2)
    lines = text.split("\n")
    x0, y0, x1, y1 = xy
    hs = [draw.textbbox((0, 0), ln, font=font)[3] - draw.textbbox((0, 0), ln, font=font)[1] for ln in lines]
    total_h = sum(hs) + (len(lines) - 1) * 5
    cy = y0 + (y1 - y0 - total_h) / 2
    for ln, lh in zip(lines, hs):
        bb = draw.textbbox((0, 0), ln, font=font)
        cx = x0 + (x1 - x0 - (bb[2] - bb[0])) / 2
        draw.text((cx, cy - bb[1]), ln, fill=text_color, font=font)
        cy += lh + 5


def fmt_vi(val: float, dec: int = 1, signed: bool = False) -> str:
    s = f"{val:+.{dec}f}" if signed else f"{val:.{dec}f}"
    return s.replace(".", ",").replace("-", "−")


# ------------------------------------------------------------------------------
# HÌNH 1: Đường cong softclamp vs cắt norm cứng + Sơ đồ MAC / MAG / MAL
# ------------------------------------------------------------------------------
def build_fig1_softclamp_and_arch():
    W, H = 1600, 660
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_panel = load_font(23, bold=True)
    f_sub = load_font(17, italic=True)
    f_lbl = load_font(18, bold=True)
    f_sm = load_font(15)
    f_sm_b = load_font(15, bold=True)

    draw.text((38, 18), "A. Đường cong softclamp_grad_norm (c = 1,0)", fill="#0F172A", font=f_panel)
    draw.text((38, 48), "Khi ‖g‖ → 0, hàm thư viện trả về c/2 = 0,5 thay vì 0", fill="#475569", font=f_sub)

    px0, py0, px1, py1 = 115, 100, 735, 555
    x_max, y_max = 2.5, 1.2

    def to_xy(xv, yv):
        return (px0 + (xv / x_max) * (px1 - px0), py1 - (yv / y_max) * (py1 - py0))

    for yv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        _, yy = to_xy(0, yv)
        draw.line([(px0, yy), (px1, yy)], fill="#E2E8F0", width=2)
        lbl = fmt_vi(yv, 2)
        bb = draw.textbbox((0, 0), lbl, font=f_sm)
        draw.text((px0 - 14 - (bb[2] - bb[0]), yy - 10), lbl, fill="#475569", font=f_sm)

    for xv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx, _ = to_xy(xv, 0)
        draw.line([(xx, py0), (xx, py1)], fill="#E2E8F0", width=2)
        lbl = fmt_vi(xv, 1)
        bb = draw.textbbox((0, 0), lbl, font=f_sm)
        draw.text((xx - (bb[2] - bb[0]) / 2, py1 + 10), lbl, fill="#475569", font=f_sm)

    draw.line([(px0, py0), (px0, py1)], fill="#334155", width=3)
    draw.line([(px0, py1), (px1, py1)], fill="#334155", width=3)

    _, y_floor = to_xy(0, 0.5)
    draw.rectangle([(px0 + 2, y_floor), (to_xy(0.5, 0)[0], py1 - 2)], fill="#FEF2F2")

    xs = [i * x_max / 200 for i in range(201)]
    pts_soft = [to_xy(x, 0.5 * math.tanh(2.0 * x) + 0.5) for x in xs]
    pts_hard = [to_xy(x, min(x, 1.0)) for x in xs]
    draw_dashed_line(draw, pts_soft, fill="#DC2626", width=5, dash=14, gap=8)
    draw.line(pts_hard, fill="#0F766E", width=5)

    x_bug, y_bug = to_xy(0.0, 0.5)
    draw.ellipse([(x_bug - 8, y_bug - 8), (x_bug + 8, y_bug + 8)], fill="#DC2626", outline="white", width=2)
    x_zero, y_zero = to_xy(0.0, 0.0)
    draw.ellipse([(x_zero - 8, y_zero - 8), (x_zero + 8, y_zero + 8)], fill="#0F766E", outline="white", width=2)

    draw.rounded_rectangle([(px0 + 48, y_floor + 36), (px0 + 350, y_floor + 115)], radius=8, fill="#FFF1F2", outline="#FCA5A5", width=2)
    draw.text((px0 + 62, y_floor + 46), "Ngưỡng sàn c/2 = 0,5:", fill="#B91C1C", font=f_sm_b)
    draw.text((px0 + 62, y_floor + 69), "Gradient nhỏ (10⁻⁴) bị đẩy lên ~0,5", fill="#7F1D1D", font=f_sm)
    draw.text((px0 + 62, y_floor + 90), "→ làm mất tác dụng tốc độ ghi θ", fill="#7F1D1D", font=f_sm)
    draw_arrow(draw, px0 + 48, y_floor + 52, x_bug + 10, y_bug + 4, fill="#DC2626", width=3, head=10)

    lx, ly = px0 + 270, py0 + 18
    draw.rounded_rectangle([(lx, ly), (px1 - 10, ly + 86)], radius=8, fill="white", outline="#CBD5E1", width=2)
    draw_dashed_line(draw, [(lx + 14, ly + 26), (lx + 62, ly + 26)], fill="#DC2626", width=5, dash=10, gap=6)
    draw.text((lx + 72, ly + 15), "softclamp (titans-pytorch 0.6.0)", fill="#991B1B", font=f_sm_b)
    draw.line([(lx + 14, ly + 60), (lx + 62, ly + 60)], fill="#0F766E", width=5)
    draw.text((lx + 72, ly + 49), "Cắt norm cứng (bản vá nhóm)", fill="#0F766E", font=f_sm_b)

    draw.text((px0 + 175, py1 + 42), "Chuẩn gradient đầu vào ‖g‖", fill="#0F172A", font=f_lbl)
    draw.text((20, py0 - 2), "‖g̃‖", fill="#0F172A", font=f_lbl)

    draw.line([(790, 20), (790, H - 20)], fill="#E2E8F0", width=2)

    draw.text((825, 18), "B. Ba kiến trúc tích hợp Titans & chuẩn hóa nhóm", fill="#0F172A", font=f_panel)
    draw.text((825, 48), "Cùng khung LM: Conv1D sau chiếu q, k, v + bản vá cắt norm cứng", fill="#475569", font=f_sub)

    y_mac = 105
    draw.rounded_rectangle([(825, y_mac), (1565, y_mac + 155)], radius=12, fill="#F8FAFC", outline="#CBD5E1", width=2)
    draw.text((842, y_mac + 10), "1. MAC (Memory as a Context — tự cài chuẩn Hình 2)", fill="#1D4ED8", font=f_lbl)
    draw_box(draw, (845, y_mac + 52, 935, y_mac + 122), "x_t\n(chunk)", "#EFF6FF", "#93C5FD", f_sm_b)
    draw_box(draw, (965, y_mac + 48, 1110, y_mac + 126), "LMM (Conv qkv\n+ Cắt cứng)\nTruy xuất h_t", "#CCFBF1", "#0F766E", f_sm_b, "#0F766E")
    draw_box(draw, (1140, y_mac + 48, 1345, y_mac + 126), "Attention khối\n[P ‖ h_t ‖ S^(t)]\n(RoPE + Nhân quả)", "#DBEAFE", "#1D4ED8", f_sm_b, "#1E3A8A")
    draw_box(draw, (1375, y_mac + 52, 1545, y_mac + 122), "Cổng đầu ra\no_t = y_t × M(y_t)", "#EDE9FE", "#6D28D9", f_sm_b, "#4C1D95")
    draw_arrow(draw, 935, y_mac + 87, 965, y_mac + 87)
    draw_arrow(draw, 1110, y_mac + 87, 1140, y_mac + 87)
    draw_arrow(draw, 1345, y_mac + 87, 1375, y_mac + 87)

    y_mag = 285
    draw.rounded_rectangle([(825, y_mag), (1565, y_mag + 155)], radius=12, fill="#F8FAFC", outline="#CBD5E1", width=2)
    draw.text((842, y_mag + 10), "2. MAG (Memory as a Gate — hai nhánh song song)", fill="#0F766E", font=f_lbl)
    draw_box(draw, (845, y_mag + 55, 955, y_mag + 120), "[P ‖ x]\nđầu vào", "#EFF6FF", "#93C5FD", f_sm_b)
    draw_box(draw, (995, y_mag + 42, 1295, y_mag + 84), "Nhánh 1: SW-Attn* (cửa sổ W)", "#DBEAFE", "#1D4ED8", f_sm_b, "#1E3A8A")
    draw_box(draw, (995, y_mag + 94, 1295, y_mag + 136), "Nhánh 2: LMM (Conv qkv, Cắt cứng)", "#CCFBF1", "#0F766E", f_sm_b, "#0F766E")
    draw_box(draw, (1345, y_mag + 55, 1545, y_mag + 120), "Cổng kết hợp\no = SW-Attn* × M", "#EDE9FE", "#6D28D9", f_sm_b, "#4C1D95")
    draw_arrow(draw, 955, y_mag + 78, 995, y_mag + 63)
    draw_arrow(draw, 955, y_mag + 96, 995, y_mag + 115)
    draw_arrow(draw, 1295, y_mag + 63, 1345, y_mag + 78)
    draw_arrow(draw, 1295, y_mag + 115, 1345, y_mag + 96)

    y_mal = 465
    draw.rounded_rectangle([(825, y_mal), (1565, y_mal + 155)], radius=12, fill="#F8FAFC", outline="#CBD5E1", width=2)
    draw.text((842, y_mal + 10), "3. MAL (Memory as a Layer — xếp tầng tuần tự)", fill="#0369A1", font=f_lbl)
    draw_box(draw, (845, y_mal + 52, 955, y_mal + 122), "[P ‖ x]\nđầu vào", "#EFF6FF", "#93C5FD", f_sm_b)
    draw_box(draw, (995, y_mal + 48, 1235, y_mal + 126), "Tầng 1: LMM\n(Conv qkv + Cắt cứng)\ny = M([P ‖ x])", "#CCFBF1", "#0F766E", f_sm_b, "#0F766E")
    draw_box(draw, (1275, y_mal + 52, 1455, y_mal + 122), "Tầng 2: SW-Attn\no = SW-Attn(y)", "#DBEAFE", "#1D4ED8", f_sm_b, "#1E3A8A")
    draw_box(draw, (1485, y_mal + 62, 1545, y_mal + 112), "o_t", "#EDE9FE", "#6D28D9", f_sm_b, "#4C1D95")
    draw_arrow(draw, 955, y_mal + 87, 995, y_mal + 87)
    draw_arrow(draw, 1235, y_mal + 87, 1275, y_mal + 87)
    draw_arrow(draw, 1455, y_mal + 87, 1485, y_mal + 87)

    out = OUT_DIR / "fig1_softclamp_and_arch.png"
    img.save(out, dpi=(300, 300))
    print("Saved", out)


# ------------------------------------------------------------------------------
# HÌNH 2: Ablation Bước 3 v3 (chỉ số liệu của nhóm: 4K và 8K)
# ------------------------------------------------------------------------------
def build_fig2_b3_ablation_ours():
    d = json.load(open(RES_DIR / "b3_v3" / "ablation_lm_v3.json", encoding="utf-8"))
    by_v = {r["variant"]: r for r in d["summary"]}

    order = [
        ("mac_lm", "+Attn (MAC)", "hybrid"),
        ("mal", "+Attn (MAL)", "hybrid"),
        ("mag", "+Attn (MAG)", "hybrid"),
        ("lmm", "LMM đầy đủ (gốc)", "base"),
        ("lmm_nodecay", "w/o Weight Decay", "minor"),
        ("lmm_nopersist", "w/o Persistent Mem", "minor"),
        ("lmm_nomom", "w/o Momentum", "ablation"),
        ("lmm_linear", "Linear Memory (L=1)", "ablation"),
        ("lmm_noconv", "w/o Convolution (qkv)", "ablation"),
        ("swa", "SWA (W=256) [đối chứng]", "baseline"),
        ("ttt_lmm", "TTT-Linear [đối chứng]", "baseline"),
        ("transformer", "Transformer++ [đối chứng]", "baseline"),
    ]

    W, H = 1520, 760
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_title = load_font(22, bold=True)
    f_sub = load_font(16, italic=True)
    f_lbl = load_font(17, bold=True)
    f_row = load_font(17)
    f_row_b = load_font(17, bold=True)
    f_val = load_font(15, bold=True)
    f_sm = load_font(15)

    draw.text((34, 14), "Mức cải thiện (+) / suy giảm (−) Perplexity so với gốc LMM tại 4K và 8K", fill="#0F172A", font=f_title)
    draw.text((34, 44), "Bước 3 v3: d = 128, 2 lớp, 15M token, W = 256, mem_batch = 16, conv qkv, 1 seed (gốc LMM: 215,30 @4K; 259,15 @8K)", fill="#475569", font=f_sub)

    x0, x1 = 365, 1480
    y0, y1 = 104, 650
    vmin, vmax = -15.0, 17.5

    def x_of(val: float) -> float:
        return x0 + ((val - vmin) / (vmax - vmin)) * (x1 - x0)

    xz = x_of(0.0)

    # Vertical grid
    for tv in [-15, -10, -5, 0, 5, 10, 15]:
        xx = x_of(tv)
        draw.line([(xx, y0 - 6), (xx, y1)], fill="#CBD5E1" if tv != 0 else "#0F172A", width=3 if tv == 0 else 2)
        lbl = f"{tv:+d}%" if tv != 0 else "0%"
        bb = draw.textbbox((0, 0), lbl, font=f_sm)
        draw.text((xx - (bb[2] - bb[0]) / 2, y1 + 8), lbl, fill="#334155", font=f_sm)

    # Band +-2% noise zone
    draw.rectangle([(x_of(-2.0), y0), (x_of(2.0), y1)], fill="#F8FAFC")
    draw.line([(xz, y0 - 6), (xz, y1)], fill="#0F172A", width=3)

    draw.text((x_of(-8.5) - 65, y0 - 28), "← Kém hơn LMM (PPL cao hơn)", fill="#B91C1C", font=f_sm)
    draw.text((x_of(6.5) - 70, y0 - 28), "Tốt hơn LMM (PPL thấp hơn) →", fill="#0F766E", font=f_sm)

    row_h = (y1 - y0) / len(order)
    for idx, (vk, label, grp) in enumerate(order):
        cy = y0 + (idx + 0.5) * row_h
        if idx > 0:
            draw.line([(34, y0 + idx * row_h), (x1, y0 + idx * row_h)], fill="#F1F5F9", width=1)

        is_bold = grp in ("hybrid", "base")
        font_r = f_row_b if is_bold else f_row
        col_r = "#0F766E" if grp == "hybrid" else ("#1D4ED8" if grp == "base" else "#1E293B")
        bb = draw.textbbox((0, 0), label, font=font_r)
        draw.text((x0 - 16 - (bb[2] - bb[0]), cy - (bb[3] - bb[1]) / 2 - bb[1]), label, fill=col_r, font=font_r)

        if grp == "base":
            draw.text((xz + 10, cy - 10), "Gốc 0% (215,30 @4K · 259,15 @8K)", fill="#1D4ED8", font=f_val)
            continue

        r = by_v[vk]["by_len"]
        g4 = r["4096"]["pct_gain_all"]
        g8 = r["8192"]["pct_gain_all"]
        p4 = r["4096"]["ppl_all"]
        p8 = r["8192"]["ppl_all"]

        c4 = "#0F766E" if grp == "hybrid" else ("#D97706" if grp == "minor" else ("#DC2626" if grp == "ablation" else "#475569"))
        c8 = "#5EEAD4" if grp == "hybrid" else ("#FCD34D" if grp == "minor" else ("#FCA5A5" if grp == "ablation" else "#94A3B8"))

        bh = 14
        # Bar 4K (upper)
        xa, xb = sorted([xz, x_of(g4)])
        draw.rounded_rectangle([(xa, cy - bh - 1), (xb, cy - 1)], radius=3, fill=c4)
        # Bar 8K (lower)
        xa8, xb8 = sorted([xz, x_of(g8)])
        draw.rounded_rectangle([(xa8, cy + 1), (xb8, cy + bh + 1)], radius=3, fill=c8)

        # Value annotation (2 chữ số thập phân cho PPL khớp tuyệt đối Bảng 4)
        s_txt = f"4K: {fmt_vi(g4, 1, True)}% ({fmt_vi(p4, 2)}) | 8K: {fmt_vi(g8, 1, True)}%"
        bb_t = draw.textbbox((0, 0), s_txt, font=f_val)
        if max(g4, g8) >= 0 and min(g4, g8) >= -1.0:
            tx = max(x_of(g4), x_of(g8)) + 8
            if tx + (bb_t[2] - bb_t[0]) > W - 15:
                tx = W - 15 - (bb_t[2] - bb_t[0])
            draw.text((tx, cy - 9), s_txt, fill=c4, font=f_val)
        else:
            tx = min(x_of(g4), x_of(g8)) - 8 - (bb_t[2] - bb_t[0])
            if tx < x0 + 4:
                tx = xz + 10
            draw.text((tx, cy - 9), s_txt, fill=c4, font=f_val)

    # Legend at bottom
    ly = y1 + 44
    draw.text((x0 + 270, y1 + 32), "Mức thay đổi PPL so với LMM (%) — dải xám nhạt: vùng ±2%", fill="#334155", font=f_lbl)
    ly = y1 + 66
    items = [
        ("Đậm: 4K token | Nhạt: 8K token", "#0F766E", 34),
        ("Titans hybrid (MAC/MAL/MAG)", "#0F766E", 340),
        ("Bỏ thành phần giảm đúng chiều", "#DC2626", 650),
        ("Chênh lệch nhỏ <2% (ngược nhẹ)", "#D97706", 965),
        ("Đối chứng", "#475569", 1290),
    ]
    for txt, col, lx in items:
        draw.rectangle([(lx, ly + 2), (lx + 18, ly + 18)], fill=col)
        draw.text((lx + 24, ly), txt, fill="#1E293B", font=f_sm)

    out = OUT_DIR / "fig2_b3_ablation_ours.png"
    img.save(out, dpi=(300, 300))
    print("Saved", out)


# ------------------------------------------------------------------------------
# HÌNH 3: S-NIAH 1K–16K (chỉ số liệu của nhóm từ b3/ablation_merged.json)
# ------------------------------------------------------------------------------
def build_fig3_sniah_ours():
    d = json.load(open(RES_DIR / "b3" / "ablation_merged.json", encoding="utf-8"))
    lens = [1024, 2048, 4096, 8192, 16384]
    llabs = ["1K", "2K", "4K", "8K", "16K"]

    def get_curve(variant: str, task: str):
        raw_v = d["raw"][variant]["0"]
        return [100.0 * sum(raw_v[f"{task}@{L}"]) / len(raw_v[f"{task}@{L}"]) for L in lens]

    models = [
        ("mal", "Titans (MAL)", "#0F766E", False),
        ("lmm", "Titans (LMM)", "#1D4ED8", False),
        ("mag", "Titans (MAG)", "#0891B2", False),
        ("ttt_lmm", "TTT-Linear", "#EA580C", True),
        ("swa", "SWA (W=64)", "#64748B", True),
    ]

    W, H = 1520, 620
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_panel = load_font(21, bold=True)
    f_sub = load_font(16, italic=True)
    f_lbl = load_font(17, bold=True)
    f_sm = load_font(15)
    f_sm_b = load_font(15, bold=True)

    panels = [
        ("A. S-NIAH-PK (truy xuất passkey)", "pk", 95, 720),
        ("B. S-NIAH-N (số trong nhiễu)", "n", 855, 1480),
    ]
    py0, py1 = 95, 485

    for title, task, px0, px1 in panels:
        draw.text((px0, 16), title, fill="#0F172A", font=f_panel)
        draw.text((px0, 46), "Huấn luyện ≤ 4K (1.500 bước, 1 seed, 200 mẫu/ô) → Ngoại suy 8K–16K", fill="#475569", font=f_sub)

        xs = [px0 + 45 + i * ((px1 - px0 - 95) / 4) for i in range(5)]
        # OOD shaded area (> 4K)
        x_ood = (xs[2] + xs[3]) / 2
        draw.rectangle([(x_ood, py0), (px1, py1)], fill="#FFF7ED")
        draw_dashed_line(draw, [(x_ood, py0), (x_ood, py1)], fill="#D97706", width=3, dash=10, gap=6)
        draw.text((x_ood + 10, py1 - 44), "Vùng ngoại suy (>4K)", fill="#B45309", font=f_sm_b)

        for yv in [0, 25, 50, 75, 100]:
            yy = py1 - (yv / 100.0) * (py1 - py0)
            draw.line([(px0, yy), (px1, yy)], fill="#E2E8F0", width=2)
            lbl = f"{yv}%"
            bb = draw.textbbox((0, 0), lbl, font=f_sm)
            draw.text((px0 - 12 - (bb[2] - bb[0]), yy - 10), lbl, fill="#475569", font=f_sm)

        draw.line([(px0, py0), (px0, py1)], fill="#334155", width=3)
        draw.line([(px0, py1), (px1, py1)], fill="#334155", width=3)

        for ln, xx in zip(llabs, xs):
            bb = draw.textbbox((0, 0), ln, font=f_sm_b)
            draw.text((xx - (bb[2] - bb[0]) / 2, py1 + 10), ln, fill="#0F172A", font=f_sm_b)
        draw.text((px0 + (px1 - px0) / 2 - 110, py1 + 36), "Độ dài ngữ cảnh (token)", fill="#0F172A", font=f_lbl)

        for mk, mname, col, dashed in models:
            vals = get_curve(mk, task)
            pts = [(x, py1 - (v / 100.0) * (py1 - py0)) for x, v in zip(xs, vals)]
            if dashed:
                draw_dashed_line(draw, pts, fill=col, width=4, dash=12, gap=7)
            else:
                draw.line(pts, fill=col, width=5)
            for x, y in pts:
                draw.ellipse([(x - 6, y - 6), (x + 6, y + 6)], fill=col, outline="white", width=2)

            # Label end value at 16K cleanly
            end_x, end_y = pts[-1]
            v16 = vals[-1]
            dy = -10
            if task == "pk" and mk == "lmm":
                dy = 6
            elif task == "pk" and mk == "mag":
                dy = -22
            elif task == "n" and mk == "mag":
                dy = -24
            elif task == "n" and mk == "ttt_lmm":
                dy = -10
            if mk != "swa":
                draw.text((end_x + 8, end_y + dy), f"{fmt_vi(v16, 1 if v16 % 1 else 0)}%", fill=col, font=f_sm_b)

    # Shared legend at bottom
    ly = 568
    lx = 165
    for mk, mname, col, dashed in models:
        if dashed:
            draw_dashed_line(draw, [(lx, ly + 10), (lx + 42, ly + 10)], fill=col, width=4, dash=9, gap=5)
        else:
            draw.line([(lx, ly + 10), (lx + 42, ly + 10)], fill=col, width=5)
        draw.text((lx + 50, ly), mname, fill="#0F172A", font=f_lbl)
        lx += 245

    out = OUT_DIR / "fig3_sniah_ours.png"
    img.save(out, dpi=(300, 300))
    print("Saved", out)


# ------------------------------------------------------------------------------
# HÌNH 4: MAD Benchmark v2 (chỉ số liệu của nhóm từ b3b_v2/mad_v2.json — Transformer = 52,2%!)
# ------------------------------------------------------------------------------
def build_fig4_mad_ours():
    d = json.load(open(RES_DIR / "b3b_v2" / "mad_v2.json", encoding="utf-8"))
    s = d["summary"]
    tasks = [
        ("compression", "Compression"),
        ("in_context_recall", "In-Context\nRecall"),
        ("noisy_recall", "Noisy\nRecall"),
        ("fuzzy_recall", "Fuzzy\nRecall"),
        ("selective_copy", "Selective\nCopy"),
        ("memorization", "Memorization"),
        ("__mean__", "Trung bình\n6 tác vụ"),
    ]
    models = [
        ("mal", "Titans (MAL)", "#0F766E"),
        ("ttt_lmm", "TTT-Linear", "#EA580C"),
        ("lmm", "Titans (LMM)", "#1D4ED8"),
        ("swa", "SWA (W=16)", "#64748B"),
        ("transformer", "Transformer*", "#7C3AED"),
    ]

    W, H = 1600, 620
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_title = load_font(22, bold=True)
    f_sub = load_font(16, italic=True)
    f_lbl = load_font(16, bold=True)
    f_sm = load_font(14)
    f_val = load_font(12, bold=True)

    draw.text((38, 14), "Độ chính xác (%) trên 6 tác vụ benchmark MAD và trung bình tổng hợp", fill="#0F172A", font=f_title)
    draw.text((38, 44), "Bước 3b v2: d = 128, 2 lớp, chunk = 4/8, conv qkv, 2.200 bước, 2 seed (cùng ngân sách & siêu tham số cho cả 5 mô hình)", fill="#475569", font=f_sub)

    px0, py0, px1, py1 = 92, 98, 1565, 475
    for yv in [0, 25, 50, 75, 100]:
        yy = py1 - (yv / 100.0) * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill="#E2E8F0", width=2)
        lbl = f"{yv}%"
        bb = draw.textbbox((0, 0), lbl, font=f_sm)
        draw.text((px0 - 10 - (bb[2] - bb[0]), yy - 9), lbl, fill="#475569", font=f_sm)

    draw.line([(px0, py0), (px0, py1)], fill="#334155", width=3)
    draw.line([(px0, py1), (px1, py1)], fill="#334155", width=3)

    gw = (px1 - px0) / len(tasks)
    # Highlight mean column background
    draw.rectangle([(px0 + 6 * gw + 4, py0), (px1, py1 - 2)], fill="#F8FAFC")
    draw.line([(px0 + 6 * gw + 2, py0), (px0 + 6 * gw + 2, py1)], fill="#94A3B8", width=2)

    bw = 30
    gap = 6
    total_bw = len(models) * bw + (len(models) - 1) * gap

    for gi, (tk, tlab) in enumerate(tasks):
        gx = px0 + (gi + 0.5) * gw
        active_models = [m for m in models if not (tk == "__mean__" and m[0] == "transformer")]
        cur_total_bw = len(active_models) * bw + (len(active_models) - 1) * gap
        bx_start = gx - cur_total_bw / 2
        for mi, (mk, _, col) in enumerate(active_models):
            if tk == "__mean__":
                val = 100.0 * sum(s[t][mk]["acc"] for t, _ in tasks[:-1]) / 6.0
            else:
                val = 100.0 * s[tk][mk]["acc"]
            bh = (val / 100.0) * (py1 - py0)
            x_l = bx_start + mi * (bw + gap)
            draw.rounded_rectangle([(x_l, py1 - bh), (x_l + bw, py1)], radius=3, fill=col)

            # Hiển thị 1 chữ số thập phân khớp tuyệt đối Bảng 6 (100,0 ghi gọn 100)
            vt = "100" if val >= 99.95 else f"{val:.1f}".replace(".", ",")
            bb = draw.textbbox((0, 0), vt, font=f_val)
            draw.text((x_l + bw / 2 - (bb[2] - bb[0]) / 2, py1 - bh - 17), vt, fill=col, font=f_val)

        # Task label
        for li, ln in enumerate(tlab.split("\n")):
            bb = draw.textbbox((0, 0), ln, font=f_lbl)
            draw.text((gx - (bb[2] - bb[0]) / 2, py1 + 10 + li * 20), ln, fill="#0F172A", font=f_lbl)

    # Legend
    ly = 548
    lx = 150
    for mk, mname, col in models:
        draw.rectangle([(lx, ly + 2), (lx + 22, ly + 18)], fill=col)
        draw.text((lx + 30, ly), mname, fill="#0F172A", font=f_lbl)
        lx += 245
    draw.text((38, 586), "*Transformer chưa hội tụ trên In-Context Recall (18,4%) & Noisy Recall (14,7%) ở 2.200 bước nên không đưa vào cột Trung bình.", fill="#64748B", font=f_sm)

    out = OUT_DIR / "fig4_mad_ours.png"
    img.save(out, dpi=(300, 300))
    print("Saved", out)


if __name__ == "__main__":
    build_fig1_softclamp_and_arch()
    build_fig2_b3_ablation_ours()
    build_fig3_sniah_ours()
    build_fig4_mad_ours()
