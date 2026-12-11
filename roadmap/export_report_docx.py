"""Xuất báo cáo BAO_CAO_DOI_CHIEU_TITANS.md kèm toàn bộ 9 biểu đồ PNG sang file Word (.docx) trình bày đẹp.

Chạy:
    python roadmap/export_report_docx.py

Kết quả:
    BAO_CAO_DOI_CHIEU_TITANS.docx (thư mục gốc repo)
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "BAO_CAO_DOI_CHIEU_TITANS.md"
OUT_DOCX = ROOT / "BAO_CAO_DOI_CHIEU_TITANS.docx"

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"

COLOR_INK = RGBColor(0x0F, 0x17, 0x2A)
COLOR_MUTED = RGBColor(0x47, 0x55, 0x69)
COLOR_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
COLOR_NAVY = RGBColor(0x0F, 0x17, 0x2A)
COLOR_TEAL = RGBColor(0x0F, 0x76, 0x6E)


def clean_inline_math(text: str) -> str:
    """Chuyển các biểu thức LaTeX ngắn trong dấu $...$ sang Unicode gọn đẹp cho Word (dùng thay thế chuỗi thuần)."""
    replacements = [
        (r"\|r(\text{ctx}) - r(\text{rỗng})\| / \|r(\text{rỗng})\|", "‖r(ctx) − r(rỗng)‖ / ‖r(rỗng)‖"),
        (r"\|g\| \to 0", "‖g‖ → 0"),
        (r"\text{ctx}", "ctx"),
        (r"\text{rỗng}", "rỗng"),
        (r"\theta_t", "θ_t"),
        (r"\theta", "θ"),
        (r"\eta_t", "η_t"),
        (r"\eta", "η"),
        (r"\alpha_t", "α_t"),
        (r"\alpha", "α"),
        (r"\log P", "logP"),
        (r"\ln 10", "ln 10"),
        (r"\to", "→"),
        (r"\times", "×"),
        (r"\otimes", "⊗"),
        (r"\approx", "≈"),
        (r"\in", "∈"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\cdot", "·"),
        (r"\frac{c}{2}", "c/2"),
        (r"0{,}5", "0,5"),
        (r"31{,}7\%", "31,7%"),
        (r"70{,}0\%", "70,0%"),
        (r"16{,}5\%", "16,5%"),
        (r"41{,}3\%", "41,3%"),
        (r"\tanh", "tanh"),
        (r"\|", "‖"),
        (r"\%", "%"),
        (r"\,", " "),
        (r"{,}", ","),
    ]

    def _sub(m):
        s = m.group(1)
        for old, new in replacements:
            s = s.replace(old, new)
        return s

    return re.sub(r"\$([^$]+)\$", _sub, text)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="64748B"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_row_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def add_bottom_border(paragraph, color="CBD5E1", sz="8"):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


def add_left_callout_style(paragraph, fill="F8FAFC", border_color="2563EB"):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill}"/>'))
    pPr.append(parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:left w:val="single" w:sz="18" w:space="10" w:color="{border_color}"/>'
        f'  <w:top w:val="single" w:sz="4" w:space="6" w:color="E2E8F0"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="6" w:color="E2E8F0"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="8" w:color="E2E8F0"/>'
        f'</w:pBdr>'
    ))


def add_field(run, field_name: str):
    fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instrText = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>')
    fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fldChar3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


TOKEN_RE = re.compile(r"(\*\*(?:[^*]|\*(?!\*))+\*\*|\*[^*]+\*|`[^`]+`)")


def add_formatted_runs(p, text: str, base_size: float = 10.5, base_color: RGBColor = COLOR_INK,
                       base_bold: bool = False, base_italic: bool = False):
    text = clean_inline_math(text)
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            r.font.name = FONT_MAIN
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
            r.bold = base_bold
            r.italic = base_italic
        tok = m.group(0)
        if tok.startswith("**"):
            add_formatted_runs(p, tok[2:-2], base_size=base_size, base_color=base_color,
                               base_bold=True, base_italic=base_italic)
        elif tok.startswith("*"):
            add_formatted_runs(p, tok[1:-1], base_size=base_size, base_color=base_color,
                               base_bold=base_bold, base_italic=True)
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = FONT_MONO
            r.font.size = Pt(max(8.5, base_size - 1.0))
            r.font.color.rgb = COLOR_BLUE if base_color != RGBColor(0xFF, 0xFF, 0xFF) else base_color
            r.bold = base_bold
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = FONT_MAIN
        r.font.size = Pt(base_size)
        r.font.color.rgb = base_color
        r.bold = base_bold
        r.italic = base_italic


def build_docx():
    doc = Document()

    # Page layout: A4 with clean margins
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        sec.different_first_page_header_footer = True

        # Running header
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("Báo cáo đối chiếu thực nghiệm với Paper Titans (NeurIPS 2025)")
        hr.font.name = FONT_MAIN
        hr.font.size = Pt(8.5)
        hr.font.italic = True
        hr.font.color.rgb = COLOR_MUTED

        # Running footer with page numbers
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for txt, fld in [("Trang ", None), ("", "PAGE"), (" / ", None), ("", "NUMPAGES")]:
            fr = fp.add_run(txt)
            fr.font.name = FONT_MAIN
            fr.font.size = Pt(8.5)
            fr.font.color.rgb = COLOR_MUTED
            if fld:
                add_field(fr, fld)

    # Normal style defaults
    normal = doc.styles["Normal"]
    normal.font.name = FONT_MAIN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = COLOR_INK

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    fig_counter = 0
    meta_block: list[str] = []
    in_title_meta = False

    def flush_meta():
        nonlocal meta_block
        if not meta_block:
            return
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(10)
        p.paragraph_format.line_spacing = 1.25
        add_left_callout_style(p, fill="EFF6FF", border_color="2563EB")
        for idx, ml in enumerate(meta_block):
            if idx > 0:
                p.add_run("\n")
            add_formatted_runs(p, ml.rstrip(" "), base_size=9.5, base_color=COLOR_MUTED)
        meta_block = []

    while i < len(lines):
        raw = lines[i]
        s = raw.strip()

        # Blank line
        if not s:
            if in_title_meta and meta_block:
                flush_meta()
                in_title_meta = False
            i += 1
            continue

        # Horizontal rule
        if s == "---":
            if in_title_meta:
                flush_meta()
                in_title_meta = False
            i += 1
            continue

        # H1 Title
        if s.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(s[2:].strip())
            r.font.name = FONT_MAIN
            r.font.size = Pt(20)
            r.font.bold = True
            r.font.color.rgb = COLOR_NAVY
            add_bottom_border(p, color="2563EB", sz="16")
            in_title_meta = True
            i += 1
            continue

        # Metadata lines immediately under H1
        if in_title_meta and s.startswith("*") and not s.startswith("**"):
            meta_block.append(s)
            i += 1
            continue
        elif in_title_meta:
            flush_meta()
            in_title_meta = False

        # H2
        if s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, s[3:].strip(), base_size=14, base_color=COLOR_BLUE, base_bold=True)
            add_bottom_border(p, color="DBEAFE", sz="8")
            i += 1
            continue

        # H3
        if s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(11)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, s[4:].strip(), base_size=12, base_color=COLOR_NAVY, base_bold=True)
            i += 1
            continue

        # H4
        if s.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, s[5:].strip(), base_size=10.8, base_color=COLOR_TEAL, base_bold=True)
            i += 1
            continue

        # Image: ![alt](rel_path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            alt, rel = m_img.groups()
            img_path = ROOT / rel
            if img_path.exists():
                is_paper = img_path.name.startswith("paper_")
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Inches(6.25 if is_paper else 6.72))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(8)
                if is_paper:
                    add_formatted_runs(p_cap, f"*[Ảnh gốc từ Paper Titans (NeurIPS 2025)] {alt}*", base_size=9.0, base_color=COLOR_BLUE)
                else:
                    fig_counter += 1
                    m_fnum = re.search(r"fig0?(\d+)", img_path.name)
                    fnum = int(m_fnum.group(1)) if m_fnum else fig_counter
                    add_formatted_runs(p_cap, f"*Hình {fnum}: {alt}*", base_size=9.2, base_color=COLOR_MUTED)
            i += 1
            continue

        # Code block
        if s.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            add_left_callout_style(p, fill="F1F5F9", border_color="64748B")
            r = p.add_run("\n".join(code_lines))
            r.font.name = FONT_MONO
            r.font.size = Pt(9.2)
            r.font.color.rgb = COLOR_INK
            continue

        # Markdown table
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            # Parse header, alignments, body rows
            def split_row(rline):
                return [c.strip() for c in rline.strip("|").split("|")]

            headers = split_row(tbl_lines[0])
            align_spec = split_row(tbl_lines[1])
            aligns = []
            for a in align_spec:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif a.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    aligns.append(WD_ALIGN_PARAGRAPH.LEFT)

            body_rows = [split_row(r) for r in tbl_lines[2:]]
            ncols = len(headers)
            tbl = doc.add_table(rows=1 + len(body_rows), cols=ncols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = True
            set_table_borders(tbl)

            # Font size scales gently with column count
            cell_font = 8.4 if ncols >= 7 else (8.8 if ncols >= 6 else 9.2)

            # Header row
            hdr_row = tbl.rows[0]
            set_row_repeat_header(hdr_row)
            set_row_cant_split(hdr_row)
            for ci, htxt in enumerate(headers):
                cell = hdr_row.cells[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_shading(cell, "0F172A")
                set_cell_margins(cell, top=85, bottom=85, left=80, right=80)
                p = cell.paragraphs[0]
                p.alignment = aligns[ci] if ci < len(aligns) else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                add_formatted_runs(p, htxt, base_size=cell_font, base_color=RGBColor(0xFF, 0xFF, 0xFF), base_bold=True)

            # Body rows
            for ri, brow in enumerate(body_rows):
                row = tbl.rows[ri + 1]
                set_row_cant_split(row)
                bg = "FFFFFF" if ri % 2 == 0 else "F8FAFC"
                for ci in range(ncols):
                    txt = brow[ci] if ci < len(brow) else ""
                    cell = row.cells[ci]
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    set_cell_shading(cell, bg)
                    set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
                    p = cell.paragraphs[0]
                    p.alignment = aligns[ci] if ci < len(aligns) else WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.15
                    add_formatted_runs(p, txt, base_size=cell_font, base_color=COLOR_INK)

            # Spacer after table
            sp = doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(4)
            continue

        # Bullet item (- ... or   1. ...)
        m_subnum = re.match(r"^(\s+)(\d+)\.\s+(.*)$", raw)
        m_num = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m_subnum:
            _, num, body = m_subnum.groups()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.45)
            p.paragraph_format.first_line_indent = Inches(-0.2)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.2
            add_formatted_runs(p, f"**{num}.** {body}", base_size=10.0)
            i += 1
            continue
        if s.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.first_line_indent = Inches(-0.15)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.2
            add_formatted_runs(p, f"•  {s[2:]}", base_size=10.2)
            i += 1
            continue
        if m_num:
            num, body = m_num.groups()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.2
            add_formatted_runs(p, f"**{num}.** {body}", base_size=10.2)
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.22
        add_formatted_runs(p, s, base_size=10.3)
        i += 1

    doc.save(OUT_DOCX)
    print(f"Đã xuất file Word: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB, {fig_counter} hình)")


if __name__ == "__main__":
    build_docx()
