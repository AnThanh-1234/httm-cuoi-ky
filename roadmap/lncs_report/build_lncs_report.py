"""Sinh báo cáo khoa học định dạng Springer LNCS (kế thừa nguyên bản splnproc2510.docm)
theo cấu trúc IMRaD, sử dụng DUY NHẤT dữ liệu thực nghiệm mới nhất trong thư mục roadmap/
và result/roadmap/ (07–11/12/2026).

Chạy:
    python roadmap/lncs_report/build_lncs_report.py

Đầu ra:
    Bao_cao_Titans_LNCS.docx (thư mục gốc repo, định dạng .docx sạch không chứa macro)
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DOCM = ROOT / "OneDrive_1_11-12-2026" / "splnproc2510.docm"
WORK_DIR = Path(__file__).resolve().parent
FIG_DIR = WORK_DIR / "figures"
CLEAN_BASE_DOCX = WORK_DIR / "_splnproc_clean_base.docx"
OUT_DOCX = ROOT / "Bao_cao_Titans_LNCS.docx"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# ==============================================================================
# 1. CHUẨN HÓA TEMPLATE splnproc2510.docm → .docx SẠCH (BỎ MACRO, GIỮ 100% STYLE)
# ==============================================================================
def prepare_clean_lncs_base() -> Path:
    skip_prefixes = ("customUI/", "word/vbaProject", "word/vbaData", "word/_rels/vbaProject")
    with zipfile.ZipFile(TEMPLATE_DOCM, "r") as zin, zipfile.ZipFile(
        CLEAN_BASE_DOCX, "w", zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            name = item.filename
            if any(name.startswith(p) for p in skip_prefixes):
                continue
            data = zin.read(name)

            if name == "[Content_Types].xml":
                text = data.decode("utf-8")
                text = text.replace(
                    "application/vnd.ms-word.document.macroEnabled.main+xml",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
                )
                text = re.sub(r"<Override[^>]*vba[^>]*/>", "", text)
                text = re.sub(r'<Default[^>]*Extension="bin"[^>]*/>', "", text)
                data = text.encode("utf-8")

            elif name == "_rels/.rels":
                text = re.sub(r"<Relationship[^>]*customUI[^>]*/>", "", data.decode("utf-8"))
                data = text.encode("utf-8")

            elif name == "word/_rels/document.xml.rels":
                text = re.sub(r"<Relationship[^>]*vbaProject[^>]*/>", "", data.decode("utf-8"))
                data = text.encode("utf-8")

            elif name == "word/header1.xml":
                text = data.decode("utf-8").replace("F. Author and S. Author", "T.V. Tùng và cộng sự")
                data = text.encode("utf-8")

            elif name == "word/header2.xml":
                text = data.decode("utf-8").replace(
                    "Contribution Title (shortened if too long) ",
                    "Titans: Learning to Memorize at Test Time",
                )
                data = text.encode("utf-8")

            zout.writestr(item, data)
    return CLEAN_BASE_DOCX


def clear_document_body(doc: Document) -> None:
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


# ==============================================================================
# 2. TIỆN ÍCH OMML (CÔNG THỨC TOÁN WORD NATIVE) & ĐỊNH DẠNG SPRINGER LNCS
# ==============================================================================
def _mr(text: str, italic: bool = True, bold: bool = False) -> str:
    sty = ""
    if bold and italic:
        sty = '<m:sty m:val="bi"/>'
    elif bold:
        sty = '<m:sty m:val="b"/>'
    elif not italic:
        sty = '<m:sty m:val="p"/>'
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (
        f"<m:r><m:rPr>{sty}</m:rPr>"
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="20"/></w:rPr>'
        f'<m:t xml:space="preserve">{esc}</m:t></m:r>'
    )


def _msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _msup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _msubsup(base: str, sub: str, sup: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def _mfrac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _mdelim(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def _mbar_acc(inner: str, acc: str = "̃") -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{acc}"/></m:accPr><m:e>{inner}</m:e></m:acc>'


def add_equation(doc: Document, omath_inner: str, eq_num: str) -> None:
    p = doc.add_paragraph(style="equation")
    r_tab1 = OxmlElement("w:r")
    r_tab1.append(OxmlElement("w:tab"))
    p._p.append(r_tab1)

    omath = parse_xml(f'<m:oMath xmlns:m="{M_NS}" xmlns:w="{W_NS}">{omath_inner}</m:oMath>')
    p._p.append(omath)

    r_num = OxmlElement("w:r")
    r_num.append(OxmlElement("w:tab"))
    t_num = OxmlElement("w:t")
    t_num.text = f"({eq_num})"
    r_num.append(t_num)
    p._p.append(r_num)


def _emit_plain_with_scripts(p, text: str, base_size: float | None, bold: bool, italic: bool):
    script_re = re.compile(
        r"(_\{[^}]+\}|\^\{[^}]+\}|(?<=[θθηαLMNqkvxhSWβℳℓ])_(?:TTT|mask|[tMpd01ij])|\^\(t\)|(?<=ℝ)\^d)"
    )
    for part in script_re.split(text):
        if not part:
            continue
        if part.startswith("_{") and part.endswith("}"):
            r = p.add_run(part[2:-1])
            r.font.subscript = True
        elif part.startswith("^{") and part.endswith("}"):
            r = p.add_run(part[2:-1])
            r.font.superscript = True
        elif part.startswith("_"):
            r = p.add_run(part[1:])
            r.font.subscript = True
        elif part.startswith("^"):
            r = p.add_run(part[1:])
            r.font.superscript = True
        else:
            r = p.add_run(part)
        if bold:
            r.bold = True
        if italic:
            r.italic = True
        if base_size:
            r.font.size = Pt(base_size)


def add_rich_runs(p, text: str, base_size: float | None = None, base_bold: bool = False):
    token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)")
    code_re = re.compile(r"(`[^`]+`)")
    for tok in token_re.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            for sub in code_re.split(inner):
                if not sub:
                    continue
                if sub.startswith("`") and sub.endswith("`"):
                    r = p.add_run(sub[1:-1])
                    r.bold = True
                    r.font.name = "Courier New"
                    r.font.size = Pt((base_size - 0.5) if base_size else 9.0)
                else:
                    _emit_plain_with_scripts(p, sub, base_size, bold=True, italic=False)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Courier New"
            r.font.size = Pt((base_size - 0.5) if base_size else 9.0)
            if base_bold:
                r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            _emit_plain_with_scripts(p, tok[1:-1], base_size, bold=base_bold, italic=True)
        else:
            _emit_plain_with_scripts(p, tok, base_size, bold=base_bold, italic=False)


def add_p(doc: Document, text: str, first: bool = False):
    p = doc.add_paragraph(style="p1a" if first else "Normal")
    add_rich_runs(p, text)
    return p


def add_h1(doc: Document, title: str, numbered: bool = True):
    p = doc.add_paragraph(style="heading1")
    if not numbered:
        pPr = p._p.get_or_add_pPr()
        numPr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        numId = OxmlElement("w:numId")
        numId.set(qn("w:val"), "0")
        numPr.append(ilvl)
        numPr.append(numId)
        pPr.append(numPr)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "0")
        ind.set(qn("w:hanging"), "0")
        pPr.append(ind)
    p.add_run(title)
    return p


def add_h2(doc: Document, title: str, numbered: bool = True):
    p = doc.add_paragraph(style="heading2")
    if not numbered:
        pPr = p._p.get_or_add_pPr()
        numPr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        numId = OxmlElement("w:numId")
        numId.set(qn("w:val"), "0")
        numPr.append(ilvl)
        numPr.append(numId)
        pPr.append(numPr)
        ind = OxmlElement("w:ind")
        ind.set(qn("w:left"), "0")
        ind.set(qn("w:hanging"), "0")
        pPr.append(ind)
    p.add_run(title)
    return p


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="bulletitem")
    add_rich_runs(p, text)
    return p


def add_code_block(doc: Document, lines: list[str], font_pt: float = 7.8):
    for i, ln in enumerate(lines):
        p = doc.add_paragraph(style="programcode")
        p.paragraph_format.space_before = Pt(3 if i == 0 else 0)
        p.paragraph_format.space_after = Pt(3 if i == len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = Pt(font_pt + 2.0)
        r = p.add_run(ln)
        r.font.name = "Courier New"
        r.font.size = Pt(font_pt)


def add_figure(doc: Document, img_path: Path, fig_num: int, caption: str, width_in: float = 4.70):
    p_img = doc.add_paragraph(style="image")
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph(style="figurecaption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if len(caption) > 75 else WD_ALIGN_PARAGRAPH.CENTER
    r_lbl = p_cap.add_run(f"Hình {fig_num}. ")
    r_lbl.bold = True
    add_rich_runs(p_cap, caption, base_size=9.0)


def _set_cell_border(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for side, sz in (("top", top), ("bottom", bottom)):
        el = OxmlElement(f"w:{side}")
        if sz:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "none")
        tcBorders.append(el)
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "none")
        tcBorders.append(el)


def add_lncs_table(
    doc: Document,
    tab_num: int | str,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_dxa: list[int],
    alignments: list[str] | None = None,
    font_pt: float = 8.1,
    footnote: str | None = None,
):
    p_cap = doc.add_paragraph(style="tablecaption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if len(caption) > 75 else WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.keep_with_next = True
    r_lbl = p_cap.add_run(f"Bảng {tab_num}. ")
    r_lbl.bold = True
    add_rich_runs(p_cap, caption, base_size=9.0)

    n_cols = len(headers)
    if alignments is None:
        alignments = ["L"] + ["R"] * (n_cols - 1)

    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tblPr = table._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(sum(col_widths_dxa)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)
    tblMar = parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        f'<w:top w:w="32" w:type="dxa"/><w:bottom w:w="32" w:type="dxa"/>'
        f'<w:left w:w="54" w:type="dxa"/><w:right w:w="54" w:type="dxa"/>'
        f"</w:tblCellMar>"
    )
    tblPr.append(tblMar)

    tblGrid = table._tbl.tblGrid
    for child in list(tblGrid):
        tblGrid.remove(child)
    for w in col_widths_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        tblGrid.append(gc)

    align_map = {"L": WD_ALIGN_PARAGRAPH.LEFT, "C": WD_ALIGN_PARAGRAPH.CENTER, "R": WD_ALIGN_PARAGRAPH.RIGHT}
    all_rows = [headers] + rows
    for r_idx, row_vals in enumerate(all_rows):
        tr = table.rows[r_idx]
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        is_head = r_idx == 0
        is_last = r_idx == len(all_rows) - 1
        for c_idx, val in enumerate(row_vals):
            cell = tr.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(col_widths_dxa[c_idx]))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)
            _set_cell_border(cell, top=12 if is_head else None, bottom=6 if is_head else (12 if is_last else None))
            p = cell.paragraphs[0]
            p.alignment = align_map[alignments[c_idx]]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = Pt(font_pt + 1.6)
            add_rich_runs(p, val, base_size=font_pt, base_bold=is_head)

    if footnote:
        p_fn = doc.add_paragraph(style="p1a")
        p_fn.paragraph_format.space_before = Pt(2)
        p_fn.paragraph_format.space_after = Pt(5)
        p_fn.paragraph_format.line_spacing = Pt(10.0)
        add_rich_runs(p_fn, footnote, base_size=8.0)
    else:
        p_sp = doc.add_paragraph(style="p1a")
        p_sp.paragraph_format.space_before = Pt(0)
        p_sp.paragraph_format.space_after = Pt(4)
        p_sp.paragraph_format.line_spacing = Pt(4)


def add_ack_paragraph(doc: Document, label: str, text: str):
    p = doc.add_paragraph(style="acknowlegments")
    r_lbl = p.add_run(f"{label} ")
    r_lbl.bold = True
    add_rich_runs(p, text, base_size=9.0)


def add_ref(doc: Document, text: str):
    p = doc.add_paragraph(style="referenceitem")
    add_rich_runs(p, text, base_size=9.0)


# ==============================================================================
# 3. XÂY DỰNG TOÀN VĂN BÁO CÁO IMRaD + SPRINGER LNCS (CHỈ DÙNG DỮ LIỆU ROADMAP)
# ==============================================================================
def build_report() -> Path:
    base = prepare_clean_lncs_base()
    doc = Document(str(base))
    clear_document_body(doc)

    # ------------------------------------------------------------------
    # TRANG ĐẦU: TIÊU ĐỀ, 3 THÀNH VIÊN (PLACEHOLDER), TÓM TẮT, TỪ KHÓA
    # ------------------------------------------------------------------
    p_title = doc.add_paragraph(style="papertitle")
    p_title.add_run("Titans: Learning to Memorize at Test Time")

    p_auth = doc.add_paragraph(style="author")
    for idx, name in enumerate(["Trần Văn Tùng", "Nguyễn Phan Thành An", "Nguyễn Phan Thanh"]):
        if idx > 0:
            p_auth.add_run(", " if idx < 2 else " và ")
        p_auth.add_run(name)
        sup = p_auth.add_run("1")
        sup.font.superscript = True

    p_addr1 = doc.add_paragraph(style="address")
    s1 = p_addr1.add_run("1")
    s1.font.superscript = True
    p_addr1.add_run(" Khoa Công nghệ thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng, Thành phố Đà Nẵng, Việt Nam")

    p_addr2 = doc.add_paragraph(style="address")
    r_em = p_addr2.add_run("{102220133, 102220093, 102220126}@sv1.dut.udn.vn")
    r_em.font.name = "Courier New"
    r_em.font.size = Pt(8.5)

    p_abs = doc.add_paragraph(style="abstract")
    r_ab = p_abs.add_run("Tóm tắt. ")
    r_ab.bold = True
    add_rich_runs(
        p_abs,
        "Kiến trúc Transformer gặp nút thắt bộ nhớ bậc hai O(N^{2}) trên ngữ cảnh dài, trong khi các mô hình trạng thái tuyến tính như SSM hay Test-Time Training (TTT) bị giới hạn bởi dung lượng nén ma trận cố định. Báo cáo này trình bày quá trình nghiên cứu, kiểm chứng và đánh giá thực nghiệm kiến trúc Titans: Learning to Memorize at Test Time (NeurIPS 2025) trên 1 GPU NVIDIA T4 16 GB, thực hiện đầy đủ 1/10 (MAD) và một phần 5/10 nhóm bài thử nghiệm miền ngôn ngữ của bài báo gốc. Ở tầng cài đặt, nhóm xác định qua đo đạc thiết kế gây tác dụng phụ ngưỡng sàn c/2 trong hàm chuẩn hóa gradient của thư viện titans-pytorch 0.6.0 và thay thế bằng phép cắt norm cứng; đối chứng A/B trên cùng bài toán S-NIAH và cùng seed ghi nhận độ chính xác tăng từ 0% lên 50–72%. Song song đó, nhóm tự cài đặt biến thể MAC trên cùng khung mô hình ngôn ngữ, đưa tích chập nhân quả về sau phép chiếu q, k, v, đồng bộ kích thước khối cập nhật và điều chỉnh lịch tốc độ học. Kết quả cho thấy các xu hướng chính nhất quán với bài báo gốc ở quy mô nhỏ: cả ba kiến trúc lai Titans (MAC/MAL/MAG) đạt Perplexity thấp hơn LMM, SWA, TTT-Linear và Transformer++ ở 4K–8K (MAC đạt 196,32 PPL ở 4K và 234,35 PPL ở 8K); MAL đạt 89% PK / 70% N khi ngoại suy S-NIAH 16K và đạt trung bình cao nhất trên MAD (86,5%, chủ yếu nhờ Fuzzy Recall và Selective Copy, ngang TTT ở ba tác vụ khác). Báo cáo cũng nêu rõ các kết quả chưa đủ cơ sở kết luận hoặc ngược chiều ở quy mô nhỏ và trình bày hệ thống Web Demo kiểm chứng.",
        base_size=9.0,
    )

    p_kw = doc.add_paragraph(style="keywords")
    r_kw = p_kw.add_run("Từ khóa: ")
    r_kw.bold = True
    p_kw.add_run(
        "Titans · Bộ nhớ dài hạn nơ-ron · Test-Time Training · Ngữ cảnh dài · Cắt chuẩn gradient."
    )

    # ------------------------------------------------------------------
    # 1. GIỚI THIỆU (INTRODUCTION + RELATED WORK NGẮN GỌN)
    # ------------------------------------------------------------------
    add_h1(doc, "Giới thiệu")
    add_p(
        doc,
        "Cơ chế Self-Attention trong Transformer [1] tạo nền tảng cho các mô hình ngôn ngữ lớn nhờ khả năng truy cập trực tiếp mọi vị trí ngữ cảnh và song song hóa khi huấn luyện. Tuy nhiên, chi phí tính toán và bộ nhớ KV-cache tăng theo bậc hai O(N^{2}) theo độ dài chuỗi N gây trở ngại lớn khi mở rộng ngữ cảnh [2]. Kiến trúc **Titans: Learning to Memorize at Test Time** [3] đề xuất mô-đun **Bộ nhớ Dài hạn Nơ-ron** (Neural Long-Term Memory — LMM) dùng mạng MLP sâu tự cập nhật trọng số ngay lúc suy luận theo tín hiệu “độ bất ngờ” có động lượng và cổng quên thích nghi, kết hợp với chú ý cửa sổ trượt (SWA) và bộ nhớ bền vững qua ba cấu trúc lai MAC, MAG và MAL.",
        first=True,
    )
    add_p(
        doc,
        "**Khoảng trống thực nghiệm và mục tiêu.** Bài báo gốc [3] đánh giá các mô hình 170M–1,3B tham số trên 15B–100B token bằng nhân tính toán nội bộ chưa công bố. Khi kiểm chứng độc lập trên phần cứng phổ thông (1 GPU NVIDIA T4 16 GB) bằng thư viện cộng đồng titans-pytorch 0.6.0 [4], hai vấn đề kỹ thuật nổi lên rõ rệt: hàm chuẩn hóa gradient mặc định của thư viện tồn tại ngưỡng sàn c/2 khi chuẩn gradient tiến về 0 làm sai lệch bước ghi bộ nhớ, và các sai khác chi tiết cài đặt (vị trí lớp tích chập, khung chuẩn hóa của biến thể MAC, kích thước khối cập nhật trên chuỗi ngắn và lịch tốc độ học) có thể làm đảo ngược hoàn toàn kết quả so sánh với các mô hình đối chứng.",
    )
    add_p(
        doc,
        "Nghiên cứu này tập trung đánh giá độc lập Titans trên các bài thử nghiệm miền ngôn ngữ của bài báo gốc (đầy đủ 1/10 và một phần 5/10 nhóm) trên 1 GPU T4, với bốn đóng góp cụ thể: (1) xác định qua đo đạc thiết kế gây tác dụng phụ ngưỡng sàn c/2 trong hàm chuẩn hóa gradient của thư viện titans-pytorch 0.6.0, thay thế bằng phép cắt norm cứng kèm đối chứng A/B và kiểm toán tự động; (2) tự cài đặt biến thể MAC trên cùng khung mô hình ngôn ngữ và chuẩn hóa vị trí tích chập, kích thước khối cập nhật cùng lịch tốc độ học; (3) thực nghiệm đối chứng công bằng giữa Titans, TTT-Linear/MLP, SWA và Transformer++, ghi nhận minh bạch các xu hướng cùng chiều, ngược chiều và chưa đủ cơ sở kết luận; và (4) xây dựng ứng dụng Web Demo cho phép kiểm chứng trực quan hành vi bộ nhớ.",
    )

    add_h2(doc, "Tổng quan các công trình liên quan")
    add_p(
        doc,
        "Các nghiên cứu mở rộng ngữ cảnh hiệu quả phát triển theo ba nhánh chính [2]. Nhánh thứ nhất thu hẹp phạm vi chú ý về cửa sổ cục bộ như Sliding Window Attention kết hợp mã hóa vị trí xoay RoPE [5], giữ độ phức tạp O(W) nhưng không truy xuất được thông tin vượt ngoài cửa sổ W. Nhánh thứ hai nén lịch sử vào trạng thái ẩn tuyến tính kích thước cố định như Linear Attention [6], mô hình không gian trạng thái Mamba-2 [7] và DeltaNet với luật cập nhật delta [8]; nhóm này đạt suy luận O(1) mỗi token nhưng dễ suy giảm khi cần truy hồi chính xác ở khoảng cách xa [9]. Nhánh thứ ba coi bản thân trạng thái ẩn là một mô hình học máy được cập nhật trực tuyến bằng hạ gradient tại thời điểm suy luận — tiêu biểu là **Test-Time Training (TTT)** [10] và gần đây là **Titans** [3]. Bảng 1 tóm tắt sự khác biệt định tính giữa các họ kiến trúc này.",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=1,
        caption="So sánh định tính các họ kiến trúc xử lý chuỗi dài tiêu biểu và vị trí của Titans.",
        headers=[
            "Kiến trúc",
            "Cơ chế bộ nhớ",
            "Chi phí suy luận",
            "Trạng thái cập nhật",
            "Hạn chế chính",
        ],
        rows=[
            ["Transformer++ [1]", "Full Softmax Attn", "O(N) / token", "KV-cache tăng tuyến tính", "Tốn VRAM, suy giảm OOD"],
            ["SWA + RoPE [5]", "Cửa sổ trượt W", "O(W) / token", "Cố định W token gần nhất", "Không thấy ngoài cửa sổ W"],
            ["Mamba-2 / DeltaNet [7,8]", "Trạng thái tuyến tính", "O(1) / token", "Ma trận tuyến tính", "Nén hạn chế khi truy hồi xa"],
            ["TTT-Linear [10]", "Học trực tuyến GD", "O(1) / token", "Ma trận W_t (không quên)", "Thiếu động lượng & cổng quên"],
            ["**Titans (LMM+Attn)** [3]", "**MLP sâu + SWA**", "**O(W) / token**", "**Trọng số M_t (Mom+Decay)**", "**Cài đặt PyTorch thuần chậm**"],
        ],
        col_widths_dxa=[1400, 1260, 1140, 1580, 1509],
        alignments=["L", "L", "C", "L", "L"],
        font_pt=8.1,
    )

    add_p(
        doc,
        "Phần tiếp theo của báo cáo được trình bày theo khung IMRaD: Mục 2 mô tả nền tảng phương pháp với 8 công thức cốt lõi, bản vá kỹ thuật và thiết kế thực nghiệm; Mục 3 báo cáo khách quan các kết quả đo đạc; Mục 4 thảo luận, tổng hợp bảng đối chiếu hướng với bài báo gốc, phân tích giới hạn quy mô và giới thiệu Web Demo; Mục 5 kết luận. Các công thức mở rộng, mã nguồn kiểm toán và bảng phụ trợ đặt tại Phụ lục A–C.",
        first=True,
    )

    # ------------------------------------------------------------------
    # 2. PHƯƠNG PHÁP NGHIÊN CỨU (METHODS — ĐÚNG 8 CÔNG THỨC CỐT LÕI)
    # ------------------------------------------------------------------
    add_h1(doc, "Phương pháp nghiên cứu")

    add_h2(doc, "Nền tảng Bộ nhớ Dài hạn Nơ-ron (LMM) và Đối chứng TTT")
    add_p(
        doc,
        "Titans mô hình hóa bộ nhớ dài hạn như một mạng nơ-ron tham số hóa ℳ_t (thường là mạng MLP độ sâu L_M ≥ 2 lớp với hàm kích hoạt SiLU) tự cập nhật trọng số để nén lịch sử ngữ cảnh ngay trong lúc suy luận [3]. Tại mỗi bước t với đầu vào x_t ∈ ℝ^d, mô-đun chiếu x_t thành cặp khóa–giá trị (k_t, v_t) và tối ưu hàm mất mát bộ nhớ liên kết:",
        first=True,
    )

    eq1 = (
        _mr("ℓ")
        + _mdelim(_msub(_mr("ℳ", italic=False), _mr("t−1")) + _mr("; ", italic=False) + _msub(_mr("x"), _mr("t")))
        + _mr(" = ", italic=False)
        + _msubsup(
            _mdelim(
                _msub(_mr("ℳ", italic=False), _mr("t−1"))
                + _mdelim(_msub(_mr("k"), _mr("t")))
                + _mr(" − ", italic=False)
                + _msub(_mr("v"), _mr("t")),
                beg="‖",
                end="‖",
            ),
            _mr("2", italic=False),
            _mr("2", italic=False),
        )
        + _mr(",   ", italic=False)
        + _msub(_mr("k"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msub(_mr("x"), _mr("t"))
        + _msub(_mr("W"), _mr("K"))
        + _mr(",  ", italic=False)
        + _msub(_mr("v"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msub(_mr("x"), _mr("t"))
        + _msub(_mr("W"), _mr("V"))
    )
    add_equation(doc, eq1, "1")

    add_p(
        doc,
        "Gradient ∇ℓ đo mức độ bất ngờ tức thời của đầu vào mới so với trạng thái bộ nhớ hiện tại. Để tránh bỏ sót thông tin kéo dài qua nhiều token liên tiếp, Titans tích lũy độ bất ngờ quá khứ S_t qua hệ số động lượng η_t ∈ [0, 1] và tốc độ ghi θ_t > 0, sau đó cập nhật trọng số bộ nhớ cùng cổng quên thích nghi α_t ∈ [0, 1]:",
        first=True,
    )

    eq2 = (
        _msub(_mr("S"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msub(_mr("η"), _mr("t"))
        + _msub(_mr("S"), _mr("t−1"))
        + _mr(" − ", italic=False)
        + _msub(_mr("θ"), _mr("t"))
        + _mr("∇ℓ", italic=False)
        + _mdelim(_msub(_mr("ℳ", italic=False), _mr("t−1")) + _mr("; ", italic=False) + _msub(_mr("x"), _mr("t")))
    )
    add_equation(doc, eq2, "2")

    eq3 = (
        _msub(_mr("ℳ", italic=False), _mr("t"))
        + _mr(" = ", italic=False)
        + _mdelim(_mr("1 − ", italic=False) + _msub(_mr("α"), _mr("t")))
        + _msub(_mr("ℳ", italic=False), _mr("t−1"))
        + _mr(" + ", italic=False)
        + _msub(_mr("S"), _mr("t"))
    )
    add_equation(doc, eq3, "3")

    add_p(
        doc,
        "Khi truy xuất, bộ nhớ thực hiện lan truyền thuận trên truy vấn q_t mà không thay đổi trọng số:",
        first=True,
    )

    eq4 = (
        _msub(_mr("y"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msup(_mr("ℳ", italic=False), _mr("∗", italic=False))
        + _mdelim(_msub(_mr("q"), _mr("t")))
        + _mr(",   ", italic=False)
        + _msub(_mr("q"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msub(_mr("x"), _mr("t"))
        + _msub(_mr("W"), _mr("Q"))
    )
    add_equation(doc, eq4, "4")

    add_p(
        doc,
        "Để làm mốc đối chứng gần nhất về ý tưởng học tại thời điểm suy luận, mô hình **TTT-Linear** [10] cập nhật trực tiếp một ma trận trọng số tuyến tính W_t bằng bước hạ gradient chuẩn không có động lượng lẫn cổng quên (trong đó η_t^{TTT} ký hiệu tốc độ học của TTT-Linear, phân biệt với hệ số động lượng η_t ở phương trình (2); đây là trường hợp suy biến α_t = 0, η_t = 0 và ℳ tuyến tính của (2)–(3)):",
        first=True,
    )

    eq5 = (
        _msub(_mr("W"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msub(_mr("W"), _mr("t−1"))
        + _mr(" − ", italic=False)
        + _msubsup(_mr("η"), _mr("t"), _mr("TTT", italic=False))
        + _mr("∇", italic=False)
        + _msub(_mr("ℓ"), _mr("TTT", italic=False))
        + _mdelim(_msub(_mr("W"), _mr("t−1")) + _mr("; ", italic=False) + _msub(_mr("x"), _mr("t")))
    )
    add_equation(doc, eq5, "5")

    add_p(
        doc,
        "Titans tích hợp LMM với chú ý cửa sổ trượt (SW-Attn) và tiền tố bộ nhớ bền vững P (gồm N_p tham số học được gắn đầu chuỗi) theo ba biến thể lai [3]. Biến thể **MAC** (*Memory as a Context*) nối P, ngữ cảnh truy xuất h_t = ℳ^{∗}_{t−1}(q_t) và đoạn hiện tại S^(t) đưa qua tầng Attention rồi điều chế đầu ra:",
        first=True,
    )

    eq6 = (
        _msup(_mbar_acc(_mr("S")), _mdelim(_mr("t")))
        + _mr(" = ", italic=False)
        + _mdelim(
            _mr("P") + _mr(" ‖ ", italic=False) + _msub(_mr("h"), _mr("t")) + _mr(" ‖ ", italic=False) + _msup(_mr("S"), _mdelim(_mr("t"))),
            beg="[",
            end="]",
        )
        + _mr(",  ", italic=False)
        + _msub(_mr("y"), _mr("t"))
        + _mr(" = ", italic=False)
        + _mr("Attn", italic=False)
        + _mdelim(_msup(_mbar_acc(_mr("S")), _mdelim(_mr("t"))))
        + _mr(",  ", italic=False)
        + _msub(_mr("o"), _mr("t"))
        + _mr(" = ", italic=False)
        + _msub(_mr("y"), _mr("t"))
        + _mr(" ⊗ ", italic=False)
        + _msub(_mr("ℳ", italic=False), _mr("t"))
        + _mdelim(_msub(_mr("y"), _mr("t")))
    )
    add_equation(doc, eq6, "6")

    add_p(
        doc,
        "Hai biến thể còn lại kết hợp LMM với SW-Attn có tiền tố bền vững (SW-Attn^{∗}) theo hai nhánh song song (**MAG** — *Memory as a Gate*) hoặc xếp tầng tuần tự (**MAL** — *Memory as a Layer*), với x̃ = [P ‖ x]:",
        first=True,
    )

    eq7 = (
        _mr("MAG: ", italic=False, bold=True)
        + _mr("o")
        + _mr(" = ", italic=False)
        + _msup(_mr("SW-Attn", italic=False), _mr("∗", italic=False))
        + _mdelim(_mbar_acc(_mr("x")))
        + _mr(" ⊗ ", italic=False)
        + _mr("ℳ", italic=False)
        + _mdelim(_mbar_acc(_mr("x")))
        + _mr(";    ", italic=False)
        + _mr("MAL: ", italic=False, bold=True)
        + _mr("o")
        + _mr(" = ", italic=False)
        + _mr("SW-Attn", italic=False)
        + _mdelim(_mr("ℳ", italic=False) + _mdelim(_mbar_acc(_mr("x"))))
    )
    add_equation(doc, eq7, "7")

    add_p(
        doc,
        "Ngoài ra, một lớp tích chập nhân quả 1 chiều (kernel = 4) kèm chuẩn hóa L2 được đặt sau các phép chiếu q, k, v theo Mục 3.3 của bài báo gốc [3], kết hợp mạng truyền thẳng SwiGLU [11] trong khối mô hình ngôn ngữ.",
        first=True,
    )

    # 2.2 Bản vá & Chuẩn hóa
    add_h2(doc, "Đóng góp Kỹ thuật: Thay thế Phép kẹp mềm Gradient và Chuẩn hóa Cài đặt")
    add_p(
        doc,
        "Khi kiểm tra mã nguồn thư viện titans-pytorch phiên bản 0.6.0 [4], nhóm xác định hàm giới hạn chuẩn gradient mặc định dùng phép kẹp mềm cộng hằng số c/2 (mã nguồn gốc trích nguyên văn tại Phụ lục B.1). Dù phép dịch trục này có thể là lựa chọn thiết kế có chủ đích nhằm giữ đầu ra dương trong đoạn [0, c], nó tạo ra **tác dụng phụ ngưỡng sàn c/2** khi chuẩn gradient đầu vào ‖g‖ → 0: các token ít quan trọng có tốc độ ghi θ_t rất nhỏ vẫn tạo bước cập nhật độ lớn tối thiểu c/2 = 0,5 và làm suy giảm khả năng ghi chọn lọc. Nhóm thay thế bằng phép cắt norm cứng chuẩn (phương trình 8) cục bộ trong khuôn khổ thực nghiệm này (nhóm chưa gửi báo cáo vấn đề lên kho mã nguồn gốc lucidrains/titans-pytorch):",
        first=True,
    )

    eq8 = (
        _msub(_mbar_acc(_mr("g")), _mr("soft", italic=False))
        + _mr(" = ", italic=False)
        + _mfrac(_mr("c"), _mr("2", italic=False))
        + _mr(" tanh", italic=False)
        + _mdelim(_mfrac(_mr("2", italic=False) + _mdelim(_mr("g"), beg="‖", end="‖"), _mr("c")))
        + _mr(" + ", italic=False)
        + _mfrac(_mr("c"), _mr("2", italic=False))
        + _mr(" → ", italic=False)
        + _mfrac(_mr("c"), _mr("2", italic=False))
        + _mr("   ⇒   ", italic=False)
        + _msub(_mbar_acc(_mr("g")), _mr("hard", italic=False))
        + _mr(" = ", italic=False)
        + _mr("g")
        + _mr(" · min", italic=False)
        + _mdelim(_mr("1, ", italic=False) + _mfrac(_mr("c"), _mdelim(_mr("g"), beg="‖", end="‖")))
    )
    add_equation(doc, eq8, "8")

    add_figure(
        doc,
        FIG_DIR / "fig1_softclamp_and_arch.png",
        fig_num=1,
        caption="(A) Đường cong chuẩn đầu ra của hàm kẹp mềm trong titans-pytorch 0.6.0 (có ngưỡng sàn c/2 = 0,5 khi ‖g‖ → 0) so với bản vá cắt norm cứng của nhóm tại c = 1,0. (B) Sơ đồ tích hợp ba biến thể lai MAC, MAG và MAL sau chuẩn hóa tích chập sau q, k, v.",
    )

    add_p(
        doc,
        "Cùng với bản thay thế cắt norm cứng (8) và bộ đếm kiểm toán xác nhận không còn lời gọi nhánh kẹp mềm trên 100% lượt chạy (chi tiết triển khai trình bày tại Phụ lục B), nhóm chuẩn hóa bốn yếu tố cài đặt để đảm bảo so sánh công bằng: (i) tự cài đặt biến thể MAC trên cùng khung chuẩn hóa RMSNorm, RoPE và SwiGLU [11] với MAL/MAG/LMM (khắc phục hiện tượng lớp MAC sẵn có của thư viện sập hội tụ ở 1.471,9 PPL; kiểm định nhân quả đạt sai số rò rỉ tương lai < 10^{−4}); (ii) đưa lớp tích chập nhân quả về đúng sau phép chiếu q, k, v; (iii) đồng bộ kích thước khối cập nhật bằng 4 (cho chuỗi T ≤ 64) và 8 (cho T = 128–192) trên benchmark MAD; và (iv) hạ tốc độ học về 3×10^{−4} kèm 10% bước khởi động cho mô hình 6 lớp để tránh phân kỳ sớm ở tốc độ học cao.",
        first=True,
    )

    # 2.3 Thiết kế thực nghiệm — Bảng 2 đủ 10/10 (phân biệt rõ Đã làm / Một phần)
    add_h2(doc, "Thiết kế Thực nghiệm và Độ phủ 10 Bài thử nghiệm của Bài báo gốc")
    add_p(
        doc,
        "Toàn bộ kết quả đối chứng chính của báo cáo được thực hiện trên 1 GPU NVIDIA Tesla T4 16 GB VRAM trong bộ lộ trình thống nhất, kèm một phép kiểm chứng A/B cô lập tác động của bản thay thế cắt norm cứng trên S-NIAH văn bản tiếng Việt. Bảng 2 liệt kê đầy đủ 10 nhóm thực nghiệm trong bài báo gốc Titans [3] kèm trạng thái thực tế: nhóm hoàn thành **đầy đủ 1/10 nhóm** (MAD), thực hiện **một phần 5/10 nhóm** thuộc miền ngôn ngữ (lưu ý nhóm #1 và #4 dùng chung thực nghiệm mô hình hóa ngôn ngữ Bước 3 v3; nhóm #1 chỉ đo Perplexity, chưa bao gồm các tác vụ suy luận thường thức zero-shot trong Bảng 1 của bài báo gốc), chuẩn bị sẵn mã nguồn cùng checkpoint MAL (318 MB) cho BABILong [12] (#7), và đặt 3 nhóm ngoài miền ngôn ngữ (#8–#10) ngoài phạm vi.",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=2,
        caption="Tổng hợp độ phủ toàn bộ 10 nhóm thực nghiệm của bài báo gốc Titans [3] cùng vị trí báo cáo kết quả.",
        headers=[
            "#",
            "Nhóm thực nghiệm trong bài báo gốc [3]",
            "Trạng thái",
            "Phạm vi thực hiện & Vị trí báo cáo",
        ],
        rows=[
            ["1", "Mô hình hóa ngôn ngữ & suy luận (Bảng 1, 6)", "Một phần", "Chỉ đo LM PPL (Bước 3 v3, Bảng 4 & Bước 4c, Bảng 5); chưa đo suy luận 0-shot"],
            ["2", "Truy xuất S-NIAH / RULER (Bảng 2, 3)", "Một phần", "S-NIAH tổng hợp (Bước 3 v1, Bảng 5); 0-shot VI & adapter 0% EM (Mục 4.2)"],
            ["3", "Ảnh hưởng độ sâu bộ nhớ L_M=1..4 (Hình 3, 7)", "Một phần", "KV cố định rộng & LM 3M tok chưa hội tụ (Bước 2 v2, Bảng 7)"],
            ["4", "Nghiên cứu loại bỏ thành phần (Bảng 4)", "Một phần", "Cột LM 1K/4K/8K dùng chung Bước 3 v3 (Bảng 4, 1 seed); chưa đo cột Reasoning"],
            ["5", "Tốc độ huấn luyện theo L và L_M (Hình 8, 10)", "Một phần", "Đo theo L_M trên T4 (Bảng 7); đo theo L trên PyTorch thuần nêu tại Mục 4.2"],
            ["6", "Benchmark tổng hợp MAD (Bảng 10, §G.8)", "**Đã làm**", "Đủ 6 tác vụ, 2 seed, giao thức đồng bộ (Bước 3b v2, Bảng 6)"],
            ["7", "BABILong 2K–10M (Hình 9, §G.1) [12]", "Chưa chạy", "Đã có mã nguồn & checkpoint MAL 318 MB sẵn sàng tinh chỉnh"],
            ["8", "Dự báo chuỗi thời gian (Bảng 7, §G.5)", "Ngoài phạm vi", "Các bộ dữ liệu ETT, ECL, Traffic, Weather"],
            ["9", "Mô hình hóa chuỗi DNA (Bảng 8, §G.6)", "Ngoài phạm vi", "GenomicsBenchmarks (phân loại chuỗi DNA)"],
            ["10", "In-Context Recall thực trên LLM (Bảng 9, §G.7)", "Ngoài phạm vi", "SWDE, NQ, DROP, SQuAD (đòi hỏi LLM cỡ lớn)"],
        ],
        col_widths_dxa=[320, 2320, 960, 3289],
        alignments=["C", "L", "C", "L"],
        font_pt=7.8,
    )

    add_p(
        doc,
        "**Dữ liệu, tính công bằng giao thức và kiểm định.** Ngữ liệu mô hình hóa ngôn ngữ gồm 15M token kết hợp Wikipedia tiếng Việt (80%) và FineWeb-Edu [13] (20%) với bộ tách từ BPE 16.000 token. Các bài toán truy xuất sử dụng tập S-NIAH-PK, S-NIAH-N và 6 tác vụ MAD [14]. **Tính công bằng giao thức:** trong từng bài thử nghiệm chính (LM Bước 3 v3, S-NIAH Bước 3 v1, MAD Bước 3b v2 và độ sâu LM Bước 2 v2), Titans và TTT được huấn luyện với **cùng ngân sách token/bước, cùng kích thước khối cập nhật, cùng tốc độ học và cùng seed**. Mọi so sánh ghép cặp trên cùng cửa sổ kiểm thử sử dụng khoảng tin cậy bootstrap 95%; toàn bộ siêu tham số chi tiết nằm tại Phụ lục A.",
        first=True,
    )

    # ------------------------------------------------------------------
    # 3. KẾT QUẢ THỰC NGHIỆM (RESULTS — CHỈ DỮ LIỆU ROADMAP, NÊU ĐỦ KQ CUỐI)
    # ------------------------------------------------------------------
    add_h1(doc, "Kết quả thực nghiệm")

    # 3.1 Đối chứng A/B sạch cho bản thay thế cắt norm cứng
    add_h2(doc, "Đối chứng A/B Tác động của Bản thay thế Cắt norm cứng")
    add_p(
        doc,
        "Để cô lập hoàn toàn tác động của thiết kế sàn c/2 trong titans-pytorch 0.6.0, Bảng 3 trình bày phép đối chứng A/B giữa hai cấu hình Titans giống hệt nhau về kiến trúc (SWA → Bộ nhớ LMM → SWA, d = 128, 0,99M tham số), dữ liệu (S-NIAH trên văn bản Wikipedia tiếng Việt), ngân sách huấn luyện (2.000 bước × 16.384 token) và seed (seed = 0, n = 100 mẫu kiểm thử mỗi độ dài), chỉ thay duy nhất hàm kẹp mềm mặc định bằng phép cắt norm cứng (8).",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=3,
        caption="Đối chứng A/B giữa hàm kẹp mềm mặc định của titans-pytorch 0.6.0 và bản thay thế cắt norm cứng trên cùng bài toán S-NIAH văn bản Wikipedia tiếng Việt (d = 128, 2.000 bước, seed = 0, n = 100 mẫu/ô; trong ngoặc là khoảng tin cậy bootstrap 95%).",
        headers=[
            "Cấu hình Titans (0,99M)",
            "1K",
            "2K",
            "4K",
            "8K",
            "16K",
            "Loss cuối",
            "Chọn lọc θ",
        ],
        rows=[
            ["Kẹp mềm gốc (sàn c/2)", "0%", "0%", "0%", "0%", "0%", "1,82", "1,3×"],
            ["**Cắt norm cứng (bản vá)**", "**59%** *(49–68)*", "**61%** *(51–70)*", "**61%** *(52–71)*", "**72%** *(63–80)*", "**50%** *(40–59)*", "**0,66**", "**29×**"],
        ],
        col_widths_dxa=[1650, 740, 740, 740, 740, 740, 740, 799],
        alignments=["L", "C", "C", "C", "C", "C", "R", "R"],
        font_pt=7.9,
        footnote="*Ghi chú:* Phép đo A/B này dùng cấu hình chẩn đoán riêng (1 tầng bộ nhớ trên văn bản Wikipedia tiếng Việt, n = 100/ô) để cô lập ảnh hưởng của phép cắt gradient, tách biệt với thực nghiệm S-NIAH tổng hợp 2 lớp ở Bảng 5. Cột “Chọn lọc θ” là tỷ số tốc độ ghi trung bình giữa token chứa thông tin và token nền.",
    )

    add_p(
        doc,
        "Kết quả Bảng 3 cho thấy sự tương phản rõ rệt: với cùng mô hình và cùng seed, hàm kẹp mềm gốc khiến độ chính xác S-NIAH bằng **0%** ở mọi độ dài 1K–16K (loss dừng ở 1,82, tỷ số chọn lọc ghi chỉ 1,3×), trong khi thay bằng cắt norm cứng đưa độ chính xác lên **50–72%** (loss giảm còn 0,66, tỷ số chọn lọc tăng lên 29×). Kết quả này khớp với kiểm định đơn vị tại c = 1,0: khi ‖g‖ ≈ 10^{−4}, hàm kẹp mềm gốc trả về 0,5·tanh(2×10^{−4}) + 0,5 ≈ **0,5001** (chạm ngưỡng sàn c/2 = 0,5), còn bản cắt cứng bảo toàn ‖g‖ với sai số < 10^{−5}. Bộ đếm kiểm toán tự động trên toàn bộ tệp JSON của lộ trình thực nghiệm xác nhận **0 lần gọi nhánh kẹp mềm** và hơn **35,1 triệu lần gọi nhánh cắt cứng** (tổng 35.148.926 lần, Phụ lục B.2).",
        first=True,
    )

    # 3.2 LM & Ablation (Bước 3 v3)
    add_h2(doc, "Mô hình hóa Ngôn ngữ và Nghiên cứu Loại bỏ Thành phần")
    add_p(
        doc,
        "Bảng 4 và Hình 2 báo cáo Perplexity của 12 biến thể trong thực nghiệm Bước 3 v3 (d = 128, 2 lớp, 4 head, 15M token tương đương 1.831 bước huấn luyện ở độ dài 1.024, cửa sổ W = 256, kích thước khối cập nhật 16, tích chập sau q, k, v, 1 seed; đánh giá trên cùng 32 cửa sổ tại 1K, 4K và 8K token). Số liệu Perplexity vùng đuôi (25% token cuối chuỗi) được chuyển toàn bộ sang Bảng C.1 ở Phụ lục C.",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=4,
        caption="Perplexity toàn chuỗi (↓) của 12 biến thể mô hình hóa ngôn ngữ tại 1K, 4K và 8K token (Bước 3 v3, 15M token, W = 256, 1 seed). Dấu † chỉ gắn cho khác biệt có khoảng tin cậy bootstrap 95% trên 32 cửa sổ không chứa 0 và biên độ ≥ 2% so với gốc LMM.",
        headers=[
            "Biến thể mô hình",
            "Tham số",
            "PPL@1K ↓",
            "PPL@4K ↓ (Δ% vs LMM)",
            "PPL@8K ↓ (Δ% vs LMM)",
        ],
        rows=[
            ["**+Attn (MAC — tự cài)**", "4,82M", "197,25", "**196,32 (+8,8%†)**", "**234,35 (+9,6%†)**"],
            ["**+Attn (MAL)**", "4,72M", "**194,50**", "**196,95 (+8,5%†)**", "**236,12 (+8,9%†)**"],
            ["**+Attn (MAG)**", "4,75M", "199,99", "**199,02 (+7,6%†)**", "**235,69 (+9,1%†)**"],
            ["**LMM đầy đủ (gốc)**", "4,59M", "214,96", "**215,30 (0,0%)**", "259,15 (0,0%)"],
            ["w/o Convolution (qkv)", "4,58M", "236,18", "239,48 (−11,2%†)", "282,37 (−9,0%†)"],
            ["Linear Memory (L_M = 1)", "4,51M", "216,26", "223,23 (−3,7%†)", "279,39 (−7,8%†)"],
            ["w/o Momentum", "4,58M", "213,02", "216,04 (−0,3%)", "259,04 (+0,0%)"],
            ["w/o Persistent Memory", "4,58M", "215,10", "214,14 (+0,5%)", "255,53 (+1,4%)"],
            ["w/o Weight Decay", "4,59M", "214,85", "214,11 (+0,6%)", "256,31 (+1,1%)"],
            ["SWA (W = 256) (đối chứng)", "4,49M", "211,32", "209,24 (+2,8%†)", "245,57 (+5,2%†)"],
            ["TTT-Linear (đối chứng)", "4,51M", "221,54", "226,07 (−5,0%†)", "273,83 (−5,7%†)"],
            ["Transformer++ (đối chứng)", "4,49M", "215,11", "228,88 (−6,3%†)", "290,42 (−12,1%†)"],
        ],
        col_widths_dxa=[2120, 740, 880, 1580, 1569],
        alignments=["L", "R", "R", "R", "R"],
        font_pt=8.1,
        footnote="*Lưu ý thống kê:* Bootstrap 95% CI tính theo cặp trên 32 cửa sổ kiểm thử của 1 seed duy nhất, không phản ánh biến thiên giữa các seed. Các chênh lệch dưới 2% (+0,5%, +0,6%, +1,1%, +1,4%) không gắn dấu † vì được xem là chưa phân biệt thực chất ở quy mô 1 seed.",
    )

    add_p(
        doc,
        "Dữ liệu Bảng 4 cho thấy bốn điểm rõ ràng: (i) cả ba kiến trúc lai Titans kết hợp LMM với Attention đạt Perplexity thấp hơn đồng thời LMM (215,30), SWA (209,24), TTT-Linear (226,07) và Transformer++ (228,88 ở 4K; 290,42 ở 8K), trong đó biến thể MAC tự cài đạt thấp nhất ở 4K (196,32) và 8K (234,35); (ii) bỏ lớp tích chập sau q, k, v làm PPL xấu đi mạnh nhất (−11,2%† ở 4K; −9,0%† ở 8K); (iii) hạ bộ nhớ MLP 2 lớp về tuyến tính (L_M = 1) khiến mức suy giảm mở rộng theo độ dài (−0,6% ở 1K → −3,7%† ở 4K → −7,8%† ở 8K); và (iv) **các chênh lệch nhỏ dưới 2%**: bỏ Weight Decay (+0,6% ở 4K; +1,1% ở 8K) và bỏ Persistent Memory (+0,5% ở 4K; +1,4% ở 8K) cho PPL nhỉnh nhẹ hơn LMM (ngược chiều bài báo gốc), còn bỏ Momentum hầu như không đổi trên toàn chuỗi (−0,3% ở 4K, dù xấu đi −2,6%† ở vùng đuôi 4K theo Bảng C.1). Với 1 seed và biên độ < 2%, các hạng mục này chưa đủ cơ sở để phân biệt thực chất.",
        first=True,
    )

    add_figure(
        doc,
        FIG_DIR / "fig2_b3_ablation_ours.png",
        fig_num=2,
        caption="Mức cải thiện (+) hoặc suy giảm (−) Perplexity (%) của 12 biến thể so với gốc LMM tại 4K và 8K token (Bước 3 v3, số liệu của nhóm; dải xám biểu thị vùng chênh lệch ±2%).",
    )

    # 3.3 S-NIAH & Ngoại suy độ dài
    add_h2(doc, "Truy xuất Ngữ cảnh Dài S-NIAH và Độ ổn định Ngoại suy")
    add_p(
        doc,
        "Bảng 5 và Hình 3 tổng hợp hai phép đo ngoại suy độ dài trong lộ trình: (a) bài toán truy xuất S-NIAH tổng hợp (Bước 3 v1: d = 128, 2 lớp, cửa sổ W = 64, 16 token bền vững, khối cập nhật 32, huấn luyện 1.500 bước ở độ dài ≤ 4K, 1 seed, đánh giá 200 mẫu/ô tới 16K); và (b) độ trượt Perplexity vùng đuôi khi ngoại suy 2K → 16K của mô hình ngôn ngữ lớn hơn (Bước 4c: d = 384, 6 lớp, 22,9–27,9M tham số, 15M token, tốc độ học 3×10^{−4}, 32 cửa sổ mỗi độ dài).",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=5,
        caption="Độ chính xác Exact Match (%) trên S-NIAH-PK và S-NIAH-N (Bước 3 v1, huấn luyện ≤ 4K → ngoại suy 8K–16K, 1 seed, n = 200/ô) cùng độ trượt Perplexity vùng đuôi 2K → 16K (Bước 4c).",
        headers=[
            "Mô hình",
            "S-NIAH-PK (2K / 4K / 8K / 16K)",
            "S-NIAH-N (2K / 4K / 8K / 16K)",
            "Δ PPL đuôi (2K→16K)",
        ],
        rows=[
            ["**Titans (MAL)**", "**100,0 / 99,0 / 96,0 / 89,0**", "**95,5 / 90,5 / 86,5 / 70,0**", "**+7,6%** (trượt ít hơn TF++)"],
            ["Titans (LMM)", "96,0 / 94,0 / 83,0 / 60,0", "73,0 / 68,5 / 55,0 / 39,0", "—"],
            ["Titans (MAG)", "89,0 / 88,0 / 85,5 / 61,0", "56,0 / 53,0 / 33,0 / **6,5**", "—"],
            ["TTT-Linear", "75,5 / 65,5 / 52,0 / 41,0", "19,5 / 11,5 / 0,5 / 0,0", "—"],
            ["SWA (cửa sổ trượt)", "0,0 / 0,0 / 0,0 / 0,0", "0,0 / 0,0 / 0,0 / 0,0", "+3,7% (mù xa)"],
            ["Transformer++ (RoPE)", "—", "—", "+34,8% (tăng mạnh)"],
        ],
        col_widths_dxa=[1440, 2000, 1940, 1509],
        alignments=["L", "C", "C", "R"],
        font_pt=8.1,
    )

    add_p(
        doc,
        "Trên S-NIAH ở độ dài ngoại suy 16K (gấp 4 lần độ dài huấn luyện), **Titans (MAL)** đạt **89,0%** trên S-NIAH-PK và **70,0%** trên S-NIAH-N, bỏ xa TTT-Linear (41,0% và 0,0%) và SWA (0,0%). Tuy nhiên, hiệu năng giữa các biến thể Titans phân hóa rất mạnh: **Titans (MAG) chỉ đạt 6,5% trên S-NIAH-N ở 16K**, thấp hơn nhiều so với MAL (70,0%) và LMM (39,0%). Trên phép đo ngoại suy ngôn ngữ 2K → 16K (Bước 4c), Transformer++ tăng vọt +34,8% Perplexity vùng đuôi (193,1 → 260,2), trong khi MAL chỉ tăng +7,6% và đi ngang ở đoạn 8K → 16K (290,0 → 287,8), dù mức PPL tuyệt đối của MAL ở Bước 4 (265,7) vẫn cao hơn SWA (190,2) và Transformer++ (197,0) do phải nới khối cập nhật lên 64 để vừa 16 GB VRAM.",
        first=True,
    )

    add_figure(
        doc,
        FIG_DIR / "fig3_sniah_ours.png",
        fig_num=3,
        caption="Độ chính xác truy xuất S-NIAH-PK (A) và S-NIAH-N (B) của các mô hình theo độ dài 1K–16K (Bước 3 v1, số liệu của nhóm; vùng tô màu là miền ngoại suy > 4K).",
    )

    # 3.4 Benchmark tổng hợp MAD (Đã sửa Transformer = 52,2%!)
    add_h2(doc, "Benchmark Tổng hợp MAD")
    add_p(
        doc,
        "Bảng 6 và Hình 4 báo cáo độ chính xác trung bình trên 2 seed của 5 mô hình trên 6 tác vụ benchmark MAD [14] trong Bước 3b v2 (d = 128, 2 lớp, khối cập nhật 4 cho chuỗi T ≤ 64 và 8 cho T = 128–192, tích chập sau q, k, v, 2.200 bước, 1.024 mẫu đánh giá mỗi tác vụ; toàn bộ 5 mô hình dùng chung siêu tham số và seed).",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=6,
        caption="Độ chính xác (%) trên 6 tác vụ benchmark MAD (Bước 3b v2, trung bình 2 seed, cùng ngân sách và siêu tham số cho cả 5 mô hình).",
        headers=[
            "Tác vụ MAD",
            "Titans (MAL)",
            "Titans (LMM)",
            "TTT-Linear",
            "Transformer*",
            "SWA (W=16)",
        ],
        rows=[
            ["Compression", "21,1", "18,4", "16,5", "15,4", "**22,5**"],
            ["In-Context Recall", "**100,0**", "99,1", "**100,0**", "18,4*", "77,3"],
            ["Noisy Recall", "**100,0**", "99,0", "**100,0**", "14,7*", "73,9"],
            ["Fuzzy Recall", "**99,6**", "73,2", "77,4", "94,8", "47,5"],
            ["Selective Copy", "**98,2**", "71,6", "93,5", "70,0", "6,0"],
            ["Memorization", "**100,0**", "**100,0**", "**100,0**", "**100,0**", "**100,0**"],
            ["**Trung bình 6 tác vụ**", "**86,5**", "76,9", "81,2", "—*", "54,5"],
        ],
        col_widths_dxa=[1780, 1120, 1020, 1020, 1020, 929],
        alignments=["L", "R", "R", "R", "R", "R"],
        font_pt=8.1,
        footnote="*Chú thích:* Không tính trung bình cho Transformer∗ vì ở cấu hình batch = 32 và 2.200 bước huấn luyện, mô hình chưa hội tụ trên hai tác vụ In-Context Recall (18,4%) và Noisy Recall (14,7%), nên giá trị trung bình (52,2%) phản ánh baseline chưa huấn luyện đủ thay vì năng lực kiến trúc.",
    )

    add_p(
        doc,
        "Trong bốn mô hình hội tụ đầy đủ, **Titans (MAL)** đạt trung bình 6 tác vụ cao nhất (**86,5%**), vượt TTT-Linear (81,2%), Titans (LMM) (76,9%) và SWA (54,5%); Transformer∗ không đưa vào so sánh trung bình do chưa hội tụ trên hai tác vụ truy hồi cơ bản. Phân tích chi tiết từng tác vụ cho thấy bức tranh cân bằng hơn: trên ba tác vụ *In-Context Recall*, *Noisy Recall* và *Memorization*, MAL chỉ **ngang bằng** TTT-Linear (cùng đạt ~100%); lợi thế trung bình của MAL chủ yếu đến từ hai tác vụ **Fuzzy Recall** (99,6% so với 77,4%) và **Selective Copy** (98,2% so với 93,5%). Trong khi đó, trên tác vụ nén *Compression*, **SWA đạt cao nhất (22,5%)**, nhỉnh hơn MAL (21,1%) và LMM (18,4%), dù cả hai biến thể Titans vẫn cao hơn TTT-Linear (16,5%) và Transformer∗ (15,4%).",
        first=True,
    )

    add_figure(
        doc,
        FIG_DIR / "fig4_mad_ours.png",
        fig_num=4,
        caption="Độ chính xác (%) của 5 mô hình trên 6 tác vụ benchmark MAD và điểm trung bình tổng hợp (Bước 3b v2, trung bình 2 seed, số liệu của nhóm).",
    )

    # 3.5 Dung lượng bộ nhớ & Độ sâu L_M (Bước 2 v2 — nêu thẳng kết quả ngược!)
    add_h2(doc, "Dung lượng Bộ nhớ Phi tuyến và Ảnh hưởng Độ sâu Bộ nhớ")
    add_p(
        doc,
        "Bảng 7 trình bày kết quả Bước 2 v2 đánh giá theo độ sâu bộ nhớ L_M ∈ {1, 2, 3, 4}: (a) bài đo dung lượng khóa–giá trị cố định độ rộng tầng ẩn h = 128 (4 lượt ghi, trung bình 3 seed); và (b) đo thông lượng huấn luyện trên GPU T4 (0 OOM) kèm Perplexity vùng đuôi tại 4K trên mô hình ngôn ngữ cỡ nhỏ (d = 128, 3M token, 366 bước, 1 seed).",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=7,
        caption="Dung lượng truy hồi khóa–giá trị (h = 128, 4 lượt ghi, 3 seed) và thông lượng huấn luyện / PPL đuôi 4K trên GPU T4 theo độ sâu L_M (Bước 2 v2).",
        headers=[
            "Mô hình",
            "KV N=256",
            "KV N=512",
            "KV N=1024",
            "Thông lượng T4 (tok/s)",
            "PPL đuôi@4K* ↓",
        ],
        rows=[
            ["TTT-Linear (tuyến tính)", "70,2%", "30,6%", "9,8%", "12.723", "1.253"],
            ["Titans L_M = 1 (tuyến tính)", "77,2%", "34,0%", "9,6%", "4.500", "1.028"],
            ["TTT-MLP (h = 128)", "73,0%", "57,4%", "30,7%", "—", "—"],
            ["**Titans L_M = 2 (h = 128)**", "**97,1%**", "**72,1%**", "**36,7%**", "3.332", "1.036"],
            ["**Titans L_M = 3 (h = 128)**", "93,0%", "**71,9%**", "**35,7%**", "1.329", "1.056"],
            ["Titans L_M = 4 (h = 128)", "76,2%", "52,5%", "28,5%", "1.127", "1.071"],
        ],
        col_widths_dxa=[1960, 820, 820, 860, 1340, 1089],
        alignments=["L", "R", "R", "R", "R", "R"],
        font_pt=8.1,
        footnote="*Lưu ý:* Cột PPL đuôi@4K đo ở ngân sách 3M token (366 bước) có giá trị > 1.000, cho thấy mô hình **chưa hội tụ**; số liệu giữ lại nhằm thể hiện minh bạch xu hướng ngược chiều bài báo gốc ở quy mô nhỏ.",
    )

    add_p(
        doc,
        "Bảng 7 ghi nhận đồng thời cả lợi thế phi tuyến lẫn giới hạn theo độ sâu: (i) trên bài đo dung lượng khóa–giá trị tại N = 512, bộ nhớ phi tuyến L_M = 2 (72,1%) và L_M = 3 (71,9%) vượt xa bộ nhớ tuyến tính L_M = 1 (34,0%) và TTT-Linear (30,6%) hơn +38 điểm phần trăm, đồng thời cao hơn TTT-MLP cùng độ rộng (57,4%); (ii) thông lượng huấn luyện trên T4 giảm đơn điệu theo độ sâu từ 4.500 xuống 1.127 token/giây (0 OOM); tuy nhiên (iii) **cả hai chỉ số theo chiều tăng độ sâu đều ngược bài báo gốc ở quy mô này**: dung lượng KV giảm mạnh tại L_M = 4 (52,5% so với 72,1% ở L_M = 2) và PPL trên mô hình ngôn ngữ 3M token chưa hội tụ xấu dần từ L_M = 1 đến L_M = 4 (1.028 → 1.071), dù cả bốn độ sâu vẫn thấp hơn TTT-Linear (1.253).",
        first=True,
    )

    # ------------------------------------------------------------------
    # 4. THẢO LUẬN (DISCUSSION — BẢNG ĐỐI CHIẾU HƯỚNG, GIỚI HẠN & WEB DEMO)
    # ------------------------------------------------------------------
    add_h1(doc, "Thảo luận")

    add_h2(doc, "Đối chiếu Hướng tác động với Bài báo gốc Titans")
    add_p(
        doc,
        "Do mô hình trong dự án (4,5M–27,9M tham số, 3M–15M token) nhỏ hơn bài báo gốc [3] (170M–1,3B tham số, 15B–100B token) từ 2 đến 4 bậc độ lớn, việc so sánh trực tiếp giá trị Perplexity hay độ chính xác tuyệt đối là không có ý nghĩa. Thay vào đó, Bảng 8 tổng hợp đối chiếu theo **hướng tác động** (*cùng chiều*, *ngược chiều* hoặc *chưa đủ cơ sở kết luận*) giữa các tuyên bố cốt lõi của bài báo gốc và kết quả đo đạc của nhóm.",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num=8,
        caption="Tổng hợp đối chiếu theo hướng tác động giữa các tuyên bố chính của bài báo gốc Titans [3] và kết quả thực nghiệm lộ trình của nhóm ở quy mô nhỏ.",
        headers=[
            "Tuyên bố của bài báo gốc [3]",
            "Kết quả đo đạc của nhóm (quy mô nhỏ)",
            "Đối chiếu hướng",
        ],
        rows=[
            ["Kiến trúc lai (MAC/MAL/MAG) vượt LMM, SWA, TTT, TF++ (Bảng 1, 4)", "Cả 3 hybrid (196–199 @4K) thấp hơn LMM (215), SWA (209), TTT (226), TF++ (229)", "**Cùng chiều**"],
            ["MAC mạnh nhất ở ngữ cảnh dài (Bảng 4)", "MAC tự cài đạt PPL thấp nhất ở 4K (196,32) và 8K (234,35)", "**Cùng chiều**"],
            ["Conv1D sau q, k, v và bộ nhớ sâu (L_M≥2) có vai trò thiết yếu (Bảng 4)", "Bỏ Conv xấu −11,2%†; Linear (L_M=1) xấu dần −3,7%→−7,8%†; KV phi tuyến +38đ", "**Cùng chiều**"],
            ["Titans vượt TTT trên S-NIAH và ngoại suy tốt hơn TF++ (Bảng 2)", "MAL đạt 89% PK / 70% N @16K (> TTT 41% / 0%); PPL đuôi trượt +7,6% < TF++ +34,8%; nhưng MAG chỉ 6,5%", "**Cùng chiều** *(trừ MAG)*"],
            ["Titans mạnh trên benchmark tổng hợp MAD (Bảng 10)", "MAL trung bình cao nhất (86,5% > TTT 81,2%), chủ yếu nhờ 2/6 tác vụ; ngang TTT ở 3/6; SWA nhất Compression", "**Cùng chiều** *(cục bộ)*"],
            ["Độ sâu càng lớn càng chậm khi huấn luyện (Hình 8)", "Thông lượng T4 giảm đơn điệu: 4.500 → 3.332 → 1.329 → 1.127 tok/s", "**Cùng chiều**"],
            ["Độ sâu L_M=1→4 cải thiện PPL và dung lượng (Hình 3, 7)", "LM 3M tok (1 seed, PPL >1.000 chưa hội tụ) tăng 1.028→1.071; KV giảm ở L_M=4 (52,5%)", "**Chưa đủ cơ sở**"],
            ["Weight Decay, Momentum, Persistent cải thiện LM (Bảng 4)", "Bỏ Decay (+0,6%) & Persistent (+0,5%) nhỉnh nhẹ; bỏ Mom −0,3% (đuôi −2,6%†); đều <2% ở 1 seed", "**Chưa đủ cơ sở**"],
        ],
        col_widths_dxa=[2320, 3260, 1309],
        alignments=["L", "L", "C"],
        font_pt=7.8,
    )

    add_p(
        doc,
        "Bảng 8 cho thấy hai nhóm nguyên nhân chính đứng sau các kết quả cùng chiều và chưa đủ cơ sở kết luận. Trước hết, bằng chứng A/B ở Bảng 3 cho thấy việc thay thế hàm kẹp mềm sàn c/2 bằng cắt norm cứng là điều kiện thiết yếu để cơ chế ghi chọn lọc của Titans hoạt động (đưa S-NIAH văn bản thật từ 0% lên 50–72%), qua đó mới quan sát được các xu hướng nhất quán với bài báo gốc trên LM, S-NIAH và MAD khi kết hợp chuẩn hóa MAC, tích chập sau q, k, v và nhịp cập nhật khối. Ngược lại, đối với hai hàng *Chưa đủ cơ sở* (độ sâu L_M = 3–4 và cổng quên/tiền tố ở Bảng 4 và Bảng 7), nhóm đặt **giả thuyết cần kiểm chứng thêm ở quy mô lớn hơn** rằng ở 3M–15M token và độ dài 4K–8K, bộ nhớ MLP 2 lớp có thể chưa bão hòa nên lợi ích của cổng quên chưa bộc lộ, còn mạng MLP 3–4 lớp có thể cần nhiều bước huấn luyện hơn để tối ưu vòng trong hiệu quả.",
        first=True,
    )

    add_h2(doc, "Giới hạn Quy mô, Phần cứng và Hệ thống Web Demo")
    add_p(
        doc,
        "**Giới hạn thực nghiệm.** Bên cạnh chênh lệch 2–4 bậc về kích thước mô hình và ngân sách dữ liệu, nghiên cứu chịu bốn giới hạn thực tế: (1) **khác biệt cài đặt phần mềm**: thư viện titans-pytorch 0.6.0 [4] chạy quét tuần tự bằng PyTorch thuần (không có nhân song song hóa hợp nhất như bài báo gốc), khiến thông lượng giảm một nửa mỗi khi độ dài L gấp đôi (Bước 1) và buộc phải tăng khối cập nhật lên 64 ở mô hình 6 lớp (Bước 4) để vừa 16 GB VRAM — đây là hạn chế cài đặt kỹ thuật, không phải bác bỏ kết quả Hình 10 của bài báo gốc; (2) do hạn mức GPU, các thực nghiệm LM lớn (Bước 3 v3, Bước 3 v1, Bước 2 v2 LM) chỉ chạy 1 seed — khoảng tin cậy bootstrap 95% chỉ đánh giá độ ổn định trên tập cửa sổ kiểm thử, chưa đo phương sai giữa các seed; (3) trên bài thử nghiệm zero-shot S-NIAH tiếng Việt ở 15M token (Bước 5) và cấu hình gắn adapter bộ nhớ lên mô hình ngôn ngữ đóng băng (Bước 7), cả Titans lẫn đối chứng đều đạt 0% Exact Match, xác nhận ngưỡng dữ liệu 15M token chưa đủ hình thành khả năng hỏi–đáp zero-shot; và (4) nhóm chưa chạy tinh chỉnh BABILong [12] cũng như chưa bao phủ 3 miền ngoài ngôn ngữ.",
        first=True,
    )
    add_p(
        doc,
        "**Hệ thống Web Demo kiểm chứng.** Để hỗ trợ đánh giá trực quan bên cạnh các bảng số liệu, nhóm phát triển ứng dụng web tương tác (backend FastAPI, frontend React/TypeScript) cho phép nạp tài liệu tiếng Việt, đặt câu hỏi và đối chiếu đồng thời các chế độ suy luận. Hệ thống thực thi nguyên tắc không gán cứng kết quả (mọi số liệu đến từ lượt chạy thực hoặc tệp log có gắn nguồn), bảo toàn tính bất biến của trọng số mô hình nền sau truy vấn và hiển thị cảnh báo minh bạch khi mô hình adapter chưa vượt ngưỡng truy xuất (chi tiết kiến trúc và bộ kiểm thử tự động tại Phụ lục C.2).",
    )

    # ------------------------------------------------------------------
    # 5. KẾT LUẬN (CONCLUSION)
    # ------------------------------------------------------------------
    add_h1(doc, "Kết luận")
    add_p(
        doc,
        "Nghiên cứu đã tiến hành phân tích lý thuyết, chuẩn hóa cài đặt và kiểm chứng thực nghiệm kiến trúc *Titans: Learning to Memorize at Test Time* trên 1 GPU T4 16 GB, thực hiện đầy đủ 1/10 (MAD) và một phần 5/10 nhóm bài thử nghiệm miền ngôn ngữ của bài báo gốc. Đóng góp thực tiễn nổi bật của nhóm là xác định qua đo đạc thiết kế gây tác dụng phụ ngưỡng sàn c/2 trong hàm chuẩn hóa gradient của thư viện titans-pytorch 0.6.0 và thay thế bằng phép cắt norm cứng (đối chứng A/B trên cùng S-NIAH và seed nâng độ chính xác từ 0% lên 50–72%), cùng với việc tự cài đặt biến thể MAC trên cùng khung mô hình ngôn ngữ, đưa tích chập nhân quả về sau phép chiếu q, k, v và đồng bộ giao thức đánh giá. Ở quy mô nhỏ, kết quả ghi nhận các xu hướng nhất quán với bài báo gốc về hiệu ứng cộng hưởng của bộ ba kiến trúc lai MAC/MAL/MAG trên mô hình hóa ngôn ngữ 1K–8K, ưu thế của bộ nhớ phi tuyến 2 lớp và lớp tích chập, khả năng ngoại suy S-NIAH 16K của MAL (89% PK / 70% N) và điểm trung bình MAD cao nhất trong nhóm mô hình hội tụ (86,5%). Đồng thời, báo cáo chỉ rõ các giới hạn cần lưu ý như sự suy giảm của MAG trên S-NIAH-N (6,5%), các hạng mục chưa đủ cơ sở kết luận ở 1 seed (độ sâu L_M = 1 → 4, cổng quên) và hạn chế tốc độ của cài đặt PyTorch tuần tự.",
        first=True,
    )
    add_p(
        doc,
        "**Hướng phát triển.** Ba hướng mở rộng tiếp theo gồm: (1) chạy tinh chỉnh trên benchmark BABILong [12] (≤ 16K token) từ checkpoint MAL 318 MB đã huấn luyện; (2) xây dựng nhân song song hóa theo khối bằng Triton để kiểm chứng lại đường cong thông lượng theo độ dài chuỗi; và (3) mở rộng đánh giá nhiều seed (≥ 3 seed) ở ngân sách token lớn hơn nhằm xác định rõ ngưỡng tác dụng của cổng quên thích nghi và bộ nhớ sâu L_M ≥ 3.",
    )

    add_ack_paragraph(
        doc,
        "Lời cảm ơn.",
        "Nhóm tác giả xin cảm ơn Giảng viên hướng dẫn và Khoa Công nghệ thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng đã định hướng chuyên môn trong quá trình thực hiện đề tài, cùng nền tảng Kaggle đã cung cấp tài nguyên GPU T4 cho các thực nghiệm.",
    )
    add_ack_paragraph(
        doc,
        "Công bố lợi ích.",
        "Các tác giả tuyên bố không có xung đột lợi ích nào liên quan đến nội dung báo cáo này.",
    )

    # ------------------------------------------------------------------
    # TÀI LIỆU THAM KHẢO (14 TÀI LIỆU — SẮP ĐÚNG THỨ TỰ XUẤT HIỆN ĐẦU TIÊN)
    # ------------------------------------------------------------------
    add_h1(doc, "Tài liệu tham khảo", numbered=False)
    refs = [
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł., Polosukhin, I.: Attention is all you need. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 5998–6008 (2017)",
        "Tay, Y., Dehghani, M., Bahri, D., Metzler, D.: Efficient Transformers: A survey. ACM Computing Surveys **55**(6), 1–28 (2022)",
        "Behrouz, A., Zhong, P., Mirrokni, V.: Titans: Learning to memorize at test time. In: Advances in Neural Information Processing Systems (NeurIPS) (2025)",
        "Wang, P.: titans-pytorch: Unofficial PyTorch implementation of Titans (version 0.6.0). GitHub repository, https://github.com/lucidrains/titans-pytorch, truy cập 12/2026",
        "Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., Liu, Y.: RoFormer: Enhanced Transformer with rotary position embedding. Neurocomputing **568**, 127063 (2024)",
        "Katharopoulos, A., Vyas, A., Pappas, N., Fleuret, F.: Transformers are RNNs: Fast autoregressive Transformers with linear attention. In: ICML, PMLR, vol. 119, pp. 5156–5165 (2020)",
        "Dao, T., Gu, A.: Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In: ICML, PMLR, vol. 235, pp. 10041–10071 (2024)",
        "Yang, S., Wang, B., Zhang, Y., Shen, Y., Kim, Y.: Parallelizing linear transformers with the delta rule over sequence length. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 37 (2024)",
        "Hsieh, C.P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., Ginsburg, B.: RULER: What's the real context size of your long-context language models? In: COLM (2024)",
        "Sun, Y., Li, X., Dalal, K., Xu, J., Vikram, A., Zhang, G., Dubois, Y., Chen, X., Wang, X., Koyejo, S., Hashimoto, T., Guestrin, C.: Learning to (learn at test time): RNNs with expressive hidden states. arXiv preprint arXiv:2407.04620 (2024)",
        "Shazeer, N.: GLU variants improve Transformer. arXiv preprint arXiv:2002.05202 (2020)",
        "Kuratov, Y., Bulatov, A., Anokhin, P., Rodkin, I., Sorokin, D., Sorokin, A., Burtsev, M.: BABILong: Testing the limits of LLMs with long context reasoning-in-a-haystack. In: NeurIPS Datasets and Benchmarks (2024)",
        "Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., Wolf, T.: The FineWeb datasets: Decanting the web for the finest text data at scale. In: NeurIPS Datasets and Benchmarks (2024)",
        "Poli, M., Thomas, A.W., Nguyen, E., Ponnusamy, P., Deiseroth, B., Kersting, K., Suzuki, T., Hie, B., Ermon, S., Ré, C., Zhang, C., Massaroli, S.: Mechanistic design and scaling of hybrid architectures (MAD). In: ICML, PMLR, vol. 235 (2024)",
    ]
    for rf in refs:
        add_ref(doc, rf)

    # ==================================================================
    # PHỤ LỤC A, B, C (RÚT GỌN 4–5 TRANG → TỔNG TOÀN BÀI ≤ 20 TRANG)
    # ==================================================================
    doc.add_page_break()

    # ------------------------------------------------------------------
    # PHỤ LỤC A: CÔNG THỨC MỞ RỘNG & BẢNG SIÊU THAM SỐ ROADMAP
    # ------------------------------------------------------------------
    add_h1(doc, "Phụ lục A. Công thức Toán mở rộng và Bảng Siêu tham số", numbered=False)

    add_h2(doc, "A.1 Song song hóa theo khối của Titans và Dạng đối ngẫu TTT-Linear", numbered=False)
    add_p(
        doc,
        "Để giảm thao tác tuần tự khi huấn luyện, Titans chia chuỗi thành các khối kích thước b (`mem_batch`) và tính gradient của mọi token trong khối tại trạng thái đầu khối ℳ_{t′} (t′ = t − (t mod b)) [3]. Với hệ số suy giảm lũy tích β_t = ∏_{j=1}^{t} (1 − α_j), cập nhật trong khối viết gọn thành:",
        first=True,
    )

    eq_a1 = (
        _msub(_mr("ℳ", italic=False), _mr("t"))
        + _mr(" = ", italic=False)
        + _mfrac(_msub(_mr("β"), _mr("t")), _msub(_mr("β"), _mr("t′")))
        + _msub(_mr("ℳ", italic=False), _mr("t′"))
        + _mr(" − ", italic=False)
        + _msubsup(_mr("∑", italic=False), _mr("i=t′+1"), _mr("t"))
        + _mfrac(_msub(_mr("β"), _mr("t")), _msub(_mr("β"), _mr("i")))
        + _msub(_mr("θ"), _mr("i"))
        + _mr("∇ℓ", italic=False)
        + _mdelim(_msub(_mr("ℳ", italic=False), _mr("t′")) + _mr("; ", italic=False) + _msub(_mr("x"), _mr("i")))
    )
    add_equation(doc, eq_a1, "A.1")

    add_p(
        doc,
        "Đối chứng TTT-Linear (`web/reference/ttt_core.py`) thực thi cập nhật theo mini-batch bằng dạng đối ngẫu với mặt nạ tam giác dưới nhân quả L_mask mà không cần cụ thể hóa các ma trận trung gian W_1, ..., W_{b−1}:",
        first=True,
    )

    eq_a2 = (
        _mr("Z")
        + _mr(" = ", italic=False)
        + _mr("Q")
        + _msub(_mr("W"), _mr("0", italic=False))
        + _mr(" − ", italic=False)
        + _mdelim(
            _mr("η ⊙ ")
            + _mdelim(_mr("Q") + _msup(_mr("K"), _mr("T", italic=False)) + _mr(" ⊙ ") + _msub(_mr("L"), _mr("mask", italic=False)))
        )
        + _mr("∇ℓ", italic=False)
        + _mdelim(_msub(_mr("W"), _mr("0", italic=False)) + _mr("; K, V"))
    )
    add_equation(doc, eq_a2, "A.2")

    add_h2(doc, "A.2 Chi tiết Cài đặt mac_lm và Bảng Siêu tham số Lộ trình", numbered=False)
    add_p(
        doc,
        "Lớp `MACAttention` (`roadmap/common/layers.py`) đặt trên cùng khung LM (chung embedding, RMSNorm, RoPE, SwiGLU): mỗi token i trong khối độ dài W nhìn thấy đồng thời P = 16 token bền vững đầu chuỗi, đầu ra truy xuất bộ nhớ dài hạn trong cùng khối theo mặt nạ nhân quả `jm ≤ i`, và cửa sổ trượt W token gần nhất. Các lớp hỗ trợ khác trong `roadmap/common/titans_patch.py` gồm `fix_memory_params` (nhân bản liên tục tham số bộ nhớ chia sẻ stride-0 giữa các head) và `DecayCap` (tính ở `float32` tránh tràn số `fp16` khi đặt hệ số quên bằng 0). Bảng A.1 liệt kê đầy đủ siêu tham số lộ trình.",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num="A.1",
        caption="Cấu hình siêu tham số cho toàn bộ các thực nghiệm lộ trình trong result/roadmap/.",
        headers=[
            "Tham số",
            "Bước 2 v2 (Độ sâu)",
            "Bước 3 v3 (LM)",
            "Bước 3 v1 (NIAH)",
            "Bước 3b v2 (MAD)",
            "Bước 4 / 4c",
        ],
        rows=[
            ["d_model / n_layers", "128 / 2", "128 / 2", "128 / 2", "128 / 2", "384 / 6"],
            ["Số head / Cửa sổ W", "4 / 64", "4 / 256", "4 / 64", "4 / 16", "6 / 512"],
            ["chunk / mem_batch", "16 / 16", "16 / 16", "16 / 32", "4 (≤64) / 8", "64 / 64"],
            ["conv_mode", "qkv", "qkv", "pre", "qkv", "pre"],
            ["n_persist / L_M", "16 / 1..4", "16 / 2", "16 / 2", "16 / 2", "16 / 2"],
            ["Ngân sách train", "3M tok (366b)", "15M tok (1.831b)", "1.500 bước", "2.200 bước", "15M tok (915b)"],
            ["Độ dài train / test", "1K / 256–4K", "1K / 1–8K", "≤4K / 1–16K", "32–192", "2K / 512–16K"],
            ["Optimizer / LR", "AdamW / 5e-4", "AdamW / 8e-4", "AdamW / 1e-3", "AdamW / 6e-4", "AdamW / 3e-4"],
            ["Warmup / WD / Seed", "10% / 0,1 / 3;1", "10% / 0,1 / 1", "10% / 0,1 / 1", "10% / 0,01 / 2", "10% / 0,1 / 1"],
        ],
        col_widths_dxa=[1440, 1120, 1140, 1080, 1080, 1029],
        alignments=["L", "C", "C", "C", "C", "C"],
        font_pt=7.8,
    )

    # ------------------------------------------------------------------
    # PHỤ LỤC B: MÃ NGUỒN GỐC titans-pytorch 0.6.0, BẢN VÁ & KIỂM TOÁN
    # ------------------------------------------------------------------
    add_h1(doc, "Phụ lục B. Mã nguồn Gốc Thư viện, Bản vá và Kiểm toán", numbered=False)

    add_h2(doc, "B.1 Mã nguồn gốc trong titans-pytorch 0.6.0 so với Bản vá Cắt cứng", numbered=False)
    add_p(
        doc,
        "Trích nguyên văn hàm `softclamp_max` và `softclamp_grad_norm` tại tệp `titans_pytorch/neural_memory.py` (dòng 145–159, gói PyPI `titans-pytorch==0.6.0`, kho `lucidrains/titans-pytorch` [4]). Có thể thấy trực tiếp tại dòng 147: khi `norm → 0`, `tanh(0) = 0` khiến `clamped_norm → half_max_value = max_value / 2`:",
        first=True,
    )
    add_code_block(
        doc,
        [
            "# Nguyên văn titans_pytorch/neural_memory.py (titans-pytorch==0.6.0, dòng 145-159)",
            "def softclamp_max(t, max_value):",
            "    half_max_value = max_value / 2",
            "    return ((t / half_max_value).tanh() * half_max_value) + half_max_value",
            "",
            "def softclamp_grad_norm(t, max_value):",
            "    if is_empty_tensor(t): return t",
            "    t, inverse = pack_one_with_inverse(t, 'bn *')",
            "    norm = t.norm(dim = -1, keepdim = True)",
            "    clamped_norm = softclamp_max(norm, max_value)",
            "    t = t * (clamped_norm / norm)",
            "    return inverse(t)",
        ],
    )

    add_p(
        doc,
        "Bản vá thay thế trong `roadmap/common/titans_patch.py` ghi đè hàm toàn cục trên bằng cắt norm cứng kèm biến đếm kiểm toán `CALLS` (kiểm định đơn vị tại `roadmap/tests/test_common.py::test_hard_clip_patch`):",
        first=True,
    )
    add_code_block(
        doc,
        [
            'MODE = {"clip": "hard"}',
            'CALLS = {"soft": 0, "hard": 0}  # ghi vào trường clip_calls của tệp JSON',
            "def _grad_clip(t, max_value):",
            '    if MODE["clip"] == "soft":',
            '        CALLS["soft"] += 1; return _SOFTCLAMP(t, max_value)',
            '    CALLS["hard"] += 1',
            "    if t.numel() == 0: return t",
            "    n = t.flatten(1).norm(dim=-1).clamp_min(1e-12)",
            "    scale = (max_value / n).clamp(max=1.0)",
            "    return t * scale.view(-1, *[1] * (t.dim() - 1))",
            "_tnm.softclamp_grad_norm = _grad_clip",
        ],
    )

    add_h2(doc, "B.2 Nhật ký Kiểm toán Toàn bộ Lộ trình (result/roadmap/)", numbered=False)
    add_lncs_table(
        doc,
        tab_num="B.1",
        caption="Thống kê gọi hàm cắt gradient (clip_calls) trích trực tiếp từ các tệp JSON kết quả trong result/roadmap/.",
        headers=[
            "Thực nghiệm & Tệp JSON trong result/roadmap/",
            "clip_calls.soft",
            "clip_calls.hard",
            "Hợp lệ",
        ],
        rows=[
            ["Bước 1 tốc độ (`b1/throughput_d128.json` & `d384`)", "0", "229.766", "100%"],
            ["Bước 2 v2 độ sâu (`b2_v2/lm_depth_ppl.json` + train)", "0", "1.596.262", "100%"],
            ["Bước 3 v1 S-NIAH (`b3/ablation_k*.json`)", "0", "16.215.528", "100%"],
            ["Bước 3 v3 LM (`b3_v3/ablation_lm_v3.json`)", "0", "6.845.234", "100%"],
            ["Bước 3b v2 MAD (`b3b_v2/mad_v2.json`)", "0", "5.571.072", "100%"],
            ["Bước 4 (`b4_lr/run_mal`) & 4c (`b4c_b5/ppl_length.json`)", "0", "4.691.064", "100%"],
        ],
        col_widths_dxa=[3360, 1100, 1340, 1089],
        alignments=["L", "R", "R", "C"],
        font_pt=8.0,
    )

    # ------------------------------------------------------------------
    # PHỤ LỤC C: SỐ LIỆU PPL VÙNG ĐUÔI (TAIL) & HỆ THỐNG WEB DEMO
    # ------------------------------------------------------------------
    add_h1(doc, "Phụ lục C. Perplexity Vùng đuôi (Bước 3 v3) và Web Demo", numbered=False)

    add_h2(doc, "C.1 Perplexity Vùng đuôi và Kiểm định Bootstrap 95% CI (Bước 3 v3)", numbered=False)
    add_p(
        doc,
        "Bảng C.1 cung cấp toàn bộ chỉ số `ppl_tail` (tính trên 25% token cuối của mỗi cửa sổ kiểm thử tại 1K, 4K và 8K token) tương ứng với Bảng 4 trong thân bài. Dấu † biểu thị khoảng tin cậy bootstrap 95% trên 32 cửa sổ (1 seed) không chứa 0 khi so cặp với gốc LMM.",
        first=True,
    )

    add_lncs_table(
        doc,
        tab_num="C.1",
        caption="Perplexity vùng đuôi (ppl_tail ↓) của 12 biến thể tại 1K, 4K và 8K token (Bước 3 v3, 1 seed, 32 cửa sổ kiểm thử).",
        headers=[
            "Biến thể",
            "Tail@1K ↓",
            "Tail@4K ↓ (Δ%)",
            "Tail@8K ↓ (Δ%)",
            "CI 95% cửa sổ (4K / 8K)",
        ],
        rows=[
            ["**MAC (tự cài)**", "198,62", "**213,59 (+9,0%†)**", "**265,95 (+10,9%†)**", "Hơn / Hơn"],
            ["**MAL**", "**196,56**", "217,48 (+7,4%†)", "268,92 (+9,9%†)", "Hơn / Hơn"],
            ["**MAG**", "203,26", "214,60 (+8,6%†)", "**264,09 (+11,6%†)**", "Hơn / Hơn"],
            ["LMM đầy đủ (gốc)", "214,30", "234,79 (0,0%)", "298,60 (0,0%)", "Gốc tham chiếu"],
            ["w/o Convolution (qkv)", "233,54", "261,31 (−11,3%†)", "326,44 (−9,3%†)", "Thua / Thua"],
            ["Linear Memory (L_M=1)", "217,83", "254,94 (−8,6%†)", "340,74 (−14,1%†)", "Thua / Thua"],
            ["w/o Momentum", "212,32", "240,83 (−2,6%†)", "297,69 (+0,3%)", "Thua / Ngang"],
            ["w/o Persistent Memory", "216,40", "235,80 (−0,4%)", "292,33 (+2,1%)", "Ngang / Ngang"],
            ["w/o Weight Decay", "214,73", "233,79 (+0,4%)", "292,79 (+1,9%†)", "Ngang / Hơn (<2%)"],
            ["SWA (W = 256)", "213,71", "221,16 (+5,8%†)", "268,22 (+10,2%†)", "Thua 3 hybrid"],
            ["TTT-Linear", "222,34", "248,68 (−5,9%†)", "322,11 (−7,9%†)", "Thua / Thua"],
            ["Transformer++", "217,05", "270,67 (−15,3%†)", "366,21 (−22,6%†)", "Thua / Thua"],
        ],
        col_widths_dxa=[1560, 820, 1460, 1520, 1529],
        alignments=["L", "R", "R", "R", "C"],
        font_pt=7.9,
    )

    add_h2(doc, "C.2 Kiến trúc Web Demo và Bộ Kiểm thử Tái lập", numbered=False)
    add_bullet(
        doc,
        "**Backend API (`web/backend/main.py`):** Quản lý vòng đời phiên (`create_session`, `ingest`, `query`, `reset`), chạy đồng thời 4 chế độ đối chứng (`window`, `full`, `titans`, `ttt_linear`), kiểm tra checksum tham số mô hình nền sau suy luận và xuất kết quả JSON.",
    )
    add_bullet(
        doc,
        "**Frontend UI (`web/frontend/src/`):** Cung cấp các trang *Memory Lab*, *Kiểm tra truy xuất* (so hạng xác suất 4 chế độ theo đáp án do người kiểm tra nhập) và *Bằng chứng & Benchmark* kèm biểu ngữ cảnh báo giới hạn cổng truy xuất (retrieval gate).",
    )
    add_bullet(
        doc,
        "**Kiểm thử tự động & tái lập:** Toàn bộ bộ kiểm thử đơn vị và nhân quả (`pytest` 25/25 bài kiểm tra) cùng kịch bản kiểm tra khói `python roadmap/smoke_all.py` (13/13 kịch bản) đều đạt. Báo cáo và toàn bộ 4 hình vẽ được tái tạo tự động bằng `python roadmap/lncs_report/prepare_figures.py` và `python roadmap/lncs_report/build_lncs_report.py`.",
    )

    doc.save(str(OUT_DOCX))
    print(f"Generated revised LNCS report: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")
    return OUT_DOCX


if __name__ == "__main__":
    build_report()
