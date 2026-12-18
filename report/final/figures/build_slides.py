"""
build_slides.py
Tạo bộ 13 slide thuyết trình Đề tài 9 — Mini-GPT Tiếng Việt (AIT3001, UET-VNU)
theo style học thuật tối giản (16:9, nền trắng, Navy #1B365D & Blue #2B6CB0).

Cách chạy trên máy cá nhân:
  1. Đặt cùng thư mục với:
       - generate_figures.py
       - scaling_law_gpt_v1_bpe8192.png
       - data_scaling_scale7m.pdf
       - error_analysis_pos_v1_bpe8192_val.png
       - (tùy chọn) main.pdf
  2. Chạy:
       python generate_figures.py
       python build_slides.py
  3. Kết quả: MiniGPT_TiengViet_AIT3001_Slides.pptx
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

# ===== Bảng màu đồng bộ với style tham chiếu =====
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x2B, 0x6C, 0xB0)
DARK_TEXT = RGBColor(0x1F, 0x29, 0x37)
MUTED_GRAY = RGBColor(0x4B, 0x55, 0x63)
LIGHT_BORDER = RGBColor(0xD1, 0xD5, 0xDB)
ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

LIGHT_BLUE = RGBColor(0xEB, 0xF4, 0xFF)
GREEN = RGBColor(0x13, 0x73, 0x33)
LIGHT_GREEN = RGBColor(0xE6, 0xF4, 0xEA)
AMBER = RGBColor(0xB0, 0x60, 0x00)
LIGHT_AMBER = RGBColor(0xFE, 0xF7, 0xE0)
RED = RGBColor(0xB9, 0x1C, 0x1C)
LIGHT_RED = RGBColor(0xFE, 0xF2, 0xF2)

FONT_NAME = "Calibri"
OUT_PPTX = "MiniGPT_TiengViet_AIT3001_Slides.pptx"


def resolve_img(*candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Không tìm thấy file ảnh trong các đường dẫn: {candidates}")


def set_slide_bg_white(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_header_footer(slide, title, subtitle, footer_note, page_num):
    set_slide_bg_white(slide)

    # Tiêu đề slide
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.30), Inches(12.23), Inches(0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_NAME
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = NAVY

    # Đường kẻ ngang Navy
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.88), Inches(12.23), Inches(0.03))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Phụ đề
    sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.96), Inches(12.23), Inches(0.34))
    stf = sb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = subtitle
    sr.font.name = FONT_NAME
    sr.font.size = Pt(12)
    sr.font.color.rgb = MUTED_GRAY

    # Footer note
    fb = slide.shapes.add_textbox(Inches(0.55), Inches(6.98), Inches(11.60), Inches(0.36))
    ftf = fb.text_frame
    ftf.word_wrap = True
    ftf.margin_left = ftf.margin_right = ftf.margin_top = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = footer_note
    fr.font.name = FONT_NAME
    fr.font.size = Pt(10)
    fr.font.color.rgb = MUTED_GRAY

    # Số trang
    pb = slide.shapes.add_textbox(Inches(12.20), Inches(6.98), Inches(0.58), Inches(0.34))
    ptf = pb.text_frame
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = str(page_num)
    pr.font.name = FONT_NAME
    pr.font.size = Pt(10)
    pr.font.color.rgb = MUTED_GRAY


def add_bullets(slide, left, top, width, height, items, font_size=12, space_after=8):
    """items: list of (bold_lead, body_text)"""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead}: " if not lead.startswith("•") else f"{lead} "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = BLUE
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_NAME
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = DARK_TEXT
        else:
            r = p.add_run()
            r.text = f"• {body}"
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK_TEXT
    return tb


def add_card(slide, left, top, width, height, title, body_lines,
             fill_rgb=LIGHT_BLUE, border_rgb=BLUE, title_rgb=NAVY,
             title_size=11.5, body_size=10.5, bullet=False):
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                  Inches(left), Inches(top), Inches(width), Inches(height))
    rect.adjustments[0] = 0.06
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = border_rgb
    rect.line.width = Pt(1.0)

    # Tiêu đề card
    tb_t = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.10),
                                    Inches(width - 0.28), Inches(0.32))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_right = tf_t.margin_top = tf_t.margin_bottom = 0
    pt = tf_t.paragraphs[0]
    rt = pt.add_run()
    rt.text = title
    rt.font.name = FONT_NAME
    rt.font.size = Pt(title_size)
    rt.font.bold = True
    rt.font.color.rgb = title_rgb

    # Nội dung card
    tb_b = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.42),
                                    Inches(width - 0.28), Inches(height - 0.50))
    tf_b = tb_b.text_frame
    tf_b.word_wrap = True
    tf_b.margin_left = tf_b.margin_right = tf_b.margin_top = tf_b.margin_bottom = 0
    for i, line in enumerate(body_lines):
        p = tf_b.paragraphs[0] if i == 0 else tf_b.add_paragraph()
        p.space_after = Pt(4)
        p.line_spacing = 1.12
        if isinstance(line, tuple):
            lead, txt = line
            r1 = p.add_run()
            r1.text = ("• " if bullet else "") + lead + ": "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(body_size)
            r1.font.bold = True
            r1.font.color.rgb = title_rgb
            r2 = p.add_run()
            r2.text = txt
            r2.font.name = FONT_NAME
            r2.font.size = Pt(body_size)
            r2.font.color.rgb = DARK_TEXT
        else:
            r = p.add_run()
            r.text = ("• " if bullet else "") + line
            r.font.name = FONT_NAME
            r.font.size = Pt(body_size)
            r.font.color.rgb = DARK_TEXT
    return rect


def set_cell_border(cell, border_color="D1D5DB", border_width="6350"):
    tcPr = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", border_width)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", border_color)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def add_styled_table(slide, left, top, width, height, headers, rows,
                     col_widths=None, font_size=10.5, header_size=11.0,
                     aligns=None, highlight_rows=None):
    """highlight_rows: dict {row_idx_0_based_in_rows: (fill_rgb, text_rgb, bold_all)}"""
    highlight_rows = highlight_rows or {}
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table

    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    # Header
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_border(cell, "1B365D", "6350")
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[c_idx] if aligns else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_NAME
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    # Body
    for r_idx, row_data in enumerate(rows):
        hl = highlight_rows.get(r_idx)
        bg = hl[0] if hl else (WHITE if r_idx % 2 == 0 else ROW_ALT)
        for c_idx, val in enumerate(row_data):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_border(cell, "D1D5DB", "6350")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[c_idx] if aligns else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            if hl:
                r.font.bold = hl[2] or (c_idx == 0)
                r.font.color.rgb = hl[1]
            else:
                r.font.bold = (c_idx == 0)
                r.font.color.rgb = NAVY if c_idx == 0 else DARK_TEXT
    return shape


def add_picture_fit(slide, img_path, box_left, box_top, box_width, box_height):
    """Chèn ảnh giữ nguyên tỷ lệ khung hình, căn giữa trong hộp cho trước."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = box_width / box_height
    if ratio > box_ratio:
        w = box_width
        h = box_width / ratio
    else:
        h = box_height
        w = box_height * ratio
    left = box_left + (box_width - w) / 2.0
    top = box_top + (box_height - h) / 2.0
    return slide.shapes.add_picture(img_path, Inches(left), Inches(top), Inches(w), Inches(h))


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Đường dẫn ảnh (hỗ trợ cả tên file gốc trên máy lẫn tên file trong sandbox)
    img_scaling = resolve_img("scaling_law_gpt_v1_bpe8192.png", "input_file_0.png")
    img_data_scaling = resolve_img("data_scaling_scale7m.png")
    img_err_pos = resolve_img("error_analysis_pos_v1_bpe8192_val.png", "input_file_1.png")
    img_arch = resolve_img("fig_arch_minigpt.png")
    img_ablation = resolve_img("fig_ablation_7m.png")
    img_sampling = resolve_img("fig_sampling_comparison.png")
    img_err_brk = resolve_img("fig_error_breakdown.png")

    # =========================================================================
    # SLIDE 1: TRANG BÌA (TV2)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg_white(s1)

    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.25), Inches(0.08), Inches(4.85))
    accent.fill.solid()
    accent.fill.fore_color.rgb = NAVY
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.25), Inches(11.60), Inches(1.30))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = 0
    p = tf.paragraphs[0]
    p.line_spacing = 1.12
    r = p.add_run()
    r.text = "Xây dựng và Khảo sát Quy luật Mở rộng cho\nMô hình Ngôn ngữ nhỏ (Mini-GPT) Tiếng Việt"
    r.font.name = FONT_NAME
    r.font.size = Pt(32)
    r.font.bold = True
    r.font.color.rgb = NAVY

    sb = s1.shapes.add_textbox(Inches(0.95), Inches(2.62), Inches(11.40), Inches(0.42))
    stf = sb.text_frame
    stf.margin_left = stf.margin_top = 0
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = "Đề tài 9 — Bài tập lớn Học phần Học sâu (AIT3001)  |  Trường Đại học Công nghệ – ĐHQGHN (UET–VNU)"
    sr.font.name = FONT_NAME
    sr.font.size = Pt(15.5)
    sr.font.color.rgb = BLUE

    rule = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.95), Inches(3.15), Inches(11.00), Inches(0.02))
    rule.fill.solid()
    rule.fill.fore_color.rgb = LIGHT_BORDER
    rule.line.fill.background()

    add_bullets(s1, 0.95, 3.42, 11.20, 2.70, [
        ("Thành viên nhóm", "Phạm Quang Minh (24022410 — Nhóm trưởng)  |  Trần Đức Quang (24022435)  |  Lê Tiến Thành (24022453)"),
        ("Ngữ liệu & Quy mô", "Wikipedia tiếng Việt (308,956 bài sạch, 263,99M token train), bộ tách từ CustomBPE (V = 8,192), Mini-GPT ~29,6M tham số."),
        ("Phạm vi thực nghiệm", "Đối chứng n-gram, LSTM và Mini-GPT trên cùng ctx = 512; khảo sát Model/Data Scaling, Ablation 7M, Sampling và Demo Live."),
    ], font_size=14, space_after=12)

    mb = s1.shapes.add_textbox(Inches(0.95), Inches(6.50), Inches(11.40), Inches(0.38))
    mtf = mb.text_frame
    mtf.margin_left = mtf.margin_top = 0
    mp = mtf.paragraphs[0]
    mr = mp.add_run()
    mr.text = "UET–VNU  |  AIT3001 Deep Learning  |  Mã nguồn: github.com/flamocodeallday/2627_AIT3001-_Mini-GPT"
    mr.font.name = FONT_NAME
    mr.font.size = Pt(11)
    mr.font.color.rgb = MUTED_GRAY

    # =========================================================================
    # SLIDE 2: BÀI TOÁN & 4 ĐÓNG GÓP CHÍNH (TV2)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(
        s2,
        "Bài toán & 4 Đóng góp chính",
        "Mô hình hóa ngôn ngữ nhân quả (CLM) tiếng Việt trên cửa sổ ctx = 512 và đánh giá đối chứng giữa 3 họ mô hình",
        "Hàm mục tiêu: cực tiểu hóa Cross-Entropy trung bình (NLL); chỉ số chính là Perplexity (PPL), chỉ số phụ là Bits-Per-Character (BPC).",
        2,
    )

    lbl2 = s2.shapes.add_textbox(Inches(0.55), Inches(1.42), Inches(12.20), Inches(0.28))
    p = lbl2.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "Quy trình 3 giai đoạn nối tiếp (giao tiếp qua định dạng .bin uint16 + meta.json + tokenizer_hash)"
    r.font.name = FONT_NAME
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    stages = [
        (0.55, 3.65, "1. Dữ liệu & Tokenizer",
         ["Wikipedia 20231101.vi → chuẩn hóa NFC,", "khử trùng SHA-256, chia 98/1/1 & CustomBPE."],
         LIGHT_BLUE, BLUE, NAVY),
        (4.84, 3.65, "2. Mô hình & Huấn luyện",
         ["Cài đặt Mini-GPT (8L×512, ~29,6M),", "NGramLM & LSTMLM tự viết cell trên ctx=512."],
         LIGHT_AMBER, AMBER, AMBER),
        (9.13, 3.65, "3. Thực nghiệm & Đánh giá",
         ["So sánh baseline trên test đóng băng, Scaling,", "Ablation 7M, Sampling & Phân tích lỗi."],
         LIGHT_GREEN, GREEN, GREEN),
    ]
    for x, w, t, lines, fc, bc, tc in stages:
        add_card(s2, x, 1.78, w, 1.18, t, lines, fill_rgb=fc, border_rgb=bc, title_rgb=tc,
                 title_size=11.5, body_size=10.2)
    for ax in (4.30, 8.59):
        arr = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(2.22), Inches(0.44), Inches(0.30))
        arr.fill.solid()
        arr.fill.fore_color.rgb = BLUE
        arr.line.fill.background()

    lbl2b = s2.shapes.add_textbox(Inches(0.55), Inches(3.16), Inches(12.20), Inches(0.28))
    p = lbl2b.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "4 Đóng góp chính của đề tài"
    r.font.name = FONT_NAME
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    contribs = [
        (0.55, 3.52, "1. Pipeline dữ liệu streaming & CustomBPE",
         ["Chuẩn hóa NFC, lọc chất lượng, khử trùng SHA-256 trước khi chia tập (0 exact leakage).",
          "Bộ tách từ Byte-level Regex-BPE (V = 8,192) giữ liền chữ cái và dấu tổ hợp tiếng Việt."]),
        (6.78, 3.52, "2. Cài đặt Mini-GPT & các Baselines",
         ["Cài đặt GPT decoder (weight tying, pre-norm), vòng train memmap và hàm generate.",
          "Cài đặt NGramLM (Kneser-Ney) và LSTMLM tự viết cell trên cùng giao thức ctx = 512."]),
        (0.55, 5.18, "3. Khảo sát 2 trục Scaling & Ablation",
         ["Model Scaling (5 cỡ, D = 20×N_non-emb) và Data Scaling (10% → 100%, 4 tập lồng nhau).",
          "Ablation ở cỡ 7M: đánh giá RoPE đơn lẻ và tổ hợp LLaMA (RoPE + RMSNorm + SwiGLU)."]),
        (6.78, 5.18, "4. Đánh giá Sampling & Phân tích lỗi",
         ["Đo Distinct-n / Rep-n trên 20 prompt tiếng Việt cho Greedy, Temp, Top-k và Top-p.",
          "Phân tích lỗi theo vị trí ngữ cảnh (1..512), loại token, hạng tần suất và mẫu sinh."]),
    ]
    for x, y, t, lines in contribs:
        add_card(s2, x, y, 6.00, 1.50, t, lines, fill_rgb=ROW_ALT, border_rgb=LIGHT_BORDER,
                 title_rgb=NAVY, title_size=11.5, body_size=10.5, bullet=True)

    # =========================================================================
    # SLIDE 3: DỮ LIỆU v1_bpe8192 & CustomBPE (TV1)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(
        s3,
        "Pipeline Dữ liệu v1_bpe8192 & Bộ tách từ CustomBPE",
        "Quy trình streaming 6 bước (0 bài trùng lặp chính xác) và căn cứ chọn cỡ từ vựng V = 8,192",
        "Nguồn: wikimedia/wikipedia (20231101.vi, ~1,6 GB thô, ~1,29M bản ghi). Kiểm định near-dup bằng MinHash LSH (20K train × 500 val/test).",
        3,
    )

    steps = [
        ("1. normalize_text", "NFC, xóa Cc/Cf,\nlọc 7 mục cuối"),
        ("2. filter_docs", "≥ 250 ký tự,\n≥ 45% chữ Việt"),
        ("3. dedup_exact", "Băm SHA-256\ntrước chia tập"),
        ("4. split (seed=42)", "Chia theo bài\n98% / 1% / 1%"),
        ("5. CustomBPE", "Regex-BPE\nchỉ fit trên train"),
        ("6. Đóng gói .bin", "uint16 (<u2)\nchèn 1 <eos>"),
    ]
    x0 = 0.55
    bw = 1.80
    gap = 0.285
    for idx, (st_title, st_desc) in enumerate(steps):
        x = x0 + idx * (bw + gap)
        fc = LIGHT_GREEN if idx == 5 else (LIGHT_AMBER if idx == 4 else LIGHT_BLUE)
        bc = GREEN if idx == 5 else (AMBER if idx == 4 else BLUE)
        tc = GREEN if idx == 5 else (AMBER if idx == 4 else NAVY)
        add_card(s3, x, 1.48, bw, 1.10, st_title, [st_desc],
                 fill_rgb=fc, border_rgb=bc, title_rgb=tc, title_size=10.2, body_size=9.5)
        if idx < len(steps) - 1:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.04), Inches(1.90), Inches(0.20), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = BLUE
            arr.line.fill.background()

    add_bullets(s3, 0.55, 2.86, 6.15, 3.85, [
        ("Tập dữ liệu v1_bpe8192", "308,956 bài sạch (263,99M token train, trung bình 3,438 ký tự/token)."),
        ("Kiểm định rò rỉ dữ liệu", "0 bài trùng lặp chính xác (SHA-256); 0,4% near-duplicate ở val/test đều là bài khung mẫu tự động của Wikipedia."),
        ("Độ phủ từ vựng trên train", "48/8,192 (0,59%) dead token — chủ yếu là byte đơn ít gặp; chỉ 1/7,935 token ghép không xuất hiện."),
        ("Căn cứ chọn V = 8,192", "Nén tốt hơn V = 4,096 khoảng 7% (fertility 1,374, sát mức 1,377 của HF tokenizers); embedding 4,19M (~14,2% GPT 30M), tránh mức 8,39M ở V = 16,384 chiếm tỷ trọng lớn ở các cỡ mô hình nhỏ."),
    ], font_size=11.5, space_after=9)

    lbl3 = s3.shapes.add_textbox(Inches(6.95), Inches(2.86), Inches(5.80), Inches(0.28))
    r = lbl3.text_frame.paragraphs[0].add_run()
    r.text = "Thống kê bộ dữ liệu chính thức v1_bpe8192 (Bảng 3)"
    r.font.name = FONT_NAME
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    add_styled_table(
        s3, 6.95, 3.20, 5.83, 2.15,
        headers=["Split", "Số bài", "Ký tự (M)", "Token (M)", "C/Tok", "Dead"],
        rows=[
            ["train", "302,801", "907,41", "263,99", "3,437", "48 (0,59%)"],
            ["val", "3,011", "9,55", "2,78", "3,440", "188 (2,29%)"],
            ["test", "3,144", "9,60", "2,78", "3,456", "169 (2,06%)"],
            ["Tổng", "308,956", "926,56", "269,54", "3,438", "—"],
        ],
        col_widths=[0.85, 0.98, 0.95, 0.98, 0.82, 1.25],
        font_size=10.2, header_size=10.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={3: (LIGHT_BLUE, NAVY, True)},
    )

    add_card(
        s3, 6.95, 5.55, 5.83, 1.15,
        "Khảo sát 3 cỡ từ vựng (40 MiB train → đánh giá trên val)",
        [
            "V = 4,096: fertility 1,470 | Emb(512) = 2,10M",
            "V = 8,192 (Chọn): fertility 1,374 | Emb(512) = 4,19M",
            "V = 16,384: fertility 1,315 | Emb(512) = 8,39M (gấp 2× V = 8,192)",
        ],
        fill_rgb=ROW_ALT, border_rgb=LIGHT_BORDER, title_rgb=NAVY, title_size=10.5, body_size=9.8
    )

    # =========================================================================
    # SLIDE 4: KIẾN TRÚC MINI-GPT & HUẤN LUYỆN (TV2)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(
        s4,
        "Kiến trúc Mini-GPT & Thiết lập Huấn luyện",
        "Transformer decoder-only theo cấu trúc khối GPT-2 (pre-norm, weight tying), huấn luyện theo tỷ lệ D = 20 × N_non-emb",
        "Kiểm chứng từng mô-đun bằng unit test: attention khớp F.scaled_dot_product_attention, kiểm mặt nạ nhân quả, loss bước 0 ≈ ln(8192) = 9,01.",
        4,
    )

    add_bullets(s4, 0.55, 1.50, 7.10, 3.05, [
        ("Cấu phần tự cài đặt", "CausalSelfAttention, MLP, Block, vòng nạp np.memmap và hàm generate (không dùng nn.MultiheadAttention hay SDPA)."),
        ("Pre-LayerNorm", "Đặt LayerNorm ở đầu mỗi tầng con nhằm ổn định gradient ở tầng đầu và giảm phụ thuộc vào warmup."),
        ("Weight Tying (4,19M)", "Dùng chung ma trận nhúng E giữa tầng vào và LM head, giảm ~14% tổng tham số."),
        ("Khởi tạo & Điều chuẩn", "Khởi tạo N(0; 0,02), riêng chiếu phần dư W_O, W_2 chia √(2L); không bias, dropout = 0 (duyệt ~1,91 epoch)."),
    ], font_size=11.8, space_after=9)

    add_card(
        s4, 0.55, 4.65, 7.10, 2.05,
        "Cấu hình mô hình chính (main_30m) & Siêu tham số huấn luyện",
        [
            ("Kiến trúc", "8 tầng × C = 512, H = 8 head (d_h = 64), FFN = 2,048, ctx = 512."),
            ("Tham số", "25,17M phi-embedding (29,63M tổng gồm token & pos. embedding)."),
            ("Tối ưu hóa", "AdamW (β = 0,9; 0,95), wd = 0,1, grad_clip = 1,0, batch = 65,536 tok/step."),
            ("Lịch LR & Phần cứng", "Warmup 3%, cosine 6e-4 → 6e-5, bf16; 503,51M tok (~1,91 ep) trong 2,98 giờ trên 1 GPU L4 (~47k tok/s)."),
        ],
        fill_rgb=LIGHT_BLUE, border_rgb=BLUE, title_rgb=NAVY, title_size=11.5, body_size=10.5
    )

    add_picture_fit(s4, img_arch, 7.90, 1.42, 4.88, 5.30)

    # =========================================================================
    # SLIDE 5: BASELINES & GIAO THỨC ĐÁNH GIÁ CÔNG BẰNG (TV3)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(
        s5,
        "Các mô hình Baseline & Giao thức Đánh giá Công bằng",
        "Đối chiếu 3 họ mô hình (Thống kê, Hồi quy, Transformer) trên cùng tokenizer, cửa sổ ngữ cảnh và hàm chấm NLL",
        "Quy ước đếm tham số theo Kaplan et al. (2020): đối chiếu theo số tham số phi-embedding (N_non-emb) để tách ảnh hưởng cỡ từ vựng.",
        5,
    )

    add_styled_table(
        s5, 0.55, 1.48, 12.23, 2.55,
        headers=["Họ mô hình", "Cấu hình đánh giá", "Cơ chế cài đặt & Kiểm chứng", "Lượng dữ liệu train"],
        rows=[
            ["Uniform Baseline", "Đoán đều V = 8,192", "Mốc sàn lý thuyết: PPL = V = 8,192; loss = ln(V) ≈ 9,01 nats.", "0 token"],
            ["Interpolated KN n-gram", "3-gram (5,69M*) & 4-gram (13,06M*)", "NGramLM tự cài đặt đếm tần suất kèm làm mịn Kneser-Ney.", "10,00M token"],
            ["LSTM (tự viết cell)", "2L×256 (1,05M) & 3L×1024 (25,18M non-emb)", "Tự cài đặt cổng i_t, f_t, o_t, g_t; đối chiếu khớp từng bước với nn.LSTM.", "24,58M & 49,15M token"],
            ["Mini-GPT 30M", "8L×512, 8 head (25,17M non-emb)", "Transformer decoder tự viết; lưu thêm checkpoint mốc 49,15M token.", "49,15M & 503,51M token"],
        ],
        col_widths=[2.35, 3.05, 4.78, 2.05],
        font_size=10.5, header_size=11.0,
    )

    add_card(
        s5, 0.55, 4.30, 5.95, 2.40,
        "Giao thức khóa điều kiện đánh giá",
        [
            ("Chung dữ liệu & tokenizer", "Kiểm tra khớp tokenizer_hash của v1_bpe8192 (V = 8,192)."),
            ("Chung cửa sổ ngữ cảnh", "Cắt đoạn không chồng lấn ctx = 512, đặt lại trạng thái ở đầu đoạn."),
            ("Chung hàm chấm", "Cộng dồn NLL (reduction='sum') trên toàn bộ val (2,78M tok) và test."),
            ("Đóng băng tập test", "Mọi lựa chọn dựa trên val; tập test chỉ chấm 1 lần sau khi chốt mô hình."),
        ],
        fill_rgb=LIGHT_BLUE, border_rgb=BLUE, title_rgb=NAVY, title_size=11.5, body_size=10.5, bullet=True
    )

    add_card(
        s5, 6.83, 4.30, 5.95, 2.40,
        "Đối chiếu ngang hàng tại mốc 49,15M token",
        [
            ("Giới hạn tốc độ của LSTM", "Xử lý tuần tự 512 bước khiến LSTM đạt ~5,100 tok/s trên T4 (chậm hơn GPT ~10×), không thể train tới 504M token."),
            ("Điểm so sánh trực tiếp", "Đối chiếu LSTM 3L×1024 với checkpoint mốc 49,15M của Mini-GPT 30M — cùng ~25,18M non-emb và cùng 49,15M token."),
            ("Mục đích", "Tách riêng yếu tố kiến trúc khỏi chênh lệch thông lượng huấn luyện."),
        ],
        fill_rgb=LIGHT_AMBER, border_rgb=AMBER, title_rgb=AMBER, title_size=11.5, body_size=10.5, bullet=True
    )

    # =========================================================================
    # SLIDE 6: KẾT QUẢ CHÍNH TRÊN VAL & TEST ĐÓNG BĂNG (TV3)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(
        s6,
        "Kết quả chính trên tập val và tập test đóng băng",
        "Mini-GPT 30M đạt PPL thấp hơn n-gram và LSTM ở cả mốc 49,15M token lẫn toàn bộ ngân sách 503,5M token",
        "Đánh giá toàn bộ val (2,775,100 tok) và test đóng băng (2,777,878 tok) ở ctx = 512. (*) Với n-gram là số n-gram duy nhất trong bảng đếm.",
        6,
    )

    add_styled_table(
        s6, 0.55, 1.48, 12.23, 3.15,
        headers=["Mô hình", "Non-Emb", "Train Tokens", "Val PPL", "Test PPL", "Val BPC", "Test BPC"],
        rows=[
            ["Uniform Baseline", "0", "0", "8192,00", "8192,00", "3,7790", "3,7619"],
            ["Interpolated KN 4-gram", "13,06M*", "10,00M", "129,06", "129,00", "2,0383", "2,0289"],
            ["LSTM (3L×1024)", "25,18M", "49,15M", "47,91", "47,16", "1,6227", "1,6088"],
            ["Mini-GPT 30M (mốc 49M)", "25,17M", "49,15M", "46,50", "45,79", "1,6102", "1,5965"],
            ["Mini-GPT 30M (full 8L×512)", "25,17M", "503,51M", "16,95", "16,63", "1,1869", "1,1738"],
        ],
        col_widths=[3.25, 1.45, 1.75, 1.45, 1.45, 1.44, 1.44],
        font_size=11.0, header_size=11.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={
            3: (LIGHT_BLUE, NAVY, True),
            4: (LIGHT_GREEN, GREEN, True),
        },
    )

    add_card(
        s6, 0.55, 4.92, 3.88, 1.80,
        "Chênh lệch theo họ mô hình",
        [
            "Mini-GPT 30M đạt Test PPL = 16,63 (BPC = 1,1738).",
            "Thấp hơn 64,7% (2,84×) so với LSTM 3L×1024 và 87,1% (7,76×) so với KN 4-gram.",
        ],
        fill_rgb=LIGHT_GREEN, border_rgb=GREEN, title_rgb=GREEN, title_size=11.5, body_size=10.8, bullet=True
    )
    add_card(
        s6, 4.72, 4.92, 3.88, 1.80,
        "Đối chiếu tại mốc 49,15M token",
        [
            "GPT đạt Test PPL 45,79 vs LSTM 47,16 ở cùng lượng dữ liệu và ~25,18M non-emb.",
            "Đạt được khi GPT mới qua 9,8% lịch cosine decay (LR còn gần đỉnh) và thông lượng cao hơn ~10×.",
        ],
        fill_rgb=LIGHT_BLUE, border_rgb=BLUE, title_rgb=NAVY, title_size=11.5, body_size=10.5, bullet=True
    )
    add_card(
        s6, 8.90, 4.92, 3.88, 1.80,
        "Độ khớp Val–Test & Hiệu quả tham số",
        [
            "Test PPL bám sát Val PPL trên các mô hình (GPT 30M: 16,63 vs 16,95), không ghi nhận quá khớp vào tập val.",
            "scale_7m (7,38M non-emb) đạt Val PPL 33,18 — thấp hơn LSTM 3L×1024 dù ít tham số hơn 3,4×.",
        ],
        fill_rgb=ROW_ALT, border_rgb=LIGHT_BORDER, title_rgb=NAVY, title_size=11.5, body_size=10.5, bullet=True
    )

    # =========================================================================
    # SLIDE 7: MODEL SCALING (TV3)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(
        s7,
        "Khảo sát Mở rộng Mô hình (Model Scaling)",
        "Validation Loss giảm đơn điệu qua 5 cỡ mô hình theo luật ngân sách D = 20 × N_non-emb",
        "Giữ cố định bộ dữ liệu v1_bpe8192, ctx = 512, d_h = 64, batch = 65,536 token và lịch cosine decay 6e-4 → 6e-5 tại cuối mỗi run.",
        7,
    )

    add_bullets(s7, 0.55, 1.48, 5.75, 2.05, [
        ("Thiết kế 5 điểm log-scale", "Tăng N_non-emb qua 5 mốc 1,33M → 3,15M → 7,38M → 14,16M → 25,17M, giữ nguyên tỷ lệ D = 20 × N_non-emb."),
        ("Hồi quy hàm lũy thừa", "Val PPL giảm đơn điệu từ 219,89 xuống 16,95; đường khớp log–log trên 5 điểm cho hệ số dốc α_N = 0,2255."),
    ], font_size=11.8, space_after=8)

    add_styled_table(
        s7, 0.55, 3.65, 5.75, 2.95,
        headers=["Preset", "L × C", "N_non-emb", "Tokens (D)", "Val Loss", "Val PPL"],
        rows=[
            ["scale_1m", "3 × 192", "1,33M", "26,61M", "5,3931", "219,89"],
            ["scale_3m", "4 × 256", "3,15M", "62,98M", "4,4361", "84,44"],
            ["scale_7m", "6 × 320", "7,38M", "147,59M", "3,5020", "33,18"],
            ["scale_15m", "8 × 384", "14,16M", "283,25M", "3,0841", "21,85"],
            ["main_30m", "8 × 512", "25,17M", "503,51M", "2,8302", "16,95"],
        ],
        col_widths=[1.12, 0.92, 1.00, 1.00, 0.88, 0.83],
        font_size=10.0, header_size=10.2,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={4: (LIGHT_GREEN, GREEN, True)},
    )

    add_picture_fit(s7, img_scaling, 6.50, 1.48, 6.28, 5.20)

    # =========================================================================
    # SLIDE 8: DATA SCALING (TV1)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(
        s8,
        "Khảo sát Mở rộng Dữ liệu (Data Scaling)",
        "Đo ảnh hưởng lặp dữ liệu dưới ngân sách compute cố định (scale_7m, D = 147,59M token) đối chiếu ngưỡng ~4 epoch",
        "Cả 4 tập con lồng nhau (S_10% ⊂ S_25% ⊂ S_50% ⊂ S_100%) chạy trên cùng NVIDIA L4 (bf16, --compile, seed = 42), chấm last.pt trên toàn bộ val.",
        8,
    )

    add_bullets(s8, 0.55, 1.48, 5.75, 1.55, [
        ("Thiết kế thí nghiệm", "Cố định scale_7m (7,38M non-emb) và 2,252 bước (147,59M tok); chỉ đổi kích thước tập train từ 100% xuống 10% (0,56 → 5,58 epoch)."),
    ], font_size=11.5, space_after=6)

    add_styled_table(
        s8, 0.55, 2.58, 5.75, 2.25,
        headers=["Tập con", "Epoch", "Val Loss", "Val PPL", "Δ Loss"],
        rows=[
            ["100% (264M)", "0,56", "3,5028", "33,21", "0,0000"],
            ["50% (132M)", "1,12", "3,4986", "33,07", "-0,0043"],
            ["25% (66M)", "2,24", "3,5173", "33,69", "+0,0145"],
            ["10% (26M)", "5,58", "3,5493", "34,79", "+0,0465"],
        ],
        col_widths=[1.42, 0.85, 1.15, 1.13, 1.20],
        font_size=10.5, header_size=10.8,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={
            1: (LIGHT_BLUE, NAVY, False),
            3: (LIGHT_RED, RED, True),
        },
    )

    add_card(
        s8, 0.55, 5.02, 5.75, 1.72,
        "Nhận xét & Liên hệ với mô hình chính 30M",
        [
            "50% (1,12 ep) tương đương 100% (chênh -0,0043 nats nằm trong nhiễu 1 seed); 25% (2,24 ep) tăng nhẹ +0,0145 nats.",
            "10% (5,58 ep, vượt ngưỡng ~4 epoch của Muennighoff et al., 2023) tăng +0,0465 nats (PPL 34,79), khoảng cách val–train nới rộng.",
            "Mô hình chính main_30m (~1,91 epoch) nằm dưới ngưỡng lặp ~4 epoch.",
        ],
        fill_rgb=LIGHT_GREEN, border_rgb=GREEN, title_rgb=GREEN, title_size=11.0, body_size=9.8, bullet=True
    )

    add_picture_fit(s8, img_data_scaling, 6.50, 1.52, 6.28, 5.15)

    # =========================================================================
    # SLIDE 9: ABLATION KIẾN TRÚC Ở CỠ 7M (TV2)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(
        s9,
        "Ablation Kiến trúc ở cỡ 7M (GPT-2 vs. +RoPE vs. LLaMA)",
        "So sánh Baseline GPT-2, +RoPE và khối LLaMA (RoPE + RMSNorm + SwiGLU) trên cùng ngân sách 147,59M token",
        "Đo trên cùng 1 GPU NVIDIA L4 (không --compile, seed = 42). Ngưỡng nhiễu đo từ 3 lần chạy baseline là 0,0020 nats.",
        9,
    )

    add_styled_table(
        s9, 0.55, 1.48, 5.95, 2.05,
        headers=["Biến thể", "Non-Emb", "Val PPL", "ΔNLL", "tok/s"],
        rows=[
            ["Baseline (GPT-2)", "7,38M", "33,14", "—", "99,3k"],
            ["+ RoPE", "7,38M", "28,73", "-0,1430", "89,4k"],
            ["LLaMA (cả ba)", "7,44M", "28,72", "-0,1433", "78,8k"],
        ],
        col_widths=[1.75, 1.00, 1.05, 1.15, 1.00],
        font_size=10.5, header_size=10.8,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={1: (LIGHT_GREEN, GREEN, True)},
    )

    add_bullets(s9, 0.55, 3.78, 5.95, 2.95, [
        ("Đóng góp chính từ RoPE", "Giảm 0,1430 nats (-13,3% PPL, gấp ~70× ngưỡng nhiễu) dù bỏ bảng Pos. Emb. P (giảm 0,16M tham số)."),
        ("Tổ hợp RMSNorm + SwiGLU ở cỡ 7M", "Khối LLaMA đầy đủ chỉ chênh -0,0003 nats so với +RoPE (nằm trong ngưỡng nhiễu 0,0020 nats; chưa đo riêng từng thành phần)."),
        ("Đánh đổi thông lượng", "RoPE giảm tốc độ 10%; thêm RMSNorm + SwiGLU chậm thêm ~12% so với +RoPE (tổng -21% so với GPT-2). Trong 3 cấu hình thử nghiệm, +RoPE cho hiệu quả PPL trên thời gian GPU cao nhất."),
    ], font_size=11.4, space_after=8)

    add_picture_fit(s9, img_ablation, 6.70, 1.48, 6.08, 5.20)

    # =========================================================================
    # SLIDE 10: SAMPLING & DEMO LIVE (TV1)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(
        s10,
        "Đánh giá Chiến lược Sampling & Demo Live",
        "So sánh độ đa dạng (Dist-n) và tỷ lệ lặp (Rep-n) của 4 chiến lược giải mã trên 20 prompt × 200 token",
        "Đo trên Mini-GPT 30M (last.pt), cố định --max_new_tokens 200 --no_stop_at_eos; dùng trung bình theo mẫu (mean_distinct-n / mean_rep-n).",
        10,
    )

    add_styled_table(
        s10, 0.55, 1.48, 5.95, 2.40,
        headers=["Chiến lược", "T", "Dist-2", "Dist-3", "Rep-3", "Rep-4"],
        rows=[
            ["Greedy", "0", "0,143", "0,156", "84,4%", "83,6%"],
            ["Temp", "0,8", "0,716", "0,818", "18,2%", "12,5%"],
            ["Top-k (k=40)", "1,0", "0,770", "0,866", "13,4%", "8,5%"],
            ["Top-p (p=0,9)", "1,0", "0,852", "0,935", "6,5%", "3,2%"],
        ],
        col_widths=[1.65, 0.65, 0.90, 0.90, 0.95, 0.90],
        font_size=10.5, header_size=10.8,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={
            0: (LIGHT_RED, RED, False),
            3: (LIGHT_GREEN, GREEN, True),
        },
    )

    add_card(
        s10, 0.55, 4.12, 5.95, 2.55,
        "Chuyển sang Demo Live (~90 giây) — Colab demo_generate.ipynb",
        [
            ("Mục tiêu 1 (So sánh trực tiếp)", "Chạy cùng 1 prompt tiếng Việt giữa Greedy (lặp chuỗi) và Top-p (p = 0,9, giữ mạch ngữ cảnh)."),
            ("Mục tiêu 2 (Tương tác)", "Chạy 1 prompt từ giảng viên / khán giả nếu còn thời gian."),
            ("Số liệu đối chiếu", "Greedy có Rep-3 = 84,4% (hay lặp mệnh đề như 'rồi làm tri huyện Thanh Chương'); Top-p giảm Rep-3 xuống 6,5% và đạt Dist-3 = 0,935."),
        ],
        fill_rgb=LIGHT_BLUE, border_rgb=BLUE, title_rgb=NAVY, title_size=11.5, body_size=10.5, bullet=True
    )

    add_picture_fit(s10, img_sampling, 6.70, 1.55, 6.08, 5.05)

    # =========================================================================
    # SLIDE 11: PHÂN TÍCH LỖI (1/2) — NGỮ CẢNH DÀI (TV3)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(
        s11,
        "Phân tích lỗi (1/2): Nút thắt Ngữ cảnh dài",
        "Cross-Entropy Loss theo vị trí token (1..512) cho thấy mức độ khai thác ngữ cảnh dài của 3 họ mô hình",
        "Đánh giá trên 200 đoạn val rải đều (102,400 token, ctx = 512) cho 4-gram KN, LSTM (3L×1024) và Mini-GPT 30M.",
        11,
    )

    add_bullets(s11, 0.55, 1.48, 5.45, 2.95, [
        ("4-gram KN (xám)", "Đi ngang từ vị trí thứ 5 (~4,85 nats) do cửa sổ phụ thuộc cố định 3 token trước đó."),
        ("LSTM 3L×1024 (cam)", "Giảm trong 64 token đầu (4,81 → 3,91) rồi bão hòa quanh 3,85–3,88 nats từ vị trí ~65 do giới hạn nén vào trạng thái ẩn cố định."),
        ("Mini-GPT 30M (xanh)", "Tiếp tục giảm tới cuối cửa sổ 512 (2,7396 nats ở dải 257–512, giảm 1,67 nats so với đầu đoạn) nhờ Self-Attention truy cập trực tiếp các vị trí trước."),
        ("Chênh lệch lớn nhất", "Nhóm ascii_word (tên riêng nước ngoài, danh pháp khoa học, thông số kỹ thuật): GPT 3,03 vs LSTM 4,54 nats (-1,51 nats)."),
    ], font_size=11.2, space_after=7)

    add_styled_table(
        s11, 0.55, 4.68, 5.45, 2.00,
        headers=["Mô hình", "1–4", "17–64", "65–128", "257–512"],
        rows=[
            ["4-gram KN", "5,53", "4,87", "4,91", "4,86"],
            ["LSTM 3L×1024", "4,81", "3,91", "3,88", "3,86"],
            ["Mini-GPT 30M", "4,41", "3,11", "2,90", "2,74"],
        ],
        col_widths=[1.65, 0.90, 0.95, 0.95, 1.00],
        font_size=10.2, header_size=10.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        highlight_rows={2: (LIGHT_GREEN, GREEN, True)},
    )

    add_picture_fit(s11, img_err_pos, 6.20, 1.52, 6.58, 5.15)

    # =========================================================================
    # SLIDE 12: PHÂN TÍCH LỖI (2/2) — DỮ LIỆU & MẪU SINH (TV1)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(
        s12,
        "Phân tích lỗi (2/2): Lỗi từ Dữ liệu nguồn & Mẫu sinh",
        "Phân rã mất mát trên Mini-GPT 30M cho thấy lỗi tập trung ở tên riêng, từ hiếm đuôi dài và khuôn mẫu Wikipedia",
        "200 đoạn val (102,400 token, NLL chung 2,8354, PPL 17,04); hạng tần suất đếm trên toàn bộ train.bin (263,99M token).",
        12,
    )

    add_picture_fit(s12, img_err_brk, 0.55, 1.48, 6.25, 5.20)

    add_bullets(s12, 7.00, 1.50, 5.78, 2.35, [
        ("Tên riêng giữa câu có PPL cao nhất (44,70)", "Chiếm 10,4% token; bất định tập trung ở mảnh đầu của tên ngoại lai (Castellanos, Millstätter), còn mảnh subword nối tiếp dễ đoán hơn (PPL = 8,46)."),
        ("Mất mát tăng theo đuôi tần suất (12,1×)", "Từ hiếm hạng > 5,000 có PPL = 132,75 so với 10,93 ở hạng 1–500; nhiều đỉnh lỗi > 15 nats xuất phát từ lỗi chính tả sẵn có trong Wikipedia gốc ('chữ quốc ngự', 'phân chí')."),
    ], font_size=11.4, space_after=9)

    add_card(
        s12, 7.00, 4.00, 5.78, 2.68,
        "Ví dụ lỗi điển hình khi sinh văn bản (Top-p, p = 0,9)",
        [
            ("Ảo giác thực thể & mốc năm", "Ghép sai địa danh/nhân vật ở quy mô 30M: \"Việt Nam... nằm ở Đông Âu\", \"Nguyễn Du tên thật là Tố Hữu\", \"Định lý Pythagoras... cha ông qua đời năm 1953 tại Macau\"."),
            ("Trượt khuôn mẫu hành chính Wikipedia", "Với prompt \"Hà Nội là thủ đô...\", cả 3 mẫu Top-p trượt sang văn phong bài xã/phường phổ biến trong tập train: \"Theo Nghị định số 118/2016/NĐ-CP... Phía đông giáp phường...\"."),
        ],
        fill_rgb=LIGHT_RED, border_rgb=RED, title_rgb=RED, title_size=11.2, body_size=10.2, bullet=True
    )

    # =========================================================================
    # SLIDE 13: KẾT LUẬN, GIỚI HẠN & HƯỚNG PHÁT TRIỂN (TV2)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header_footer(
        s13,
        "Kết luận, Giới hạn & Hướng phát triển",
        "Tổng kết kết quả thực nghiệm Mini-GPT tiếng Việt, các giới hạn phạm vi và bước mở rộng tiếp theo",
        "Đề tài 9 — Nhóm Minh · Quang · Thành (AIT3001, UET–VNU).",
        13,
    )

    add_card(
        s13, 0.55, 1.55, 3.88, 4.55,
        "1. Kết luận chính",
        [
            ("Pipeline từ đầu", "Tự cài đặt từ làm sạch dữ liệu, CustomBPE (V = 8,192) đến Mini-GPT 30M; đạt Test PPL 16,63 (BPC 1,1738) sau 2,98h trên 1 GPU L4."),
            ("So với Baselines", "Test PPL thấp hơn 64,7% so với LSTM 3L×1024 và 87,1% so với 4-gram; thấp hơn LSTM ngay ở mốc 49,15M token và tiếp tục giảm loss tới vị trí 512."),
            ("Scaling, Ablation & Sampling", "Ghi nhận Model Scaling (α_N = 0,2255), suy giảm khi lặp > 4 epoch (Data Scaling), mức giảm -13,3% PPL từ RoPE (7M) và Rep-3 = 6,5% ở Top-p."),
        ],
        fill_rgb=LIGHT_GREEN, border_rgb=GREEN, title_rgb=GREEN, title_size=12.5, body_size=10.8, bullet=True
    )

    add_card(
        s13, 4.72, 1.55, 3.88, 4.55,
        "2. Giới hạn hiện tại",
        [
            ("Quy mô 30M & miền Wikipedia", "Chỉ pretrain trên văn phong bách khoa (còn 0,4% bài khung mẫu tự động), thiếu ngôn ngữ hội thoại và còn ảo giác thực thể/mốc năm."),
            ("Chạy 1 seed & phạm vi ablation", "Giới hạn GPU Colab Pro nên scaling và ablation 7M mới chạy 1 seed; chưa đo riêng RMSNorm và SwiGLU, chưa suy rộng sang mô hình lớn hơn."),
            ("Chưa qua tinh chỉnh (SFT)", "Mô hình mới ở mức hoàn thành văn bản (base CLM), chưa dùng trực tiếp cho tác vụ hỏi đáp hay theo chỉ dẫn."),
        ],
        fill_rgb=LIGHT_AMBER, border_rgb=AMBER, title_rgb=AMBER, title_size=12.5, body_size=10.8, bullet=True
    )

    add_card(
        s13, 8.90, 1.55, 3.88, 4.55,
        "3. Hướng phát triển",
        [
            ("Huấn luyện 30M + RoPE", "Kiểm chứng xem mức giảm -13,3% PPL từ RoPE ở cỡ 7M có duy trì ở cỡ 30M và đánh giá ngoại suy ngữ cảnh > 512."),
            ("Tách ablation & chạy đa seed", "Đo độc lập RMSNorm và SwiGLU, chạy đa seed để có khoảng tin cậy và tinh chỉnh LR riêng cho từng cỡ mô hình."),
            ("Đa dạng dữ liệu & SFT nhẹ", "Bổ sung báo chí/sách để giảm thiên lệch khuôn mẫu Wikipedia, sau đó thử SFT nhẹ trên vài nghìn mẫu hỏi đáp tiếng Việt."),
        ],
        fill_rgb=LIGHT_BLUE, border_rgb=BLUE, title_rgb=NAVY, title_size=12.5, body_size=10.8, bullet=True
    )

    qa = s13.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(6.28), Inches(12.23), Inches(0.50))
    qa.adjustments[0] = 0.20
    qa.fill.solid()
    qa.fill.fore_color.rgb = NAVY
    qa.line.fill.background()
    qtb = s13.shapes.add_textbox(Inches(0.55), Inches(6.35), Inches(12.23), Inches(0.36))
    qp = qtb.text_frame.paragraphs[0]
    qp.alignment = PP_ALIGN.CENTER
    qr = qp.add_run()
    qr.text = "Cảm ơn Thầy/Cô và các bạn đã lắng nghe — Sẵn sàng cho phần Hỏi đáp (Q&A)"
    qr.font.name = FONT_NAME
    qr.font.size = Pt(13)
    qr.font.bold = True
    qr.font.color.rgb = WHITE

    prs.save(OUT_PPTX)
    print(f"[OK] Đã xuất thành công: {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()