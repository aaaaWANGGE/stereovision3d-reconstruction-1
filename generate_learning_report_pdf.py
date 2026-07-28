"""Create and validate a print-ready PDF from the complete Markdown report."""

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "机器狗双目视觉体积测量完整学习报告.md"
OUTPUT_DIR = ROOT / "output" / "pdf"
OUTPUT = OUTPUT_DIR / "机器狗双目视觉体积测量完整学习报告.pdf"


def register_fonts():
    candidates = {
        "CJK": [
            Path(r"C:\Windows\Fonts\msyh.ttc"),
            Path(r"C:\Windows\Fonts\simhei.ttf"),
        ],
        "CJK-Bold": [
            Path(r"C:\Windows\Fonts\msyhbd.ttc"),
            Path(r"C:\Windows\Fonts\simhei.ttf"),
        ],
        "Mono": [
            Path(r"C:\Windows\Fonts\consola.ttf"),
            Path(r"C:\Windows\Fonts\cour.ttf"),
        ],
    }
    for name, paths in candidates.items():
        font_path = next((path for path in paths if path.exists()), None)
        if font_path is None:
            raise FileNotFoundError(f"Missing printable font for {name}")
        pdfmetrics.registerFont(TTFont(name, str(font_path)))


def escape_xml(text):
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def inline_markup(text):
    text = escape_xml(text)
    text = re.sub(r"`([^`]+)`", r'<font name="Mono">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text


def formula_to_plain(text):
    """Convert the report's small LaTeX subset into printable plain math."""
    replacements = {
        r"\times": "×",
        r"\approx": "≈",
        r"\sum": "Σ",
        r"\sqrt": "√",
        r"\left": "",
        r"\right": "",
        r"\,": " ",
        r"\ ": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    # Remove simple sub/superscript braces before processing fractions.
    text = re.sub(r"_\{([^{}]+)\}", r"_\1", text)
    text = re.sub(r"\^\{([^{}]+)\}", r"^\1", text)
    text = re.sub(r"\\(?:mathrm|operatorname)\{([^{}]+)\}", r"\1", text)
    # The report only uses one-level fractions after subscript normalization.
    for _ in range(4):
        updated = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
        if updated == text:
            break
        text = updated
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"\\([A-Za-z]+)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="CJK-Bold",
            fontSize=22,
            leading=31,
            textColor=colors.HexColor("#163A5F"),
            alignment=TA_CENTER,
            spaceAfter=10 * mm,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            fontName="CJK",
            fontSize=10,
            leading=17,
            textColor=colors.HexColor("#4D5D6C"),
            alignment=TA_CENTER,
            spaceAfter=2 * mm,
        ),
        "h2": ParagraphStyle(
            "H2",
            fontName="CJK-Bold",
            fontSize=16,
            leading=23,
            textColor=colors.HexColor("#174A73"),
            spaceBefore=8 * mm,
            spaceAfter=3.5 * mm,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3",
            fontName="CJK-Bold",
            fontSize=12.5,
            leading=19,
            textColor=colors.HexColor("#27658F"),
            spaceBefore=5 * mm,
            spaceAfter=2 * mm,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="CJK",
            fontSize=9.5,
            leading=16,
            textColor=colors.HexColor("#1F2933"),
            alignment=TA_LEFT,
            spaceAfter=2.2 * mm,
            wordWrap="CJK",
        ),
        "quote": ParagraphStyle(
            "Quote",
            fontName="CJK",
            fontSize=9.5,
            leading=16,
            leftIndent=7 * mm,
            rightIndent=5 * mm,
            borderColor=colors.HexColor("#6E9DBD"),
            borderWidth=1.5,
            borderPadding=(2 * mm, 3 * mm, 2 * mm, 4 * mm),
            backColor=colors.HexColor("#F1F7FA"),
            spaceAfter=3 * mm,
            wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            fontName="CJK",
            fontSize=9.5,
            leading=15,
            leftIndent=7 * mm,
            firstLineIndent=-4 * mm,
            spaceAfter=1 * mm,
            wordWrap="CJK",
        ),
        "code": ParagraphStyle(
            "Code",
            # Use the CJK font here because several preformatted blocks are
            # Chinese flow diagrams containing arrows, not source code only.
            fontName="CJK",
            fontSize=8.2,
            leading=12,
            leftIndent=3 * mm,
            rightIndent=3 * mm,
            borderColor=colors.HexColor("#CAD5DE"),
            borderWidth=0.5,
            borderPadding=3 * mm,
            backColor=colors.HexColor("#F4F6F8"),
            textColor=colors.HexColor("#172B3A"),
            spaceBefore=1.5 * mm,
            spaceAfter=3 * mm,
        ),
        "formula": ParagraphStyle(
            "Formula",
            fontName="CJK",
            fontSize=10,
            leading=17,
            alignment=TA_CENTER,
            leftIndent=5 * mm,
            rightIndent=5 * mm,
            backColor=colors.HexColor("#FAFBFC"),
            borderColor=colors.HexColor("#D9E2E8"),
            borderWidth=0.4,
            borderPadding=2.5 * mm,
            spaceAfter=3 * mm,
        ),
        "table": ParagraphStyle(
            "TableCell",
            fontName="CJK",
            fontSize=7.5,
            leading=11,
            wordWrap="CJK",
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            fontName="CJK-Bold",
            fontSize=7.7,
            leading=11,
            textColor=colors.white,
            alignment=TA_CENTER,
            wordWrap="CJK",
        ),
    }


def page_decorator(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#CAD5DE"))
    canvas.setLineWidth(0.4)
    canvas.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
    canvas.setFont("CJK", 7.5)
    canvas.setFillColor(colors.HexColor("#667785"))
    canvas.drawString(18 * mm, 9.5 * mm, "机器狗双目视觉体积测量完整学习报告")
    canvas.drawRightString(width - 18 * mm, 9.5 * mm, f"第 {doc.page} 页")
    canvas.restoreState()


def make_table(rows, style_map, available_width):
    column_count = max(len(row) for row in rows)
    normalized = [row + [""] * (column_count - len(row)) for row in rows]
    cell_rows = []
    for row_index, row in enumerate(normalized):
        cell_style = (
            style_map["table_header"] if row_index == 0 else style_map["table"]
        )
        cell_rows.append([Paragraph(inline_markup(cell), cell_style) for cell in row])
    widths = [available_width / column_count] * column_count
    table = Table(cell_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B668E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.white,
                    colors.HexColor("#F3F7F9"),
                ]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#AFC1CD")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2.5 * mm),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2.5 * mm),
                ("TOPPADDING", (0, 0), (-1, -1), 1.8 * mm),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8 * mm),
            ]
        )
    )
    return table


def markdown_to_story(markdown, style_map, available_width):
    lines = markdown.splitlines()
    story = []
    paragraph_lines = []
    index = 0

    def flush_paragraph():
        if paragraph_lines:
            text = " ".join(line.strip() for line in paragraph_lines)
            story.append(Paragraph(inline_markup(text), style_map["body"]))
            paragraph_lines.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            story.append(Preformatted("\n".join(code_lines), style_map["code"]))
        elif stripped == r"\[":
            flush_paragraph()
            formula_lines = []
            index += 1
            while index < len(lines) and lines[index].strip() != r"\]":
                formula_lines.append(lines[index].strip())
                index += 1
            formula = formula_to_plain(" ".join(formula_lines))
            story.append(Paragraph(escape_xml(formula), style_map["formula"]))
        elif stripped.startswith("# "):
            flush_paragraph()
            story.append(Spacer(1, 18 * mm))
            story.append(Paragraph(inline_markup(stripped[2:]), style_map["title"]))
        elif stripped.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[3:]), style_map["h2"]))
        elif stripped.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[4:]), style_map["h3"]))
        elif stripped.startswith("> "):
            flush_paragraph()
            quote_lines = [stripped[2:]]
            while index + 1 < len(lines) and lines[index + 1].strip().startswith("> "):
                index += 1
                quote_lines.append(lines[index].strip()[2:])
            story.append(
                Paragraph(inline_markup(" ".join(quote_lines)), style_map["quote"])
            )
        elif re.match(r"^[-*]\s+", stripped):
            flush_paragraph()
            text = re.sub(r"^[-*]\s+", "", stripped)
            story.append(Paragraph("• " + inline_markup(text), style_map["bullet"]))
        elif re.match(r"^\d+\.\s+", stripped):
            flush_paragraph()
            match = re.match(r"^(\d+)\.\s+(.*)", stripped)
            story.append(
                Paragraph(
                    f"{match.group(1)}. " + inline_markup(match.group(2)),
                    style_map["bullet"],
                )
            )
        elif "|" in stripped and stripped.startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            index -= 1
            rows = [
                [cell.strip() for cell in table_line.strip("|").split("|")]
                for table_line in table_lines
                if not re.match(r"^\|?[\s|:-]+\|?$", table_line)
            ]
            if rows:
                story.append(make_table(rows, style_map, available_width))
                story.append(Spacer(1, 3 * mm))
        elif stripped == "---":
            flush_paragraph()
            story.append(Spacer(1, 3 * mm))
        elif not stripped:
            flush_paragraph()
        elif stripped.startswith("`") and stripped.endswith("`"):
            flush_paragraph()
            story.append(Preformatted(stripped.strip("`"), style_map["code"]))
        else:
            paragraph_lines.append(line)
        index += 1

    flush_paragraph()
    return story


def main():
    register_fonts()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    markdown = SOURCE.read_text(encoding="utf-8")
    style_map = styles()

    left = right = 18 * mm
    top = 16 * mm
    bottom = 19 * mm
    frame = Frame(
        left,
        bottom,
        A4[0] - left - right,
        A4[1] - top - bottom,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    document = BaseDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=left,
        rightMargin=right,
        topMargin=top,
        bottomMargin=bottom,
        title="机器狗双目视觉体积测量完整学习报告",
        author="Codex 与 HUST",
        subject="Webots、双目视觉、点云融合与体积测量学习报告",
    )
    document.addPageTemplates(
        [PageTemplate(id="Report", frames=[frame], onPage=page_decorator)]
    )
    story = markdown_to_story(markdown, style_map, frame._width)
    document.build(story)
    print("Generated:", OUTPUT)


if __name__ == "__main__":
    main()
