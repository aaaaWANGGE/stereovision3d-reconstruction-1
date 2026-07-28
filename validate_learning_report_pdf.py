"""Validate PDF text coverage and create visual-review contact sheets."""

import re
from pathlib import Path

import pdfplumber
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
PDF = ROOT / "output" / "pdf" / "机器狗双目视觉体积测量完整学习报告.pdf"
SOURCE = ROOT / "机器狗双目视觉体积测量完整学习报告.md"
PAGES_DIR = ROOT / "tmp" / "pdfs" / "learning_report_pages_v3"


def validate_text():
    markdown = SOURCE.read_text(encoding="utf-8")
    with pdfplumber.open(PDF) as document:
        page_texts = [page.extract_text() or "" for page in document.pages]
    extracted = "\n".join(page_texts)
    headings = re.findall(r"^## (.+)$", markdown, re.MULTILINE)
    missing_headings = [heading for heading in headings if heading not in extracted]
    key_phrases = [
        "11.30875 L",
        "1.0447%",
        "5.83 L",
        "8.67 L",
        "mesh_is_watertight = false",
        "SPOT STEREO CAPTURE COMPLETE",
        "90470",
        "StereoSGBM",
    ]
    print("pages:", len(page_texts))
    print("source characters:", len(markdown))
    print("extracted characters:", len(extracted))
    print("chapter headings:", len(headings))
    print("missing chapter headings:", missing_headings)
    for phrase in key_phrases:
        print(f"key phrase {phrase!r}:", phrase in extracted)
    empty_pages = [
        index + 1 for index, page_text in enumerate(page_texts) if not page_text.strip()
    ]
    print("empty text pages:", empty_pages)
    if missing_headings or empty_pages:
        raise RuntimeError("PDF text coverage validation failed")
    if not all(phrase in extracted for phrase in key_phrases):
        raise RuntimeError("One or more key result/error phrases are missing")


def contact_sheets():
    image_paths = sorted(PAGES_DIR.glob("page-*.png"))
    if not image_paths:
        raise FileNotFoundError("Rendered page PNGs are missing")
    sheets = []
    per_sheet = 12
    thumb_width = 310
    label_height = 24
    for sheet_index, start in enumerate(range(0, len(image_paths), per_sheet), 1):
        batch = image_paths[start : start + per_sheet]
        cells = []
        for page_number, path in enumerate(batch, start + 1):
            image = Image.open(path).convert("RGB")
            ratio = thumb_width / image.width
            thumb = image.resize(
                (thumb_width, int(image.height * ratio)), Image.Resampling.LANCZOS
            )
            cell = Image.new(
                "RGB", (thumb.width, thumb.height + label_height), "white"
            )
            cell.paste(thumb, (0, label_height))
            draw = ImageDraw.Draw(cell)
            draw.text((8, 4), f"Page {page_number}", fill="black")
            cells.append(cell)
        columns = 3
        rows = (len(cells) + columns - 1) // columns
        cell_height = max(cell.height for cell in cells)
        sheet = Image.new(
            "RGB", (columns * thumb_width, rows * cell_height), "#D8E0E5"
        )
        for index, cell in enumerate(cells):
            x = (index % columns) * thumb_width
            y = (index // columns) * cell_height
            sheet.paste(cell, (x, y))
        output = PAGES_DIR / f"contact_sheet_{sheet_index}.jpg"
        sheet.save(output, quality=88)
        sheets.append(output)
    print("contact sheets:", *sheets, sep="\n")


if __name__ == "__main__":
    validate_text()
    contact_sheets()
