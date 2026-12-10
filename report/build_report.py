"""Build report/report.pdf from report/report.md using ReportLab.

Usage (from repository root, after installing requirements-build.txt):
    python report/build_report.py
"""
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem,
    PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "report.md"
OUT = ROOT / "report" / "report.pdf"
PAGE_W, PAGE_H = A4
MARGIN = 2.1 * cm
FRAME_W = PAGE_W - 2 * MARGIN
TEAL = colors.HexColor("#14532d")
TEAL_LIGHT = colors.HexColor("#e8f3ec")
GREY = colors.HexColor("#555555")

S = {
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10.3,
                           leading=13.6, alignment=TA_JUSTIFY, spaceAfter=5),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14,
                         leading=17, textColor=TEAL, spaceBefore=14,
                         spaceAfter=6, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5,
                         leading=14, textColor=TEAL, spaceBefore=10,
                         spaceAfter=4, keepWithNext=1),
    "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=8.8,
                              leading=11.5, alignment=TA_CENTER,
                              textColor=GREY, spaceBefore=3, spaceAfter=8),
    "tablecap": ParagraphStyle("tablecap", fontName="Times-Roman", fontSize=9,
                               leading=11.5, alignment=TA_LEFT,
                               spaceBefore=8, spaceAfter=3, keepWithNext=1),
    "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=9.5,
                          leading=12.5, leftIndent=14, firstLineIndent=-14,
                          spaceAfter=4),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.5,
                           leading=11, leftIndent=10, spaceAfter=6,
                           backColor=colors.HexColor("#f4f4f4")),
    "toc1": ParagraphStyle("toc1", fontName="Helvetica", fontSize=10.5,
                           leading=15, leftIndent=6),
    "toc2": ParagraphStyle("toc2", fontName="Helvetica", fontSize=9.5,
                           leading=13, leftIndent=20),
}


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+?)`", r'<font face="Courier" size="9">\1</font>', text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    return text


class Doc(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style = flowable.style.name
            if style == "h1":
                level = 0
                text = flowable.getPlainText()
                self.notify("TOCEntry", (level, text, self.page))
                key = f"h-{abs(hash((text, self.page))) % 10**8}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=level, closed=False)


def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(MARGIN, PAGE_H - 1.35 * cm,
                          "MSC 520 — Early Identification of At-Risk Students")
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.35 * cm,
                               "Mohammad Someli · 202614035")
        canvas.setStrokeColor(colors.HexColor("#cccccc"))
        canvas.line(MARGIN, PAGE_H - 1.5 * cm, PAGE_W - MARGIN, PAGE_H - 1.5 * cm)
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(GREY)
    canvas.drawCentredString(PAGE_W / 2, 1.25 * cm, str(doc.page))
    canvas.restoreState()


def title_page():
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=21,
                           leading=26, alignment=TA_CENTER, textColor=TEAL)
    sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=12.5,
                         leading=17, alignment=TA_CENTER, textColor=GREY)
    meta = ParagraphStyle("meta", fontName="Helvetica", fontSize=11.5,
                          leading=19, alignment=TA_CENTER)
    return [
        Spacer(1, 3.2 * cm),
        Paragraph("Early Identification of At-Risk Students<br/>Using Machine Learning", title),
        Spacer(1, 0.45 * cm),
        Paragraph("A Comparative Study of Random Forest and Neural Networks", sub),
        Spacer(1, 1.7 * cm),
        Paragraph("MSC 520 Artificial Intelligence — Individual Project", meta),
        Spacer(1, 0.8 * cm),
        Paragraph(
            "Fahad Bin Sultan University<br/>College of Computing<br/><br/>"
            "<b>Student:</b> Mohammad Someli<br/>"
            "<b>Student ID:</b> 202614035<br/>"
            "<b>Instructor:</b> Mohammad A. Mezher<br/>"
            "<b>Degree:</b> Master<br/>"
            "<b>Due date:</b> 15 December 2026", meta),
        PageBreak(),
    ]


def make_table(rows):
    ncols = len(rows[0])
    # Widths proportional to longest cell, capped so narrow columns stay readable.
    weights = []
    for c in range(ncols):
        longest = max(len(re.sub(r"\*\*|`", "", r[c])) for r in rows)
        weights.append(min(max(longest, 6), 34))
    total = sum(weights)
    widths = [FRAME_W * w / total for w in weights]
    cell = ParagraphStyle("cell", fontName="Times-Roman", fontSize=7.8,
                          leading=9.6)
    head = ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=7.8,
                          leading=9.6, textColor=colors.white)
    data = []
    for i, row in enumerate(rows):
        data.append([Paragraph(inline(c), head if i == 0 else cell) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TEAL_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b9cdc0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return t


def parse(md):
    lines = md.splitlines()
    # Skip title/metadata block; the title page is generated separately.
    start = next(i for i, l in enumerate(lines) if l.startswith("## Abstract"))
    lines = lines[start:]
    flow, i, in_refs = [], 0, False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip() or line.strip() == "---":
            i += 1
            continue
        if line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(html.escape(lines[i]))
                i += 1
            i += 1
            flow.append(Paragraph("<br/>".join(code).replace(" ", "&nbsp;"), S["code"]))
            continue
        m = re.match(r"!\[(.+)\]\((.+)\)", line)
        if m:
            caption, rel = m.group(1), m.group(2)
            path = (ROOT / "report" / rel).resolve()
            img = Image(str(path))
            scale = min(FRAME_W / img.imageWidth, (6.9 * cm) / img.imageHeight)
            img.drawWidth = img.imageWidth * scale
            img.drawHeight = img.imageHeight * scale
            img.hAlign = "CENTER"
            flow.append(KeepTogether([img, Paragraph(inline(caption), S["caption"])]))
            i += 1
            continue
        if line.startswith("## "):
            text = line[3:].strip()
            in_refs = text == "References"
            flow.append(Paragraph(inline(text), S["h1"]))
            i += 1
            continue
        if line.startswith("### "):
            flow.append(Paragraph(inline(line[4:].strip()), S["h2"]))
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            flow.append(make_table(rows))
            flow.append(Spacer(1, 4))
            continue
        if re.match(r"[-*] ", line) or re.match(r"\d+\. ", line):
            items = []
            while i < len(lines) and (re.match(r"[-*] ", lines[i]) or re.match(r"\d+\. ", lines[i])):
                items.append(Paragraph(inline(re.sub(r"^([-*]|\d+\.) ", "", lines[i])), S["body"]))
                i += 1
            flow.append(ListFlowable([ListItem(x) for x in items],
                                     bulletType="bullet", leftIndent=16))
            continue
        # Paragraph: accumulate until blank line or block start.
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(
                ("#", "|", "```", "![")) and lines[i].strip() != "---":
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        if text.startswith("**Table"):
            flow.append(Paragraph(inline(text), S["tablecap"]))
        elif in_refs and not text.startswith("*"):
            flow.append(Paragraph(inline(text), S["ref"]))
        else:
            flow.append(Paragraph(inline(text), S["body"]))
    return flow


def main():
    doc = Doc(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
              topMargin=1.9 * cm, bottomMargin=1.8 * cm,
              title="Early Identification of At-Risk Students Using Machine Learning",
              author="Mohammad Someli")
    frame = Frame(MARGIN, 1.8 * cm, FRAME_W, PAGE_H - 3.7 * cm, id="main")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame],
                                       onPage=header_footer)])
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"], S["toc2"]]
    toc.dotsMinLevel = 0
    story = title_page()
    story.append(Paragraph("Contents", ParagraphStyle("contents", parent=S["h1"])))
    story.append(toc)
    story.append(PageBreak())
    story.extend(parse(SRC.read_text(encoding="utf-8")))
    doc.multiBuild(story)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
