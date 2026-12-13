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
    BaseDocTemplate, Frame, HRFlowable, Image, KeepTogether, ListFlowable,
    ListItem, NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer,
    Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "report.md"
OUT = ROOT / "report" / "report.pdf"
PAGE_W, PAGE_H = A4
MARGIN = 2.1 * cm
FRAME_W = PAGE_W - 2 * MARGIN
# Navy academic palette (approved design preview). Soft ink instead of
# pure black, pale blue-grey fills, one restrained accent.
NAVY = colors.HexColor("#1B3A5C")
ACCENT = colors.HexColor("#4A7CA5")
PALE = colors.HexColor("#E7EEF5")
PALE_STRONG = colors.HexColor("#DCE7F0")
INK = colors.HexColor("#24313D")
GREY = colors.HexColor("#52616E")
RULE = colors.HexColor("#C7D5E2")

S = {
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10.25,
                           leading=13.7, alignment=TA_JUSTIFY, spaceAfter=5,
                           textColor=INK),
    "eyebrow": ParagraphStyle("eyebrow", fontName="Helvetica-Bold",
                              fontSize=8.5, leading=11, textColor=ACCENT,
                              spaceBefore=12, spaceAfter=2, keepWithNext=1),
    "h1": ParagraphStyle("h1", fontName="Times-Bold", fontSize=15.5,
                         leading=18, textColor=NAVY, spaceBefore=0,
                         spaceAfter=3, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5,
                         leading=14.5, textColor=NAVY, spaceBefore=9,
                         spaceAfter=3.5, keepWithNext=1),
    "caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=9,
                              leading=12, alignment=TA_CENTER,
                              textColor=GREY, spaceBefore=4, spaceAfter=9),
    "tablecap": ParagraphStyle("tablecap", fontName="Helvetica-Bold",
                               fontSize=9, leading=12, alignment=TA_LEFT,
                               textColor=NAVY, spaceBefore=9, spaceAfter=4,
                               keepWithNext=1),
    "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=9.5,
                          leading=12.8, leftIndent=14, firstLineIndent=-14,
                          spaceAfter=4.5, textColor=INK),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.5,
                           leading=11, leftIndent=10, spaceAfter=6,
                           backColor=PALE, textColor=INK),
    "toc1": ParagraphStyle("toc1", fontName="Helvetica-Bold", fontSize=10.5,
                           leading=16, leftIndent=6, textColor=NAVY),
    "toc2": ParagraphStyle("toc2", fontName="Helvetica", fontSize=9.5,
                           leading=14, leftIndent=20, textColor=GREY),
}


def _link(url, label=None):
    return (f'<link href="{url}" color="#1B3A5C">'
            f'<u>{label or url}</u></link>')


def inline(text):
    text = html.escape(text)
    # Markdown links first, held as placeholders so the bare-URL pass
    # below does not re-linkify the href attribute.
    links = []

    def _md_link(match):
        label, url = match.group(1), match.group(2)
        links.append(_link(url, label) if url.startswith(("http://", "https://"))
                     else label)
        return f"\x00{len(links) - 1}\x00"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _md_link, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+?)`", r'<font face="Courier" size="9">\1</font>', text)

    def _bare_url(match):
        url = match.group(0)
        trailing = ""
        while url and url[-1] in ".,;:!?":
            trailing = url[-1] + trailing
            url = url[:-1]
        return _link(url) + trailing

    text = re.sub(r"https?://[^\s<]+", _bare_url, text)
    for i, link in enumerate(links):
        text = text.replace(f"\x00{i}\x00", link)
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


def _footer(canvas, doc, label):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.6)
    canvas.line(MARGIN, 1.55 * cm, PAGE_W - MARGIN, 1.55 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 1.22 * cm, label)
    canvas.drawRightString(PAGE_W - MARGIN, 1.22 * cm, str(doc.page))
    canvas.restoreState()


def cover_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 1.9 * cm, PAGE_W, 1.9 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 10.5)
    canvas.drawString(MARGIN, PAGE_H - 1.22 * cm, "FAHAD BIN SULTAN UNIVERSITY")
    canvas.setFont("Helvetica", 10.5)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.22 * cm,
                           "College of Computing")
    canvas.restoreState()
    _footer(canvas, doc, "MSC 520 Artificial Intelligence \u2014 Individual Project")


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 1.45 * cm, PAGE_W, 1.45 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(MARGIN, PAGE_H - 0.92 * cm,
                      "Early Identification of At-Risk Students")
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.92 * cm, "MSC 520")
    canvas.restoreState()
    _footer(canvas, doc,
            "MSC 520 Artificial Intelligence \u2014 Mohammad Someli (202614035)")


def title_page():
    eyebrow = ParagraphStyle("cover-eyebrow", fontName="Helvetica-Bold",
                             fontSize=10.5, leading=14, textColor=ACCENT)
    title = ParagraphStyle("title", fontName="Times-Bold", fontSize=27,
                           leading=32, textColor=NAVY)
    sub = ParagraphStyle("sub", fontName="Times-Italic", fontSize=13.5,
                         leading=18, textColor=GREY)
    fact_value = ParagraphStyle("fact-value", fontName="Helvetica-Bold",
                                fontSize=16, leading=19, alignment=TA_CENTER,
                                textColor=NAVY)
    fact_label = ParagraphStyle("fact-label", fontName="Helvetica",
                                fontSize=8.5, leading=11, alignment=TA_CENTER,
                                textColor=GREY)
    meta_label = ParagraphStyle("meta-label", fontName="Helvetica-Bold",
                                fontSize=9, leading=13, textColor=GREY)
    meta_value = ParagraphStyle("meta-value", fontName="Times-Roman",
                                fontSize=11.5, leading=14, textColor=INK)
    facts = Table(
        [[Paragraph(v, fact_value) for v in
          ("649", "15.4%", "0.571", "0.700")],
         [Paragraph(v, fact_label) for v in
          ("Portuguese students", "at-risk (G3 &lt; 10)",
           "Random Forest test F1", "recall — 14 of 20 found")]],
        colWidths=[FRAME_W / 4] * 4)
    facts.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
        ("LINEBEFORE", (1, 0), (-1, -1), 0.6, RULE),
        ("TOPPADDING", (0, 0), (-1, 0), 10),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    meta_rows = [
        ("STUDENT", "Mohammad Someli"),
        ("STUDENT ID", "202614035"),
        ("INSTRUCTOR", "Mohammad A. Mezher"),
        ("DEGREE", "Master of Science in Computer Science"),
        ("COURSE", "MSC 520 Artificial Intelligence — Individual Project"),
        ("DUE DATE", "15 December 2026"),
    ]
    meta = Table(
        [[Paragraph(k, meta_label), Paragraph(v, meta_value)]
         for k, v in meta_rows],
        colWidths=[3.6 * cm, FRAME_W - 3.6 * cm])
    meta.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [
        Spacer(1, 1.6 * cm),
        Paragraph("MSC 520 &nbsp;·&nbsp; ARTIFICIAL INTELLIGENCE", eyebrow),
        Spacer(1, 0.25 * cm),
        HRFlowable(width="16%", thickness=1.6, color=ACCENT, hAlign="LEFT",
                   spaceAfter=14),
        Paragraph("Early Identification of At-Risk Students<br/>"
                  "Using Machine Learning", title),
        Spacer(1, 0.5 * cm),
        Paragraph("A Comparative Study of Random Forest and Neural Networks",
                  sub),
        Spacer(1, 1.15 * cm),
        facts,
        Spacer(1, 1.25 * cm),
        meta,
        NextPageTemplate("page"),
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
    # Wide tables get slightly smaller type so numbers never wrap
    # mid-value; narrow tables keep the comfortable default size.
    cell_size = 7.4 if ncols >= 10 else 8.2
    cell = ParagraphStyle("cell", fontName="Times-Roman", fontSize=cell_size,
                          leading=cell_size + 2.1, textColor=INK)
    cell_bold = ParagraphStyle("cell-bold", parent=cell,
                               fontName="Times-Bold", textColor=NAVY)
    head = ParagraphStyle("head", fontName="Helvetica-Bold",
                          fontSize=cell_size, leading=cell_size + 2.1,
                          textColor=colors.white)
    highlight = [i for i, row in enumerate(rows)
                 if i > 0 and "Random Forest" in row[0]]
    data = []
    for i, row in enumerate(rows):
        style = head if i == 0 else (cell_bold if i in highlight else cell)
        data.append([Paragraph(inline(c), style) for c in row])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("LINEBELOW", (0, 1), (-1, -2), 0.4, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5 if ncols >= 10 else 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5 if ncols >= 10 else 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for i in highlight:
        style_cmds.append(("BACKGROUND", (0, i), (-1, i), PALE_STRONG))
    t.setStyle(TableStyle(style_cmds))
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
            scale = min(FRAME_W / img.imageWidth, (6.2 * cm) / img.imageHeight)
            img.drawWidth = img.imageWidth * scale
            img.drawHeight = img.imageHeight * scale
            img.hAlign = "CENTER"
            flow.append(KeepTogether([img, Paragraph(inline(caption), S["caption"])]))
            i += 1
            continue
        if line.startswith("## "):
            text = line[3:].strip()
            in_refs = text == "References"
            m = re.match(r"(\d+)\.\s+(.*)", text)
            if m:
                flow.append(Paragraph(f"SECTION {m.group(1)}", S["eyebrow"]))
                flow.append(Paragraph(inline(text), S["h1"]))
            elif text.startswith("Appendix"):
                flow.append(Paragraph("APPENDIX", S["eyebrow"]))
                flow.append(Paragraph(inline(text), S["h1"]))
            else:
                flow.append(Spacer(1, 15))
                flow.append(Paragraph(inline(text), S["h1"]))
            flow.append(HRFlowable(width="12%", thickness=1.4, color=ACCENT,
                                   hAlign="LEFT", spaceBefore=1, spaceAfter=6))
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
    cover_frame = Frame(MARGIN, 1.8 * cm, FRAME_W, PAGE_H - 4.1 * cm,
                        id="cover")
    doc.addPageTemplates([
        PageTemplate(id="cover", frames=[cover_frame], onPage=cover_page),
        PageTemplate(id="page", frames=[frame], onPage=header_footer),
    ])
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
