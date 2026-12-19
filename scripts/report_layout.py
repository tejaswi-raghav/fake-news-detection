"""ReportLab layout primitives for the evidence-driven article."""

from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader

BASE = Path(__file__).resolve().parents[1]
NAVY = colors.HexColor("#10283F")
BLUE = colors.HexColor("#176B9B")
LIGHT = colors.HexColor("#EEF4F8")
fontdir = Path("/System/Library/Fonts/Supplemental")
if (fontdir / "Times New Roman.ttf").exists():
    for name, fn in [
        ("Body", "Times New Roman.ttf"),
        ("BodyBold", "Times New Roman Bold.ttf"),
        ("BodyItalic", "Times New Roman Italic.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(fontdir / fn)))
else:
    pdfmetrics.registerFont(
        TTFont("Body", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
    )
    pdfmetrics.registerFont(
        TTFont("BodyBold", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
    )
    pdfmetrics.registerFont(
        TTFont("BodyItalic", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf")
    )
pdfmetrics.registerFontFamily(
    "Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBold"
)
styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="ResearchBody",
        fontName="Body",
        fontSize=10.2,
        leading=14.3,
        spaceAfter=7,
        alignment=TA_JUSTIFY,
    )
)
styles.add(
    ParagraphStyle(
        name="ResearchSmall", fontName="Body", fontSize=8.5, leading=11, spaceAfter=5
    )
)
styles.add(
    ParagraphStyle(
        name="ResearchCaption",
        fontName="BodyItalic",
        fontSize=9,
        leading=11.5,
        spaceBefore=5,
        spaceAfter=10,
        textColor=NAVY,
    )
)
styles.add(
    ParagraphStyle(
        name="ResearchH1",
        fontName="BodyBold",
        fontSize=17,
        leading=21,
        spaceBefore=3,
        spaceAfter=13,
        textColor=NAVY,
    )
)
styles.add(
    ParagraphStyle(
        name="ResearchH2",
        fontName="BodyBold",
        fontSize=11.5,
        leading=15,
        spaceBefore=9,
        spaceAfter=6,
        textColor=NAVY,
    )
)
styles.add(
    ParagraphStyle(
        name="ResearchTitle",
        fontName="BodyBold",
        fontSize=23,
        leading=27,
        spaceAfter=15,
        textColor=NAVY,
    )
)
styles.add(
    ParagraphStyle(
        name="ResearchCode", fontName="Courier", fontSize=8, leading=11, spaceAfter=7
    )
)


def p(s, style="ResearchBody"):
    return Paragraph(s, styles[style])


def h(s):
    return p(s, "ResearchH1")


def sub(s):
    return p(s, "ResearchH2")


def small(s):
    return p(s, "ResearchSmall")


def caption(s):
    return p(s, "ResearchCaption")


def table(rows, widths=None, size=8):
    st = ParagraphStyle(name="cell", fontName="Body", fontSize=size, leading=size + 2)
    data = [[Paragraph(escape(str(c)), st) for c in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
                ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, BLUE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F7F9FB")],
                ),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, BLUE),
            ]
        )
    )
    return t


WIDTH = 487


def fig(path, maxh=245, width=WIDTH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required evidence figure missing: {path}")
    iw, ih = ImageReader(str(path)).getSize()
    factor = min(width / iw, maxh / ih)
    return Image(str(path), width=iw * factor, height=ih * factor, hAlign="CENTER")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BLUE)
    canvas.setLineWidth(0.5)
    canvas.line(54, 40, 541, 40)
    canvas.setFont("Body", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(
        54, 28, "BITS Pilani, Dubai Campus  /  Concept Integration Assessment 2"
    )
    canvas.drawRightString(541, 28, str(doc.page))
    canvas.restoreState()


def build(pages, path):
    story = []
    for i, page in enumerate(pages):
        if i:
            story.append(PageBreak())
        story.extend(page)
    doc = SimpleDocTemplate(
        str(path),
        pagesize=(595.28, 841.89),
        leftMargin=54,
        rightMargin=54,
        topMargin=48,
        bottomMargin=54,
        title="Explainable and Lightweight Fake News Detection Using NLP",
        author="Tejaswi Raghavendra Banda",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
