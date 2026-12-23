"""Small slide toolkit on reportlab (1280x720 pt pages). Text is wrapped with Paragraph; every box checks that its text fits."""
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white, black
from reportlab.platypus import Paragraph, Frame, KeepInFrame
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

pdfmetrics.registerFont(TTFont("Ar", "C:/Windows/Fonts/arial.ttf"))
pdfmetrics.registerFont(TTFont("Ar-B", "C:/Windows/Fonts/arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Ar-I", "C:/Windows/Fonts/ariali.ttf"))
pdfmetrics.registerFont(TTFont("Ar-BI", "C:/Windows/Fonts/arialbi.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Ar", normal="Ar", bold="Ar-B", italic="Ar-I", boldItalic="Ar-BI")

W, H = 1280, 720
NAVY = HexColor("#16294d"); BLUE = HexColor("#2f6db5"); GREY = HexColor("#5b6574"); LIGHT = HexColor("#eef2f8")
RED = HexColor("#b3392f"); GREEN = HexColor("#2c7a4b"); AMBER = HexColor("#c98a1a"); LINE = HexColor("#c9d2e0")
MARGIN = 56


def style(size=22, color=black, bold=False, lead=None, align=0, italic=False):
    font = "Ar-BI" if bold and italic else "Ar-B" if bold else "Ar-I" if italic else "Ar"
    return ParagraphStyle("s", fontName=font, fontSize=size, leading=lead or size * 1.28, textColor=color, alignment=align,
                          spaceAfter=0, spaceBefore=0)


class Deck:
    def __init__(self, path, footer):
        self.c = canvas.Canvas(path, pagesize=(W, H))
        self.c.setTitle("Team14_Final"); self.c.setAuthor("Team 14 (SLAI)")
        self.footer = footer
        self.n = 0
        self.problems = []

    # ---- primitives
    def text(self, x, y_top, w, h, html, size=22, color=black, bold=False, lead=None, align=0, italic=False, min_size=11):
        """Draw wrapped text in the box (x, y_top downward). Shrinks the font if needed; records a problem if it still overflows."""
        s = size
        while True:
            p = Paragraph(html, style(s, color, bold, lead and lead * s / size, align, italic))
            pw, ph = p.wrap(w, 10000)
            if ph <= h or s <= min_size:
                break
            s -= 0.5
        if ph > h + 0.5:
            self.problems.append(f"slide {self.n}: text overflow ({ph:.0f}>{h:.0f}) '{html[:50]}'")
        p.drawOn(self.c, x, H - y_top - ph)
        return ph

    def rect(self, x, y_top, w, h, fill=LIGHT, stroke=None, r=8):
        c = self.c
        c.setFillColor(fill)
        if stroke:
            c.setStrokeColor(stroke); c.setLineWidth(1.2)
        c.roundRect(x, H - y_top - h, w, h, r, stroke=1 if stroke else 0, fill=1)

    def line(self, x1, y1, x2, y2, color=LINE, wd=1.2):
        self.c.setStrokeColor(color); self.c.setLineWidth(wd); self.c.line(x1, H - y1, x2, H - y2)

    def arrow(self, x1, y1, x2, y2, color=GREY):
        c = self.c; c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(2)
        c.line(x1, H - y1, x2 - 8, H - y2)
        p = c.beginPath(); p.moveTo(x2, H - y2); p.lineTo(x2 - 12, H - y2 + 6); p.lineTo(x2 - 12, H - y2 - 6); p.close()
        c.drawPath(p, fill=1, stroke=0)

    def image(self, path, x, y_top, w, h=None):
        from reportlab.lib.utils import ImageReader
        im = ImageReader(path); iw, ih = im.getSize()
        h = h or w * ih / iw
        self.c.drawImage(im, x, H - y_top - h, w, h, mask="auto")
        return h

    # ---- slide frame
    def slide(self, title, subtitle=None, appendix=False, tag=None):
        if self.n:
            self.c.showPage()
        self.n += 1
        c = self.c
        c.setFillColor(white); c.rect(0, 0, W, H, stroke=0, fill=1)
        c.setFillColor(NAVY); c.rect(0, H - 96, W, 96, stroke=0, fill=1)
        self.text(MARGIN, 18, W - 2 * MARGIN - 200, 50, title, size=34, color=white, bold=True, lead=40)
        if subtitle:
            self.text(MARGIN, 62, W - 2 * MARGIN - 160, 28, subtitle, size=17, color=HexColor("#c9d6ee"))
        if tag:
            self.text(W - MARGIN - 190, 30, 190, 30, tag, size=15, color=HexColor("#c9d6ee"), align=2)
        c.setFillColor(GREY); c.setFont("Ar", 13)
        c.drawString(MARGIN, 22, self.footer + ("  ·  APPENDIX (graded, not presented)" if appendix else ""))
        c.drawRightString(W - MARGIN, 22, str(self.n))

    # ---- table
    def table(self, x, y_top, col_w, rows, row_h=40, size=18, header=True, align=None, bold_rows=(), fills=None, hl_rows=()):
        c = self.c
        y = y_top
        for ri, row in enumerate(rows):
            h = row_h[ri] if isinstance(row_h, (list, tuple)) else row_h
            hdr = header and ri == 0
            if hdr:
                self.rect(x, y, sum(col_w), h, fill=NAVY, r=0)
            elif ri in hl_rows:
                self.rect(x, y, sum(col_w), h, fill=HexColor("#fff3d6"), r=0)
            elif ri % 2 == 0:
                self.rect(x, y, sum(col_w), h, fill=LIGHT, r=0)
            cx = x
            for ci, cell in enumerate(row):
                al = (align[ci] if align else 0)
                self.text(cx + 8, y + 5, col_w[ci] - 16, h - 8, str(cell), size=size, color=white if hdr else black,
                          bold=hdr or ri in bold_rows, align=al, lead=size * 1.2)
                cx += col_w[ci]
            y += h
        self.line(x, y, x + sum(col_w), y, LINE)
        return y

    def save(self):
        self.c.save()
        return self.problems
