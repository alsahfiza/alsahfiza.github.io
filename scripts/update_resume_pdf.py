"""Build a selectable, single-page A4 CV from the portfolio data."""
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

import yaml
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

root = Path(__file__).resolve().parents[1]
cv = yaml.safe_load((root / "_data/resume.yml").read_text())
person = cv["basics"]
for font in ["DejaVuSans", "DejaVuSans-Bold"]:
    pdfmetrics.registerFont(TTFont(font, f"/usr/share/fonts/truetype/dejavu/{font}.ttf"))

w, h = A4
pdf = Canvas(str(root / "assets/Resume.pdf"), pagesize=A4, invariant=True)
pdf.setTitle(person["name"] + " | Curriculum Vitae")
pdf.setAuthor(person["name"])
left, right, y = 36, w - 36, h - 32
ink, teal = "#132F2B", "#00745F"


def link(label, url):
    return f'<link href="{escape(url)}" color="{teal}">{escape(label)}</link>'


def line(text, size=9.85, bold=False, color=ink, gap=3, stamp="", indent=0):
    global y
    style = ParagraphStyle("cv", fontName="DejaVuSans-Bold" if bold else "DejaVuSans",
                           fontSize=size, leading=size*1.43, textColor=color)
    block = Paragraph(text, style)
    width = right - left - indent
    if stamp:
        pdf.setFont("DejaVuSans", 9)
        pdf.setFillColor(teal)
        pdf.drawRightString(right, y-size, stamp)
        width -= pdf.stringWidth(stamp, "DejaVuSans", 9) + 10
    _, height = block.wrap(width, h)
    y -= height
    block.drawOn(pdf, left+indent, y)
    y -= gap


def heading(title):
    global y
    y -= 14
    pdf.setStrokeColor("#BCD9D0")
    pdf.line(left, y, right, y)
    y -= 9
    line(title.upper(), 10.5, True, teal, 6)


def month(value):
    if value and len(value) == 7:
        value += "-01"
    return date.fromisoformat(value).strftime("%b %Y") if value else "Present"


line(person["name"], 25, True, gap=0)
line(person["label"], 13, True, teal, 7)
line("   ·   ".join(["Jeddah, Saudi Arabia", person["phone"],
                    link(person["email"], "mailto:"+person["email"]),
                    link("LinkedIn", person["profiles"][0]["url"]),
                    link("Portfolio", person["website"])]), 9.2, gap=10)
line(person["summary"], gap=6)
line("   /   ".join(person["tools"]), 9.5, True, teal)
heading("Experience")
for job in cv["work"]:
    line(job["position"], 11, True, gap=1,
         stamp=month(job["startDate"])+" – "+month(job["endDate"]))
    line(job["company"], color=teal)
    for point in job["highlights"]:
        line("•  "+escape(point), indent=5)
    y -= 4
heading("Education")
for degree in cv["education"]:
    title = degree["studyType"]+" in "+degree["area"]
    if degree.get("minor"):
        title += " with a Minor in "+degree["minor"]
    line(title, 10.2, True, stamp=degree["endDate"][:4])
    line(degree["institution"], gap=5)
    if degree.get("accreditation"):
        line(degree["accreditation"], 9)
heading("Certificates")
for cert in cv["certificate"]:
    line(link(cert["area"], cert["url"])+"   ·   "+cert["institution"],
         stamp=cert.get("dateLabel") or month(cert["date"]))
heading("Publication")
paper = cv["publications"][0]
line(link(paper["name"], paper["website"]), 10.2, True)
line(", ".join(paper["authors"]), 9.2)
line(paper["publisher"]+", 10(4), 11–20 (2023).", 9)
line(paper["summary"])
print("Remaining margin", y)
if y < 25:
    raise ValueError("CV no longer fits A4")
pdf.save()
