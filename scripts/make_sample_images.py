"""Creates the two sample 'slides' used by the demo (plain tables the vision model must read)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent.parent / "data" / "samples" / "files"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size)


def table_slide(path, title, subtitle, header, rows, footer):
    img = Image.new("RGB", (1100, 620), "#ffffff")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1100, 90], fill="#16324f")
    d.text((40, 24), title, font=font(34, True), fill="white")
    d.text((40, 105), subtitle, font=font(22), fill="#44546a")
    x0, y, col = 40, 170, [330, 230, 260, 200]
    x = x0
    for i, h in enumerate(header):
        d.rectangle([x, y, x + col[i], y + 52], fill="#e8eef5", outline="#b8c4d2")
        d.text((x + 12, y + 12), h, font=font(21, True), fill="#16324f")
        x += col[i]
    for r, row in enumerate(rows):
        x, yy = x0, y + 52 * (r + 1)
        for i, cell in enumerate(row):
            d.rectangle([x, yy, x + col[i], yy + 52], outline="#b8c4d2")
            d.text((x + 12, yy + 12), cell, font=font(21), fill="#1b2430")
            x += col[i]
    d.text((40, 540), footer, font=font(22, True), fill="#b3261e")
    img.save(path)


OUT.mkdir(parents=True, exist_ok=True)
table_slide(OUT / "northwind_slide.png", "Current dispatch process", "Northwind Logistics - Q4 operations review",
            ["Team", "Planning h per day", "Late changes", "Late deliveries"],
            [["Dispatch North", "14", "31 per week", "9 percent"], ["Dispatch South", "11", "24 per week", "7 percent"],
             ["Dispatch Central", "16", "38 per week", "12 percent"]],
            "All routes are planned by hand in spreadsheets")
table_slide(OUT / "contoso_slide.png", "Fuel cost trend", "Contoso Freight - 85 trucks, 3 depots",
            ["Quarter", "Fuel spend (USD)", "Empty miles", "Missed windows"],
            [["Q1", "410,000", "18 percent", "42"], ["Q2", "436,000", "19 percent", "51"],
             ["Q3", "459,000", "21 percent", "63"]],
            "Fuel spend up 12 percent year over year")
