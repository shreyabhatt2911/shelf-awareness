"""Draw a clearly-labelled TEST receipt image, so the receipt reader can be tried without a real one.

Run:  python scripts/make_sample_receipt.py   ->  data/samples/sample_receipt.png
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LINES = [
    ("UIEN 1KG", 1.49),
    ("HALFVOLLE MELK 1L", 1.19),
    ("KIPFILET 500G", 6.49),
    ("EIEREN 10 ST", 3.29),
    ("TRSTOMATEN 6 ST", 2.19),
    ("BASMATI RIJST 1KG", 2.79),
    ("GEMBER 100G", 0.89),
    ("BONUS KORTING KIPFILET", -0.50),
]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "data" / "samples" / "sample_receipt.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    font_path = next((p for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                                  "/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf"]
                      if Path(p).exists()), None)
    font = ImageFont.truetype(font_path, 22) if font_path else ImageFont.load_default()
    total = round(sum(p for _, p in LINES), 2)
    text = ["  SAMPLE SUPERMARKT", "  ** TEST DATA, NOT A REAL RECEIPT **", "  Amsterdam   02-12-2026 18:42", ""]
    text += [f"  {name:<26}{price:>7.2f}" for name, price in LINES]
    text += ["  " + "-" * 33, f"  {'TOTAAL':<26}{total:>7.2f}", f"  {'PINNEN':<26}{total:>7.2f}", "",
             "  Bedankt en tot ziens!"]
    img = Image.new("RGB", (520, 40 + 34 * len(text)), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(text):
        draw.text((10, 20 + 34 * i), line, fill="black", font=font)
    img.save(out)
    print(f"Wrote {out} (total EUR {total:.2f})")


if __name__ == "__main__":
    main()
