"""Generate the project icon: assets/annotool.ico (multi-size) and assets/annotool.png.

The mark is the tool in one picture: a bounding box with corner brackets (the box prompt), a filled
mask blob inside it (the predicted mask), and a positive click dot. It is drawn with simple shapes
so that it stays legible at 16x16 in the taskbar and the title bar.

Usage:  python scripts/make_icon.py [--out assets/annotool.ico]

Requires Pillow (already a transitive dependency of matplotlib).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]
SUPERSAMPLE = 4                      # draw big, downsample: cheap anti-aliasing

BG_TOP = (31, 78, 121)               # deep blue, matches the report/slide accent
BG_BOTTOM = (16, 44, 71)
MASK = (86, 180, 233)                # mask overlay blue
MASK_EDGE = (175, 221, 247)
BOX = (255, 255, 255)
CLICK = (236, 64, 122)               # magenta, same role as the tool's target crosshair


def _rounded_gradient(size: int, radius_frac: float = 0.22) -> Image.Image:
    """Rounded square with a soft vertical gradient."""
    grad = Image.new("RGB", (1, size))
    for y in range(size):
        t = y / max(size - 1, 1)
        grad.putpixel((0, y), tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)))
    grad = grad.resize((size, size))

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1],
                                           radius=int(size * radius_frac), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    return out


def draw_icon(size: int) -> Image.Image:
    s = size * SUPERSAMPLE
    img = _rounded_gradient(s)
    d = ImageDraw.Draw(img)
    u = s / 100.0                                    # 1 unit = 1% of the icon

    # --- the predicted mask: a blob that reads as "segmented object" at any size
    blob = [(34, 62), (30, 44), (38, 31), (52, 27), (66, 32), (72, 45), (70, 60), (60, 70), (45, 70)]
    d.polygon([(x * u, y * u) for x, y in blob], fill=MASK + (255,),
              outline=MASK_EDGE + (255,), width=max(1, int(1.6 * u)))

    # --- box prompt: four corner brackets (a full rectangle turns to mush at 16 px)
    x0, y0, x1, y1 = 22 * u, 20 * u, 80 * u, 79 * u
    arm, w = 13 * u, max(1, int(2.6 * u))
    for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(cx, cy), (cx + dx * arm, cy)], fill=BOX + (255,), width=w)
        d.line([(cx, cy), (cx, cy + dy * arm)], fill=BOX + (255,), width=w)

    # --- positive click: the prompt that produced the mask
    r = 7.5 * u
    cx, cy = 50 * u, 50 * u
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=CLICK + (255,),
              outline=(255, 255, 255, 255), width=max(1, int(2.0 * u)))

    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "assets" / "annotool.ico"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    frames = [draw_icon(n) for n in ICO_SIZES]
    frames[-1].save(out, format="ICO", sizes=[(n, n) for n in ICO_SIZES])
    png = out.with_suffix(".png")
    frames[-1].save(png, format="PNG")

    print(f"[ok] {out}  ({', '.join(f'{n}x{n}' for n in ICO_SIZES)})")
    print(f"[ok] {png}")


if __name__ == "__main__":
    main()
