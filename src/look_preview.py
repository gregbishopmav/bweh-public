"""The sketch in Settings -> How your videos look (the owner 2026-12-24): one drawn picture of the whole screen that shows
the straightening, the scoreboard with its break / set / match point tab, and the Bweh mark together. A drawing, not
footage: sharp when small, the same for everyone, and the tilt can be larger than life so the choices differ at a glance.
The scoreboard and the mark are the real ones, drawn larger than in a video so they can be read.

    sketch(straighten, style, tab, mark, width) -> PIL RGBA image, width x width * 9 / 16
"""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

W, H = 1600, 900
TILT = 4.0                                          # degrees; a real tripod is off by 0.5-2
MARK = Path(__file__).resolve().parent / "brand" / "watermark.png"


def _at(x, t):
    """Court plane -> picture: x -1..1 across the doubles court, t 0 (far baseline) .. 1 (near one)."""
    y = 350 + t ** 1.75 * 470
    return W / 2 + x * (300 + (y - 350) / 470 * 480), y


def _court(tilt):
    """The filmed scene on a canvas 1.5 x the picture, turned by `tilt`; the picture is its middle W x H."""
    w, h = W * 3 // 2, H * 3 // 2
    ox, oy = (w - W) // 2, (h - H) // 2
    im = Image.new("RGB", (w, h), "#6d8c6a")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, oy + 320], fill="#a9c8e2")
    for k, x in enumerate(range(-40, w, 92)):       # trees: something for a tilt and a blur to show on
        r = 52 + (k * 37) % 34
        d.ellipse([x - r, oy + 205 - r, x + r, oy + 205 + r], fill=("#4d7a52", "#5d8a55", "#3f6a4a")[k % 3])
    d.rectangle([0, oy + 215, w, oy + 335], fill="#35503f")
    for x in range(20, w, 120):                     # fence posts
        d.line([x, oy + 205, x, oy + 335], fill="#22362a", width=7)
    d.line([0, oy + 210, w, oy + 210], fill="#22362a", width=6)

    def line(a, b, width):
        d.line([ox + a[0], oy + a[1], ox + b[0], oy + b[1]], fill="white", width=width)
    d.polygon([(ox + x, oy + y) for x, y in (_at(-1, 0), _at(1, 0), _at(1, 1), _at(-1, 1))], fill="#3e6a9c")
    s = 0.75
    for a, b, width in ((_at(-1, 0), _at(1, 0), 6), (_at(-1, 1), _at(1, 1), 10), (_at(-1, 0), _at(-1, 1), 8),
                        (_at(1, 0), _at(1, 1), 8), (_at(-s, 0), _at(-s, 1), 7), (_at(s, 0), _at(s, 1), 7),
                        (_at(-s, .22), _at(s, .22), 6), (_at(-s, .75), _at(s, .75), 7), (_at(0, .22), _at(0, .75), 6)):
        line(a, b, width)

    def player(x, t, shirt, tall):
        px, py = _at(x, t)
        px, py, r = px + ox, py + oy, tall * .17
        d.rectangle([px - r * .8, py - tall * .4, px + r * .8, py], fill="#26313d")
        d.rounded_rectangle([px - r, py - tall * .82, px + r, py - tall * .35], radius=int(r * .6), fill=shirt)
        d.ellipse([px - r * .7, py - tall * 1.1, px + r * .7, py - tall * .8], fill="#d9a880")
    player(-.45, .03, "#d9534f", 74)
    player(.4, .2, "#d9534f", 86)
    (x0, y0), (x1, y1) = _at(-1.08, .48), _at(1.08, .48)
    d.polygon([(ox + x0, oy + y0 - 62), (ox + x1, oy + y1 - 62), (ox + x1, oy + y1), (ox + x0, oy + y0)], fill="#28323c")
    line((x0, y0 - 62), (x1, y1 - 62), 10)
    player(-.35, .7, "#f2c14e", 130)
    player(.5, .97, "#f2c14e", 158)
    return im.rotate(tilt, Image.BICUBIC) if tilt else im, ox, oy


@lru_cache(maxsize=3)
def _scene(straighten):
    im, ox, oy = _court(TILT if straighten == "off" else 0)
    if straighten == "zoom":                        # level, a little closer
        cx, cy = 100, 56
        return im.crop((ox + cx, oy + cy, ox + W - cx, oy + H - cy)).resize((W, H), Image.LANCZOS)
    im = im.crop((ox, oy, ox + W, oy + H))
    if straighten == "blur":                        # level, the corners the turn left empty filled with a blur
        keep = Image.new("L", (W * 3 // 2, H * 3 // 2), 0)
        ImageDraw.Draw(keep).rectangle([ox, oy, ox + W, oy + H], fill=255)
        keep = keep.rotate(-TILT, Image.BICUBIC).crop((ox, oy, ox + W, oy + H))
        soft = ImageEnhance.Brightness(im.filter(ImageFilter.GaussianBlur(34))).enhance(1.18)
        im = Image.composite(im, soft, keep)
    return im


def sketch(straighten="zoom", style="classic", tab=True, mark="off", width=330):
    im = _scene(straighten if straighten in ("zoom", "blur") else "off").convert("RGBA")
    if style and style != "none":
        from scoreboard_overlay import draw
        from scoring import State
        box = draw(State(sets=((6, 4),), games=(3, 5), points=(1, 3), server=1), ("Name1/Name2", "Name3*/Name4"),
                   scale=1.45, out_scale=1.45, style=style, tag="SET POINT" if tab else None)
        im.alpha_composite(box, (34, 34))
    if mark in ("top_right", "bottom_right") and MARK.exists():
        m = Image.open(MARK).convert("RGBA")
        m = m.resize((370, round(370 * m.height / m.width)), Image.LANCZOS)
        im.alpha_composite(m, (W - m.width - 34, 34 if mark == "top_right" else H - m.height - 34))
    return im.resize((width, width * H // W), Image.LANCZOS)
