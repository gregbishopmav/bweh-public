"""Broadcast-style score box (PNG with transparency) for one score state.

draw(state, names, scale) -> PIL RGBA image of the box only; it is overlaid near the top-left of the video.
Layout (per team row): NAMES (ball beside the serving player) | set1 | set2 | ... | current games | POINTS (highlighted)
A name part ending in "*" (review.serve_names: "AB*/CD") is the server: the ball is drawn right after it, no "*".
Without a known server player, the ball sits at the left of the serving team's row.
style: one of STYLES (the match's scoreboard look, chosen in Match setup).
python scoreboard_overlay.py  -> writes a few sample boxes to work/score_box_samples.png
"""
import functools
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from scoring import State, PT, match_winner

FONT_B = str(Path(__file__).resolve().parent / "fonts" / "DejaVuSans-Bold.ttf")   # free to redistribute (fonts/LICENSE_DEJAVU.txt)
# box, second row, points tab, points-tab text, text, lost-set numbers, ball, ball edge
STYLES = {
    "classic":  dict(label="Classic (navy and gold)", box=(16, 28, 52, 225), row2=(24, 40, 70, 225), tab=(245, 200, 40, 255),
                     tab_text=(20, 20, 30, 255), text=(255, 255, 255, 255), dim=(170, 182, 200, 255),
                     ball=(214, 240, 60, 255), edge=(120, 140, 20, 255)),
    "court":    dict(label="Court (green and white)", box=(18, 72, 50, 228), row2=(26, 90, 63, 228), tab=(246, 246, 240, 255),
                     tab_text=(16, 62, 42, 255), text=(255, 255, 255, 255), dim=(172, 208, 186, 255),
                     ball=(214, 240, 60, 255), edge=(120, 140, 20, 255)),
    "clay":     dict(label="Clay (terracotta and cream)", box=(146, 60, 33, 230), row2=(166, 72, 41, 230),
                     tab=(250, 236, 208, 255), tab_text=(112, 40, 18, 255), text=(255, 248, 236, 255),
                     dim=(238, 196, 170, 255), ball=(214, 240, 60, 255), edge=(120, 140, 20, 255)),
    "overcast": dict(label="Overcast (white, for grey skies)", box=(248, 248, 250, 238), row2=(231, 235, 242, 238),
                     tab=(22, 40, 82, 255), tab_text=(255, 255, 255, 255), text=(20, 28, 42, 255), dim=(108, 118, 134, 255),
                     ball=(200, 230, 30, 255), edge=(90, 110, 10, 255)),
    "night":    dict(label="Night (charcoal and optic yellow)", box=(14, 14, 18, 232), row2=(30, 30, 37, 232),
                     tab=(214, 240, 60, 255), tab_text=(14, 14, 18, 255), text=(255, 255, 255, 255), dim=(150, 150, 162, 255),
                     ball=(214, 240, 60, 255), edge=(214, 240, 60, 255)),
}
DEFAULT_STYLE = "classic"


def style_of(name):
    return STYLES.get(name or DEFAULT_STYLE, STYLES[DEFAULT_STYLE])


def point_text(st: State):
    a, b = st.points
    if st.tb:
        return str(a), str(b)
    if a >= 3 and b >= 3:
        if a == b:
            return "40", "40"
        return ("AD", "") if a > b else ("", "AD")
    return PT[min(a, 3)], PT[min(b, 3)]


SS = 4          # supersampling: draw 4x larger, then shrink with a high-quality filter -> smooth edges and text


class Sets(list):
    """A scoreboard's sets; open = the last one wasn't finished."""
    open = False


def result_text(names, sets):
    """One finished (or stopped) scoreboard as a line: 'AB/CD d. EF/GH 6-4 7-5' or 'AB/CD vs EF/GH 6-4 3-2'."""
    sc = " ".join(f"{a}-{b}" for a, b in sets)
    w = match_winner(sets)                       # best of 3 decides; extra sets played after it are just listed
    if getattr(sets, "open", False):             # the last one wasn't finished (3-2 when partners changed): not won,
        won = [sum((a > b) == (t == 0) for a, b in sets[:-1]) for t in (0, 1)]       # unless two sets were by then
        w = None if max(won, default=0) < 2 else w
    if w is not None:
        sc = " ".join(f"{(a, b)[w]}-{(a, b)[1 - w]}" for a, b in sets)
        return f"{names[w]} d. {names[1 - w]}  {sc}"
    return f"{names[0]} vs {names[1]}  {sc}"


def draw(st: State, names=("TEAM A", "TEAM B"), scale=1.0, out_scale=None, history=(), style=None, tag=None):
    """The box at `scale` (1.0 = sized for 1080p video). out_scale (default = scale) is the size of the returned image,
    so the app can ask for a bigger, sharper copy. Drawn at SS x and downsampled (LANCZOS), so the rounded corners,
    the ball and the letters are anti-aliased instead of jagged."""
    S = style_of(style)
    big = _draw(st, names, (out_scale or scale) * SS, S)
    if tag is not None:                                  # "BREAK POINT" / "SET POINT" / "MATCH POINT": a small tab;
                                                         # "" keeps its row empty, so nothing under it moves
        big = _with_tag(big, tag, (out_scale or scale) * SS, S)
    if history:                                          # earlier pairings: small lines under the live box
        big = _with_history(big, history, (out_scale or scale) * SS, S)
    w, h = big.size
    return big.resize((max(1, round(w / SS)), max(1, round(h / SS))), Image.LANCZOS)


# what the video's own font can't draw (emoji, Chinese, Korean ...) came out as empty boxes (2026-12-30): the computer's
# fonts, where it has them
OTHER_FONTS = ("seguiemj.ttf", "msyhbd.ttc", "malgunbd.ttf", "YuGothB.ttc", "segoeuib.ttf", "LeelaUIb.ttf", "NirmalaB.ttf",
               "NotoSansCJK-Bold.ttc", "PingFang.ttc", "Arial Unicode.ttf")


@functools.lru_cache(maxsize=256)
def _font(name, px):
    try:
        return ImageFont.truetype(name, px)
    except OSError:
        return None


@functools.lru_cache(maxsize=4096)
def _has(name, ch):
    f = _font(name, 40)
    if f is None:
        return False
    a, b = f.getmask(ch), f.getmask("\U0010fffe")
    return ch.isspace() or (a.size, bytes(a)) != (b.size, bytes(b))


def font_runs(text, f, px, name=FONT_B):
    """text in pieces, each with a font that can draw it: [(piece, font)]; f = the video's own font at px, or the font
    called name (letters that one doesn't have come from the video's own)."""
    out = []
    for ch in str(text):
        if ch in "\ufe0f\ufe0e\u200d":                  # joins or variants of an emoji: nothing to draw by themselves
            continue
        own = (name,) if name == FONT_B else (name, FONT_B)
        g = next((f if n == name else _font(n, px) for n in own if _has(n, ch) and ord(ch) < 0x1F000), None)
        g = g or next((_font(n, px) for n in OTHER_FONTS if _has(n, ch)), f)
        if out and out[-1][1] is g:
            out[-1][0] += ch
        else:
            out.append([ch, g])
    return [(t, g) for t, g in out] or [(" ", f)]


def name_font(text, px):
    """The video's own font, or one of the computer's when a name has letters it can't draw."""
    odd = {c for c in str(text) if not _has(FONT_B, c)}
    if odd:
        for n in OTHER_FONTS[1:]:
            if all(_has(n, c) for c in set(str(text))):
                return _font(n, px)
    return ImageFont.truetype(FONT_B, px)


def wrap_text(line, f, width):
    """A long line in several, at spaces (a word that is too long itself is cut)."""
    if f.getlength(line) <= width:
        return [line]
    out, now = [], ""
    for w in line.split(" "):
        while f.getlength(w) > width:
            k = max(1, int(len(w) * width / f.getlength(w)) - 1)
            if now:
                out.append(now)
                now = ""
            out.append(w[:k])
            w = w[k:]
        if now and f.getlength(now + " " + w) > width:
            out.append(now)
            now = w
        else:
            now = f"{now} {w}" if now else w
    return out + [now]


def _with_tag(box, text, scale, S):
    """A small tab just under the box's left edge (the user 2026-12-11: seen elsewhere, distracting when big, so
    small and unobtrusive)."""
    f = ImageFont.truetype(FONT_B, int(15 * scale))
    padx, h, gap = int(9 * scale), int(24 * scale), int(3 * scale)
    w = int(f.getlength(text) + 2 * padx)
    W, H = max(box.width, w), box.height + gap + h
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    img.alpha_composite(box, (0, 0))
    d = ImageDraw.Draw(img)
    y0 = box.height + gap
    if not text:
        return img
    d.rounded_rectangle([int(6 * scale), y0, int(6 * scale) + w, y0 + h - 1], radius=int(5 * scale), fill=S["tab"])
    d.text((int(6 * scale) + padx, y0 + h // 2), text, font=f, fill=S["tab_text"], anchor="lm")
    return img


def _with_history(box, history, scale, S):
    lines = [result_text(n, sets) for n, sets in history]
    f = name_font("".join(lines), int(19 * scale))
    lh, pad, gap = int(28 * scale), int(10 * scale), int(4 * scale)
    W = max(box.width, int(max(f.getlength(t) for t in lines) + 2 * pad))
    H = box.height + gap + lh * len(lines) + int(6 * scale)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    img.alpha_composite(box, (0, 0))
    d = ImageDraw.Draw(img)
    y0 = box.height + gap
    d.rounded_rectangle([0, y0, W - 1, H - 1], radius=int(6 * scale), fill=S["box"][:3] + (190,))
    for k, t in enumerate(lines):
        d.text((pad, y0 + int(3 * scale) + k * lh + lh // 2), t.replace("*", ""), font=f, fill=S["dim"], anchor="lm")
    return img


def _ball(d, x, cy, r, S):
    d.ellipse([x, cy - r, x + 2 * r, cy + r], fill=S["ball"], outline=S["edge"], width=max(1, r // 5))


def _parts(name):
    """'AB*/CD' -> [('AB', True), ('/', False), ('CD', False)]: text pieces and whether the ball follows."""
    out = []
    for k, p in enumerate(str(name).split("/")):
        if k:
            out.append(("/", False))
        out.append((p.replace("*", "").rstrip() if "*" in p else p, "*" in p))
    return out


NAME_MAX_W = 320       # the names' column never gets wider than this (px at 1080p): long names shrink, then shorten
NAME_PX, NAME_MIN_PX = 30, 21


def _shorten(name, level):
    """level 1: first names only ('Jonathan Smith' -> 'Jonathan'); level 2+: each player cut to fewer letters with a
    dot ('Jonathan' -> 'Jonath.'). Keeps the '/' and the server's '*'."""
    out = []
    for p in str(name).split("/"):
        star = "*" in p
        q = p.replace("*", "").strip()
        if level >= 1 and " " in q:
            q = q.split()[0]
        if level >= 2:
            keep = max(2, 9 - level)
            if len(q) > keep + 1:
                q = q[:keep] + "."
        out.append(q + ("*" if star else ""))
    return "/".join(out)


def _fit(names, scale, ball_w):
    """(font for the names, their parts): the largest size from NAME_PX down to NAME_MIN_PX at which the longer name
    fits NAME_MAX_W; if even the smallest doesn't fit, the names are shortened step by step (the user 2026-11-29: a
    scoreboard can't have 100 characters in a row). Both rows use the same size."""
    def width(ps, f):
        return sum(f.getlength(t) + (ball_w if b else 0) for t, b in ps)
    limit = NAME_MAX_W * scale
    for level in range(0, 9):
        nm = [_shorten(n, level) if level else n for n in names]
        parts = [_parts(n) for n in nm]
        for px in range(NAME_PX, NAME_MIN_PX - 1, -1):
            f = name_font("".join(map(str, names)).replace("*", ""), max(1, int(px * scale)))
            if max(width(ps, f) for ps in parts) <= limit:
                return f, parts
    return f, parts


def _draw(st: State, names=("TEAM A", "TEAM B"), scale=1.0, S=None):
    S = S or style_of(None)
    f = ImageFont.truetype(FONT_B, int(30 * scale))
    fs = ImageFont.truetype(FONT_B, int(22 * scale))
    rh, pad = int(46 * scale), int(12 * scale)
    r = int(7 * scale)
    ball_w = 2 * r + int(8 * scale)                     # ball after the server's initials, with a gap each side
    per_player = any("*" in str(n) for n in names)
    lead = 0 if per_player else int(20 * scale)         # no per-player server: keep the team ball column at the left
    fn, parts = _fit(names, scale, ball_w)              # the names' font: smaller (or the names shortened) when long

    def width(ps):
        return sum(fn.getlength(t) + (ball_w if b else 0) for t, b in ps)

    name_w = int(max(width(ps) for ps in parts) + 2 * pad + lead + 14 * scale)
    col_w = int(40 * scale)
    pt_w = int(64 * scale)
    sets = list(st.sets)
    ncols = len(sets) + (0 if st.done else 1)
    W = name_w + ncols * col_w + pt_w + pad
    H = 2 * rh + int(4 * scale)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, W - 1, H - 1], radius=int(8 * scale), fill=S["box"])
    d.rectangle([0, rh + int(2 * scale), W - pt_w - pad // 2, H - 1 - int(6 * scale)], fill=S["row2"])
    pts = point_text(st)
    for row in (0, 1):
        y = row * (rh + int(4 * scale))
        cy = y + rh // 2
        serving = st.server == row and not st.done
        if serving and not per_player:
            _ball(d, pad - 2, cy, r, S)
        x = pad + lead
        for t, bl in parts[row]:
            d.text((x, cy), t, font=fn, fill=S["text"], anchor="lm")
            x += fn.getlength(t)
            if bl:
                if serving:
                    _ball(d, x + int(4 * scale), cy, r, S)
                x += ball_w
        x = name_w
        for a, b in sets:
            v = (a, b)[row]
            won = v > (a, b)[1 - row]
            d.text((x + col_w // 2, cy), str(v), font=fs if not won else f, fill=S["text"] if won else S["dim"],
                   anchor="mm")
            x += col_w
        match_tb = st.tb and st.games == (0, 0)
        if st.done:
            continue
        if not match_tb:
            d.text((x + col_w // 2, cy), str(st.games[row]), font=f, fill=S["text"], anchor="mm")
        elif match_tb and row == 0:
            d.text((x + col_w // 2, H // 2), "TB", font=fs, fill=S["tab"], anchor="mm")
        x += col_w
        d.rectangle([x + int(4 * scale), y + int(5 * scale), x + pt_w - int(2 * scale), y + rh - int(5 * scale)],
                    fill=S["tab"])
        d.text((x + pt_w // 2 + int(1 * scale), cy), pts[row], font=f, fill=S["tab_text"], anchor="mm")
    if st.done:                                          # final score: a FINAL tab where the points would be
        x = name_w + ncols * col_w
        d.rectangle([x + int(4 * scale), int(5 * scale), x + pt_w - int(2 * scale), H - int(5 * scale)], fill=S["tab"])
        d.text((x + pt_w // 2 + int(1 * scale), H // 2), "FINAL", font=ImageFont.truetype(FONT_B, int(15 * scale)),
               fill=S["tab_text"], anchor="mm")
    return img


if __name__ == "__main__":
    from pathlib import Path
    samples = [State(), State(games=(3, 2), points=(2, 1), server=1),
               State(sets=((6, 4),), games=(5, 5), points=(4, 3), server=0),
               State(sets=((6, 4), (3, 6)), points=(7, 5), tb=10, tb_first=0, server=1)]
    ims = [draw(s, ("AB*/CD", "EF/GH")) for s in samples]
    W = max(i.width for i in ims); H = sum(i.height + 20 for i in ims)
    canvas = Image.new("RGBA", (W + 40, H + 20), (60, 120, 70, 255))
    y = 20
    for i in ims:
        canvas.alpha_composite(i, (20, y)); y += i.height + 20
    canvas.save(Path(__file__).resolve().parents[1] / "work" / "score_box_samples.png")
