"""Straighten tilted footage in the finished videos (the user 2026-11-22). Detection and marks use the original footage.

    python straighten.py MATCH            # measure each camera stretch, write work/<id>/straighten.json, print it
    python straighten.py MATCH --sheet    # + output/<id>/straighten_check.jpg: before / after per straightened stretch

Roll (the camera turned about its viewing axis) from two independent measures per stretch (camera_moves.py stretches,
else the whole match):
  verticals  long, near-vertical straight edges (light poles, fence and net posts) in the middle 70 % of the width
             (GoPro barrel distortion bends lines near the edges), median over 7 frames: their lean = the roll
  baselines  the mean angle of the near and far baselines from the court fit. The near baseline alone counts aiming
             off-centre (perspective) as tilt (3274 1:10: near -2.4 deg, far -1.3 deg), so both are averaged: with a
             level camera the two lean opposite ways and the mean is ~0 (since 2026-12-27 only when the two differ a lot)
Since 2026-11-24 (the user: "straighten based on baseline position") the BASELINES decide: a stretch is rotated whenever
|baseline roll| >= MIN_DEG. The verticals are still measured and logged (they used to have to agree within 1 deg,
which left most of 3274 tilted). Style (settings.json "straighten"): zoom (default: zoom to fill, no black
corners; 3.6 deg = 11 %), blur (no zoom, blurred corners), off.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# 2026-12-27 (the user, first 2.7K match: "straighten the baseline, as I always will"): the NEAR baseline is made level.
# The mean with the far one hid a tilt that shows (near 0.4 deg, far 0.0 -> 0.2, under the old 0.5 limit). The mean is
# used when the two differ by more than SPREAD_DEG (a camera aimed far off-centre), where levelling one tips the other.
MIN_DEG, SPREAD_DEG = 0.15, 1.2
HW, HL = 10.97 / 2, 23.77 / 2


def style(mid=None):
    """zoom | blur | off: the match's own choice (Before rendering, 2026-12-23), else the Settings default."""
    if mid:
        try:
            v = json.loads((ROOT / "output" / str(mid) / "score.json").read_text(encoding="utf-8")).get("straighten")
            if v in ("zoom", "blur", "off"):
                return v
        except Exception:
            pass
    try:
        s = json.loads((ROOT / "output" / "_app" / "settings.json").read_text())
        return s.get("straighten", "zoom")
    except Exception:
        return "zoom"


def _frames(video, a, b, n=7):
    cap = cv2.VideoCapture(str(video))
    out = []
    for t in np.linspace(a + (b - a) * 0.1, b - (b - a) * 0.1, n):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, f = cap.read()
        if ok:
            out.append(f)
    return out


def verticals_roll(frames):
    """Lean of long near-vertical edges, degrees (positive = the picture is rotated clockwise... measured as the angle
    to add with cv2.getRotationMatrix2D to make them vertical). None if too few."""
    angs = []
    for f in frames:
        h, w = f.shape[:2]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        e = cv2.Canny(g, 60, 160)
        L = cv2.HoughLinesP(e, 1, np.pi / 720, 40, minLineLength=int(h * 0.05), maxLineGap=4)
        if L is None:
            continue
        for x1, y1, x2, y2 in L.reshape(-1, 4):
            if min(x1, x2) < w * 0.1 or max(x1, x2) > w * 0.9:
                continue
            dx, dy = x2 - x1, y2 - y1
            if dy == 0:
                continue
            a = math.degrees(math.atan2(dx, abs(dy))) * (1 if dy > 0 else -1)   # 0 = vertical
            if abs(a) < 8:
                angs.append((a, math.hypot(dx, dy)))
    if len(angs) < 8:
        return None, len(angs)
    a = np.array(angs)
    # length-weighted median
    o = np.argsort(a[:, 0]); c = np.cumsum(a[o, 1])
    return float(a[o, 0][np.searchsorted(c, c[-1] / 2)]), len(angs)


def baseline_roll(court):
    import court as courtmod
    c = courtmod.Court(court)
    p = c.to_img(np.array([[-HW, -HL], [HW, -HL], [-HW, HL], [HW, HL]]))
    a1 = math.degrees(math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))
    a2 = math.degrees(math.atan2(p[3, 1] - p[2, 1], p[3, 0] - p[2, 0]))
    return a1 if abs(a1 - a2) <= SPREAD_DEG else (a1 + a2) / 2


def measure(mid, log=print):
    import court as courtmod
    video = ROOT / "work" / mid / f"match_{mid}.mp4"
    segs = courtmod.segments(mid)
    if segs:
        spans = [(a, b, c) for a, b, c in segs if b - a >= 20 and c is not None]
    else:
        cap = cv2.VideoCapture(str(video))
        dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1)
        spans = [(0.0, dur, courtmod.load(mid))]
    out = []
    for a, b, c in spans:
        fr = _frames(video, a, b)
        v, n = verticals_roll(fr)
        bl = baseline_roll(c.d) if c is not None else None
        # image y grows downwards: a baseline sloping up to the right (negative angle) = the camera rolled
        # anticlockwise; the verticals' lean has the same sign convention here (dx per dy)
        roll = None
        if bl is not None and abs(bl) >= MIN_DEG:
            roll = round(-bl, 2)
        out.append({"from": a, "to": b, "verticals": None if v is None else round(v, 2), "lines": n,
                    "baselines": None if bl is None else round(-bl, 2), "roll": roll})
        log(f"  {int(a) // 60}:{int(a) % 60:02d}-{int(b) // 60}:{int(b) % 60:02d}  verticals "
            f"{'-' if v is None else f'{v:+.1f}'} deg ({n} edges), baselines {'-' if bl is None else f'{-bl:+.1f}'} "
            f"deg -> {'straighten ' + format(roll, '+.1f') + ' deg' if roll else 'leave'}")
    (ROOT / "work" / mid / "straighten.json").write_text(json.dumps(out, indent=1))
    return out


def roll_at(mid, t):
    f = ROOT / "work" / mid / "straighten.json"
    if not f.exists():
        return 0.0
    for x in json.loads(f.read_text()):
        if x["from"] <= t < x["to"]:
            return x["roll"] or 0.0
    return 0.0


def zoom_for(deg, w=1920, h=1080):
    a = math.radians(abs(deg))
    return max((w * math.cos(a) + h * math.sin(a)) / w, (w * math.sin(a) + h * math.cos(a)) / h)


_SIZE = {}


def size(mid):
    """(width, height) of the match's recording: the straightened picture keeps its size (2.7K, 4K, 720p...)."""
    f = ROOT / "work" / str(mid) / f"match_{mid}.mp4"
    if not f.exists():
        return 1920, 1080
    k = (str(f), f.stat().st_mtime)
    if k not in _SIZE:
        cap = cv2.VideoCapture(str(f))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        _SIZE[k] = (w, h) if w and h else (1920, 1080)
    return _SIZE[k]


def vf(mid, t, w=None, h=None):
    """ffmpeg filter straightening the stretch at recording time t, or None."""
    st = style(mid)
    deg = roll_at(mid, t)
    if st == "off" or not deg:
        return None
    if not (w and h):
        w, h = size(mid)
    rad = math.radians(deg)
    if st == "blur":
        return (f"split[sa][sb];[sb]scale=iw/8:ih/8,boxblur=8:2,scale={w}:{h},eq=brightness=-0.08[bg];"
                f"[sa]rotate={rad:.5f}:ow=iw:oh=ih:c=none[fg];[bg][fg]overlay=0:0")
    s = zoom_for(deg, w, h)
    W, H = int(math.ceil(w * s / 2) * 2), int(math.ceil(h * s / 2) * 2)
    return f"rotate={rad:.5f}:ow=iw:oh=ih:bilinear=1,scale={W}:{H},crop={w}:{h}"


def level(mid, t):
    """For a clip that is zoomed by itself (slow-motion replays): (filter, where) with where(x, y) = the place of a
    point of the recording in the straightened picture, or None when that stretch isn't straightened."""
    f = vf(mid, t)
    if not f:
        return None
    w, h = size(mid)
    a, s = math.radians(roll_at(mid, t)), (zoom_for(roll_at(mid, t), w, h) if style(mid) == "zoom" else 1.0)

    def where(x, y):
        dx, dy = x - w / 2, y - h / 2
        return (w / 2 + s * (dx * math.cos(a) - dy * math.sin(a)), h / 2 + s * (dx * math.sin(a) + dy * math.cos(a)))
    return f, where


def sheet(mid, data):
    video = ROOT / "work" / mid / f"match_{mid}.mp4"
    rows = []
    for x in data:
        if not x["roll"]:
            continue
        t = (x["from"] + x["to"]) / 2
        f = _frames(video, t - 1, t + 1, 1)[0]
        h, w = f.shape[:2]
        s = zoom_for(x["roll"], w, h)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -x["roll"], s)   # cv2: + = anticlockwise; ffmpeg rotate: + = clockwise
        g = cv2.warpAffine(f, M, (w, h))
        lab = lambda im, tx: cv2.putText(cv2.resize(im, (960, 540)), tx, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                         (0, 0, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack([lab(f, f"{int(t) // 60}:{int(t) % 60:02d} before"),
                               lab(g, f"after: {x['roll']:+.1f} deg, {100 * (s - 1):.0f}% zoom")]))
    if rows:
        p = ROOT / "output" / mid / "straighten_check.jpg"
        cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("wrote", p)


if __name__ == "__main__":
    mid = sys.argv[1]
    d = measure(mid)
    if "--sheet" in sys.argv:
        sheet(mid, d)
