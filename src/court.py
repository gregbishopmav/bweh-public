"""Court geometry per match: a homography court metres <-> image pixels (+ optional lens distortion k1).

    python court.py MATCH [--video PATH] [--n 9] [--method classic|rallyclip]  -> work/<id>/court.json + court.jpg

Two methods (default from env COURT_METHOD, else classic):
- classic (ours, no third-party weights): court_classic.py. White-line mask from the median of N frames,
  Hough lines, a search over court-model assignments scored by line-pixel overlap, then a least-squares refinement
  that also fits one radial lens-distortion number k1 (needed for the 2019 fence GoPro). Finds singles sidelines.
- rallyclip: RallyClip's court_lines.onnx. Main PC only, not shipped (AGPL-3.0 since 2026-11-15; classic is enough)
  (DESIGN.md, docs/licensing.md). Kept for comparison (court_eval.py).

rallyclip details: the ONNX model (work/thirdparty/artifacts/rallyclip_v0.8.0/court_lines.onnx; AGPL-3.0 since 2026-11-15; kept out of shared copies)
predicts 5 line heat maps (near baseline, far baseline, left/right doubles sideline, net) at 128x72. We
average the maps over N frames spread over the recording (players hide different bits in each), fit each
line with RANSAC, intersect them into 6 points and fit a homography court metres -> image pixels.
Image coordinates are "1080p-equivalent" (x in 0..1920, y in 0..1080) whatever the source resolution.
Court metres: x across (doubles sidelines at +-5.485), y along (near baseline -11.885, net 0, far +11.885).

Helpers for other modules: load(mid) -> Court with .to_img(xy_m), .to_court(xy_px) (valid for points on the
ground only, e.g. bounces and feet), .net_y(x_px), .inside(xy_px, margin_m).
court.json: H (court -> undistorted 1080p px), points_px (4 doubles corners + net ends, image px), line_conf,
frames. Classic adds k1 (radial distortion, 0/absent = none; Court applies it), method, score and line_support
(share of each model line's in-frame length lying on detected paint, incl. singles_left / singles_right).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
ONNX = ROOT / "work" / "thirdparty" / "artifacts" / "rallyclip_v0.8.0" / "court_lines.onnx"
W, H = 512, 288
FW, FH = 1920, 1080
POINT_LINES = ((0, 2), (0, 3), (1, 2), (1, 3), (4, 2), (4, 3))
HW, HL = 10.97 / 2, 23.77 / 2
SW, SL = 8.23 / 2, 6.40
COURT_M = np.array([[-HW, -HL], [HW, -HL], [-HW, HL], [HW, HL], [-HW, 0], [HW, 0]], np.float64)
SEGS = [((-HW, -HL), (HW, -HL)), ((-HW, HL), (HW, HL)), ((-HW, -HL), (-HW, HL)), ((HW, -HL), (HW, HL)),
        ((-SW, -HL), (-SW, HL)), ((SW, -HL), (SW, HL)), ((-SW, -SL), (SW, -SL)), ((-SW, SL), (SW, SL)),
        ((0, -SL), (0, SL)), ((-HW, 0), (HW, 0))]


def _frames(video, n, t0=None, t1=None):
    if t0 is None or t1 is None:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(video)], capture_output=True, text=True,
                                   stdin=subprocess.DEVNULL).stdout.split()[0])
        ts = np.linspace(0.1, 0.9, n) * dur
    else:
        ts = np.linspace(t0, t1, n)
    for t in ts:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                            "-frames:v", "1", "-vf", f"scale={FW}:{FH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                           capture_output=True, stdin=subprocess.DEVNULL)
        if len(r.stdout) == FW * FH * 3:
            yield t, np.frombuffer(r.stdout, np.uint8).reshape(FH, FW, 3)


METHOD = os.environ.get("COURT_METHOD", "classic")


def detect(video, n=9, method=None):
    """-> (court.json dict, last frame). method: classic (ours) | rallyclip (main PC only).
    No method given and no COURT_METHOD env: the verified chooser (detect_verified), unless BWEH_COURT_CHOOSER=0."""
    if method is None and _use_chooser():
        return detect_verified(video, n)
    if (method or METHOD) == "classic":
        return detect_classic(video, n)
    return detect_rallyclip(video, n)


def detect_range(video, t0, t1, n=7, method=None):
    """Court fit from frames between t0 and t1 only (one camera position, camera_moves.py)."""
    if method is None and _use_chooser():
        return detect_verified(video, max(n, 9), t0, t1)
    if (method or METHOD) == "classic":
        return detect_classic(video, n, t0, t1)
    return detect_rallyclip(video, n)


def detect_classic(video, n=9, t0=None, t1=None):
    import court_classic as cc
    frames = [img for _, img in _frames(video, n, t0, t1)]
    if len(frames) < 3:
        raise RuntimeError(f"court: could only read {len(frames)} frames from {video}")
    Hm, k1, score, mask = cc.fit(frames)
    d = {"H": Hm.tolist(), "k1": k1, "method": "classic", "score": round(score, 1), "frames": len(frames)}
    c = Court(d)
    d["points_px"] = c.to_img(COURT_M).tolist()
    sup = line_support(c, mask)
    d["line_support"] = sup
    # same slots as rallyclip's 5 lines: near baseline, far baseline, left doubles, right doubles, net (not painted)
    d["line_conf"] = [sup.get(k) for k in ("near_baseline", "far_baseline", "doubles_left", "doubles_right")] + [None]
    return d, frames[-1]


def _cdict(Hm, k1, method, frames, mask):
    Hm = np.asarray(Hm, np.float64); Hm = Hm / Hm[2, 2]
    d = {"H": Hm.tolist(), "k1": float(k1), "method": method, "frames": len(frames)}
    c = Court(d)
    d["points_px"] = c.to_img(COURT_M).tolist()
    sup = line_support(c, mask)
    d["line_support"] = sup
    d["line_conf"] = [sup.get(k) for k in ("near_baseline", "far_baseline", "doubles_left", "doubles_right")] + [None]
    return d


def candidates(frames, log=None, passes=("hue", "rallyclip"), ev=None):
    """Court hypotheses from these frames. Passes: "hue" = classic as before (all refined hypotheses: 3 k1 starts x
    top 4), "lab" = classic on a line mask gated by the Lab chroma court mask (grey / faded courts), "rallyclip" =
    RallyClip (if its model is here) raw and refined to the paint. -> (list of court dicts, evidence)."""
    import court_classic as cc
    import court_verify as cv
    ev = ev or cv.evidence(frames)
    mask = ev[0]
    out = []
    for ps in passes:
        if ps in ("hue", "lab", "raw", "wide"):
            lst = []
            tag = {"hue": "classic", "lab": "classic_lab", "raw": "classic_raw", "wide": "classic_wide"}[ps]
            try:
                Hb, kb, sb, _ = cc.fit(frames, cands=lst, surface={"raw": "none", "wide": "union"}.get(ps, ps),
                                       wide=ps == "wide")
                out.append(_cdict(Hb, kb, tag, frames, mask))
                for i, (Hm, k1, sc) in enumerate(sorted(lst, key=lambda x: -x[2])):
                    out.append(_cdict(Hm, k1, f"{tag}_h{i}", frames, mask))
            except Exception as ex:  # noqa: BLE001
                if log:
                    log(f"  {tag} court fit failed: {ex}")
        elif ps == "rallyclip" and ONNX.exists():
            try:
                from court_rallyclip import rallyclip_frames   # developer-only module, never shipped
                d, _ = rallyclip_frames(frames)
                Hr = np.array(d["H"])
                out.append(_cdict(Hr, 0.0, "rallyclip", frames, mask))
                for k0 in (0.0, -0.15):
                    Hf, kf = cc.refine(Hr / Hr[2, 2], mask, k0)
                    out.append(_cdict(Hf, kf, f"rallyclip_refined{'' if k0 == 0 else '_k'}", frames, mask))
            except Exception as ex:  # noqa: BLE001
                if log:
                    log(f"  RallyClip court fit failed: {ex}")
    return out, ev


def choose(frames, log=None):
    """Fit with every method, verify every hypothesis against the painted lines (court_verify), keep the best one
    that passes. -> court dict with "verified" (bool), "verify" (the check) and "chooser" (all candidates)."""
    import court_verify as cv
    rows, ev = [], None
    # the Lab pass only when nothing passed yet; the wide search (more lines, oblique views) last of all. Without
    # RallyClip (the shared copy) the wide search gets 29 of 29 fittable test venues, as RallyClip did (docs/history.md)
    for passes in (("hue", "rallyclip"), ("lab",), ("wide",)):
        cands, ev = candidates(frames, log, passes, ev)
        for d in cands:
            try:
                v = cv.verify(d, ev=ev)
            except Exception as ex:  # noqa: BLE001
                v = {"ok": False, "score": -9, "reasons": [f"check failed: {ex}"]}
            rows.append((d, v))
        if any(r[1]["ok"] for r in rows):
            break
    if not rows:
        raise RuntimeError("court not found (no fitter gave a court)")
    ok = [r for r in rows if r[1]["ok"]]
    pool = ok or rows
    d, v = max(pool, key=lambda r: r[1]["score"])
    # sub-pixel refinement of the winner on the paint ridges; kept only if it verifies at least as well
    try:
        ds = cv.refine_to_paint(d, ev)
        if ds is not None:
            ds = _cdict(ds["H"], ds["k1"], ds["method"], frames, ev[0])
            vs = cv.verify(ds, ev=ev)
            rows.append((ds, vs))
            if vs["ok"] >= v["ok"] and vs["score"] >= v["score"]:
                d, v = ds, vs
    except Exception as ex:  # noqa: BLE001
        if log:
            log(f"  court sub-pixel refinement skipped: {ex}")
    d = dict(d)
    d["verify_version"] = cv.VERSION
    d["verified"] = bool(v["ok"])
    d["verify"] = {k: v.get(k) for k in ("score", "mean_support", "tight", "explained", "net", "judged", "reasons",
                                          "camera")}
    d["chooser"] = [{"method": c["method"], "ok": vv["ok"], "score": vv["score"],
                     "reasons": vv.get("reasons", [])[:3]} for c, vv in rows]
    return d


CHOOSER = os.environ.get("BWEH_COURT_CHOOSER", "1") != "0"


def _use_chooser():
    return CHOOSER and "COURT_METHOD" not in os.environ


def _dur(video):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 str(video)], capture_output=True, text=True,
                                stdin=subprocess.DEVNULL).stdout.split()[0])


def drift_groups(video, t0, t1, n=13, tol=3.0):
    """Small camera moves that camera_moves.py ignores on purpose (< 8 px on the 640x360 proxy, i.e. up to ~24 px at
    1080p: 3268 shifted ~10 px at ~4500 s) still move the far court by metres. Phase correlation of the court area of
    n frames against the middle one -> [(from, to)] runs of frames within tol px of each other (one run = steady)."""
    ts, gs = [], []
    for t, im in _frames(video, n, t0, t1):
        ts.append(t); gs.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[FH * 2 // 5:, FW // 8: FW * 7 // 8].astype(np.float32))
    if len(gs) < 4:
        return [(t0, t1)]
    ref = gs[len(gs) // 2]
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    sh = np.array([cv2.phaseCorrelate(ref, g, win)[0] for g in gs])
    runs, cur = [], [0]
    for i in range(1, len(sh)):
        if np.hypot(*(sh[i] - np.median(sh[cur], 0))) > tol:
            runs.append(cur); cur = [i]
        else:
            cur.append(i)
    runs.append(cur)
    runs = [r for r in runs if len(r) >= 2] or [list(range(len(sh)))]
    if len(runs) == 1:
        return [(t0, t1)]
    out = []
    for k, r in enumerate(runs):
        a = t0 if k == 0 else (ts[runs[k - 1][-1]] + ts[r[0]]) / 2
        b = t1 if k == len(runs) - 1 else (ts[r[-1]] + ts[runs[k + 1][0]]) / 2
        out.append((a, b))
    return out


def detect_verified(video, n=9, t0=None, t1=None, log=print, drift=True):
    """Fit with every fitter, verify against the painted lines; when nothing passes, try harder by itself: more frames
    (25) over the stretch, then each third of the stretch on its own (lighting / shadows change over a match).
    A small camera shift inside the stretch (drift_groups) gives one fit per part: the dict then has "segments"
    [{from, to, court}] (court.load(mid, t) uses them when there is no court_segments.json) and the main fields are
    the longest part's. Returns (court dict, a frame). "verified" False = the best we could do, flagged."""
    if t0 is None or t1 is None:
        dur = _dur(video)
        t0, t1 = 0.1 * dur, 0.9 * dur
    if drift:
        parts = drift_groups(video, t0, t1)
        if len(parts) > 1:
            if log:
                log(f"  camera shifted slightly inside {t0:.0f}-{t1:.0f} s: court per part " +
                    ", ".join(f"{a:.0f}-{b:.0f}" for a, b in parts))
            segs, best, img = [], None, None
            for a, b in parts:
                if b - a < 20:
                    segs.append({"from": round(a, 1), "to": round(b, 1), "court": None})
                    continue
                d, im = detect_verified(video, n, a, b, log, drift=False)
                segs.append({"from": round(a, 1), "to": round(b, 1), "court": d})
                if best is None or b - a > best[0]:
                    best, img = (b - a, d), im
            if best is not None:
                d = dict(best[1])
                d["segments"] = segs
                d["verified"] = all(x["court"]["verified"] for x in segs if x["court"] and x["to"] - x["from"] >= 60)
                return d, img
    tries = [(n, t0, t1), (25, t0, t1)]
    third = (t1 - t0) / 3
    if third >= 60:
        tries += [(12, t0 + i * third, t0 + (i + 1) * third) for i in range(3)]
    best, img, attempts = None, None, []
    for k, (nn, a, b) in enumerate(tries):
        frames = [im for _, im in _frames(video, nn, a, b)]
        if len(frames) < 3:
            continue
        try:
            d = choose(frames)
        except Exception as ex:  # noqa: BLE001
            attempts.append({"frames": len(frames), "from": round(a, 1), "to": round(b, 1), "error": str(ex)[:120]})
            continue
        attempts.append({"frames": len(frames), "from": round(a, 1), "to": round(b, 1), "method": d["method"],
                         "verified": d["verified"], "score": d["verify"]["score"]})
        if best is None or (d["verified"], d["verify"]["score"]) > (best["verified"], best["verify"]["score"]):
            best, img = d, frames[len(frames) // 2]
        if best["verified"]:
            break
        if log:
            log(f"  court not verified with {len(frames)} frames ({'; '.join(d['verify']['reasons'][:2])}): trying harder")
    if best is None:
        raise RuntimeError("court not found (no fitter gave a court)")
    best["attempts"] = attempts
    if log:
        log(f"  court {t0:.0f}-{t1:.0f} s: {best['method']}, {'VERIFIED' if best['verified'] else 'NOT VERIFIED'} "
            f"(score {best['verify']['score']}, {len(attempts)} attempt(s))")
    return best, img


WARNING = ("The app could not confirm the court lines for this match{where}. Who won each point, which end served "
           "and the automatic match start depend on the court, so treat those guesses as unreliable and check them "
           "in Review. The cut points themselves are not affected much.")


def _rejudge(d, video, t0, t1, n=9):
    """Judge a saved fit again with today's check (the lines stay as they are). -> True when its verdict changed."""
    import court_verify as cv
    frames = [im for _, im in _frames(video, n, t0, t1)]
    if len(frames) < 3:
        return False
    v = cv.verify(d, frames)
    was = d.get("verified")
    d["verified"] = bool(v["ok"])
    d["verify"] = {k: v.get(k) for k in ("score", "mean_support", "tight", "explained", "net", "judged", "reasons",
                                          "camera")}
    d["verify_version"] = cv.VERSION
    return d["verified"] != was


def reverify(mid, log=print):
    """2026-12-06: a court fit flagged "not verified" by an older version of the check is judged again by today's,
    so a correct fit stops showing the card's warning (a lit net once looked like stray paint). Only flagged fits
    are touched, and only their verdict. -> True when work/<id>/court.json was updated."""
    import court_verify as cv
    w = ROOT / "work" / mid
    f = w / "court.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return False
    segs = [x for x in d.get("segments") or [] if x.get("court")]
    flagged = d.get("verified") is False or any(x["court"].get("verified") is False for x in segs)
    if not flagged or int(d.get("verify_version", 1)) >= cv.VERSION:
        return False
    video = w / f"match_{mid}.mp4"
    if not video.exists():
        return False
    if segs:
        for x in segs:
            if x["court"].get("verified") is False and x["to"] - x["from"] >= 20:
                _rejudge(x["court"], video, x["from"], x["to"])
            x["court"]["verify_version"] = cv.VERSION
        main = next((x["court"] for x in segs if x["court"].get("H") == d.get("H")), None)
        if main is not None:
            d["verify"], d["verify_version"] = main["verify"], cv.VERSION
        d["verified"] = all(x["court"]["verified"] for x in segs if x["to"] - x["from"] >= 60)
        d["verify_version"] = cv.VERSION
    else:
        _rejudge(d, video, 0.1 * _dur(video), 0.9 * _dur(video))
    f.write_text(json.dumps(d, indent=1))
    if log:
        log(f"court check redone with today's check: {'VERIFIED' if d['verified'] else 'still not verified'}"
            f" {d['verify'].get('reasons') or ''}")
    return True


def reverify_segments(mid, log=print):
    """The same for work/<id>/court_segments.json (a court per stretch after camera moves): flagged stretches of an
    older check are judged again. -> True when the file was updated."""
    import court_verify as cv
    w = ROOT / "work" / mid
    f = w / "court_segments.json"
    try:
        segs = json.loads(f.read_text())
    except (OSError, ValueError):
        return False
    todo = [x for x in segs if x.get("court") and x["court"].get("verified") is False
            and int(x["court"].get("verify_version", 1)) < cv.VERSION and x["to"] - x["from"] >= 20]
    video = w / f"match_{mid}.mp4"
    if not todo or not video.exists():
        return False
    for x in todo:
        _rejudge(x["court"], video, x["from"], x["to"])
        if log:
            log(f"court check redone for {x['from']:.0f}-{x['to']:.0f} s: "
                f"{'VERIFIED' if x['court']['verified'] else 'still not verified'}")
    f.write_text(json.dumps(segs, indent=1))
    return True


def warning(mid):
    """Plain-words warning for the match card when the court fit could not be verified, else None. Matches fitted
    before the verifier existed (no "verified" key) give None."""
    w = ROOT / "work" / mid
    try:
        c = json.loads((w / "court.json").read_text())
    except (OSError, ValueError):
        return None
    bad = c.get("verified") is False
    where = ""
    try:
        segs = json.loads((w / "court_segments.json").read_text())
        badseg = [x for x in segs if x.get("court") and x["court"].get("verified") is False and x["to"] - x["from"] >= 60]
        if badseg and not bad:
            where = " in part of the recording (" + ", ".join(
                f"{int(x['from'] // 60)}-{int(x['to'] // 60)} min" for x in badseg[:3]) + ")"
            bad = True
    except (OSError, ValueError):
        pass
    return WARNING.format(where=where) if bad else None


def line_support(c, mask, tol=3.0):
    """Per model line: share of its in-frame projected length within tol px of line-mask pixels
    (None when less than 30 px of it is in frame)."""
    import court_classic as cc
    dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3)
    out = {}
    for name, a, b in cc.MODEL:
        t = np.linspace(0, 1, 400)[:, None]
        pts = np.array(a) * (1 - t) + np.array(b) * t
        q = np.c_[pts, np.ones(len(pts))] @ c.H.T
        p = c.to_img(pts)
        ok = (q[:, 2] > 0) & np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < FW - 1) & (p[:, 1] >= 0) & (p[:, 1] < FH - 1)
        seg = np.r_[0, np.hypot(*np.diff(np.nan_to_num(p), axis=0).T)]
        seg = np.where(ok & np.r_[False, ok[:-1]], np.minimum(seg, 50), 0)
        if seg.sum() < 30:
            out[name] = None
            continue
        hit = np.zeros(len(p))
        pi = p[ok].astype(int)
        hit[ok] = dist[pi[:, 1], pi[:, 0]] <= tol
        out[name] = round(float((seg * hit).sum() / seg.sum()), 3)
    return out


def detect_rallyclip(video, n=9):
    from court_rallyclip import rallyclip_frames      # developer-only module: not shipped
    return rallyclip_frames([img for _, img in _frames(video, n)])


class Court:
    def __init__(self, d):
        self.d = d
        self.H = np.array(d["H"]); self.Hi = np.linalg.inv(self.H)
        self.k1 = float(d.get("k1") or 0.0)

    def to_img(self, xy):
        p = cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)
        if self.k1:
            import court_classic as cc
            p = cc.distort(p, self.k1)
        return p

    def to_court(self, xy):
        p = np.asarray(xy, np.float64).reshape(-1, 2)
        if self.k1:
            import court_classic as cc
            p = cc.undistort(p, self.k1)
        return cv2.perspectiveTransform(p.reshape(-1, 1, 2), self.Hi).reshape(-1, 2)

    def net_y(self, x):
        x = np.asarray(x, np.float64)
        if self.k1:     # the net's ground line is curved in a distorted image: sample it
            p = self.to_img(np.c_[np.linspace(-HW - 3, HW + 3, 60), np.zeros(60)])
            return np.interp(x, p[:, 0], p[:, 1])
        a, b = self.to_img([(-HW, 0), (HW, 0)])
        return a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])

    def inside(self, xy, margin=1.5):
        c = self.to_court(xy)
        return (np.abs(c[:, 0]) <= HW + margin) & (np.abs(c[:, 1]) <= HL + margin + 3.0)


_SEGS = {}


def segments(mid):
    """[(from, to, Court or None)] when the camera moved during the match (camera_moves.py), else None."""
    f = ROOT / "work" / mid / "court_segments.json"
    try:
        mt = f.stat().st_mtime
    except OSError:
        f = ROOT / "work" / mid / "court.json"          # a small shift inside one stretch (detect_verified)
        try:
            mt = f.stat().st_mtime
            if not json.loads(f.read_text()).get("segments"):
                return None
        except (OSError, ValueError):
            return None
    if _SEGS.get(mid, (None,))[0] != mt:
        segs = json.loads(f.read_text())
        if isinstance(segs, dict):
            segs = segs["segments"]
        _SEGS[mid] = (mt, [(float(x["from"]), float(x["to"]), Court(x["court"]) if x.get("court") else None)
                           for x in segs])
    return _SEGS[mid][1]


def load(mid, t=None):
    """The match's court. With t (seconds in the recording) and a camera that moved: the court of that stretch
    (the nearest stretch that has a fit)."""
    if t is not None:
        segs = segments(mid)
        if segs:
            ok = [x for x in segs if x[2] is not None]
            if ok:
                inside = [x for x in ok if x[0] <= t < x[1]]
                return (inside or [min(ok, key=lambda x: min(abs(t - x[0]), abs(t - x[1])))])[0][2]
    return Court(json.loads((ROOT / "work" / mid / "court.json").read_text()))


def draw(d, img):
    c = Court(d); vis = img.copy()
    for a, b in SEGS:
        pts = np.array(a) * (1 - np.linspace(0, 1, 40)[:, None]) + np.array(b) * np.linspace(0, 1, 40)[:, None]
        q = np.c_[pts, np.ones(40)] @ c.H.T
        p = c.to_img(pts)
        ok = (q[:, 2] > 0) & np.all(np.abs(p) < 1e5, axis=1)
        if ok.sum() >= 2:
            cv2.polylines(vis, [p[ok].astype(np.int32)], False, (0, 255, 255), 2)
    return vis


def save_check(mid, d, img):
    """work/<id>/court.jpg: the fitted lines on a frame, to check a new match's court by eye (CLAUDE.md gotcha: the
    fit can take the wrong lines; every court-based step then goes wrong). Never fails the caller."""
    try:
        vis = cv2.resize(draw(d, img), (1280, 720))
        if "verified" in d:
            ok = d["verified"]
            txt = "court VERIFIED" if ok else "court NOT VERIFIED: " + "; ".join(d.get("verify", {}).get("reasons", [])[:2])
            cv2.putText(vis, txt[:110], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vis, txt[:110], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if ok else (0, 0, 255), 2)
        cv2.imwrite(str(ROOT / "work" / mid / "court.jpg"), vis)
    except Exception:  # noqa: BLE001
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--video"); ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--method", choices=["auto", "classic", "rallyclip"],
                    default=os.environ.get("COURT_METHOD", "auto"))
    ap.add_argument("--out", help="court json to write (default work/<id>/court.json + court.jpg)")
    a = ap.parse_args()
    video = a.video or ROOT / "work" / a.mid / f"match_{a.mid}.mp4"
    d, img = detect_verified(video, a.n) if a.method == "auto" else detect(video, a.n, a.method)
    out = Path(a.out) if a.out else ROOT / "work" / a.mid / "court.json"
    out.write_text(json.dumps(d, indent=1))
    if not a.out:
        save_check(a.mid, d, img)
    else:
        cv2.imwrite(str(out.with_suffix(".jpg")), cv2.resize(draw(d, img), (1280, 720)))
    print(a.mid, d.get("method"), "verified", d.get("verified"), "k1", d.get("k1", 0), "support", d.get("line_support"))


if __name__ == "__main__":
    main()
