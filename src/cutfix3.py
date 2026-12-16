"""Cut fix 3 (2026-12-03, study of the user's own clip edits on 3274 / 3275; history "cut fix 3"). Every part is OFF
by default (env switches below); autocut.py calls refine() after cutfix2.refine and before cutfix2.recover.

(1) CUTFIX3_FAULTPAIR=1  Fault kept as its own clip. The first-serve fault got a clip of its own and the second serve
    came more than SAME_SIDE_GAP (20 s) later, so autocut's fault rule did not pair them (the receiver fetches the ball:
    3275 1953 / 1997 22.7 / 26.5 s, 3268 2857 23.3 s, 3274 4101). Clip i is dropped when its first STRONG pose serve
    (cutfix.strong_serves, in [s - 1, min(e + 1, s + 8)]) is repeated from the same end and the same side by the first
    clear serve of clip i + 1 (>= 5 arm-up frames, score >= 0.8, server still <= 0.1) 3-PAIR_HI s later.
    Same end + same side twice in a row is a fault / let or a missed point between; over the 6 matches no pair of real
    consecutive points was within 45 s (pairs.py study), so PAIR_HI = 30 s keeps a wide margin.
(2) CUTFIX3_RESTORE=1  A real point dropped as a fault. autocut's fault rule drops a span when the next one is served from
    the same side < 20 s later; a ball hit back over the net after the point (3275 5376: the near player knocks a ball
    to the far side, arm up but walking) looked like that re-serve. A dropped span (autocut DUMP "dropped_fault")
    is put back when it lasts >= 3 s, holds a strong serve, and no clear serve (as in (1)) follows from the same end
    and side 3-30 s later. Start = serve - 1.4 s, end = span end + 2 s (autocut's POST; no ball curve exists for it).
(3) CUTFIX3_DIPGUARD=1  A dip of the end model's curve in the middle of a long rally (a lob out of view: 3275 4188, cut
    11 s early by cutfix's "ball dead before the end"). cutfix / cutfix2 keep the old end when >= DIPGUARD_N strike
    onsets >= DIPGUARD_DB (3) dB louder than the point's own 90th percentile (work/<id>/hits.npy, clip start to the
    dip) follow between the new end and the old end: the rally went on. With +0 dB 3274 2138 (a right dip cut, 3 loud
    balls hit back after the point) was blocked too; +3 dB separates the 20 dip cuts of the 6 matches.
(4) CUTFIX3_VISEND=1  Late tails from the visual "point is over" detector (vis_end.py, work/vis_end/model_full.pkl,
    full-res players work/<id>/players15.pkl from track_full.py = "Thorough cutting" / deep analysis only; nothing
    happens without them). End -> visual end (last bin p > 0.5) + 1 s when that is > 3 s before the clip end, with NO
    fast-ball check (the history "full-res players" variant "last, +1 s, gap > 3 s, no ball check": protected 4
    identical, 3274a late 7 -> 2 but early 4 -> 6). Held-out 3275 (model never saw it): ends > 3 s late 6 -> 2,
    > 1 s early 6 -> 6, end MAE 0.56 -> 0.43 s.
"""
import os

FAULTPAIR = os.environ.get("CUTFIX3_FAULTPAIR", "1") == "1"
RESTORE = os.environ.get("CUTFIX3_RESTORE", "1") == "1"
PAIR_LO, PAIR_HI = 3.0, float(os.environ.get("CUTFIX3_PAIR_HI", "30"))
RESTORE_MIN = 3.0
DIPGUARD = os.environ.get("CUTFIX3_DIPGUARD", "1") == "1"
DIPGUARD_N, DIPGUARD_DB = 3, float(os.environ.get("CUTFIX3_DIPGUARD_DB", "3"))
_HITS = {}


def rally_resumes(mid, s, t_dip, e):
    """True when the rally audibly goes on after a dip of the end curve at t_dip (see (3)); False when the switch is off."""
    if not DIPGUARD:
        return False
    import numpy as np
    from pathlib import Path
    if mid not in _HITS:
        f = Path(__file__).resolve().parents[1] / "work" / mid / "hits.npy"
        _HITS[mid] = np.load(f) if f.exists() else np.zeros((0, 2))
    h = _HITS[mid]
    if not len(h):
        return False
    inside = h[(h[:, 0] > s) & (h[:, 0] < t_dip), 1]
    if len(inside) < 3:
        return False
    ref = np.percentile(inside, 90)
    after = h[(h[:, 0] > t_dip + 0.4) & (h[:, 0] < e), 1]
    return int(np.sum(after >= ref + DIPGUARD_DB)) >= DIPGUARD_N


VISEND = os.environ.get("CUTFIX3_VISEND", "0") == "1"
VIS_MARGIN, VIS_GAP = 1.0, 3.0


def enabled():
    return FAULTPAIR or RESTORE


def vis_ends(mid, pts, log=print):
    """(4): pull late ends back to the visual end. pts = [[s, e, p], ...] (final clips) -> (pts, report)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if not VISEND or not (root / "work" / mid / "players15.pkl").exists():
        return pts, []
    import pickle
    import numpy as np
    import vis_end as ve
    if not ve.MODEL_FULL.exists():
        return pts, []
    clf = pickle.loads(ve.MODEL_FULL.read_bytes())["clf"]
    out, rep = [], []
    for k, (s, e, p) in enumerate(pts):
        t, bl = ve.auto_track(mid, s, e)
        nxt = pts[k + 1][0] if k + 1 < len(pts) else np.inf
        X, c = ve.clip_features(mid, s, e, t, bl, min(e + ve.POST, max(e, nxt - 0.5)), pl_src="full")
        ev = ve.end_last(clf.predict_proba(X)[:, 1], c, s) if len(X) else np.nan
        if np.isfinite(ev) and e - (ev + VIS_MARGIN) > VIS_GAP:
            rep.append(f"point {k + 1}: visual end {ev:.1f}, end {e:.2f} -> {ev + VIS_MARGIN:.2f}")
            e = float(ev + VIS_MARGIN)
        out.append([s, e, p])
    log(f"cut fix 3: {len(rep)} ends at the visual end", flush=True)
    return out, rep


def _strong(P, s, e):
    import cutfix
    import serve_pose as sp
    ev = cutfix.strong_serves(P, s - 1.0, min(e + 1.0, s + 8.0))
    return (ev[0][0], ev[0][1], sp.side_of(ev[0][1], ev[0][2])) if ev else None


def _clear(P, t0, t1):
    """Clear serves in [t0, t1]: (t, end, side)."""
    import serve_pose as sp
    return [(x[0], x[1], sp.side_of(x[1], x[2])) for x in sp.serve_events(P, t0, t1, still=0.1)
            if x[4] >= 5 and x[3] >= 0.8 and sp.side_of(x[1], x[2]) != 0]


def refine(mid, pts, dropped=(), lead=1.4, post=2.0, log=print):
    """pts = [[s, e, p], ...]; dropped = autocut's DUMP["dropped_fault"] [((s, e, p), same_side, short_close), ...]."""
    import serve_pose as sp
    P = sp.Pose(mid)
    rep = []
    pts = [list(p) for p in pts]
    if RESTORE:
        for (s, e, p), *_ in dropped:
            if e - s < RESTORE_MIN:
                continue
            a = _strong(P, s, e)
            if a is None or any(q[0] < a[0] < q[1] for q in pts):
                continue
            if any(b[1] == a[1] and b[2] == a[2] for b in _clear(P, a[0] + PAIR_LO, a[0] + PAIR_HI)):
                continue
            ns, ne = a[0] - lead, e + post
            prev = [q for q in pts if q[1] <= a[0]]
            nxt = [q for q in pts if q[0] >= a[0]]
            ns = max(ns, prev[-1][1] + 0.3) if prev else ns
            ne = min(ne, nxt[0][0] - 0.3) if nxt else ne
            if ne > ns + 1.0:
                pts.append([float(ns), float(ne), float(p)])
                rep.append(f"span {s:.1f}-{e:.1f} (serve {a[0]:.1f}, no re-serve): restored as a point {ns:.2f}-{ne:.2f}")
        pts.sort()
    if FAULTPAIR:
        out = []
        for k, (s, e, p) in enumerate(pts):
            if k + 1 < len(pts):
                a = _strong(P, s, e)
                if a is not None:
                    s2, e2 = pts[k + 1][:2]
                    b = _clear(P, s2 - 1.0, min(e2, s2 + 6.0))
                    b = b[0] if b else None
                    if b and b[1] == a[1] and b[2] == a[2] and PAIR_LO < b[0] - a[0] <= PAIR_HI:
                        rep.append(f"point {k + 1} ({s:.1f}-{e:.1f}): serve {a[0]:.1f} repeated from the same spot at "
                                   f"{b[0]:.1f}: a fault, dropped")
                        continue
            out.append([s, e, p])
        pts = out
    log(f"cut fix 3: {sum('restored' in x for x in rep)} dropped points restored, "
        f"{sum('a fault, dropped' in x for x in rep)} fault clips dropped", flush=True)
    return pts, rep
