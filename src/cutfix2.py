"""Cut fix 2 (2026-11-23, the user's finished cut of windy 3274). Used by autocut.py after cutfix.refine when CUT_FIX2=1
(default on since the A/B in docs/history.md "cut fix 2"; --no-cut-fix2 or CUT_FIX2=0 = the old rules).

refine(mid, pts, curves, groups, log) -> (pts, report). Only drops clips or moves ends earlier; adds nothing.

(1) Nobody served (extra clips). A clip is dropped when ALL of:
    - pose is cached on >= 80 % of the 10 fps frames of its first 6 s (serve_cut asks for them, so this holds on
      every autocut clip) and pose finds no serve at either baseline in [start - 1, min(end, start + 8)]
      (serve_pose.serve_events, default "server stood still" test);
    - the strike detector was not sure it was a point (confidence < NOSERVE_P = 0.6);
    - no strike group (any confidence) ends in the 3 s before the clip: otherwise the clip is the second half of a
      rally whose start was dropped (3272 point 83), and the serve lies before it.
    Extras of this kind: balls hit after a point (3272 3554 / 4659), warm-up or between-set hitting (3274 7201),
    a fault whose re-serve was not seen (3274 3996).
(2) End at a lasting dead ball. cutfix ends at the first dip of the end model's "in play" curve only when the curve
    comes back above 0.8 afterwards. Here: also when it never comes back (stays < 0.8, e.g. 0.3-0.5 bumps from balls
    hit back in the wind): the first run of p < DEAD_LO lasting >= DEAD_GAP s after start + 2 s ends the clip
    (+ the usual 0.4 s), unless a pose serve follows it (a fault's pause).
"""
import os

import numpy as np
from safe_write import save_np  # noqa: E402

NOSERVE = os.environ.get("CUTFIX2_NOSERVE", "1") == "1"
DEADEND = os.environ.get("CUTFIX2_DEAD", "1") == "1"
NOSERVE_P = float(os.environ.get("CUTFIX2_NOSERVE_P", "0.6"))
RALLY_GAP = 3.0
# 2026-12-12 (3277, a calm night of long rallies): a clip from the MIDDLE of a rally was dropped as "nobody served"
# (6738-6756: steady hits every second from 6727 on, but no strike group there). With RALLY_HITS on, a clip is kept
# when >= RALLY_N hits were heard in the RALLY_BACK s before it and the clip before ended earlier than that (so the
# hits aren't balls hit after the previous point). A/B before it becomes the default.
RALLY_HITS = os.environ.get("CUTFIX2_RALLY", "0") == "1"
RALLY_BACK, RALLY_N = 4.0, 3
# 2026-12-21: every real point this rule dropped (TensorRT pose run, 3277) was a serve the YOLO pose missed. With
# CUTFIX2_FB=<folder>, a clip about to be dropped gets a second look with RTMPose poses from <folder> (serve_pose's
# BWEH_POSE_FALLBACK cache; pose_alt.py rtmpose fill <folder> <id> computes the windows logged in want.txt). Off by default.
NS_FB = os.environ.get("CUTFIX2_FB", "")
DEAD_LO, DEAD_GAP, MIN_RUN = 0.3, 1.6, 2.0
TOSS = os.environ.get("CUTFIX2_TOSS", "1") == "1"
TOSS_LEAD, TOSS_BACK = 1.4, 2.5       # autocut's LEAD_SERVE; how far before the clip start a strong serve may lie
TOSS_MIN = float(os.environ.get("CUTFIX2_TOSS_MIN", "1.5"))   # only fix starts this much later than serve - 1.4 s (smaller shifts = the usual choice between arm-up peaks)


def toss_start(P, s, e, prev_end):
    """(4) The clip starts after the serve: the first strike heard came > 0.5 s after the serve (a quiet or windy
    serve), so autocut's "serve near the first strike" test dropped it and started from the strike. A STRONG pose serve
    (cutfix.strong_serves) in [s - TOSS_BACK, s + TOSS_LEAD - 0.5] that is not repeated from the same spot later in the
    clip (= a fault) and lies after the previous clip -> start TOSS_LEAD s before it."""
    import serve_pose as sp
    import cutfix
    ev = [x for x in cutfix.strong_serves(P, s - TOSS_BACK, s + TOSS_LEAD - 0.5) if x[0] - TOSS_LEAD > prev_end + 0.3]
    if not ev:
        return None
    x = ev[0]
    later = sp.serve_events(P, x[0] + 3.0, min(e, x[0] + 20.0)) if e > x[0] + 3.5 else []   # any re-serve, strong or not
    if any(y[1] == x[1] and y[4] >= 3 and sp.side_of(y[1], y[2]) == sp.side_of(x[1], x[2]) for y in later):
        return None
    return float(x[0] - TOSS_LEAD)


def rally_before(hits, s, prev_end):
    """Hits heard in the RALLY_BACK s before s, after the previous clip: the clip is the middle of a rally."""
    if hits is None or not len(hits) or prev_end > s - RALLY_BACK:
        return False
    t = hits[:, 0]
    return int(np.sum((t >= s - RALLY_BACK) & (t < s))) >= RALLY_N


def no_serve(P, done, s, e, p, groups, hits=None, prev_end=-1e9):
    import serve_pose as sp
    if p >= NOSERVE_P:
        return False
    if RALLY_HITS and rally_before(hits, s, prev_end):
        return False
    ks = range(int(np.ceil(s * 10)), int(min(e, s + 6.0) * 10) + 1)
    if np.mean([k in done for k in ks]) < 0.8:
        return False
    if sp.serve_events(P, s - 1.0, min(e, s + 8.0)):
        return False
    if NS_FB:   # second look with RTMPose (serve_pose fallback) only on a clip about to be dropped
        old, sp.FALLBACK = sp.FALLBACK, NS_FB
        try:
            if sp.serve_events(P, s - 1.0, min(e, s + 8.0)):
                return False
        finally:
            sp.FALLBACK = old
    if groups is not None and len(groups) and np.any((groups[:, 1] < s) & (groups[:, 1] >= s - RALLY_GAP)):
        return False
    return True


def dead_end(pr, c, t_from):
    """Start of the first run of p < DEAD_LO lasting >= DEAD_GAP s after t_from + MIN_RUN, or None."""
    if len(c) < 2:
        return None
    bw = float(c[1] - c[0])
    low = pr < DEAD_LO
    i, n = 0, len(pr)
    while i < n:
        if low[i] and c[i] - t_from >= MIN_RUN:
            j = i
            while j < n and low[j]:
                j += 1
            if c[j - 1] - c[i] + bw >= DEAD_GAP:
                return float(c[i] - bw / 2)
            i = j
        else:
            i += 1
    return None


def refine(mid, pts, curves=(), groups=None, end_setting="medium", log=print):
    import serve_pose as sp
    import cutfix
    from ball_cut import OFFSET
    P = sp.Pose(mid)
    done = set(sp.cached(mid)[0]) if NOSERVE else set()
    hits = None
    if RALLY_HITS:
        from pathlib import Path
        hf = Path(__file__).resolve().parents[1] / "work" / mid / "hits.npy"
        hits = np.load(hf) if hf.exists() else None
    out, rep = [], []
    for k, (s, e, p) in enumerate(pts):
        if NOSERVE and no_serve(P, done, s, e, p, groups, hits, pts[k - 1][1] if k else -1e9):
            rep.append(f"point {k + 1} ({s:.1f}-{e:.1f}, p {p:.2f}): nobody served, dropped")
            continue
        if TOSS:
            ns = toss_start(P, s, e, out[-1][1] if out else -1e9)
            if ns is not None and ns < s - TOSS_MIN:
                rep.append(f"point {k + 1}: serve before the clip start, start {s:.2f} -> {ns:.2f}")
                s = ns
        if DEADEND and curves:
            ov = [max(0.0, min(e, c[0][-1]) - max(s, c[0][0])) for _, c in curves]
            j = int(np.argmax(ov))
            if ov[j] > 0:
                c, pr = curves[j][1]
                d = dead_end(pr, c, s)
                ne = None if d is None else d + OFFSET[end_setting]
                if ne is not None and s + 1.0 < ne < e - 0.5 and not cutfix.serve_after(mid, d, e) \
                        and not __import__("cutfix3").rally_resumes(mid, s, d, e):   # 2026-12-03, off by default
                    if __import__("vcut").still_playing(mid, ne, e):
                        rep.append(f"point {k + 1}: ball lost at {ne:.2f}, but the players are still rallying: end stays {e:.2f}")
                    else:
                        rep.append(f"point {k + 1}: ball dead for good, end {e:.2f} -> {ne:.2f}")
                        e = ne
        out.append([float(s), float(e), float(p)])
    log(f"cut fix 2: {sum('nobody' in x for x in rep)} clips dropped (nobody served), "
        f"{sum('for good' in x for x in rep)} ends at a lasting dead ball, {sum('serve before' in x for x in rep)} starts at the serve", flush=True)
    return out, rep


# ------------------------------------------------------------------ (3) serve-led recovery of missed points
# Short points in the wind (a far serve + a return error) make 4-10 weak sounds; the strike detector scores them
# 0.01-0.2, so no clip and no pose is ever looked at there (3274: 14 of the user's points). The serving side alternates
# deuce / ad inside a game, so two consecutive clips served from the SAME end and the SAME side 20-90 s apart (serve to
# serve) mean a point is missing between them (a game change moves the server to the other end in doubles or comes with
# a long break). Only such gaps are scanned: pose at 2 fps over the gap, then 10 fps around any raised arm at the
# expected end; a strong serve (cutfix.strong_serves) from that end and the OTHER side, not repeated from the same spot
# within 20 s (a fault), becomes a point: start = serve - 1.4 s, end from the ball model (else serve + 5 s).
GAPSCAN = os.environ.get("CUTFIX2_GAPSCAN", "1") == "1"
GAP_LO, GAP_HI, SCAN_STEP = 20.0, 90.0, 5          # serve-to-serve s; 10 fps frames per scanned frame (2 fps)
# 2026-12-03 (cut fix 3 study, off by default): CUTFIX2_GAP_HI=150 also scans 90-150 s gaps (3275 1861: a point after a
# long break, same end + side 123 s apart serve to serve)
GAP_HI = float(os.environ.get("CUTFIX2_GAP_HI", GAP_HI))


def _first(P, s, e):
    import serve_pose as sp
    f = sp.first_serve(sp.serve_events(P, s, min(e, s + 5.0)))
    return (f[0], f[1], sp.side_of(f[1], f[2])) if f else None


def flagged_gaps(P, pts):
    info = [_first(P, s, e) for s, e, *_ in pts]
    out = []
    for i in range(len(pts) - 1):
        a, b = info[i], info[i + 1]
        if a and b and a[2] != 0 and a[1] == b[1] and a[2] == b[2] and GAP_LO < b[0] - a[0] < GAP_HI:
            out.append((i, a[1], -a[2]))           # gap after clip i: look for a serve from end a[1], other side
    return out


def pose_sparse(mid, t0, t1, step=SCAN_STEP, log=print):
    """Pose on every step-th 10 fps frame in [t0, t1] that is not cached (both passes), into the shared cache."""
    import math
    import serve_pose as sp
    import court as courtmod
    done, _ = sp.cached(mid)
    ks = [k for k in range(int(math.ceil(t0 * sp.FPS / step)) * step, int(t1 * sp.FPS) + 1, step) if k not in done]
    if not ks or os.environ.get("POSE_CACHE_ONLY") == "1":
        return
    video = sp.video_path(mid)
    crop = sp.far_crop(courtmod.load(mid, ks[0] / sp.FPS))
    m = sp.get_model(); fsz = sp.far_imgsz(crop); x0, y0, x1, y1 = crop
    rows, dn = [], []
    import cv2
    import gpu
    for k in ks:                                   # one decode per frame (2 fps scan; seeking is cheap next to pose)
        for kk, f in sp.decode(video, k, 1):
            r1 = m.predict([f], imgsz=1280, conf=0.25, verbose=False, **gpu.yolo())[0]
            cr = cv2.resize(f[y0:y1, x0:x1], None, fx=sp.UPS, fy=sp.UPS, interpolation=cv2.INTER_CUBIC)
            r2 = m.predict([cr], imgsz=fsz, conf=0.2, verbose=False, **gpu.yolo())[0]
            rows.extend(sp._rows(r1, kk, 0, 1.0, 0, 0)); rows.extend(sp._rows(r2, kk, 1, sp.UPS, x0, y0)); dn.append(kk)
    R = np.array(rows, np.float32).reshape(-1, sp.NCOL)
    save_np(sp.cache_dir(mid) / f"seg_{ks[0]}_{ks[-1]}_s{step}.npz", packed=True, rows=R, done=np.array(dn, np.int64),
                        far_v=sp.FAR_V)
    log(f"  gap scan pose {mid}: {len(dn)} frames {t0:.0f}-{t1:.0f}", flush=True)


def recover(mid, video, pts, lead=1.4, end_setting="medium", log=print):
    """pts = [[s, e, p], ...] -> (pts with recovered points, report)."""
    import serve_pose as sp
    import cutfix
    P = sp.Pose(mid)
    gaps = flagged_gaps(P, pts)
    rep, new = [], []
    for i, end, side in gaps:
        a, b = pts[i][1] + 0.3, pts[i + 1][0] - 0.5
        if b - a < 3.0:
            continue
        pose_sparse(mid, a, b, log=log)
        P = sp.Pose(mid)
        ka, S, X = P.armup_series(a, b)
        e_ = -1 if end == "near" else 1
        hot = [(ka + j) / sp.FPS for j in np.nonzero(np.nan_to_num(S[e_], nan=-9) > sp.THR)[0]]
        if hot:
            sp.ensure(mid, [(max(a, t - 2.5), min(b + 0.5, t + 1.5)) for t in hot], log=False)
            P = sp.Pose(mid)
        ev = [x for x in cutfix.strong_serves(P, a, b) if x[1] == end and sp.side_of(x[1], x[2]) == side]
        ev = [x for x in ev if not any(y[1] == x[1] and sp.side_of(y[1], y[2]) == side and 0 < y[0] - x[0] <= 20.0
                                       for y in cutfix.strong_serves(P, x[0] + 0.5, min(b + 8.0, x[0] + 20.0)))]
        ev = [x for x in ev if x[0] - lead > a]
        if ev:
            t = float(ev[-1][0])
            new.append((t, pts[i + 1][0]))
            rep.append(f"gap {pts[i][1]:.1f}-{pts[i + 1][0]:.1f}: {end} {'deuce' if side > 0 else 'ad'} serve at {t:.1f} added")
    if not new:
        log(f"cut fix 2: {len(gaps)} gaps flagged, no point recovered", flush=True)
        return pts, rep
    try:
        import ball_cut
        ends = ball_cut.ball_ends(mid, video, [(t, t + 2.5, 0.5) for t, _ in new], end_setting, log=lambda *x, **y: None)
    except Exception:  # noqa: BLE001
        ends = [None] * len(new)
    out = [list(p) for p in pts]
    for (t, nxt), e in zip(new, ends):
        e = e if e is not None else t + 5.0
        out.append([t - lead, min(max(e, t + 2.5), nxt - 0.3), 0.5])
    out.sort()
    log(f"cut fix 2: {len(gaps)} gaps flagged, {len(new)} points recovered", flush=True)
    return out, rep
