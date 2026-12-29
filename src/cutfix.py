"""Cut fixes after the user's review of the 3274 cut (2026-11-24). Used by autocut.py when --cut-fix is on.

The user on the 3274 video: (a) tails 6-13 s after the point is over, (b) a first-serve fault left in front of the second
serve, (c) seconds of lead-in before the toss, (d) never end a clip before the point is over.

refine(mid, pts, curves) runs on autocut's final points; it only moves a start later or an end earlier, never adds,
drops or renumbers points, and computes nothing new (cached pose + the end model's curves from ball_cut).

(b)+(c) Fault before a second serve. The clip holds two strong pose serves from the SAME end and side 3-20 s apart
(the user's rule: a serve followed by a second serve from the same side is a fault; a double fault keeps only the second
serve onward) -> the clip starts LEAD_RESERVE s before the last of them. Strong serve = >= 5 frames of arm-up, score
>= 0.9, server still (<= 0.1 body heights) in the 2 s before, receiver not moving (<= 0.35, or not seen). Unlike
serve_pose.fault_pairs there is no limit on loud sounds between the serves (windy 3274: 10-20 loud "strikes" between
fault and second serve) and the gap goes to 20 s (3274 point 21: 15.3 s); the first serve may lie up to 3 s before
the clip (point 25). Consecutive real points from the same side are always >= 24.6 s apart serve-to-serve (the user's 4
edits), so a same-side pair < 20 s apart is not two points. A long lead-in in front of a fault (point 31) goes with it.

(a)+(d) Tail. ball_cut ends a point at the LAST bin the end model calls "in play" (p > 0.5); balls hit back after the
point, the next server bouncing, and wind noise make it fire again seconds later (3274 points 18, 28: 9-11 s). The
fix ends the clip at the first DIP of the curve after the (new) clip start + MIN_RUN: a run of bins with p < DIP_HI
lasting >= DIP_GAP s whose minimum is < DIP_LO, followed by "in play" again (else it is the normal end, unchanged).
Live rallies keep p ~1.0, so a live rally is not chopped; the A/B (history) counts ends > 1 s before the user's.
"""
import os

import numpy as np

LEAD_RESERVE = float(os.environ.get("CUTFIX_LEAD", "2.4"))   # s before the second serve's pose time = the user's 3274 corrections (1.1-3.2, median 2.4) = his "1.2-1.6 s before the toss"
MIN_FRAMES, MIN_SCORE, SRV_STILL, RECV_MAX = 5, 0.9, 0.1, 0.35
GAP_LO, GAP_HI = 3.0, 20.0
DIP_HI, DIP_LO, DIP_GAP, MIN_RUN = 0.8, 0.3, 1.6, 2.0
FAULTS = os.environ.get("CUTFIX_FAULTS", "1") == "1"      # switches for A/B of the two parts
TAILS = os.environ.get("CUTFIX_TAILS", "1") == "1"


def strong_serves(P, t0, t1):
    import serve_pose as sp
    ev = sp.serve_events(P, t0, t1, still=np.inf)
    out = []
    for e in ev:
        if e[4] < MIN_FRAMES or e[3] < MIN_SCORE or not (np.isfinite(e[5]) and e[5] <= SRV_STILL):
            continue
        rm = sp.receiver_move(P, *e[:3])
        if np.isfinite(rm) and rm > RECV_MAX:
            continue
        if sp.side_of(e[1], e[2]) == 0:
            continue
        out.append(e)
    return out


def reserve_time(P, s, e):
    """Time of the last strong serve in the clip [s, e] (the first one may be up to 3 s before s) that repeats an
    earlier strong serve from the same end and side 3-20 s before it (= the first serve(s) were faults / lets)."""
    import serve_pose as sp
    ev = strong_serves(P, s - 3.0, e - 1.5)     # the fault can come just before the clip (3274 point 25)
    best = None
    for i in range(len(ev)):
        for j in range(i + 1, len(ev)):
            a, b = ev[i], ev[j]
            if a[1] == b[1] and sp.side_of(a[1], a[2]) == sp.side_of(b[1], b[2]) and GAP_LO <= b[0] - a[0] <= GAP_HI:
                if best is None or b[0] > best:
                    best = float(b[0])
    return best


def dip_end(pr, c, t_from):
    """Start of the first dip (see module doc) after t_from + MIN_RUN, or None."""
    if len(c) < 2:
        return None
    bw = float(c[1] - c[0])
    n, i = len(pr), 0
    while i < n:
        if pr[i] < DIP_HI and c[i] - t_from >= MIN_RUN:
            j = i
            while j < n and pr[j] < DIP_HI:
                j += 1
            if j < n and c[j - 1] - c[i] + bw >= DIP_GAP and pr[i:j].min() < DIP_LO:
                return float(c[i] - bw / 2)
            i = j
        else:
            i += 1
    return None


def serve_after(mid, t0, t1):
    """Any pose serve motion (serve_pose's default test: server still before the arm goes up) in [t0, t1]."""
    import serve_pose as sp
    global _P
    if _P is None or _P[0] != mid:
        _P = (mid, sp.Pose(mid))
    return bool(sp.serve_events(_P[1], t0, t1))


_P = None


def refine(mid, pts, curves=(), end_setting="medium", log=print):
    """pts = [[start, end, p], ...] (raw seconds); curves = [(span start, (bin centres, p)), ...] from
    ball_cut.ball_ends(return_curves=True). Returns (new pts, report lines)."""
    import serve_pose as sp
    from ball_cut import OFFSET
    P = sp.Pose(mid) if FAULTS else None
    out, rep = [], []
    for k, (s, e, p) in enumerate(pts):
        if FAULTS:
            r = reserve_time(P, s, e)
            # only when the clip starts > 4 s before the second serve (a fault serve >= 3 s earlier + its lead-in); a
            # clip already starting at the second serve keeps its own lead (3.5 s on a new game, 3272 point 22)
            if r is not None and s < r - 4.0:
                ns = r - LEAD_RESERVE
                rep.append(f"point {k + 1}: fault + second serve, start {s:.2f} -> {ns:.2f} (second serve {r:.1f})")
                s = ns
        if TAILS and curves:
            ov = [max(0.0, min(e, c[0][-1]) - max(s, c[0][0])) for _, c in curves]
            j = int(np.argmax(ov))
            if ov[j] > 0:
                c, pr = curves[j][1]
                d = dip_end(pr, c, s)
                if d is not None and serve_after(mid, d, e):
                    d = None          # a serve follows the dip: it was a fault's pause, not the end (3207 point 40)
                if d is not None:      # 2026-12-03 cut fix 3 (3), off by default: the rally went on after the dip
                    import cutfix3
                    if cutfix3.rally_resumes(mid, s, d, e):
                        d = None
                if d is not None:
                    ne = d + OFFSET[end_setting]
                    if s + 1.0 < ne < e - 0.5 and __import__("vcut").still_playing(mid, ne, e):
                        rep.append(f"point {k + 1}: ball lost at {ne:.2f}, but the players are still rallying: end stays {e:.2f}")
                    elif s + 1.0 < ne < e - 0.5:
                        rep.append(f"point {k + 1}: ball dead before the end, end {e:.2f} -> {ne:.2f}")
                        e = ne
        out.append([float(s), float(e), float(p)])
    log(f"cut fix: {sum('fault' in x for x in rep)} clips start at a second serve, "
        f"{sum('dead' in x for x in rep)} ends at the first dead ball", flush=True)
    return out, rep
