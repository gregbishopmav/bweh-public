"""Find points the audio detector missed (cutting v6, 2026-11-12).

Some points make almost no sound (a far-side serve, a quiet return error; 3268 clips 74 and 106: a first-serve fault
then a second serve the audio never picked up). Pose sees their serves, but running pose over every gap of a 2-hour
recording costs hours. So the score resolver (review.Match, blind: no marks, no who-won model) is asked where a point
must be MISSING to make the serving sides, server ends and game starts of the detected points fit, and only those
gaps are scanned for serves. On 3268's v5 cut it flagged 5 gaps, all real misses (5 of the 6 points v5 missed).

recover(mid, video, pts, serve_info, lead, end_setting) -> (new pts list, report lines)
"""
import numpy as np

import review
import serve_pose as sp

FAULT_GAP = 20.0     # a serve followed within 20 s by another from the same end and side = a fault / let


def flagged(mid, pts, serve_info, sides_proxy):
    """Indices i (into pts) where the blind resolver assumes a point missing just before point i."""
    best = None
    for fs in (0, 1):                                   # who served first is unknown here: try both, keep the better
        m = object.__new__(review.Match)
        m.mid, m.video, m.out = mid, review.ROOT / "none.mp4", review.ROOT / "output" / mid
        m.points = [(float(s), float(e)) for s, e, *_ in pts]
        m.offsets = [0.0] * len(pts)
        m.sides = [(si or {}).get("side") or sides_proxy[k] for k, si in enumerate(serve_info)]
        m.pose_ends = [(si or {}).get("end") for si in serve_info]
        m.pose_new = [(si or {}).get("new_game") for si in serve_info]
        m.data = {"names": ["A", "B"], "first_server": fs, "match_tb": True, "winners": {}, "show_guesses": True}
        m.blind = True
        m._suggest_file = lambda: {}
        m._sf = (None, {})
        m.players = None
        ws, recs, states, _ = m.resolve()
        n_ins = sum(len(r[0]) for r in recs)
        if best is None or n_ins < best[0]:
            best = (n_ins, [i for i, r in enumerate(recs) if r[0]])
    return best[1]


def recover(mid, video, pts, serve_info, sides_proxy, lead, end_setting="medium", log=print):
    gaps = [i for i in flagged(mid, pts, serve_info, sides_proxy) if i > 0]
    if not gaps:
        log("missed-point scan: the score logic flags no gaps", flush=True)
        return pts, []
    W = [(pts[i - 1][1] + 0.3, pts[i][0] + 8.0) for i in gaps]          # the gap plus the next point's serve(s)
    log(f"missed-point scan: pose over {len(W)} gaps the score logic flags "
        f"({sum(b - a for a, b in W) / 60:.1f} min of video)", flush=True)
    sp.ensure(mid, W)
    P = sp.Pose(mid)
    new, report = [], []
    for i, (a, b) in zip(gaps, W):
        ev = sorted(sp.serve_events(P, a, b), key=lambda e: e[0])
        ev = [(t, end, sp.side_of(end, x)) for t, end, x, *_ in ev]
        keep = []
        for j, (t, end, side) in enumerate(ev):
            later = [e for e in ev[j + 1:] if e[0] - t < FAULT_GAP and e[1] == end and e[2] == side]
            if later:
                continue                                  # a fault or let: the re-serve follows
            if t >= pts[i][0] - 0.5:
                continue                                  # the next point's own serve
            if t - lead < pts[i - 1][1]:
                continue
            keep.append(t)
        for t in keep:
            new.append(t)
            report.append(f"gap before point {i + 1}: serve at {t:.1f}s added")
    if not new:
        log("missed-point scan: no serves found in the flagged gaps", flush=True)
        return pts, report
    # ends from the ball (the same end model the other points use), else a short default
    try:
        import ball_cut
        ends = ball_cut.ball_ends(mid, video, [(t, t + 2.5, 0.5) for t in new], end_setting, log=lambda *x, **y: None)
    except Exception:
        ends = [None] * len(new)
    out = [list(p) for p in pts]
    for t, e in zip(new, ends):
        nxt = min((p[0] for p in pts if p[0] > t), default=t + 30)
        e = e if e is not None else t + 5.0
        out.append([t - lead, min(max(e, t + 2.5), nxt - 0.3), 0.5])
    out.sort()
    log(f"missed-point scan: {len(new)} points added", flush=True)
    return out, report
