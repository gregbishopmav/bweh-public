"""The clip ends, but the rally goes on: extend it (2026-12-28). CUTFIX_EXTEND=0 switches it off.

A clip's end can come far too early when a stretch of the rally is quiet or the ball is lost (3277: 14-28 s cut off; the
first DJI match: 12 s). Extended only when BOTH say the rally goes on without a break from the clip's end:
  strikes heard no more than GAP s apart (rallies: 1-1.5 s; balls hit back after a point: longer silences), and
  the players still moving like a rally (vcut's in-play network over PLAY).
Nine matches: GAP 1.4-1.6 and PLAY 0.6-0.9 alike, from 1.8 s on wrong ones come in. Players alone: 11 better, 17 worse.
The network is only sure with ~30 s before and 20 s after in view (with 4 + 3 s it said 0.4 on a 12 s miss it gives 0.99),
so: strikes first (free), then a short look at the ~20 clips a match where they go on, then the long look at the ~3 where
that one doesn't say no.
"""
import os

import numpy as np

ON = os.environ.get("CUTFIX_EXTEND", "1") == "1"
GAP, PLAY, NEED, HEARD, MAYBE, DB, LONGEST = 1.6, 0.8, 2.0, 3.0, 0.4, 6.0, 40.0


def strikes_until(h, e, limit):
    """The last strike after e reached in steps of at most GAP s; h = strike times, sorted."""
    last = e - 1.0
    for t in h[(h > e - 1.0) & (h < limit)]:
        if t - last > GAP:
            break
        last = float(t)
    return last


def play_until(p, k0, e, to, fps):
    """The second up to which the in-play curve p (first frame k0) stays over PLAY from e on, at most `to`."""
    k = int(e * fps)
    while k - k0 < len(p) and p[k - k0] > PLAY and k / fps < to:
        k += 1
    return k / fps


def curve(mid, a, b):
    import serve_pose as sp
    import vcut
    sp.ensure(mid, [(a, b)], log=False)
    P, k0, k1 = sp.Pose(mid), int(a * vcut.FPS), int(b * vcut.FPS)
    F = vcut.frame_features(P, k0, k1)
    single = vcut.is_singles(F)
    if single:
        F = vcut.frame_features(P, k0, k1, singles=True)
    return vcut.inplay_curve(vcut.prep(F), vcut.load_model(vcut.SMODEL if single else vcut.MODEL)), k0


def extend(mid, pts, log=print):
    """pts = [[start, end, p], ...] -> (pts with some ends later, report lines)."""
    from pathlib import Path
    import gpu
    import serve_pose as sp
    import vcut
    f = Path(__file__).resolve().parents[1] / "work" / str(mid) / "hits.npy"
    if not f.exists() or not (gpu.torch_gpu() or gpu.dml() or os.environ.get("POSE_CACHE_ONLY") == "1"):
        return pts, []
    H = np.load(f)
    h = np.sort(H[H[:, 1] >= DB, 0])
    cand = []
    for i, (s, e, *_) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else 1e9
        last = strikes_until(h, e, min(nxt - 2.0, e + LONGEST))
        if last - e >= HEARD:
            cand.append((i, e, last, nxt))
    if cand:
        sp.ensure(mid, [(max(0.0, e - 8.0), e + 6.0) for _, e, _, _ in cand], log=False)      # all in one go: one decode each
    out, rep = [list(q) for q in pts], []
    for i, e, last, nxt in cand:
        p, k0 = curve(mid, max(0.0, e - 8.0), e + 6.0)
        j = int(e * vcut.FPS) - k0
        if not len(p[j:j + 20]) or p[j:j + 20].min() < MAYBE:
            continue
        p, k0 = curve(mid, max(0.0, e - 30.0), max(e + 20.0, last + 6.0))
        ne = min(play_until(p, k0, e, last + 1.5, vcut.FPS) - 1.0, last + 0.5, nxt - 0.5)
        if ne - e >= NEED:
            out[i][1] = float(ne)
            rep.append(f"point {i + 1}: the rally went on, end {e:.2f} -> {ne:.2f}")
    log(f"rally still on: {len(rep)} of {len(cand)} clips with hits after their end made longer", flush=True)
    return out, rep
