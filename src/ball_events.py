"""Ball detections (ball_track.py) -> tracks -> per-clip ball facts.

    python ball_events.py MATCH [K ...]     # summary table vs the user's clip ends; plots for clips K

Tracks: greedy linking of the per-frame heat-map blobs with a constant-velocity prediction (gate grows with
the gap, gaps up to MAXGAP frames). Tracks that barely move (balls lying on court, lights) are dropped.
Per clip we report:
  first_move / last_move  first and last time a moving ball (speed > V_MIN px/frame, 1080p px at 30 fps) is seen
  turns                   y-direction reversals of the ball (cusps = hits or bounces)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAXGAP, GATE, GATE_PER_GAP = 5, 70.0, 35.0
MIN_LEN, MIN_PATH = 5, 120.0           # track must have >= 5 points and travel >= 120 px in total
V_MIN = 6.0                            # px per frame (~180 px/s at 30 fps)
FLAT_Y = 15.0                          # px: tracks this flat over a long sideways path are not balls


def link(t, blobs):
    """blobs (n,3,4) -> list of tracks, each an array of rows (frame, t, x, y)."""
    tracks, live = [], []
    for i in range(len(t)):
        cand = [b for b in blobs[i] if np.isfinite(b[0])]
        used = set()
        nxt = []
        for tr in live:
            fi, _, x, y = tr[-1]
            gap = i - fi
            if gap > MAXGAP:
                tracks.append(tr); continue
            if len(tr) >= 2:
                vx, vy = (tr[-1][2] - tr[-2][2]) / (tr[-1][0] - tr[-2][0]), (tr[-1][3] - tr[-2][3]) / (tr[-1][0] - tr[-2][0])
            else:
                vx = vy = 0.0
            px, py = x + vx * gap, y + vy * gap
            best, bd = None, GATE + GATE_PER_GAP * (gap - 1)
            for j, c in enumerate(cand):
                if j in used:
                    continue
                d = np.hypot(c[0] - px, c[1] - py)
                if d < bd:
                    best, bd = j, d
            if best is not None:
                used.add(best); tr.append((i, t[i], cand[best][0], cand[best][1]))
            nxt.append(tr)
        for j, c in enumerate(cand):
            if j not in used:
                nxt.append([(i, t[i], c[0], c[1])])
        live = nxt
    tracks += live
    out = []
    for tr in tracks:
        a = np.array(tr)
        if len(a) >= MIN_LEN and np.hypot(np.diff(a[:, 2]), np.diff(a[:, 3])).sum() >= MIN_PATH:
            # a ball always moves up/down in the image; cars' headlights behind the fence slide sideways at one height
            if len(a) >= 8 and np.ptp(a[:, 3]) < FLAT_Y and np.ptp(a[:, 2]) > 3 * FLAT_Y:
                continue
            out.append(a)
    return out


def clutter_cells(mid, kind="gt", frac=0.008, sub=""):
    """16-px cells where blobs show up in > frac of all tracked frames of a match (lights, signs, traffic)."""
    import glob
    f = ROOT / "work" / "ball" / mid / sub / f"clutter_{kind}.npy"
    if f.exists():
        return set(map(tuple, np.load(f)))
    P, N = [], 0
    for g in glob.glob(str(ROOT / "work" / "ball" / mid / sub / f"{kind}_*.npz")):
        b = np.load(g)["blobs"]; N += len(b)
        for j in range(3):
            m = np.isfinite(b[:, j, 0]); P.append(b[m, j, :2])
    if not P or N < 3000:
        return set()
    u, c = np.unique((np.vstack(P) // 16).astype(int), axis=0, return_counts=True)
    cells = u[c > frac * N]
    np.save(f, cells)
    return set(map(tuple, cells))


def drop_clutter(blobs, cells):
    if not cells:
        return blobs
    b = blobs.copy()
    for j in range(b.shape[1]):
        ok = np.isfinite(b[:, j, 0])
        idx = np.nonzero(ok)[0]
        bad = [i for i in idx if (int(b[i, j, 0] // 16), int(b[i, j, 1] // 16)) in cells]
        b[bad, j] = np.nan
    return b


def moving_frames(tracks):
    """(t, x, y, speed) of every tracked frame that moves faster than V_MIN."""
    rows = []
    for a in tracks:
        df = np.maximum(np.diff(a[:, 0]), 1)
        sp = np.hypot(np.diff(a[:, 2]), np.diff(a[:, 3])) / df
        sp = np.r_[sp[0], sp]
        for r, s in zip(a, sp):
            if s > V_MIN:
                rows.append((r[1], r[2], r[3], s))
    return np.array(sorted(rows)) if rows else np.zeros((0, 4))


def load_clip(mid, k, kind="gt"):
    d = np.load(ROOT / "work" / "ball" / mid / f"{kind}_{k:04d}.npz")
    return d["t"], d["blobs"], d["clip"]


def summary(mid, kind="gt"):
    files = sorted((ROOT / "work" / "ball" / mid).glob(f"{kind}_*.npz"))
    res = []
    for f in files:
        k = int(f.stem.split("_")[1])
        t, b, (s, e) = load_clip(mid, k, kind)
        mv = moving_frames(link(t, b))
        inside = mv[(mv[:, 0] >= s - 0.5) & (mv[:, 0] <= e + 4)] if len(mv) else mv
        res.append((k, s, e, len(link(t, b)), inside[0, 0] - s if len(inside) else np.nan,
                    inside[-1, 0] - e if len(inside) else np.nan))
    return np.array(res)


if __name__ == "__main__":
    mid = sys.argv[1]
    r = summary(mid)
    print(f"{len(r)} clips. first moving ball - user start: median {np.nanmedian(r[:, 4]):+.2f}s")
    print("last moving ball (up to 4 s after) - user end: median %+.2f s, quartiles %s" %
          (np.nanmedian(r[:, 5]), np.round(np.nanpercentile(r[:, 5], [10, 25, 75, 90]), 2)))
