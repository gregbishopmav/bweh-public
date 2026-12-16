"""Learned rally reader, data side (2026-11-23): one input format for every source.

A point = cameras [(t (s), blobs (n, 5, 4) 1080p px, cam with .ray(px) -> world unit dirs and .C)] + window [t0, t1]
+ labels. Featurize: ball2d tracks per camera (same 2D front end as the user's pipeline), the kept track point per frame,
resampled on a 30 Hz grid over the last <= 16 s of the window. Per bin and camera slot (A = main / broadcast camera,
B = the user's 3274 far camera; empty for single-camera sources):
  mask, ray direction d (3), ground point of the ray (tanh(x/15), tanh(y/15), flag ray goes down), ray at the net
  plane y = 0 (tanh(x/8), tanh(z/3)), track-start flag, camera centre (x/10, y/20, z/10)  -> 13 per slot, 26 total.
Rays in court coordinates make sources with different cameras comparable (fence-height phone / GoPro, broadcast).

Labels per bin (NaN / -1 = not labelled by this source):
  ev  0 none, 1 hit by the near team, 2 hit by the far team, 3 bounce, 4 net   (ev_mask: which classes are labelled)
  bxy bounce position (m) at bounce bins; live 1 between the deciding serve and the dead ball
Point labels: near_won, hitter_far (last hitter's side), last_good (the last shot was good = the hitter won).
"""
import numpy as np

import ball2d

HZ = 30.0
MAXLEN = 16.0
NF = 13


SELECT = False          # ball3d.select_tracks drops many true sim tracks: off, sim has distractors instead


def track_points(t, blobs, min_len=6, cam=None):
    """per frame: chosen 2D ball point (NaN none) and a track-start flag (ball2d tracks, longest first). With a cam
    (ball3d.Cam API) the tracks go through ball3d.select_tracks (3D plausibility over the court, as the user's pipeline:
    drops LED signs, neighbour courts, shadows)."""
    n = len(t)
    xy = np.full((n, 2), np.nan)
    start = np.zeros(n, bool)
    try:
        trs = [x for x in ball2d.tracks(t, blobs) if len(x["f"]) >= min_len]
    except Exception:                                        # noqa: BLE001
        trs = []
    if SELECT and cam is not None and trs:
        import ball3d as b3
        try:
            with np.errstate(all="ignore"):
                sel = b3.select_tracks(np.asarray(t), [(np.asarray(x["f"]), np.asarray(x["xy"])) for x in trs], cam)
            trs = [{"f": f, "xy": q} for f, q in sel]
        except Exception:                                    # noqa: BLE001
            pass
    trs.sort(key=lambda x: -len(x["f"]))
    for x in trs:
        f = np.asarray(x["f"])
        free = np.isnan(xy[f, 0])
        if free.mean() < 0.7:
            continue
        xy[f[free]] = np.asarray(x["xy"])[free]
        start[f[free][0]] = True
    return xy, start


def slot_feats(t, xy, start, cam, grid):
    """-> (len(grid), NF) for one camera."""
    F = np.zeros((len(grid), NF), np.float32)
    ok = np.isfinite(xy[:, 0])
    if ok.sum() == 0:
        return F
    idx = np.clip(np.round((t[ok] - grid[0]) * HZ).astype(int), -1, len(grid))
    good = (idx >= 0) & (idx < len(grid))
    tt, P, S, idx = t[ok][good], xy[ok][good], start[ok][good], idx[good]
    if not len(idx):
        return F
    D = cam.ray(P)
    C = np.asarray(cam.C, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -C[2] / D[:, 2]
        g = C[:2] + s[:, None] * D[:, :2]
        down = D[:, 2] < -1e-3
        g[~down] = 0.0
        sn = -C[1] / D[:, 1]
        nz = C[None, [0, 2]] + sn[:, None] * D[:, [0, 2]]
        nz[~np.isfinite(nz)] = 0.0
        nz[sn <= 0] = 0.0
    # one sample per bin (the latest)
    for j in range(len(idx)):
        b = idx[j]
        F[b] = [1.0, D[j, 0], D[j, 1], D[j, 2], np.tanh(g[j, 0] / 15), np.tanh(g[j, 1] / 15), float(down[j]),
                np.tanh(nz[j, 0] / 8), np.tanh(nz[j, 1] / 3), float(S[j]), C[0] / 10, C[1] / 20, C[2] / 10]
    return F


def featurize(cams, t0, t1):
    """cams: list of (slot 'A'|'B', t, blobs, cam). -> grid (T,), X (T, 2 * NF)."""
    t0 = max(t0, t1 - MAXLEN)
    grid = np.arange(t0, t1, 1 / HZ)
    X = np.zeros((len(grid), 2 * NF), np.float32)
    for slot, t, blobs, cam in cams:
        if t is None or not len(t):
            continue
        t = np.asarray(t)
        if len(t) > 2 and np.median(np.diff(t)) < 0.75 / HZ:       # > 40 fps: track at half rate (speed)
            t, blobs = t[::2], blobs[::2]
        xy, st = track_points(t, blobs, cam=cam)
        k = 0 if slot == "A" else 1
        X[:, k * NF:(k + 1) * NF] = slot_feats(np.asarray(t), xy, st, cam, grid)
    return grid, X


def event_labels(grid, events, live=None):
    """events [(t, kind 0 hit / 1 bounce / 2 net, side, x, y)] -> ev (T,) int, bxy (T, 2)."""
    ev = np.zeros(len(grid), np.int64)
    bxy = np.full((len(grid), 2), np.nan, np.float32)
    for e in events:
        b = int(round((e[0] - grid[0]) * HZ))
        if not 0 <= b < len(grid):
            continue
        if e[1] == 0:
            ev[b] = 1 if e[2] < 0 else 2
        elif e[1] == 1:
            ev[b] = 3
            bxy[b] = (e[3], e[4])
        else:
            ev[b] = 4
    lv = np.zeros(len(grid), np.float32)
    if live is not None:
        lv[(grid >= live[0]) & (grid <= live[1])] = 1.0
    return ev, bxy, lv
