"""Image-space ball track building from per-frame candidates (2026-11-22 night): static-blob removal, seeded
constant-acceleration tracks with gap bridging, greedy selection of the best tracks, gap interpolation.

Used to make pseudo-labels (training) and draft test labels (checked by eye), and as the 2D front end of ball3d.py.

    tracks(t, blobs) -> list of dict(f=frame idx array, xy=(n,2) px, src=1 detected / 0 interpolated)
"""
import numpy as np


def candidates(blobs, min_peak=0.0):
    """-> list per frame of (m, 3) arrays x, y, peak."""
    out = []
    for b in blobs:
        ok = np.isfinite(b[:, 0]) & (np.nan_to_num(b[:, 3]) >= min_peak)
        out.append(b[ok][:, [0, 1, 3]])
    return out


def drop_static(C, win=15, rad=3.0, frac=0.5):
    """Remove candidates that sit (within rad px) at the same spot in >= frac of the frames +-win around them."""
    n = len(C)
    out = []
    for i in range(n):
        if not len(C[i]):
            out.append(C[i]); continue
        lo, hi = max(0, i - win), min(n, i + win + 1)
        keep = []
        for c in C[i]:
            hits, tot = 0, 0
            for j in range(lo, hi):
                if j == i:
                    continue
                tot += 1
                if len(C[j]) and np.min(np.hypot(C[j][:, 0] - c[0], C[j][:, 1] - c[1])) < rad:
                    hits += 1
            keep.append(hits < frac * tot)
        out.append(C[i][np.array(keep, bool)])
    return out


def _predict(F, X, f, deg_max=2, last=8):
    F, X = np.asarray(F[-last:], float), np.asarray(X[-last:], float)
    if len(F) == 1:
        return X[-1]
    deg = 1 if len(F) < 5 else deg_max
    deg = min(deg, len(F) - 1)
    return np.array([np.polyval(np.polyfit(F, X[:, d], deg), f) for d in range(2)])


def _grow(C, used, F, X, step, n, max_gap):
    """Extend a track forwards (step=+1) or backwards (-1)."""
    gap = 0
    f = F[-1]
    while gap <= max_gap:
        f += step
        if f < 0 or f >= n:
            break
        p = _predict(F, X, f)
        v = np.hypot(*(np.asarray(X[-1]) - np.asarray(X[-2]))) / max(1, abs(F[-1] - F[-2])) if len(F) > 1 else 10
        r = 5.0 + 2.5 * (gap + 1) + 0.25 * v
        best, bd = None, r
        for j, c in enumerate(C[f]):
            if (f, j) in used:
                continue
            d = np.hypot(c[0] - p[0], c[1] - p[1])
            if d < bd:
                best, bd = j, d
        if best is None:
            gap += 1; continue
        F.append(f); X.append(C[f][best][:2].tolist()); gap = 0
    return F, X


def tracks(t, blobs, min_len=6, max_gap=6, min_speed=0.7, static=True, min_peak=0.0):
    C = candidates(blobs, min_peak)
    if static:
        C = drop_static(C)
    n = len(C)
    used = set()
    out = []
    while True:
        best = None
        for i in range(n):
            for a, ca in enumerate(C[i]):
                if (i, a) in used:
                    continue
                for j in range(i + 1, min(n, i + 3)):
                    for b, cb in enumerate(C[j]):
                        if (j, b) in used:
                            continue
                        v1 = (cb[:2] - ca[:2]) / (j - i)
                        sp = np.hypot(*v1)
                        if sp < min_speed or sp > 80:
                            continue
                        for k in range(j + 1, min(n, j + 3)):
                            for c, cc in enumerate(C[k]):
                                if (k, c) in used:
                                    continue
                                v2 = (cc[:2] - cb[:2]) / (k - j)
                                if np.hypot(*(v2 - v1)) > max(4.0, 0.35 * sp):
                                    continue
                                F, X = _grow(C, used, [i, j, k], [ca[:2].tolist(), cb[:2].tolist(), cc[:2].tolist()],
                                             +1, n, max_gap)
                                Fb, Xb = _grow(C, used, list(F[:3][::-1]), list(X[:3][::-1]), -1, n, max_gap)
                                FF = Fb[::-1][:-3] + F; XX = Xb[::-1][:-3] + X
                                if best is None or len(FF) > len(best[0]):
                                    best = (FF, XX)
                                break
                        if best and len(best[0]) > 40:
                            break
            # greedy: take the first long-enough seed region's best and restart (keeps runtime bounded)
            if best and len(best[0]) >= min_len:
                break
        if best is None or len(best[0]) < min_len:
            break
        FF, XX = best
        for f, x in zip(FF, XX):
            for j, c in enumerate(C[f]):
                if abs(c[0] - x[0]) < 1e-6 and abs(c[1] - x[1]) < 1e-6:
                    used.add((f, j))
        out.append({"f": np.array(FF), "xy": np.array(XX, float)})
    out.sort(key=lambda d: d["f"][0])
    return out


def interpolate(tr, max_gap=5, ctx=4):
    """Fill internal gaps <= max_gap frames with a quadratic through ctx points either side. src: 1 det, 0 interp."""
    f, xy = tr["f"], tr["xy"]
    F, X, S = [f[0]], [xy[0]], [1]
    for k in range(1, len(f)):
        g = f[k] - f[k - 1]
        if 1 < g <= max_gap + 1:
            lo, hi = max(0, k - ctx), min(len(f), k + ctx)
            ff, xx = f[lo:hi], xy[lo:hi]
            deg = min(2, len(ff) - 1)
            for m in range(f[k - 1] + 1, f[k]):
                F.append(m); X.append([np.polyval(np.polyfit(ff, xx[:, d], deg), m) for d in range(2)]); S.append(0)
        F.append(f[k]); X.append(xy[k]); S.append(1)
    return {"f": np.array(F), "xy": np.array(X, float), "src": np.array(S)}


def dense(t, trs, n):
    """Per-frame position array (n, 2) NaN where no track; tracks interpolated."""
    P = np.full((n, 2), np.nan); S = np.full(n, -1)
    for tr in trs:
        it = interpolate(tr)
        P[it["f"]] = it["xy"]; S[it["f"]] = it["src"]
    return P, S
