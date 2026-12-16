"""Our own court-line detector: classical computer vision, no third-party weights.

Used by court.py (--method classic, the default). Steps:
1. line_mask(frames): per frame, a white top-hat on the min(B,G,R) channel (painted lines are bright in all three
   channels; blue/green court, yellow canopies and skin are not) gated by a court-surface colour mask (lines lie on
   or at the edge of the dominant saturated court/apron colours), then the per-pixel MEDIAN over the frames, so
   players, balls and shadows that move between frames drop out.
2. candidate_lines(mask): probabilistic Hough segments, merged into infinite lines, split into "across" lines
   (|angle| < 12 deg: baselines, service lines) and "along" lines (the rest: sidelines, centre line).
3. search: every pair of across lines x every pair of along lines x every ordered assignment to the court model
   (4 across lines, 5 along lines) gives 4 intersections -> a homography. Each is scored by projecting the whole
   court model and summing, per image pixel of projected line, exp(-(d/3)^2) - 0.35, d = distance to the nearest
   mask pixel (lines that land on paint score, lines that land on bare court cost). Vectorised in batches.
4. refine: robust least squares of mask pixels to their nearest projected model line (shrinking radius), fitting
   the homography plus one lens-distortion number k1 (division model; the 2019 fence GoPro bends lines).
   The search runs for a few starting k1 values and the best final score wins.
Court metres as court.py: x across (doubles sidelines +-5.485), y along (near baseline -11.885, far +11.885).
The net is NOT painted on the ground, so the net line (y = 0) comes from the homography (the ground under the
net). It agrees with RallyClip's net line within 4 px on our 4 matches.
"""
import itertools

import cv2
import numpy as np
from scipy.optimize import least_squares

FW, FH = 1920, 1080
HW, HL = 10.97 / 2, 23.77 / 2
SW, SL = 8.23 / 2, 6.40
ACROSS_Y = np.array([HL, SL, -SL, -HL])                 # far baseline, far service, near service, near baseline
ALONG_X = np.array([-HW, -SW, 0.0, SW, HW])             # doubles L, singles L, centre, singles R, doubles R
# model segments (court metres) with a name, used for scoring, refinement and per-line evaluation
MODEL = [
    ("far_baseline", (-HW, HL), (HW, HL)), ("near_baseline", (-HW, -HL), (HW, -HL)),
    ("far_service", (-SW, SL), (SW, SL)), ("near_service", (-SW, -SL), (SW, -SL)),
    ("doubles_left", (-HW, -HL), (-HW, HL)), ("doubles_right", (HW, -HL), (HW, HL)),
    ("singles_left", (-SW, -HL), (-SW, HL)), ("singles_right", (SW, -HL), (SW, HL)),
    ("centre", (0, -SL), (0, SL)),
]


def _court_samples(step=0.1):
    pts, seg = [], []
    for k, (_, a, b) in enumerate(MODEL):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        pts.append(np.array(a) * (1 - t) + np.array(b) * t); seg += [k] * n
    p = np.concatenate(pts)
    return np.c_[p, np.ones(len(p))], np.array(seg)


SAMPLES, SAMPLE_SEG = _court_samples()


# ---------------------------------------------------------------- 1. line mask
def line_response(img, k=None):
    h, w = img.shape[:2]
    k = k or max(9, int(round(21 * h / FH)) | 1)
    m = img.min(axis=2)
    th = cv2.morphologyEx(m, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    # also require the pixel to be whitish: min channel not far below the max channel
    mx = img.max(axis=2).astype(np.int16)
    whitish = (mx - m.astype(np.int16)) < np.maximum(30, 0.55 * mx)
    return np.where(whitish, th, 0).astype(np.uint8)


def surface_mask(img):
    """Court/apron surface: pixels whose hue is one of the dominant saturated hues of the lower part of the frame
    (blue/green/red court paint), closed and dilated so painted lines inside it or at its edge are covered."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hgt = img.shape[0]
    low = hsv[hgt // 3:]
    ok = (low[..., 1] > 35) & (low[..., 2] > 25)
    hist = np.bincount(low[..., 0][ok].ravel(), minlength=180).astype(float)
    hist = np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(5) / 5, "same")[5:-5]
    tot = hist.sum() or 1
    sel = np.zeros(180, bool)
    for _ in range(3):                              # up to 3 dominant hues
        h = int(hist.argmax())
        if hist[max(0, h - 8):h + 9].sum() < 0.12 * tot:
            break
        idx = (np.arange(h - 10, h + 11)) % 180
        sel[idx] = True; hist[idx] = 0
    surf = (sel[hsv[..., 0]] & (hsv[..., 1] > 30) & (hsv[..., 2] > 20)).astype(np.uint8)
    k = max(15, int(31 * hgt / FH)) | 1
    surf = cv2.morphologyEx(surf, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(surf, 4)        # keep big regions only
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] > 0.01 * surf.size
    surf = keep[lab].astype(np.uint8)
    return cv2.dilate(surf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))   # lines at the court's edge


def surface_mask_lab(img):
    """Like surface_mask, but the dominant (a, b) chroma bins in Lab, any lightness: also takes grey / low-saturation
    courts (concrete, faded paint, dusk) that the hue mask leaves out (tk50: only the green apron was gated in)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hgt = img.shape[0]
    q = (lab[..., 1] // 6).astype(np.int32) * 64 + (lab[..., 2] // 6).astype(np.int32)
    low = q[hgt // 3:]
    hist = np.bincount(low.ravel(), minlength=64 * 64).astype(float)
    tot = hist.sum() or 1
    sel = np.zeros(64 * 64, bool)
    h2 = hist.reshape(64, 64)
    sm = cv2.blur(h2, (3, 3)) * 9
    for _ in range(3):
        i = int(sm.argmax())
        if sm.flat[i] < 0.12 * tot:
            break
        a, b = divmod(i, 64)
        blk = np.zeros((64, 64), bool); blk[max(0, a - 2):a + 3, max(0, b - 2):b + 3] = True
        sel |= blk.ravel(); sm[blk] = 0
    surf = (sel[q] & (lab[..., 0] > 25)).astype(np.uint8)
    k = max(15, int(31 * hgt / FH)) | 1
    surf = cv2.morphologyEx(surf, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labs, st, _ = cv2.connectedComponentsWithStats(surf, 4)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] > 0.01 * surf.size
    surf = keep[labs].astype(np.uint8)
    return cv2.dilate(surf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _surface(f, kind):
    if kind == "hue":
        return surface_mask(f)
    if kind == "lab":
        return surface_mask_lab(f)
    if kind == "none":                     # no court-colour gate: every whitish ridge (glare, odd colours, low views)
        return np.ones(f.shape[:2], np.uint8)
    return np.maximum(surface_mask(f), surface_mask_lab(f))


def line_mask(frames, surface="hue"):
    """frames: list of BGR images (any size; resized to 1920x1080). Returns (mask uint8 0/1, median response).
    surface: hue (default, as before) | lab | union | none: which court-surface gate to use."""
    fr = [cv2.resize(f, (FW, FH), interpolation=cv2.INTER_AREA) for f in frames]
    resp = [line_response(f) for f in fr]
    med = np.median(np.stack(resp), axis=0).astype(np.uint8) if len(resp) > 1 else resp[0]
    surf = (np.median(np.stack([_surface(f, surface) for f in fr]), axis=0) >= 0.5 if len(fr) > 1
            else _surface(fr[0], surface))
    med = np.where(surf, med, 0).astype(np.uint8)
    hi = np.percentile(med[med > 0], 99.5) if (med > 0).any() else 0
    thr = min(30.0, max(10.0, 0.25 * hi))
    mask = (med >= thr).astype(np.uint8)
    # drop tiny blobs (static lights, text specks)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, bool); keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= 25
    return keep[lab].astype(np.uint8), med


# ---------------------------------------------------------------- 2. candidate lines
def _line_from_pts(x, y, w=None):
    w = np.ones_like(x) if w is None else w
    ws = w.sum(); cx = (w * x).sum() / ws; cy = (w * y).sum() / ws
    dx, dy = x - cx, y - cy
    cov = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]])
    a, b = np.linalg.eigh(cov)[1][:, 0]
    return np.array([a, b, -(a * cx + b * cy)])


def candidate_lines(mask, max_across=10, max_along=16, across_deg=12):
    segs = cv2.HoughLinesP(mask * 255, 1, np.pi / 720, threshold=60, minLineLength=60, maxLineGap=12)
    if segs is None:
        return [], []
    segs = np.asarray(segs).reshape(-1, 4).astype(np.float64)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    clusters = []   # [angle, line(3), total length, segments, midpoint]
    for i in np.argsort(-L):
        x1, y1, x2, y2 = segs[i]
        a = _line_from_pts(np.array([x1, x2]), np.array([y1, y2]))
        mid = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1])
        for c in clusters:
            da = abs(((ang[i] - c[0]) + 90) % 180 - 90)
            if da < 2.0 and abs(c[1] @ mid) < 8 and abs(a @ np.r_[c[4], 1]) < 8:
                c[2] += L[i]; c[3].append(segs[i]); break
        else:
            clusters.append([ang[i], a, L[i], [segs[i]], mid[:2]])
    lines = []
    for c in clusters:
        s = np.array(c[3])
        sl = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
        lines.append((c[2], _line_from_pts(np.r_[s[:, 0], s[:, 2]], np.r_[s[:, 1], s[:, 3]], np.r_[sl, sl]), c[0]))
    across = [l for l in lines if min(l[2], 180 - l[2]) < across_deg]
    along = [l for l in lines if min(l[2], 180 - l[2]) >= across_deg]
    across.sort(key=lambda l: -l[0]); along.sort(key=lambda l: -l[0])
    return [l[1] for l in across[:max_across]], [l[1] for l in along[:max_along]]


# ---------------------------------------------------------------- lens distortion (one-parameter division model)
# Some cameras (the 2019 fence GoPro) bend straight lines. undistorted u = C + (d - C) / (1 + k1 |(d - C)/R|^2),
# d = image pixel, C = frame centre, R = half diagonal (1080p-equivalent px). k1 < 0 = barrel. k1 = 0: none.
C0 = np.array([FW / 2, FH / 2]); R0 = float(np.hypot(FW, FH) / 2)


def undistort(p, k):
    p = np.asarray(p, np.float64)
    if k == 0:
        return p
    q = (p - C0) / R0
    return C0 + R0 * q / (1 + k * (q ** 2).sum(-1, keepdims=True))


def distort(p, k):
    p = np.asarray(p, np.float64)
    if k == 0:
        return p
    q = (p - C0) / R0
    ru = np.maximum(np.sqrt((q ** 2).sum(-1, keepdims=True)), 1e-9)
    disc = np.maximum(1 - 4 * k * ru ** 2, 0)
    rd = (1 - np.sqrt(disc)) / (2 * k * ru)
    return C0 + R0 * q * (rd / ru)


PAD = (int(0.25 * FW), int(0.25 * FH))


def undistort_mask(mask, k):
    """Mask resampled into undistorted coordinates on a padded canvas (canvas px = undistorted px + PAD)."""
    cw, ch = FW + 2 * PAD[0], FH + 2 * PAD[1]
    gx, gy = np.meshgrid(np.arange(cw, dtype=np.float32) - PAD[0], np.arange(ch, dtype=np.float32) - PAD[1])
    src = distort(np.stack([gx, gy], -1), k).astype(np.float32)
    return cv2.remap(mask, src[..., 0], src[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ---------------------------------------------------------------- 3. scoring + search
def _project(Hs, P):
    q = np.einsum("bij,sj->bsi", Hs, P)
    return q[..., :2] / q[..., 2:3], q[..., 2]


def score_batch(Hs, dist, k=0.0, sigma=3.0, penalty=0.35, samples=None):
    """Hs: (B,3,3) court -> undistorted px. dist: distance transform of the (distorted) line mask, (FH, FW).
    Sum over image pixels of projected court line of exp(-(d/sigma)^2) - penalty."""
    P, seg = samples if samples is not None else (SAMPLES, SAMPLE_SEG)
    xy, w = _project(Hs, P)
    xy = distort(xy, k)
    d = np.zeros(xy.shape[:2])
    same = seg[1:] == seg[:-1]
    step = np.hypot(*(xy[:, 1:] - xy[:, :-1]).transpose(2, 0, 1))
    d[:, 1:] = np.where(same, step, 0)
    d = np.minimum(np.nan_to_num(d), 30)
    ok = (w > 0) & (xy[..., 0] >= 0) & (xy[..., 0] < FW - 1) & (xy[..., 1] >= 0) & (xy[..., 1] < FH - 1)
    xi = np.clip(np.nan_to_num(xy[..., 0]), 0, FW - 1).astype(np.int32)
    yi = np.clip(np.nan_to_num(xy[..., 1]), 0, FH - 1).astype(np.int32)
    r = np.exp(-(dist[yi, xi] / sigma) ** 2) - penalty
    return np.where(ok, r * d, 0).sum(1)


COARSE = _court_samples(0.15)


def _intersect(l1, l2):
    q = np.cross(l1, l2)
    return q[:2] / q[2] if abs(q[2]) > 1e-9 else None


def _valid(Hm):
    c = np.array([[-HW, -HL, 1], [HW, -HL, 1], [HW, HL, 1], [-HW, HL, 1]]) @ Hm.T
    if (c[:, 2] <= 0).any():
        return False
    p = c[:, :2] / c[:, 2:]
    nl, nr, fr, fl = p
    if not (fl[1] < nl[1] and fr[1] < nr[1] and nl[0] < nr[0] and fl[0] < fr[0]):
        return False
    if (fr[0] - fl[0]) < 80 or (nr[0] - nl[0]) < (fr[0] - fl[0]) * 0.95:   # far end narrower (camera at near end)
        return False
    if not cv2.isContourConvex(p.astype(np.float32).reshape(-1, 1, 2)):
        return False
    # no collapsed solutions: the 4 across lines (at x = 0) and the 5 along lines (at the near service line)
    # must be distinct in the image, in the right order
    q = np.c_[np.zeros(4), ACROSS_Y, np.ones(4)] @ Hm.T
    if (q[:, 2] <= 0).any() or not (np.diff(q[:, 1] / q[:, 2]) > 6).all():
        return False
    q = np.c_[ALONG_X, np.full(5, -SL), np.ones(5)] @ Hm.T
    if (q[:, 2] <= 0).any() or not (np.diff(q[:, 0] / q[:, 2]) > 15).all():
        return False
    return True


def _xbottom(l):
    return -(l[1] * FH + l[2]) / l[0] if abs(l[0]) > 1e-9 else 1e9


def search(across, along, dist, k=0.0, top=4):
    """Every pair of across x pair of along lines x ordered model assignment -> homography; best `top` distinct."""
    Hs = []
    for (i, j) in itertools.combinations(range(len(across)), 2):
        for (a1, a2) in itertools.combinations(range(len(along)), 2):
            P = [[_intersect(across[a], along[b]) for b in (a1, a2)] for a in (i, j)]
            if any(p is None for row in P for p in row):
                continue
            P = np.array(P)            # [across idx][along idx] -> image point
            yi = np.argsort([P[0].mean(0)[1], P[1].mean(0)[1]])         # top (farther) first
            xo = np.argsort([_xbottom(along[a1]), _xbottom(along[a2])])  # left first, at the bottom of the frame
            img = P[yi][:, xo]
            if np.abs(img).max() > 1e5:
                continue
            dst = np.array([img[0, 0], img[0, 1], img[1, 0], img[1, 1]], np.float32)
            for ya, yb in itertools.combinations(range(4), 2):        # ACROSS_Y index: far first
                for xa, xb in itertools.combinations(range(5), 2):    # ALONG_X: left first
                    src = np.array([[ALONG_X[xa], ACROSS_Y[ya]], [ALONG_X[xb], ACROSS_Y[ya]],
                                    [ALONG_X[xa], ACROSS_Y[yb]], [ALONG_X[xb], ACROSS_Y[yb]]], np.float32)
                    try:
                        Hm = cv2.getPerspectiveTransform(src, dst)
                    except cv2.error:
                        continue
                    if np.isfinite(Hm).all() and _valid(Hm):
                        Hs.append(Hm)
    if not Hs:
        return []
    Hs = np.array(Hs)
    sc = np.concatenate([score_batch(Hs[b:b + 2000], dist, k, samples=COARSE) for b in range(0, len(Hs), 2000)])
    order = np.argsort(-sc)
    out = []
    for o in order:
        if all(np.abs(_corners(Hs[o]) - _corners(h)).max() > 15 for h, _ in out):
            out.append((Hs[o], sc[o]))
        if len(out) >= top:
            break
    return out


def _corners(Hm):
    c = np.array([[-SW, -SL, 1], [SW, -SL, 1], [SW, SL, 1], [-SW, SL, 1]]) @ Hm.T
    return c[:, :2] / c[:, 2:]


# ---------------------------------------------------------------- 4. refinement
def _model_lines():
    return np.array([np.cross([a[0], a[1], 1.0], [b[0], b[1], 1.0]) for _, a, b in MODEL])


MODEL_LINES = _model_lines()


def refine(Hm, mask, k=0.0, radii=(16, 9, 5, 3), fit_k=True):
    """Robust least squares of line-mask pixels to their nearest model line, in undistorted coordinates.
    Fits the homography (8 numbers) and, if fit_k, the distortion k1. Returns (H, k1)."""
    ys, xs = np.nonzero(mask)
    if len(xs) > 60000:
        sel = np.random.default_rng(0).choice(len(xs), 60000, replace=False); xs, ys = xs[sel], ys[sel]
    Pd = np.c_[xs + 0.5, ys + 0.5]
    h = Hm.ravel()[:8] / Hm[2, 2]
    for r in radii:
        Hi = np.linalg.inv(np.r_[h, 1].reshape(3, 3))
        P = np.c_[undistort(Pd, k), np.ones(len(Pd))]
        li = MODEL_LINES @ Hi                                   # image line of each model line
        li = li / np.hypot(li[:, 0], li[:, 1])[:, None]
        D = np.abs(P @ li.T)                                    # (N, 9)
        cp = P @ Hi.T; cp = cp[:, :2] / cp[:, 2:]                # pixel -> court (ground)
        ext = np.zeros_like(D, bool)
        for j, (_, a, b) in enumerate(MODEL):
            lo = np.minimum(a, b) - 0.6; hi = np.maximum(a, b) + 0.6
            ext[:, j] = (cp[:, 0] >= lo[0]) & (cp[:, 0] <= hi[0]) & (cp[:, 1] >= lo[1]) & (cp[:, 1] <= hi[1])
        D = np.where(ext, D, np.inf)
        kk = D.argmin(1); dmin = D[np.arange(len(D)), kk]
        use = dmin < r
        if use.sum() < 50:
            break
        Pu, ku = Pd[use], kk[use]
        w = np.ones(len(ku))                 # each line's pixels together count ~ sqrt(n): thick near lines
        for j in np.unique(ku):              # would otherwise dominate
            s_ = ku == j
            w[s_] = 1.0 / np.sqrt(s_.sum())
        free_k = fit_k and len(np.unique(ku)) >= 5
        Lk = MODEL_LINES[ku]

        def res(v):
            Hi_ = np.linalg.inv(np.r_[v[:8], 1].reshape(3, 3))
            l = Lk @ Hi_
            l = l / np.hypot(l[:, 0], l[:, 1])[:, None]
            q = undistort(Pu, v[8]) if free_k else Pq
            return ((l[:, :2] * q).sum(1) + l[:, 2]) * w

        Pq = undistort(Pu, k)
        if free_k:
            v0 = np.r_[h, k]
            v = least_squares(res, v0, bounds=(np.r_[np.full(8, -np.inf), -0.6], np.r_[np.full(8, np.inf), 0.3]),
                              loss="soft_l1", f_scale=1.5 * np.median(w), x_scale="jac").x
            h, k = v[:8], float(v[8])
        else:
            v = least_squares(lambda hv: res(np.r_[hv, k]), h, loss="soft_l1", f_scale=1.5 * np.median(w),
                              x_scale="jac").x
            h = v
    return np.r_[h, 1].reshape(3, 3), k


# ---------------------------------------------------------------- driver
K_GRID = (0.0, -0.15, -0.3)


# the "wide" search (court chooser's last resort): more lines, steeper across lines (oblique views), more hypotheses
WIDE = {"max_across": 14, "max_along": 18, "across_deg": 22, "top": 12}


def fit(frames, debug=None, k_grid=K_GRID, cands=None, surface="hue", wide=False):
    """frames: BGR images of one fixed camera. Returns (H court -> undistorted px, k1, score, line mask).
    cands: a list that receives every refined hypothesis as (H, k1, score) (court_verify chooser)."""
    mask, med = line_mask(frames, surface)
    dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3)
    best = (None, 0.0, -np.inf)
    tried = []
    for k0 in k_grid:
        mu = undistort_mask(mask, k0)
        across, along = candidate_lines(mu, *((WIDE["max_across"], WIDE["max_along"], WIDE["across_deg"]) if wide else ()))
        sh = lambda l: np.array([l[0], l[1], l[2] + l[0] * PAD[0] + l[1] * PAD[1]])   # canvas -> undistorted px
        across = [sh(l) for l in across]; along = [sh(l) for l in along]
        for Hm, s0 in search(across, along, dist, k0, top=WIDE["top"] if wide else 4):
            Hr, kr = refine(Hm, mask, k0)
            if not _valid(Hr):
                Hr, kr = Hm, k0
            s = score_batch(Hr[None], dist, kr, sigma=2.0)[0]
            tried.append((k0, round(float(s0)), round(float(s)), round(kr, 3)))
            if cands is not None:
                cands.append((Hr / Hr[2, 2], float(kr), float(s)))
            if s > best[2]:
                best = (Hr, kr, s)
    if best[0] is None:
        raise RuntimeError("court not found (no valid court hypothesis)")
    if debug is not None:
        debug.update(mask=mask, med=med, tried=tried, score=best[2])
    Hb, kb, sb = best
    return Hb / Hb[2, 2], float(kb), float(sb), mask
