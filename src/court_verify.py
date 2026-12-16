"""Court fit verification: is a fitted court (court.json dict: H court metres -> undistorted 1080p px, k1) really ON
the painted lines of OUR tennis court?

    verify(court_dict, frames) -> {"ok": bool, "score": float, "reasons": [...], "lines": {...}, "camera": {...}}

Evidence = the multi-frame line mask of court_classic.line_mask (white top-hat, court-colour gated, per-pixel median
over the frames, so players that hide a line in one frame do not matter). Checks:
1. Paint support of EVERY model line of a full doubles court (both baselines, service lines, singles + doubles
   sidelines, centre service line, both centre marks): the share of the line's in-frame projected length that lies
   within TOL px of paint. Only in-frame lengths count (the user crops the near corners on purpose), and a line with less
   than MIN_LEN px in frame is not judged. Wrong dimensions (pickleball, 10-and-under / junior courts: the model's
   ratios put some lines on bare court), a shifted half court or a collapsed fit all leave lines on bare court.
2. Enough of the court judged: at least 6 lines, >= 2 across and >= 3 along, both service lines among them.
3. Camera plausibility from the homography (square pixels, principal point at the frame centre): a real camera
   1-25 m up, behind/around the near baseline, within NEIGH_X m of the court's centre line across. A fit to a
   NEIGHBOURING court puts our camera 13+ m to the side; a degenerate H gives no valid focal length.
4. Order / non-collapse of the projected lines (court_classic._valid on the undistorted homography).
Thresholds were set on the venue test set (docs/history.md, 2026-11-28 court verification).
"""
import os

import cv2
import numpy as np

import court_classic as cc

FW, FH = 1920, 1080
HW, HL = 10.97 / 2, 23.77 / 2
SW, SL = 8.23 / 2, 6.40
CM = 0.10                                  # centre mark length (m) inside the baseline
LINES = [(n, a, b) for n, a, b in cc.MODEL] + [
    ("near_centre_mark", (0, -HL), (0, -HL + CM)), ("far_centre_mark", (0, HL), (0, HL - CM))]
ACROSS = {"far_baseline", "near_baseline", "far_service", "near_service"}
VERSION = 2           # bump when the check changes, so old "not verified" fits are judged again (court.reverify)
                      # 2: a lit net mesh seen from a raised camera is not stray paint (2026-12-05)
TOL = 3.0             # px from paint
MIN_LEN = 40.0        # px in frame for a line to be judged (centre marks: 6 px, judged separately, not required)
MIN_LINE = 0.6        # every judged line at least this share on paint
MIN_LINE_FAR = 0.4    # far baseline / far service line: seen through the net mesh from a low camera
MIN_MEAN = 0.85       # length-weighted mean over the judged lines
NEIGH_X = 10.0        # camera within this many metres of the centre line (a corner camera: 9 m; neighbouring court: 13+ m)


def evidence(frames):
    """(mask, distance-to-paint) from BGR frames of one camera stretch."""
    mask, med = cc.line_mask(frames, "union")     # hue or Lab court gate: grey / faded courts too
    fr = [cv2.resize(f, (FW, FH), interpolation=cv2.INTER_AREA) for f in frames]
    raw = np.median(np.stack([cc.line_response(f) for f in fr]), axis=0).astype(np.float32)   # ungated: the net tape
    return (mask, cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3), med.astype(np.float32), raw)


def _proj(H, k1, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    p = q[:, :2] / q[:, 2:3]
    return cc.distort(p, k1) if k1 else p, q[:, 2]


def camera(H):
    """Camera from the homography (K = diag(f, f, 1) at the frame centre): focal length (px, 1080p) and position in
    court metres (x across, y along, z up). None when no real camera explains H."""
    T = np.array([[1, 0, -FW / 2], [0, 1, -FH / 2], [0, 0, 1.0]])
    Hc = T @ H
    a1, b1, c1 = Hc[:, 0]; a2, b2, c2 = Hc[:, 1]
    den = c1 * c1 - c2 * c2
    f2 = []
    if abs(den) > 1e-12:
        f2.append((a2 * a2 + b2 * b2 - a1 * a1 - b1 * b1) / den)
    if abs(c1 * c2) > 1e-12:
        f2.append(-(a1 * a2 + b1 * b2) / (c1 * c2))
    f2 = [v for v in f2 if v > 0]
    if not f2:
        return None
    # the better-conditioned estimate: the one with the larger denominator
    f = float(np.sqrt(f2[0] if abs(den) >= abs(c1 * c2) or len(f2) == 1 else f2[-1]))
    K = np.diag([f, f, 1.0])
    M = np.linalg.inv(K) @ Hc
    s = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if M[2, 2] * s < 0:               # court in front of the camera
        s = -s
    r1, r2, t = M[:, 0] * s, M[:, 1] * s, M[:, 2] * s
    r3 = np.cross(r1, r2)
    R = np.c_[r1, r2, r3]
    u, _, vt = np.linalg.svd(R); R = u @ vt
    C = -R.T @ t
    skew = abs(float(np.dot(r1, r2)) / (np.linalg.norm(r1) * np.linalg.norm(r2)))
    ratio = float(np.linalg.norm(r1) / np.linalg.norm(r2))
    if C[2] < 0:                      # mirror solution: the camera is above the ground
        C = C * np.array([1, 1, -1])
    return {"f": round(f, 1), "x": round(float(C[0]), 2), "y": round(float(C[1]), 2), "z": round(float(C[2]), 2),
            "skew": round(skew, 3), "ratio": round(ratio, 3)}


def projection(H):
    """3x4 camera matrix (1080p px, court metres, z up) from the homography, or None."""
    T = np.array([[1, 0, -FW / 2], [0, 1, -FH / 2], [0, 0, 1.0]])
    cam = camera(H)
    if cam is None:
        return None
    f = cam["f"]
    M = np.linalg.inv(np.diag([f, f, 1.0])) @ T @ H
    s = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if M[2, 2] * s < 0:
        s = -s
    r1, r2, t = M[:, 0] * s, M[:, 1] * s, M[:, 2] * s
    r3 = np.cross(r1, r2); r3 /= np.linalg.norm(r3)
    C = -np.linalg.lstsq(np.c_[r1, r2, r3], t, rcond=None)[0]
    if C[2] < 0:
        r3 = -r3
    return np.linalg.inv(T) @ np.diag([f, f, 1.0]) @ np.c_[r1, r2, r3, t]


NET_POST, NET_H_POST, NET_H_MID = HW + 0.914, 1.07, 0.914


def net_check(H, k1, raw):
    """The net's white tape where this court + camera says it is: share of the tape's in-frame length (between the
    doubles sidelines) with a bright ridge within NET_TOL px. A fit that put the far baseline on the net tape, or any
    wrong scale / camera, predicts the tape somewhere else. -> (share or None when < MIN_LEN px in frame)."""
    P = projection(H)
    if P is None or raw is None:
        return None
    x = np.linspace(-HW, HW, 300)
    h = NET_H_MID + (NET_H_POST - NET_H_MID) * np.abs(x) / NET_POST - 0.03      # tape centre ~3 cm below the top
    q = np.c_[x, np.zeros_like(x), h, np.ones_like(x)] @ P.T
    if (q[:, 2] <= 0).any():
        return None
    p = q[:, :2] / q[:, 2:3]
    if k1:
        p = cc.distort(p, k1)
    ok = np.isfinite(p).all(1) & (p[:, 0] >= 10) & (p[:, 0] < FW - 10) & (p[:, 1] >= 10) & (p[:, 1] < FH - 10)
    if ok.sum() < 20 or np.hypot(*(p[ok][-1] - p[ok][0])) < MIN_LEN:
        return None
    off = np.arange(-NET_TOL - 4, NET_TOL + 4.01, 0.5)
    pts = p[ok]
    v = cv2.remap(raw, pts[:, 0:1].repeat(len(off), 1).astype(np.float32),
                  (pts[:, 1:2] + off[None, :]).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inner = np.abs(off) <= NET_TOL
    pk = v[:, inner].max(1)
    bg = np.median(v, 1)
    return round(float(((pk >= bg + RIDGE_ABS) & (pk >= 2 * bg + 1)).mean()), 3)


NET_TOL = 6.0
# the net check is a ranking bonus only: correct fits 0.22-0.99 on the test set (shadows, dark tape), wrong ones 0.3-0.99
MAX_SKEW = 0.05       # court x / y axes through the camera must be perpendicular (square pixels)
F_MIN, F_MAX = 650, 3200   # 1080p focal length: phone ultrawide ~700, GoPro ~1000-1300, phone 2x ~2800


def _ridge(med, p, nrm):
    """Faint lines (far court through the net, night): a local ridge of the median white top-hat across the line.
    hit = the peak within TOL px is >= RIDGE_ABS above the median of both flanks (4..R px) and >= 2x them.
    Also returns the peak's signed offset (px) along the normal."""
    off = np.arange(-RIDGE_R, RIDGE_R + 0.01, 0.5)
    q = p[:, None, :] + off[None, :, None] * nrm[None, None, :]
    v = cv2.remap(med, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inner = np.abs(off) <= TOL
    flank = np.abs(off) >= 4
    pk = v[:, inner].max(1)
    bg = np.median(v[:, flank], 1)
    # sub-pixel line centre: centroid of the response above the flanks within +-4 px (wide near lines have a flat top)
    win = np.abs(off) <= 4
    w = np.maximum(v[:, win] - bg[:, None], 0)
    o = (w * off[win]).sum(1) / np.maximum(w.sum(1), 1e-6)
    return (pk >= bg + RIDGE_ABS) & (pk >= 2 * bg), o


RIDGE_R, RIDGE_ABS = 8.0, 4.0
TIGHT = 1.5           # px: the line's sub-pixel centre this close to the projected line
MIN_TIGHT_NEAR = 0.2  # near baseline / service line (wide, sharp): a court shifted onto the net's foot fails
MIN_EXPLAINED = 0.65  # share of the white paint on our court on a model line (correct fits 0.69-1.0)
MIN_TIGHT = 0.5       # length share of the judged lines centred within TIGHT px (correct fits 0.64-1.0, test set)


def line_scores(H, k1, dist, med=None):
    out = {}
    for name, a, b in LINES:
        L = np.hypot(b[0] - a[0], b[1] - a[1])
        t = np.linspace(0, 1, max(20, int(L * 40)))[:, None]
        pts = np.array(a) * (1 - t) + np.array(b) * t
        p, w = _proj(H, k1, pts)
        ok = (w > 0) & np.isfinite(p).all(1) & (p[:, 0] >= 1) & (p[:, 0] < FW - 2) & (p[:, 1] >= 1) & (p[:, 1] < FH - 2)
        seg = np.r_[0, np.hypot(*np.diff(np.nan_to_num(p), axis=0).T)]
        seg = np.where(ok & np.r_[False, ok[:-1]], np.minimum(seg, 50), 0)
        length = float(seg.sum())
        if length < 3:
            out[name] = {"len": round(length, 1), "support": None}
            continue
        hit = np.zeros(len(p))
        pi = np.round(p[ok]).astype(int)
        h = dist[pi[:, 1], pi[:, 0]] <= TOL
        offs = None
        if med is not None:
            tg = np.gradient(p, axis=0)[ok]
            nrm = np.c_[-tg[:, 1], tg[:, 0]]
            nrm = nrm / np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)[:, None]
            r, o = _ridge(med, p[ok], np.median(nrm, 0) / max(np.hypot(*np.median(nrm, 0)), 1e-9))
            h = h | r
            offs = o[r]
            tight = np.zeros(len(p)); tight[ok] = r & (np.abs(o) <= TIGHT)
        hit[ok] = h
        out[name] = {"len": round(length, 1), "support": round(float((seg * hit).sum() / length), 3),
                     "tight": None if med is None else round(float((seg * tight).sum() / length), 3),
                     "offset": None if offs is None or len(offs) < 5 else round(float(np.median(offs)), 2)}
    return out


NET_OUT = os.environ.get("BWEH_COURT_NET_OUT", "1") == "1"   # 2026-12-05: the net is not court paint (0 = old rule)
NET_MESH = 0.4        # ... when the net's image area is mostly white (a lit net mesh seen from a raised camera;
                      # 0.15-0.33 on the test set's right and wrong fits, 0.55 on the top-of-fence view)


def net_region(H, k1, pad=6):
    """Image mask of the net (the vertical plane over the net line, ground to 1.07 m + 0.1, between the posts, + pad
    px). From a raised camera the lit net mesh lies over the far court in the image and looks like white paint; it
    must not count as paint that no court line explains (a top-of-fence view at a busy venue was flagged for it)."""
    m = np.zeros((FH, FW), np.uint8)
    P = projection(H)
    if P is None:
        return m
    x = np.linspace(-NET_POST, NET_POST, 40)
    top = np.c_[x, np.zeros_like(x), np.full_like(x, NET_H_POST + 0.1), np.ones_like(x)]
    bot = np.c_[x[::-1], np.zeros_like(x), np.zeros_like(x), np.ones_like(x)]
    q = np.r_[top, bot] @ P.T
    if (q[:, 2] <= 0).any():
        return m
    p = q[:, :2] / q[:, 2:3]
    if k1:
        p = cc.distort(p, k1)
    cv2.fillPoly(m, [np.clip(p, -5000, 7000).astype(np.int32)], 1)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))


def explained(H, k1, mask, net_out=False):
    """Share of the painted-line pixels on our court (inside the doubles court + 0.5 m, in frame) that lie within
    TOL px of a projected model line. A fit on the wrong lines (half-court shift, singles <-> doubles, a junior or
    pickleball layout in white) leaves real court lines unexplained. None when too little paint is in frame."""
    m = np.zeros((FH, FW), np.uint8)
    t = np.linspace(0, 1, 60)
    edge = np.r_[np.c_[-HW - .5 + (2 * HW + 1) * t, np.full(60, -HL - .5)], np.c_[np.full(60, HW + .5), -HL - .5 + (2 * HL + 1) * t],
                 np.c_[HW + .5 - (2 * HW + 1) * t, np.full(60, HL + .5)], np.c_[np.full(60, -HW - .5), HL + .5 - (2 * HL + 1) * t]]
    q = np.c_[edge, np.ones(len(edge))] @ H.T
    if (q[:, 2] <= 0).any():
        return None
    poly = q[:, :2] / q[:, 2:3]
    if k1:
        poly = cc.distort(poly, k1)
    cv2.fillPoly(m, [np.clip(poly, -5000, 7000).astype(np.int32)], 1)
    lines = np.zeros((FH, FW), np.uint8)
    for _, a, b in LINES:
        tt = np.linspace(0, 1, 300)[:, None]
        p, w = _proj(H, k1, np.array(a) * (1 - tt) + np.array(b) * tt)
        if (w > 0).all():
            cv2.polylines(lines, [np.clip(p, -5000, 7000).astype(np.int32)], False, 1, 1)
    near = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(TOL) + 5, 2 * int(TOL) + 5)))
    paint = (mask > 0) & (m > 0)
    if net_out:
        paint &= net_region(H, k1) == 0
    n = int(paint.sum())
    if n < 500:
        return None
    return round(float((paint & (near > 0)).sum() / n), 3)


def verify(d, frames=None, ev=None):
    """d: court.json dict. frames: BGR frames of the stretch (or ev = evidence(frames), to share it)."""
    if ev is None:
        ev = evidence(frames)
    dist, med = ev[1], (ev[2] if len(ev) > 2 else None)
    H = np.array(d["H"], np.float64); H = H / H[2, 2]
    k1 = float(d.get("k1") or 0.0)
    reasons = []
    ls = line_scores(H, k1, dist, med)
    judged = {n: v for n, v in ls.items() if v["support"] is not None and v["len"] >= MIN_LEN}
    if len(judged) < 6:
        reasons.append(f"only {len(judged)} court lines in frame")
    if sum(n in ACROSS for n in judged) < 2 or sum(n not in ACROSS for n in judged) < 3:
        reasons.append("too few across / along lines in frame")
    for n in ("far_service", "near_service"):
        if n not in judged:
            reasons.append(f"{n} not in frame")
    mean = (sum(v["support"] * v["len"] for v in judged.values()) / sum(v["len"] for v in judged.values())
            if judged else 0.0)
    low = sorted((v["support"], n) for n, v in judged.items()
                 if v["support"] < (MIN_LINE_FAR if n in ("far_baseline", "far_service") else MIN_LINE))
    if low:
        reasons.append("off the paint: " + ", ".join(f"{n} {s:.2f}" for s, n in low))
    if mean < MIN_MEAN:
        reasons.append(f"mean line support {mean:.2f} < {MIN_MEAN}")
    if not cc._valid(H):
        reasons.append("lines collapsed / out of order")
    net = net_check(H, k1, ev[3] if len(ev) > 3 else None)
    cam = camera(H)
    if cam is None:
        reasons.append("no real camera gives this view (degenerate fit)")
    else:
        if cam["skew"] > MAX_SKEW:
            reasons.append(f"not a real camera view (axes skewed {cam['skew']:.2f})")
        if not (F_MIN <= cam["f"] <= F_MAX):
            reasons.append(f"implausible focal length {cam['f']:.0f} px")
        if not (0.5 <= cam["z"] <= 25):
            reasons.append(f"implausible camera height {cam['z']:.1f} m")
        if abs(cam["x"]) > NEIGH_X:
            reasons.append(f"camera {cam['x']:+.1f} m to the side (a neighbouring court?)")
        if cam["y"] > -HL + 2:
            reasons.append(f"camera not behind the near end (y {cam['y']:.1f} m)")
    tl = [(v.get("tight"), v["len"]) for v in judged.values() if v.get("tight") is not None]
    tight = sum(a * b for a, b in tl) / sum(b for _, b in tl) if tl else mean
    offc = [n for n in ("near_baseline", "near_service") if n in judged and judged[n].get("tight") is not None
            and judged[n]["tight"] < MIN_TIGHT_NEAR]
    if offc:
        reasons.append("near lines not centred on their paint: " + ", ".join(offc))
    if tight < MIN_TIGHT:
        reasons.append(f"lines not centred on the paint ({tight:.2f} < {MIN_TIGHT})")
    expl = explained(H, k1, ev[0])
    expl_ok = expl
    if NET_OUT and expl is not None and expl < MIN_EXPLAINED:
        r = net_region(H, k1, pad=0) > 0
        if r.any() and float((ev[0][r] > 0).mean()) >= NET_MESH:
            expl_ok = explained(H, k1, ev[0], net_out=True)     # the net mesh seen from above is not paint
    if expl_ok is not None and expl_ok < MIN_EXPLAINED:
        reasons.append(f"court paint left unexplained ({expl:.2f} < {MIN_EXPLAINED}): other lines than our court's")
    # ranking among candidates: lines on paint (support), centred on it (tight), court paint explained by the
    # model, net tape where predicted
    score = ((0.4 * mean + 0.4 * tight + 0.2 * (expl if expl is not None else mean)) * min(1.0, len(judged) / 9)
             - 0.5 * len(low) / max(1, len(judged)) + 0.05 * (net if net is not None else 0.0))
    return {"ok": not reasons, "score": round(float(score), 4), "mean_support": round(float(mean), 3),
            "tight": round(float(tight), 3),
            "judged": len(judged), "net": net, "explained": expl, "reasons": reasons, "lines": ls, "camera": cam}


def refine_to_paint(d, ev, iters=3):
    """Sub-pixel refinement: every in-frame model line sample with a paint ridge moves to the ridge's centroid
    (court_verify._ridge), then H (8 numbers) + k1 are re-fitted by robust least squares of those points to the
    model lines. Returns a new court dict (method + "_sub"), or None if it did not converge."""
    from scipy.optimize import least_squares
    med = ev[2]
    H = np.array(d["H"], np.float64); H = H / H[2, 2]
    k1 = float(d.get("k1") or 0.0)
    for _ in range(iters):
        P, L = [], []
        for name, a, b in cc.MODEL:
            t = np.linspace(0, 1, 120)[:, None]
            pts = np.array(a) * (1 - t) + np.array(b) * t
            p, w = _proj(H, k1, pts)
            ok = (w > 0) & np.isfinite(p).all(1) & (p[:, 0] >= 10) & (p[:, 0] < FW - 10) & (p[:, 1] >= 10) & (p[:, 1] < FH - 10)
            if ok.sum() < 8:
                continue
            tg = np.gradient(p, axis=0)[ok]
            n = np.median(np.c_[-tg[:, 1], tg[:, 0]], 0); n = n / max(np.hypot(*n), 1e-9)
            r, o = _ridge(med, p[ok], n)
            keep = r & (np.abs(o) <= TOL)
            if keep.sum() < 5:
                continue
            P.append(p[ok][keep] + o[keep, None] * n[None, :])
            L += [np.cross([a[0], a[1], 1.0], [b[0], b[1], 1.0])] * int(keep.sum())
        if len(P) < 5:
            return None
        P = np.concatenate(P); L = np.array(L)

        def res(v):
            Hi = np.linalg.inv(np.r_[v[:8], 1].reshape(3, 3))
            l = L @ Hi
            l = l / np.hypot(l[:, 0], l[:, 1])[:, None]
            q = cc.undistort(P, v[8])
            return (l[:, :2] * q).sum(1) + l[:, 2]

        v0 = np.r_[H.ravel()[:8], k1]
        try:
            v = least_squares(res, v0, loss="soft_l1", f_scale=1.0, x_scale="jac",
                              bounds=(np.r_[np.full(8, -np.inf), -0.6], np.r_[np.full(8, np.inf), 0.3])).x
        except Exception:  # noqa: BLE001
            return None
        H = np.r_[v[:8], 1].reshape(3, 3); k1 = float(v[8])
    out = dict(d); out["H"] = H.tolist(); out["k1"] = k1; out["method"] = d.get("method", "?") + "_sub"
    return out
