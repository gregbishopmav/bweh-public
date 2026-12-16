"""3D ball trajectories from the user's court cameras (2026-11-22 night).

Camera model: court.py's homography H (court metres on the ground -> undistorted 1080p px, plus a radial k1) is
H ~ K [r1 r2 t] for a pinhole camera K = [[f,0,cx],[0,f,cy],[0,0,1]] with the principal point at the image centre.
f comes from the two rotation constraints (r1 . r2 = 0, |r1| = |r2|); r3 = r1 x r2. World: x across (m), y along
(main camera: near baseline -11.885, far +11.885), z up. Checked on the net (0.914 m centre, 1.07 m posts at x = +-6.40)
with `python ball3d.py calib MATCH [B]` -> work/ball/v3d/calib_<id>.jpg.

Shot model (per segment between hits/bounces): p(t) = p0 + v0 t + 0.5 g t^2 with a linear-in-speed drag correction
(k |v| v, k ~ 0.0015 1/m at rec speeds is negligible over 1 s at <= 25 m/s: ~3 % of the path; kept as an option).
Fitting = least squares of the reprojection error in px over the segment's 2D detections, one or two cameras.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import court as courtmod

ROOT = Path(__file__).resolve().parents[1]
G = np.array([0, 0, -9.81])
HW, HL = 10.97 / 2, 23.77 / 2
CX, CY = 960.0, 540.0


class Cam:
    """Pinhole camera from a court.Court (homography + k1). project(X (n,3)) -> (n,2) image px (distorted)."""

    def __init__(self, c, flip=False):
        self.c = c
        H = np.array(c.H, float)
        if flip:                     # camera B: world (main convention) -> its own court convention (x, y) -> (-x, -y)
            H = H @ np.diag([-1.0, -1.0, 1.0])
        self.k1 = c.k1
        h1, h2 = H[:, 0], H[:, 1]
        u1, v1, w1 = h1[0] - CX * h1[2], h1[1] - CY * h1[2], h1[2]
        u2, v2, w2 = h2[0] - CX * h2[2], h2[1] - CY * h2[2], h2[2]
        A = np.array([[w1 * w2], [w1 * w1 - w2 * w2]])
        b = -np.array([u1 * u2 + v1 * v2, u1 * u1 + v1 * v1 - u2 * u2 - v2 * v2])
        f2 = float(np.linalg.lstsq(A, b, rcond=None)[0][0])
        self.f = np.sqrt(abs(f2))
        K = np.array([[self.f, 0, CX], [0, self.f, CY], [0, 0, 1.0]])
        M = np.linalg.inv(K) @ H
        lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        M = M * lam
        if M[2, 2] < 0:              # court origin in front of the camera
            M = -M
        r1, r2 = M[:, 0], M[:, 1]
        r3 = np.cross(r1, r2)
        R = np.c_[r1, r2, r3]
        U, _, Vt = np.linalg.svd(R)
        self.R = U @ Vt
        self.t = M[:, 2]
        self.K = K
        self.P = K @ np.c_[self.R, self.t]
        self.C = -self.R.T @ self.t           # camera centre in world metres

    def project(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        q = X @ self.P[:, :3].T + self.P[:, 3]
        p = q[:, :2] / q[:, 2:3]
        if self.k1:
            import court_classic as cc
            p = cc.distort(p, self.k1)
        return p

    def undist(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        if self.k1:
            import court_classic as cc
            p = cc.undistort(p, self.k1)
        return p

    def ray(self, p):
        """Unit ray directions (world) through image px p."""
        u = self.undist(p)
        d = np.c_[(u[:, 0] - CX) / self.f, (u[:, 1] - CY) / self.f, np.ones(len(u))] @ self.R
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def ground(self, p, z=0.0):
        """Image px -> world point at height z on that ray."""
        d = self.ray(p)
        s = (z - self.C[2]) / d[:, 2]
        return self.C + s[:, None] * d


def cams(mid, t_main):
    """{'A': Cam, 'B': Cam (main-court convention)} for the stretch at main-clock time t_main."""
    import cam2
    out = {"A": Cam(courtmod.load(mid, t_main))}
    cfg = cam2.load(mid)
    if cfg:
        out["B"] = Cam(courtmod.load(mid + "B", cam2.to_b(cfg, t_main)), flip=True)
    return out


def calib_check(mid, cam="A", t=None):
    import ballnet
    import cam2
    cfg = cam2.load(mid)
    t = t if t is not None else 2000.0
    tb = cam2.to_b(cfg, t) if cam == "B" else t
    c = Cam(courtmod.load(mid + ("B" if cam == "B" else ""), tb), flip=(cam == "B"))
    f = next(ballnet.frames(ballnet.video_of(mid, cam), tb, 0.05))
    img = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    # net: tape from post to post (sag: 1.07 at posts -> 0.914 at the centre, ~parabolic), posts, 2 m poles at corners
    xs = np.linspace(-6.40, 6.40, 60)
    zt = 0.914 + (1.07 - 0.914) * (xs / 6.40) ** 2
    tape = c.project(np.c_[xs, np.zeros(60), zt])
    cv2.polylines(img, [tape.astype(np.int32)], False, (0, 0, 255), 1)
    for x in (-6.40, 6.40):
        p = c.project([[x, 0, 0], [x, 0, 1.07]]).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), (0, 255, 255), 1)
    for x, y in ((-HW, -HL), (HW, -HL), (-HW, HL), (HW, HL)):
        p = c.project([[x, y, 0], [x, y, 2.0]]).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), (255, 0, 255), 1)
    out = ROOT / "work" / "ball" / "v3d" / f"calib_{mid}{cam}.jpg"
    # crop around the net
    p = c.project(np.c_[[-7, 7], [0, 0], [0, 1.2]])
    x0, x1 = int(max(0, p[:, 0].min() - 80)), int(min(1920, p[:, 0].max() + 80))
    y0, y1 = int(max(0, p[:, 1].min() - 80)), int(min(1080, p[:, 1].max() + 80))
    crop = img[y0:y1, x0:x1]
    s = min(3.0, 1800 / crop.shape[1])
    cv2.imwrite(str(out), cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
    print(f"{mid}{cam}: f={c.f:.0f}px  camera at x={c.C[0]:.2f} y={c.C[1]:.2f} z={c.C[2]:.2f} m  -> {out}")
    return c


if __name__ == "__main__":
    if sys.argv[1] == "calib":
        calib_check(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "A",
                    float(sys.argv[4]) if len(sys.argv) > 4 else None)


# ------------------------------------------------------------------ fitting
def obs_rows(P, uv, tau, w):
    """Linear rows for X(tau) = p0 + v0 tau + g tau^2 / 2 seen at undistorted px uv by camera matrix P (3x4).
    Unknowns (p0, v0). Returns A (2n, 6), b (2n,), each row scaled by w (1 / depth -> ~pixels)."""
    a_u = P[0, :3][None] - uv[:, :1] * P[2, :3][None]                 # (n, 3)
    a_v = P[1, :3][None] - uv[:, 1:2] * P[2, :3][None]
    c_u = P[0, 3] - uv[:, 0] * P[2, 3]
    c_v = P[1, 3] - uv[:, 1] * P[2, 3]
    A, b = [], []
    for a, c in ((a_u, c_u), (a_v, c_v)):
        A.append(np.c_[a, a * tau[:, None]] * w[:, None])
        b.append((-c - 0.5 * tau ** 2 * (a @ G)) * w)
    A = np.stack(A, 1).reshape(-1, 6); b = np.stack(b, 1).reshape(-1)
    return A, b


class Obs:
    """2D observations of one point from one or two cameras, main clock. cams: list of Cam; cam index per obs."""

    def __init__(self, t, uv, ci, cams, t_ref=None):
        o = np.argsort(t)
        self.t, self.ci = np.asarray(t, float)[o], np.asarray(ci, int)[o]
        uvd = np.asarray(uv, float)[o]
        self.cams = cams
        self.uv = uvd.copy()
        for k, c in enumerate(cams):
            m = self.ci == k
            if m.any():
                self.uv[m] = c.undist(uvd[m])
        self.t_ref = float(self.t[0]) if t_ref is None else t_ref
        self.tau = self.t - self.t_ref
        self.w = np.ones(len(self.t)) / 15.0                           # 1 / depth guess (m); refined by fits
        self.n = len(self.t)

    def subset(self, idx):
        o = Obs.__new__(Obs)
        o.t, o.ci, o.uv, o.cams, o.t_ref = self.t[idx], self.ci[idx], self.uv[idx], self.cams, self.t_ref
        o.tau, o.w, o.n = self.tau[idx], self.w[idx], len(idx)
        return o

    def rows(self, idx, w=None):
        w = self.w if w is None else w
        A, b = [], []
        for k, c in enumerate(self.cams):
            m = idx[self.ci[idx] == k]
            if len(m):
                a_, b_ = obs_rows(c.P, self.uv[m], self.tau[m], w[m])
                A.append(a_); b.append(b_)
        return np.concatenate(A), np.concatenate(b)

    def depth(self, theta, idx):
        X = pos(theta, self.tau[idx])
        d = np.empty(len(idx))
        for k, c in enumerate(self.cams):
            m = self.ci[idx] == k
            if m.any():
                d[m] = X[m] @ c.P[2, :3] + c.P[2, 3]
        return d

    def resid(self, theta, idx):
        """Reprojection error (px) of each obs in idx for arc theta (undistorted px)."""
        X = pos(theta, self.tau[idx])
        r = np.empty(len(idx))
        for k, c in enumerate(self.cams):
            m = self.ci[idx] == k
            if m.any():
                q = X[m] @ c.P[:, :3].T + c.P[:, 3]
                r[m] = np.hypot(*(q[:, :2] / q[:, 2:3] - self.uv[idx][m]).T)
        return r


KD = 0.020        # drag: a = g - kd |v| v  (0.5 rho Cd A / m with Cd ~0.55, felt ball 57 g, d 6.7 cm)


def pos(theta, tau):
    """Drag-free arc (used by the DP segmentation)."""
    tau = np.asarray(tau, float)
    return theta[:3] + np.outer(tau, theta[3:6]) + 0.5 * np.outer(tau ** 2, G)


def integrate(theta, tau, kd=KD, h=1 / 480):
    """Positions and velocities at local times tau (either sign) of a ball with state theta = (p, v) at tau = 0,
    gravity + quadratic drag, RK4. -> X (n, 3), V (n, 3)."""
    tau = np.atleast_1d(np.asarray(tau, float))
    X = np.empty((len(tau), 3)); V = np.empty((len(tau), 3))

    def acc(v):
        return G - kd * np.linalg.norm(v) * v
    for sgn in (1, -1):
        sel = np.where(tau >= 0)[0] if sgn > 0 else np.where(tau < 0)[0]
        if not len(sel):
            continue
        o = sel[np.argsort(sgn * tau[sel])]
        p, v, t = theta[:3].astype(float).copy(), theta[3:6].astype(float).copy(), 0.0
        for i in o:
            T = abs(tau[i])
            while t < T - 1e-12:
                dt = min(h, T - t) * sgn
                k1v = acc(v); k1p = v
                k2v = acc(v + 0.5 * dt * k1v); k2p = v + 0.5 * dt * k1v
                k3v = acc(v + 0.5 * dt * k2v); k3p = v + 0.5 * dt * k2v
                k4v = acc(v + dt * k3v); k4p = v + dt * k3v
                p = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
                v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
                t += abs(dt)
            X[i], V[i] = p, v
    return X, V


def fit_arc(O, idx, iters=4, ridge=1e-6, kd=KD):
    """Ballistic arc (gravity + drag) through observations idx, state at the arc's first obs time.
    Linear solve for (p, v) with the drag displacement from the previous estimate held fixed (fixed point), IRLS on
    1/depth weights and Huber (3 px). -> theta (6,), rms px, t_s."""
    t_s = O.t[idx[0]]
    tau = O.t[idx] - t_s
    w = 1.0 / np.clip(depth_guess(O)[idx], 3, 45)
    delta = np.zeros((len(idx), 3))
    theta, r = None, np.zeros(len(idx))
    for it in range(iters + 2):
        A, b = [], []
        for k, c in enumerate(O.cams):
            m = np.where(O.ci[idx] == k)[0]
            if not len(m):
                continue
            a_, b_ = obs_rows(c.P, O.uv[idx[m]], tau[m], w[m])
            P = c.P
            au = P[0, :3][None] - O.uv[idx[m], :1] * P[2, :3][None]
            av = P[1, :3][None] - O.uv[idx[m], 1:2] * P[2, :3][None]
            corr = np.stack([(au * delta[m]).sum(1), (av * delta[m]).sum(1)], 1).reshape(-1) * np.repeat(w[m], 2)
            A.append(a_); b.append(b_ - corr)
        A, b = np.concatenate(A), np.concatenate(b)
        theta = np.linalg.solve(A.T @ A + ridge * np.eye(6), A.T @ b)
        X, _ = integrate(theta, tau, kd)
        delta = X - pos(theta, tau)
        d = np.empty(len(idx))
        for k, c in enumerate(O.cams):
            m = np.where(O.ci[idx] == k)[0]
            if len(m):
                q = X[m] @ c.P[:, :3].T + c.P[:, 3]
                d[m] = q[:, 2]
                r[m] = np.hypot(*(q[:, :2] / q[:, 2:3] - O.uv[idx[m]]).T)
        hub = np.where(r > 3.0, 3.0 / np.maximum(r, 1e-9), 1.0)
        w = np.sqrt(hub) / np.clip(d, 0.5, None)
    return theta, float(np.sqrt(np.mean(r ** 2))), t_s


def depth_guess(O):
    """Rough depth (m) of each obs before any fit: where its ray reaches 0.8 m height inside the court, else where it
    crosses the net plane (y = 0); clipped to [3, 45]."""
    d = np.empty(O.n)
    for k, c in enumerate(O.cams):
        m = np.where(O.ci == k)[0]
        if not len(m):
            continue
        u = O.uv[m]
        r = np.c_[(u[:, 0] - CX) / c.f, (u[:, 1] - CY) / c.f, np.ones(len(u))] @ c.R
        r = r / np.linalg.norm(r, axis=1, keepdims=True)
        s1 = np.where(r[:, 2] < -1e-3, (0.8 - c.C[2]) / np.minimum(r[:, 2], -1e-3), np.inf)
        p1 = c.C[1] + s1 * r[:, 1]
        s2 = np.where(np.abs(r[:, 1]) > 1e-3, -c.C[1] / np.where(np.abs(r[:, 1]) > 1e-3, r[:, 1], 1), np.inf)
        s = np.where(np.isfinite(s1) & (np.abs(p1) < 16), s1, s2)
        cosax = r @ c.R[2]                                              # depth = range x cos(angle to the axis)
        d[m] = np.clip(np.where(np.isfinite(s), s, 15.0) * cosax, 3, 45)
    return d


def segment(O, lam=80.0, min_obs=6, max_dur=2.5, ridge=1e-4):
    """Optimal split of the observations into ballistic arcs (DP; per-arc cost = squared px residual of a linear fit
    with fixed 1/depth weights, + lam per arc). -> list of index arrays."""
    O.w = 1.0 / depth_guess(O)
    n = O.n
    AA = np.zeros((n, 6, 6)); Ab = np.zeros((n, 6)); bb = np.zeros(n)
    for k, c in enumerate(O.cams):
        m = np.where(O.ci == k)[0]
        if len(m):
            a_, b_ = obs_rows(c.P, O.uv[m], O.tau[m], O.w[m])
            a_ = a_.reshape(len(m), 2, 6); b_ = b_.reshape(len(m), 2)
            AA[m] = np.einsum("nri,nrj->nij", a_, a_); Ab[m] = np.einsum("nri,nr->ni", a_, b_); bb[m] = (b_ ** 2).sum(1)
    SAA = np.r_[np.zeros((1, 6, 6)), np.cumsum(AA, 0)]
    SAb = np.r_[np.zeros((1, 6)), np.cumsum(Ab, 0)]
    Sbb = np.r_[0.0, np.cumsum(bb)]
    best = np.full(n + 1, np.inf); best[0] = 0.0; arg = np.zeros(n + 1, int)
    I6 = ridge * np.eye(6)
    for j in range(min_obs, n + 1):
        i = np.arange(0, j - min_obs + 1)
        i = i[(O.t[j - 1] - O.t[i] <= max_dur) & np.isfinite(best[i])]
        if not len(i):
            continue
        M = SAA[j] - SAA[i] + I6; v = SAb[j] - SAb[i]
        sol = np.linalg.solve(M, v[..., None])[..., 0]
        cost = (Sbb[j] - Sbb[i]) - np.einsum("ni,ni->n", v, sol)
        tot = best[i] + np.maximum(cost, 0) + lam
        k = np.argmin(tot)
        best[j], arg[j] = tot[k], i[k]
    segs, j = [], n
    O.dp_cost = float(best[n])
    if not np.isfinite(best[n]):
        return []
    while j > 0:
        i = arg[j]; segs.append(np.arange(i, j)); j = i
    return segs[::-1]


def fit_rally(O, lam=80.0):
    """Segments + per-arc fits + events. -> dict(segs=[{idx, theta, rms, t0, t1}], events=[...])."""
    segs = segment(O, lam)
    S = []
    for idx in segs:
        th, rms, ts = fit_arc(O, idx)
        S.append({"idx": idx, "theta": th, "rms": rms, "t0": O.t[idx[0]], "t1": O.t[idx[-1]], "ts": ts})
    return {"segs": S, "events": events(O, S)}


def events(O, S):
    """Breaks between consecutive arcs: time where the two arcs come closest, position (mean of both), type:
    bounce (z < 0.35 m, falling before, rising after, same y direction) or hit (y direction reverses or z >= 0.35)."""
    E = []
    for a, b in zip(S[:-1], S[1:]):
        ts = np.linspace(a["t1"], b["t0"], 7)
        pa, Va = integrate(a["theta"], ts - a["ts"]); pb, Vb = integrate(b["theta"], ts - b["ts"])
        k = int(np.argmin(np.linalg.norm(pa - pb, axis=1)))
        p = 0.5 * (pa[k] + pb[k]); tb = ts[k]
        va, vb = Va[k], Vb[k]
        gap = float(np.linalg.norm(pa[k] - pb[k]))
        if p[2] < 0.35 and va[2] < 0 and vb[2] > 0 and np.sign(va[1]) == np.sign(vb[1]):
            kind = "bounce"
        elif np.sign(va[1]) != np.sign(vb[1]):
            kind = "hit"
        else:
            kind = "kink"
        E.append({"t": tb, "p": p, "kind": kind, "gap": gap, "va": va, "vb": vb})
    return E


# ------------------------------------------------------------------ per point
VOL = dict(x=8.0, y=19.0, zmax=12.0)


def load_tracks(mid, cam, sub, row, min_len=6):
    """2D tracks (ball2d) of one labelled point from detector run work/ball/<id>[B]/<sub>/labels_<row>.npz.
    -> t (camera clock), list of (frame idx array, xy)."""
    import ball2d
    d = ROOT / "work" / "ball" / (mid + ("B" if cam == "B" else "")) / sub / f"labels_{row:04d}.npz"
    if not d.exists():
        return None, []
    z = np.load(d)
    trs = [x for x in ball2d.tracks(z["t"], z["blobs"]) if len(x["f"]) >= min_len]
    return z["t"], [(x["f"], x["xy"]) for x in trs]


def plausible(O, R):
    """Share of the fitted 3D samples inside the user's court volume and arcs with sane speed."""
    good = tot = 0
    for s in R["segs"]:
        X, V = integrate(s["theta"], O.t[s["idx"]] - s["ts"])
        ok = (np.abs(X[:, 0]) < VOL["x"]) & (np.abs(X[:, 1]) < VOL["y"]) & (X[:, 2] > -0.5) & (X[:, 2] < VOL["zmax"])
        ok &= np.linalg.norm(V, axis=1) < 50
        good += ok.sum(); tot += len(ok)
        # a 'ball' gliding along the ground at speed is the ball's shadow (camera B, low sun) or a rolling ball
        if len(X) >= 15 and np.mean(X[:, 2] < 0.15) > 0.8 and np.median(np.hypot(V[:, 0], V[:, 1])) > 3:
            good -= ok.sum()
    return good / max(1, tot)


def select_tracks(t, trs, cam, cam_i=0, min_ok=0.6):
    """Keep 2D tracks whose own monocular 3D fit lies over the user's court; overlapping kept tracks -> the longer."""
    keep = []
    for f, xy in trs:
        O = Obs(t[f], xy, np.zeros(len(f)), [cam])
        R = fit_rally(O)
        sc = plausible(O, R)
        if sc >= min_ok:
            keep.append((f, xy, sc))
    keep.sort(key=lambda k: -len(k[0]))
    used = np.zeros(len(t), bool); out = []
    for f, xy, sc in keep:
        if used[f].mean() > 0.3:
            continue
        m = ~used[f]
        used[f] = True
        out.append((f[m], xy[m]))
    return out


_SEL = {}


def point_obs(mid, row, sub, cams_used=("A", "B"), t_main=None, dt_b=0.0):
    """Observations of one labelled point from the chosen cameras on the main clock. -> Obs or None."""
    import cam2
    cfg = cam2.load(mid)
    C = cams(mid, t_main)
    T, U, CI, cl = [], [], [], []
    for cam in cams_used:
        if cam == "B" and "B" not in C:
            continue
        key = (mid, cam, sub, row)
        if key not in _SEL:
            t, trs = load_tracks(mid, cam, sub, row)
            _SEL[key] = (t, select_tracks(t, trs, C[cam]) if t is not None else [])
        t, sel = _SEL[key]
        if t is None:
            continue
        for f, xy in sel:
            tt = t[f] if cam == "A" else cfg["a"] + (1 + cfg["b"]) * t[f] + dt_b
            T.append(tt); U.append(xy); CI.append(np.full(len(f), len(cl)))
        cl.append(C[cam])
    if not T:
        return None
    return Obs(np.concatenate(T), np.concatenate(U), np.concatenate(CI), cl)


def sync_scan(mid, rows, sub, dts, lam=80.0):
    """Joint two-camera DP cost (px^2 + lam per arc) summed over points, for each camera-B clock offset dt (s)."""
    import csv
    R = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    tot = np.zeros(len(dts)); nobs = 0
    for r in rows:
        s = float(R[r]["start_s"])
        base = point_obs(mid, r, sub, ("A", "B"), t_main=s)
        if base is None or len(base.cams) < 2:
            continue
        for j, dt in enumerate(dts):
            O = point_obs(mid, r, sub, ("A", "B"), t_main=s, dt_b=dt)
            segment(O, lam)
            tot[j] += O.dp_cost
        nobs += base.n
    return tot, nobs


# ------------------------------------------------------------------ rally parse (shots, deciding event)
DT_B = 0.05          # camera B clock -> main clock correction on top of camB.json (3274: joint-fit scan + bounce match)
NET_H = 0.914
NET_RULE = False
OWN_HALF_OUT = False
LANDING_SEEN_ONLY = False
BOUNCE_ON_GROUND = True
STRIKES = None          # optional array of audio strike times (main clock); set by run_merged(strikes=True)
STRIKE_TOL = 0.12
PARSE_WINDOW = None     # s before the clip end where the parse starts (None = whole window)
RETURN_GAP = 99.0      # a return comes < ~1 s after the bounce; a later 'hit' is post-point handling
SB_X, SB_Y = 4.115, 6.40


def classify(O, S, kink_dv=4.0):
    """Events between consecutive arcs, from the two arcs' states at their closest approach:
    hit (horizontal velocity changes a lot: |dv_xy| > 6 m/s with vy sign flip, or a toss -> serve), bounce (z < 0.4,
    falling -> rising, same y direction), net (the arc crosses y = 0 below the tape, or a break at |y| < 1.2 m with the
    ball slowing to < 40 %), kink (anything else; small |dv| = drag/fit split)."""
    E = []
    for a, b in zip(S[:-1], S[1:]):
        sig = None
        ts = np.linspace(a["t1"], b["t0"], 7)
        pa, Va = integrate(a["theta"], ts - a["ts"]); pb, Vb = integrate(b["theta"], ts - b["ts"])
        k = int(np.argmin(np.linalg.norm(pa - pb, axis=1)))
        p = 0.5 * (pa[k] + pb[k]); tb = float(ts[k]); va, vb = Va[k], Vb[k]
        dvxy = float(np.hypot(*(vb[:2] - va[:2])))
        sa, sb = np.linalg.norm(va), np.linalg.norm(vb)
        if p[2] < 0.4 and va[2] < 0 < vb[2] and (np.sign(va[1]) == np.sign(vb[1]) or abs(va[1]) < 2):
            kind = "bounce"
            if BOUNCE_ON_GROUND and O is not None:
                # depth along a shallow ray is ~ z error x distance / camera height: put the bounce where the ray
                # through its image position meets the ball-centre plane (z = ball radius)
                ci = np.bincount(O.ci[np.r_[a["idx"], b["idx"]]], minlength=len(O.cams)).argmax()
                cam = O.cams[ci]
                q = cam.project(p[None])
                p = cam.ground(q, z=0.033)[0]
                gy = cam.ground(q + np.array([[0, 2.0]]), z=0.033)[0] - cam.ground(q - np.array([[0, 2.0]]), z=0.033)[0]
                gx = cam.ground(q + np.array([[2.0, 0]]), z=0.033)[0] - cam.ground(q - np.array([[2.0, 0]]), z=0.033)[0]
                sig = (float(np.hypot(gx[0], gy[0]) / 2), float(np.hypot(gx[1], gy[1]) / 2))   # 1-sigma of 2 px
        elif abs(p[1]) < 1.2 and sb < 0.4 * sa and p[2] < 1.3:
            kind = "net"
        elif dvxy > 6 and (np.sign(va[1]) != np.sign(vb[1]) or abs(va[1]) < 2) and abs(vb[1]) > 4:
            kind = "hit"
        elif np.linalg.norm(vb - va) < kink_dv:
            kind = "kink"
        else:
            kind = "kink"
        E.append({"t": tb, "p": p, "kind": kind, "va": va, "vb": vb, "gap": float(np.linalg.norm(pa[k] - pb[k])),
                  "sig": sig if kind == "bounce" and BOUNCE_ON_GROUND and O is not None else None})
    return E


def p_in(x, y, sig, half=None):
    """P(bounce inside the doubles court) for a bounce at (x, y) with 1-sigma (sx, sy) m (independent normals)."""
    from math import erf, sqrt
    Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))  # noqa: E731
    sx, sy = max(sig[0], 0.02), max(sig[1], 0.02)
    px = Phi((HW - x) / sx) - Phi((-HW - x) / sx)
    py = Phi((HL - abs(y)) / sy) if half is None else Phi((HL - abs(y)) / sy)
    return float(px * py)


def net_cross(arc, t0, t1):
    """Where an arc crosses y = 0 inside [t0, t1]: (t, x, z) or None."""
    ts = np.linspace(t0, t1, max(3, int((t1 - t0) * 240)))
    X, _ = integrate(arc["theta"], ts - arc["ts"])
    s = np.sign(X[:, 1])
    k = np.where(s[:-1] * s[1:] < 0)[0]
    if not len(k):
        return None
    k = k[0]
    f = X[k, 1] / (X[k, 1] - X[k + 1, 1])
    q = X[k] + f * (X[k + 1] - X[k])
    return float(ts[k] + f * (ts[k + 1] - ts[k])), float(q[0]), float(q[2])


def landing(arc, t_from, horizon=0.6):
    """Extrapolated first ground contact of an arc after t_from (within horizon s): (t, x, y) or None."""
    ts = np.linspace(t_from, t_from + horizon, int(horizon * 240))
    X, V = integrate(arc["theta"], ts - arc["ts"])
    k = np.where(X[:, 2] <= 0)[0]
    if not len(k) or V[k[0], 2] > 0:
        return None
    return float(ts[k[0]]), float(X[k[0], 0]), float(X[k[0], 1])


def inside(x, y, half, tol=0.0, box=None):
    """In bounds on court half `half` (-1 near, +1 far): doubles court, or a service box (box = -1 left / +1 right
    as seen in world x)."""
    if np.sign(y) != half and abs(y) > tol:
        return False
    if box is None:
        return abs(x) <= HW + tol and abs(y) <= HL + tol
    return (abs(y) <= SB_Y + tol) and (-tol <= box * x <= SB_X + tol)


def parse(O, R, t_start=None, t_end=None, E=None):
    """Shots and the deciding event of a rally. -> dict(shots=[...], decide={...} or None, dead=t or None).
    shot: t_hit, side (-1 near / +1 far hitter), serve (bool), land (t, x, y, seen) first ground contact after the hit,
    net (t, x, z) if the ball met the net, result: 'in' | 'out' | 'net' | 'fault' | '?'.
    Rules (ITF): out / net / own half -> hitter lost; in and not returned (no later hit) -> hitter won; a served ball
    outside the diagonal service box = fault (first) / double fault (second)."""
    S = R["segs"]
    if not S:
        return {"shots": [], "decide": None, "dead": None}
    if E is None:
        E = classify(O, S)
    if t_start is not None:                 # only the end of the rally (PARSE_WINDOW s before the clip end)
        E = [e for e in E if e["t"] >= t_start]
        S = [a for a in S if a["t1"] >= t_start] or S
    hits = [e for e in E if e["kind"] == "hit"]
    if STRIKES is not None:                 # keep only direction changes that coincide with a racket sound
        hits = [e for e in hits if np.min(np.abs(STRIKES - e["t"]), initial=9) < STRIKE_TOL]
    # the first arc also starts with a hit if it moves fast horizontally from a player height (serve / unseen hit)
    X0, V0 = integrate(S[0]["theta"], [0.0])
    starts = []
    if abs(V0[0, 1]) > 6:
        starts.append({"t": S[0]["t0"], "p": X0[0], "kind": "hit", "va": V0[0], "vb": V0[0]})
    hits = starts + hits
    shots = []
    for j, h in enumerate(hits):
        t_hit = h["t"]
        side = -1 if h["vb"][1] > 0 else 1                     # moving towards far -> hit by the near team
        t_next = hits[j + 1]["t"] if j + 1 < len(hits) else np.inf
        bnc = [e for e in E if e["kind"] == "bounce" and t_hit < e["t"] < t_next]
        nets = [e for e in E if e["kind"] == "net" and t_hit < e["t"] < t_next]
        arc = next((s for s in S if s["t0"] <= t_hit + 0.02 and s["t1"] > t_hit) or
                   [s for s in S if s["t0"] >= t_hit - 0.02], None)
        nc = None
        land = None
        if bnc:
            b = bnc[0]; land = (b["t"], float(b["p"][0]), float(b["p"][1]), True)
        elif arc is not None:
            lt = landing(arc, arc["t1"])
            if lt and lt[0] < t_next:
                land = (lt[0], lt[1], lt[2], False)
        if arc is not None:
            nc = net_cross(arc, max(arc["t0"], t_hit), arc["t1"] if not land else min(arc["t1"] + 0.3, land[0]))
        shots.append({"t_hit": t_hit, "side": side, "land": land, "net": nets[0]["t"] if nets else None,
                      "netz": nc, "next_hit": t_next if np.isfinite(t_next) else None})
    # serve detection: the first shot from behind a baseline
    decide, dead, faults = None, None, 0
    for j, s in enumerate(shots):
        h = hits[j]
        serve = j == 0 or (faults and j == 1)
        s["serve"] = bool(serve and abs(h["p"][1]) > HL - 1.5)
        res = "?"
        if s["net"] is not None or (s["netz"] and s["netz"][2] < NET_H - 0.05):
            res = "net"
        elif s["land"] is not None:
            x, y = s["land"][1], s["land"][2]
            if s["serve"]:
                box = -np.sign(h["p"][0]) if abs(h["p"][0]) > 0.3 else None
                ok = inside(x, y, -s["side"], 0.1, box) if box is not None else inside(x, y, -s["side"], 0.1)
                ok = ok and abs(y) <= SB_Y + 0.15
            else:
                ok = inside(x, y, -s["side"], 0.1)
            res = "in" if ok else "out"
            if np.sign(y) == s["side"] and abs(y) > 1.0 and not OWN_HALF_OUT:
                res = "?"                  # lands on the hitter's own half: a hit was missed in between
            if not s["land"][3] and LANDING_SEEN_ONLY:
                res = "?"
        s["result"] = res
        if res == "net" and not NET_RULE:
            res = "?"
        s["result"] = res
        if res in ("net", "out") and s["serve"] and faults == 0:
            faults = 1; s["result"] = "fault"; continue
        if res in ("net", "out") and s["next_hit"] is None:
            decide = {"shot": j, "kind": res, "hitter": s["side"], "winner": -s["side"]}
            dead = s["land"][0] if s["land"] else (s["net"] or s["t_hit"] + 0.5)
            break
        late = (s["next_hit"] is not None and s["land"] is not None and s["next_hit"] - s["land"][0] > RETURN_GAP)
        if res == "in" and (s["next_hit"] is None or late):
            decide = {"shot": j, "kind": "winner", "hitter": s["side"], "winner": s["side"]}
            dead = s["land"][0] + 0.6
            break
        if res in ("net", "out") and s["next_hit"] is not None and res == "net":
            decide = {"shot": j, "kind": "net", "hitter": s["side"], "winner": -s["side"]}
            dead = s["net"] or s["t_hit"] + 0.5
            break
    return {"shots": shots, "decide": decide, "dead": dead, "events": E}


def fit_joint(O, segs, wc=30.0, max_gap=0.25, iters=5, kd=KD, ridge=1e-6):
    """All arcs at once, with position continuity between consecutive arcs whose obs are < max_gap s apart
    (a hit or bounce changes velocity, not position). Continuity rows are metres x wc (vs ~px for obs rows).
    -> list of {idx, theta, rms, t0, t1, ts}."""
    K = len(segs)
    if K == 0:
        return []
    ts = [O.t[i[0]] for i in segs]
    deltas = [np.zeros((len(i), 3)) for i in segs]
    w = [1.0 / np.clip(depth_guess(O)[i], 3, 45) for i in segs]
    thetas = [None] * K
    links = [k for k in range(K - 1) if O.t[segs[k + 1][0]] - O.t[segs[k][-1]] < max_gap]
    dl = {k: np.zeros(2 * 3) for k in links}               # drag displacement of arc k / k+1 at the link time
    for it in range(iters):
        rowsA, rowsb = [], []
        for k, idx in enumerate(segs):
            tau = O.t[idx] - ts[k]
            for c_i, c in enumerate(O.cams):
                m = np.where(O.ci[idx] == c_i)[0]
                if not len(m):
                    continue
                a_, b_ = obs_rows(c.P, O.uv[idx[m]], tau[m], w[k][m])
                P = c.P
                au = P[0, :3][None] - O.uv[idx[m], :1] * P[2, :3][None]
                av = P[1, :3][None] - O.uv[idx[m], 1:2] * P[2, :3][None]
                corr = np.stack([(au * deltas[k][m]).sum(1), (av * deltas[k][m]).sum(1)], 1).reshape(-1) * np.repeat(w[k][m], 2)
                A = np.zeros((len(a_), 6 * K)); A[:, 6 * k:6 * k + 6] = a_
                rowsA.append(A); rowsb.append(b_ - corr)
        for k in links:
            tb = 0.5 * (O.t[segs[k][-1]] + O.t[segs[k + 1][0]])
            t1, t2 = tb - ts[k], tb - ts[k + 1]
            A = np.zeros((3, 6 * K))
            A[:, 6 * k:6 * k + 3] = np.eye(3); A[:, 6 * k + 3:6 * k + 6] = np.eye(3) * t1
            A[:, 6 * (k + 1):6 * (k + 1) + 3] = -np.eye(3); A[:, 6 * (k + 1) + 3:6 * (k + 1) + 6] = -np.eye(3) * t2
            b = -0.5 * G * t1 ** 2 + 0.5 * G * t2 ** 2 - dl[k][:3] + dl[k][3:]
            rowsA.append(A * wc); rowsb.append(b * wc)
        A = np.concatenate(rowsA); b = np.concatenate(rowsb)
        th = np.linalg.solve(A.T @ A + ridge * np.eye(6 * K), A.T @ b)
        thetas = [th[6 * k:6 * k + 6] for k in range(K)]
        out = []
        for k, idx in enumerate(segs):
            tau = O.t[idx] - ts[k]
            X, _ = integrate(thetas[k], tau, kd)
            deltas[k] = X - pos(thetas[k], tau)
            r = np.empty(len(idx)); d = np.empty(len(idx))
            for c_i, c in enumerate(O.cams):
                m = np.where(O.ci[idx] == c_i)[0]
                if len(m):
                    q = X[m] @ c.P[:, :3].T + c.P[:, 3]
                    d[m] = q[:, 2]; r[m] = np.hypot(*(q[:, :2] / q[:, 2:3] - O.uv[idx[m]]).T)
            hub = np.where(r > 3.0, 3.0 / np.maximum(r, 1e-9), 1.0)
            w[k] = np.sqrt(hub) / np.clip(d, 0.5, None)
            out.append({"idx": idx, "theta": thetas[k], "rms": float(np.sqrt(np.mean(r ** 2))), "t0": O.t[idx[0]],
                        "t1": O.t[idx[-1]], "ts": ts[k]})
        for k in links:
            tb = 0.5 * (O.t[segs[k][-1]] + O.t[segs[k + 1][0]])
            Xa, _ = integrate(thetas[k], [tb - ts[k]], kd); Xb, _ = integrate(thetas[k + 1], [tb - ts[k + 1]], kd)
            dl[k] = np.r_[Xa[0] - pos(thetas[k], [tb - ts[k]])[0], Xb[0] - pos(thetas[k + 1], [tb - ts[k + 1]])[0]]
    return out


def fit_rally2(O, lam=80.0, bad_rms=6.0, rounds=3):
    """DP segmentation + joint continuity fit; arcs that still miss their own observations by > bad_rms px (not a
    ball, or a wrongly merged track) are dropped and everything is refit (up to `rounds`). -> dict(segs, O)."""
    keep = np.ones(O.n, bool)
    S = []
    for _ in range(rounds):
        Ok = O.subset(np.where(keep)[0])
        segs = segment(Ok, lam)
        S = fit_joint(Ok, segs)
        bad = [s for s in S if s["rms"] > bad_rms]
        if not bad:
            break
        cur = np.where(keep)[0]
        for s in bad:
            keep[cur[s["idx"]]] = False
        S = []
    if not S:
        Ok = O.subset(np.where(keep)[0])
        S = fit_joint(Ok, segment(Ok, lam)) if Ok.n >= 6 else []
    # unlinked or still poor arcs are kept only when they are not absurd
    S = [s for s in S if s["rms"] <= 2 * bad_rms]
    return {"segs": S, "O": Ok}


def run(mid, sub, cams_used=("A", "B"), rows=None, tag=None, verbose=False):
    """3D rally parse of every labelled point -> work/ball/<id>/<tag>/points.json (+ printed accuracy of the deciding
    event vs the user's marks). Per point: arcs (t0, t1, state), events, shots, decide {kind, hitter, winner (-1 near /
    +1 far)}, dead (main-clock s when the ball is dead), last_bounce, last_hit."""
    import csv
    import json
    R = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    tag = tag or f"{sub}_3d_{''.join(cams_used)}"
    out = ROOT / "work" / "ball" / mid / tag; out.mkdir(parents=True, exist_ok=True)
    res = []
    for r in (rows if rows is not None else range(len(R))):
        s, e = float(R[r]["start_s"]), float(R[r]["end_s"])
        d = {"row": r, "start": s, "end": e, "near_won": int(R[r]["near_won"])}
        try:
            import pickle
            cf = out / f"fit_{r:04d}.pkl"
            if cf.exists():
                F = pickle.loads(cf.read_bytes())
            else:
                need = [ROOT / "work" / "ball" / (mid + ("B" if c == "B" else "")) / sub / f"labels_{r:04d}.npz"
                        for c in cams_used]
                if not all(p.exists() for p in need):
                    raise ValueError("detector run missing")
                O = point_obs(mid, r, sub, cams_used, t_main=s, dt_b=DT_B)
                F = fit_rally2(O) if (O is not None and O.n >= 6) else None
                cf.write_bytes(pickle.dumps(F))
            if F is None or not F["segs"]:
                raise ValueError("no ball")
            P = parse(F["O"], F, t_start=(e - PARSE_WINDOW) if PARSE_WINDOW else None)
            ev = [e_ for e_ in P["events"] if e_["kind"] != "kink"]
            bn = [e_ for e_ in ev if e_["kind"] == "bounce" and e_["t"] <= e + 0.5]
            ht = [e_ for e_ in ev if e_["kind"] == "hit" and e_["t"] <= e + 0.5]
            d.update({
                "arcs": [{"t0": float(a["t0"]), "t1": float(a["t1"]), "ts": float(a["ts"]), "state": a["theta"].tolist(),
                          "rms": a["rms"], "n": int(len(a["idx"]))} for a in F["segs"]],
                "events": [{"t": float(x["t"]), "kind": x["kind"], "p": [float(v) for v in x["p"]]} for x in ev],
                "shots": [{k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in sh.items()}
                          for sh in P["shots"]],
                "decide": P["decide"], "dead": P["dead"],
                "last_bounce": [float(bn[-1]["t"])] + [float(v) for v in bn[-1]["p"]] if bn else None,
                "last_hit": [float(ht[-1]["t"])] + [float(v) for v in ht[-1]["p"]] if ht else None})
        except Exception as ex:                                     # noqa: BLE001
            d["error"] = str(ex)[:200]
        res.append(d)
        if verbose:
            print(r, d.get("decide"), d.get("error", ""), flush=True)
    (out / "points.json").write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    dec = [x for x in res if x.get("decide")]
    ok = [((x["decide"]["winner"] < 0) == (x["near_won"] == 1)) for x in dec]
    print(f"{mid} {tag}: decide fires on {len(dec)}/{len(res)}, right {np.mean(ok) if ok else float('nan'):.1%}")
    for kind in ("winner", "out", "net"):
        k = [o for o, x in zip(ok, dec) if x["decide"]["kind"] == kind]
        if k:
            print(f"   {kind}: {len(k)} at {np.mean(k):.0%}")
    return res


def merged_events(FA, FB, split=1.5):
    """Each half of the court judged by the camera behind it: events/arcs of camera A's own fit with y < split, of
    camera B's fit with y > -split (B already on the main clock), merged in time; the same kind within 0.12 s from
    both -> one (the one on its camera's side). -> (arcs, events)."""
    EA = [e for e in classify(FA["O"], FA["segs"]) if e["p"][1] < split] if FA and FA["segs"] else []
    EB = [e for e in classify(FB["O"], FB["segs"]) if e["p"][1] > -split] if FB and FB["segs"] else []
    for e in EA:
        e["cam"] = "A"
    for e in EB:
        e["cam"] = "B"
    E = sorted(EA + EB, key=lambda e: e["t"])
    out = []
    for e in E:
        if out and e["kind"] == out[-1]["kind"] and e["kind"] != "kink" and abs(e["t"] - out[-1]["t"]) < 0.12:
            own = (e["cam"] == "A") == (e["p"][1] < 0)
            if own:
                out[-1] = e
            continue
        out.append(e)
    SA = [dict(a, cam="A") for a in (FA["segs"] if FA else []) if integrate(a["theta"], [0.0])[0][0, 1] < split]
    SB = [dict(a, cam="B") for a in (FB["segs"] if FB else []) if integrate(a["theta"], [0.0])[0][0, 1] > -split]
    return sorted(SA + SB, key=lambda a: a["t0"]), out


def strike_times(mid, min_db=15.0):
    """Audio onsets (hits.npy of both cameras, main clock) at least min_db above the match's 90th percentile level."""
    import cam2
    h = np.load(ROOT / "work" / mid / "hits.npy")
    T = [h[h[:, 1] - np.percentile(h[:, 1], 90) >= min_db - 20, 0]]
    cfg = cam2.load(mid)
    fb = ROOT / "work" / f"{mid}B" / "hits.npy"
    if cfg and fb.exists():
        hb = np.load(fb)
        T.append(cfg["a"] + (1 + cfg["b"]) * hb[hb[:, 1] - np.percentile(hb[:, 1], 90) >= min_db - 20, 0] + DT_B)
    return np.sort(np.concatenate(T))


def run_merged(mid, tagA, tagB, tag=None, rows=None, strikes=False):
    """Parse with events merged from the per-camera fits cached by run() (tags of camera A and camera B runs)."""
    import csv
    import json
    import pickle
    R = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    tag = tag or f"{tagA}+B"
    out = ROOT / "work" / "ball" / mid / tag; out.mkdir(parents=True, exist_ok=True)
    res = []
    global STRIKES
    STRIKES = strike_times(mid) if strikes else None
    for r in (rows if rows is not None else range(len(R))):
        e = float(R[r]["end_s"])
        d = {"row": r, "start": float(R[r]["start_s"]), "end": e, "near_won": int(R[r]["near_won"])}
        fa, fb = ROOT / "work" / "ball" / mid / tagA / f"fit_{r:04d}.pkl", ROOT / "work" / "ball" / mid / tagB / f"fit_{r:04d}.pkl"
        FA = pickle.loads(fa.read_bytes()) if fa.exists() else None
        FB = pickle.loads(fb.read_bytes()) if fb.exists() else None
        S, E = merged_events(FA, FB)
        if S:
            P = parse(None, {"segs": S}, E=E, t_start=(e - PARSE_WINDOW) if PARSE_WINDOW else None)
            d.update({"decide": P["decide"], "dead": P["dead"],
                      "events": [{"t": float(x["t"]), "kind": x["kind"], "cam": x["cam"], "p": [float(v) for v in x["p"]],
                                  "sig": x.get("sig"),
                                  "p_in": p_in(x["p"][0], x["p"][1], x["sig"]) if x.get("sig") else None}
                                 for x in E if x["kind"] != "kink"],
                      "shots": [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in sh.items()}
                                for sh in P["shots"]]})
        res.append(d)
    (out / "points.json").write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    dec = [x for x in res if x.get("decide")]
    ok = [((x["decide"]["winner"] < 0) == (x["near_won"] == 1)) for x in dec]
    print(f"{mid} {tag}: decide fires on {len(dec)}/{len(res)}, right {np.mean(ok) if ok else float('nan'):.1%}")
    return res
