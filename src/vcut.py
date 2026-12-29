"""Vision-first point cutting for recordings whose sound does not separate rallies (2026-12-05).

The normal cutter (autocut.py) starts from ball-strike sounds. On a camera far from the court at a busy venue the
microphone hears the neighbouring courts as much as ours: strikes come at ~2 per second all the time, during our
rallies and between them, and the sound cannot tell a rally from a gap. This module decides points from what happens
on OUR court instead: the players' pose (full-match YOLO pose at 10 fps, serve_pose.py) inside the court fit.

Gate (sound_separation): how clustered the strike sounds are. Counts of strike onsets per 10 s window over the
whole recording; index of dispersion = variance / mean. Rallies separated by quiet gaps give bursts (index 3-5.2 on
the user's six recordings); a steady stream of neighbour-court strikes is close to random (index ~1-1.5 at a busy
venue). Below GATE the vision path is used; above it the normal cutter runs unchanged.

Vision path (cut):
  1. pose on every 10 fps frame (serve_pose.ensure_full), from shortly before the match start when it is known
  2. per frame, players on our court (feet in court metres): count, distance from the net, at the net / baseline,
     spread, highest arm, and between frames each player's foot speed and wrist speed (a racket swing) per end
  3. a small bidirectional GRU turns those into p(point in play) per frame (trained on the user's cuts of 5
     recordings, work/vcut/inplay_gru.pt)
  4. points = runs of p > 0.5; the start snaps to a serve seen by pose (serve_pose.serve_events) just before
     the run, the clip starts LEAD s before the serve and ends ENDP s after the run.
  5. ends from the sound (fusion): strike sounds near each clip's end are scored by a small classifier on the strike and
     the players' movement around it (work/vcut/end_snap.pkl, trained on the user's cuts with clean and busy-venue
     mixed sound); the clip ends EPAD s after the likeliest last strike of OUR rally, or stays when none is clear.
     BWEH_VISION_END_SNAP=0 = players' ends only.
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "work" / "vcut" / "inplay_gru.pt"
OMODEL = ROOT / "work" / "vcut" / "orphan_gbm.pkl"
EMODEL = ROOT / "work" / "vcut" / "end_snap.pkl"
SMODEL = ROOT / "work" / "vcut" / "inplay_gru_singles.pt"      # 2026-12-06: singles (one player per half)
SOMODEL = ROOT / "work" / "vcut" / "orphan_gbm_singles.pkl"
GATE = float(os.environ.get("BWEH_VISION_GATE", "2.2"))
HW, HL = 10.97 / 2, 23.77 / 2
XM = 2.0                     # m beyond the doubles sideline still on our court (neighbour courts start further out)
FPS = 10.0
LEAD, ENDP = 1.4, 1.0
TH, GAPM, MINR = 0.5, 1.0, 1.5


def mode():
    """BWEH_VISION_CUT: 'auto' (default: the gate decides), '1' (always vision), '0' (never)."""
    return os.environ.get("BWEH_VISION_CUT", "auto")


def sound_separation(mid, W=10.0, db=8.0):
    """Index of dispersion of strike-onset counts per W s over the whole recording (work/<id>/hits.npy)."""
    H = np.load(ROOT / "work" / mid / "hits.npy")
    if not len(H):
        return 0.0
    h = H[H[:, 1] >= db, 0]
    c = np.histogram(h, bins=np.arange(0.0, float(H[-1, 0]), W))[0]
    return float(c.var() / max(c.mean(), 1e-6))


FEW = float(os.environ.get("BWEH_VISION_FEW", "0.8"))   # sound candidates per minute of footage below this: vision


def too_few(n, minutes):
    """2026-12-06 safety check after the gate: the sound cutter found far too few points for the footage (busy venues
    whose crowded strike sounds still look 'separated': 0.1-0.64 candidates a minute; the user's own matches 1.0-1.6).
    -> reason string, or '' when the sound cut is kept."""
    if mode() != "auto" or minutes < 10 or n / minutes >= FEW:
        return ""
    return f"sound found only {n} possible points in {minutes:.0f} min ({n / minutes:.2f}/min < {FEW})"


def choose(mid):
    """-> ('sound' | 'vision', separation index, reason)."""
    m = mode()
    sep = sound_separation(mid)
    if m == "0":
        return "sound", sep, "vision cut switched off"
    if m == "1":
        return "vision", sep, "vision cut forced on"
    if sep < GATE:
        return "vision", sep, f"sound separates rallies poorly ({sep:.2f} < {GATE})"
    return "sound", sep, f"sound separates rallies ({sep:.2f} >= {GATE})"


# ---------------------------------------------------------------- per-frame player features
NF = 14


def _singles_keep(k, y):
    """Indices to keep for singles: per frame and half, the person furthest from the net (training: a doubles match
    seen as singles keeps the baseline player; a singles match keeps its player and drops a stray at the net)."""
    keep = {}
    for i in range(len(k)):
        key = (int(k[i]), y[i] > 0)
        if key not in keep or abs(y[i]) > abs(y[keep[key]]):
            keep[key] = i
    return np.array(sorted(keep.values()), int)


def _table(P, singles=False):
    sel = P.use & (np.abs(P.feet[:, 0]) < HW + XM) & (np.abs(P.feet[:, 1]) < HL + 6)
    idx = np.nonzero(sel)[0]
    if singles and len(idx):
        idx = idx[_singles_keep(P.k[idx], P.feet[idx, 1])]
    kp = P.kp[idx]; box = P.box[idx]
    vis = kp[:, :, 2] > 0.25
    both = vis[:, 11] & vis[:, 12]
    hipx = np.where(both, (kp[:, 11, 0] + kp[:, 12, 0]) / 2, (box[:, 0] + box[:, 2]) / 2)
    hipy = np.where(both, (kp[:, 11, 1] + kp[:, 12, 1]) / 2, (box[:, 1] + box[:, 3]) / 2)
    h = np.maximum(box[:, 3] - box[:, 1], 5.0)
    wr = np.full((len(idx), 2, 2), np.nan)
    for j, w in enumerate((9, 10)):
        m = vis[:, w]
        wr[m, j, 0] = (kp[m, w, 0] - hipx[m]) / h[m]
        wr[m, j, 1] = (kp[m, w, 1] - hipy[m]) / h[m]
    T = dict(k=P.k[idx], x=P.feet[idx, 0], y=P.feet[idx, 1], h=h, wr=wr, arm=P.armup[idx],
             ix=(box[:, 0] + box[:, 2]) / 2, iy=box[:, 3])
    o = np.argsort(T["k"], kind="stable")
    return {k: v[o] for k, v in T.items()}


def frame_features(P, k0, k1, singles=False):
    """(k1 - k0, NF) per 10 fps frame; NaN where not defined. Columns: players on court, mean |y|, at the net,
    at a baseline, x spread, near half, far half, highest arm-up, max foot speed near / far (body heights per s),
    max wrist speed near / far, mean foot speed, mean wrist speed."""
    T = _table(P, singles)
    ks = T["k"]
    F = np.full((k1 - k0, NF), np.nan)
    prev = None
    a = np.searchsorted(ks, k0)
    for k in range(k0, k1):
        b = np.searchsorted(ks, k + 1)
        cur = [(T["x"][i], T["y"][i], T["h"][i], T["wr"][i], T["arm"][i], T["ix"][i], T["iy"][i]) for i in range(a, b)]
        a = b
        f = np.full(NF, np.nan)
        n = len(cur)
        f[0] = n
        if n:
            ys = np.array([c[1] for c in cur]); xs = np.array([c[0] for c in cur])
            f[1] = np.mean(np.abs(ys)); f[2] = np.sum(np.abs(ys) < 4.5); f[3] = np.sum(np.abs(ys) > HL - 1.0)
            f[4] = np.std(xs) if n > 1 else 0; f[5] = np.sum(ys < 0); f[6] = np.sum(ys > 0)
            ar = np.array([c[4] for c in cur])
            f[7] = np.nanmax(ar) if np.isfinite(ar).any() else np.nan
        if prev is not None and n:
            pk, pc = prev
            dt = (k - pk) / FPS
            if dt <= 0.31:
                sp = {-1: [], 1: []}; sw = {-1: [], 1: []}
                for c in cur:
                    d = [np.hypot(c[5] - q[5], c[6] - q[6]) / c[2] for q in pc]
                    j = int(np.argmin(d))
                    if d[j] > 0.6:
                        continue
                    q = pc[j]
                    e = 1 if c[1] > 0 else -1
                    sp[e].append(d[j] / dt)
                    dw = np.hypot(c[3][:, 0] - q[3][:, 0], c[3][:, 1] - q[3][:, 1])
                    if np.isfinite(dw).any():
                        sw[e].append(np.nanmax(dw) / dt)
                f[8] = max(sp[-1]) if sp[-1] else np.nan; f[9] = max(sp[1]) if sp[1] else np.nan
                f[10] = max(sw[-1]) if sw[-1] else np.nan; f[11] = max(sw[1]) if sw[1] else np.nan
                s_ = sp[-1] + sp[1]; w_ = sw[-1] + sw[1]
                f[12] = np.mean(s_) if s_ else np.nan; f[13] = np.mean(w_) if w_ else np.nan
        F[k - k0] = f
        if n:
            prev = (k, cur)
    return F


def prep(F):
    """Network input: signed log of the features + 'was seen' flags."""
    m = np.isfinite(F).astype(np.float32)
    X = np.nan_to_num(F).astype(np.float32)
    X = np.sign(X) * np.log1p(np.abs(X))
    return np.hstack([X, m[:, [0, 8, 9, 10, 11]]])


# ---------------------------------------------------------------- in-play network
def _net_class():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, d, h=64):
            super().__init__()
            self.inp = nn.Sequential(nn.Conv1d(d, h, 5, padding=2), nn.ReLU())
            self.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.out = nn.Linear(2 * h, 1)

        def forward(self, x):
            z = self.inp(x.transpose(1, 2)).transpose(1, 2)
            z, _ = self.gru(z)
            return self.out(z)[..., 0]
    return Net


def load_model(path=MODEL):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for sd in ck["nets"]:
        net = _net_class()(int(ck["d"]))
        net.load_state_dict(sd); net.eval()
        nets.append(net)
    return nets, np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)


def inplay_curve(X, model):
    """p(in play) per frame, the mean of the ensemble's members; X = prep(features)."""
    import torch
    nets, mu, sd = model
    x = torch.tensor(((X - mu) / sd)[None].astype(np.float32))
    with torch.no_grad():
        return np.mean([torch.sigmoid(n(x))[0].numpy() for n in nets], 0)


# ---------------------------------------------------------------- points from the curve
def runs(p):
    on = p > TH
    d = np.diff(np.r_[0, on.astype(int), 0])
    R = []
    for x, y in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        if R and x - R[-1][1] < GAPM * FPS:
            R[-1][1] = y
        else:
            R.append([x, y])
    return [(x / FPS, y / FPS) for x, y in R if (y - x) >= MINR * FPS]


def run_points(p, serve_times, t_off=0.0):
    """[[start, end, conf]] from the runs of the curve p (frame 0 = t_off s), starts snapped to a serve."""
    T = np.asarray(sorted(serve_times), float)
    pts = []
    for a, b in runs(p):
        k0, k1 = int(a * FPS), int(b * FPS)
        a += t_off; b += t_off
        s = a
        c = np.nonzero((T >= a - 3.0) & (T <= a + 1.5))[0] if len(T) else []
        if len(c):
            s = float(T[c[-1]])
        pts.append([s - LEAD, b + ENDP, float(np.mean(p[k0:k1]))])
    return pts


def _fmean(F, a, b, c):
    x = F[max(0, int(a * FPS)):max(0, int(b * FPS)), c]
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else -1.0


def _pmean(p, a, b, fn=np.mean):
    x = p[max(0, int(a * FPS)):max(0, int(b * FPS))]
    return float(fn(x)) if len(x) else 0.0


def orphans(p, F, ev, pts, t_off=0.0):
    """Serves the curve left out (short points: aces, return errors, double faults look like a fault to the players'
    movement): every pose serve outside the run clips that is not re-served from the same end and side 3-20 s later.
    -> [(t, feature row)]. p / F frame 0 = t_off s; ev = serve_pose.serve_events rows."""
    import serve_pose as sp
    E = [(t, end, sp.side_of(end, x), sc) for t, end, x, sc, *_ in ev]
    out = []
    for j, (t, end, side, sc) in enumerate(E):
        if any(a - 1 <= t <= b for a, b, *_ in pts):
            continue
        if any(3 <= e[0] - t < 20 and e[1] == end and e[2] == side for e in E[j + 1:]):
            continue
        prv_end = max([b for a, b, *_ in pts if b < t] + [t - 120]); nxt_st = min([a for a, b, *_ in pts if a > t] + [t + 120])
        pe = [e[0] for e in E[:j] if t - e[0] > 0.5]; ne = [e[0] for e in E[j + 1:] if e[0] - t > 0.5]
        u = t - t_off
        x = [sc, 1 if end == "far" else 0, t - prv_end, nxt_st - t, (t - pe[-1]) if pe else 120, (ne[0] - t) if ne else 120,
             _pmean(p, u - 4, u), _pmean(p, u, u + 3), _pmean(p, u + 3, u + 8), _pmean(p, u, u + 8, np.max)]
        for c in range(NF):
            x += [_fmean(F, u - 1.5, u - 0.3, c), _fmean(F, u + 0.5, u + 3, c), _fmean(F, u + 3, u + 7, c)]
        out.append((t, x))
    return out


SHORT = 4.0          # a short point found from its serve: clip end = serve + SHORT s (the user's: median ~4 s)
OTH = 0.5            # orphan serve classifier threshold (LOMO: 37 of 48 short points back, 6 false, at 0.5)


def segment(p, F, ev, t_off=0.0, oclf=None):
    """Clips [(start, end, conf)]: runs of the in-play curve + short points from their serves (oclf = classifier)."""
    pts = run_points(p, [e[0] for e in ev], t_off)
    if oclf is not None:
        O = orphans(p, F, ev, pts, t_off)
        if O:
            pr = oclf.predict_proba(np.array([x for _, x in O], np.float64))[:, 1]
            add = []
            for (t, _), q in zip(O, pr):
                if q <= OTH:
                    continue
                if add and t - add[-1][0] < 6.0:          # one serve motion seen twice: keep the likelier
                    if q > add[-1][1]:
                        add[-1] = (t, q)
                    continue
                add.append((t, q))
            pts += [[t - LEAD, t + SHORT, float(q)] for t, q in add]
    pts.sort()
    for i in range(len(pts) - 1):
        pts[i][1] = min(pts[i][1], pts[i + 1][0] - 0.3)
    return [(max(0.0, s), e, c) for s, e, c in pts if e > s + 1.0]


# ---------------------------------------------------------------- ends from strike sounds (fusion, 2026-12-05)
EA, EB = 5.0, 5.0    # candidate strikes from EA s before to EB s after the curve's end (before the next clip)
ETH = 0.3            # end classifier threshold: below it the clip keeps the players' end
EPAD = 0.9           # clip end = chosen strike + EPAD s (the user's: ~0.6 s after the last strike; +0.3 s against early ends)


def end_snap_on():
    """BWEH_VISION_END_SNAP=0 keeps the players'-movement ends."""
    return os.environ.get("BWEH_VISION_END_SNAP", "1") != "0"


def load_hits(mid):
    H = np.load(ROOT / "work" / mid / "hits.npy")
    return H[H[:, 1] >= 6] if len(H) else H.reshape(0, 2)


def end_candidates(p, F, H, pts, t_off=0.0):
    """Strike sounds near each clip's end that may be OUR last strike: [(clip index, time, features)].
    Features: the strike (time to the curve's end, loudness, place in the window, spacing to its neighbours), how
    busy the sound is around it relative to the whole recording, the in-play curve and the players' foot / wrist
    speed and positions before and after it (our players stop moving after our last strike; a neighbour court's
    strike falls anywhere), and the same for the next two strikes. p / F frame 0 = t_off s; H = load_hits rows."""
    T = H[:, 0]
    if len(T) < 2:
        return []
    rate = len(T) / max(T[-1] - T[0], 1.0)

    def fw(a, b, cols, fn=np.nanmax):
        x = F[max(0, int((a - t_off) * FPS)):max(1, int((b - t_off) * FPS))][:, cols]
        x = x[np.isfinite(x)]
        return float(fn(x)) if len(x) else -1.0

    def pw(a, b):
        x = p[max(0, int((a - t_off) * FPS)):max(1, int((b - t_off) * FPS))]
        return float(x.mean()) if len(x) else 0.0

    out = []
    for i, (s, e, c) in enumerate(pts):
        nx = pts[i + 1][0] if i + 1 < len(pts) else e + 30
        ev_ = e - ENDP
        idx = np.nonzero((T >= max(s + 2.0, ev_ - EA)) & (T <= min(ev_ + EB, nx + 0.5)))[0]
        for r, j in enumerate(idx):
            h, db = T[j], H[j, 1]
            x = [h - ev_, db, db - H[idx, 1].max(), r - len(idx) + 1, h - T[j - 1] if j else 9,
                 T[j + 1] - h if j + 1 < len(T) else 9, rate,
                 np.sum((T > h + 0.2) & (T < h + 1.5)) / rate, np.sum((T > h + 0.2) & (T < h + 3.0)) / rate,
                 np.sum((T > h - 3) & (T < h - 0.2)) / rate,
                 pw(h - 1, h), pw(h, h + 1), pw(h + 1, h + 3), pw(h + 3, h + 5),
                 fw(h - 0.3, h + 0.4, [10]), fw(h - 0.3, h + 0.4, [11]),
                 fw(h - 0.3, h + 0.4, [8, 9]), fw(h + 0.5, h + 2, [8, 9]), fw(h + 2, h + 4, [8, 9]),
                 fw(h + 0.5, h + 2, [12], np.nanmean), fw(h + 2, h + 4, [12], np.nanmean),
                 fw(h - 2, h, [12], np.nanmean), h - s, c,
                 np.sum((T > h - 4) & (T < h - 0.2) & (H[:, 1] >= db - 3)),
                 fw(h - 0.3, h + 0.4, [10]) - fw(h - 0.3, h + 0.4, [11]),
                 fw(h + 0.5, h + 2.5, [13], np.nanmean), fw(h - 0.3, h + 0.4, [7]),
                 fw(h + 1, h + 3, [2], np.nanmean), fw(h + 1, h + 3, [3], np.nanmean)]
            for jj in (j + 1, j + 2):
                if jj < len(T):
                    g = T[jj]
                    x += [g - h, H[jj, 1], fw(g - 0.3, g + 0.4, [10]), fw(g - 0.3, g + 0.4, [11]), pw(g - 1, g)]
                else:
                    x += [9, 0, -1, -1, 0]
            out.append((i, float(h), x))
    return out


def snap_ends(pts, rows, prob, th=ETH, pad=EPAD):
    """Each clip ends at its likeliest last strike (+ pad) when the classifier is sure enough, else as it was."""
    pts = [list(x) for x in pts]
    best = {}
    for (i, h, _), q in zip(rows, prob):
        if q > th and (i not in best or q > best[i][1]):
            best[i] = (h, q)
    for i, (h, q) in best.items():
        pts[i][1] = h + pad
    for i in range(len(pts) - 1):
        pts[i][1] = min(pts[i][1], pts[i + 1][0] - 0.3)
    return [(s, e, c) for s, e, c in pts if e > s + 1.0], len(best)


def is_singles(F):
    """About two players on our court (median over frames that see anyone) and a singles model to use."""
    n = F[:, 0]
    n = n[np.isfinite(n) & (n > 0)]
    return bool(len(n)) and float(np.median(n)) <= 2.5 and SMODEL.exists() and         os.environ.get("BWEH_VISION_SINGLES", "1") != "0"


def cut(mid, start=None, log=print):
    """Vision-first clips [(start, end, conf)] for the whole recording (from start - 30 s when start is given)."""
    import serve_pose as sp
    import serve_cut
    serve_cut.ensure_court(mid)
    t0 = max(0.0, (start or 0.0) - 30.0)
    n_f, dt = sp.ensure_full(mid, 1, t0=t0, log=log)
    if n_f:
        log(f"full-match pose: {n_f} frames in {dt / 60:.1f} min", flush=True)
    P = sp.Pose(mid)
    k0, k1 = int(t0 * FPS), int(P.k.max()) + 1 if len(P.k) else int(t0 * FPS)
    if k1 <= k0:
        return []
    return _cut_spans(mid, P, [(k0, k1, t0)], log)


def _cut_spans(mid, P, spans, log=print):
    """Vision clips from the frame spans [(k0, k1[, serve search from t s])], each through the network on its own."""
    import pickle
    import serve_pose as sp
    single = is_singles(np.vstack([frame_features(P, q[0], q[1]) for q in spans]))
    if single:
        log("vision cut: singles (about two players on court): singles model", flush=True)
    model = load_model(SMODEL if single else MODEL)
    om = SOMODEL if single else OMODEL
    oclf = pickle.loads(om.read_bytes()) if om.exists() else None
    eclf = pickle.loads(EMODEL.read_bytes()) if end_snap_on() and EMODEL.exists() else None
    H = load_hits(mid) if eclf is not None else None
    out, n_ev, n_snap = [], 0, 0
    for q in spans:
        k0, k1 = q[0], q[1]
        F = frame_features(P, k0, k1, singles=single)
        p = inplay_curve(prep(F), model)
        ev = sp.serve_events(P, q[2] if len(q) > 2 else k0 / FPS, k1 / FPS)
        pts = segment(p, F, ev, t_off=k0 / FPS, oclf=oclf)
        n_ev += len(ev)
        if eclf is not None and pts:
            rows = end_candidates(p, F, H, pts, t_off=k0 / FPS)
            if rows:
                pts, n = snap_ends(pts, rows, eclf.predict_proba(np.array([x for _, _, x in rows], np.float64))[:, 1])
                n_snap += n
        out += pts
    log(f"vision cut: {len(out)} points from the players' movement ({n_ev} serves seen)", flush=True)
    if eclf is not None and out:
        log(f"vision cut: {n_snap} of {len(out)} ends moved to the last strike heard on our court", flush=True)
    return sorted(out)


# ---------------------------------------------------------------- is the rally still on? (2026-12-28)
STILL_ON = os.environ.get("CUTFIX_INPLAY", "1") == "1"      # on since 2026-12-28; 0 = as before
STILL_P = 0.6
_STILL = {}


def still_playing(mid, t, e):
    """The dead-ball rules (cutfix, cutfix2) want to end a clip at t instead of e: do the players still move like a rally
    just after t? The rules lose the ball on lobs and long rallies (8 matches: 21 of 30 such ends right, 8 chopped a live
    rally by 2-9 s); the in-play network told them apart: over 0.6 on 6 of the 8, 0.26 at most on the right ones.
    Needs pose from 8 s before t to 6 s after e only (~10 s on a graphics card, ~3 clips a match); not done without one."""
    if not STILL_ON:
        return False
    key = (mid, round(t, 1), round(e, 1))
    if key not in _STILL:
        _STILL[key] = False
        try:
            import gpu
            import serve_pose as sp
            if gpu.torch_gpu() or gpu.dml() or os.environ.get("POSE_CACHE_ONLY") == "1":
                a, b = max(0.0, t - 8.0), e + 6.0
                sp.ensure(mid, [(a, b)], log=False)
                k0, k1 = int(a * FPS), int(b * FPS)
                F = frame_features(sp.Pose(mid), k0, k1)
                single = is_singles(F)
                if single:
                    F = frame_features(sp.Pose(mid), k0, k1, singles=True)
                p = inplay_curve(prep(F), load_model(SMODEL if single else MODEL))
                i, j = int((t + 0.5) * FPS) - k0, int(min(t + 3.0, e) * FPS) - k0
                _STILL[key] = bool(np.mean(p[i:max(i + 1, j)]) > STILL_P)
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this)
            print(f"  still playing? not checked: {ex!r}", flush=True)
    return _STILL[key]


# ---------------------------------------------------------------- "Find more points" (2026-12-22): gaps only
# The points the sound misses leave an odd gap between its clips: longer than the time between two points, shorter
# than a change of ends. Held out on 8 matches, 22 of the 23 points vision added back sat in a 40-200 s gap, and those
# gaps are 20-40 % of a match, so tracking the players only there costs about a third of a full-match run.
GAP_MIN, GAP_MAX = 40.0, 200.0
GAP_MARGIN = 10.0       # s of the sound clips either side, so the network sees the play before and after the gap


def gap_windows(sound, g0=GAP_MIN, g1=GAP_MAX, mg=GAP_MARGIN):
    """[(t0, t1)] around the gaps between consecutive sound clips that are g0-g1 s long."""
    s = sorted(sound, key=lambda q: q[0])
    return [(max(0.0, s[i][1] - mg), s[i + 1][0] + mg) for i in range(len(s) - 1)
            if g0 <= s[i + 1][0] - s[i][1] <= g1]


def cut_gaps(mid, windows, log=print):
    """Vision clips inside the windows only: pose is computed (and cached) just there."""
    import serve_pose as sp
    import serve_cut
    if not windows:
        log("find more points: no odd gaps between the clips: nothing to look at", flush=True)
        return []
    serve_cut.ensure_court(mid)
    tot = sum(b - a for a, b in windows)
    log(f"find more points: tracking the players in {len(windows)} gaps ({tot / 60:.0f} min of video)", flush=True)
    glog = lambda m, **k: log(m.replace("full-match pose", "gap pose"), **k)   # keeps the job's step label
    for a, b in windows:
        sp.ensure_full(mid, 1, t0=a, t1=b, log=glog)
    P = sp.Pose(mid)
    spans = [(int(a * FPS), int(b * FPS)) for a, b in windows if b - a >= 5.0]
    return _cut_spans(mid, P, spans, log) if spans else []


# ---------------------------------------------------------------- sound cut + vision additions (2026-12-22)
# Quiet hitters (3277): some points have strikes too soft for the sound cutter, so it never proposes them. The vision
# cut sees the players play them. CUT_VISION_ADD=1 adds the vision clips no sound clip covers (within the match:
# between the first and last sound clip), when the in-play network is sure (conf >= ADD_THR). Held-out test on 8
# matches (vision = leave-one-match-out models): missed 38 -> 15, extras 20 -> 27 (docs/history.md 2026-12-22).
ADD_ON = os.environ.get("CUT_VISION_ADD", "0") == "1"
ADD_THR = float(os.environ.get("CUT_VISION_ADD_THR", "0.8"))
ADD_PAD = 2.0           # a vision clip within this many seconds of a sound clip is the same point, not a new one


def add_missing(sound, vis, thr=ADD_THR, pad=ADD_PAD, lo=None):
    """sound = [[s, e, p], ...] (the final sound cut), vis = [(s, e, conf), ...] -> (sound + added, added)."""
    if not sound:
        return list(sound), []
    lo = sound[0][0] if lo is None else max(lo, sound[0][0])
    hi = sound[-1][1]
    add = []
    for v in vis:
        a, b = float(v[0]), float(v[1])
        c = float(v[2]) if len(v) > 2 else 1.0
        if c < thr or a < lo or b > hi:
            continue
        if any(min(b, y) - max(a, x) > -pad for x, y, *_ in sound):
            continue
        add.append([a, b, c])
    return sorted(list(sound) + add, key=lambda q: q[0]), add
