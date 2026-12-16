"""Visual "point is over" detector (2026-11-24): when did the rally end, judged like a player sees it, with NO audio.

Why: the cutter's end model (ball_end.py) leans on the time of the last loud sound, so on windy 3274 clips run 4-9 s
past the point (balls hit back, wind); the who-won cues and the rally reader then read post-point balls in that tail
(docs/whowon_why_3274.md category A).

    python vis_end.py build                  # per clip features -> work/vis_end/<domain>_<id>.pkl
    python vis_end.py eval [--players-only]  # leave-one-match-out end error vs the user's ends + mark times
    VIS_PL=full python vis_end.py final      # train on all 5 matches -> work/vis_end/model_full.pkl (the app's model)
    python vis_end.py cut TAG_IN TAG_OUT     # offline A/B: pull back late ends of output/<id>/points_<TAG_IN>.csv
                                             # (LOMO models) -> output/<id>/points_<TAG_OUT>.csv, then ab_cut.py

Per 0.2 s bin of a clip [s - 1, e + 1]:
  players (YOLO boxes on the 15 fps proxy, work/<id>/people.npy, feet in court metres of that stretch's court fit):
    on-court count, median / max speed (nearest-neighbour matching between detection frames), near-half and far-half
    median speed, mean distance from the net, share within 3 m of the net, share behind a baseline / off the court,
    spread of the players (std of x, y); a rally = 4 players spread out and moving fast at both ends, a dead ball =
    slow walking, players gathering, going to the net / fence for a ball.
  ball (2D tracks of whatever detector ran on the clip; clutter removed): moving-ball fraction, mean / max speed,
    over-the-court fraction, image-y reversals, net crossings of the fast ball (sign change of its ground y within
    the doubles width).
  + the same averaged over the past / next 1, 2 and 4 s, + time since the clip start. No audio at all.
Label: in play while the bin is before the user's end - 0.4 s (and after his start), dead after his end + 0.4 s.
End of the rally = end of the last bin with p(in play) > 0.5 ("last") or start of the first run of p < LO lasting
>= GAP s after s + 2 ("first dead run"); both reported.

Domains: "cut" = autocut clips (points_cfy2.csv) with the student ball tracks the cutter has (work/ball/<id>/student/
auto_*.npz); "ww" = the who-won clips (work/<id>/winner_labels.csv) with the fine-tuned WASB tracks the rally reader
uses (work/ball/<id>/ftT|ft/labels_*.npz).
"""
import csv
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "vis_end"
MIDS = ["3207", "3268", "3272", "3273", "3274"]
BIN = 0.2
CTX = (1.0, 2.0, 4.0)
N_PL, N_BA = 11, 6
XMARG = float(os.environ.get("VIS_XMARG", "1.5"))   # m beyond the doubles sideline: neighbour courts' players start ~3-4 m out
# player input (2026-11-24 "full-res players"): "proxy" = YOLOv8m boxes on the 640x360 proxy (people.npy, the first
# version); "full" = YOLO11x-pose tracks at 15 fps on the 1080p video (track_full.py -> work/<id>/players15.pkl).
# VIS_CAMB=1 (with full): 3274's far players from camera B where it saw them (track_full.fused).
PL_SRC = os.environ.get("VIS_PL", "proxy")
CAMB = os.environ.get("VIS_CAMB") == "1"
SUF = "" if PL_SRC == "proxy" else ("full_" + ("B_" if CAMB else ""))
N_PL2 = 27
if PL_SRC == "full":
    N_PL = N_PL2


# ------------------------------------------------------------------ inputs

def greg_clips(mid):
    import ab_cut
    return ab_cut.gt_of(mid)


_PEOPLE = {}


def people(mid):
    if mid not in _PEOPLE:
        P = np.load(ROOT / "work" / mid / "people.npy")
        P = P[P[:, 5] > 0.3]
        _PEOPLE[mid] = (P[:, 0] / 15.0, P)
    return _PEOPLE[mid]


def player_rows(mid, t0, t1):
    """per detection frame in [t0, t1]: (t, feet x, y in court metres) on / near the court."""
    import court as courtmod
    tt, P = people(mid)
    a, b = np.searchsorted(tt, [t0, t1])
    if b <= a:
        return np.zeros((0, 3))
    c = courtmod.load(mid, (t0 + t1) / 2)
    Q = P[a:b]
    cc = c.to_court(np.c_[(Q[:, 1] + Q[:, 3]) / 2 * 3.0, Q[:, 4] * 3.0])
    on = (np.abs(cc[:, 0]) < courtmod.HW + XMARG) & (np.abs(cc[:, 1]) < courtmod.HL + 6)
    return np.c_[tt[a:b][on], cc[on]]


def player_bins(R, edges):
    import court as courtmod
    out = np.zeros((len(edges), N_PL))
    if not len(R):
        return out
    ft = np.unique(R[:, 0])
    sp = []          # (t, speeds per player, y)
    for a, b in zip(ft[:-1], ft[1:]):
        if b - a > 0.3:
            continue
        A, B = R[R[:, 0] == a, 1:], R[R[:, 0] == b, 1:]
        if len(A) and len(B):
            d = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1) / (b - a)
            d = np.minimum(d, 9.0)       # identity swaps
            for v, y in zip(d, B[:, 1]):
                sp.append((b, v, y))
    sp = np.array(sp) if sp else np.zeros((0, 3))
    for j, e0 in enumerate(edges):
        e1 = e0 + BIN + 0.14                       # detections come every 0.133 s
        k = (R[:, 0] >= e0 - 0.07) & (R[:, 0] < e1)
        if k.any():
            x, y = R[k, 1], R[k, 2]
            nf = max(1, len(np.unique(R[k, 0])))
            out[j, 0] = k.sum() / nf
            out[j, 3] = np.abs(y).mean()
            out[j, 4] = (np.abs(y) < 3.0).mean()
            out[j, 5] = ((np.abs(y) > courtmod.HL + 0.5) | (np.abs(x) > courtmod.HW + 0.5)).mean()
            out[j, 6] = x.std(); out[j, 7] = y.std()
            out[j, 10] = 1.0
        if len(sp):
            m = (sp[:, 0] >= e0 - 0.07) & (sp[:, 0] < e1)
            if m.any():
                v = sp[m, 1]
                out[j, 1] = np.median(v); out[j, 2] = np.percentile(v, 90)
                nn, ff = m & (sp[:, 2] < 0), m & (sp[:, 2] >= 0)
                out[j, 8] = np.median(sp[nn, 1]) if nn.any() else 0.0
                out[j, 9] = np.median(sp[ff, 1]) if ff.any() else 0.0
    return out


def _slot_frames(A):
    """one track slot (rows of track_full.detections) -> t, x, y, speed, vx, vy, accel + pose cues, smoothed."""
    from scipy.ndimage import median_filter
    A = A[np.argsort(A[:, 0])]
    t = A[:, 0]
    x = median_filter(A[:, 1], 5, mode="nearest"); y = median_filter(A[:, 2], 5, mode="nearest")
    if len(t) >= 3:
        vx = np.gradient(x, t); vy = np.gradient(y, t)
        gap = np.r_[np.diff(t), 1.0] > 0.4
        vx[gap] = 0; vy[gap] = 0
        vx = np.clip(median_filter(vx, 3, mode="nearest"), -10, 10); vy = np.clip(median_filter(vy, 3, mode="nearest"), -10, 10)
        sp = np.hypot(vx, vy)
        ac = np.minimum(np.hypot(np.gradient(vx, t), np.gradient(vy, t)), 40.0)
    else:
        vx = vy = sp = ac = np.zeros(len(t))
    return dict(t=t, x=x, y=y, sp=sp, vx=vx, vy=vy, ac=ac, knee=A[:, 5], stance=A[:, 6], wrist=A[:, 7], lean=A[:, 8],
                facing=A[:, 9], nose=A[:, 10])


def player_bins_full(mid, t0, t1, edges):
    """N_PL2 per bin from the 4 tracked players (2 near slots, 2 far)."""
    import court as courtmod
    import track_full
    out = np.zeros((len(edges), N_PL2))
    S = [_slot_frames(A) for A in track_full.slots_in(mid, t0, t1, CAMB) if len(A)]
    nb = len(edges)
    per = []          # per slot: dict of per-bin means (nan where absent)
    for d in S:
        b = np.floor((d["t"] - edges[0]) / BIN).astype(int)
        ok = (b >= 0) & (b < nb)
        cnt = np.bincount(b[ok], minlength=nb).astype(float)
        def mean(v):
            v = np.asarray(v, float)[ok]; g = np.isfinite(v)
            n = np.bincount(b[ok][g], minlength=nb); s_ = np.bincount(b[ok][g], weights=v[g], minlength=nb)
            return np.where(n > 0, s_ / np.maximum(n, 1), np.nan)
        side = np.where(np.nanmedian(d["y"]) > 0, 1, 0)
        r = {k: mean(d[k]) for k in ("x", "y", "sp", "ac", "knee", "stance", "wrist", "lean", "facing", "nose")}
        r["out"] = mean(np.sign(d["x"]) * d["vx"])                 # moving out towards the side fence / bench
        r["tonet"] = mean(-np.sign(d["y"]) * d["vy"])               # moving towards the net
        r["present"] = cnt > 0; r["far"] = side
        per.append(r)
    if not per:
        return out
    def stack(k):
        return np.vstack([r[k] for r in per])          # slots x bins
    pres = stack("present").astype(bool)
    sp = np.where(pres, stack("sp"), np.nan)
    far = np.array([r["far"] for r in per])
    y, x = stack("y"), stack("x")
    knee, stance = stack("knee"), stack("stance")
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        n = pres.sum(0)
        srt = -np.sort(-np.nan_to_num(sp, nan=-1), 0)
        out[:, 0] = n
        out[:, 1] = np.maximum(srt[0], 0)
        out[:, 2] = np.maximum(srt[1], 0) if len(srt) > 1 else 0
        out[:, 3] = np.nanmean(sp, 0)
        out[:, 4] = np.nanmin(sp, 0)
        out[:, 5] = np.nanmean(sp[far == 0], 0) if (far == 0).any() else np.nan
        out[:, 6] = np.nanmean(sp[far == 1], 0) if (far == 1).any() else np.nan
        out[:, 7] = (sp > 2.5).sum(0); out[:, 8] = (sp < 0.4).sum(0); out[:, 9] = ((sp >= 0.4) & (sp < 2.0)).sum(0)
        out[:, 10] = np.nanmean(np.abs(y), 0); out[:, 11] = (np.abs(y) < 3.5).sum(0)
        out[:, 12] = ((np.abs(x) > courtmod.HW + 0.3) | (np.abs(y) > courtmod.HL + 1.5)).sum(0)
        out[:, 13] = np.nanstd(x, 0); out[:, 14] = np.nanstd(y, 0)
        out[:, 15] = np.nanmean(knee, 0); out[:, 16] = ((knee < 160) & (stance > 0.9)).sum(0)
        fc = stack("facing")
        out[:, 17] = np.nanmean(fc, 0); out[:, 18] = (fc < -0.3).sum(0)
        out[:, 19] = np.nanmean(stack("nose"), 0)
        lean, wrist = stack("lean"), stack("wrist")
        out[:, 20] = ((lean > 40) | (wrist < -1.3)).sum(0)
        out[:, 21] = np.nanmean(wrist, 0)
        out[:, 22] = np.nanmean(stack("out"), 0); out[:, 23] = np.nanmean(stack("tonet"), 0)
        out[:, 24] = np.nanmax(np.where(pres, stack("ac"), np.nan), 0)
        out[:, 25] = np.nanmean(lean, 0)
        out[:, 26] = (n > 0).astype(float)
    return np.nan_to_num(out)


def ball_bins(t, blobs, court, edges):
    from ball_events import link, moving_frames
    out = np.zeros((len(edges), N_BA))
    if t is None or len(t) < 10:
        return out
    mv = moving_frames(link(t, blobs))
    if not len(mv):
        return out
    gc = court.to_court(mv[:, 1:3])
    over = court.inside(mv[:, 1:3], margin=1.5)
    vy = np.sign(np.gradient(mv[:, 2])) if len(mv) > 2 else np.zeros(len(mv))
    rev = np.r_[0, (np.diff(vy) != 0).astype(float)]
    fast = mv[:, 3] > 6.0
    cross = np.r_[0, ((np.sign(gc[1:, 1]) != np.sign(gc[:-1, 1])) & fast[1:] & (np.abs(gc[1:, 0]) < 6.5)
                      & (np.diff(mv[:, 0]) < 0.2)).astype(float)]
    b = np.floor((mv[:, 0] - edges[0]) / BIN).astype(int)
    for j in range(len(edges)):
        m = b == j
        if m.any():
            out[j] = (m.sum() / (BIN * 30), mv[m, 3].mean(), mv[m, 3].max(), over[m].mean(), rev[m].sum(), cross[m].sum())
    return out


def window(base):
    n = len(base)
    feats = [base]
    cs = np.vstack([np.zeros((1, base.shape[1])), np.cumsum(base, 0)])
    idx = np.arange(n)
    for w in CTX:
        k = int(round(w / BIN))
        past = (cs[idx + 1] - cs[np.maximum(idx + 1 - k, 0)]) / k
        fut = (cs[np.minimum(idx + 1 + k, n)] - cs[idx + 1]) / k
        feats += [past, fut]
    return np.hstack(feats)


POST, PAD = 6.0, 4.0      # bins up to e + POST are scored; features are computed PAD s further so the "future" context
                          # never sees the window edge (else the model learns where the clip ends = the audio end)


def clip_features(mid, s, e, t, blobs, upto=None, pl_src=None):
    import court as courtmod
    pl_src = pl_src or PL_SRC
    t0, t1 = s - 1.0, (upto if upto is not None else e + POST) + PAD
    edges = np.arange(t0, t1, BIN)
    pl = (player_bins_full(mid, t0 - 0.5, t1 + 0.5, edges) if pl_src == "full"
          else player_bins(player_rows(mid, t0 - 0.5, t1 + 0.5), edges))
    ba = ball_bins(t, blobs, courtmod.load(mid, (s + e) / 2), edges)
    if t is not None and len(t):                 # beyond the tracked range the ball columns are unknown, not "no ball"
        ba[(edges < t[0]) | (edges + BIN > t[-1])] = np.nan
    else:
        ba[:] = np.nan
    centre = edges + BIN / 2
    tracked = np.isfinite(ba[:, 0]).astype(float)[:, None]
    def since(flag):              # s since the last bin where flag held (capped 10 s)
        out, last = np.zeros(len(flag)), -np.inf
        for i, f in enumerate(flag):
            if f:
                last = centre[i]
            out[i] = min(10.0, centre[i] - last)
        return out
    bz = np.nan_to_num(ba)
    extra = np.c_[since(bz[:, 5] > 0), since((bz[:, 2] > 8.0) & (bz[:, 3] > 0.5)),
                  since((pl[:, 1] if pl_src == "full" else pl[:, 2]) > 3.5)]
    X = np.hstack([window(pl), window(bz), tracked, (centre - s)[:, None], extra])
    keep = centre < t1 - PAD
    return X[keep], centre[keep]


# ------------------------------------------------------------------ datasets

def _iou_match(clips, gt):
    """for each clip: the user clip it matches (ab_cut matching: most overlap, IoU >= 0.3, used once) or None."""
    out, used = [None] * len(clips), set()
    for g in gt:
        ov = [max(0.0, min(g[1], p[1]) - max(g[0], p[0])) for p in clips]
        if not clips:
            break
        j = int(np.argmax(ov))
        if ov[j] <= 0:
            continue
        iou = ov[j] / (max(g[1], clips[j][1]) - min(g[0], clips[j][0]))
        if iou >= 0.3 and j not in used:
            used.add(j); out[j] = g
    return out


_AUTO = {}


def auto_track(mid, s, e):
    """student ball frames over [s - 1, e + 1] from the cutter's cached windows (union of overlapping windows)."""
    from ball_events import clutter_cells, drop_clutter
    if mid not in _AUTO:
        W = []
        sub = __import__("ballstack").name()
        for f in glob.glob(str(ROOT / "work" / "ball" / mid / sub / "auto_*.npz")):
            z = np.load(f)
            if len(z["t"]):
                W.append((float(z["t"][0]), float(z["t"][-1]), f))
        _AUTO[mid] = (sorted(W), clutter_cells(mid, "auto", sub=sub))
    W, cells = _AUTO[mid]
    T, B = [], []
    for a, b, f in W:
        if b > s - 1 and a < e + 1:
            z = np.load(f)
            T.append(z["t"]); B.append(drop_clutter(z["blobs"], cells))
    if not T:
        return None, None
    t = np.concatenate(T); bl = np.concatenate(B)
    o = np.argsort(t, kind="stable"); t, bl = t[o], bl[o]
    keep = np.r_[True, np.diff(t) > 0.01]
    return t[keep], bl[keep]


def ww_track(mid, r):
    import dead_ball as db
    from ball_events import clutter_cells, drop_clutter
    tagA, _ = db.tags(mid)
    sub = "ftT" if tagA.startswith("ftT") else "ft"
    f = ROOT / "work" / "ball" / mid / sub / f"labels_{r:04d}.npz"
    if not f.exists():
        return None, None
    z = np.load(f)
    return z["t"], drop_clutter(z["blobs"], clutter_cells(mid, "labels", sub=sub))


def build(mid, domain):
    gt = greg_clips(mid)
    if domain == "cut":
        clips = [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(ROOT / "output" / mid / "points_cfy2.csv"))]
    else:
        clips = [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv"))]
    match = _iou_match(clips, gt)
    gs = np.array([g[0] for g in gt])
    recs = []
    for k, (s, e) in enumerate(clips):
        t, bl = auto_track(mid, s, e) if domain == "cut" else ww_track(mid, k)
        nxt = clips[k + 1][0] if k + 1 < len(clips) else np.inf
        upto = min(e + POST, max(e, nxt - 0.5))
        X, centre = clip_features(mid, s, e, t, bl, upto)
        g = match[k]
        y = np.full(len(centre), -1, np.int8)
        if g is not None:
            later = gs[gs > g[0] + 0.5]
            stop = later[0] - 1.0 if len(later) else np.inf        # The user's next point: not "dead" any more
            y[(centre < g[1] - 0.4) & (centre > g[0])] = 1
            y[(centre > g[1] + 0.4) & (centre < stop)] = 0
        recs.append(dict(k=k, s=s, e=e, g=g, X=X.astype(np.float32), c=centre, y=y, has_ball=t is not None))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{domain}_{SUF}{mid}.pkl").write_bytes(pickle.dumps(recs))
    print(mid, domain, len(recs), "clips,", sum(r["g"] is not None for r in recs), "matched", flush=True)


# ------------------------------------------------------------------ model + end rule

LO, GAP = 0.3, 2.0


def cols(players_only):
    n = N_PL * 7
    return list(range(n)) + [n + N_BA * 7 + 1, n + N_BA * 7 + 4] if players_only else None


def fit(recs, players_only=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    c = cols(players_only)
    X = np.vstack([r["X"][r["y"] >= 0] for r in recs]); y = np.concatenate([r["y"][r["y"] >= 0] for r in recs])
    if c is not None:
        X = X[:, c]
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(X, y)


def curve(clf, r, players_only=False):
    c = cols(players_only)
    X = r["X"] if c is None else r["X"][:, c]
    return clf.predict_proba(X)[:, 1]


def end_last(p, c, s):
    on = np.nonzero((p > 0.5) & (c > s))[0]
    return float(c[on[-1]] + BIN / 2) if len(on) else np.nan


def end_first_dead(p, c, s, lo=LO, gap=GAP):
    low = (p < lo) & (c > s + 2.0)
    i, n = 0, len(p)
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if c[j - 1] - c[i] + BIN >= gap or j == n:
                return float(c[i] - BIN / 2)
            i = j
        else:
            i += 1
    return np.nan


def fname(domain, m):
    suf = SUF
    if CAMB and m[:4] != "3274":
        suf = "full_"                 # camera B exists only for 3274
    return OUT / f"{domain}_{suf}{m}.pkl"


def load_recs(domain, m):
    return pickle.loads(fname(domain, m).read_bytes())


def lomo_curves(domain, players_only=False, mids=MIDS):
    D = {m: load_recs(domain, m) for m in mids}
    for m in mids:
        clf = fit([r for k in mids if k != m for r in D[k]], players_only)
        for r in D[m]:
            r["p"] = curve(clf, r, players_only)
    return D


def marks(mid):
    """{clip index of output/<id>/points.csv: mark time (raw view)} from score.json mark_times + the app log."""
    out = {}
    f = ROOT / "work" / mid / "mark_times_log.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            out[int(k)] = v["t_raw_view"]
    try:
        for k, v in (json.loads((ROOT / "output" / mid / "score.json").read_text()).get("mark_times") or {}).items():
            if v.get("playing"):
                out[int(k)] = float(v["t"])
    except Exception:
        pass
    return out


def stats(err):
    a = np.asarray([x for x in err if np.isfinite(x)])
    if not len(a):
        return "-"
    return (f"n {len(a)}: median {np.median(a):+.2f} s, |err| median {np.median(np.abs(a)):.2f}, "
            f"<1 s {np.mean(np.abs(a) < 1):.0%}, >1 s early {np.mean(a < -1):.0%}, >3 s late {np.mean(a > 3):.0%}")


def evaluate(domain, players_only=False, tail=0.0):
    D = lomo_curves(domain, players_only)
    for m in MIDS:
        R = [r for r in D[m] if r["g"] is not None]
        eb = [r["e"] - r["g"][1] for r in R]
        el = [end_last(r["p"], r["c"], r["s"]) + tail - r["g"][1] for r in R]
        ef = [end_first_dead(r["p"], r["c"], r["s"]) + tail - r["g"][1] for r in R]
        print(f"{m} {domain}: clip end      {stats(eb)}")
        print(f"{m} {domain}: vis last      {stats(el)}")
        print(f"{m} {domain}: vis dead run  {stats(ef)}")
    return D


# ------------------------------------------------------------------ app: the rally reader's window (adopted 2026-11-25)
MODEL_FULL = OUT / "model_full.pkl"
READER_MARGIN, READER_GAP = 2.0, 3.0    # the window stated in advance (history 2026-11-24): vis end + 2 s, only when
                                        # that is > 3 s before the clip end; rule "last"


def final_full():
    """Train the detector on every labelled clip of the 5 matches (full-res players, camera A only, cut + who-won
    clips) -> work/vis_end/model_full.pkl, used by reader_ends()."""
    assert PL_SRC == "full" and not CAMB, "run with VIS_PL=full (and no VIS_CAMB)"
    recs = [r for d in ("cut", "ww") for m in MIDS if fname(d, m).exists() for r in load_recs(d, m)]
    clf = fit(recs)
    MODEL_FULL.write_bytes(pickle.dumps({"clf": clf, "n_pl": N_PL2, "n_recs": len(recs), "mids": MIDS}))
    print("model_full:", len(recs), "clips")


def reader_ends(mid, clips, kind="auto"):
    """Visual end of each clip (None where unknown) from work/<id>/players15.pkl (track_full.py) + the rally
    reader's own ball tracks (work/ball/<id>/rr/<kind>_<k>.npz). None when the tracks or the model are missing."""
    from ball_events import clutter_cells, drop_clutter
    if not MODEL_FULL.exists() or not (ROOT / "work" / mid / "players15.pkl").exists():
        return None
    clf = pickle.loads(MODEL_FULL.read_bytes())["clf"]
    d = ROOT / "work" / "ball" / mid / "rr"
    cells = clutter_cells(mid, kind, sub="rr")
    out = []
    for k, (s, e) in enumerate(clips):
        f = d / f"{kind}_{k:04d}.npz"
        t = bl = None
        if f.exists():
            z = np.load(f)
            t, bl = z["t"], drop_clutter(z["blobs"], cells)
        nxt = clips[k + 1][0] if k + 1 < len(clips) else np.inf
        X, c = clip_features(mid, s, e, t, bl, min(e + POST, max(e, nxt - 0.5)), pl_src="full")
        ev = end_last(clf.predict_proba(X)[:, 1], c, s) if len(X) else np.nan
        out.append(float(ev) if np.isfinite(ev) else None)
    return out


def cut_ab(tag_in, tag_out, rule="last", margin=1.0, min_gap=2.0, check_ball=True, write=True, D=None):
    """Offline cut A/B input: pull back late ends of output/<id>/points_<tag_in>.csv (the clips the "cut" records were
    built on) to vis end + margin when that is > min_gap s before the clip end and no fast ball / net crossing is
    tracked in between. Models leave one group out (3274 split in its two halves as ab_cut's 3274a / 3274b)."""
    import ab_cut
    if D is None:
        D = {m: load_recs("cut", m) for m in MIDS}
    groups = {}
    for m in MIDS:
        for r in D[m]:
            g = m if m != "3274" else ("3274a" if r["s"] < ab_cut.SPLIT_3274 else "3274b")
            groups.setdefault(g, []).append((m, r))
    for g, R in groups.items():
        if "p" in R[0][1] and R[0][1].get("_g") == g:
            continue
        clf = fit([r for h, RR in groups.items() if h != g for _, r in RR])
        for _, r in R:
            r["p"] = curve(clf, r); r["_g"] = g
    nb = N_PL * 7
    out = {}
    for m in MIDS:
        rows = list(csv.DictReader(open(ROOT / "output" / m / f"points_{tag_in}.csv")))
        assert len(rows) == len(D[m])
        n_moved = 0
        for row, r in zip(rows, D[m]):
            ev = end_last(r["p"], r["c"], r["s"]) if rule == "last" else end_first_dead(r["p"], r["c"], r["s"])
            if not np.isfinite(ev):
                continue
            ne = ev + margin
            if r["e"] - ne <= min_gap:
                continue
            if check_ball:
                bz = np.nan_to_num(r["X"][:, nb:nb + N_BA])
                k = (r["c"] > ev) & (r["c"] < r["e"])
                if ((bz[k, 5] > 0) | ((bz[k, 2] > 8.0) & (bz[k, 3] > 0.5))).any():
                    continue
            row["end_s"] = f"{ne:.3f}"; n_moved += 1
        out[m] = n_moved
        if write:
            with open(ROOT / "output" / m / f"points_{tag_out}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return out


def main():
    cmd = sys.argv[1]
    po = "--players-only" in sys.argv
    if cmd == "build":
        doms = [a for a in sys.argv[2:] if a in ("cut", "ww")] or ["cut", "ww"]
        mids = [a for a in sys.argv[2:] if a.isdigit()] or MIDS
        for d in doms:
            for m in mids:
                if d == "ww" and not (ROOT / "work" / m / "winner_labels.csv").exists():
                    continue
                build(m, d)
    elif cmd == "final":
        final_full()
    elif cmd == "cut":
        rule = os.environ.get("VIS_RULE", "last")
        print(cut_ab(sys.argv[2], sys.argv[3], rule, float(os.environ.get("VIS_MARGIN", "1.0")),
                     float(os.environ.get("VIS_GAP", "2.0"))))
    elif cmd == "eval":
        evaluate(sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in ("cut", "ww") else "cut", po)


if __name__ == "__main__":
    main()
