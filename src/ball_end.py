"""When is the point over? Learned from the ball track against the user's cut ends.

    python ball_end.py [MATCH ...]        (default: every match with tracked clips; leave-one-match-out)

Per clip (the user's edit clips, tracked over [start - 2 s, end + 4 s] by ball_track.py) the track is cut into
0.2 s bins. Bin features (ball, plus audio strike counts unless BALL_END_AUDIO=0):
  - moving-ball fraction, mean/max speed (px/frame, 1080p px at 30 fps), mean image y, |court x| at ground level,
    whether the ball is over our court (court.py), number of y-direction reversals (hits/bounces)
  - the same over the past and future 1, 2 and 4 s (hindsight), and time since the clip's first moving ball.
Label: 1 while the user keeps the point (bin centre < end - 0.3 s), 0 after his cut (> end + 0.3 s).
The predicted end of a clip = the end of the last bin whose p(point) > T before p stays below T.
Reports the error vs the user's end (median, share > 1 s early, share > 3 s late) with leave-one-match-out.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import court as courtmod
from ball_events import clutter_cells, drop_clutter, link, moving_frames

ROOT = Path(__file__).resolve().parents[1]
BIN = 0.2
CTX = (1.0, 2.0, 4.0)
import os
SUB = os.environ.get("BALL_SUB", "")                    # "student" = tracks from the distilled student
AUDIO = os.environ.get("BALL_END_AUDIO", "1") == "1"   # 0 = ball only
BALL = os.environ.get("BALL_END_BALL", "1") == "1"     # 0 = audio only (baseline)
PLAYERS = os.environ.get("BALL_END_PLAYERS", "1") == "1"   # 0 = without the player-movement columns (A/B)
N_PLAY = 4


def load_players(mid):
    """YOLO person boxes on the 15 fps proxy (people.py): time, feet in court metres, box height. Players walking to the
    net, picking up balls or standing still after a point look different from players in a rally; the ball and the
    sound alone can't tell a last shot from a ball hit back to the server after the point (cutting v6, 2026-11-13)."""
    P = np.load(ROOT / "work" / mid / "people.npy")
    P = P[P[:, 5] > 0.3]
    c = courtmod.load(mid)
    feet = np.c_[(P[:, 1] + P[:, 3]) / 2 * 3.0, P[:, 4] * 3.0]          # proxy 640x360 -> 1080p
    cc = c.to_court(feet)
    on = (np.abs(cc[:, 0]) < courtmod.HW + 3) & (np.abs(cc[:, 1]) < courtmod.HL + 5)
    return {"t": P[on, 0] / 15.0, "x": cc[on, 0], "y": cc[on, 1]}


def player_bins(pp, edges):
    """Per bin: players on court, mean |distance from the net|, median speed (m/s, nearest-neighbour matching between
    consecutive frames), share of players within 3 m of the net."""
    out = np.zeros((len(edges), N_PLAY))
    if pp is None:
        return out
    lo, hi = edges[0] - 0.5, edges[-1] + 0.5
    m = (pp["t"] >= lo) & (pp["t"] <= hi)
    t, x, y = pp["t"][m], pp["x"][m], pp["y"][m]
    if not len(t):
        return out
    ft = np.unique(t)
    spd_t, spd_v = [], []
    for a, b in zip(ft[:-1], ft[1:]):
        if b - a > 0.3:
            continue
        A = np.c_[x[t == a], y[t == a]]; B = np.c_[x[t == b], y[t == b]]
        if len(A) and len(B):
            d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
            spd_t.append(b); spd_v.append(np.median(d) / (b - a))
    spd_t, spd_v = np.array(spd_t), np.array(spd_v)
    w = edges[1] - edges[0] if len(edges) > 1 else BIN
    for j, e0 in enumerate(edges):
        k = (t >= e0) & (t < e0 + w)
        if k.any():
            n_fr = max(1, len(np.unique(t[k])))
            out[j, 0] = k.sum() / n_fr
            out[j, 1] = np.abs(y[k]).mean()
            out[j, 3] = (np.abs(y[k]) < 3.0).mean()
        ks = (spd_t >= e0) & (spd_t < e0 + w)
        if ks.any():
            out[j, 2] = np.median(spd_v[ks])
    return out


def clip_bins(mid, k, court, hits=None, cells=None, pp=None):
    d = np.load(ROOT / "work" / "ball" / mid / SUB / f"gt_{k:04d}.npz")
    t, blobs, (s, e) = d["t"], drop_clutter(d["blobs"], cells), d["clip"]
    X, centre, a_end = window_bins(t, blobs, court, hits, s, pp)
    y = np.where(centre < e - 0.3, 1, np.where(centre > e + 0.3, 0, -1))
    return X, y, centre, s, e


def window_bins(t, blobs, court, hits, s, pp=None, players=None):
    """Features for one window that starts ~2 s before the serve (s). Returns X, bin centres, audio end."""
    # Anchor on the AUDIO end (what autocut has on a new match), never on the user's end: the window stops 3 s after the
    # last audio strike (or at the tracked end, e + 4). Otherwise the truncated "future" features would reveal e.
    a_end = t[-1] - 4.0
    if hits is not None:
        hh = hits[(hits[:, 0] >= s - 0.5) & (hits[:, 0] <= t[-1]) & (hits[:, 1] >= -6.0)]
        if len(hh):
            a_end = hh[-1, 0]
    keep = t <= min(t[-1], a_end + 3.0)
    t, blobs = t[keep], blobs[keep]
    tracks = link(t, blobs)
    mv = moving_frames(tracks)                       # t, x, y, speed
    edges = np.arange(t[0], t[-1], BIN)
    n = len(edges)
    base = np.zeros((n, 9))
    if len(mv) and BALL:
        cx = np.abs(court.to_court(mv[:, 1:3])[:, 0])
        over = court.inside(mv[:, 1:3], margin=1.5)
        vy = np.sign(np.gradient(mv[:, 2])) if len(mv) > 2 else np.zeros(len(mv))
        rev = np.r_[0, (np.diff(vy) != 0).astype(float)]
        b = np.clip(((mv[:, 0] - t[0]) / BIN).astype(int), 0, n - 1)
        frames_per_bin = BIN * 30
        for j in range(n):
            m = b == j
            if m.any():
                base[j, :7] = (m.sum() / frames_per_bin, mv[m, 3].mean(), mv[m, 3].max(), mv[m, 2].mean() / 1080,
                           np.median(cx[m]), over[m].mean(), rev[m].sum())
    if hits is not None and AUDIO:                   # audio strikes: dB relative to the match's 90th percentile
        hb = ((hits[:, 0] - t[0]) / BIN).astype(int)
        ok = (hb >= 0) & (hb < n)
        for col, thr in ((7, -6.0), (8, 0.0)):
            m = ok & (hits[:, 1] >= thr)
            np.add.at(base[:, col], hb[m], 1.0)
    if PLAYERS if players is None else players:
        base = np.hstack([base, player_bins(pp, edges)])
    feats = [base]
    for w in CTX:
        k_ = int(round(w / BIN))
        cs = np.vstack([np.zeros((1, base.shape[1])), np.cumsum(base, 0)])
        idx = np.arange(n)
        past = (cs[idx + 1] - cs[np.maximum(idx + 1 - k_, 0)]) / k_
        fut = (cs[np.minimum(idx + 1 + k_, n)] - cs[idx + 1]) / k_
        feats += [past, fut]
    first = mv[0, 0] if len(mv) else t[0]
    centre = edges + BIN / 2
    feats.append((centre - first)[:, None])
    feats.append((centre - a_end)[:, None])
    return np.hstack(feats), centre, a_end


def dataset(mid):
    c = courtmod.load(mid)
    hits = match_hits(mid)
    files = sorted((ROOT / "work" / "ball" / mid / SUB).glob("gt_*.npz"))
    cells = clutter_cells(mid, "gt", sub=SUB)
    pp = load_players(mid) if PLAYERS else None
    return [clip_bins(mid, int(f.stem.split("_")[1]), c, hits, cells, pp) for f in files]


def predict_end(p, centre, s, T=0.5):
    """end of the last run of bins with p > T that starts before... simply: last bin with p > T."""
    on = np.nonzero(p > T)[0]
    if not len(on):
        return np.nan
    return centre[on[-1]] + BIN / 2


def match_hits(mid):
    hits = np.load(ROOT / "work" / mid / "hits.npy")
    return np.c_[hits[:, 0], hits[:, 1] - np.percentile(hits[:, 1], 90)]


def train_final(mids):
    import pickle
    X, y = [], []
    for m in mids:
        for c in dataset(m):
            X.append(c[0][c[1] >= 0]); y.append(c[1][c[1] >= 0])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(np.vstack(X), np.concatenate(y))
    (ROOT / "work" / "ball" / "end_model.pkl").write_bytes(pickle.dumps({"clf": clf, "mids": mids, "players": PLAYERS}))
    print("saved work/ball/end_model.pkl, trained on", mids)


def end_for_window(clf, t, blobs, court, hits, s, pp=None, players=False):
    """Predicted end of the point in a tracked window [s - 2, last strike + 3+]; NaN if the model never says 'in'.
    players: the model was trained with the player columns (end_model.pkl "players"); pp = load_players(mid)."""
    X, centre, a_end = window_bins(t, blobs, court, hits, s, pp, players)
    return predict_end(clf.predict_proba(X)[:, 1], centre, s), a_end


def main():
    if sys.argv[1:2] == ["final"]:
        train_final(sys.argv[2:]); return
    mids = sys.argv[1:] or [p.name for p in (ROOT / "work" / "ball").iterdir()
                            if p.is_dir() and p.name.isdigit() and any(p.glob("gt_*.npz"))]
    data = {m: dataset(m) for m in mids}
    for m in mids:
        print(m, len(data[m]), "clips")
    errs = {}
    for test in mids:
        train = [c for m in mids if m != test for c in data[m]]
        if not train:      # one match only: 2-fold by time inside it
            half = len(data[test]) // 2
            folds = [(data[test][half:], data[test][:half]), (data[test][:half], data[test][half:])]
        else:
            folds = [(train, data[test])]
        e_ = []
        for tr, te in folds:
            X = np.vstack([c[0] for c in tr]); y = np.concatenate([c[1] for c in tr])
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(X[y >= 0], y[y >= 0])
            for X_, y_, centre, s, e in te:
                pe = predict_end(clf.predict_proba(X_)[:, 1], centre, s)
                e_.append(pe - e)
        errs[test] = np.array(e_)
        a = errs[test][np.isfinite(errs[test])]
        print(f"{test}: n={len(a)} median {np.median(a):+.2f} s | >1 s early {np.mean(a < -1):.0%} | "
              f">3 s late {np.mean(a > 3):.0%} | |err|<1 s {np.mean(np.abs(a) < 1):.0%}")
    a = np.concatenate([v[np.isfinite(v)] for v in errs.values()])
    print(f"ALL: n={len(a)} median {np.median(a):+.2f} s | >1 s early {np.mean(a < -1):.0%} | >3 s late "
          f"{np.mean(a > 3):.0%} | |err|<1 s {np.mean(np.abs(a) < 1):.0%}")
    np.save(ROOT / "work" / "ball" / "end_errors.npy", errs, allow_pickle=True)


if __name__ == "__main__":
    main()
