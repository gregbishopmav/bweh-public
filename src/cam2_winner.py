"""Does camera B help who-won? (2026-11-22, the user's first two-camera match 3274, scored blind)

    python cam2_winner.py MATCH

Same who-won model (winner_shot.py features + the GBM in work/winner_shot_final.pkl, never trained on this match) on:
  A   the main camera's view of each point (as suggest_winners.py)
  B   camera B's view: the same point moved to camera B's clock (cam2.to_b), camera B's ball tracks / hits / court
      (its own convention: its near end = the main camera's far end, so p(main near won) = 1 - p(B near won))
and on combinations: the average, the more confident of the two, and a logistic stack (k-fold within the match).
Labels: work/<id>/winner_labels.csv (winner_labels_raw.py from the user's marks). Also counts how many point endings each
camera's ball tracker saw (ball detections in the last 2 s of the point).
Nothing is written except work/<id>/cam2_winner.json.
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import cam2
import court as courtmod
from ball_events import clutter_cells
from winner_shot import SUB, ball_series, features, raw_point_features

ROOT = Path(__file__).resolve().parents[1]


def b_features(mid, pts, sn_main, cfg):
    """winner_shot features from camera B for main-camera points pts; sn_main = 1 if the server is at the MAIN near end."""
    bid = f"{mid}B"
    cells = clutter_cells(bid, "auto", sub=SUB)
    hits = np.load(ROOT / "work" / bid / "hits.npy")
    hits = np.c_[hits[:, 0], hits[:, 1] - np.percentile(hits[:, 1], 90)]
    T = []
    for f in sorted((ROOT / "work" / "ball" / bid / SUB).glob("auto_*.npz")):
        z = np.load(f)
        if len(z["t"]):
            T.append((float(z["t"][0]), float(z["t"][-1]), f))
    out = []
    for (s, e), sn in zip(pts, sn_main):
        sb, eb = cam2.to_b(cfg, s), cam2.to_b(cfg, e)
        best = max(T, key=lambda w: min(w[1], eb) - max(w[0], sb), default=None)
        has = bool(best and min(best[1], eb) - max(best[0], sb) > 0.5 * (eb - sb))
        if has:
            z = np.load(best[2])
            mv = ball_series(z["t"], z["blobs"], cells)
            mv = mv[(mv[:, 0] >= sb - 0.5) & (mv[:, 0] <= eb + 0.5)] if len(mv) else mv
        else:
            mv = np.zeros((0, 4))
        snb = (1 - sn) if np.isfinite(sn) else np.nan          # camera B's near end = the main far end
        cp = courtmod.load(bid, sb)
        out.append((features(mv, sb, eb, cp, hits, snb), has, mv))
    return out


def end_seen(mv, e, win=2.0):
    return bool(len(mv) and (mv[:, 0] >= e - win).sum() >= 3)


def main():
    mid = sys.argv[1]
    cfg = cam2.load(mid)
    m = pickle.loads((ROOT / "work" / "winner_shot_final.pkl").read_bytes())
    rows = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    pts = [(float(r["start_s"]), float(r["end_s"])) for r in rows]
    y = np.array([int(r["near_won"]) for r in rows])
    FA = raw_point_features(mid, pts)
    sn = [f[1] for f in FA]
    FB = b_features(mid, pts, sn, cfg)

    def prob(f):
        return float(m["clf"].predict_proba(np.array([[f.get(k, np.nan) for k in m["keys"]]], float))[0, 1])

    pA = np.array([prob(f[0]) for f in FA])
    pB = np.array([1 - prob(f[0]) for f in FB])           # -> p(main near won)
    hasA = np.array([f[3] for f in FA]); hasB = np.array([f[1] for f in FB])
    inB = np.array([cam2.to_b(cfg, s) >= 0 for s, _ in pts])
    # ends seen: ball detections in the last 2 s of the point, per camera
    import ball_events  # noqa: F401
    endA = []
    for (s, e), f in zip(pts, FA):
        endA.append(None)
    endB = np.array([end_seen(f[2], cam2.to_b(cfg, e)) for f, (s, e) in zip(FB, pts)])
    acc = lambda p, k: float(np.mean((p[k] > 0.5) == (y[k] == 1))) if k.sum() else float("nan")
    allk = np.ones(len(y), bool)
    res = {"points": int(len(y)), "camera_B_covers": int(inB.sum()), "ball_A": int(hasA.sum()), "ball_B": int(hasB.sum()),
           "B_sees_end": int(endB.sum())}
    k = inB & hasB
    res["acc_A_all"] = acc(pA, allk)
    res["acc_A_where_B"] = acc(pA, k)
    res["acc_B_where_B"] = acc(pB, k)
    avg = np.where(k, (pA + pB) / 2, pA)
    conf = np.where(k & (np.abs(pB - 0.5) > np.abs(pA - 0.5)), pB, pA)
    res["acc_avg_all"] = acc(avg, allk)
    res["acc_more_confident_all"] = acc(conf, allk)
    # stacked logistic (5-fold within the match): logit pA, logit pB, has-B
    from sklearn.linear_model import LogisticRegression
    lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    X = np.c_[lg(pA), np.where(k, lg(pB), 0.0), k.astype(float)]
    pS = np.zeros(len(y))
    idx = np.arange(len(y))
    for f in range(5):
        te = idx % 5 == f
        clf = LogisticRegression(C=1.0).fit(X[~te], y[~te])
        pS[te] = clf.predict_proba(X[te])[:, 1]
    res["acc_stack_5fold_all"] = acc(pS, allk)
    res["acc_B_where_B_sees_end"] = acc(pB, k & endB)
    res["acc_A_where_B_sees_end"] = acc(pA, k & endB)
    for c in (0.6, 0.7, 0.8):
        kk = k & (np.abs(pB - 0.5) >= c - 0.5)
        res[f"B_confident_{c}"] = {"n": int(kk.sum()), "acc": acc(pB, kk)}
    (ROOT / "work" / mid / "cam2_winner.json").write_text(json.dumps(res, indent=1))
    np.savez(ROOT / "work" / mid / "cam2_winner.npz", y=y, pA=pA, pB=pB, k=k, endB=endB)
    for kx, v in res.items():
        print(f"{kx:28s} {v}")


if __name__ == "__main__":
    main()
