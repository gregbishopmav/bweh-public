"""Point detector: audio strikes + player motion + serve formation -> point intervals in raw time.

Pipeline
 1. bin_features():   0.5 s bins of interpretable cues (see FEATURES below)
 2. classifier:       gradient-boosted trees give p(bin is inside a point). Trained with 2-fold
                      time split (first half / second half of the match): each half is predicted by a
                      model that never saw it, so the evaluation is out-of-sample.
 3. segment():        smooth p, hysteresis-free threshold, fill short gaps, drop short blobs
                      (threshold / gap / min-length chosen on the training half only)
 4. snap():           start = first strong strike (serve) - pre-roll, end = last strong strike + post-roll
                      (pre/post-roll = median of the user's own habits in the training half)

Output: results/detected_points.csv (start, end, peak_p, fold)
"""
import numpy as np
from matplotlib.path import Path as MPath
from sklearn.ensemble import HistGradientBoostingClassifier
from common import *
from safe_write import save_np  # noqa: E402
from evaluate import evaluate

BIN = 0.5
DUR = len(np.load(WORK / "motion.npy", mmap_mode="r")) / PROXY_FPS   # match length in seconds
NB = int(np.ceil(DUR / BIN))
# Where on-court players' feet can be (proxy 640x360 coords), incl. run-off, excl. neighbouring court
PLAY_POLY = MPath([(150, 195), (500, 195), (640, 290), (640, 360), (0, 360), (0, 300)])
NET_Y = 232          # feet below this = near half, above = far half
STRONG_HIT = 12.0    # dB above background


def roll(x, n, mode="c"):
    """rolling mean over n bins: centred ('c'), past ('p', excludes current) or future ('f')."""
    k = np.ones(n) / n
    pad = np.concatenate([np.full(n, x[0]), x, np.full(n, x[-1])])
    c = np.convolve(pad, k, "same")[n:-n]
    if mode == "c":
        return c
    sh = (n + 1) // 2
    return np.roll(c, sh) if mode == "p" else np.roll(c, -sh)


def player_bins():
    P = np.load(WORK / "people.npy").reshape(-1, 6)
    P = P[P[:, 5] > 0.3]
    fx, fy, h = (P[:, 1] + P[:, 3]) / 2, P[:, 4], P[:, 4] - P[:, 2]
    keep = PLAY_POLY.contains_points(np.stack([fx, fy], 1)) & ~((fx < 175) & (fy < 255)) & (h > 8)
    P, fx, fy, h = P[keep], fx[keep], fy[keep], h[keep]
    frames = P[:, 0].astype(int)
    order = np.argsort(frames, kind="stable")
    P, fx, fy, h, frames = P[order], fx[order], fy[order], h[order], frames[order]
    uniq, starts = np.unique(frames, return_index=True)
    ends = np.append(starts[1:], len(frames))
    per = {}  # frame -> (n, n_near, n_far, spd_mean, spd_max)
    prev = None
    for f, a, b in zip(uniq, starts, ends):
        cur = np.stack([fx[a:b], fy[a:b], h[a:b]], 1)
        cur = cur[np.argsort(-P[a:b, 5])][:6]
        spd = []
        if prev is not None and prev[0] == f - 2 and len(prev[1]):
            for x, y, hh in cur:
                d = np.hypot(prev[1][:, 0] - x, prev[1][:, 1] - y) / hh
                if d.min() < 1.0:
                    spd.append(min(d.min() / (2 / PROXY_FPS), 6.0))   # body-heights per second
        prev = (f, cur)
        spd = np.array(spd) if spd else np.zeros(1)
        per[f] = (len(cur), (cur[:, 1] > NET_Y).sum(), (cur[:, 1] <= NET_Y).sum(), spd.mean(), spd.max())
    out = np.zeros((NB, 5)); cnt = np.zeros(NB)
    for f, v in per.items():
        b = int(f / PROXY_FPS / BIN)
        if b < NB:
            out[b] += v; cnt[b] += 1
    return out / np.maximum(cnt, 1)[:, None]


def bin_features():
    cache = WORK / "bins.npz"
    if cache.exists():
        z = np.load(cache)
        return z["X"], list(z["names"]), z["hits"]
    hits = np.load(WORK / "hits.npy")
    mot = np.load(WORK / "motion.npy")
    hb = (hits[:, 0] / BIN).astype(int)
    h8 = np.bincount(hb, minlength=NB)[:NB].astype(float)
    h12 = np.bincount(hb[hits[:, 1] >= STRONG_HIT], minlength=NB)[:NB].astype(float)
    h18 = np.bincount(hb[hits[:, 1] >= 18], minlength=NB)[:NB].astype(float)
    mb = (np.arange(len(mot)) / PROXY_FPS / BIN).astype(int)
    mot_near = np.bincount(mb, mot[:, 0], NB)[:NB] / np.maximum(np.bincount(mb, minlength=NB)[:NB], 1)
    mot_far = np.bincount(mb, mot[:, 1], NB)[:NB] / np.maximum(np.bincount(mb, minlength=NB)[:NB], 1)
    pl = player_bins()
    base = {"hits8": h8, "hits12": h12, "hits18": h18, "mot_near": mot_near, "mot_far": mot_far,
            "n_players": pl[:, 0], "n_near": pl[:, 1], "n_far": pl[:, 2], "spd_mean": pl[:, 3], "spd_max": pl[:, 4]}
    feats = {}
    for k, v in base.items():
        feats[k] = v
        for n in (4, 12):                      # 2 s and 6 s context
            feats[f"{k}_c{n}"] = roll(v, n, "c")
        feats[f"{k}_past4"] = roll(v, 4, "p")
        feats[f"{k}_fut4"] = roll(v, 4, "f")
    # serve formation: >=3 players on court, standing still for 2 s, then strikes + movement burst
    still = np.exp(-2 * feats["spd_mean_past4"])
    feats["serve_formation"] = (feats["n_players_past4"] >= 2.5) * still * \
        np.clip(feats["hits12_fut4"], 0, 2) * np.clip(feats["spd_mean_fut4"] - feats["spd_mean_past4"], 0, None)
    sf = feats["serve_formation"]   # strongest serve-like moment in the last 20 s
    feats["serve_form_recent"] = np.array([sf[max(0, i - 40):i + 1].max() for i in range(NB)])
    names = list(feats)
    X = np.stack([feats[k] for k in names], 1).astype(np.float32)
    save_np(cache, X=X, names=np.array(names), hits=hits)
    return X, names, hits


def labels(gt):
    t = (np.arange(NB) + 0.5) * BIN
    y = np.zeros(NB, bool)
    for s, e in gt:
        y |= (t >= s) & (t < e)
    return y


def segment(p, th, gap, minlen):
    on = np.convolve(p, np.ones(3) / 3, "same") > th
    segs, i = [], 0
    while i < NB:
        if on[i]:
            j = i
            while j < NB and on[j]:
                j += 1
            segs.append([i * BIN, j * BIN, float(p[i:j].max())]); i = j
        else:
            i += 1
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= gap:
            merged[-1][1] = s[1]; merged[-1][2] = max(merged[-1][2], s[2])
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= minlen]


def strong_hits(hits):
    return np.sort(hits[hits[:, 1] >= STRONG_HIT, 0])


def rolls_from_gt(gt, sh):
    pre, post = [], []
    for s, e in gt:
        inside = sh[(sh >= s) & (sh <= e)]
        if len(inside):
            pre.append(inside[0] - s); post.append(e - inside[-1])
    return float(np.median(pre)), float(np.median(post))


def snap(segs, sh, pre, post):
    out = []
    for s, e, p in segs:
        a = sh[(sh >= s - 2) & (sh <= s + 3)]
        b = sh[(sh >= e - 3) & (sh <= e + 2)]
        ns = a[0] - pre if len(a) else s
        ne = b[-1] + post if len(b) else e
        if ne - ns >= 2:
            out.append([ns, ne, p])
    return out


def main():
    X, names, hits = bin_features()
    gt = [(r["raw_start"], r["raw_end"]) for r in read_csv(GT_CSV)]
    y = labels(gt)
    t = (np.arange(NB) + 0.5) * BIN
    split = (gt[0][0] + gt[-1][1]) / 2
    folds = {"A": t < split, "B": t >= split}
    sh = strong_hits(hits)
    rows = []
    for test, train in (("A", "B"), ("B", "A")):
        tr, te = folds[train], folds[test]
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05,
                                             l2_regularization=1.0, random_state=0)
        clf.fit(X[tr], y[tr])
        p = np.zeros(NB)
        p[te] = clf.predict_proba(X[te])[:, 1]
        p_tr = np.zeros(NB); p_tr[tr] = clf.predict_proba(X[tr])[:, 1]
        gt_tr = [g for g in gt if folds[train][min(int(g[0] / BIN), NB - 1)]]
        pre, post = rolls_from_gt(gt_tr, sh)
        # choose segmentation params on the TRAINING half only (in-sample p, so slightly optimistic there)
        lo_tr, hi_tr = (0, split) if train == "A" else (split, 1e9)
        best = None
        for th in (0.3, 0.4, 0.5, 0.6):
            for gap in (1.0, 2.0, 3.0):
                for ml in (2.0, 3.0, 4.0):
                    d = snap(segment(p_tr, th, gap, ml), sh, pre, post)
                    r = evaluate([s[:2] for s in d], gt, lo_tr, hi_tr)
                    f1 = 2 * r["found"] / (r["gt_points"] + r["detections"])
                    if best is None or f1 > best[0]:
                        best = (f1, th, gap, ml)
        _, th, gap, ml = best
        segs = snap(segment(p, th, gap, ml), sh, pre, post)
        lo, hi = (0, split) if test == "A" else (split, 1e9)
        segs = [s for s in segs if lo <= (s[0] + s[1]) / 2 < hi]
        print(f"fold {test}: th={th} gap={gap} min={ml} pre={pre:.2f}s post={post:.2f}s -> {len(segs)} points")
        rows += [(round(s[0], 2), round(s[1], 2), round(s[2], 3), test) for s in segs]
        if test == "A":
            imp = sorted(zip(np.abs(np.corrcoef(np.c_[X[te], y[te]].T)[-1, :-1]), names), reverse=True)[:8]
            print("  top correlated features (fold A):", [(n, round(float(c), 2)) for c, n in imp])
    rows.sort()
    write_csv(DET_CSV, [(float(a), float(b), float(c), d) for a, b, c, d in rows], ["start", "end", "peak_p", "fold"])
    np.save(WORK / "split.npy", np.array([split]))


if __name__ == "__main__":
    main()
