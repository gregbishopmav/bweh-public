"""Point detector v3: the v2 recipe (strike events + hindsight), trained across SEVERAL matches.

Why v3: v2 was trained on one match (3272) and lost 14 points of recall on a new match (3273 is quieter and
has shorter points). v3 trains on several matches, can normalise features per match, and is developed only
by LEAVE-ONE-MATCH-OUT (LOMO) on the training matches. The test matches are scored once, after freezing.

Training matches: 3272, 3273 (3273 was spent as a holdout by v2, so it is now ordinary training data).
Test matches (untouched until freeze): 3207, 3268.

usage (from src/):
    python detect_v3.py lomo [config-json]   # LOMO on training matches, appends to work/v3_iterations.log
    python detect_v3.py freeze CONFIG_NAME   # fit on all training matches -> work/model_v3.pkl (+ hashes)
    python detect_v3.py apply MATCH          # frozen model -> results/<match>/detected_points_v3_<op>.csv
Per-match features (work/<id>/bins.npz) must exist: $env:MATCH=<id>; python -c "import detect; detect.bin_features()"
"""
import hashlib
import json
import pickle
import sys
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
BIN = 0.5
import os
TRAIN = tuple(os.environ.get("V3_TRAIN", "3272,3273").split(","))
TEST = ("3207", "3268")
MODEL = ROOT / "work" / "model_v3.pkl"           # frozen 2026-11-10: trained on 3272+3273 (holdout-tested)
MODEL_ALL = ROOT / "work" / "model_v3_all.pkl"   # production: same config, trained on all labelled matches
FROZEN_CFG = {"name": "wide_g6_db10s", "ctx": "wide", "gap": 6.0, "strike_db": 10.0, "norm": "scale"}
LOG = ROOT / "work" / "v3_iterations.log"

BASE = {"name": "v2recipe", "norm": "none", "strike_db": 12.0, "gap": 3.5, "t1": 0.3,
        "merge": 0.0, "depth": 3, "iters": 150, "target_recall": 0.95}


def gb(cfg):
    return HistGradientBoostingClassifier(max_depth=cfg["depth"], max_iter=cfg["iters"], learning_rate=0.05,
                                          l2_regularization=1.0, min_samples_leaf=20, random_state=0)


def read_gt(mid):
    p = ROOT / "results" / mid / "ground_truth_segments.csv"
    lines = p.read_text().strip().splitlines()
    h = lines[0].split(",")
    rows = [dict(zip(h, ln.split(","))) for ln in lines[1:]]
    return [(float(r["raw_start"]), float(r["raw_end"])) for r in rows]


# ---------------------------------------------------------------- per-match data
def match_start(X, names):
    """Label-free warm-up cut, unchanged from v2."""
    NB = len(X)
    c = {n: i for i, n in enumerate(names)}
    mot = X[:, c["mot_near"]] + X[:, c["mot_far"]]
    w = int(30 / BIN)
    sm = np.convolve(mot, np.ones(w) / w, "same")
    quiet = sm < 0.2 * np.median(sm)
    k = int(60 / BIN)
    loud = np.where(~quiet)[0]
    runs = np.split(loud, np.where(np.diff(loud) > 1)[0] + 1) if len(loud) else []
    for r in runs:
        if len(r) and len(r) <= k and r[0] > 0 and r[-1] < NB - 1 and quiet[r[0] - 1] and quiet[r[-1] + 1]:
            quiet[r] = True
    best, i, half = (0, 0), 0, NB // 2
    while i < half:
        if quiet[i]:
            j = i
            while j < NB and quiet[j]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    return best[1] * BIN if (best[1] - best[0]) * BIN >= 240 else 0.0


def normalise(X, hits, ms, how):
    """Per-match normalisation, statistics taken after the match-start guess only (label-free)."""
    if how == "none":
        return X, hits[:, 1]
    after = slice(int(ms / BIN), None)
    if how == "rank":
        Xn = np.empty_like(X)
        for j in range(X.shape[1]):
            ref = np.sort(X[after, j])
            Xn[:, j] = np.searchsorted(ref, X[:, j], "right") / len(ref)
        ref = np.sort(hits[hits[:, 0] >= ms, 1])
        return Xn, np.searchsorted(ref, hits[:, 1], "right") / len(ref)
    if how == "scale":   # divide each column by its 90th percentile; prominence relative to the match's 90th pct
        q = np.percentile(X[after], 90, axis=0)
        q[q <= 0] = 1.0
        pq = np.percentile(hits[hits[:, 0] >= ms, 1], 90)
        return X / q, hits[:, 1] - pq
    raise ValueError(how)


class Match:
    def __init__(self, mid, cfg, labels=True, start=None):
        z = np.load(ROOT / "work" / mid / "bins.npz")
        self.id, self.names, self.cfg = mid, list(z["names"]), cfg
        X, hits = z["X"], z["hits"]
        self.NB = len(X)
        self.ms_guess = match_start(X, self.names)
        self.ms = self.ms_guess if start is None else float(start)   # start = user-confirmed match start
        self.Xraw = X
        Xn, promn = normalise(X, hits, self.ms, cfg["norm"])
        keep = hits[:, 1] >= cfg["strike_db"]
        self.t, self.prom = hits[keep, 0], hits[keep, 1]
        self.X = Xn
        self.F = self.strike_table(Xn, hits, promn, keep, cfg["strike_db"])
        self.after = self.t >= self.ms
        self.gt = read_gt(mid) if labels else None
        self.ys = self.in_gt(self.t, self.gt) if labels else None

    def strike_table(self, X, hits, promn, keep, db):
        t = self.t
        NB = self.NB
        b = np.minimum((t / BIN).astype(int), NB - 1)
        allt = hits[:, 0]

        def dens(w, th):
            tt = hits[hits[:, 1] >= th, 0]
            return np.searchsorted(tt, t + w) - np.searchsorted(tt, t - w)

        prev_gap = np.diff(t, prepend=t[0] - 30)
        next_gap = np.diff(t, append=t[-1] + 30)
        own = np.stack([promn[keep], dens(1.5, db), dens(4, db), dens(4, 18), np.minimum(prev_gap, 30),
                        np.minimum(next_gap, 30), np.searchsorted(allt, t + 2) - np.searchsorted(allt, t - 2)], 1)
        parts = [own, X[b], X[np.maximum(b - 2, 0)], X[np.minimum(b + 2, NB - 1)]]
        if self.cfg.get("ctx") in ("wide", "wider"):
            def dir_dens(lo, hi, th):   # strikes in (t+lo, t+hi]
                tt = hits[hits[:, 1] >= th, 0]
                return np.searchsorted(tt, t + hi) - np.searchsorted(tt, t + lo)
            c = {n: i for i, n in enumerate(self.names)}
            cols = [c[k] for k in ("spd_mean", "spd_max", "n_players", "n_near", "mot_near", "mot_far", "serve_formation")]
            offs = (-16, -8, 8, 16) if self.cfg["ctx"] == "wide" else (-40, -24, -16, -8, -4, 4, 8, 16, 24, 40)
            wide = [X[np.clip(b + k, 0, NB - 1)][:, cols] for k in offs]
            if self.cfg["ctx"] == "wider":
                wide.append(np.stack([dir_dens(15, 30, db), dir_dens(-30, -15, db), dir_dens(0, 2.5, db),
                                      dir_dens(-2.5, 0, db)], 1))
            parts += wide + [np.stack([dir_dens(0, 5, db), dir_dens(-5, 0, db), dir_dens(0, 10, db), dir_dens(-10, 0, db),
                                       dir_dens(5, 15, db), dir_dens(-15, -5, db)], 1)]
        return np.concatenate(parts, 1)

    @staticmethod
    def in_gt(t, gt, pad=0.3):
        y = np.zeros(len(t), bool)
        for a, e in gt:
            y |= (t >= a - pad) & (t <= e + pad)
        return y

    def halves(self):
        """two time folds inside the match (after the match-start guess)"""
        mid = np.median(self.t[self.after])
        return self.after & (self.t < mid), self.after & (self.t >= mid)

    # ---- groups
    def groups(self, p1, mask, cfg):
        idx = np.where(mask & (p1 > cfg["t1"]))[0]
        gs = []
        for i in idx:
            if gs and self.t[i] - self.t[gs[-1][-1]] <= cfg["gap"]:
                gs[-1].append(i)
            else:
                gs.append([i])
        trim = cfg.get("trim", 0.0)
        if trim > 0:   # drop leading / trailing strikes the stage-1 model doubts (post-point ball returns, pickups)
            out = []
            for g in gs:
                keep = [i for i in g if p1[i] > trim]
                if keep:
                    out.append([i for i in g if self.t[keep[0]] <= self.t[i] <= self.t[keep[-1]]])
            gs = out
        split = cfg.get("split", 0.0)
        if split > 0:  # split a group at an internal pause longer than `split` s
            out = []
            for g in gs:
                cur = [g[0]]
                for i in g[1:]:
                    if self.t[i] - self.t[cur[-1]] > split:
                        out.append(cur); cur = [i]
                    else:
                        cur.append(i)
                out.append(cur)
            gs = out
        return gs

    def group_table(self, groups, p1):
        if not groups:
            return np.zeros((0, 23 + (18 if self.cfg.get("g2wide") else 0)), np.float32), np.zeros(0), np.zeros(0)
        c = {n: i for i, n in enumerate(self.names)}
        X, t, prom = self.X, self.t, self.prom
        rows = []
        for g in groups:
            s, e = t[g[0]], t[g[-1]]
            b0, b1 = int(s / BIN), int(e / BIN) + 1
            pre = slice(max(b0 - 6, 0), b0 + 1)
            rows.append([len(g), e - s, p1[g].mean(), p1[g].max(), p1[g].sum(), self.F[g, 0].max(), self.F[g[0], 0],
                         X[b0:b1, c["spd_mean"]].mean(), X[b0:b1, c["spd_max"]].max(),
                         X[b0:b1, c["mot_near"]].mean(), X[b0:b1, c["mot_far"]].mean(),
                         X[pre, c["serve_formation"]].max(), X[pre, c["spd_mean"]].mean(),
                         X[b0, c["n_players_past4"]], X[b0, c["n_near"]]])
        G = np.array(rows, np.float32)
        starts = np.array([t[g[0]] for g in groups]); ends = np.array([t[g[-1]] for g in groups])
        gap_next = np.append(starts[1:] - ends[:-1], 60.0)
        gap_prev = np.insert(starts[1:] - ends[:-1], 0, 60.0)
        nxt = np.vstack([G[1:, :3], np.zeros((1, 3))])
        prv = np.vstack([np.zeros((1, 3)), G[:-1, :3]])
        H = np.c_[np.minimum(gap_next, 60), np.minimum(gap_prev, 60), nxt, prv]
        out = np.c_[G, H]
        if self.cfg.get("g2wide"):   # what players do just before the group starts and just after it ends
            cols = [c[k] for k in ("spd_mean", "spd_max", "n_players", "n_near", "mot_near", "mot_far")]
            W = []
            for s, e in zip(starts, ends):
                b0, b1 = int(s / BIN), int(e / BIN)
                W.append(np.r_[X[max(b0 - 16, 0):max(b0 - 4, 1)][:, cols].mean(0),
                               X[min(b1 + 2, self.NB - 1):min(b1 + 8, self.NB)][:, cols].mean(0),
                               X[min(b1 + 8, self.NB - 1):min(b1 + 20, self.NB)][:, cols].mean(0)])
            out = np.c_[out, np.array(W)]
        return out.astype(np.float32), starts, ends

    def group_labels(self, starts, ends, pre, post):
        y = []
        for s, e in zip(starts, ends):
            a, b = s - pre, e + post
            best = max((max(0, min(b, g1) - max(a, g0)) / (max(b, g1) - min(a, g0)) for g0, g1 in self.gt), default=0)
            y.append(best >= 0.3)
        return np.array(y, bool)


def rolls(ms_):
    pre, post = [], []
    for m in ms_:
        tt = m.t[m.ys & m.after]
        for a, e in m.gt:
            x = tt[(tt >= a - 0.3) & (tt <= e + 0.3)]
            if len(x):
                pre.append(x[0] - a); post.append(e - x[-1])
    return float(np.median(pre)), float(np.median(post))


def merge_dets(d, gap):
    if gap <= 0 or not d:
        return d
    out = [list(d[0])]
    for s, e, p in d[1:]:
        if s - out[-1][1] <= gap:
            out[-1][1] = e; out[-1][2] = max(out[-1][2], p)
        else:
            out.append([s, e, p])
    return [tuple(x) for x in out]


# ---------------------------------------------------------------- fit / predict
def fit(train, cfg):
    """Stage 1 on all training strikes; stage 2 on groups built from CROSS-FITTED stage-1 scores (time halves
    inside each match). T2 thresholds come from cross-fitted stage-2 scores on the training matches."""
    F = np.concatenate([m.F[m.after] for m in train]); y = np.concatenate([m.ys[m.after] for m in train])
    s1 = gb(cfg).fit(F, y)
    pre, post = rolls(train)
    # cross-fitted p1: fold k = k-th half of every training match
    p1cf = {m.id: np.zeros(len(m.t)) for m in train}
    hv = {m.id: m.halves() for m in train}
    for k in (0, 1):
        Ftr = np.concatenate([m.F[hv[m.id][1 - k]] for m in train])
        ytr = np.concatenate([m.ys[hv[m.id][1 - k]] for m in train])
        mdl = gb(cfg).fit(Ftr, ytr)
        for m in train:
            msk = hv[m.id][k]
            p1cf[m.id][msk] = mdl.predict_proba(m.F[msk])[:, 1]
    tabs = []
    for m in train:
        gr = m.groups(p1cf[m.id], m.after, cfg)
        G, gs, ge = m.group_table(gr, p1cf[m.id])
        yg = m.group_labels(gs, ge, pre, post)
        half = gs >= np.median(m.t[m.after])
        tabs.append((m, G, gs, ge, yg, half))
    G = np.concatenate([x[1] for x in tabs]); yg = np.concatenate([x[4] for x in tabs])
    s2 = gb(cfg).fit(G, yg)
    # cross-fitted p2 for threshold choice
    hf = np.concatenate([x[5] for x in tabs])
    p2 = np.zeros(len(G))
    for k in (False, True):
        p2[hf == k] = gb(cfg).fit(G[hf != k], yg[hf != k]).predict_proba(G[hf == k])[:, 1]
    off = np.cumsum([0] + [len(x[1]) for x in tabs])
    ths = np.round(np.arange(0.05, 0.9, 0.025), 3)
    stats = []
    for T2 in ths:
        found = gtn = dets = 0
        for i, (m, _, gs, ge, _, _) in enumerate(tabs):
            pp = p2[off[i]:off[i + 1]]
            d = merge_dets([(s - pre, e + post, p) for s, e, p in zip(gs, ge, pp) if p > T2], cfg["merge"])
            r = evaluate([x[:2] for x in d], m.gt)
            found += r["found"]; gtn += r["gt_points"]; dets += r["detections"]
        stats.append((T2, found / gtn, 2 * found / (gtn + dets)))
    t_f1 = max(stats, key=lambda s: s[2])[0]
    ok = [s for s in stats if s[1] >= cfg["target_recall"]]
    t_hr = max(ok, key=lambda s: s[0])[0] if ok else ths[0]
    return {"s1": s1, "s2": s2, "cfg": cfg, "pre": pre, "post": post, "T2": {"f1": t_f1, "hr": t_hr}}


def predict(model, m, op):
    cfg = model["cfg"]
    p1 = np.zeros(len(m.t))
    p1[m.after] = model["s1"].predict_proba(m.F[m.after])[:, 1]
    gr = m.groups(p1, m.after, cfg)
    G, gs, ge = m.group_table(gr, p1)
    if not len(G):
        return []
    p2 = model["s2"].predict_proba(G)[:, 1]
    d = [(s - model["pre"], e + model["post"], p) for s, e, p in zip(gs, ge, p2) if p > model["T2"][op]]
    return merge_dets(d, cfg["merge"])


def score(d, m):
    r = evaluate([x[:2] for x in d], m.gt)
    hours = (m.NB * BIN - m.ms) / 3600
    r["false_per_hour"] = round(r["false_points"] / max(hours, 1e-6), 1)
    r["extra_per_hour"] = round((r["detections"] - r["found"]) / max(hours, 1e-6), 1)
    return r


# ---------------------------------------------------------------- modes
def lomo(cfg):
    ms_ = {mid: Match(mid, cfg) for mid in TRAIN}
    out = {"cfg": cfg}
    tot = {op: [0, 0, 0, 0, 0] for op in ("f1", "hr")}
    for held in TRAIN:
        model = fit([m for k, m in ms_.items() if k != held], cfg)
        for op in ("f1", "hr"):
            r = score(predict(model, ms_[held], op), ms_[held])
            out[f"{held}_{op}"] = {k: r[k] for k in ("found", "gt_points", "recall", "false_points", "detections",
                                                     "overlapping_unmatched", "found_tight", "extra_per_hour")}
            out[f"{held}_{op}"]["T2"] = model["T2"][op]
            a = tot[op]; a[0] += r["found"]; a[1] += r["gt_points"]; a[2] += r["detections"]; a[3] += r["false_points"]
            a[4] += r["found_tight"]
    for op, (f, g, d, fp, ft) in tot.items():
        out[f"pooled_{op}"] = {"recall": round(f / g, 3), "precision": round(f / max(d, 1), 3),
                               "f1": round(2 * f / (g + d), 3), "false": fp, "found_tight": ft}
    line = json.dumps(out)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")
    s = out
    print(f"{cfg['name']:<28} F1-op: rec {s['pooled_f1']['recall']:.3f} prec {s['pooled_f1']['precision']:.3f} "
          f"F1 {s['pooled_f1']['f1']:.3f} | HR-op: rec {s['pooled_hr']['recall']:.3f} prec {s['pooled_hr']['precision']:.3f} "
          f"| 3273(f1) {s['3273_f1']['recall']:.3f} 3272(f1) {s['3272_f1']['recall']:.3f}", flush=True)
    return out


def file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze(cfg):
    ms_ = [Match(mid, cfg) for mid in TRAIN]
    model = fit(ms_, cfg)
    MODEL.write_bytes(pickle.dumps(model))
    src = Path(__file__).resolve().parent
    txt = "\n".join(f"{file_hash(p)}  {p.name}" for p in (src / "detect_v3.py", src / "evaluate.py", src / "detect.py",
                                                          src / "features.py", src / "people.py", MODEL))
    (ROOT / "results" / "v3_frozen_hashes.txt").write_text(txt + f"\nconfig {json.dumps(cfg)}\nT2 {model['T2']}\n"
                                                           f"pre {model['pre']:.3f} post {model['post']:.3f}\n")
    print("frozen", cfg, model["T2"], round(model["pre"], 2), round(model["post"], 2))


def apply(mid):
    model = pickle.loads(MODEL.read_bytes())
    m = Match(mid, model["cfg"], labels=False)
    res = ROOT / "results" / mid
    for op in ("f1", "hr"):
        d = predict(model, m, op)
        with open(res / f"detected_points_v3_{op}.csv", "w") as fh:
            fh.write("start,end,p,fold\n" + "".join(f"{a:.3f},{b:.3f},{p:.3f},frozen_v3\n" for a, b, p in d))
        print(f"{mid} {op}: match start guess {m.ms:.0f}s, {len(d)} points")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "lomo":
        cfg = dict(BASE, **(json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}))
        lomo(cfg)
    elif mode == "freeze":
        cfg = dict(BASE, **json.loads(sys.argv[2]))
        freeze(cfg)
    elif mode == "apply":
        apply(sys.argv[2])
    elif mode == "train_all":   # production model: frozen config, all labelled matches (V3_TRAIN)
        cfg = dict(BASE, **FROZEN_CFG)
        model = fit([Match(mid, cfg) for mid in TRAIN], cfg)
        model["trained_on"] = TRAIN
        MODEL_ALL.write_bytes(pickle.dumps(model))
        print("production model", TRAIN, model["T2"], round(model["pre"], 2), round(model["post"], 2), "->", MODEL_ALL)
