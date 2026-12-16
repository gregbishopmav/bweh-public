"""Who won the point, from the last shot (rules: docs/point_endings.md).

    python winner_shot.py [ytNN ...]      # leave-one-video-out test on the user's scoreboard-labelled points
                                          # (no args: + the raw matches he scored, e.g. 3268; configs: winner_exp.py)

Rules logic: the team that last got the ball over the net (L) wins iff that ball landed in (a winner, an unreturned
shot, or the opponent then netting). L loses if it was out, or if L's own last shot went into the net. So per point we
measure from the ball track (student tracks, work/ball/<id>/student/yt_*.npz) and audio strikes:
  - net crossings of the ball (image y crossing the net's ground line with sustained motion), their direction and
    time, and the last one; how the ball looked after it (bounce position in court metres, in/out, still moving)
  - far-court bounces (local max of image y beyond the net) and their court position / in-out
  - direction of the ball in the last 0.5 / 1 s, last seen position (court metres) and its timing vs the clip end
  - the serving end (work/yt_ends.csv) and the parity of crossings (who hit last, if the count is right)
  - a coarse resampled trace of the last 3 s (depth and side in court metres)
Target: near team won (from the scoreboard: server_won + which end served). Baseline: "the server wins".
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

import court as courtmod
from ball_events import clutter_cells, drop_clutter, link, moving_frames

ROOT = Path(__file__).resolve().parents[1]
SUB = __import__("ballstack").name()   # the copy's ball tracker (ballstack.py); BALL_SUB=wasb: compare trackers
# Chosen 2026-11-12 night by leave-one-video-out over 12 YouTube videos + raw 3268 (winner_exp.py, config
# "v1+strike_gbm_shallow"): depth 2 / 200 rounds / 40-point leaves beat the earlier depth 3 / 300 / 20 (71.4 % vs 70.2 %,
# log-loss 0.587 vs 0.607 on the same features).
GBM_PARAMS = dict(max_iter=200, learning_rate=0.04, max_depth=2, min_samples_leaf=40, l2_regularization=1.0)
RAW_LABELLED = (__import__("os").environ.get("WINNER_RAW") or "3268").split(",")  # raw matches the user scored (work/<id>/winner_labels.csv from winner_labels_raw.py)
HW, HL = courtmod.HW, courtmod.HL
import os as _os
NO_BOUNCE = _os.environ.get("WINNER_NO_BOUNCE") == "1"      # A/B switch for the bounce features
NF = 0


def ball_series(t, blobs, cells):
    mv = moving_frames(link(t, drop_clutter(blobs, cells)))
    if not len(mv):
        return mv
    # one position per time: the fastest candidate
    o = np.lexsort((-mv[:, 3], mv[:, 0]))
    mv = mv[o]
    keep = np.r_[True, np.diff(mv[:, 0]) > 1e-6]
    return mv[keep]


def crossings(tt, rel):
    """rel = image y minus net y (px; > 0 near side). Sustained crossings: sign change with >= 2 samples each side
    within 0.5 s. Returns [(t, +1 near->far | -1 far->near)]."""
    out = []
    for i in range(1, len(rel)):
        if np.sign(rel[i]) == np.sign(rel[i - 1]) or tt[i] - tt[i - 1] > 0.3:
            continue
        a = rel[max(0, i - 3):i]; b = rel[i:i + 3]
        if len(a) >= 2 and len(b) >= 2 and np.all(np.sign(a) == np.sign(rel[i - 1])) and np.all(np.sign(b) == np.sign(rel[i])):
            d = 1 if rel[i - 1] > 0 else -1
            if not out or tt[i] - out[-1][0] > 0.4 or out[-1][1] != d:
                out.append((tt[i], d))
    return out


def far_bounces(tt, y, rel, c, x):
    """Local maxima of image y on the far side (ball lowest in the image = on the ground)."""
    out = []
    for i in range(2, len(y) - 2):
        if rel[i] < -5 and y[i] >= y[i - 1] and y[i] >= y[i + 1] and y[i] > y[i - 2] + 2 and y[i] > y[i + 2] + 2 \
                and tt[i + 2] - tt[i - 2] < 0.5:
            cx, cy = c.to_court([[x[i], y[i]]])[0]
            out.append((tt[i], cx, cy))
    return out


def kinks(tt, x, y, ang=30.0):
    """Sharp direction changes of the image path (bounces and hits): [(i, angle)]. Uses neighbours ~0.1-0.2 s away."""
    out = []
    for i in range(3, len(tt) - 3):
        if tt[i + 3] - tt[i - 3] > 0.45:
            continue
        a = np.array([x[i] - x[i - 3], y[i] - y[i - 3]]); b = np.array([x[i + 3] - x[i], y[i + 3] - y[i]])
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 8 or nb < 8:
            continue
        d = np.degrees(np.arccos(np.clip(a @ b / na / nb, -1, 1)))
        if d >= ang and (not out or i - out[-1][0] > 3 or d > out[-1][1]):
            if out and i - out[-1][0] <= 3:
                out[-1] = (i, d)
            else:
                out.append((i, d))
    return out


def inside(cx, cy, half):
    """Doubles court, the half given (+1 far: cy > 0)."""
    return float(abs(cx) <= HW + 0.15 and 0 <= half * cy <= HL + 0.15)


def strike_features(mv, cc, rel, t0, t1, hits):
    """v2 (2026-11-12 night): who hit last, from audio strikes + the ball side at each strike. A strike with the ball on
    the near side just before it = a near player's hit. Also strike loudness (near hits are louder at the camera) and
    what the ball did after the last strike (crossed the net? landed where?). Keys start with 's_'."""
    f = {}
    h = hits[(hits[:, 0] >= t0) & (hits[:, 0] <= t1 + 0.3)]
    hs = h[h[:, 1] >= -8]
    if not len(hs):
        return f
    f["s_last_prom"] = hs[-1, 1]
    f["s_last_prom_rel"] = hs[-1, 1] - np.median(hs[:, 1])
    f["s_max_prom_last2"] = hs[hs[:, 0] >= hs[-1, 0] - 2, 1].max()
    if len(hs) >= 2:
        f["s_prev_prom"] = hs[-2, 1]
    if mv is None or len(mv) < 4:
        return f
    tt = mv[:, 0]
    sides = []
    for t, pr in hs:
        m = (tt >= t - 0.3) & (tt <= t + 0.05)
        if m.sum() >= 1:
            sides.append((t, pr, float(np.sign(np.median(rel[m])))))
    f["s_n_sided"] = len(sides)
    if sides:
        lt, lp, ls = sides[-1]
        f["s_last_side"] = ls                         # +1: ball on the near side at the last strike = near hit it
        f["s_last_side_to_end"] = t1 - lt
        f["s_last_side_is_last"] = float(lt == hs[-1, 0])
        nl = [s for s in sides if s[2] > 0]; fl = [s for s in sides if s[2] < 0]
        f["s_prom_near_med"] = np.median([s[1] for s in nl]) if nl else np.nan
        f["s_prom_far_med"] = np.median([s[1] for s in fl]) if fl else np.nan
        f["s_n_switch"] = int(np.sum(np.diff([s[2] for s in sides]) != 0))
        after = tt > lt + 0.1
        if after.sum() >= 2:
            ra = rel[after]; ca = cc[after]
            f["s_after_cross"] = float(np.any(np.sign(ra) != ls))      # the last hit got over the net
            f["s_after_frac_other"] = float(np.mean(np.sign(ra) == -ls))
            f["s_after_max_depth"] = float(np.max(-ls * ca[:, 1]))      # how deep into the other half (m from net)
            f["s_after_max_absx"] = float(np.max(np.abs(ca[:, 0])))
            f["s_after_dur"] = float(tt[after][-1] - lt)
            other = np.sign(ra) == -ls
            if other.any():
                co = ca[other]
                f["s_after_first_absx"] = float(abs(co[0, 0])); f["s_after_first_depth"] = float(-ls * co[0, 1])
        else:
            f["s_after_cross"] = np.nan
    return f


def bounces(mv, c):
    """Ground contacts: a local maximum of image y with a fall >= 3 px before and a rise >= 3 px after, within 0.5 s.
    Placed in court metres by the homography, which is valid only for points ON the ground, so unlike the image-height
    side cues this side of the net does not depend on how high the camera is (scoreboard-app session, the developer notes)."""
    out = []
    if mv is None or len(mv) < 5:
        return out
    tt, x, y = mv[:, 0], mv[:, 1], mv[:, 2]
    for i in range(2, len(y) - 2):
        if y[i] >= y[i - 1] and y[i] >= y[i + 1] and y[i] > y[i - 2] + 3 and y[i] > y[i + 2] + 3                 and tt[i + 2] - tt[i - 2] < 0.5:
            cx, cy = c.to_court([[x[i], y[i]]])[0]
            if abs(cx) < HW + 6 and abs(cy) < HL + 8:
                out.append((tt[i], cx, cy))
    return out


def b_features(mv, c, t0, t1):
    """Last-bounce features (+2.6 points leave-one-video-out on the user's uploads, the developer notes)."""
    f = {}
    B = bounces(mv, c)
    f["b_n"] = len(B)
    f["b_n_far"] = sum(1 for b in B if b[2] > 0)
    f["b_n_near"] = sum(1 for b in B if b[2] < 0)
    if B:
        bt, bx, by = B[-1]
        side = 1.0 if by > 0 else -1.0                       # +1 far half (court y > 0)
        f["b_last_side"] = side
        f["b_last_in"] = float(abs(bx) <= HW + 0.1 and abs(by) <= HL + 0.1)
        f["b_last_long"] = abs(by) - HL
        f["b_last_wide"] = abs(bx) - HW
        f["b_last_to_end"] = t1 - bt
        f["b_last_depth"] = abs(by)
        f["b_rule_near_won"] = float((side > 0) == bool(f["b_last_in"]))   # far & in, or near & out -> near won
        if len(B) >= 2:
            f["b_prev_side"] = 1.0 if B[-2][2] > 0 else -1.0
            f["b_same_side_twice"] = float(f["b_prev_side"] == side)
    return f


def features(mv, t0, t1, c, hits, server_near):
    f = {}
    f["server_near"] = server_near
    if not NO_BOUNCE:
        f.update(b_features(mv, c, t0, t1))
    h = hits[(hits[:, 0] >= t0) & (hits[:, 0] <= t1)]
    hs = h[h[:, 1] >= -8]
    f["n_strikes"] = len(hs)
    f["last_strike_to_end"] = t1 - hs[-1, 0] if len(hs) else np.nan
    f["dur"] = t1 - t0
    if len(mv) < 4:
        f.update(strike_features(None, None, None, t0, t1, hits))
        return f
    cc = c.to_court(mv[:, 1:3])
    ok = (cc[:, 1] > -(HL + 4)) & (np.abs(cc[:, 0]) < HW + 6)
    mv, cc = mv[ok], cc[ok]
    if len(mv) < 4:
        f.update(strike_features(None, None, None, t0, t1, hits))
        return f
    tt, x, y, sp = mv.T
    rel = y - c.net_y(x)
    f["n_ball"] = len(mv)
    f["last_ball_to_end"] = t1 - tt[-1]
    f["last_cx"], f["last_cy"] = cc[-1]
    f["last_rel"] = rel[-1]
    f["last_out"] = float(abs(cc[-1, 0]) > HW + 0.3 or abs(cc[-1, 1]) > HL + 0.3)
    for w in (0.5, 1.0):
        m = tt >= tt[-1] - w
        f[f"vy_last{w}"] = np.polyfit(tt[m], y[m], 1)[0] if m.sum() > 2 else np.nan
        f[f"vx_last{w}"] = np.polyfit(tt[m], x[m], 1)[0] if m.sum() > 2 else np.nan
        f[f"near_frac_last{w}"] = (rel[m] > 0).mean()
    X = crossings(tt, rel)
    f["n_cross"] = len(X)
    f["cross_parity"] = len(X) % 2
    if X:
        lt, ld = X[-1]
        f["last_cross_dir"] = ld                       # +1: near team got it over last
        f["last_cross_to_end"] = t1 - lt
        f["last_cross_to_lastball"] = tt[-1] - lt
        after = tt > lt
        if after.sum() > 1:
            ca = cc[after]
            f["after_max_depth"] = np.max(ld * ca[:, 1])
            f["after_max_absx"] = np.max(np.abs(ca[:, 0]))
            f["after_dur"] = tt[after][-1] - lt
        # who got it over last, by crossing parity from the serve end (independent of the direction estimate)
        if np.isfinite(server_near):
            f["parity_near_last"] = float((server_near == 1) == (len(X) % 2 == 1))
        f["first_cross_dir"] = X[0][1]
    # first landing after the last crossing, on the receiving half: the first sharp kink there (bounce or a volley)
    K = kinks(tt, x, y)
    f["n_kinks"] = len(K)
    if X:
        lt, ld = X[-1]
        side = -ld                                       # receiving half: +1 near (rel > 0) when ld = -1
        land = [(i, a) for i, a in K if tt[i] > lt and np.sign(rel[i]) == side]
        if land:
            i, a = land[0]
            lx, ly = cc[i]
            f["land_found"] = 1.0
            f["land_angle"] = a
            f["land_in"] = inside(lx, ly, ld)            # far half (+1) when the near team hit it (ld = +1)
            f["land_long"] = abs(ly) - HL
            f["land_wide"] = abs(lx) - HW
            f["land_to_end"] = t1 - tt[i]
            f["land_n_after"] = len(land)
            # "the team that got it over last" wins iff it landed in (rules), signed toward near
            f["rule_near_wins"] = float((ld > 0) == bool(f["land_in"]))
        else:
            f["land_found"] = 0.0
            # nothing landed on the far side after a near crossing etc.: ball in the net or lost
            f["rule_near_wins_noland"] = float(ld > 0)
    B = far_bounces(tt, y, rel, c, x)
    f["n_far_bounce"] = len(B)
    if B:
        bt, bx, by = B[-1]
        f["fb_to_end"] = t1 - bt
        f["fb_cx"], f["fb_cy"] = bx, by
        f["fb_in"] = inside(bx, by, +1)
        f["fb_long"] = by - HL
        f["fb_wide"] = abs(bx) - HW
        if X:
            f["fb_after_last_cross"] = float(bt > X[-1][0])
    # coarse trace of the last 3 s before the clip end: court depth and side, 0.25 s steps
    for j, s in enumerate(np.arange(3.0, 0, -0.25)):
        m = (tt > t1 - s - 0.125) & (tt <= t1 - s + 0.125)
        f[f"tr_d{j}"] = cc[m, 1].mean() if m.any() else np.nan
        f[f"tr_x{j}"] = cc[m, 0].mean() if m.any() else np.nan
    f.update(strike_features(mv, cc, rel, t0, t1, hits))
    return f


def load_points(mids=None):
    rows = list(csv.DictReader(open(ROOT / "work" / "yt_points.csv")))
    ends = {}
    if (ROOT / "work" / "yt_ends.csv").exists():
        for r in csv.DictReader(open(ROOT / "work" / "yt_ends.csv")):
            ends[(r["match"], round(float(r["t0"]), 1))] = r
    import json
    fits = json.loads((ROOT / "work" / "yt_ends_fit.json").read_text()) if (ROOT / "work" / "yt_ends_fit.json").exists() else {}
    bad = {m for m, f in fits.items() if not f or (f.get("consistent") or 0) < 0.85}
    if bad:
        print("skipped (pose server end inconsistent inside games: bad court fit):", sorted(bad))
    by = {}
    for r in rows:
        if (mids and r["match"] not in mids) or r["match"] in bad:
            continue
        by.setdefault(r["match"], []).append(r)
    data = []
    for mid, rr in by.items():
        d = ROOT / "work" / "ball" / mid / SUB
        if not (ROOT / "work" / mid / "court.json").exists() or not d.exists():
            continue
        c = courtmod.load(mid)
        cells = clutter_cells(mid, "yt", sub=SUB)
        hits = np.load(ROOT / "work" / mid / "hits.npy")
        hits = np.c_[hits[:, 0], hits[:, 1] - np.percentile(hits[:, 1], 90)]
        for k, r in enumerate(rr):
            f = d / f"yt_{k:04d}.npz"
            e = ends.get((mid, round(float(r["t0"]), 1)))
            if not f.exists() or r["server_won"] == "" or e is None:
                continue
            z = np.load(f)
            mv = ball_series(z["t"], z["blobs"], cells)
            sn = int(e["server_near"])
            sw = int(r["server_won"])
            data.append((mid, k, features(mv, float(r["t0"]), float(r["t1"]), c, hits, sn), int(sw == sn), sw, sn))
    return data


def raw_point_features(mid, pts):
    """Features for the points of a raw (auto-cut) match: pts = [(start_s, end_s)]. Ball tracks = the auto_*.npz
    window (ball_cut.py) overlapping the point most; the server's end from pose (work/<id>/serves.csv, nearest first
    serve within 3 s). Returns [(features, server_near (1/0/nan), side 'deuce'|'ad'|None, has_ball)]."""
    srv = {}
    sf = ROOT / "work" / mid / "serves.csv"
    if sf.exists():
        for r in csv.DictReader(open(sf)):
            srv[float(r["t0"])] = r
    sk = np.array(sorted(srv))
    c = courtmod.load(mid)
    cells = clutter_cells(mid, "auto", sub=SUB)
    hits = np.load(ROOT / "work" / mid / "hits.npy")
    hits = np.c_[hits[:, 0], hits[:, 1] - np.percentile(hits[:, 1], 90)]
    T = []
    for f in sorted((ROOT / "work" / "ball" / mid / SUB).glob("auto_*.npz")):
        z = np.load(f)
        T.append((float(z["t"][0]) if len(z["t"]) else 0.0, float(z["t"][-1]) if len(z["t"]) else 0.0, f))
    out = []
    for s, e in pts:
        j = int(np.argmin(np.abs(sk - s))) if len(sk) else -1
        r = srv[sk[j]] if j >= 0 and abs(sk[j] - s) < 3.0 else None      # serves.csv may come from another points version
        end = r["first_end"] if r and r["first_end"] in ("near", "far") else None
        side = r["first_side"] if r and r["first_side"] in ("deuce", "ad") else None
        best = max(T, key=lambda w: min(w[1], e) - max(w[0], s), default=None)
        has = bool(best and min(best[1], e) - max(best[0], s) > 0.5 * (e - s))
        if has:
            z = np.load(best[2])
            mv = ball_series(z["t"], z["blobs"], cells)
            mv = mv[(mv[:, 0] >= s - 0.5) & (mv[:, 0] <= e + 0.5)] if len(mv) else mv
        else:
            mv = np.zeros((0, 4))
        sn = int(end == "near") if end else np.nan
        cp = courtmod.load(mid, s) if courtmod.segments(mid) else c
        out.append((features(mv, s, e, cp, hits, sn), sn, side, has))
    return out


def load_raw(mid):
    """The user's scored raw match (work/<id>/winner_labels.csv from winner_labels_raw.py) in load_points' format:
    (match, i, features, near_won, server_won, server_near). server_near here is the END FROM THE SCORE (exact, for
    the baseline); the features hold the pose end, as on a new match."""
    rows = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    # local.json "winner_exclude": {"<id>": [[first, last], ...]} point numbers (1-based) whose won-by marks are known
    # wrong and must never train (this PC's own matches)
    import local_config
    bad = (local_config.load().get("winner_exclude") or {}).get(mid) or []
    rows = [r for r in rows if not any(a <= int(r["i"]) + 1 <= b for a, b in bad)]
    F = raw_point_features(mid, [(float(r["start_s"]), float(r["end_s"])) for r in rows])
    data = []
    for r, (f, _, _, _) in zip(rows, F):
        y = int(r["near_won"]); sn = int(r["server_end_score"] == "near")
        data.append((mid, int(r["i"]), f, y, int(y == sn), sn))
    return data


def all_labelled():
    """YouTube scoreboard points + every raw match the user scored."""
    return load_points() + sum((load_raw(m) for m in RAW_LABELLED if (ROOT / "work" / m / "winner_labels.csv").exists()), [])


def main():
    mids = sys.argv[1:] or None
    data = load_points(mids) if mids else all_labelled()
    keys = sorted({k for d in data for k in d[2]})
    X = np.array([[d[2].get(k, np.nan) for k in keys] for d in data], float)
    y = np.array([d[3] for d in data]); g = np.array([d[0] for d in data])
    sn = np.array([d[5] for d in data])
    print(f"{len(y)} points from {len(set(g))} videos; near won {y.mean():.1%}; server won "
          f"{np.mean(y == sn):.1%} (= the 'server always wins' baseline)")
    p = np.zeros(len(y))
    for v in sorted(set(g)):
        tr, te = g != v, g == v
        clf = HistGradientBoostingClassifier(**GBM_PARAMS).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    for v in sorted(set(g)):
        m = g == v
        print(f"  {v}: n={m.sum():3d} acc {np.mean((p[m] > .5) == y[m]):.1%}  server-wins {np.mean(y[m] == sn[m]):.1%}")
    base_ll = log_loss(y, np.where(sn == 1, np.mean(y == sn), 1 - np.mean(y == sn)), labels=[0, 1])
    print(f"ALL: acc {np.mean((p > .5) == y):.1%} vs server-wins {np.mean(y == sn):.1%}; log-loss "
          f"{log_loss(y, np.clip(p, 1e-3, 1 - 1e-3), labels=[0, 1]):.3f} vs {base_ll:.3f}")
    for lo in (0.8, 0.9):
        conf = (p > lo) | (p < 1 - lo)
        print(f"  confident (p>{lo}): {conf.mean():.0%} of points, acc {np.mean((p[conf] > .5) == y[conf]):.1%}")
    # simple rule check: last crossing direction says who got it over last
    lc = X[:, keys.index("last_cross_dir")] if "last_cross_dir" in keys else None
    if "rule_near_wins" in keys:
        r = X[:, keys.index("rule_near_wins")]; m = np.isfinite(r)
        print(f"  rule 'last over the net wins iff it landed in': {np.mean((r[m] > 0) == y[m]):.1%} on {m.mean():.0%} of points")
    if lc is not None:
        m = np.isfinite(lc)
        print(f"  rule 'last team over the net wins': {np.mean((lc[m] > 0) == y[m]):.1%} on {m.mean():.0%} of points")
    np.savez(ROOT / "work" / "winner_shot_pred.npz", p=p, y=y, g=g, sn=sn, X=X, keys=np.array(keys),
             k=np.array([d[1] for d in data]))


if __name__ == "__main__":
    main()
