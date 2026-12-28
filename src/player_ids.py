"""Who is who in every point of the match (players v3, 2026-11-23).

    python player_ids.py MATCH [--sheet]   -> work/<id>/player_ids.json (+ output/<id>/player_ids_sheet_p<k>.jpg)

Why v2 (players.py) mixed 3274 Jon (gray shirt, black hat) and Jing (white shirt, white hat): it labelled people one
crop at a time by colour, mostly from the first 15 minutes plus the NEAR pair of later points, so in sun vs shade
gray-vs-white decided it. But Jon and Jing are opponents: they are never on the same half of the net during a point.
In doubles each half holds one team, and partners (Jing / orange shirt, Jon / navy shirt) look nothing alike.

So identity is decided per POINT, never per crop:
  - every on-court person in every point is sampled (full-res crop every 0.53 s, both halves, start to end of match);
  - for each point, every hypothesis "pairing q (3 ways to make 2 teams of 4), team A far / team B near, and within
    each half which partner is which" is scored by appearance summed over all the point's frames;
  - the pairing may only change rarely (between sets), via a Viterbi with a switch penalty;
  - player colour models follow the light over the match (time-weighted means, sigma 15 min);
  - the model is fitted by EM from many starting frames (a frame with 2 people on each half), and the fit with the
    lowest total cost wins.
A point's answer therefore rests on ~40-80 crops of 4 people together, not on one crop of one person.
Singles: the same with 2 players (only which end each is at).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import court as courtmod
import players as P

ROOT = Path(__file__).resolve().parents[1]
PAIRS4 = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
SWITCH = 80.0          # cost of a pairing change between points (a point of 4 people x 20 frames ~ 80 samples)
UNIT_S = 8.0          # s: ends are decided per piece of a point this long
SIGMA = float(__import__("os").environ.get("PID_SIGMA", "900")) or None           # s: how fast the colour models may follow the light


def gather(mid, pp, video, pts):
    cp = ROOT / "work" / mid / "player_ids_cache.pkl"
    if cp.exists():
        c = pickle.loads(cp.read_bytes())
        if c["key"] == len(pts):
            return c
    by_f = {}
    for i in np.nonzero(pp["on"])[0]:
        by_f.setdefault(int(pp["f"][i]), []).append(i)
    c = {"key": len(pts), "desc": {}, "jpg": {}, "point": {}}
    for k, (a, b) in enumerate(pts):
        t0 = round(a * P.FPS / 2) * 2 / P.FPS
        for fr, img in P.frames_iter(video, t0, b - t0):
            for i in P.clear(pp, by_f.get(fr, [])):
                t = P.tight(img, pp["box"][i])
                if t is None:
                    continue
                c["desc"][int(i)] = P.describe_tight(t)
                c["jpg"][int(i)] = P.jpg(cv2.resize(t, (64, 128), interpolation=cv2.INTER_AREA), 85)
                c["point"][int(i)] = k
        if k % 20 == 0:
            print(f"  point {k + 1}/{len(pts)}: {len(c['desc'])} crops", flush=True)
    cp.write_bytes(pickle.dumps(c))
    return c


FEAT = __import__("os").environ.get("PID_FEAT", "hist")     # dino | hist
MODE = __import__("os").environ.get("PID_MODE", "joint")    # joint (both halves at once) | half (per half + timing link)
_sh = __import__("os").environ.get("PID_SHARED")              # joint: "1" one colour model per player for both halves,
SHARED_ENV = None if _sh is None else _sh == "1"               # "0" one per half, unset: try both, the referee picks
SHARED = bool(SHARED_ENV)


def dino(mid, c, ids):
    """DINOv2 ViT-S/14 (Meta, Apache-2.0; torch.hub, ~85 MB) embedding of each crop: CLS + mean patch token. A
    learned description of the person that survives distance and light far better than colour histograms (3268 night,
    far crops). Cached in work/<id>/player_ids_dino.npz."""
    f = ROOT / "work" / mid / "player_ids_dino.npz"
    if f.exists():
        z = np.load(f)
        if len(z["ids"]) == len(ids) and (z["ids"] == ids).all():
            return z["X"]
    import torch
    import gpu
    dev = "cuda" if gpu.dev() == "cuda" else "cpu"
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for a in range(0, len(ids), 256):
            ims = [cv2.resize(P.unjpg(c["jpg"][int(i)]), (112, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
                   for i in ids[a:a + 256]]
            x = torch.from_numpy(np.stack(ims).copy()).to(dev).permute(0, 3, 1, 2).float() / 255
            o = m.forward_features((x - mean) / std)
            e = torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1)
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    X = np.concatenate(out)
    np.savez(f, ids=ids, X=X)
    return X


class Data:
    def __init__(self, pp, c, pts, mid=None):
        ids = np.array(sorted(c["desc"]))
        self.ids = ids
        self.X = dino(mid, c, ids) if FEAT == "dino" else np.array([c["desc"][i] for i in ids])
        self.X /= np.linalg.norm(self.X, axis=1, keepdims=True) + 1e-9
        self.t = pp["f"][ids] / P.FPS
        self.far = pp["xy"][ids, 1] > 0
        self.pt = np.array([c["point"][i] for i in ids])
        self.f = pp["f"][ids]
        self.pp_xy = np.asarray(pp["xy"])[ids]
        # units: a point's frames in pieces of <= UNIT_S (a clip that runs into a change of ends / a break,
        # 3274 point 153: 38 s, people walking past the baseline); ends are decided per unit
        fr_of = {}
        for r in range(len(ids)):
            fr_of.setdefault((int(self.pt[r]), int(self.f[r])), []).append(r)
        self.frames, self.unit_point, tps, upt = [], [], [], np.zeros(len(ids), int)
        last = None
        for (k, f) in sorted(fr_of):
            t = f / P.FPS
            if last is None or last[0] != k or t - last[1] > UNIT_S:
                self.frames.append([]); self.unit_point.append(k); tps.append([]); last = (k, t)
            rows = fr_of[(k, f)]
            self.frames[-1].append(([r for r in rows if self.far[r]], [r for r in rows if not self.far[r]]))
            tps[-1].append(t)
            upt[rows] = len(self.frames) - 1
        self.pt = upt
        self.npts = len(self.frames)
        self.tp = np.array([np.mean(x) for x in tps])
        self.t_first, self.t_last = np.array([x[0] for x in tps]), np.array([x[-1] for x in tps])
        self.unit_point = np.array(self.unit_point)
        self.target = None
        self.mid = mid
        self.flip, self.stay = changeovers(pp, [x[0] for x in tps], [x[-1] for x in tps])


ENDS = __import__("os").environ.get("PID_ENDS", "1") == "1"
ENDS_W = float(__import__("os").environ.get("PID_ENDS_W", "4"))


SEG_W = float(__import__("os").environ.get("PID_SEG_W", "2"))
SEG_LAM = 0.05


def ends_by_stretch(D, K=3, lam=SEG_LAM):
    """Which team is near in each unit, up to one global swap, from comparisons WITHIN one half only (2026-12-06:
    at Cupertino's camera angle one person on the far half looks less like himself on the near half than two
    different people on the same half do, so no comparison across the net can be trusted). The match is split at
    the breaks that look like a change of ends (changeovers); each stretch's near pair (and far pair) is compared
    with the near (far) pair of the 3 stretches before and after it, the similarity centred on each stretch's
    median; labels by exact DP, with a nudge towards a change at every such break (57 of 63 were real).
    Returns 0/1 per unit."""
    cand = [k for k in range(1, D.npts) if D.flip[k] < D.stay[k]]
    bounds = [0] + cand + [D.npts]
    segs = [list(range(a, b)) for a, b in zip(bounds[:-1], bounds[1:])]
    m = len(segs)
    M = np.zeros((m, 2, D.X.shape[1])); ok = np.zeros((m, 2), bool)
    for i, u in enumerate(segs):
        for h in (0, 1):
            sel = np.isin(D.pt, u) & (D.far if h == 0 else ~D.far)
            if sel.sum() >= 3:
                v = D.X[sel].mean(0); M[i, h] = v / (np.linalg.norm(v) + 1e-9); ok[i, h] = True
    S = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(max(0, i - K), min(m, i + K + 1)):
            hs = [h for h in (0, 1) if i != j and ok[i, h] and ok[j, h]]
            if hs:
                S[i, j] = np.mean([M[i, h] @ M[j, h] for h in hs])
    med = np.array([np.nanmedian(r) if np.isfinite(r).any() else 0.0 for r in S])
    C = np.where(np.isfinite(S), S - (med[:, None] + med[None, :]) / 2, 0)
    pf = np.log(0.9 / 0.1) * lam
    best = {(): (0.0, [])}
    for i in range(m):
        nb = {}
        for hist, (sc, path) in best.items():
            for z in (0, 1):
                v = sc + sum(C[i, i - d] * (1 if z == zj else -1) for d, zj in enumerate(reversed(hist), 1))
                if hist:
                    v += pf if z != hist[-1] else -pf
                key = (hist + (z,))[-K:]
                if key not in nb or v > nb[key][0]:
                    nb[key] = (v, path + [z])
        best = nb
    z = max(best.values(), key=lambda v: v[0])[1]
    lab = np.zeros(D.npts, int)
    for i, u in enumerate(segs):
        lab[u] = z[i]
    return lab


def changeovers(pp, first, last):
    """Cost of the far / near teams swapping (flip) or not (stay) between each unit and the one before, from the
    tracks alone (2026-12-06, Cupertino: the colour models grouped people by half of the court, near half lit blue,
    far half green, and dusk -> floodlights; 2 points in 5 were on the wrong team). At a change of ends the players
    walk round the net post and the break is long: in 3207 / 3268 / 3272 / 3274 / Cupertino someone stood within
    1 m of the net, outside the singles court, for >= 1.3 s at every change of ends (median 2-24 s) and for < 1.1 s
    at 98 % of the other breaks; breaks at a change of ends were >= 35 s, the others 22 s (median). Returns two arrays
    (unit 0 unused), in the same units as the appearance cost."""
    t = pp["f"] / P.FPS
    on = pp["on"] & (np.abs(pp["xy"][:, 1]) < 1.0) & (np.abs(pp["xy"][:, 0]) > 4.0)
    tf = np.sort(np.unique(t[on]))
    flip, stay = np.zeros(len(first)), np.zeros(len(first))
    for k in range(1, len(first)):
        a, b = last[k - 1], first[k]
        post = (np.searchsorted(tf, b) - np.searchsorted(tf, a, side="right")) / P.FPS
        ev = int(post >= 1.2) + int(b - a >= 34)
        pf = (0.002, 0.03, 0.9)[ev]
        flip[k], stay[k] = -ENDS_W * np.log(pf), -ENDS_W * np.log(1 - pf)
    return flip, stay


def centroids(D, assign, n, sigma):
    """C[k, p, h] = player p's colour around unit k on half h (0 far, 1 near). Separate near / far models: a far
    crop is small and soft, so one person near and far looks less alike than two people at the same distance
    (3268 / 3272: one model per player grouped people by distance instead of by who they are)."""
    C = np.zeros((D.npts, n, 2, D.X.shape[1]))
    W = None if sigma is None else np.exp(-0.5 * ((D.tp[:, None] - D.tp[None, :]) / sigma) ** 2)
    for p in range(n):
        g_all = D.X[assign == p].mean(0) if (assign == p).any() else np.zeros(D.X.shape[1])
        for h, half in ((0, D.far), (1, ~D.far)):
            m = (assign == p) & (half | SHARED)
            if m.sum() < 5:
                C[:, p, h] = g_all
                continue
            Xp = D.X[m]
            g = Xp.mean(0)
            if W is None:
                C[:, p, h] = g
                continue
            S = np.zeros((D.npts, D.X.shape[1])); N = np.zeros(D.npts)
            np.add.at(S, D.pt[m], Xp); np.add.at(N, D.pt[m], 1)
            C[:, p, h] = (W @ S + 5 * g) / (W @ N + 5)[:, None]
    C /= np.linalg.norm(C, axis=3, keepdims=True) + 1e-9
    return C


def point_costs(D, C, k, teams_list):
    """For point k and each (pairing, orientation): total cost and the sample -> player assignment."""
    out = []
    for teams in teams_list:
        res = []
        for far_team, near_team in (teams, teams[::-1]):
            cost, sol = 0.0, {}
            for far_rows, near_rows in D.frames[k]:
                for h, rows, tm in ((0, far_rows, far_team), (1, near_rows, near_team)):
                    if not rows:
                        continue
                    M = 1 - D.X[rows] @ C[k, list(tm), h].T            # rows x team players
                    r, cc = linear_sum_assignment(M)
                    cost += float(M[r, cc].sum())
                    sol.update({rows[a]: tm[b] for a, b in zip(r, cc)})
                    # people beyond the team's size on a half (ball pickers, neighbours) stay unassigned
            res.append((cost, sol, far_team))
        out.append(min(res, key=lambda z: z[0]) + (max(res, key=lambda z: z[0])[0], res))
    return out


def viterbi_ends(D, pc, Q):
    """Viterbi over (pairing, which team is far): a pairing change costs SWITCH; within a pairing, the far team
    may swap only at a cost that depends on the change-of-ends evidence (changeovers). Returns (q, o, total)."""
    S = 2 * Q
    cost = np.array([[pc[k][s // 2][4][s % 2][0] for s in range(S)] for k in range(D.npts)])
    tg = getattr(D, "target", None)
    if tg is not None:                      # the within-half stretch answer (ends_by_stretch): a nudge per unit
        cost += SEG_W * (np.arange(S)[None, :] % 2 != tg[:, None])
    acc = cost[0].copy(); back = np.zeros((D.npts, S), int)
    sq, so = np.arange(S) // 2, np.arange(S) % 2
    for k in range(1, D.npts):
        same_q = sq[:, None] == sq[None, :]
        T = np.where(same_q, np.where(so[:, None] == so[None, :], D.stay[k], D.flip[k]), SWITCH)
        tr = acc[:, None] + T
        back[k] = tr.argmin(0); acc = tr.min(0) + cost[k]
    s = np.zeros(D.npts, int); s[-1] = acc.argmin()
    for k in range(D.npts - 1, 0, -1):
        s[k - 1] = back[k, s[k]]
    return s // 2, s % 2, float(acc.min())


def fit(D, n, init_rows, iters=12):
    teams_list = PAIRS4 if n == 4 else [((0,), (1,))]
    assign = np.full(len(D.X), -1)
    C = np.repeat(np.repeat(D.X[init_rows][:, None], 2, 1)[None], D.npts, 0)
    best_q = None
    for it in range(iters):
        sigma = None if it < 4 else SIGMA
        if it > 0:
            C = centroids(D, assign, n, sigma)
        pc = [point_costs(D, C, k, teams_list) for k in range(D.npts)]
        Q = len(teams_list)
        if ENDS:
            q, o, total = viterbi_ends(D, pc, Q)
            new = np.full(len(D.X), -1)
            for k in range(D.npts):
                for r, p in pc[k][q[k]][4][o[k]][1].items():
                    new[r] = p
            if (new == assign).all() and sigma is not None:
                break
            assign, best_q, best_o, best_pc = new, q, o, pc
            continue
        # Viterbi over pairings
        cost = np.array([[pc[k][q][0] for q in range(Q)] for k in range(D.npts)])
        acc = cost[0].copy(); back = np.zeros((D.npts, Q), int)
        for k in range(1, D.npts):
            tr = acc[:, None] + SWITCH * (1 - np.eye(Q))
            back[k] = tr.argmin(0); acc = tr.min(0) + cost[k]
        q = np.zeros(D.npts, int); q[-1] = acc.argmin()
        for k in range(D.npts - 1, 0, -1):
            q[k - 1] = back[k, q[k]]
        new = np.full(len(D.X), -1)
        for k in range(D.npts):
            for r, p in pc[k][q[k]][1].items():
                new[r] = p
        total = float(acc.min())
        if (new == assign).all() and sigma is not None:
            break
        assign, best_q = new, q
    if ENDS:
        info = []
        for k in range(D.npts):
            r = best_pc[k][best_q[k]][4]
            o = best_o[k]
            info.append({"point": int(D.unit_point[k]) + 1, "n": sum(len(fr) + len(nr) for fr, nr in D.frames[k]),
                         "pairing": int(best_q[k]), "far_team": list(r[o][2]), "margin": round(r[1 - o][0] - r[o][0], 2)})
        return total, assign, info
    info = [{"point": int(D.unit_point[k]) + 1, "n": sum(len(fr) + len(nr) for fr, nr in D.frames[k]), "pairing": int(best_q[k]), "far_team": list(pc[k][best_q[k]][2]),
             "margin": round(pc[k][best_q[k]][3] - pc[k][best_q[k]][0], 2)} for k in range(D.npts)]
    return total, assign, info


def starts(D, n, m=12, seed=0):
    """Starting frames: 2 people on each half (or 1 + 1 in singles), spread over the match."""
    cand = []
    for k in range(D.npts):
        for far_rows, near_rows in D.frames[k]:
            if len(far_rows) == n // 2 and len(near_rows) == n // 2:
                cand.append(far_rows + near_rows)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cand), min(m, len(cand)), replace=False)
    return [cand[j] for j in pick]


def half_view(D, h):
    """D with only one half's people (h 0 far, 1 near): within one half everyone is at the same distance, so
    appearance compares like with like."""
    import copy
    E = copy.copy(D)
    E.frames = [[(fr if h == 0 else [], nr if h == 1 else []) for fr, nr in u] for u in D.frames]
    return E


def starts_half(D, h, n, m=12, seed=0):
    """Starting picks for one half: a frame with a full team on it (A), plus the frame whose team looks least like A
    (B, the other team): A's people -> players 0, 1; B's -> 2, 3."""
    cand = [u[h] for unit in D.frames for u in [unit_f for unit_f in unit] if len(u[h]) == n // 2]
    rng = np.random.default_rng(seed)
    out = []
    for j in rng.choice(len(cand), min(m, len(cand)), replace=False):
        A = cand[j]
        XA = D.X[A]
        sims = np.array([(D.X[B] @ XA.T).max() for B in cand])
        out.append(list(A) + list(cand[int(np.argmin(sims))]))
    return out


def link(D, n, res_far, res_near, H):
    """Far labels -> near labels. Timing first: when a team is on the near half, the other team is on the far half,
    so the far team seen in a unit must be the complement of the near team seen in it (no appearance needed).
    Then partners within a team by mean colour (H: colour-histogram features; partners differ clearly)."""
    from itertools import permutations
    (_, af, inf_f), (_, an, inf_n) = res_far, res_near
    allp = set(range(n))
    best = None
    for pi in permutations(range(n)):
        agree = sum(set(pi[x] for x in uf["far_team"]) == allp - set(un["far_team"])
                    for uf, un in zip(inf_f, inf_n) if uf["n"] and un["n"])
        sim = 0.0
        for p in range(n):
            mf, mn = af == p, an == pi[p]
            if mf.any() and mn.any():
                a, b = H[mf].mean(0), H[mn].mean(0)
                sim += float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        key = (agree, sim)
        if best is None or key > best[0]:
            best = (key, pi)
    (agree, sim), pi = best
    tot = sum(1 for uf, un in zip(inf_f, inf_n) if uf["n"] and un["n"])
    assign = an.copy()
    m = af >= 0
    assign[m] = np.array(pi)[af[m]]
    info = []
    for uf, un in zip(inf_f, inf_n):
        near_team = set(range(n)) - set(un["far_team"])          # in the near view "far_team" = team NOT on near
        far_team = sorted(pi[x] for x in uf["far_team"]) if uf["n"] and not un["n"] else sorted(allp - near_team)
        info.append({"point": un["point"], "far_team": far_team, "margin": round(min(uf["margin"], un["margin"]) if uf["n"] and un["n"] else (uf["margin"] if uf["n"] else un["margin"]), 2),
                     "pairing": next(k for k, pr in enumerate(PAIRS4) if tuple(far_team) in pr) if n == 4 else 0})
    return assign, info, {"link_agree": round(agree / max(tot, 1), 3), "link_units": tot, "perm": list(pi)}


def plausibility(info, lk):
    """Score-free check of an answer (lower = more like real tennis): ends change only between games, so a run of
    points at one end shorter than a game (4 points) in mid-match is impossible, and so is a change of ends inside a
    point's own pieces (other than a clip that ran into a change of ends). Plus the far / near links that disagree."""
    by_pt = {}
    for u in info:
        by_pt.setdefault(u["point"], []).append(tuple(u["far_team"]))
    seq = [max(set(v), key=v.count) for _, v in sorted(by_pt.items())]
    inside = sum(len(set(v)) > 1 for v in by_pt.values())
    runs = []
    for x in seq:
        if runs and runs[-1][0] == x:
            runs[-1][1] += 1
        else:
            runs.append([x, 1])
    short = sum(1 for x, ln in runs[1:-1] if ln < 4)
    # ends change every 2 games (~9 points): far fewer runs than that = "nobody ever changed ends", which is the
    # answer you get when people are told apart by distance instead of by who they are (3268 / 3272)
    few = max(0.0, 0.5 * len(seq) / 9 - len(runs))
    bad_link = (1 - lk["link_agree"]) * lk["link_units"] if lk else 0.0
    return {"short_runs": short, "runs": len(runs), "inside": inside, "bad_link": round(bad_link, 1),
            "score": round(3 * short + inside + bad_link + 10 * few, 1)}


def sub(D, u0, u1):
    """D restricted to units [u0, u1) (one line-up of the match)."""
    import copy
    rows = np.nonzero((D.pt >= u0) & (D.pt < u1))[0]
    remap = np.full(len(D.X), -1); remap[rows] = np.arange(len(rows))
    E = copy.copy(D)
    E.rows = rows
    E.X, E.t, E.far, E.f, E.ids = D.X[rows], D.t[rows], D.far[rows], D.f[rows], D.ids[rows]
    E.pt = D.pt[rows] - u0
    E.frames = [[([int(remap[r]) for r in fr], [int(remap[r]) for r in nr]) for fr, nr in u] for u in D.frames[u0:u1]]
    E.unit_point, E.npts, E.tp = D.unit_point[u0:u1], u1 - u0, D.tp[u0:u1]
    E.t_first, E.t_last = D.t_first[u0:u1], D.t_last[u0:u1]
    E.flip, E.stay = D.flip[u0:u1].copy(), D.stay[u0:u1].copy()
    E.flip[0] = E.stay[0] = 0.0
    E.target = None
    return E


def best_fit(E, n, m=12, seg=True):
    """The usual fit (both nudge directions, m starts) on a view; -> (total, assign, info)."""
    best = None
    sg = ends_by_stretch(E) if (ENDS and seg and E.npts > 2) else None
    for mm in ((0, 1) if sg is not None else (None,)):
        E.target = None if mm is None else sg ^ mm
        for rows in starts(E, n, m):
            r = fit(E, n, rows)
            if best is None or r[0] < best[0]:
                best = r
    E.target = None
    return best


LINEUP_GAP = float(__import__("os").environ.get("PID_LINEUP_GAP", "60"))    # s: people only change during a break
LINEUP_WIN = 900.0                                                             # s: compared either side of it


def break_units(D, gap=LINEUP_GAP):
    """Units that start after a break of >= gap s between two points."""
    return [k for k in range(1, D.npts) if D.unit_point[k] != D.unit_point[k - 1] and D.t_first[k] - D.t_last[k - 1] >= gap]


def compare_break(D, k, lo, hi, n=4, win=LINEUP_WIN):
    """The 4 people just before unit k vs just after: each side fitted on its own (<= win s, not past lo / hi),
    then each player's colour at the break compared WITHIN each half (never across the net: Cupertino). Returns
    (similarity matrix before x after, matched pairs [(p_before, p_after, sim)], partners changed?: the usual pairs
    of the 8 units before vs the 8 after, people matched across the break)."""
    a = max(lo, int(np.searchsorted(D.tp, D.tp[k - 1] - win)))
    b = min(hi, int(np.searchsorted(D.tp, D.tp[k] + win)))
    side = []
    for u0, u1, at in ((a, k, -1), (k, b, 0)):
        E = sub(D, u0, u1)
        if E.npts < 3 or not starts(E, n, 1):
            return None
        _, assign, info = best_fit(E, n, m=8)
        q = [u["pairing"] for u in info]
        side.append((centroids(E, assign, n, SIGMA)[at], q[-8:] if at else q[:8]))
    (Cb, qb), (Ca, qa) = side
    S = np.einsum("phd,qhd->pqh", Cb, Ca).mean(2)
    r, c = linear_sum_assignment(-S)
    swapped = None
    if n == 4:
        from collections import Counter
        back = {int(y): int(x) for x, y in zip(r, c)}
        pairs = lambda q, m: frozenset(frozenset(m.get(x, x) for x in t) for t in PAIRS4[q])
        tb = Counter(pairs(q, {}) for q in qb).most_common(1)[0][0]
        ta = Counter(pairs(q, back) for q in qa).most_common(1)[0][0]
        swapped = tb != ta
    return S, [(int(x), int(y), round(float(S[x, y]), 3)) for x, y in zip(r, c)], swapped


LINEUPS = __import__("os").environ.get("PID_LINEUPS", "1") == "1"
LINEUP_THR = float(__import__("os").environ.get("PID_LINEUP_THR", "0"))     # research: a person this unlike = new
LINK_THR = float(__import__("os").environ.get("PID_LINK_THR", "0.80"))       # the same person in a later line-up
# ON by default since 2026-12-21 (owner's OK; PID_LINEUP_SWAP=0 = the old way): a partner swap among the same 4 people
# with no score typed for it. Old way: the least-alike break (3276: 141, real 113; 3207 simulated: 55, real 39). Now:
# the breaks after the previous change where the usual pairs differ either side, the one whose least-alike person is
# MOST alike (nobody new): 113 and 39.
LINEUP_SWAP = __import__("os").environ.get("PID_LINEUP_SWAP", "1") == "1"


def norm_name(x):
    return " ".join(str(x).lower().split())


def camera_follows(mid):
    """Match setup's "Camera stays behind one player" (moved at each change of ends, so the same side is always
    near): score.json, else the New match window's job. Then the teams never swap ends on the video."""
    for f in ("score.json", "app_job.json"):
        try:
            d = json.loads((ROOT / "output" / str(mid) / f).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        v = d.get("camera_follows", (d.get("opts") or {}).get("camera_follows"))
        if v is not None:
            return bool(v)
    return False


def told_lineups(mid):
    """The line-ups the user typed (Match setup / New match "Who played": score.json, else app_job.json "lineups"):
    [{"teams": [[name, name], [name, name]], "sets": [[a, b], ...]}], or []."""
    for f in ("score.json", "app_job.json"):
        try:
            L = json.loads((ROOT / "output" / str(mid) / f).read_text(encoding="utf-8")).get("lineups") or []
        except (OSError, ValueError, TypeError):
            continue
        rows = [r for r in L if isinstance(r, dict) and any(norm_name(x) for t in r.get("teams") or [] for x in t)]
        if rows:
            return rows
    try:                                     # a new match still being cut: the New match window's rows are on its job
        jobs = json.loads((ROOT / "output" / "_app" / "jobs.json").read_text(encoding="utf-8"))
        jobs = jobs if isinstance(jobs, list) else jobs.get("jobs", [])
        for j in reversed(jobs):
            if j.get("mid") == str(mid) and (j.get("opts") or {}).get("lineups"):
                return [r for r in j["opts"]["lineups"] if any(norm_name(x) for t in r.get("teams") or [] for x in t)]
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return []


def row_key(r):
    return frozenset(frozenset(norm_name(x) for x in t if norm_name(x)) for t in r["teams"])


def people_groups(rows):
    """One part per told line-up (consecutive identical rows merged). 3276: the pairing Viterbi did not see the
    partner swap among the same 4 (G/Snow -> G/Jody), so a row with new partners is a part of its own too, its people
    all linked to the part before. -> [(set of names, [row indices])]."""
    out = []
    for j, r in enumerate(rows):
        ppl = frozenset(norm_name(x) for t in r["teams"] for x in t if norm_name(x))
        if out and row_key(rows[out[-1][1][-1]]) == row_key(r):
            out[-1][1].append(j)
        else:
            out.append((ppl, [j]))
    return out


def told_relations(rows, groups):
    """Per part j >= 1 where exactly 2 people stayed: (partners in the last row before?, partners in the first row
    here?)."""
    out = {}
    key = norm_name
    for j in range(1, len(groups)):
        stay = groups[j][0] & frozenset().union(*[g[0] for g in groups[:j]])
        if len(stay) != 2:
            continue
        a, b = sorted(stay)
        team = lambda r, x: next((i for i, t in enumerate(r["teams"]) if x in {key(y) for y in t}), None)
        last, first = rows[groups[j - 1][1][-1]], rows[groups[j][1][0]]
        if a in {key(y) for t in last["teams"] for y in t} and b in {key(y) for t in last["teams"] for y in t}:
            out[j] = (team(last, a) == team(last, b), team(first, a) == team(first, b))
        else:
            out[j] = (None, team(first, a) == team(first, b))
    return out


def find_lineups(D, n, log=print):
    """Line-up changes (the user 2026-12-06: a set and a half, then two people left and two others came in, then the
    partners swapped; 6 people in one recording). Colour alone cannot tell a new person from the same person in other
    light: at the breaks of 3207 / 3268 / 3272 / 3274 / Cupertino, where nobody changed, the least-alike person of
    the 4 scored 0.44-0.92 (median ~0.75) on the same-person likeness below, so no threshold separates them. So the
    user says what was played ("Who played" line-ups): with G groups of different people, the G - 1 long breaks
    whose least-alike person is least alike are the changes. Line-ups marked by hand (lineups.json) are added.
    -> unit bounds of the parts [(u0, u1)]. Partners swapping among the same 4 stay one part (the pairing Viterbi)."""
    ks = break_units(D)
    forced = forced_splits(D)
    rows = told_lineups(getattr(D, "mid", None))
    groups = people_groups(rows)
    want = max(0, len(groups) - 1 - len(forced))
    cuts, scored, swapped = [], {}, {}
    if want or LINEUP_THR > 0:
        for k in ks:
            # 20 min either side, across other breaks (3276: bounding each side by the next break left 5 points)
            r = compare_break(D, k, 0, D.npts, n, win=1200.0)
            if r is None:
                continue
            sims = sorted(x[2] for x in r[1])
            scored[k] = sims[0]
            swapped[k] = r[2]
            log(f"  break before point {int(D.unit_point[k]) + 1} ({D.t_first[k] - D.t_last[k - 1]:.0f} s): "
                f"same-person likeness {sims}")
            if LINEUP_THR > 0 and sims[0] < LINEUP_THR:
                cuts.append(k)
    if want and scored and not forced:
        # where each change should be from the scores typed per line-up (3276: low evening sun made the last
        # breaks look like new people, 0.52 vs 0.79 at the real change after 13 of 27 games): only breaks within
        # 15 % of the match of the expected place count, the least alike there wins
        games = [sum(a + b for a, b in (rows[i].get("sets") or [])) for i in range(len(rows))]
        g_of = [sum(games[i] for i in g[1]) for g in groups]
        npt = int(D.unit_point[-1]) + 1
        used = set()
        for j in range(1, len(groups)):
            near = None
            if all(games) and sum(g_of):
                f = sum(g_of[:j]) / sum(g_of)
                near = [k for k in scored if abs((int(D.unit_point[k]) + 1) / npt - f) <= 0.15 and k not in used]
                log(f"  line-up {j + 1} expected near point {f * npt:.0f} (from the scores)")
            pool = near or [k for k in scored if k not in used]
            if pool and groups[j][0] == groups[j - 1][0] and near is not None:
                # new partners, same people: nothing to see in the colours, the scores place it
                k = min(pool, key=lambda k: abs((int(D.unit_point[k]) + 1) / npt - f))
                used.add(k)
                cuts.append(k)
            elif pool and near is None and groups[j][0] != groups[j - 1][0]:
                # new people, no scores typed to place it (2026-12-14): the longest break. People leaving and
                # arriving take time, and colours can't see it on a hazy lens (3278: the real change, a 6-min
                # break, looked MORE alike than 12 breaks with nobody new; 3276 without its scores: 128 s, the
                # longest, is the change, while the least-alike break was 5 points late)
                k = max(pool, key=lambda k: D.t_first[k] - D.t_last[k - 1])
                used.add(k)
                cuts.append(k)
            elif (pool and LINEUP_SWAP and near is None and groups[j][0] == groups[j - 1][0]
                  and [k for k in pool if swapped.get(k) and k > max(cuts, default=0)]):
                # same people, new partners, no score (PID_LINEUP_SWAP): where the pairs change, nobody new
                k = max((k for k in pool if swapped.get(k) and k > max(cuts, default=0)), key=lambda k: scored[k])
                used.add(k)
                cuts.append(k)
            elif pool:
                k = min(pool, key=lambda k: scored[k])
                used.add(k)
                cuts.append(k)
    elif want:
        cuts += [k for k in sorted(scored, key=scored.get)[:want]]
    cuts = sorted(set(cuts) | set(forced))
    b = [0] + cuts + [D.npts]
    return [(a, c) for a, c in zip(b[:-1], b[1:]) if c > a]


def forced_splits(D):
    """Line-up changes the user marked (work/<id>/lineups.json {"splits_s": [raw s]}): the unit starting at or
    right after each time."""
    mid = getattr(D, "mid", None)
    try:
        sp = json.loads((ROOT / "work" / mid / "lineups.json").read_text()).get("splits_s") or []
    except (OSError, ValueError, TypeError):
        return []
    out = []
    for s_ in sp:
        k = int(np.searchsorted(D.t_first, float(s_) - 0.5))
        if 0 < k < D.npts:
            while k < D.npts and D.unit_point[k] == D.unit_point[k - 1]:
                k += 1                      # whole points only
            if k < D.npts:
                out.append(k)
    return out


def fit_part(E, n):
    """Both colour models on one line-up, the referee picks (as run() does for a whole match)."""
    global SHARED
    cands = []
    for sh in ((False, True) if SHARED_ENV is None else (SHARED_ENV,)):
        SHARED = sh
        best = best_fit(E, n)
        cands.append((plausibility(best[2], None)["score"], sh, best))
    sc, SHARED, best = min(cands, key=lambda z: z[0])
    return best, SHARED


def best_link(S, gids, k, rel, prev_teams, far0, teams0):
    """The k people of this line-up who played before: the k (earlier person, person here) pairs of highest likeness
    such that, when the rows say the two who stayed were partners (or opponents) before and here, they were in the
    video too. -> [(row of S, person here)]."""
    import itertools
    best, best_sc = [], -1e9
    part_of = lambda teams, a: next((i for i, t in enumerate(teams or []) if a in t), None)
    for olds in itertools.combinations(range(len(gids)), k):
        for news in itertools.permutations(range(S.shape[1]), k):
            if rel == "swap" and prev_teams is not None and teams0 is not None and k == S.shape[1]:
                # same people, new partners (the rows say so): the pairs here must differ from the pairs before
                g = {b: gids[a] for a, b in zip(olds, news)}
                now = {frozenset(g[x] for x in t) for t in teams0}
                if now == {frozenset(t) for t in prev_teams}:
                    continue
            elif rel is not None and rel != "swap" and k == 2:
                if prev_teams is not None and rel[0] is not None:
                    same = part_of(prev_teams, gids[olds[0]]) == part_of(prev_teams, gids[olds[1]])
                    if same != rel[0]:
                        continue
                if teams0 is not None and (part_of(teams0, news[0]) == part_of(teams0, news[1])) != rel[1]:
                    continue
            sc = sum(S[a, b] for a, b in zip(olds, news))
            if sc > best_sc:
                best, best_sc = list(zip(olds, news)), sc
    return best


def part_looks(E, assign, n):
    """Each local player's mean colour per half over the whole part: M[p, h] (unit) and crop counts N[p, h]."""
    M = np.zeros((n, 2, E.X.shape[1])); N = np.zeros((n, 2))
    for p in range(n):
        for h, half in ((0, E.far), (1, ~E.far)):
            sel = (assign == p) & half
            N[p, h] = sel.sum()
            if sel.any():
                v = E.X[sel].mean(0); M[p, h] = v / (np.linalg.norm(v) + 1e-9)
    return M, N


def name_parts(fits, rows_of_part, n, log=print):
    """Players linked across line-ups through the user's rows (3276: colour across one break linked a man who left
    to a man who arrived). Each part's 4 people must take its row's names so that the video's pairs (its main
    pairing) are the row's pairs: 8 ways per part. Of all the combinations, the one where every name looks most like
    itself across its parts (mean colour over each whole part, compared within each half) wins. The video can't
    tell e.g. the two who stayed all evening apart, so a mirror solution ties; the user flips it (Players window).
    -> per part {local player: name}."""
    import itertools
    from collections import Counter
    opts = []
    for (E, assign, info), row in zip(fits, rows_of_part):
        q = Counter(u["pairing"] for u in info).most_common(1)[0][0] if info else 0
        lt = PAIRS4[q] if n == 4 else ((0,), (1,))
        rt = [[norm_name(x) for x in t if norm_name(x)] for t in row["teams"]]
        o = []
        for a, b in ((0, 1), (1, 0)):
            for pa in itertools.permutations(rt[a]):
                for pb in itertools.permutations(rt[b]):
                    if len(pa) == len(lt[0]) and len(pb) == len(lt[1]):
                        o.append({**dict(zip(lt[0], pa)), **dict(zip(lt[1], pb))})
        opts.append(o or [{p: f"?{p}" for p in range(n)}])
    looks = [part_looks(E, assign, n) for E, assign, _ in fits]

    def sim(a, pa, b, pb):
        (Ma, Na), (Mb, Nb) = looks[a], looks[b]
        hs = [h for h in (0, 1) if Na[pa, h] >= 3 and Nb[pb, h] >= 3]
        return float(np.mean([Ma[pa, h] @ Mb[pb, h] for h in hs])) if hs else 0.0
    best, best_sc = None, -1e9
    for combo in itertools.product(*opts):
        sc = 0.0
        for a in range(len(combo)):
            inv_a = {v: k for k, v in combo[a].items()}
            for b in range(a + 1, len(combo)):
                for nm, pb in ((v, k) for k, v in combo[b].items()):
                    if nm in inv_a:
                        sc += sim(a, inv_a[nm], b, pb) / (b - a)
        if sc > best_sc:
            best, best_sc = combo, sc
    log(f"  names across line-ups: {[dict(sorted(x.items())) for x in best]} (score {best_sc:.2f})")
    return list(best)


def run_lineups(D, parts, n, log=print, keep=None, rel=None, rows_of_part=None):
    """Each line-up fitted on its own (4 people), then its people matched to the people seen before (their colour at
    their last appearance vs this line-up's first, within each half): a match keeps the earlier number, anyone else
    gets a new one. -> (total, assign over D, info with global numbers, lineups, variants)."""
    assign_g = np.full(len(D.X), -1)
    info_all, lineups, last_C, total, nxt, var, prev_teams = [], [], {}, 0.0, 0, [], None
    fits = []
    for u0, u1 in parts:
        E = sub(D, u0, u1)
        (tot, assign, info), sh = fit_part(E, n)
        fits.append((E, assign, info, tot, sh))
    named = None
    if rows_of_part and len(rows_of_part) == len(parts):
        named = name_parts([(E, a, i) for E, a, i, _, _ in fits], rows_of_part, n, log)
    gid_of = {}
    for j, (u0, u1) in enumerate(parts):
        E, assign, info, tot, sh = fits[j]
        total += tot
        C = centroids(E, assign, n, SIGMA)
        mp, new = {}, []
        if named is not None:
            for p in range(n):
                nm = named[j][p]
                if nm not in gid_of:
                    gid_of[nm] = nxt; nxt += 1
                    if j:
                        new.append(gid_of[nm])
                mp[p] = gid_of[nm]
        elif last_C:
            gids = sorted(last_C)
            S = np.array([[float(np.mean([last_C[g][h] @ C[0, p, h] for h in (0, 1)])) for p in range(n)] for g in gids])
            r, c = linear_sum_assignment(-S)
            pairs = sorted(zip(r, c), key=lambda z: -S[z[0], z[1]])
            if keep is not None and j < len(keep):      # the told line-ups say how many people were seen before
                pairs = best_link(S, gids, keep[j], (rel or {}).get(j), prev_teams, info[0]["far_team"] if info else None,
                                  PAIRS4[info[0]["pairing"]] if info and n == 4 else None)
            else:
                pairs = [z for z in pairs if S[z[0], z[1]] >= LINK_THR]
            for a, b in pairs:
                mp[int(b)] = gids[a]
            log(f"  line-up {j + 1}: likeness to earlier people " +
                ", ".join(f"{gids[a]}~{int(b)} {S[a, b]:.3f}" for a, b in zip(r, c)))
        for p in range(n):
            if p not in mp:
                mp[p] = nxt; new.append(nxt); nxt += 1
        if named is not None and j == 0:
            new = []
        for p in range(n):
            last_C[mp[p]] = C[-1, p]
        ok = assign >= 0
        assign_g[E.rows[ok]] = [mp[int(x)] for x in assign[ok]]
        for u in info:
            u["far_team"] = [mp[int(x)] for x in u["far_team"]]
            u["_local"] = PAIRS4[u["pairing"]] if n == 4 else None
            q = PAIRS4[u["pairing"]] if n == 4 else ((0,), (1,))
            u["teams"] = [[mp[x] for x in t] for t in q]
            u["lineup"] = j
        prev_teams = None
        if info:
            prev_teams = [[mp[x] for x in t] for t in (PAIRS4[info[-1]["pairing"]] if n == 4 else ((0,), (1,)))]
        for u in info:
            u.pop("_local", None)
        info_all += info
        first = info[0] if info else {"teams": [[mp[p] for p in range(n)]]}
        lineups.append({"from_point": int(D.unit_point[u0]) + 1, "players": [mp[p] for p in range(n)],
                        "teams": first["teams"], "new": new if j else []})
        var.append({"shared": bool(sh)})
    return total, assign_g, info_all, lineups, var, nxt


LOOK_BANDS = [(0.0, .14), (.18, .48), (.50, .72), (.88, 1.0)]         # hat, shirt, shorts, shoes
LOOK_W = np.repeat([.5, 1., 1., .4], 3) * np.tile([.5, 1.5, 1.5], 4)     # the colour counts more than the brightness


def _clothes(j):
    """The middle colour (Lab) of hat, shirt, shorts and shoes of one crop, from the middle of the body."""
    im = cv2.cvtColor(P.unjpg(j), cv2.COLOR_BGR2LAB).astype(float)
    h, w = im.shape[:2]
    return np.concatenate([np.median(im[int(a * h):int(b * h), int(.3 * w):int(.7 * w)].reshape(-1, 3), 0)
                           for a, b in LOOK_BANDS]) * LOOK_W


def partner_signs(d_near, d_far):
    """d_*: one row per picture with both partners in it, clothes of a minus clothes of b as labelled now. The light
    and the background are the same for both, so they cancel out. -> (value per near row, per far row, near axis, far
    axis): positive = the labels are right, negative = the two are swapped."""
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)

    def settle(d, v, hold=None):
        for _ in range(8):
            s = np.sign(d @ v)
            s[s == 0] = 1
            v = unit((d * s[:, None]).mean(0))
            if hold is not None:
                v = unit(v + hold)
        return v
    vn = settle(d_near, unit(np.median(d_near, 0)))
    vf = settle(d_far, vn, vn) if len(d_far) else vn
    return d_near @ vn, d_far @ vf, vn, vf


def settle_partners(D, c, assign, info, log=print):
    """Who of two partners is who, picture by picture, from their clothes against each other (2026-12-27). The colour
    models above keep each end apart, and far crops are small with a lot of net and fence in them: they came to tell
    "the one at the net" from "the one at the baseline", so far partners were swapped on up to 9 in 10 points (3268,
    3274, 3275, 3277, the first DJI match). Teams and ends are not touched. Partners dressed alike stay as they were."""
    teams_of = [[tuple(sorted(int(x) for x in t)) for t in (u.get("teams") or PAIRS4[u["pairing"]])] for u in info]
    X, frames = {}, {}
    for r in np.nonzero(assign >= 0)[0]:
        p = int(assign[r])
        tm = next((t for t in teams_of[D.pt[r]] if p in t), None)
        if tm is None or len(tm) != 2:
            continue
        X[r] = _clothes(c["jpg"][int(D.ids[r])])
        frames.setdefault((tm, 0 if D.far[r] else 1, int(D.pt[r]), int(D.f[r])), {})[p] = r
    new, changed = assign.copy(), 0
    for tm in sorted({k[0] for k in frames}):
        a, b = tm
        keys = {h: [k for k, g in frames.items() if k[0] == tm and k[1] == h and len(g) == 2] for h in (0, 1)}
        if len(keys[1]) < 20:
            continue
        d = {h: np.array([X[frames[k][a]] - X[frames[k][b]] for k in keys[h]]).reshape(-1, len(LOOK_W)) for h in (0, 1)}
        z1, z0, vn, vf = partner_signs(d[1], d[0])
        for h, z, v in ((1, z1, vn), (0, z0, vf)):
            if len(z) < 10:
                continue
            by = {}
            for k, val in zip(keys[h], z):
                by.setdefault(k[2], []).append(val > 0)
            agree = float(np.mean([max(np.mean(x), 1 - np.mean(x)) for x in by.values()]))
            typical = float(np.median(np.abs(z)))
            if typical < 12 or agree < (0.8 if typical >= 30 else 0.88):        # dressed too much alike to tell this way
                log(f"  partners {a} / {b} {'near' if h else 'far'}: too alike to check by clothes "
                    f"({agree:.2f}, {typical:.0f})")
                continue
            mid = float(np.median([(X[frames[k][a]] + X[frames[k][b]]) @ v / 2 for k in keys[h]]))
            say = {}                                # unit -> [(frame, row, player)] settled by the clothes
            for k, val in zip(keys[h], z):
                if abs(val) >= 0.25 * typical:
                    g = frames[k]
                    pa, pb = (a, b) if val > 0 else (b, a)
                    new[g[a]], new[g[b]] = pa, pb
                    say.setdefault(k[2], []).extend([(k[3], g[a], pa), (k[3], g[b], pb)])
            for k, g in frames.items():             # the rest: like the settled picture next to it, else alone
                if k[0] != tm or k[1] != h or (len(g) == 2 and any(k[3] == q[0] for q in say.get(k[2], []))):
                    continue
                near_f = sorted(say.get(k[2], []), key=lambda q: abs(q[0] - k[3]))[:2]
                if len(near_f) == 2 and abs(near_f[0][0] - k[3]) <= 15:
                    box = {q[2]: D.pp_xy[q[1]] for q in near_f}
                    if len(box) == 2:
                        cost = {p: {q: float(np.hypot(*(D.pp_xy[r] - box[q]))) for q in tm} for p, r in g.items()}
                        if len(g) == 2:
                            keep = cost[a][a] + cost[b][b] <= cost[a][b] + cost[b][a]
                            new[g[a]], new[g[b]] = (a, b) if keep else (b, a)
                        else:
                            (p, r), = g.items()
                            new[r] = a if cost[p][a] <= cost[p][b] else b
                        continue
                if len(g) == 1:
                    (p, r), = g.items()
                    off = float(X[r] @ v) - mid
                    if abs(off) >= 0.25 * typical:
                        new[r] = a if off > 0 else b
    changed = int((new != assign).sum())
    log(f"  partners by their clothes: {changed} of {len(X)} pictures changed")
    return new


PARTNERS = __import__("os").environ.get("PID_PARTNERS", "1") == "1"


def run(mid, n=None, sheet=True):
    crt = courtmod.load(mid)
    pp = P.load_people(mid, crt)
    pts, _ = P.load_points(mid)
    if n is None:
        try:
            n = json.loads((ROOT / "output" / mid / "players.json").read_text())["n_players"]
        except Exception:
            n = 4
    c = gather(mid, pp, P.find_video(mid), pts)
    D = Data(pp, c, pts, mid)
    if camera_follows(mid):                     # the camera moves with one player: never a swap of ends on the video
        D.flip[:] = 1e6
        D.stay[:] = 0.0
        print("  camera stays behind one player: no changes of ends", flush=True)
    print(f"{mid}: {len(D.X)} crops in {len(pts)} points ({D.npts} units), {n} players", flush=True)
    parts = find_lineups(D, n) if (LINEUPS and n == 4) else [(0, D.npts)]
    lineups, n_on = None, n
    if len(parts) > 1:
        groups = people_groups(told_lineups(mid))
        keep = None
        if len(groups) == len(parts):           # per part: how many of its people played in an earlier part
            keep = [len(g[0] & frozenset().union(*[x[0] for x in groups[:j]])) if j else 0 for j, g in enumerate(groups)]
        rel = told_relations(told_lineups(mid), groups) if keep else None
        rel = dict(rel or {})
        for j in range(1, len(groups)):
            if keep and groups[j][0] == groups[j - 1][0]:
                rel[j] = "swap"
        rows_t = told_lineups(mid)
        rows_of_part = [rows_t[g[1][0]] for g in groups] if len(groups) == len(parts) else None
        total, assign, info, lineups, var, n = run_lineups(D, parts, n_on, keep=keep, rel=rel, rows_of_part=rows_of_part)
        print(f"  {len(parts)} line-ups, {n} people: {lineups}", flush=True)
        lk = None
    elif MODE == "joint":
        # two colour models: one per player (3207) or one per player per half (3268 night, 3272); each fitted from
        # 12 starts, then the referee (plausibility: does the change of ends look like tennis?) picks
        global SHARED
        cands = []
        for sh in ((False, True) if SHARED_ENV is None else (SHARED_ENV,)):
            SHARED = sh
            best = None
            # each start twice: nudged towards the within-half stretch answer one way round, then the other
            seg = ends_by_stretch(D) if ENDS else None
            for m in ((0, 1) if seg is not None else (None,)):
                D.target = None if m is None else seg ^ m
                for j, rows in enumerate(starts(D, n)):
                    r = fit(D, n, rows)
                    if best is None or r[0] < best[0]:
                        best = r
            D.target = None
            pl = plausibility(best[2], None)
            print(f"  colour model {'per player' if sh else 'per player per half'}: plausibility {pl}", flush=True)
            cands.append((pl["score"], sh, best))
        _, SHARED, (total, assign, info) = min(cands, key=lambda z: z[0])
        lk = None
    res = []
    for h in ((0, 1) if MODE == "half" and len(parts) == 1 else ()):
        E = half_view(D, h)
        best = None
        for j, rows in enumerate(starts_half(E, h, n)):
            r = fit(E, n, rows)
            if best is None or r[0] < best[0]:
                best = r
        print(f"  {'far' if h == 0 else 'near'} half: cost {best[0]:.1f}", flush=True)
        res.append(best)
    if MODE == "half" and len(parts) == 1:
        H = np.array([c["desc"][i] for i in D.ids])
        assign, info, lk = link(D, n, res[0], res[1], H)
        total = res[0][0] + res[1][0]
        print(f"  link far -> near: {lk}", flush=True)
    if PARTNERS and MODE == "joint" and n_on == 4:
        assign = settle_partners(D, c, assign, info)
    # clear-cut samples (naming pictures): the crop looks clearly more like its player than like anyone else
    C = centroids(D, assign, n, SIGMA)
    sure = []
    for r in np.nonzero(assign >= 0)[0]:
        h = 0 if D.far[r] else 1
        d = 1 - C[D.pt[r], :, h] @ D.X[r]
        own = d[assign[r]]
        if own + 0.05 < np.delete(d, assign[r]).min():
            sure.append(int(D.ids[r]))
    for u in info:                          # point start times, so the app can match points after cut edits
        u["t0"] = round(pts[u["point"] - 1][0], 2)
        if "teams" not in u:
            u["teams"] = [list(t) for t in (PAIRS4[u["pairing"]] if n == 4 else ((0,), (1,)))]
            u["lineup"] = 0
    if lineups:
        for L in lineups:
            L["from_s"] = round(pts[L["from_point"] - 1][0], 1)
    out = {"match": mid, "n_players": n, "on_court": n_on, "lineups": lineups, "cost": round(total, 1), "link": lk, "sure": sure, "plausibility": plausibility(info, lk),
           "variant": {"feat": FEAT, "mode": MODE, "shared": SHARED, "sigma": SIGMA} if not lineups else
                      {"feat": FEAT, "mode": "lineups", "parts": var, "sigma": SIGMA},
           "points": info,
           "det_player": {int(D.ids[r]): int(p) for r, p in enumerate(assign) if p >= 0}}
    (ROOT / "work" / mid / "player_ids.json").write_text(json.dumps(out))
    runs = []
    for k, r in enumerate(info):
        key = (r["lineup"], r["pairing"])
        if runs and runs[-1][0] == key:
            runs[-1][2] = k
        else:
            runs.append([key, k, k])
    pts_t = [pts[u["point"] - 1][0] for u in info]
    out["pairing_runs"] = [{"from_point": info[a]["point"], "to_point": info[b]["point"], "from_s": round(pts_t[a], 1),
                            "lineup": v[0], "teams": info[a]["teams"]} for v, a, b in runs]
    (ROOT / "work" / mid / "player_ids.json").write_text(json.dumps(out))
    print("  pairing runs (points):", [(info[a]["teams"], info[a]["point"], info[b]["point"]) for v, a, b in runs])
    low = sorted(range(D.npts), key=lambda k: info[k]["margin"])[:8]
    print("  least sure units (point, margin):", [(info[k]["point"], info[k]["margin"]) for k in low])
    if sheet:
        sheets(mid, D, c, assign, n)
    return out


def sheets(mid, D, c, assign, n, per=60):
    """One sheet per player: `per` crops evenly spread over the match, each with its point number."""
    for p in range(n):
        rows = np.nonzero(assign == p)[0]
        rows = rows[np.argsort(D.t[rows])]
        pick = rows[np.linspace(0, len(rows) - 1, min(per, len(rows))).astype(int)]
        tiles = []
        for r in pick:
            im = P.unjpg(c["jpg"][int(D.ids[r])])
            im = cv2.copyMakeBorder(im, 14, 0, 1, 1, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(im, f"{D.unit_point[D.pt[r]] + 1}{'f' if D.far[r] else 'n'}", (2, 11), 0, 0.38, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 15:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 15]) for i in range(0, len(tiles), 15)])
        cv2.imwrite(str(ROOT / "output" / mid / f"player_ids_sheet_p{p}.jpg"), grid)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--n", type=int); ap.add_argument("--no-sheet", action="store_true")
    a = ap.parse_args()
    run(a.mid, a.n, not a.no_sheet)
