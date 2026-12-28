"""Which pair is at the far end, from the video (player_ids.json), as a soft cue for the score decode (2026-12-03).

On in review.Match since 2026-12-27 (BWEH_PAIR_CUE=0 switches it off). The player numbering of player_ids.json is not tied to the
score's teams, so the cue does not need names or team order: the pair split seen most often ({A, B} vs the other two)
is mapped to the score's teams by the decode itself (both ways are tried, the better whole-match score wins). Points
whose far pair is not one of the two dominant pairs (a mixed pair = a wrong identity) give no cue.

Only the NEAR/FAR team arrangement is scored here (state.near vs the pair the video sees at the far end), not the
serving team: the server's end is already a cue (pose), and serving team = team at the server's end, so scoring the
serving team again would count pose's end twice.

    python pair_cue.py stats          # agreement of the video's far pair with the user's scores, by margin
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import scoring

ROOT = Path(__file__).resolve().parents[1]
ON = os.environ.get("BWEH_PAIR_CUE", "1") == "1"
MIN_MARGIN = float(os.environ.get("BWEH_PAIR_MIN", "2.0"))
# P(the video's far pair is right) by margin, a fixed ramp (stated before the test): 0.75 at margin 2, 0.95 from 10 up
ACC_LO, ACC_HI, M_LO, M_HI = 0.75, 0.95, 2.0, 10.0


# research only: 3274's player_ids.json numbers the 174-point list of 2026-11-22/23 (points.csv changed since)
OLD_POINTS = {"3274": (ROOT / "output" / "3274" / "points_before_cutfix.csv", False)}


def acc_of(margin):
    if margin < MIN_MARGIN:
        return None
    a = ACC_LO + (ACC_HI - ACC_LO) * min(max((margin - M_LO) / (M_HI - M_LO), 0.0), 1.0)
    return min(0.995, float(os.environ.get("BWEH_PAIR_ACC_SCALE", "1.0")) * (a - 0.5) + 0.5)   # scale: research only


def load_far(mid, starts, points_csv=None, check_time=True):
    """[(frozenset far players, margin) | None] per start time, from work/<id>/player_ids.json (read only).
    Rows without times are numbered by points.csv; they are used only while points.csv is not newer (as review.py)."""
    f = ROOT / "work" / mid / "player_ids.json"
    try:
        d = json.loads(f.read_text())
    except Exception:
        return [None] * len(starts)
    rows = d.get("points") or []
    if rows and "t0" not in rows[0]:
        pc = Path(points_csv) if points_csv else ROOT / "output" / mid / "points.csv"
        try:
            pts = [float(r["start_s"]) for r in csv.DictReader(open(pc))]
            if (check_time and pc.stat().st_mtime > f.stat().st_mtime) or max(r["point"] for r in rows) > len(pts):
                return [None] * len(starts)
        except Exception:
            return [None] * len(starts)
        rows = [dict(r, t0=round(pts[r["point"] - 1], 2)) for r in rows]
    vote, marg = {}, {}
    for r in rows:
        key = (r["t0"], frozenset(r["far_team"]))
        vote[key] = vote.get(key, 0.0) + r.get("n", 1) * max(r.get("margin", 0.0), 0.0)
        marg[key] = max(marg.get(key, 0.0), r.get("margin", 0.0))
    best = {}
    for (t, far), v in vote.items():
        if v > best.get(t, (None, -1))[1]:
            best[t] = (far, v)
    vn = {t: (far, marg[(t, far)]) for t, (far, _) in best.items()}
    out = []
    for s in starts:
        if not vn:
            out.append(None); continue
        t0 = min(vn, key=lambda t: abs(t - s))
        out.append(vn[t0] if abs(t0 - s) <= 3.0 else None)
    return out


def pair_obs(far):
    """far: load_far output -> (list per point of (side 0/1 of the dominant split | None, acc), the split)."""
    cnt = {}
    for x in far:
        if x and acc_of(x[1]) is not None:
            cnt[x[0]] = cnt.get(x[0], 0) + 1
    if not cnt:
        return [None] * len(far), None
    allp = frozenset().union(*cnt)
    a = max(cnt, key=lambda k: cnt[k] + cnt.get(allp - k, 0))
    b = allp - a
    out = []
    for x in far:
        c = acc_of(x[1]) if x else None
        if c is None or x[0] not in (a, b):
            out.append(None)
        else:
            out.append((0 if x[0] == a else 1, c))
    return out, (a, b)


def _lp(p):
    return math.log(min(max(p, 1e-6), 1 - 1e-6))


def decode(obs, po=None, fmt=scoring.Fmt(), beam=3000):
    """scoring.decode + the far-pair cue. po[i] = (k, acc): the video sees split side k at the far end. The split side
    that is team 0 is unknown: decoded both ways, the better total wins. po None / all None = scoring.decode."""
    if not po or all(x is None for x in po):
        return scoring.decode(obs, fmt=fmt, beam=beam)
    best = None
    for mp in (0, 1):                     # mp = the split side that is team 0
        r = _decode1(obs, po, mp, fmt, beam)
        if best is None or r[2] > best[2]:
            best = r
    return best


def _decode1(obs, po, mp, fmt, beam):
    hyps = {}
    for srv in (0, 1):
        hyps[scoring.State(server=srv, near=0)] = (0.0, ())
    for o, q in zip(obs, po):
        new = {}
        for st, (score, hist) in hyps.items():
            if st.done:
                continue
            base = score
            if "side" in o:
                v, c = o["side"]
                if not (st.tb == 0 and not fmt.ad and st.points == (3, 3)):
                    base += _lp(c) if st.side() == v else _lp(1 - c)
            if "server_end" in o:
                v, c = o["server_end"]
                base += _lp(c) if st.server_end() == v else _lp(1 - c)
            if q is not None:
                far_team = q[0] ^ mp               # score team the video sees at the far end
                base += _lp(q[1]) if far_team == 1 - st.near else _lp(1 - q[1])
            for w in (0, 1):
                s = base
                if "win_server" in o:
                    p = o["win_server"]
                    s += _lp(p) if w == st.server else _lp(1 - p)
                nst, _ch = scoring.step(st, w, fmt)
                if nst not in new or new[nst][0] < s:
                    new[nst] = (s, hist + ((st, w),))
        hyps = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:beam])
    best = max(hyps.values(), key=lambda v: v[0])
    return [h[0] for h in best[1]], [h[1] for h in best[1]], best[0]


def stats():
    for m in ("3207", "3268", "3272", "3274"):
        rows = list(csv.DictReader(open(ROOT / "work" / m / "winner_labels.csv")))
        far = load_far(m, [float(r["start_s"]) for r in rows], *OLD_POINTS.get(m, ()))
        gt = [1 - int(r["near_team"]) for r in rows]           # score team at the far end
        cnt = {}
        for x, g in zip(far, gt):
            if x:
                cnt.setdefault(x[0], [0, 0])[g] += 1
        mp = {k: int(v[1] > v[0]) for k, v in cnt.items()}
        bins = [0, 2, 4, 6, 10, 1e9]
        res = []
        for lo, hi in zip(bins, bins[1:]):
            ok = [mp[x[0]] == g for x, g in zip(far, gt) if x and lo <= x[1] < hi]
            res.append(f"[{lo},{hi}) {sum(ok)}/{len(ok)}")
        print(m, len(rows), "with far:", sum(x is not None for x in far), "| sets:",
              {tuple(sorted(k)): v for k, v in cnt.items()}, "|", " ".join(res))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["stats"]:
        stats()
