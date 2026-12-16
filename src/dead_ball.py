"""Dead-ball time from the shot rhythm of the 3D ball path, checked against the user's mark times (2026-11-23).

    python dead_ball.py eval MATCH [TAG_A [TAG_B]]   # timing vs mark times (work/<id>/mark_times_log.json)
    python dead_ball.py dump MATCH                   # per point: crossings, chosen rally chain, dead time -> work/<id>/dead_ball.json

In a live rally the ball crosses the net every ~1-2 s, fast and low, inside the user's court width. After the point the
balls are slow / loopy courtesy returns, the next server bouncing a ball, or neighbour-court balls (|x| beyond our
doubles court). The rally = the chain of fast in-court net crossings (gaps <= GAP s); the dead ball = the first
bounce after the chain's last crossing (+ BOUNCE_PAD), or that crossing + NO_BOUNCE s if no bounce was seen.

Input: the cached 3D arcs of ball3d.run (work/ball/<id>/<TAG>/fit_<row>.pkl). Two cameras: arcs / events merged
per half (ball3d.merged_events). Labels for TIMING only: the user's mark times (noisy upper bounds: he reacts ~0.5-1.5 s
after the dead ball; mark_times_log.py 1-s resolution, or score.json "mark_times" exact).
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import ball3d as b3

ROOT = Path(__file__).resolve().parents[1]
HW, HL = 10.97 / 2, 23.77 / 2

VMIN = 8.0          # m/s along the court at the net: live shot (courtesy returns are ~4-8 m/s)
XMAX = HW + 1.0     # crossing inside our court width (neighbour courts are > ~7 m away)
ZMIN, ZMAX = 0.5, 7.0
GAP = 3.2           # s between crossings inside one rally (one missed crossing ~ 3 s)
MIN_SPAN = 0.15     # s of arc on each side of a crossing (fit junk otherwise)
BOUNCE_WIN = 1.8    # s after the last crossing to look for its bounce
BOUNCE_PAD = 0.3
NO_BOUNCE = 1.0
EXTRAP = 0.0       # s: extrapolate the last live arc to the ground when no bounce was seen (0 = off)
CHOOSE = "last2"    # which chain is the rally: 'last' | 'last2' (last with >= 2 crossings, else last) | 'longest'


def load_fits(mid, row, tagA="ft_3d_A", tagB="ft_3d_B"):
    def ld(tag):
        if not tag:
            return None
        f = ROOT / "work" / "ball" / mid / tag / f"fit_{row:04d}.pkl"
        return pickle.loads(f.read_bytes()) if f.exists() else None
    FA, FB = ld(tagA), ld(tagB)
    if FB is not None or (FA is not None and tagB):
        S, E = b3.merged_events(FA, FB)
    elif FA is not None and FA.get("segs"):
        S = [dict(a, cam="A") for a in FA["segs"]]
        E = [dict(e, cam="A") for e in b3.classify(FA["O"], FA["segs"])]
    else:
        S, E = [], []
    return S, [e for e in E if e["kind"] != "kink"]


def _state(a, t):
    X, V = b3.integrate(a["theta"], [t - a["ts"]])
    return X[0], V[0]


def crossings(S):
    """Net-plane crossings: inside an arc (ball3d.net_cross) or across the gap between two consecutive arcs that end /
    start on opposite halves (camera hand-over). -> list of dict t, x, z, vy, src."""
    C = []
    for a in S:
        if a["t1"] - a["t0"] < 2 * MIN_SPAN * 0.5:
            continue
        nc = b3.net_cross(a, a["t0"], a["t1"])
        if nc:
            t, x, z = nc
            if t - a["t0"] >= MIN_SPAN * 0.5 or a["t1"] - t >= MIN_SPAN * 0.5:
                _, V = _state(a, t)
                C.append({"t": t, "x": x, "z": z, "vy": float(V[1]), "src": a.get("cam", "A")})
    Ss = sorted(S, key=lambda a: a["t0"])
    for a, b in zip(Ss[:-1], Ss[1:]):
        if not (0 <= b["t0"] - a["t1"] < 0.5):
            continue
        pa, va = _state(a, a["t1"])
        pb, vb = _state(b, b["t0"])
        if np.sign(pa[1]) != np.sign(pb[1]) and np.sign(va[1]) == np.sign(vb[1]) == np.sign(pb[1] - pa[1]):
            f = pa[1] / (pa[1] - pb[1])
            q = pa + f * (pb - pa)
            t = a["t1"] + f * (b["t0"] - a["t1"])
            if not any(abs(c["t"] - t) < 0.3 for c in C):
                C.append({"t": float(t), "x": float(q[0]), "z": float(q[2]), "vy": float(0.5 * (va[1] + vb[1])),
                          "src": "gap"})
    return sorted(C, key=lambda c: c["t"])


def live(c):
    return abs(c["x"]) <= XMAX and abs(c["vy"]) >= VMIN and ZMIN <= c["z"] <= ZMAX


def chains(C, t0=-np.inf, t1=np.inf):
    L = [c for c in C if live(c) and t0 <= c["t"] <= t1]
    out = []
    for c in L:
        if out and c["t"] - out[-1][-1]["t"] <= GAP:
            if c["t"] - out[-1][-1]["t"] < 0.3:          # the same crossing twice (two cameras / arcs)
                continue
            out[-1].append(c)
        else:
            out.append([c])
    return out


def pick(ch):
    if not ch:
        return None
    if CHOOSE == "last":
        return ch[-1]
    if CHOOSE == "longest":
        return max(ch, key=lambda c: (len(c), c[-1]["t"]))
    long_ = [c for c in ch if len(c) >= 2]
    return long_[-1] if long_ else ch[-1]


def dead_time(S, E, s=None, e=None):
    """-> dict(t_dead, t_last (last live crossing), hitter (-1 near / +1 far), bounce (event or None), n, chain) or None."""
    C = crossings(S)
    ch = pick(chains(C, (s - 1.0) if s is not None else -np.inf, (e + 1.5) if e is not None else np.inf))
    if not ch:
        return None
    last = ch[-1]
    hitter = -1 if last["vy"] > 0 else 1                    # moving towards far -> hit by the near team
    tgt = -hitter                                           # half where the ball should land
    bn = [x for x in E if x["kind"] == "bounce" and last["t"] < x["t"] <= last["t"] + BOUNCE_WIN]
    b_t = [x for x in bn if np.sign(x["p"][1]) == tgt or abs(x["p"][1]) < 0.5]
    b = b_t[0] if b_t else None
    if b is None and EXTRAP > 0:
        # no bounce event: extrapolate the arc that carries the last crossing to the ground (if it ends close to it)
        arc = next((a for a in S if a["t0"] - 0.05 <= last["t"] <= a["t1"] + 0.3), None)
        if arc is not None:
            lt = b3.landing(arc, max(arc["t1"], last["t"]), horizon=EXTRAP)
            if lt and np.sign(lt[2]) == tgt:
                b = {"t": lt[0], "kind": "bounce", "p": np.array([lt[1], lt[2], 0.033]), "sig": None, "extrap": True}
    td = (b["t"] + BOUNCE_PAD) if b is not None else last["t"] + NO_BOUNCE
    return {"t_dead": float(td), "t_last": float(last["t"]), "hitter": hitter, "bounce": b, "n": len(ch),
            "chain": [round(c["t"], 2) for c in ch], "C": C}


def rows_of(mid):
    return list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))


def marks(mid, view="t_raw_view"):
    """{row: mark time (raw s)}: exact score.json mark_times when present (playing only), else the log recovery."""
    R = rows_of(mid)
    I = {int(r["i"]): k for k, r in enumerate(R)}
    out = {}
    f = ROOT / "work" / mid / "mark_times_log.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if int(k) in I:
                out[I[int(k)]] = float(v[view])
    sj = ROOT / "output" / mid / "score.json"
    if sj.exists():
        try:
            for k, v in (json.loads(sj.read_text()).get("mark_times") or {}).items():
                if int(k) in I and v.get("playing"):
                    out[I[int(k)]] = float(v["t"])
        except Exception:                                    # noqa: BLE001
            pass
    return out


def tags(mid):
    two = (ROOT / "work" / "ball" / mid / "ft_3d_B").exists()
    return ("ft_3d_A", "ft_3d_B") if two else ("ftT_3d_A", None)


def all_dead(mid, tagA=None, tagB=None):
    tA, tB = tags(mid)
    tagA, tagB = tagA or tA, tagB if tagB is not None else tB
    R = rows_of(mid)
    out = []
    for r, x in enumerate(R):
        s, e = float(x["start_s"]), float(x["end_s"])
        S, E = load_fits(mid, r, tagA, tagB)
        d = dead_time(S, E, s, e) if S else None
        out.append((s, e, d, S, E))
    return out


def eval_timing(mid, D=None, view="t_raw_view", verbose=True):
    """Mark minus estimate, for the estimate and for 'clip end - c' baselines. A good estimate has a TIGHT mark-minus
    distribution (constant reaction lag), so the spread (IQR, MAD) is the measure, after the median lag is removed."""
    D = D or all_dead(mid)
    M = marks(mid, view)
    a, b, n0 = [], [], 0
    for r, t in M.items():
        s, e, d, _, _ = D[r]
        b.append(t - e)
        if d is None:
            n0 += 1
            a.append(np.nan)
        else:
            a.append(t - d["t_dead"])
    a, b = np.array(a), np.array(b)
    f = np.isfinite(a)
    res = {}
    for name, v in (("dead-ball est", a[f]), ("clip end (same pts)", b[f]), ("clip end (all marks)", b)):
        med = np.median(v)
        res[name] = dict(n=len(v), med=float(med), mad=float(np.median(np.abs(v - med))),
                         w1=float(np.mean(np.abs(v - med) <= 1.0)), w2=float(np.mean(np.abs(v - med) <= 2.0)))
        if verbose:
            print(f"{mid} {view} {name:22s} n {len(v):3d}  lag median {med:+.2f}  MAD {res[name]['mad']:.2f}  "
                  f"within 1 s {res[name]['w1']:.0%}  within 2 s {res[name]['w2']:.0%}")
    if verbose:
        print(f"   no estimate on {n0} of {len(M)} marked points")
    return res


def main():
    cmd, mid = sys.argv[1], sys.argv[2]
    tA, tB = (sys.argv[3:5] + [None, None])[:2]
    D = all_dead(mid, tA, tB)
    if cmd == "eval":
        for v in ("t_raw_view", "t_edit_view"):
            eval_timing(mid, D, v)
    elif cmd == "dump":
        out = {r: ({k: v for k, v in d.items() if k not in ("C", "bounce")} if d else None) for r, (_, _, d, _, _) in enumerate(D)}
        (ROOT / "work" / mid / "dead_ball.json").write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
