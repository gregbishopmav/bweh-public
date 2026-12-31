"""Find the match start from the warm-up, so a cut can carry on without stopping to ask (the user 2026-11-22).

    python match_start.py MATCH [MATCH ...]     # the found start vs the user's confirmed one (output/<id>/points.csv)

How the user's doubles warm-up ends: all four players at the baselines (two each end) serving / returning at the same
time, usually from both ends; then they meet at the net for the racquet spin (or drinks / chat), then take their
places and start. From people.npy (YOLO feet on the court, court metres; per-stretch courts when the camera moved):
1. Warm-up = 10 s bins whose median has >= 3 people behind the baselines and nobody near the net, in runs of
   >= 60 s (gaps <= 30 s merged). On 3207/3268/3272/3274 these runs occur only before the match, never in play.
2. After the last warm-up run (in the first hour): a quiet gap of >= 30 s with nobody at either baseline.
3. The start = the first candidate point (detect_v3 span) after that gap whose serve has a doubles set-up: >= 3
   people on court, someone at a baseline AND someone near the net (warm-up rallies have nobody at the net; this
   drops 3207's two baseline-rally "points" before the real first serve).
No warm-up run / no quiet gap / no such point within 20 min -> no answer (the app stops and asks, as before).
Checked 2026-11-22: 3207, 3268, 3272, 3274 exact (the first point the user kept); 3273 has no warm-up on camera
(recording started at the first point) -> asks.
"""
import json
import sys
from pathlib import Path

import numpy as np

import court as courtmod

ROOT = Path(__file__).resolve().parents[1]
FPS = 15.0                      # proxy fps (people.npy frame index)
CONF = 0.3
HW, HL = 10.97 / 2, 23.77 / 2
ON_X, ON_BACK = HW + 2.0, 6.0   # on our court: 2 m outside the sidelines, 6 m behind the baselines
BASE = HL - 2.5                 # "at the baseline": within 2.5 m inside it or behind it
NET = 5.0                       # "near the net": within 5 m of it
BIN = 10.0
WARM_MIN, WARM_GAP, QUIET_MIN, SEARCH = 60.0, 30.0, 30.0, 1200.0
# Confidence (2026-11-24): every check / its threshold >= 1 -> "confident" (the app carries on); else it asks.
# Thresholds sit at about half the weakest of the 4 matches with a warm-up (last warm-up run 190-320 s, break
# 80-350 s, 10/10 doubles set-ups after the start, next point 19-32 s later); warm-like runs during play <= 30 s.
CONF_WARM, CONF_QUIET, CONF_DBL, CONF_GAP = 90.0, 40.0, 0.7, 60.0
# A warm-up run after the match began (2026-12-30, a friend's match: four at the baselines again between two sets, and
# the whole first set was taken for warm-up). Minutes holding a doubles set-up since the run before it: at most 3 before
# the real start of 9 matches, 18-34 when the same warm-up is put between two sets.
PLAYED_MIN = 8


def positions(mid):
    """(proxy frame, t, court xy (m), on our court) for every person box, per-stretch court when the camera moved."""
    P = np.load(ROOT / "work" / mid / "people.npy")
    P = P[P[:, 5] > CONF]
    t = P[:, 0] / FPS
    feet = np.c_[(P[:, 1] + P[:, 3]) / 2, P[:, 4]] * 3            # proxy -> 1080p px
    segs = courtmod.segments(mid)
    if segs:
        xy = np.full((len(P), 2), 1e3)
        for a, b, _ in segs:
            k = (t >= a) & (t < b)
            if k.any():
                xy[k] = courtmod.load(mid, (a + b) / 2).to_court(feet[k])
    else:
        xy = courtmod.load(mid).to_court(feet)
    on = (np.abs(xy[:, 0]) < ON_X) & (np.abs(xy[:, 1]) < HL + ON_BACK)
    return P[:, 0].astype(int), t, xy, on


def _counts(f, t, xy, on, t0, t1):
    """Median per-frame counts in [t0, t1): (near baseline, far baseline, near the net, on court); None = no frames."""
    k = (t >= t0) & (t < t1)
    fr = np.unique(f[k])
    if not len(fr):
        return None
    k &= on
    y, idx = xy[k, 1], np.searchsorted(fr, f[k])
    c = lambda m: float(np.median(np.bincount(idx[m], minlength=len(fr))))
    return c(y < -BASE), c(y > BASE), c(np.abs(y) < NET), c(np.ones(len(y), bool))


def find(mid, span_starts, log=None, pos=None):
    """pos: (frame, t, xy, on) to use instead of the match's people.npy (quick_look.py: one look a second).
    -> {"serve": s (the first real serve's candidate span start) or None, "why": str, + diagnostics}."""
    try:
        f, t, xy, on = pos if pos is not None else positions(mid)
    except Exception as ex:  # noqa: BLE001
        return {"serve": None, "why": f"no player positions ({ex})"}
    rows = []
    for b0 in np.arange(0.0, min(t.max(), 3600.0 + SEARCH), BIN):
        c = _counts(f, t, xy, on, b0, b0 + BIN)
        if c:
            rows.append((b0, *c))
    runs = []
    for b0, nb, fb, net, tot in rows:
        if nb + fb >= 3 and net == 0:
            if runs and b0 - runs[-1][1] <= WARM_GAP:
                runs[-1][1] = b0 + BIN
            else:
                runs.append([b0, b0 + BIN])
    runs = [r for r in runs if r[1] - r[0] >= WARM_MIN and r[0] < 3600.0]
    if not runs:
        return {"serve": None, "why": "no warm-up seen (four players at the baselines)"}
    ss = sorted(span_starts)

    def doubles(s):
        c = _counts(f, t, xy, on, s - 1.5, s + 0.5)
        return bool(c and c[3] >= 3 and c[2] >= 1 and c[0] + c[1] >= 1)

    for k, r in enumerate(runs):                 # played before this run: it is a break in the match, not the warm-up
        since = runs[k - 1][1] if k else 0.0
        if len({int(s // 60) for s in ss if since <= s < r[0] and doubles(s)}) >= PLAYED_MIN:
            runs = runs[:k]
            break
    if not runs:
        return {"serve": None, "why": "play before the first warm-up seen"}
    w_end = runs[-1][1]
    quiet, q0 = None, None
    for b0, nb, fb, net, tot in rows:
        if b0 < w_end:
            continue
        if nb == 0 and fb == 0:
            q0 = b0 if q0 is None else q0
        else:
            if q0 is not None and b0 - q0 >= QUIET_MIN:
                quiet = (q0, b0)
                break
            q0 = None
    if quiet is None:
        return {"serve": None, "why": f"warm-up ends at {w_end:.0f}s but no break after it", "warmup": runs}
    for i, s in enumerate(ss):
        if s < quiet[1] - BIN:
            continue
        if s > quiet[1] + SEARCH:
            break
        if doubles(s):
            nxt = ss[i:i + 10]
            frac = float(np.mean([doubles(x) for x in nxt])) if len(nxt) >= 5 else 0.0
            gap = ss[i + 1] - s if i + 1 < len(ss) else 1e9
            checks = {"warm-up run": (runs[-1][1] - runs[-1][0]) / CONF_WARM,
                      "break": (quiet[1] - quiet[0]) / CONF_QUIET,
                      "doubles in next 10": frac / CONF_DBL,
                      "next point soon": CONF_GAP / max(gap, 1e-3)}
            conf = min(checks.values())
            return {"serve": float(s), "why": f"warm-up until {w_end:.0f}s, break {quiet[0]:.0f}-{quiet[1]:.0f}s, "
                                              f"first doubles set-up at {s:.0f}s ({frac:.0%} of the next 10 doubles, "
                                              f"next point {gap:.0f}s later)",
                    "warmup": runs, "quiet": quiet, "confidence": round(float(conf), 2),
                    "confident": bool(conf >= 1.0), "checks": {k: round(float(v), 2) for k, v in checks.items()}}
    return {"serve": None, "why": f"no doubles set-up within {SEARCH / 60:.0f} min after the break", "warmup": runs,
            "quiet": quiet}


def main():
    import csv
    import pickle
    sys.path.insert(0, str(Path(__file__).parent))
    import autocut
    from detect_v3 import Match
    model = pickle.loads((ROOT / "work" / "model_v3_all.pkl").read_bytes())
    model["T2"]["f1"] = 0.19
    model["pre"] = model["post"] = 0.0
    for mid in sys.argv[1:]:
        m = Match(mid, model["cfg"], labels=False, start=0.0)
        spans = sorted(autocut.predict_groups(model, m, 0.0))
        r = find(mid, [s[0] for s in spans])
        truth = float(next(csv.DictReader(open(ROOT / "output" / mid / "points.csv")))["start_s"])
        ok = "-" if r["serve"] is None else ("OK" if abs(r["serve"] - truth) < 15 else "WRONG")
        go = "auto-continue" if r.get("confident") else "asks"
        print(f"{mid}: found {r['serve']}  user's first point {truth:.1f}  {ok}  conf {r.get('confidence')} -> {go}"
              f"  ({r['why']}) {r.get('checks', '')}")


if __name__ == "__main__":
    main()
