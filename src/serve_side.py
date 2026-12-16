"""Which side of the court (deuce or ad) a point is served from, from YOLO player positions.

Every point in a game alternates deuce / ad. Seen from the camera behind the near baseline, the near-baseline
player (the biggest person, feet low in the frame) stands in the right half on one side and the left half on the
other. It does not matter whether he is serving or receiving: server and receiver are on the same diagonal.
Two consecutive serves from the same side a few seconds apart = the first was a fault or a let (the user, 2026-11-11).
Players shift along the baseline (e.g. a server standing near the alley); only the half matters.

side_at(people, t) -> +1 (near player right of centre), -1 (left), 0 (unknown: no near baseline player in frame)
python serve_side.py   validates on the user's edits of the 4 labelled matches
"""
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CX = 320          # court centre line in the 640-wide proxy (camera centred on the court)
NEAR_Y = 305      # feet below this = near baseline area
MARGIN = 25       # ignore players within this many px of the centre line


def load_people(mid):
    P = np.load(ROOT / "work" / mid / "people.npy")
    P = P[P[:, 5] > 0.3]
    return {"f": P[:, 0].astype(int), "x": (P[:, 1] + P[:, 3]) / 2, "y": P[:, 4], "h": P[:, 4] - P[:, 2], "mid": mid}


def _centre_x(mid, t):
    """Court centre line in the 640-wide proxy at time t: CX, unless the camera moved (camera_moves.py)."""
    if not mid:
        return CX
    try:
        import court as courtmod
        if courtmod.segments(mid):
            c = courtmod.load(mid, t)
            if c.d == courtmod.load(mid).d:          # the match's main view: keep the tuned constant
                return CX
            return float(c.to_img([[0.0, 0.0]])[0][0]) / 3.0
    except Exception:
        pass
    return CX


def side_at(pp, t, fps=15.0):
    """t = serve strike time. Uses the 1 s before it (players are still at the serve)."""
    f1 = int(t * fps); f0 = f1 - int(fps)
    sel = (pp["f"] >= f0) & (pp["f"] <= f1) & (pp["y"] > NEAR_Y) & (pp["h"] > 60)
    if not sel.any():
        return 0
    x = pp["x"][sel]
    cx = _centre_x(pp.get("mid"), t)
    x = x[np.abs(x - cx) > MARGIN]
    if not len(x):
        return 0
    v = np.mean(np.sign(x - cx))
    return int(np.sign(v)) if abs(v) >= 0.5 else 0


def validate():
    tot_same = tot_alt = tot_unk = 0
    same_gaps = []
    for mid in ("3272", "3273", "3207", "3268"):
        pp = load_people(mid)
        hits = np.load(ROOT / "work" / mid / "hits.npy")
        gt = [(float(r["raw_start"]), float(r["raw_end"])) for r in csv.DictReader(open(ROOT / "results" / mid / "ground_truth_segments.csv"))]
        serves, sides = [], []
        for a, b in gt:
            st = hits[(hits[:, 0] >= a) & (hits[:, 0] <= b) & (hits[:, 1] >= 10), 0]
            t = st[0] if len(st) else a + 1.7
            serves.append(t); sides.append(side_at(pp, t))
        unk = sum(s == 0 for s in sides)
        same = alt = 0
        for k in range(1, len(gt)):
            gap = serves[k] - serves[k - 1]
            if sides[k] and sides[k - 1]:
                if sides[k] == sides[k - 1]:
                    same += 1; same_gaps.append((round(gap, 1), mid, k + 1))
                else:
                    alt += 1
        print(f"{mid}: {len(gt)} kept points, side unknown {unk}; consecutive pairs alternating {alt}, same side {same}")
        tot_same += same; tot_alt += alt; tot_unk += unk
    same_gaps.sort()
    print(f"all: alternating {tot_alt}, same {tot_same} (expected at game ends / errors), unknown {tot_unk}")
    print("serve-to-serve gaps of SAME-side consecutive kept points (smallest first):", same_gaps[:15])


if __name__ == "__main__":
    validate()
