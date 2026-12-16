"""Where each player stands at the first serve of the match: the Players window shows that frame and puts each name box
at the player's feet (the user 2026-11-29: "identifying the players right where they are standing on the first point
would be super intuitive"). Near / far, Team 1 / Team 2 and who serves first then follow from the picture.

    at_start(mid) -> {"t": raw seconds, "players": {pid: [x1, y1, x2, y2] in 1920x1080 px}, "near": [pids],
                      "far": [pids], "server": pid or None}  or None (no player identities for this match)

Inputs (all made while cutting): work/<id>/people.npy (YOLO boxes on the 640x360 15 fps proxy), work/<id>/player_ids.json
(det_player: detection -> player, the same numbers as players.json / the user's names), output/<id>/points.csv.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 15.0
SCALE = 3.0          # proxy 640x360 -> 1920x1080


def _first_point(mid):
    try:
        r = next(csv.DictReader(open(ROOT / "output" / mid / "points.csv")))
        return float(r["start_s"]), float(r["end_s"])
    except Exception:  # noqa: BLE001
        return None


def _serve(mid, k):
    """(serve time, 'near'/'far') of point k (0-based) from work/<id>/serves.csv (the serve finder), or (None, None)."""
    try:
        rows = list(csv.DictReader(open(ROOT / "work" / mid / "serves.csv")))
        r = rows[k]
        t = float(r["first_t"]) if r.get("first_t") else None
        return t, (r.get("first_end") or None)
    except Exception:  # noqa: BLE001
        return None, None


def at_start(mid, point=None, k=0):
    """point: (start, end) raw seconds to look in (default: the first point). The frame chosen is the earliest one in
    the first 3 s of the point where the most players are seen."""
    pi = ROOT / "work" / mid / "player_ids.json"
    pn = ROOT / "work" / mid / "people.npy"
    if not (pi.exists() and pn.exists()):
        return None
    pt = point or _first_point(mid)
    if not pt:
        return None
    try:
        ids = json.loads(pi.read_text())
        from players import CONF
        P = np.load(pn)
        P = P[P[:, 5] > CONF]                     # the same filtering as players.load_people: det numbers match
    except Exception:  # noqa: BLE001
        return None
    dp = {int(k): int(v) for k, v in (ids.get("det_player") or {}).items()}
    # this point's people (line-ups, the user 2026-12-06: 6 people in one recording, 4 on court at a time)
    row = next((q for q in ids.get("points") or [] if q.get("point") == k + 1 and q.get("teams")), None)
    if row:
        on = {int(x) for t in row["teams"] for x in t}
        dp = {d: p for d, p in dp.items() if p in on}
        ids = dict(ids, n_players=len(on), on_players=sorted(on), far_now=[int(x) for x in row["far_team"]])
    s, e = pt
    st, s_end = _serve(mid, k)
    wins = [(int(s * FPS), int(min(e, s + 3.0) * FPS))]
    if st is not None and s - 1 <= st <= e:
        wins.insert(0, (int((st - 1.2) * FPS), int((st + 0.2) * FPS)))   # the toss: everyone in place
    # players are only identified inside the cut point (3275: the serve was found 0.6 s before the cut, so the toss
    # window had nobody and the Players window fell back to the lists): then the point's first 3 s
    frames = [f for f0, f1 in wins for f in range(f0, f1 + 1)]
    best = None
    for f in frames:
        dets = [i for i in np.nonzero(P[:, 0].astype(int) == f)[0] if int(i) in dp]
        seen = {}
        for i in dets:
            p = dp[int(i)]
            if p not in seen or P[i, 5] > P[seen[p], 5]:
                seen[p] = int(i)
        if best is None or len(seen) > len(best[1]):
            best = (f, seen)
        if len(seen) >= int(ids.get("n_players") or 4):
            break
    if not best or len(best[1]) < 2:
        return None
    f, seen = best
    boxes = {p: [float(v) * SCALE for v in P[i, 1:5]] for p, i in seen.items()}
    _fill_missing(P, dp, f, ids, boxes, seen)
    # near / far: the far team from the point's pairing (player_ids.json), else by where the feet are in the picture
    far = ids.get("far_now")
    for q in ids.get("points") or [] if far is None else []:
        if q.get("point") == 1 and q.get("far_team"):
            far = [int(x) for x in q["far_team"]]
            break
    feet = {p: b[3] for p, b in boxes.items()}
    if far is None:
        order = sorted(feet, key=lambda p: feet[p])
        far = order[:len(order) // 2]
    near = [p for p in boxes if p not in far]
    # the server: the player furthest back (smallest feet y at the far end, largest at the near end) relative to their
    # partner, on the end whose deepest player is deepest; the user confirms or clicks someone else
    server = None
    feet = {p: b[3] for p, b in boxes.items()}
    fy = [feet[p] for p in far if p in feet]
    ny = [feet[p] for p in near if p in feet]
    if s_end in ("near", "far"):
        # the serve finder knows the end; the server is the one of that pair further from the net (partner at the net)
        g = [p for p in (far if s_end == "far" else near) if p in feet]
        if g:
            server = (min(g, key=lambda p: feet[p]) if s_end == "far" else max(g, key=lambda p: feet[p]))
    elif fy and ny:
        # far baseline players stand highest in the picture; near baseline lowest. Compare how far each end's deepest
        # player is behind their partner (relative to the end's box height, so far players count the same)
        def depth(group, sign):
            g = [p for p in group if p in feet]
            if len(g) < 2:
                return None, 0.0
            g.sort(key=lambda p: sign * feet[p])
            hgt = np.mean([boxes[p][3] - boxes[p][1] for p in g])
            return g[-1], abs(feet[g[-1]] - feet[g[0]]) / max(hgt, 1.0)
        fp, fd = depth(far, -1)
        np_, nd = depth(near, 1)
        server = fp if fd >= nd else np_
    return {"t": round(f / FPS, 2), "players": boxes, "near": near, "far": far, "server": server}


def _fill_missing(P, dp, f, ids, boxes, seen):
    """Every player must have a box on the chosen frame (the user: "it definitely needs to be visible somewhere on every
    frame"). A player not tied to a detection here (3274: the near player cut off at the picture's edge) gets
    1. a person found in this frame that isn't anyone else, at the right end: the biggest one for the near end, else
       one standing level with the far pair, or
    2. where that player was within 2 s (their own detection nearest in time)."""
    n = int(ids.get("n_players") or 4)
    teams = (ids.get("pairing_runs") or [{}])[0].get("teams") or []
    all_p = ids.get("on_players") or sorted({v for v in dp.values()})[:n]
    missing = [p for p in all_p if p not in boxes]
    if not missing:
        return
    far = ids.get("far_now")
    for q in ids.get("points") or [] if far is None else []:
        if q.get("far_team"):
            far = [int(x) for x in q["far_team"]]
            break
    here = [int(i) for i in np.nonzero(P[:, 0].astype(int) == f)[0] if int(i) not in dp]
    used = set(seen.values())
    far_feet = [boxes[p][3] for p in boxes if far and p in far]
    for p in missing:
        is_far = bool(far) and p in far
        cand = []
        for i in here:
            if i in used:
                continue
            b = [float(v) * SCALE for v in P[i, 1:5]]
            hgt = b[3] - b[1]
            if is_far:
                if far_feet and abs(b[3] - np.mean(far_feet)) < 60 and hgt > 25:
                    cand.append((hgt, i, b))
            elif b[3] > max(far_feet or [0]) + 80 and hgt > 120:
                cand.append((hgt, i, b))
        if cand:
            cand.sort(reverse=True)
            _, i, b = cand[0]
            used.add(i)
            boxes[p] = b
            continue
        own = [int(k) for k, v in dp.items() if v == p]
        if own:
            dt = np.abs(P[own, 0] - f)
            j = int(np.argmin(dt))
            if dt[j] <= 2 * FPS:
                boxes[p] = [float(v) * SCALE for v in P[own[j], 1:5]]


def frame(mid, t, width=1920):
    """The raw recording's frame at t as RGB numpy (or None)."""
    import cv2
    v = ROOT / "work" / mid / f"match_{mid}.mp4"
    if not v.exists():
        return None
    cap = cv2.VideoCapture(str(v))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    if img.shape[1] != width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    import sys
    print(json.dumps(at_start(sys.argv[1])))
