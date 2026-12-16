"""Which PLAYER serves each point (the user 2026-12-02: the server rotation tells where a game or set boundary was
missed, e.g. two short games merged into one deuce game).

    python server_id.py MATCH       -> prints the per-point server and the per-game check

From work/<id>/serves.csv (serve_pose: serve time, the server's end and court x) and work/<id>/player_ids.json
(det_player: which player each sampled on-court detection is). The server = the identified detections within
WIN s of the serve, at the server's end, within DX m of the server's x; majority vote, weighted by closeness.
Returns {point index: (player id, share of the vote)} for points whose serve was seen; nothing else.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WIN, DX = 1.5, 1.6


def servers(mid, points):
    """points: [(start_s, end_s)] of the match (review.Match.points). -> {i: (player, share)}"""
    w = ROOT / "work" / mid
    try:
        ids = json.loads((w / "player_ids.json").read_text())
        rows = list(csv.DictReader(open(w / "serves.csv")))
    except Exception:
        return {}
    dp = {int(k): int(v) for k, v in (ids.get("det_player") or {}).items()}
    if not dp:
        return {}
    import court as courtmod
    import players as P
    pp = P.load_people(mid, courtmod.load(mid))
    det = np.array(sorted(dp))
    det = det[det < len(pp["f"])]
    t = pp["f"][det] / P.FPS
    xy = pp["xy"][det]
    who = np.array([dp[int(d)] for d in det])
    out = {}
    for r in rows:
        try:
            ts, end, x = float(r["first_t"]), r["first_end"], float(r["first_x"])
        except (TypeError, ValueError):
            continue
        if end not in ("near", "far"):
            continue
        # the point this serve belongs to (serves.csv rows follow the cut at the time; match by time)
        k = next((i for i, (a, b) in enumerate(points) if a - 3.0 <= ts <= b), None)
        if k is None:
            continue
        far = xy[:, 1] > 0                     # court y > 0 = far half (players.py convention: near_share = y <= 0)
        sel = (np.abs(t - ts) <= WIN) & (far if end == "far" else ~far) & (np.abs(xy[:, 0] - x) <= DX)
        if not sel.any():
            continue
        wts = 1.0 / (0.3 + np.abs(xy[sel, 0] - x)) / (0.3 + np.abs(t[sel] - ts))
        votes = {}
        for p, wt in zip(who[sel], wts):
            votes[int(p)] = votes.get(int(p), 0.0) + float(wt)
        p = max(votes, key=votes.get)
        out[k] = (p, round(votes[p] / sum(votes.values()), 2))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).parent))
    import app
    m = app.get_match(sys.argv[1])
    s = servers(m.mid, m.points)
    print(len(s), "of", len(m.points), "points with a server")


def serving_pairs(m, min_margin=2.0):
    """{point index: frozenset of the serving pair's player ids}: the pair at the server's end (serve_pose) in that
    point (player_ids). No names or team order needed, so it can check any match: within a game the serving pair
    can't change, and consecutive games are served by different pairs."""
    if not hasattr(m, "_vnear"):
        m._vnear = m._load_video_near()
    allp = set()
    for far, _ in m._vnear.values():
        allp |= set(far)
    out = {}
    for i, (s0, _e) in enumerate(m.points):
        end = m.pose_ends[i] if i < len(m.pose_ends) else None
        if end not in ("near", "far") or not m._vnear:
            continue
        t0 = min(m._vnear, key=lambda t: abs(t - s0))
        if abs(t0 - s0) > 3.0:
            continue
        far, margin = m._vnear[t0]
        if margin < min_margin:
            continue
        out[i] = frozenset(far) if end == "far" else frozenset(allp - set(far))
    return out


def game_checks(m, sc):
    """Flags from the serving pair against the score (sc = Match.scores()):
       {i: text} on the first point where the serving pair changes inside a game (confirmed by the next serve too),
       and on the first point of a game served by the same pair as the game before."""
    sp = serving_pairs(m)
    games, key = [], None
    for e in sc:
        if e.get("done") or e.get("winner") == "x" or "games" not in e:
            continue
        k = (len(e["sets"]), tuple(e["games"]), e.get("tb"))
        if k != key:
            games.append([]); key = k
        games[-1].append(e["i"])
    def first_pair(seen):
        cnt = {q: sum(p == q for _, p in seen[:3]) for q in set(p for _, p in seen[:3])}
        first = max(cnt, key=cnt.get)
        if sorted(cnt.values())[-2:] == [1, 1]:
            first = seen[0][1]        # one look each way (3277 point 88): not a majority, go by the earliest look
        return first

    flags = {}
    prev_pair = None
    for n, g in enumerate(games):
        if sc[g[0]].get("seg_start"):      # new partners (P): the teams themselves changed, nothing to compare with
            prev_pair = None
        seen = [(i, sp[i]) for i in g if i in sp]
        if not seen:
            prev_pair = None
            continue
        first = first_pair(seen)                                                               # first serves
        # the game's own first serve seen as one team, later serves as the other: either the game ended early (3277
        # point 111 -> 117) or the first look was wrong (3277 point 38)
        torn = seen[0][0] == g[0] and seen[0][1] != first
        tb = any(sc[i].get("tb") for i in g)
        if torn and not tb and n + 1 < len(games) and not sc[games[n + 1][0]].get("seg_start"):
            # the later team also serves the next game: then it already served this one's end, so the game most
            # likely ended at the switch (111 -> 117). The next game served by the first team instead: the first look
            # was wrong (38), no note
            nxt = [(i, sp[i]) for i in games[n + 1] if i in sp]
            later = [i for i, p in seen[1:] if p == first]
            if nxt and first_pair(nxt) == first and len(later) >= 2:
                flags[later[0]] = (f"the team that serves the next game seems to serve from here already (seen "
                                   f"{len(later)} times): if so, the game before ended just before this point: mark "
                                   f"its points, then N here. If not, K")
        changed = False
        # a change inside the game, confirmed by the serve after it (one odd look can be a wrong identity). Not in a
        # tiebreak: there the serve changes hands every two points (the user 2026-12-11, 3277 point 67)
        for (i, a), (j, b) in zip(seen[1:] if not tb else [], seen[2:]):
            if a != first and b == a:
                flags[i] = ("the other team seems to serve from here, but the score has the same game going on: "
                            "a game probably ended just before this point (two games read as one?)")
                changed = True
                break
        if prev_pair is not None and first == prev_pair and not tb and not torn:
            flags[g[0]] = ("the same team seems to serve this game and the one before: the game before probably "
                           "ended the other way (a mark in it is off: check who won its points), or a game is missing "
                           "or one too many before this point")
        ca = sorted((sum(p == q for _, p in seen), q) for q in set(p for _, p in seen))
        prev_pair = ca[-1][1] if len(ca) == 1 or ca[-1][0] > ca[-2][0] else None   # the game's usual pair (a tie: unsure)
        if changed or torn:
            prev_pair = None          # two games read as one: already flagged, don't flag the next one for it too
    return flags
