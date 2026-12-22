"""Serve detection (serve_pose.py) applied to autocut's points.

analyze(mid, spans, pre) -> one dict per span: {new_game: True/False/None, reserve_t: second-serve time or None,
first_t, end}. Uses the first 8-14 s of each point (enough for the serve; ~25 min for a 170-point match).
- new_game: the server's end changed, the server's colours changed, or two deuce points in a row (serve_pose).
- reserve_t: a first serve, then a second serve from the same end and side 3-20 s later with the receiver still and
  no real rally between = a fault (or let) left in the clip; autocut then starts the clip at the second serve.
Measured by the serve-pose session (CLAUDE.md "Serve detection from pose"): server end right on 216/216 scoreboard
points; 20/22 game starts found with 6 false on 181; fault flags 2/2 real on 3268, 0 false on the user's 3268/3207 clips.
"""
import os

import numpy as np

# 2026-12-21 (history "3268's extras"), ON by default since 2026-12-21 (owner's OK after a 3277 sound-path check: one
# clip changed, closer to the edit; CUT_RESERVE_HEARD=0 = the old way): drops a fault + second serve pair when
# nothing is heard at the "second serve". A real second serve is struck (and heard); on cold pose a player's arm raised
# after a short point ended (3268: 3736, 3889, 4608) was taken for a re-serve, so the real point was treated as a fault
# and its clip moved after it (a missed point + an extra).
# Kept as before when the second serve lies inside the strike span (+ RESERVE_TOL) or a loud strike (serve_pose.LOUD_DB,
# the fault rule's own "loud") is heard from 0.4 s before to 1.2 s after it: some real second serves fall after the
# span (3274 4897, 3275 4526: 32-34 dB strikes 0.7 s after the arm-up). The rejected ones had none (or <= 15 dB).
RESERVE_HEARD = os.environ.get("CUT_RESERVE_HEARD", "1") == "1"
RESERVE_TOL = 0.5


def _struck(hits, t, db):
    return bool(((hits[:, 0] >= t - 0.4) & (hits[:, 0] <= t + 1.2) & (hits[:, 1] >= db)).any())


def available():
    try:
        import serve_pose  # noqa: F401
        return True
    except Exception:
        return False


def ensure_court(mid):
    """work/<id>/court.json from the stitched video (same as ball_cut.ball_ends does), if a new match has none yet."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    f = root / "work" / mid / "court.json"
    if not f.exists():
        import court as courtmod
        d, img = courtmod.detect(root / "work" / mid / f"match_{mid}.mp4")
        f.write_text(json.dumps(d, indent=1))
        courtmod.save_check(mid, d, img)
    else:
        try:
            import court as courtmod
            courtmod.reverify(mid)    # an old "not verified" verdict judged again by today's check (verdict only)
            courtmod.reverify_segments(mid)
        except Exception as ex:  # noqa: BLE001  (never stop a cut over this)
            print(f"court re-check skipped: {ex!r}", flush=True)


def analyze(mid, spans, pre=1.75, log=print):
    import serve_pose as sp
    ensure_court(mid)                 # serve_pose needs work/<id>/court.json; ball_cut (which also makes it) runs later
    lead = float(__import__("os").environ.get("SERVE_LEAD", "1.5"))   # A/B 2026-11-17: 3272 point 96 fault at the edge
    W = [(max(0.0, s - pre - lead), min(max(e, s + 8.0), s + 14.0)) for s, e, p in spans]   # re-serves 3-20 s later
    sp.ensure(mid, W)
    P = sp.Pose(mid)
    EV = [sp.serve_events(P, a, b) for a, b in W]
    first = [sp.first_serve(ev)[:3] if ev else None for ev in EV]
    idx = [i for i, f in enumerate(first) if f]
    lab = np.full((len(W), 3), np.nan)
    if idx:
        lab[idx] = sp.server_colours(mid, [first[i] for i in idx], P)
    ng = sp.new_game_flags(first, lab)
    out = []
    for i, ev in enumerate(EV):
        fp = sp.fault_pairs(ev, hits=P.hits, P=P)
        if RESERVE_HEARD and P.hits is not None:   # see RESERVE_HEARD above
            fp = [x for x in fp if x[1][0] <= spans[i][1] + RESERVE_TOL or _struck(P.hits, x[1][0], sp.LOUD_DB)]
        g = ng[i]
        out.append({"new_game": None if g in ("", None) else bool(int(g)) if not isinstance(g, (bool, np.bool_)) else bool(g),
                    "reserve_t": float(fp[-1][1][0]) if fp else None,
                    "first_t": first[i][0] if first[i] else None,
                    "end": first[i][1] if first[i] else None,
                    "side": ({1: "deuce", -1: "ad"}.get(sp.side_of(first[i][1], first[i][2])) if first[i] else None),
                    "events": [(float(e[0]), e[1], float(e[3])) for e in ev]})
    log(f"serves: found on {len(idx)}/{len(W)} points, {sum(o['new_game'] is True for o in out)} game starts, "
        f"{sum(o['reserve_t'] is not None for o in out)} fault + second serve", flush=True)
    return out
