"""Pre-fill who won each point of an auto-cut match, for the review page / desktop app.

    python suggest_winners.py MATCH [--write] [--retrain]

1. Who-won model (winner_shot.py features, GBM) trained on ALL scoreboard-labelled YouTube points plus the raw
   matches the user scored (3268) (cached: work/winner_shot_final.pkl). Leave-one-video-out: 71 % per point.
2. Per auto point (output/<id>/points.csv): ball track (work/ball/<id>/student/auto_*.npz from ball_cut.py, the window
   overlapping the point most), audio strikes, court, the server's end from pose (work/<id>/serves.csv) -> p(near won).
3. Hindsight: scoring.decode over the whole match with the serving side (pose), server end (pose) and
   p(server won) per point -> the most likely legal score sequence. On complete real games this took "score before
   the point exactly right" from 50 % (independent guesses) to 73 % (decode_eval.py).
Output: output/<id>/suggested_winners.json  {"suggested": {"i": {"w": team, "p": conf}}, "first_server": team, ...}
Team 0 = the team at the near end on the first point (the same convention as review.py / scoring.State).
--write also merges "suggested" into output/<id>/score.json (the user's own "winners" are never touched).
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from safe_write import write_whole
from sklearn.ensemble import HistGradientBoostingClassifier

import scoring
from winner_shot import GBM_PARAMS, all_labelled, raw_point_features

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "work" / __import__("ballstack").file("gbm")      # trained on this copy's ball tracks


def train(force=False):
    if MODEL.exists() and not force:
        return pickle.loads(MODEL.read_bytes())
    data = all_labelled()
    keys = sorted({k for d in data for k in d[2]})
    X = np.array([[d[2].get(k, np.nan) for k in keys] for d in data], float)
    y = np.array([d[3] for d in data])
    clf = HistGradientBoostingClassifier(**GBM_PARAMS).fit(X, y)
    m = {"clf": clf, "keys": keys, "n": len(y), "videos": sorted({d[0] for d in data}), "params": GBM_PARAMS}
    MODEL.write_bytes(pickle.dumps(m))
    print(f"trained on {len(y)} points from {len(m['videos'])} videos/matches")
    return m


def model_label(m, reader):
    """The "suggested_by" line. Reads only what every model file has (the 12-14 rebuild had no "videos": the line
    raised after all the work and no guesses were saved; the safety net calls this with the shipped model)."""
    return (f"suggest_winners.py (model on {m.get('n', '?')} points"
            f"{' / %d videos' % len(m['videos']) if m.get('videos') else ''}"
            f"{' + rally reader' if reader else ''} + hindsight decode)")


def main():
    mid = sys.argv[1]
    m = train("--retrain" in sys.argv)
    out = ROOT / "output" / mid
    pts = [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(out / "points.csv"))]
    p_near, obs = [], []
    F = raw_point_features(mid, pts)
    n_ball = sum(h for *_, h in F)
    # camera B (cam2.py + cam2_analyze.py ball step + a court fit): the same model on its view, averaged in where it
    # tracked the ball. 3274 (the user's marks, 2026-11-22): 59.8 % -> 67.5 % after the decode (cam2_decode_eval.py)
    pB = [None] * len(pts)
    try:
        import cam2
        cfg = cam2.load(mid)
        if cfg and (ROOT / "work" / f"{mid}B" / "court.json").exists() and \
                any((ROOT / "work" / "ball" / f"{mid}B").glob("*/auto_*.npz")):
            from cam2_winner import b_features
            for i, (fb, has, _) in enumerate(b_features(mid, pts, [f[1] for f in F], cfg)):
                if has and cam2.to_b(cfg, pts[i][0]) >= 0:
                    pB[i] = 1 - float(m["clf"].predict_proba(np.array([[fb.get(k, np.nan) for k in m["keys"]]],
                                                                         float))[0, 1])
            print(f"camera B: its view used on {sum(p is not None for p in pB)} points")
    except Exception as ex:  # noqa: BLE001  (camera B never stops the guesses)
        print(f"camera B skipped: {ex}")
    # learned rally reader (rally_reader.py, 2026-11-23): leave-one-match-out on the user's 4 marked matches
    # 74.7 -> 77.0 % per point, 70.2 -> 74.7 % after the decode (history "learned rally reader")
    pR = None
    try:
        import rally_reader
        pR = rally_reader.load(mid, pts)
        if pR is not None:
            print(f"rally reader: used on {sum(p is not None for p in pR)} points"
                  f" ({'visual end window' if rally_reader._COMBINE[0] == __import__('ballstack').file('combine_vis') else 'whole clips'})")
        else:
            print("rally reader: not used (work/<id>/rally_reader.json missing or made for other points)")
    except Exception as ex:  # noqa: BLE001  (the reader never stops the guesses)
        print(f"rally reader skipped: {ex}")
    for i, (f, sn, side, _) in enumerate(F):
        end = None if not np.isfinite(sn) else ("near" if sn == 1 else "far")
        x = np.array([[f.get(k, np.nan) for k in m["keys"]]], float)
        p = float(m["clf"].predict_proba(x)[0, 1])
        if pB[i] is not None:
            p = (p + pB[i]) / 2
        if pR is not None and pR[i] is not None:
            p = rally_reader.combine(p, pR[i])
        p_near.append(p)
        o = {}
        if side:
            o["side"] = (side, 0.93)
        if end:
            o["server_end"] = (end, 0.97)
            o["win_server"] = p if end == "near" else 1 - p
        obs.append(o)
    states, winners, score = scoring.decode(obs, beam=3000)
    sugg = {}
    for i, (st, w) in enumerate(zip(states, winners)):
        pn = p_near[i]
        pw = pn if w == st.near else 1 - pn                  # model's probability for the decoded winner
        sugg[str(i)] = {"w": int(w), "p": round(max(0.5, pw), 3), "p_near_model": round(pn, 3),
                        "score_before": st.label().split("] ", 1)[-1].rsplit(" srv", 1)[0]}
    res = {"suggested": sugg, "first_server": int(states[0].server) if states else 0,
           "suggested_by": model_label(m, pR is not None),
           "n_points": len(pts), "n_with_ball": n_ball, "n_with_server_end": sum("server_end" in o for o in obs)}
    (out / "suggested_winners.json").write_text(json.dumps(res, indent=1))
    agree = np.mean([(p_near[i] > 0.5) == (int(v["w"]) == states[i].near) for i, v in enumerate(sugg.values())])
    print(f"{mid}: {len(pts)} points, ball on {n_ball}, server end on {res['n_with_server_end']}; "
          f"decode agrees with the per-point model on {agree:.0%}; first server team {res['first_server']}")
    if states:
        print("final score:", scoring.step(states[-1], winners[-1])[0].label())
    if "--write" in sys.argv:
        sf = out / "score.json"
        d = json.loads(sf.read_text()) if sf.exists() else {"names": ["TEAM A", "TEAM B"], "first_server": res["first_server"],
                                                            "match_tb": True, "winners": {}}
        d["suggested"] = sugg
        d["suggested_first_server"] = res["first_server"]
        write_whole(sf, json.dumps(d, indent=1))
        print("merged into", sf)


if __name__ == "__main__":
    main()
