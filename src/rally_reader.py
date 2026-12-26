"""Learned rally reader for the app's who-won guesses (2026-11-23; research + evaluation in rr_*.py, history
"learned rally reader").

    python rally_reader.py MATCH [--clips auto|labels] [--no-track] [--no-vis-end] [--out NAME (deep analysis: work/<id>/NAME)]
        1. ball detection (fine-tuned WASB ftH1, 0.5 scale, <= 30 fps) over every point clip [s - 1, e + 1] of the
           main camera -> work/ball/<id>/rr/<clips>_<k>.npz (skipped when present; GPU, ~5-15 s per point)
        2. features (rr_data: ball rays in court metres from the match's court fit; clutter cells removed)
        3. reader ensemble (work/rr/final_s*.pt) -> p(near team won) per point -> work/<id>/rally_reader.json
    suggest_winners.py then combines it with the GBM (logistic weights in work/rr/final_combine.json, fitted on
    the user's 4 marked matches) when rally_reader.json matches the points.

Visual end (2026-11-25, history "full-res players"): when work/<id>/players15.pkl exists (track_full.py) the reader
reads each point only up to the visual "point is over" time + 2 s where that is > 3 s before the clip end (the late,
windy tails of 3274), and the combination uses work/rr/final_combine_vis.json. Off: --no-vis-end or BWEH_VIS_END=0.

The reader was trained on simulated rec-doubles points only (rr_sim.py through the user's calibrated cameras + random
ones; no who-won label of the user's is in the network), so it does not leak the user's marks.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "work" / "rr"


def clips_of(mid, kind):
    if kind == "labels":
        rows = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    else:
        rows = list(csv.DictReader(open(ROOT / "output" / mid / "points.csv")))
    return [(float(r["start_s"]), float(r["end_s"])) for r in rows]


def track(mid, clips, kind):
    import ballnet
    import ext_ball
    out = ROOT / "work" / "ball" / mid / "rr"
    video = ballnet.video_of(mid, "A")
    every = gpu.every(ballnet.fps_of(video))
    wins = [(max(0.0, s - 1.0), e + 1.0) for s, e in clips]
    ext_ball.run_windows(video, wins, out, every, 0.5, "ftH1", kind)


def vis_ends(mid, clips, kind):
    """visual end per clip (vis_end.reader_ends) or None (off / no full-res tracks / no model)."""
    if os.environ.get("BWEH_VIS_END") == "0" or "--no-vis-end" in sys.argv:
        return None
    try:
        import vis_end
        return vis_end.reader_ends(mid, clips, kind)
    except Exception as ex:  # noqa: BLE001  (never stops the reader)
        print(f"visual end skipped: {ex}")
        return None


def features(mid, clips, kind, ends=None):
    import ball3d as b3
    import ball_events as be
    import rr_data as rd
    d = ROOT / "work" / "ball" / mid / "rr"
    cells = be.clutter_cells(mid, kind, sub="rr")
    R = []
    for k, (s, e) in enumerate(clips):
        f = d / f"{kind}_{k:04d}.npz"
        if not f.exists():
            R.append(None)
            continue
        z = np.load(f)
        cam = b3.cams(mid, (s + e) / 2)["A"]
        grid, X = rd.featurize([("A", z["t"], be.drop_clutter(z["blobs"], cells), cam)], s - 1.0, e + 1.0)
        if ends is not None and ends[k] is not None and len(grid):
            import vis_end
            ev = ends[k]
            if e - ev > vis_end.READER_GAP:        # stop reading at the visual end + 2 s (1/30 s bins from grid[0])
                X = X[:max(8, min(len(X), int(np.ceil((ev + vis_end.READER_MARGIN - float(grid[0])) * 30))))]
        R.append({"X": X.astype(np.float16)} if len(grid) >= 8 else None)
    return R


def predict(R):
    import torch
    import rr_model as rm
    ok = [i for i, r in enumerate(R) if r is not None]
    P = np.full(len(R), np.nan)
    if not ok:
        return P
    ps = []
    for w in sorted(RR.glob("final_s*.pt")):
        m = rm.Reader()
        m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
        recs = [dict(R[i], ev=np.zeros(len(R[i]["X"]), np.int8), ev_mask=np.zeros(5, bool),
                     bxy=np.full((len(R[i]["X"]), 2), np.nan), live=np.zeros(len(R[i]["X"]), np.int8),
                     live_mask=False, y=np.full(3, np.nan, np.float32)) for i in ok]
        ps.append(rm.predict(m, recs)[0][:, 0])
    P[ok] = np.mean(ps, axis=0)
    return P


import ballstack
import gpu  # noqa: E402
_COMBINE = [ballstack.file("combine")]   # load() switches to final_combine_vis.json for a reader run with visual ends


def combine(p_gbm, p_reader):
    """logit-linear combination fitted on the user's 4 marked matches (rr_eval.py final; vis: vis_end_ww.py final)."""
    f = RR / _COMBINE[0]
    c = json.loads((f if f.exists() else RR / ballstack.file("combine")).read_text())
    lg = lambda p: np.log(np.clip(p, 0.02, 0.98) / (1 - np.clip(p, 0.02, 0.98)))   # noqa: E731
    z = c["w_gbm"] * lg(p_gbm) + c["w_reader"] * lg(p_reader) + c["b"]
    return float(1 / (1 + np.exp(-z)))


def load(mid, pts):
    """p_reader per point for suggest_winners, or None when missing / stale."""
    f = ROOT / "work" / mid / "rally_reader.json"
    if not f.exists() or not (RR / ballstack.file("combine")).exists():
        return None
    d = json.loads(f.read_text())
    if len(d["clips"]) != len(pts) or any(abs(a[0] - b[0]) > 0.05 or abs(a[1] - b[1]) > 0.05
                                           for a, b in zip(d["clips"], pts)):
        return None
    _COMBINE[0] = d.get("combine", ballstack.file("combine"))
    return [None if p is None else float(p) for p in d["p_near"]]


def main():
    mid = sys.argv[1]
    kind = sys.argv[sys.argv.index("--clips") + 1] if "--clips" in sys.argv else "auto"
    clips = clips_of(mid, kind)
    if "--no-track" not in sys.argv:
        track(mid, clips, kind)
    ends = vis_ends(mid, clips, kind)
    vis = ballstack.file("combine_vis")      # none fitted for the WASB stack: whole clips there
    if ends is not None and not (vis and (RR / vis).exists()):
        ends = None
    R = features(mid, clips, kind, ends)
    P = predict(R)
    out = {"clips": [list(c) for c in clips], "p_near": [None if not np.isfinite(p) else round(float(p), 4) for p in P],
           "models": [w.name for w in sorted(RR.glob("final_s*.pt"))], "kind": kind}
    if ends is not None:
        out["vis_end"] = ends
        out["combine"] = vis
        print(f"{mid}: visual end used, reader window shortened on "
              f"{sum(1 for (s, e), v in zip(clips, ends) if v is not None and e - v > 3.0)}/{len(clips)} points")
    else:
        print(f"{mid}: whole-clip mode (no visual end: "
              f"{'off' if os.environ.get('BWEH_VIS_END') == '0' or '--no-vis-end' in sys.argv else 'no full-res tracks / model'})")
    if "--out" in sys.argv:                 # deep analysis (deep_analysis.py): its own file, never the one the user's
        name = Path(sys.argv[sys.argv.index("--out") + 1]).name    # suggestions read
        (ROOT / "work" / mid / name).write_text(json.dumps(out))
    elif kind == "auto":
        (ROOT / "work" / mid / "rally_reader.json").write_text(json.dumps(out))
    else:
        (ROOT / "work" / mid / f"rally_reader_{kind}.json").write_text(json.dumps(out))
    print(f"{mid}: reader on {int(np.isfinite(P).sum())}/{len(P)} points")


if __name__ == "__main__":
    main()
