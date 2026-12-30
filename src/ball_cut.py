"""Ball-based point ends for autocut (the user: "always wait for the ball to bounce, unless it leaves the frame").

ball_ends(mid, video, spans, end_setting) -> list of end times (s) or None per span (None = keep the audio end).
For each detected point (strike span s..e) the ball is tracked over [s - 2, e + 3.5] (cached in
work/ball/<id>/auto_<start>.npz), then the end model (ball_end.py, trained on the user's cuts of 4 matches,
work/ball/end_model.pkl) predicts where the user would cut. The --end setting shifts it: medium +0.4 s (the user prefers waiting), low +1.2 s, high -0.3 s.
Detector: the distilled student (work/ball/student/student.pt) when present, else the pretrained TrackNet.
"""
import os
import pickle
import subprocess
from pathlib import Path

import numpy as np
from safe_write import save_np  # noqa: E402

import gpu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# BALL_SUB=wasb / wasb640 (A/B only, default off): WASB tracks (ball_wasb_cut.py settings) in work/ball/<id>/<sub>/;
# pair it with BALL_END_MODEL = an end model trained on the same sub (ball_end_auto.py).
WASB = {"wasb": (ROOT / "work" / "ball" / "ft_models" / "ftH1.pt", 0.5), "wasb640": (None, 1 / 3)}
OFFSET = {"low": 1.2, "medium": 0.4, "high": -0.3}   # 3268 2-fold: +0.4 s halves "> 1 s early" (14 -> ~7 %)


def _fps(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    num, den = r.split()[0].split("/")
    return float(num) / float(den)


def available():
    import ballstack
    return (ROOT / "work" / "ball" / ballstack.file("end")).exists()


def ball_ends(mid, video, spans, end_setting="medium", log=print, return_curves=False):
    """return_curves: also the end model's per-bin "in play" curve per span, (bin centres, p) or None (cutfix.py)."""
    import ball_track as bt
    import court as courtmod
    from ball_end import match_hits, predict_end, window_bins
    if not (ROOT / "work" / mid / "court.json").exists():
        d, img = courtmod.detect(video)
        import json
        (ROOT / "work" / mid / "court.json").write_text(json.dumps(d, indent=1))
        courtmod.save_check(mid, d, img)
    court = courtmod.load(mid)
    import ballstack
    stack = ballstack.name()                             # student (main PC) | wasb640 (shared copy) | "" (TrackNet)
    em = pickle.loads((ROOT / "work" / "ball" / os.environ.get("BALL_END_MODEL", ballstack.file("end"))).read_bytes())  # override = A/B
    clf, use_players = em["clf"], bool(em.get("players", False))
    if use_players:
        from ball_end import load_players
        pp = load_players(mid)
    else:
        pp = None
    hits = match_hits(mid)
    fps = _fps(video)
    student = stack == "student" and ballstack.STUDENT.exists()
    sub = stack
    wasb = WASB.get(stack)
    if wasb:
        import ballnet
        wfile, scale = wasb
        net = ballnet.load(wfile)
        size = ballnet.net_size(scale)
        every = gpu.every(fps)
        det = None
    elif student:
        import ball_student as bs
        net = bs.load_student()
        det = lambda fr: bs.detect(net, fr, thr=0.8)         # same threshold the end model was trained with
    else:
        from ball_tracknet import load
        net = load()
        det = lambda fr: bt.detect(net, fr)                  # noqa: E731
    from ball_events import clutter_cells, drop_clutter
    out_dir = ROOT / "work" / "ball" / mid / sub; out_dir.mkdir(parents=True, exist_ok=True)
    wins = []
    for k, (s, e, p) in enumerate(spans):                 # pass 1: track every point window (cached)
        f = out_dir / f"auto_{s:.2f}.npz"
        t0, t1 = max(0.0, s - 2.0), e + 3.5
        if f.exists():
            z = np.load(f); t, blobs = z["t"], z["blobs"]
        elif os.environ.get("BALL_CACHE_ONLY") == "1":   # A/B runs while the GPU is busy: no end from the ball
            t, blobs = np.zeros(0), np.zeros((0, 3, 4))
        elif wasb:
            blobs = ballnet.detect(net, ballnet.frames(video, t0, t1 - t0, every, size), scale, 0.3)[:, :3]
            t = t0 + np.arange(len(blobs)) * every / fps
            save_np(f, t=t, blobs=blobs, clip=np.array([s, e]))
        else:
            blobs = det(bt.decode(video, t0, t1 - t0, fps))
            t = t0 + np.arange(len(blobs)) * gpu.every(fps) / fps
            save_np(f, t=t, blobs=blobs, clip=np.array([s, e]))
        wins.append((t, blobs))
        if (k + 1) % 20 == 0:
            log(f"  ball: tracked {k + 1}/{len(spans)} points", flush=True)
    cells = clutter_cells(mid, "auto", sub=sub)   # lights / traffic seen in many windows
    ends = []
    curves = []
    for k, ((s, e, p), (t, blobs)) in enumerate(zip(spans, wins)):        # pass 2: predicted ends
        if len(t) < 10:
            ends.append(None); curves.append(None); continue
        crt = courtmod.load(mid, s) if courtmod.segments(mid) else court
        X, centre, a_end = window_bins(t, drop_clutter(blobs, cells), crt, hits, s, pp, use_players)
        pr = clf.predict_proba(X)[:, 1]
        curves.append((centre, pr))
        pe = predict_end(pr, centre, s)
        ends.append(None if not np.isfinite(pe) else float(np.clip(pe + OFFSET[end_setting], s + 1.0, e + 4.5)))
    if return_curves:
        return ends, curves
    return ends

