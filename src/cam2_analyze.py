"""Everything the main camera gets, for camera B (the second camera at the other end), after cam2.py synced it.

    python cam2_analyze.py MATCH [--steps proxy,hits,moves,calls,ball,pose]

Camera B lives in its own workspace work/<id>B/ (match_<id>B.mp4 = a hard link to camera B's video, no copy), so the
existing tools run on it unchanged:
  proxy  640x360 @15 fps preview (camera_moves / people need it)
  hits   ball-strike sounds from camera B's microphone (features.audio_hits) -> work/<id>B/hits.npy
  moves  camera bumped / knocked over: stretches + a court fit per stretch (camera_moves.py; with no earlier fit
         the main view's fit becomes work/<id>B/court.json)
  calls  score calls heard by camera B's microphone before each of the MAIN camera's points -> work/<id>/score_calls_B.json
         (review.Match uses them where the main camera heard nothing)
  ball   ball tracks (distilled student) on each point's window -> work/ball/<id>B/student/auto_<k>.npz with
         t (camera B time) and t_main (main-camera time)
  pose   player pose on each point's window (serve_pose cache for <id>B)
Times: main = a + (1 + b) * camera B (work/<id>/camB.json); each point of output/<id>/points.csv maps to camera B.
Nothing here changes the main camera's cut, score or files.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["proxy", "hits", "moves", "calls", "ball", "pose"]


def bid(mid):
    return f"{mid}B"


def _run(args):
    subprocess.run([str(a) for a in args], check=True, stdin=subprocess.DEVNULL, capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def workspace(mid, cfg, log=print):
    """work/<id>B with match_<id>B.mp4 (hard link, or the path recorded when linking isn't possible) + raw_16k.wav."""
    wb = ROOT / "work" / bid(mid)
    wb.mkdir(parents=True, exist_ok=True)
    v = wb / f"match_{bid(mid)}.mp4"
    if not v.exists():
        try:
            os.link(cfg["file"], v)
        except OSError:
            log("camera B video is on another drive: copying it into the workspace (one time)...")
            shutil.copy2(cfg["file"], v)
    wav = wb / "raw_16k.wav"
    src_wav = ROOT / "work" / mid / "camB_16k.wav"
    if not wav.exists() and src_wav.exists():
        try:
            os.link(src_wav, wav)
        except OSError:
            shutil.copy2(src_wav, wav)
    return wb, v


def b_points(mid, cfg):
    """Each main-camera point as camera B times: [(main_s, main_e, b_s, b_e)]."""
    import cam2
    pts = [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(ROOT / "output" / mid / "points.csv"))]
    return [(s, e, cam2.to_b(cfg, s), cam2.to_b(cfg, e)) for s, e in pts]


def step_proxy(mid, wb, v, log):
    p = wb / "raw_proxy.mp4"
    if p.exists():
        return
    import gpu
    log("camera B: making the preview video...")
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *gpu.hw(), "-i", v, "-map", "0:v:0",
          "-vf", "fps=15,scale=640:360", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-an",
          p.with_suffix(".tmp.mp4")])
    p.with_suffix(".tmp.mp4").replace(p)


def step_hits(mid, wb, log):
    if (wb / "hits.npy").exists():
        return
    log("camera B: ball-strike sounds...")
    env = dict(os.environ, MATCH=bid(mid))
    subprocess.run([sys.executable, "-c", "import features; features.audio_hits()"], cwd=Path(__file__).parent,
                   env=env, check=True, stdin=subprocess.DEVNULL, capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def step_moves(mid, log):
    import camera_moves
    if (ROOT / "work" / bid(mid) / "camera_moves.json").exists():
        return
    log("camera B: checking whether it moved...")
    camera_moves.run(bid(mid), log=log)
    cj = ROOT / "work" / bid(mid) / "court.json"
    if not cj.exists():                                  # steady camera B: one fit for the whole recording
        import court as courtmod
        try:
            d, _ = courtmod.detect(ROOT / "work" / bid(mid) / f"match_{bid(mid)}.mp4")
            cj.write_text(json.dumps(d, indent=1))
        except Exception as ex:  # noqa: BLE001
            log(f"camera B: court not found ({ex})")


def step_calls(mid, wb, cfg, log):
    import score_calls as sc
    out = ROOT / "work" / mid / "score_calls_B.json"
    if out.exists():
        return
    log("camera B: listening for score calls...")
    from scipy.io import wavfile
    sr, x = wavfile.read(str(wb / "raw_16k.wav"))
    x = x.astype(np.float32) / 32768.0
    import cam2
    main_pts = [(s, e) for s, e, _, _ in b_points(mid, cfg)]
    m = sc.model()
    res = []
    for i, (a, b) in enumerate(sc.windows(mid, main_pts)):       # main-camera windows (pose serve times)
        ba, bb = cam2.to_b(cfg, a), cam2.to_b(cfg, b)
        if ba < 0 or bb * sc.SR > len(x):
            res.append({"i": i, "text": "", "call": None})
            continue
        segs, _ = m.transcribe(x[int(ba * sc.SR): int(bb * sc.SR)], language="en", beam_size=5,
                               initial_prompt=sc.PROMPT, vad_filter=sc.VAD, condition_on_previous_text=False,
                               temperature=0.0)
        text = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.6 and s.compression_ratio < 2.2)
        res.append({"i": i, "t0_b": round(ba, 2), "text": text, "call": sc.parse(text)})
    out.write_text(json.dumps(res, indent=1))
    log(f"camera B: score calls heard on {sum(r['call'] is not None for r in res)} of {len(res)} points")


def step_ball(mid, cfg, log):
    import ball_track as bt
    import ball_student as bs
    out = ROOT / "work" / "ball" / bid(mid) / __import__("ballstack").name()
    out.mkdir(parents=True, exist_ok=True)
    v = ROOT / "work" / bid(mid) / f"match_{bid(mid)}.mp4"
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(v)], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    num, den = r.split()[0].split("/")
    fps_in = float(num) / float(den)
    net = None
    pts = b_points(mid, cfg)
    todo = [k for k in range(len(pts)) if not (out / f"auto_{k:04d}.npz").exists()]
    if todo:
        log(f"camera B: ball tracking on {len(todo)} points...")
    for k in todo:
        s, e, bs_, be = pts[k]
        if bs_ < 0:
            continue
        if net is None:
            net = bs.load_student()
        t0, dur = max(0.0, bs_ - 2.0), (be - bs_) + 6.0
        blobs = bs.detect(net, bt.decode(v, t0, dur, fps_in), thr=0.8)
        step = 2 / fps_in if fps_in > 45 else 1 / fps_in
        t = t0 + np.arange(len(blobs)) * step
        np.savez(out / f"auto_{k:04d}.npz", t=t, t_main=cfg["a"] + (1 + cfg["b"]) * t, blobs=blobs,
                 clip=np.array([s, e]))


def step_pose(mid, cfg, log):
    import serve_pose as sp
    W = [(max(0.0, bs_ - 3.0), max(0.0, bs_) + 10.0) for s, e, bs_, be in b_points(mid, cfg) if be > 0]
    if W:
        log(f"camera B: player pose on {len(W)} points...")
        sp.ensure(bid(mid), W, log=False)


def run(mid, steps=None, log=print):
    import cam2
    cfg = cam2.load(mid)
    if cfg is None:
        raise ValueError("Camera 2 isn't lined up for this match yet (cam2.py / the Camera 2 button).")
    steps = steps or STEPS
    wb, v = workspace(mid, cfg, log)
    if len(steps) > 1:
        # one process per step: Whisper (ctranslate2) and torch load different cuDNN builds, and once one is in a
        # process the other crashes it ("Could not load symbol cudnnGetLibConfig")
        for st in [x for x in STEPS if x in steps]:
            p = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), mid, "--steps", st],
                                 cwd=Path(__file__).parent, env=dict(os.environ, CAM2_CHILD="1"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for line in p.stdout:
                if line.startswith("camera B") or "moved" in line or "stretches" in line or "steady" in line:
                    log(line.rstrip())
            if p.wait() != 0:
                log(f"camera B: {st} stopped (code {p.returncode})")
        log("camera B: done")
        return
    for st in STEPS:
        if st not in steps:
            continue
        try:
            if st == "proxy":
                step_proxy(mid, wb, v, log)
            elif st == "hits":
                step_hits(mid, wb, log)
            elif st == "moves":
                step_moves(mid, log)
            elif st == "calls":
                step_calls(mid, wb, cfg, log)
            elif st == "ball":
                step_ball(mid, cfg, log)
            elif st == "pose":
                step_pose(mid, cfg, log)
        except Exception as ex:  # noqa: BLE001  (one step failing never stops the others)
            log(f"camera B: {st} failed: {ex}")
    if not os.environ.get("CAM2_CHILD"):
        log("camera B: done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--steps", default=",".join(STEPS))
    a = ap.parse_args()
    run(a.mid, a.steps.split(","))
