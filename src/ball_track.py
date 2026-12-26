"""Run the pretrained TrackNet ball detector over every clip of a match (resumable).

    python ball_track.py MATCH [--clips gt|auto] [--pad 2 4] [--limit N]

Clips: `gt` = the user's edit clips (results/<id>/ground_truth_segments.csv), `auto` = output/<id>/points.csv,
`yt` = labelled points of an edited YouTube upload (work/yt_points.csv, video from work/yt_index.json, no padding).
Each clip is decoded from the stitched full-res video at ~30 fps (every 2nd frame of 59.94; TrackNet was trained
at 30 fps), cropped to the court region (full-res rows 216..1080, all columns) and scaled to 960x432
(960 and 1280 agreed within 10 px on 88 % of frames of a test clip; 960 is ~2x faster). Output per clip: work/ball/<id>/clip_<k>.npz with
  t      raw time (s) of each frame
  blobs  (n, 3, 4) up to 3 heat-map blobs per frame: x, y (full-res pixels), area, peak; NaN when absent
Speed on the RTX 4060: ~8 frames/s → ~4 min per minute of clip.
"""
import argparse
import csv
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import gpu  # noqa: E402  (NVIDIA or not: gpu.py)

ROOT = Path(__file__).resolve().parents[1]
CROP_Y0, CROP_H = 216, 864          # full-res rows kept
W, H = 960, 432                    # network input (960 matched 1280 on a test clip, 2x faster)
SX = 1920 / W                      # network px -> 1080p-equivalent px (any input resolution)


def clips(mid, kind):
    if kind == "gt":
        rows = list(csv.DictReader(open(ROOT / "results" / mid / "ground_truth_segments.csv")))
        ks = [k for k in rows[0] if "raw" in k and "start" in k] + [k for k in rows[0] if "raw" in k and "end" in k]
        return [(float(r[ks[0]]), float(r[ks[1]])) for r in rows]
    if kind == "yt":            # labelled points of an edited YouTube upload (yt_points.py); no padding
        rows = [r for r in csv.DictReader(open(ROOT / "work" / "yt_points.csv")) if r["match"] == mid]
        return [(float(r["t0"]), float(r["t1"])) for r in rows]
    rows = list(csv.DictReader(open(ROOT / "output" / mid / "points.csv")))
    return [(float(r["start_s"]), float(r["end_s"])) for r in rows]


def decode(video, t0, dur, fps_in):
    crop = f"crop=iw:ih*{CROP_H}/1080:0:ih*{CROP_Y0}/1080,scale={W}:{H}"      # resolution-independent
    vf = f"select='not(mod(n\\,{gpu.every(fps_in)}))',{crop}" if fps_in > 45 else crop
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *gpu.hw(), "-ss", f"{t0:.3f}", "-i", str(video),
           "-t", f"{dur:.3f}", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)


@torch.no_grad()
def detect(model, frames):
    buf, res = [], []
    for f in frames:
        buf = (buf + [f])[-3:]
        if len(buf) < 3:
            res.append(np.full((3, 4), np.nan)); continue
        x = np.concatenate((buf[2], buf[1], buf[0]), axis=2)
        x = torch.from_numpy(x).to(gpu.dev()).permute(2, 0, 1)[None]
        x = (x.half() if gpu.half() else x.float()) / 255.0
        hm = model(x).argmax(1).reshape(H, W)
        m = (hm > 127).to(torch.uint8).cpu().numpy()
        out = np.full((3, 4), np.nan)
        if m.any():
            peak = hm.float().cpu().numpy()
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            order = np.argsort(-st[1:, cv2.CC_STAT_AREA])[:3] + 1
            for j, c in enumerate(order):
                out[j] = (cen[c][0] * SX, cen[c][1] * SX + CROP_Y0, st[c, cv2.CC_STAT_AREA],
                          peak[lab == c].max() / 255.0)
        res.append(out)
    return np.array(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--clips", default="gt")
    ap.add_argument("--student", action="store_true", help="use the distilled student (work/ball/<id>/student/)")
    ap.add_argument("--pad", nargs=2, type=float, default=(2.0, 4.0)); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False   # autotuned kernels hit "illegal memory access" with the GPU shared
    video = ROOT / "work" / a.mid / f"match_{a.mid}.mp4"
    if a.clips == "yt":
        import json
        video = Path(json.loads((ROOT / "work" / "yt_index.json").read_text())[a.mid]["file"])
        a.pad = (0.0, 0.0)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    num, den = r.split()[0].split("/")
    fps_in = float(num) / float(den)
    out = ROOT / "work" / "ball" / a.mid / ("student" if a.student else ""); out.mkdir(parents=True, exist_ok=True)
    cl = clips(a.mid, a.clips)[: a.limit]
    if a.student:
        torch.backends.cudnn.benchmark = False
        import ball_student as bs
        snet = bs.load_student()
        run_det = lambda fr: bs.detect(snet, fr, thr=0.8)        # noqa: E731
    else:
        from ball_tracknet import load      # TrackNet: not in shared copies, so only imported here
        model = load()
        run_det = lambda fr: detect(model, fr)                   # noqa: E731
    t_start = time.time()
    for k, (s, e) in enumerate(cl):
        f = out / f"{a.clips}_{k:04d}.npz"
        if f.exists():
            continue
        t0, dur = max(0.0, s - a.pad[0]), (e - s) + a.pad[0] + a.pad[1]
        blobs = run_det(decode(video, t0, dur, fps_in))
        step = gpu.every(fps_in) / fps_in
        t = t0 + np.arange(len(blobs)) * step
        np.savez(f, t=t, blobs=blobs, clip=np.array([s, e]))
        print(f"clip {k + 1}/{len(cl)} {s:.1f}-{e:.1f}s: {len(blobs)} frames, ball in "
              f"{np.isfinite(blobs[:, 0, 0]).mean():.0%}  ({time.time() - t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
