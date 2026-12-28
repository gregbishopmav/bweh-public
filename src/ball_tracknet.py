"""Try a pretrained TrackNet (yastrebksv/TrackNet, trained on 1280x720 broadcast tennis) on our footage.

    python ball_tracknet.py MATCH T0 DUR [--size 1280x720] [--weights PATH] [--out NAME]

Decodes the stitched full-res match video from T0 for DUR seconds, resizes each frame to --size, runs the
3-frame heat-map network, and writes work/ball/tracknet_<name>.npz (per frame: t, x, y, peak score in full-res
pixels) plus a contact sheet of frames with the detection drawn (work/ball/tracknet_<name>.jpg).
The network is fully convolutional, so sizes other than 640x360 work (multiples of 8).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "work" / "ball" / "thirdparty"
sys.path.insert(0, str(TP / "TrackNet"))
from model import BallTrackerNet  # noqa: E402
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)


def load(weights=None, dev=None):
    m = BallTrackerNet()
    sd = torch.load(weights or TP / "tracknet_yastrebksv.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    dev = dev or gpu.dev()
    m = m.to(dev).eval()
    return m.half() if dev == "cuda" and gpu.half() else m


def frames(video, t0, dur, size):
    w, h = size
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *gpu.hw(), "-ss", f"{t0}", "-i", str(video),
           "-t", f"{dur}", "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)


@torch.no_grad()
def run(model, it, size, dev=None, fps=59.94, t0=0.0):
    dev = dev or gpu.dev()
    w, h = size
    buf, out, keep = [], [], []
    for i, f in enumerate(it):
        buf.append(f)
        if len(buf) < 3:
            out.append((t0 + i / fps, np.nan, np.nan, 0.0)); keep.append(f); continue
        buf = buf[-3:]
        x = np.concatenate((buf[2], buf[1], buf[0]), axis=2).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)
        x = x.half() if dev == "cuda" and gpu.half() else x.float()
        o = model(x).float()                       # 1 x 256 x (h*w)
        hm = o.argmax(1).reshape(h, w).float() / 255.0
        score = hm.max().item()
        if score > 0.5:
            ys, xs = torch.nonzero(hm > 0.5, as_tuple=True)
            out.append((t0 + i / fps, xs.float().mean().item(), ys.float().mean().item(), score))
        else:
            out.append((t0 + i / fps, np.nan, np.nan, score))
        keep.append(f)
    return np.array(out), keep


def sheet(fr, det, path, n=24, scale=0.5):
    idx = np.linspace(2, len(fr) - 1, n).astype(int)
    tiles = []
    for i in idx:
        im = fr[i].copy()
        t, x, y, s = det[i]
        if np.isfinite(x):
            cv2.circle(im, (int(x), int(y)), 14, (0, 0, 255), 2)
        cv2.putText(im, f"{t:.2f}s {s:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        tiles.append(cv2.resize(im, None, fx=scale, fy=scale))
    rows = [np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("t0", type=float); ap.add_argument("dur", type=float)
    ap.add_argument("--size", default="1280x720"); ap.add_argument("--weights"); ap.add_argument("--out")
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.split("x"))
    video = ROOT / "work" / a.mid / f"match_{a.mid}.mp4"
    m = load(a.weights)
    det, fr = run(m, frames(video, a.t0, a.dur, size), size, t0=a.t0)
    name = a.out or f"{a.mid}_{int(a.t0)}_{size[0]}"
    (ROOT / "work" / "ball").mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / "work" / "ball" / f"tracknet_{name}.npz", det=det, size=size)
    sheet(fr, det, ROOT / "work" / "ball" / f"tracknet_{name}.jpg")
    found = np.isfinite(det[:, 1])
    print(f"{len(det)} frames, ball found in {found.mean():.0%}; median score {np.median(det[:, 3]):.2f}")


if __name__ == "__main__":
    main()
