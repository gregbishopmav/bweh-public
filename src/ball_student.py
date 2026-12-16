"""A smaller, faster ball detector trained on our own footage, with the pretrained TrackNet as the teacher.

    python ball_student.py data MATCH [MATCH ...]   # decode frames of tracked clips into work/ball/student/
    python ball_student.py train [--minutes 45]     # train; checkpoints work/ball/student/student.pt
    python ball_student.py eval                     # agreement with the teacher on held-out clips + speed

Why: the teacher (TrackNet, 10.7 M params, a 256-way softmax head at full resolution) runs at ~10 frames/s here.
The student keeps the 3-frame input and U-Net shape with half the channels and a single sigmoid output map.
Labels: a Gaussian (sigma 2.5 px at 960x432) on the teacher's main blob; frames where the teacher saw nothing are
all-zero maps. Training crops 480x224 windows (biased toward the ball). Held out: every 6th clip.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "work" / "ball" / "student"
W, H = 960, 432
CW, CH = 480, 224
MAX_CLIPS = 70               # per match (~0.6 GB of frames per clip)


class Block(nn.Module):
    def __init__(self, a, b, n=2):
        super().__init__()
        layers = []
        for i in range(n):
            layers += [nn.Conv2d(a if i == 0 else b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


class Student(nn.Module):
    def __init__(self, c=(24, 48, 96, 192)):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = Block(9, c[0]), Block(c[0], c[1]), Block(c[1], c[2], 3), Block(c[2], c[3], 3)
        self.d3, self.d2, self.d1 = Block(c[3] + c[2], c[2]), Block(c[2] + c[1], c[1]), Block(c[1] + c[0], c[0])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        d = self.e4(F.max_pool2d(c, 2))
        u = self.d3(torch.cat([F.interpolate(d, scale_factor=2), c], 1))
        u = self.d2(torch.cat([F.interpolate(u, scale_factor=2), b], 1))
        u = self.d1(torch.cat([F.interpolate(u, scale_factor=2), a], 1))
        return self.out(u)[:, 0]                       # logits, N x H x W


def make_data(mids):
    import ball_track as bt
    D.mkdir(parents=True, exist_ok=True)
    index = []
    for mid in mids:
        video = ROOT / "work" / mid / f"match_{mid}.mp4"
        for f in sorted((ROOT / "work" / "ball" / mid).glob("gt_*.npz")):
            out = D / f"{mid}_{f.stem}.npy"
            z = np.load(f)
            if not out.exists():
                bt.W, bt.H, bt.SX = W, H, 1920 / W
                fr = np.stack(list(bt.decode(video, z["t"][0], z["t"][-1] - z["t"][0] + 0.02, 59.94)))
                n = min(len(fr), len(z["t"]))
                np.save(out, fr[:n])
            index.append(str(out.name))
            if len(index) >= MAX_CLIPS:
                break
            print(out.name, flush=True)
    (D / "index.txt").write_text("\n".join(index))


def labels_for(name):
    mid, stem = name.split("_", 1)
    z = np.load(ROOT / "work" / "ball" / mid / f"{stem[:-4]}.npz")
    b = z["blobs"][:, 0]                                  # main blob: x, y (1080p px), area, peak
    xy = np.full((len(b), 2), np.nan)
    ok = np.isfinite(b[:, 0])
    xy[ok, 0] = b[ok, 0] * W / 1920
    xy[ok, 1] = (b[ok, 1] - 216) * W / 1920
    return xy


def split():
    names = (D / "index.txt").read_text().split()
    return [n for i, n in enumerate(names) if i % 6 != 5], [n for i, n in enumerate(names) if i % 6 == 5]


def batch(cache, names, bs, rng):
    xs, ys = [], []
    gy, gx = np.mgrid[0:CH, 0:CW]
    for _ in range(bs):
        n = names[rng.integers(len(names))]
        fr, xy = cache[n]
        i = rng.integers(2, len(xy))
        if np.isfinite(xy[i, 0]) and rng.random() < 0.8:
            cx = int(np.clip(xy[i, 0] - rng.integers(40, CW - 40), 0, W - CW))
            cy = int(np.clip(xy[i, 1] - rng.integers(30, CH - 30), 0, H - CH))
        else:
            cx, cy = rng.integers(0, W - CW + 1), rng.integers(0, H - CH + 1)
        x = np.concatenate([fr[i], fr[i - 1], fr[i - 2]], 2)[cy:cy + CH, cx:cx + CW]
        t = np.zeros((CH, CW), np.float32)
        if np.isfinite(xy[i, 0]):
            t = np.exp(-((gx - (xy[i, 0] - cx)) ** 2 + (gy - (xy[i, 1] - cy)) ** 2) / (2 * 2.5 ** 2)).astype(np.float32)
        xs.append(x); ys.append(t)
    x = torch.from_numpy(np.stack(xs)).cuda().permute(0, 3, 1, 2).float() / 255.0
    return x, torch.from_numpy(np.stack(ys)).cuda()


def train(minutes):
    tr, _ = split()
    cache = {n: (np.load(D / n, mmap_mode="r"), labels_for(n)) for n in tr}
    net = Student().cuda()
    if (D / "student.pt").exists() and os.environ.get("STUDENT_FRESH") != "1":       # warm start
        net.load_state_dict(torch.load(D / "student.pt", map_location="cuda", weights_only=True))
        print("warm start from student.pt", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(0)
    t0, it = time.time(), 0
    total = minutes * 60
    while time.time() - t0 < total:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + np.cos(np.pi * min(1.0, (time.time() - t0) / total)))
        x, y = batch(cache, tr, 12, rng)
        with torch.autocast("cuda", dtype=torch.float16):
            logit = net(x)
        p = torch.sigmoid(logit.float())
        # focal-style weighting: rare positive pixels
        w = torch.where(y > 0.1, 50.0, 1.0)
        loss = (F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), y, reduction="none") * w).mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        it += 1
        if it % 200 == 0:
            print(f"it {it} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
            torch.save(net.state_dict(), D / "student.pt")
    torch.save(net.state_dict(), D / "student.pt")


def load_student(half=False):
    # fp32 by default: fp16 + cudnn autotuning hit "illegal memory access" on long runs with the GPU shared
    net = Student().to(gpu.dev()).eval()
    net = net.half() if half and gpu.half() else net
    net.load_state_dict(torch.load(D / "student.pt", map_location=gpu.dev(), weights_only=True))
    return net


@torch.no_grad()
def detect(net, frames, thr=0.5):
    """Same output format as ball_track.detect: (n, 3, 4) blobs x, y (1080p px), area, peak."""
    import cv2
    buf, res = [], []
    for f in frames:
        buf = (buf + [f])[-3:]
        out = np.full((3, 4), np.nan)
        if len(buf) == 3:
            x = torch.from_numpy(np.concatenate((buf[2], buf[1], buf[0]), axis=2)).to(gpu.dev()).permute(2, 0, 1)[None]
            x = x.to(next(net.parameters()).dtype) / 255.0
            p = torch.sigmoid(net(x)[0].float())
            if p.max().item() > thr:
                pm = p.cpu().numpy()
                n, lab, st, cen = cv2.connectedComponentsWithStats((pm > thr).astype(np.uint8))
                order = np.argsort(-st[1:, cv2.CC_STAT_AREA])[:3] + 1
                for j, c in enumerate(order):
                    out[j] = (cen[c][0] * 1920 / W, cen[c][1] * 1920 / W + 216, st[c, cv2.CC_STAT_AREA], pm[lab == c].max())
        res.append(out)
    return np.array(res)


@torch.no_grad()
def eval_():
    _, te = split()
    net = load_student()
    agree, fa, fb, n_all = [], 0, 0, 0
    for n in te:
        fr = np.load(D / n, mmap_mode="r"); xy = labels_for(n)
        for i in range(2, len(xy)):
            x = torch.from_numpy(np.concatenate([fr[i], fr[i - 1], fr[i - 2]], 2)).cuda().permute(2, 0, 1)[None].float() / 255
            p = torch.sigmoid(net(x)[0].float())
            m = p.max().item()
            st = m > 0.5
            if st:
                k = p.argmax().item(); sx, sy = k % W, k // W
            te_ok = np.isfinite(xy[i, 0])
            n_all += 1; fa += te_ok; fb += st
            if st and te_ok:
                agree.append(np.hypot(sx - xy[i, 0], sy - xy[i, 1]) * 1920 / W)
    agree = np.array(agree)
    print(f"held-out frames {n_all}: teacher found {fa / n_all:.0%}, student found {fb / n_all:.0%}, both "
          f"{len(agree) / n_all:.0%}, within 10 px (1080p) {np.mean(agree < 10):.0%} of both")
    x = torch.rand(1, 9, H, W).cuda()
    for _ in range(5):
        net(x)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(30):
        net(x)
    torch.cuda.synchronize()
    print(f"student speed: {30 / (time.time() - t):.0f} frames/s at {W}x{H} (GPU possibly shared)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("mids", nargs="*"); ap.add_argument("--minutes", type=float, default=45)
    a = ap.parse_args()
    if a.cmd == "data":
        make_data(a.mids)
    elif a.cmd == "train":
        train(a.minutes)
    else:
        eval_()
