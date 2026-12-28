"""Full-frame WASB/HRNet ball detector runner (pretrained or fine-tuned on the user's footage), 2026-11-22 night.

    python ballnet.py MATCH [--cam A|B] [--weights PATH] [--scale 0.75] [--fps 60] [--thr 0.3] [--sub ft]
                      [--clips auto|labels] [--pad 1 2] [--limit N]

Differences from ball_wasb.py: the WHOLE frame (camera B sees tosses/lobs above row 216, which ball_track.py's crop
cut off), every frame (59.94 fps; --fps 30 = every 2nd), scale chosen per run, sliding triples (frame i is predicted
from frames i-2, i-1, i: causal, one heat map per frame), and up to 5 blobs per frame.
Output: work/ball/<id>[B]/<sub>/<clips>_<k>.npz  t (raw time of that camera), blobs (n, 5, 4) x, y (1080p px),
area (px at network scale), peak; NaN rows when absent; clip = (s, e) in that camera's clock.
For camera B (--cam B) the clips of the main camera are mapped with cam2.to_b.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import gpu

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "work" / "ball" / "thirdparty"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
K = 5


class _Cfg(dict):
    def __getattr__(self, k):
        return self[k]


def _wrap(x):
    return _Cfg({k: _wrap(v) for k, v in x.items()}) if isinstance(x, dict) else x


def build():
    import yaml
    sys.path.insert(0, str(TP / "WASB-SBDT" / "src" / "models"))
    from hrnet import HRNet                                   # noqa: E402  (MIT, model code only)
    cfg = yaml.safe_load(open(TP / "WASB-SBDT" / "src" / "configs" / "model" / "wasb.yaml"))
    return HRNet(_wrap(cfg))


class OnnxNet:
    """The WASB network through DirectX (speed_pack.py "directx": ONNX Runtime with DirectML; 2026-12-14). Called
    like the PyTorch model: model(x) -> {0: heat maps}. Same answers within 1e-5 on the main PC."""

    def __init__(self, path):
        self.s = gpu.ort_session(path)
        self.inp = self.s.get_inputs()[0].name

    def parameters(self):
        yield torch.zeros(1)                    # detect() reads the device from here: the processor side

    def __call__(self, x):
        return {0: torch.from_numpy(self.s.run(None, {self.inp: x.float().numpy()})[0])}

    def eval(self):
        return self


def load(weights=None, dev=None):
    if weights is None and dev is None and gpu.onnx_of("wasb"):
        return OnnxNet(gpu.onnx_of("wasb"))
    dev = dev or gpu.dev()                     # NVIDIA / AMD graphics card, else the processor
    m = build()
    w = Path(weights) if weights else TP / "wasb_w" / "wasb_tennis.pth.tar"
    sd = torch.load(w, map_location="cpu", weights_only=True)
    sd = sd.get("model_state_dict", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.to(dev).eval()


def fps_of(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    num, den = r.split()[0].split("/")
    return float(num) / float(den)


def frames(video, t0, dur, every=1, size=(1920, 1080)):
    """Full frames (RGB uint8, resized to `size`) from t0 for dur seconds; every=2 keeps every 2nd frame."""
    w, h = size
    vf = (f"select='not(mod(n\\,{every}))'," if every > 1 else "") + f"scale={w}:{h}"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *gpu.hw(), "-ss", f"{t0:.3f}", "-i", str(video),
           "-t", f"{dur:.3f}", "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.stdout.close(); p.wait()


def net_size(scale):
    w = int(round(1920 * scale / 32)) * 32
    h = int(round(1080 * scale / 32)) * 32
    return w, h


def blobs_of(hm, thr, sx, sy, k=K):
    out = np.full((k, 4), np.nan)
    m = (hm > thr).astype(np.uint8)
    if m.any():
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if n > 1:
            peaks = np.array([hm[lab == c].max() for c in range(1, n)])
            order = np.argsort(-peaks)[:k]
            for j, c in enumerate(order):
                # sub-pixel centre: heat-weighted mean inside the blob
                ys, xs = np.nonzero(lab == c + 1)
                w = hm[ys, xs]
                out[j] = ((xs * w).sum() / w.sum() * sx + sx / 2 - 0.5, (ys * w).sum() / w.sum() * sy + sy / 2 - 0.5,
                          st[c + 1, cv2.CC_STAT_AREA], peaks[c])
    return out


def _peaks_np(hm, thr, sx, sy, k=K):
    """peaks_of for a heat map on the processor (DirectX pack, processor only), with numpy + OpenCV: the same
    answers as the torch version, ~20 ms a frame faster there (2026-12-19: torch's small ops on the processor cost
    ~22 ms a frame, as much as 3x the DirectX ball model itself). hm: float32 numpy (H, W)."""
    out = np.full((k, 4), np.nan)
    mx = cv2.dilate(hm, np.ones((7, 7), np.uint8))      # = max_pool2d(7, 1, 3): the border counts as -inf in both
    ys, xs = np.nonzero((hm == mx) & (hm > thr))
    if not len(ys):
        return out
    v = hm[ys, xs]
    o = np.argsort(-v, kind="stable")[:k]
    ys, xs, v = ys[o], xs[o], v[o]
    pad = np.pad(hm, 2)
    oy, ox = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    P = pad[ys[:, None, None] + oy, xs[:, None, None] + ox]                     # (m, 5, 5)
    w = P * (P > thr * 0.5)
    ws = np.maximum(w.sum((1, 2)), 1e-6)
    cx = xs + (w * (ox - 2)).sum((1, 2)) / ws
    cy = ys + (w * (oy - 2)).sum((1, 2)) / ws
    area = (P > thr).sum((1, 2))
    out[: len(v)] = np.stack([(cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5, area, v], 1)
    return out


def peaks_of(hm, thr, sx, sy, k=K):
    """GPU version: local maxima (7x7) above thr, top k by value; centre = heat-weighted mean of the 5x5 around the
    peak; 'area' = number of pixels > thr in that 5x5 (a size hint). hm: torch (H, W) on the GPU (on the processor
    it hands over to _peaks_np, the same answers faster)."""
    import torch.nn.functional as Fn
    if hm.device.type == "cpu" and os.environ.get("BWEH_PEAKS_TORCH") != "1":
        return _peaks_np(hm.numpy(), thr, sx, sy, k)
    out = np.full((k, 4), np.nan)
    h = hm[None, None]
    mx = Fn.max_pool2d(h, 7, 1, 3)
    cand = ((h == mx) & (h > thr))[0, 0]
    ys, xs = torch.nonzero(cand, as_tuple=True)
    if not len(ys):
        return out
    v = hm[ys, xs]
    o = torch.argsort(v, descending=True)[:k]
    ys, xs, v = ys[o], xs[o], v[o]
    pad = Fn.pad(h, (2, 2, 2, 2))[0, 0]
    oy, ox = torch.meshgrid(torch.arange(5, device=hm.device), torch.arange(5, device=hm.device), indexing="ij")
    P = pad[ys[:, None, None] + oy, xs[:, None, None] + ox]                     # (m, 5, 5)
    w = P * (P > thr * 0.5)
    ws = w.sum((1, 2)).clamp_min(1e-6)
    cx = xs.float() + ((w * (ox - 2)).sum((1, 2)) / ws)
    cy = ys.float() + ((w * (oy - 2)).sum((1, 2)) / ws)
    area = (P > thr).sum((1, 2)).float()
    r = torch.stack([(cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5, area, v], 1).cpu().numpy()
    out[: len(r)] = r
    return out


@torch.no_grad()
def detect(model, frame_iter, scale=0.75, thr=0.3, keep_maps=False, batch=4):
    """Non-overlapping triples (as WASB's own inference): frames (3m, 3m+1, 3m+2) -> their 3 heat maps; `batch`
    triples per forward pass. -> (n, K, 4)[, maps (uint8)]."""
    W, H = net_size(scale)
    sx, sy = 1920 / W, 1080 / H
    dev = next(model.parameters()).device
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(dev); std = torch.tensor(STD).view(1, 3, 1, 1).to(dev)
    res, maps, buf = [], [], []

    def flush(buf):
        n = len(buf)
        x = torch.from_numpy(np.stack(buf)).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        pad = (-n) % 3
        if pad:
            x = torch.cat([x, x[-1:].repeat(pad, 1, 1, 1)])
        x = x.reshape(-1, 9, H, W)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda" and gpu.half()):
            y = model(x)[0]
        y = y.float().sigmoid().reshape(-1, H, W)[:n]
        for j in range(n):
            res.append(peaks_of(y[j], thr, sx, sy))
            if keep_maps:
                maps.append((y[j].cpu().numpy() * 255).astype(np.uint8))
    for f in frame_iter:
        if f.shape[1] != W or f.shape[0] != H:
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        buf.append(f)
        if len(buf) == 3 * batch:
            flush(buf); buf = []
    if buf:
        flush(buf)
    res = np.array(res).reshape(-1, K, 4)
    return (res, maps) if keep_maps else res


def clip_list(mid, kind):
    if kind == "labels":
        rows = list(csv.DictReader(open(ROOT / "work" / mid / "winner_labels.csv")))
    else:
        rows = list(csv.DictReader(open(ROOT / "output" / mid / "points.csv")))
    return [(float(r["start_s"]), float(r["end_s"])) for r in rows]


def video_of(mid, cam):
    return ROOT / "work" / (mid + ("B" if cam == "B" else "")) / f"match_{mid}{'B' if cam == 'B' else ''}.mp4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--cam", default="A"); ap.add_argument("--weights")
    ap.add_argument("--scale", type=float, default=0.75); ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--thr", type=float, default=0.3); ap.add_argument("--sub", default="ft")
    ap.add_argument("--clips", default="labels"); ap.add_argument("--pad", nargs=2, type=float, default=(1.0, 2.0))
    ap.add_argument("--limit", type=int); ap.add_argument("--only", help="comma list of clip indices")
    ap.add_argument("--tail", type=float, help="only the last TAIL s of each point (+ pad[1] after the end)")
    ap.add_argument("--every", type=int, default=1, help="every k-th clip")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    video = video_of(a.mid, a.cam)
    fps_in = fps_of(video)
    every = 2 if (a.fps <= 30 and fps_in > 45) else 1
    cl = clip_list(a.mid, a.clips)
    if a.cam == "B":
        import cam2
        cfg = cam2.load(a.mid)
        cl = [(cam2.to_b(cfg, s), cam2.to_b(cfg, e)) for s, e in cl]
    idx = [int(i) for i in a.only.split(",")] if a.only else list(range(0, len(cl), a.every))[: a.limit]
    out = ROOT / "work" / "ball" / (a.mid + ("B" if a.cam == "B" else "")) / a.sub
    out.mkdir(parents=True, exist_ok=True)
    model = load(a.weights)
    t_start = time.time()
    for k in idx:
        s, e = cl[k]
        f = out / f"{a.clips}_{k:04d}.npz"
        if f.exists():
            continue
        t0 = max(0.0, s - a.pad[0], e - a.tail if a.tail else 0.0)
        dur = e + a.pad[1] - t0
        W, H = net_size(a.scale)
        bl = detect(model, frames(video, t0, dur, every, (W, H)), a.scale, a.thr)
        t = t0 + np.arange(len(bl)) * every / fps_in
        np.savez(f.with_suffix(".part.npz"), t=t, blobs=bl, clip=np.array([s, e]))
        Path(f.with_suffix(".part.npz")).replace(f)
        print(f"{a.mid}{a.cam} clip {k}: {len(bl)} frames, ball in {np.isfinite(bl[:, 0, 0]).mean():.0%} "
              f"({time.time() - t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
