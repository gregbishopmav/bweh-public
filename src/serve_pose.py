"""Serve detection from player pose (YOLO11m-pose): which end serves, when each serve happens.

    python serve_pose.py run MATCH [--clips auto|gt] [--pad 1.5] [--max-len S]
          pose for every point window -> work/<id>/serves.csv (auto = output/<id>/points.csv) or serves_gt.csv
    python serve_pose.py eval MATCH        server end / serve timing / false re-serves on the user's clips
    python serve_pose.py faults MATCH      auto clips flagged "fault + re-serve" vs the user's own clip starts
    python serve_pose.py yt ytNN           server end + new game vs the scoreboard of a YouTube upload
    python serve_pose.py refar MATCH       redo only the far pass in the cache (after a far-crop change)
    python serve_pose.py sheet MATCH T0 T1 out.jpg    contact sheet with skeletons (debug)

API: serves(mid, t0, t1) -> [(t, end, x_court), ...]   t = raw time of the serve (max arm-up ~ contact),
     end = 'near' | 'far', x_court = server's feet across the court in metres (+ = right as seen from the camera).
     serve_events() gives more per serve; fault_pairs() / new_game_flags() / server_colours() as used by `run`.
serves.csv columns: first serve (t, end, x, deuce/ad side), new_game (1/0/''), fault_reserve_t (time of the
re-serve when the clip holds a fault/let + re-serve: the clip should start ~1.5 s before it), server torso colour.

How (docs/prior_art.md item 3): frames at 10 fps from the stitched video (any resolution, scaled to 1080p),
two pose passes per frame:
  near = full frame at imgsz 1280 (near players are 100-400 px tall);
  far  = a band around the far baseline (from work/<id>/court.json), upscaled 3x and run at that size
         (far players are only ~40-70 px tall at 1080p).
Feet (ankles, else box bottom) go through the court homography. A player counts as a possible server when his feet
are within IN_M metres inside his baseline or behind it and inside the doubles sidelines (+0.5 m).
Arm-up score = (shoulder y - highest wrist y) / torso length. A serve = a run of frames (toss and hit merged)
where a baseline player's arm-up score > THR, and that player stood still (<= STILL body heights) in the 2 s
before; its time = the frame with the highest score.
Fault + re-serve = two serves, same end, same side, 3-20 s apart, receiver still before both, and at most one
loud audio strike between them.
Pose detections are cached per 10 fps frame under work/pose/<id>/ (only windows asked for are computed).
"""
import argparse
import csv
import json
import math
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import os

import numpy as np
from safe_write import save_np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import court as courtmod  # noqa: E402
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)

WEIGHTS = ROOT / "work" / "thirdparty" / "artifacts" / "pose" / "yolo11m-pose.pt"
FPS = 10.0
FW, FH = 1920, 1080
UPS = 3.0
BATCH = gpu.batch(8)
HW, HL = 10.97 / 2, 23.77 / 2
IN_M = 1.5        # feet up to this far inside the baseline still count as "at the baseline"
THR = 0.55        # arm-up score threshold (wrist this many torso lengths above the shoulders)
STILL = 0.3       # max movement (body heights) in the 2 s before the arm goes up; true serves <= 0.26 on 3268
KPC = 0.25        # keypoint confidence floor
MERGE = 15        # frames: arm-up runs closer than this are one serve motion (toss arm, then racket arm)
FAR_V = 2         # far-crop version stored in the cache (1 = wide crop at imgsz 1920)
NCOL = 58         # k, pass, conf, x1, y1, x2, y2, 17 x (x, y, c)
FULL_POSE_FPS = 0.0   # full-match pose pre-pass before cutting (autocut; BWEH_FULL_POSE_FPS overrides); 0 = off

_model = None


def video_path(mid):
    p = ROOT / "work" / mid / f"match_{mid}.mp4"
    idx = ROOT / "work" / "yt_index.json"
    if not p.exists() and idx.exists() and mid in json.loads(idx.read_text()):
        p = Path(json.loads(idx.read_text())[mid]["file"])        # a YouTube upload (read-only)
    if not p.exists():
        raise SystemExit(f"no stitched video {p}")
    return p


def far_crop(cz):
    """Crop rectangle (x0, y0, x1, y1) in 1080p px: a band around the far baseline (where a far server stands).
    Upscaled 3x and run at the crop's own size, so the ~40-60 px far players really are seen 3x bigger
    (a wider crop at imgsz 1920 got shrunk back and missed the standing far server)."""
    fl, fr = cz.to_img([[-HW, HL], [HW, HL]])
    y0 = int(max(0, min(fl[1], fr[1]) - 130))
    y1 = int(min(FH, max(fl[1], fr[1]) + 45))
    x0 = int(max(0, fl[0] - 220))
    x1 = int(min(FW, fr[0] + 220))
    return x0, y0, x1, y1


def far_imgsz(crop):
    return int(min(2560, math.ceil((crop[2] - crop[0]) * UPS / 32) * 32))


def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        from ultralytics.utils import LOGGER
        LOGGER.setLevel(40)   # silences the per-call 'half is deprecated' warning
        _model = gpu.yolo_model(WEIGHTS)
    return _model


def decode(video, k0, n, step=1):
    """n frames at 10 fps (every step-th one: 10 / step fps) starting at frame index k0 (t = k0 / 10), as 1080p BGR."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "fatal", *gpu.hw(), "-ss", f"{k0 / FPS:.3f}",
           "-i", str(video), "-t", f"{n * step / FPS + 0.05:.3f}", "-vf", f"fps={FPS / step:g},scale={FW}:{FH}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    sz = FW * FH * 3
    for i in range(n):
        buf = p.stdout.read(sz)
        if len(buf) < sz:
            break
        yield k0 + i * step, np.frombuffer(buf, np.uint8).reshape(FH, FW, 3)
    p.kill(); p.stdout.close(); p.wait()


def _rows(res, k, pas, sx, ox, oy):
    out = []
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return out
    b = res.boxes.xyxy.cpu().numpy(); c = res.boxes.conf.cpu().numpy(); kp = res.keypoints.data.cpu().numpy()
    for bb, cc, kk in zip(b, c, kp):
        kk = kk.copy(); kk[:, 0] = kk[:, 0] / sx + ox; kk[:, 1] = kk[:, 1] / sx + oy
        bb = np.array([bb[0] / sx + ox, bb[1] / sx + oy, bb[2] / sx + ox, bb[3] / sx + oy])
        out.append(np.concatenate([[k, pas, cc], bb, kk.reshape(-1)]).astype(np.float32))
    return out


_model2 = None


def _workers():
    """Model copies working at once. Two on a PyTorch graphics card: one prepares its images on the processor while
    the other runs on the card (2026-12-19, 4060: 57 -> 48 ms a frame, the very same detections). One on DirectX
    and the processor, where a second copy only competes. BWEH_POSE_THREADS overrides."""
    v = os.environ.get("BWEH_POSE_THREADS")
    if v and v.isdigit():
        return max(1, min(2, int(v)))
    import trt_yolo
    if trt_yolo.folder():           # TensorRT engines: one copy (two loading at once broke its CUDA graph capture)
        return 1
    return 2 if gpu.torch_gpu() else 1


def pose_frames(video, k0, n, crop, near=True, step=1):
    """Run both passes (or only the far one) on frames k0, k0+step, ... (n frames). Returns (rows (N, 58), frames done).
    A thread decodes and makes the far crops while the models run; batches come back in order, so the result is the
    same as doing it one batch after another."""
    global _model2
    x0, y0, x1, y1 = crop; fsz = far_imgsz(crop)
    models = [get_model()]
    if _workers() > 1:
        if _model2 is None:
            _model2 = gpu.yolo_model(WEIGHTS)
        models.append(_model2)
    q = queue.Queue(maxsize=2 + len(models))
    out, err = {}, []

    def produce():
        try:
            buf, i = [], 0
            for k, f in decode(video, k0, n, step):
                buf.append((k, f, cv2.resize(f[y0:y1, x0:x1], None, fx=UPS, fy=UPS, interpolation=cv2.INTER_CUBIC)))
                if len(buf) == BATCH:
                    q.put((i, buf)); buf, i = [], i + 1
            if buf:
                q.put((i, buf))
        except BaseException as e:      # noqa: BLE001  (handed to the caller below)
            err.append(e)
        finally:
            for _ in models:
                q.put(None)

    def work(m):
        try:
            while (it := q.get()) is not None:
                i, buf = it
                r1 = (m.predict([f for _, f, _ in buf], imgsz=1280, conf=0.25, verbose=False, **gpu.yolo())
                      if near else [None] * len(buf))
                r2 = m.predict([c for _, _, c in buf], imgsz=fsz, conf=0.2, verbose=False, **gpu.yolo())
                rows = []
                for (k, _, _), a, b in zip(buf, r1, r2):
                    if a is not None:
                        rows.extend(_rows(a, k, 0, 1.0, 0, 0))
                    rows.extend(_rows(b, k, 1, UPS, x0, y0))
                out[i] = (rows, [k for k, _, _ in buf])
        except BaseException as e:      # noqa: BLE001
            err.append(e)
            while q.get() is not None:  # keep draining so the decoder never blocks
                pass

    ts = [threading.Thread(target=produce, daemon=True)] + [threading.Thread(target=work, args=(m,), daemon=True)
                                                             for m in models]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if err:
        raise err[0]
    rows = [r for i in sorted(out) for r in out[i][0]]
    done = [k for i in sorted(out) for k in out[i][1]]
    return (np.array(rows, np.float32).reshape(-1, NCOL), done)


# ---------------------------------------------------------------- cache
def cache_dir(mid, root=None):
    # POSE_CACHE_DIR = another cache root (cold A/B 2026-11-28: work/pose_cold = only the pose a new-match run computes;
    # work/pose/<id> of the labelled matches also holds dense pose over the user's own clips from labelling runs)
    root = root or os.environ.get("POSE_CACHE_DIR")
    root = (Path(root) if Path(root).is_absolute() else ROOT / root) if root else ROOT / "work" / "pose"
    d = root / mid
    d.mkdir(parents=True, exist_ok=True)
    return d


def cached(mid, root=None):
    """(set of frame indices done, rows array)."""
    done, rows = set(), []
    for p in sorted(cache_dir(mid, root).glob("seg_*.npz")):
        try:
            with np.load(p) as z:
                dn, rw = z["done"].tolist(), z["rows"]
        except Exception as ex:  # noqa: BLE001  (cut off by a full disk or a power cut: those frames are looked at again)
            print(f"  pose cache {p.name} is damaged and is made again ({type(ex).__name__})", flush=True)
            p.unlink(missing_ok=True)
            continue
        done.update(dn); rows.append(rw)
    return done, (np.concatenate(rows) if rows else np.zeros((0, NCOL), np.float32))


def ensure(mid, windows, log=True):
    """Compute pose for all 10 fps frames inside the windows [(t0, t1), ...] that are not cached yet."""
    done, _ = cached(mid)
    need = set()
    for t0, t1 in windows:
        need.update(range(int(math.ceil(t0 * FPS)), int(math.floor(t1 * FPS)) + 1))
    miss = sorted(need - done)
    if not miss:
        return
    if os.environ.get("POSE_CACHE_ONLY") == "1":     # A/B runs while the GPU is busy: use what is cached, compute nothing
        if log:
            print(f"  pose {mid}: {len(miss)} frames not cached, skipped (POSE_CACHE_ONLY)", flush=True)
        return
    runs, s, prev = [], miss[0], miss[0]
    for k in miss[1:]:
        if k - prev > 20:
            runs.append((s, prev)); s = k
        prev = k
    runs.append((s, prev))
    video = video_path(mid)
    tot = sum(b - a + 1 for a, b in runs); n_done = 0; tstart = time.time()
    for a, b in runs:
        crop = far_crop(courtmod.load(mid, a / FPS))      # the court where the camera pointed then
        rows, dn = pose_frames(video, a, b - a + 1, crop)
        save_np(cache_dir(mid) / f"seg_{a}_{b}.npz", packed=True, rows=rows, done=np.array(dn, np.int64), far_v=FAR_V)
        n_done += b - a + 1
        if log:
            el = time.time() - tstart
            print(f"  pose {mid}: {n_done}/{tot} frames, {n_done / el:.1f} frames/s", flush=True)


def video_duration(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    return float(out.strip())


def full_step():
    """Full-match pose pre-pass for cutting (2026-11-28): every step-th 10 fps frame; 0 = off.
    BWEH_FULL_POSE_FPS (default FULL_POSE_FPS) = frames per second of video, 0 = off."""
    f = float(os.environ.get("BWEH_FULL_POSE_FPS", FULL_POSE_FPS))
    return 0 if f <= 0 else max(1, int(round(FPS / f)))


def ensure_full(mid, step=1, t0=0.0, t1=None, chunk_s=300.0, log=print):
    """Pose on every step-th 10 fps frame of the whole match (from t0) that is not cached yet, saved in chunks of
    chunk_s s (seg_A_B_fSTEP.npz; a crash resumes). Returns (frames computed, seconds)."""
    video = video_path(mid)
    t1 = video_duration(video) if t1 is None else t1
    done, _ = cached(mid)
    ks = [k for k in range(int(math.ceil(t0 * FPS / step)) * step, int(t1 * FPS), step) if k not in done]
    if not ks or os.environ.get("POSE_CACHE_ONLY") == "1":
        return 0, 0.0
    runs, cur = [], [ks[0]]                         # runs of consecutive missing frames, at most chunk_s long
    for k in ks[1:]:
        if k - cur[-1] > max(step, 20) or (k - cur[0]) >= chunk_s * FPS:   # short cached stretches: decode through
            runs.append(cur); cur = [k]
        else:
            cur.append(k)
    runs.append(cur)
    tstart = time.time(); n_done = 0
    log(f"full-match pose ({FPS / step:g} fps, {t0:.0f}-{t1:.0f} s): {len(ks)} frames to compute", flush=True)
    for r in runs:
        crop = far_crop(courtmod.load(mid, r[0] / FPS))
        rows, dn = pose_frames(video, r[0], (r[-1] - r[0]) // step + 1, crop, step=step)
        want = set(r)
        dn = [k for k in dn if k in want]
        rows = rows[np.isin(rows[:, 0].astype(np.int64), dn)]
        save_np(cache_dir(mid) / f"seg_{r[0]}_{r[-1]}_f{step}.npz", packed=True, rows=rows, done=np.array(dn, np.int64),
                            far_v=FAR_V)
        n_done += len(dn)
        el = time.time() - tstart
        log(f"  full-match pose {mid}: {n_done}/{len(ks)} frames, {n_done / max(el, 1e-6):.1f} frames/s, "
            f"{el / 60:.0f} min", flush=True)
    return n_done, time.time() - tstart


def refar(mid, log=True):
    """Redo only the far pass in cached segments made with an older far crop."""
    video = video_path(mid); crop = far_crop(courtmod.load(mid)); tstart = time.time(); n_done = 0
    segs = [p for p in sorted(cache_dir(mid).glob("seg_*.npz")) if int(np.load(p).get("far_v", 1)) != FAR_V]
    tot = sum(len(np.load(p)["done"]) for p in segs)
    for p in segs:
        z = np.load(p); dn = z["done"]; rows = z["rows"]
        far, dn2 = pose_frames(video, int(dn.min()), int(dn.max() - dn.min() + 1), crop, near=False)
        rows = np.concatenate([rows[rows[:, 1] == 0], far[np.isin(far[:, 0], dn)]])
        save_np(p, packed=True, rows=rows, done=dn, far_v=FAR_V)
        n_done += len(dn)
        if log:
            print(f"  far pass {mid}: {n_done}/{tot} frames, {n_done / (time.time() - tstart):.1f} frames/s", flush=True)


# ---------------------------------------------------------------- analysis
class Pose:
    """Per-detection features for one match."""

    def __init__(self, mid, root=None):
        self.mid, self.fallback = mid, root is not None
        self.done, R = cached(mid, root)
        self.cz = courtmod.load(mid)
        hf = ROOT / "work" / mid / "hits.npy"
        self.hits = np.load(hf) if hf.exists() else None
        self.k = R[:, 0].astype(int); self.pas = R[:, 1].astype(int); self.conf = R[:, 2]
        self.box = R[:, 3:7]
        kp = R[:, 7:].reshape(-1, 17, 3); self.kp = kp
        n = len(R)
        vis = kp[:, :, 2] > KPC
        # feet: ankles if seen, else box bottom centre
        fx = (self.box[:, 0] + self.box[:, 2]) / 2; fy = self.box[:, 3].copy()
        an = vis[:, 15] & vis[:, 16]
        fx[an] = (kp[an, 15, 0] + kp[an, 16, 0]) / 2; fy[an] = np.maximum(kp[an, 15, 1], kp[an, 16, 1])
        self.feet_img = np.stack([fx, fy], 1)
        self.feet = self.cz.to_court(self.feet_img) if n else np.zeros((0, 2))
        net = self.cz.net_y(fx) if n else np.zeros(0)
        segs = courtmod.segments(mid) if n else None
        if segs:                                   # the camera moved: each detection uses its stretch's court
            ts = self.k / FPS
            for a, b, cz in segs:
                m = (ts >= a) & (ts < b)
                if cz is not None and m.any():
                    self.feet[m] = cz.to_court(self.feet_img[m])
                    net[m] = cz.net_y(fx[m])
        # which pass to trust: far players from the far crop pass, near players from the full-frame pass
        self.end = np.where(self.feet[:, 1] > 0, 1, -1) if n else np.zeros(0, int)
        self.use = ((self.pas == 1) & (fy < net + 15)) | ((self.pas == 0) & (fy >= net + 15))
        self.oncourt = (np.abs(self.feet[:, 0]) < HW + 2.5) & (np.abs(self.feet[:, 1]) < HL + 6) if n else np.zeros(0, bool)
        self.baseline = np.abs(self.feet[:, 1]) > HL - IN_M if n else np.zeros(0, bool)
        # arm-up score
        sh_y = np.where(vis[:, 5] & vis[:, 6], (kp[:, 5, 1] + kp[:, 6, 1]) / 2,
                        np.where(vis[:, 5], kp[:, 5, 1], np.where(vis[:, 6], kp[:, 6, 1], np.nan)))
        hp_y = np.where(vis[:, 11] & vis[:, 12], (kp[:, 11, 1] + kp[:, 12, 1]) / 2,
                        np.where(vis[:, 11], kp[:, 11, 1], np.where(vis[:, 12], kp[:, 12, 1], np.nan)))
        wr = np.where(vis[:, [9, 10]], kp[:, [9, 10], 1], np.inf).min(1)
        torso = hp_y - sh_y
        ok = np.isfinite(sh_y) & np.isfinite(hp_y) & np.isfinite(wr) & (torso > 3)
        self.armup = np.where(ok, (sh_y - wr) / np.where(ok, torso, 1), np.nan)
        self.cand = self.use & self.oncourt & self.baseline
        self.order = np.argsort(self.k, kind="stable")
        self.ks = self.k[self.order]

    def frames(self, t0, t1):
        a = np.searchsorted(self.ks, int(math.ceil(t0 * FPS))); b = np.searchsorted(self.ks, int(math.floor(t1 * FPS)), "right")
        return self.order[a:b]

    def armup_series(self, t0, t1):
        """Per 10 fps frame in [t0, t1]: best arm-up score at the near / far baseline and that player's x_court."""
        ka, kb = int(math.ceil(t0 * FPS)), int(math.floor(t1 * FPS))
        n = kb - ka + 1
        s = {e: np.full(n, np.nan) for e in (-1, 1)}; x = {e: np.full(n, np.nan) for e in (-1, 1)}
        for i in self.frames(t0, t1):
            if not self.cand[i] or not np.isfinite(self.armup[i]):
                continue
            e = self.end[i]; j = self.k[i] - ka
            if not (s[e][j] >= self.armup[i]):
                s[e][j] = self.armup[i]; x[e][j] = self.feet[i, 0]
        return ka, s, x

    def still_before(self, t, e, x, a=2.0, b=0.4):
        """How far the player at the same baseline nearest to x moved in [t - a, t - b], in body heights
        (image feet position / box height; metres were too coarse at the far end, where 1 px of depth ~ 0.3 m).
        A server stands still (bouncing the ball, then the toss); a rally player at the baseline is moving."""
        best = {}
        for i in self.frames(t - a, t - b):
            if self.use[i] and self.oncourt[i] and self.end[i] == e and abs(self.feet[i, 1]) > HL - IN_M - 1:
                px = self.feet[i, 0]
                if abs(px - x) < 2.0 and (self.k[i] not in best or abs(px - x) < abs(best[self.k[i]][0] - x)):
                    best[self.k[i]] = (px, *self.feet_img[i], self.box[i, 3] - self.box[i, 1])
        if len(best) < 3:
            return np.nan
        q = np.array(list(best.values()))
        h = max(float(np.median(q[:, 3])), 5.0)
        d = q[:, 1:3] - np.median(q[:, 1:3], 0)
        return float(np.max(np.hypot(d[:, 0], d[:, 1])) / h)


def serve_events(P, t0, t1, thr=THR, still=None):
    """Arm-up events at either baseline: (t, end, x_court, score, n_frames, moved_m_before).
    still = max body heights the player may move in the 2 s before (default STILL; inf = no check).
    BWEH_POSE_FALLBACK (off by default): see _fallback."""
    ev = _serve_events(P, t0, t1, thr, still)
    if not ev and FALLBACK and not getattr(P, "fallback", True):
        ev = _fallback(P.mid, t0, t1, thr, still)
    return ev


# Far-server fallback (2026-12-21 A/B, research flag; docs/history.md "RTMPose fallback"). BWEH_POSE_FALLBACK=<folder>:
# where YOLO finds no serve, the window is written to <folder>/<id>/want.txt, and if <folder>/<id> holds pose for it
# (near pass = the YOLO cache, far pass = RTMPose on the same 3x far crop, made by pose_alt.py fill in its own venv),
# the serve is looked for in that pose instead.
FALLBACK = os.environ.get("BWEH_POSE_FALLBACK", "")
_FB = {}


def _fallback(mid, t0, t1, thr, still):
    d = Path(FALLBACK) / mid
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "want.txt", "a") as fh:
        fh.write(f"{t0 - 2.5:.2f} {t1:.2f}\n")
    if mid not in _FB:
        _FB[mid] = Pose(mid, root=FALLBACK) if any(d.glob("seg_*.npz")) else None
    Q = _FB[mid]
    need = range(int(math.ceil(t0 * FPS)), int(math.floor(t1 * FPS)) + 1)
    if Q is None or sum(k in Q.done for k in need) < 0.8 * len(need):
        return []
    return _serve_events(Q, t0, t1, thr, still)


def _serve_events(P, t0, t1, thr=THR, still=None):
    still = STILL if still is None else still
    ka, s, x = P.armup_series(t0, t1)
    ev = []
    for e, name in ((-1, "near"), (1, "far")):
        a = np.nan_to_num(s[e], nan=-9)
        idx = np.nonzero(a > thr)[0]
        if not len(idx):
            continue
        groups, cur = [], [idx[0]]
        for i in idx[1:]:
            if i - cur[-1] <= MERGE:
                cur.append(i)
            else:
                groups.append(cur); cur = [i]
        groups.append(cur)
        for g in groups:
            j = g[int(np.argmax(a[g]))]
            t = (ka + j) / FPS
            mv = P.still_before(t - (j - g[0]) / FPS, e, float(x[e][j]))     # before the arm first went up
            if (still is not None and mv > still) or abs(x[e][j]) > HW + 0.5:   # unknown move (nan) is kept; servers stand inside the doubles sidelines
                continue
            ev.append((t, name, float(x[e][j]), float(a[j]), len(g), mv))
    ev.sort()
    return ev


FIRST_WIN = 2.0   # s: among events this close to the earliest one, the strongest arm-up is the serve


def first_serve(ev):
    """The point's serve: the highest arm-up score among the events within FIRST_WIN s of the earliest one.
    (A receiver's high return or a noisy far pose can come just before/after the real serve at the other end;
    taking the earliest event flipped the server end on 8 of 238 clips of 3273 + 3272.)"""
    if not ev:
        return None
    return max((e for e in ev if e[0] - ev[0][0] <= FIRST_WIN), key=lambda e: e[3])


def serves(mid, t0, t1, thr=THR, compute=True):
    """[(t, end, x_court)] for every serve motion in [t0, t1] (raw seconds)."""
    if compute:
        ensure(mid, [(t0, t1)], log=False)
    return [ev[:3] for ev in serve_events(Pose(mid), t0, t1, thr)]


def server_colours(mid, events, P=None):
    """Torso colour (median CIE Lab of the shoulder-hip box) of the server at each (t, end, x) serve, from one
    full-res frame 0.5 s before the serve (standing, arm not yet across the body). nan row when not found.
    Purpose: same end + different colour = a different server = a new game."""
    P = P or Pose(mid); video = video_path(mid); out = []
    for t, end, x in events:
        k = int(round((t - 0.5) * FPS)); e = -1 if end == "near" else 1
        best = None
        for i in P.frames(k / FPS, k / FPS):
            if P.use[i] and P.end[i] == e and P.oncourt[i] and abs(P.feet[i, 0] - x) < 1.5:
                if best is None or abs(P.feet[i, 0] - x) < abs(P.feet[best, 0] - x):
                    best = i
        lab = np.full(3, np.nan)
        if best is not None:
            kp = P.kp[best]; pts = kp[[5, 6, 11, 12]]
            if (pts[:, 2] > KPC).all():
                x0, x1 = pts[:, 0].min(), pts[:, 0].max(); y0, y1 = pts[:, 1].min(), pts[:, 1].max()
                dx, dy = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
                x0, x1, y0, y1 = int(x0 + dx), int(x1 - dx), int(y0 + dy), int(y1 - dy)
                if x1 - x0 >= 2 and y1 - y0 >= 2:
                    f = next(decode(video, k, 1), (None, None))[1]
                    if f is not None:
                        patch = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
                        lab = np.median(patch, 0)
        out.append(lab)
    return np.array(out).reshape(-1, 3)


COL_T2, COL_T1 = 35.0, 60.0   # Lab distance for "a different server" (both / only one comparison available)


def new_game_flags(first, lab):
    """first = per point (t, end, x) of its first serve or None; lab = server torso colours (n, 3).
    1 = first point of a new game, 0 = not, '' = unknown. A new game starts at point k when
      - the server's end changed from point k-1, or
      - the server's colour differs from the same-side point two back, on BOTH sides of the boundary
        (k vs k-2 and k+1 vs k-1; the lights change the colour between deuce and ad, so only same-side
        points are compared), and point k is served from deuce, or
      - points k-1 and k are both served from deuce (a repeated side: new game, or a dropped point)."""
    n = len(first)
    end = [f[1] if f else None for f in first]
    side = [side_of(f[1], f[2]) if f else 0 for f in first]

    def d(i, j):
        if min(i, j) < 0 or max(i, j) >= n or end[i] is None or end[i] != end[j] or np.isnan(lab[i, 0]) or np.isnan(lab[j, 0]):
            return np.nan
        return float(np.linalg.norm(lab[i] - lab[j]))
    out = []
    for k in range(n):
        if k == 0:
            out.append(1); continue
        if end[k] and end[k - 1]:
            if end[k] != end[k - 1]:
                out.append(1); continue
        elif not end[k]:
            out.append(""); continue
        if side[k] > 0 and side[k - 1] > 0:
            out.append(1); continue
        a, b = d(k, k - 2), d(k + 1, k - 1)
        if np.isfinite(a) and np.isfinite(b):
            col = min(a, b) > COL_T2
        elif np.isfinite(a) or np.isfinite(b):
            col = np.nanmax([a, b]) > COL_T1
        else:
            out.append("" if side[k] >= 0 else 0); continue
        out.append(1 if col and side[k] >= 0 else 0)
    return out


# ---------------------------------------------------------------- windows / CLI
def windows(mid, kind, pad, max_len=None):
    """[(n, t0, t1)]: the user's clips (gt) or the auto-cut points (auto), t0 = start - pad.
    max_len = only the first max_len s after the start (enough for the first serve)."""
    if kind == "gt":
        rows = list(csv.DictReader(open(ROOT / "results" / mid / "ground_truth_segments.csv")))
        W = [(int(r["clip"]), float(r["raw_start"]), float(r["raw_end"])) for r in rows]
    else:
        rows = list(csv.DictReader(open(ROOT / "output" / mid / "points.csv")))
        W = [(int(r["n"]), float(r["start_s"]), float(r["end_s"])) for r in rows]
    return [(n, a - pad, b if max_len is None else min(b, a + max_len)) for n, a, b in W]


def cmd_run(mid, kind, pad, thr=THR, max_len=None):
    W = windows(mid, kind, pad, max_len)
    t = time.time()
    ensure(mid, [(a, b) for _, a, b in W])
    print(f"pose done in {time.time() - t:.0f} s")
    P = Pose(mid)
    EV = [serve_events(P, a, b, thr) for _, a, b in W]
    first = [first_serve(ev)[:3] if ev else None for ev in EV]
    idx = [i for i, f in enumerate(first) if f]
    t = time.time()
    lab = np.full((len(W), 3), np.nan)
    lab[idx] = server_colours(mid, [first[i] for i in idx], P)
    print(f"server colours in {time.time() - t:.0f} s")
    ng = new_game_flags(first, lab)
    out = ROOT / "work" / mid / ("serves.csv" if kind == "auto" else f"serves_{kind}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "t0", "t1", "n_serves", "first_t", "first_end", "first_x", "first_side", "new_game",
                    "fault_reserve_t", "server_L", "server_a", "server_b", "serves"])
        for (n, a, b), ev, fe, g, lb in zip(W, EV, first, ng, lab):
            fp = fault_pairs(ev, hits=P.hits, P=P)
            w.writerow([n, f"{a:.2f}", f"{b:.2f}", len(ev), "" if fe is None else f"{fe[0]:.1f}",
                        "" if fe is None else fe[1], "" if fe is None else f"{fe[2]:.2f}",
                        "" if fe is None else {1: "deuce", -1: "ad", 0: ""}[side_of(fe[1], fe[2])], g,
                        f"{fp[-1][1][0]:.1f}" if fp else "",
                        *["" if not np.isfinite(v) else f"{v:.0f}" for v in lb],
                        ";".join(f"{e[0]:.1f}:{e[1]}:{e[2]:+.1f}:{e[3]:.2f}" for e in ev)])
    print("wrote", out)


def draw_sheet(mid, t0, t1, out, step=2):
    """Frames t0..t1 (every `step`-th 10 fps frame) with skeletons, far crop below each."""
    ensure(mid, [(t0, t1)], log=False)
    P = Pose(mid); crop = far_crop(P.cz)
    SK = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
    k0 = int(math.ceil(t0 * FPS)); n = int(math.floor(t1 * FPS)) - k0 + 1
    tiles = []
    for k, f in decode(video_path(mid), k0, n):
        if (k - k0) % step:
            continue
        img = f.copy()
        for i in P.frames(k / FPS, k / FPS):
            if not P.use[i]:
                continue
            kk = P.kp[i]; col = (0, 0, 255) if P.cand[i] and P.armup[i] > THR else ((0, 255, 255) if P.cand[i] else (0, 255, 0))
            for a, b in SK:
                if kk[a, 2] > KPC and kk[b, 2] > KPC:
                    cv2.line(img, (int(kk[a, 0]), int(kk[a, 1])), (int(kk[b, 0]), int(kk[b, 1])), col, 2)
            if np.isfinite(P.armup[i]):
                cv2.putText(img, f"{P.armup[i]:.1f}", (int(P.box[i, 0]), int(P.box[i, 1]) - 4), 0, 0.7, col, 2)
        x0, y0, x1, y1 = crop
        far = cv2.resize(img[y0:y1, x0:x1], (800, int(800 * (y1 - y0) / (x1 - x0))))
        full = cv2.resize(img, (800, 450))
        tile = np.vstack([full, far]); cv2.putText(tile, f"{k / FPS:.1f}", (10, 30), 0, 1, (255, 255, 255), 2)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(out, cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2)), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- evaluation
def side_of(end, x):
    """deuce (+1) / ad (-1) from the server's x: the near server faces away from the camera (deuce = camera
    right, x > 0); the far server faces the camera (deuce = camera left, x < 0)."""
    if x is None or not np.isfinite(x) or abs(x) < 0.3:
        return 0
    return int(np.sign(x)) * (1 if end == "near" else -1)


LOUD_DB, MAX_LOUD = 18.0, 1   # audio: at most this many strikes >= LOUD_DB between a fault and its re-serve
# A/B switch (2026-11-15, 3272 faults kept): allow more loud sounds when the receiver stood still before both serves.
FAULT_LOUD_STILL = int(os.environ.get("FAULT_LOUD_STILL", "6"))   # adopted 2026-11-15 after the 4-match A/B; 0 = old rule
# 3274 (wind, far receivers often not found): a receiver that can't be seen, but a server standing still (<= 0.1) for
# both serves from the same spot, counts like "receivers still" (the user: 22, 32 kept a fault). 0 = off
FAULT_SRV_STILL = float(os.environ.get("FAULT_SRV_STILL", "0.1"))   # adopted 2026-11-22 (A/B: 3274 +2, 3272 +1 good, others unchanged)
FAULT_GAP_SRV = float(os.environ.get("FAULT_GAP_SRV", "10"))
RECV_STRICT, FAULT_GAP_STILL = 0.15, 10.0   # only for re-serves <= 10 s later (true ones 6-8 s; a rally 11.7)


RECV_STILL = 0.35   # receiver movement (body heights) before a serve; true first serves <= 0.39 (3268), 0.30 (3207)


def receiver_move(P, t, end, x):
    """How much the receiver (other end, diagonal from the server) moved in the 2 s before the serve."""
    return P.still_before(t, 1 if end == "near" else -1, -x)


def fault_pairs(ev, lo=3.0, hi=20.0, hits=None, P=None):
    """Pairs (first, second) of serves by the same end from the same side lo..hi s apart = fault/let + re-serve.
    hits = the match's audio strikes (work/<id>/hits.npy: time, dB). When given, a pair only counts if at most
    MAX_LOUD loud strikes fall between the two serves (0.8 s margins): after a fault there is no rally, while a
    rally stroke at the baseline that looks like a serve comes after several loud shots."""
    out = []
    for i in range(len(ev)):
        for j in range(i + 1, len(ev)):
            a, b = ev[i], ev[j]
            if a[1] == b[1] and lo <= b[0] - a[0] <= hi and side_of(a[1], a[2]) == side_of(b[1], b[2]) != 0:
                if P is not None and any(receiver_move(P, *e[:3]) > RECV_STILL for e in (a, b)):
                    continue                       # a receiver on the move = a rally, not a serve (nan passes)
                if hits is not None:
                    m = (hits[:, 0] > a[0] + 0.8) & (hits[:, 0] < b[0] - 0.8) & (hits[:, 1] >= LOUD_DB)
                    lim = MAX_LOUD
                    if FAULT_LOUD_STILL and P is not None and b[0] - a[0] <= FAULT_GAP_STILL:
                        # both receivers stood still before both serves: the loud sounds between were the net cord
                        # and balls hit back to the server, not a rally (3272: 46, 71, 76 had 2-5)
                        rm = [receiver_move(P, *e[:3]) for e in (a, b)]
                        if all(np.isfinite(x) and x <= RECV_STRICT for x in rm):
                            lim = FAULT_LOUD_STILL
                    if (FAULT_SRV_STILL and FAULT_LOUD_STILL and P is not None and lim == MAX_LOUD
                            and b[0] - a[0] <= FAULT_GAP_SRV):
                        rm = [receiver_move(P, *e[:3]) for e in (a, b)]
                        sm = [float(e[5]) for e in (a, b)]
                        if (not all(np.isfinite(x) for x in rm) and all(x <= RECV_STRICT for x in rm if np.isfinite(x))
                                and all(np.isfinite(x) and x <= FAULT_SRV_STILL for x in sm)):
                            lim = FAULT_LOUD_STILL
                    if m.sum() > lim:
                        continue
                out.append((a, b))
    return out


def cmd_eval(mid, thr=THR, lead=1.5, post=6.0):
    gt = [(int(r["clip"]), float(r["raw_start"]), float(r["raw_end"]))
          for r in csv.DictReader(open(ROOT / "results" / mid / "ground_truth_segments.csv"))]
    P = Pose(mid); done, _ = cached(mid)
    hits = np.load(ROOT / "work" / mid / "hits.npy"); hits = hits[hits[:, 1] >= 10, 0]
    rec = []
    for n, a, b in gt:
        if int(math.ceil((a - lead) * FPS)) not in done:
            continue
        ev = serve_events(P, a - lead, b, thr)
        f = first_serve([e for e in ev if e[0] <= a + post])
        aud = None
        if f is not None and len(hits):
            d = hits - f[0]; aud = float(d[np.argmin(np.abs(d))])
        rec.append(dict(n=n, a=a, b=b, ev=ev, f=f, aud=aud, faults=fault_pairs(ev, hits=P.hits, P=P)))
    N = len(rec)
    found = [r for r in rec if r["f"]]
    print(f"{mid}: {N} of the user's clips with pose; serve found in the first {post:g} s: {len(found)} ({len(found) / max(N, 1):.0%})")
    if not found:
        return
    off = np.array([r["f"][0] - r["a"] for r in found])
    aud = np.array([r["aud"] for r in found if r["aud"] is not None])
    print(f"  serve time - clip start: median {np.median(off):.1f} s (10-90 %: {np.percentile(off, 10):.1f} .. {np.percentile(off, 90):.1f})")
    print(f"  nearest audio strike to the pose serve time: median {np.median(aud):+.2f} s, within 0.5 s: {np.mean(np.abs(aud) <= 0.5):.0%}")
    multi = [r for r in rec if len(r["ev"]) > 1]
    fl = [r for r in rec if r["faults"]]
    print(f"  clips with >1 arm-up event: {len(multi)} ({len(multi) / N:.0%}); flagged fault + re-serve (same end, same side, 3-20 s): {len(fl)} ({len(fl) / N:.1%})")
    for r in fl[:12]:
        a2, b2 = r["faults"][0]
        print(f"     clip {r['n']} raw {r['a']:.1f}: {a2[0]:.1f} {a2[1]} x{a2[2]:+.1f} s{a2[3]:.1f} -> {b2[0]:.1f} x{b2[2]:+.1f} s{b2[3]:.1f}")
    ends = [r["f"][1] if r["f"] else None for r in rec]
    sides = [side_of(r["f"][1], r["f"][2]) if r["f"] else 0 for r in rec]
    known = [e for e in ends if e]
    print(f"  server end: near {known.count('near')}, far {known.count('far')}  ({known.count('near') / len(known):.0%} near)")
    iso = sum(1 for i in range(1, N - 1) if ends[i] and ends[i - 1] and ends[i + 1] and ends[i - 1] == ends[i + 1] != ends[i])
    seq = [(i, e) for i, e in enumerate(ends) if e]
    ch = [(seq[k - 1][0], seq[k][0]) for k in range(1, len(seq)) if seq[k][1] != seq[k - 1][1]]
    runs, L = [], 1
    for k in range(1, len(seq)):
        if seq[k][1] == seq[k - 1][1]:
            L += 1
        else:
            runs.append(L); L = 1
    runs.append(L)
    deuce_after = [sides[j] for i, j in ch if sides[j]]
    gaps_ch = [rec[j]["a"] - rec[i]["b"] for i, j in ch if j == i + 1]
    gaps_all = [rec[k]["a"] - rec[k - 1]["b"] for k in range(1, N)]
    print(f"  end changes between consecutive known points: {len(ch)}; isolated one-point flips: {iso}")
    print(f"  run lengths (points with the same server end): {runs}")
    print(f"  first point after an end change served from deuce: {sum(1 for d in deuce_after if d > 0)}/{len(deuce_after)}")
    if gaps_ch:
        print(f"  gap before an end change: median {np.median(gaps_ch):.0f} s (all gaps: median {np.median(gaps_all):.0f} s)")
    sd = [(sides[k - 1], sides[k]) for k in range(1, N) if sides[k] and sides[k - 1]]
    print(f"  deuce/ad from the server's x alternates on {sum(a != b for a, b in sd)}/{len(sd)} consecutive pairs")
    out = ROOT / "results" / mid / "serve_pose_eval.json"
    json.dump({"clips": N, "found": len(found), "median_offset": float(np.median(off)),
               "audio_within_0.5": float(np.mean(np.abs(aud) <= 0.5)), "multi": len(multi), "fault_flags": len(fl),
               "near": known.count("near"), "far": known.count("far"), "end_changes": len(ch), "isolated_flips": iso,
               "runs": runs,
               "per_clip": [{"clip": r["n"], "end": r["f"][1] if r["f"] else "", "t": r["f"][0] if r["f"] else None,
                             "x": r["f"][2] if r["f"] else None, "n_events": len(r["ev"])} for r in rec]},
              open(out, "w"), indent=1)
    print("  ->", out)


def cmd_faults(mid):
    """Auto-cut clips (work/<id>/serves.csv from `run --clips auto`) vs the user's clips. If an auto clip holds a
    fault and its re-serve, the user's clip for that point starts shortly before the re-serve (he cuts faults)."""
    S = list(csv.DictReader(open(ROOT / "work" / mid / "serves.csv")))
    gt = [(int(r["clip"]), float(r["raw_start"]), float(r["raw_end"]))
          for r in csv.DictReader(open(ROOT / "results" / mid / "ground_truth_segments.csv"))]
    flagged = [r for r in S if r["fault_reserve_t"]]
    good = 0
    print(f"{mid}: {len(S)} auto clips, {len(flagged)} flagged fault + re-serve")
    for r in flagged:
        a, b, t2 = float(r["t0"]), float(r["t1"]), float(r["fault_reserve_t"])
        ov = [(min(b, g1) - max(a, g0), n, g0) for n, g0, g1 in gt if min(b, g1) > max(a, g0)]
        if ov:
            _, n, g0 = max(ov)
            ok = t2 - 4.0 <= g0 <= t2
            good += ok
            print(f"  auto {r['n']} raw {a:.1f}: re-serve {t2:.1f}; user clip {n} starts {g0:.1f} ({g0 - t2:+.1f} s) {'OK' if ok else 'no'}")
        else:
            print(f"  auto {r['n']} raw {a:.1f}: re-serve {t2:.1f}; no user clip overlaps")
    # auto clips that start well before the user's clip: fault (or bounce lead-in) candidates; did we flag them?
    early = []
    for r in S:
        a, b = float(r["t0"]), float(r["t1"])
        ov = [(min(b, g1) - max(a, g0), n, g0) for n, g0, g1 in gt if min(b, g1) > max(a, g0)]
        if ov:
            _, n, g0 = max(ov)
            if g0 - a >= 5.0:
                early.append((r["n"], a, g0, r["n_serves"], r["fault_reserve_t"], r["serves"]))
    print(f"  auto clips starting >= 5 s before the user's (incl. the 1.5 s pad): {len(early)}")
    for e in early:
        print("    auto {} raw {:.1f} user {:.1f} serves {} flag {} | {}".format(*e))
    print(f"  flagged clips confirmed by the user's start: {good}/{len(flagged)}")


def yt_labels(mid):
    """Labelled points of a scoreboard upload: [(t0, t1, server_row, sets_done, games_before, changeovers)]."""
    from score_labels import parse, classify
    from yt_points import server_by_game, game_key
    v = json.loads((ROOT / "work" / "yt_index.json").read_text())[mid]
    stem = Path(v["file"]).stem[:60].replace(" ", "_")
    J = json.loads((ROOT / "work" / "youtube" / f"score_{stem}.json").read_text())
    R = [(r, parse(r)) for r in J["readings"]]
    R = [(r, p) for r, p in R if p is not None]
    srv = server_by_game(R)
    out = []
    for k in range(1, len(R)):
        (ra, a), (rb, b) = R[k - 1], R[k]
        kind, w = classify(a, b)
        if kind not in ("point", "game", "set"):
            continue
        s = srv.get(game_key(a))
        t0, t1 = ra["t"], rb["t"]
        if s is None or t1 - t0 > 90 or t1 - t0 < 1.5:
            continue
        done, cur = a[0], a[1]
        if cur == (6, 6):
            continue                                     # tiebreak: ends change inside it, skip
        co = sum((x + y + 1) // 2 for x, y in done) + (cur[0] + cur[1] + 1) // 2
        out.append((t0, t1, s, len(done), cur, co))
    return out


def cmd_yt(mid, thr=THR, win=4.0):
    L = yt_labels(mid)
    ensure(mid, [(t0, min(t1, t0 + win)) for t0, t1, *_ in L])
    P = Pose(mid)
    rows = []
    for t0, t1, s, si, cur, co in L:
        ev = serve_events(P, t0, min(t1, t0 + win), thr)
        fs = first_serve(ev)
        rows.append((t0, s, si, cur, co, fs[1] if fs else None, fs[2] if fs else None))
    seen = [r for r in rows if r[5]]
    print(f"{mid}: {len(rows)} labelled points, serve found {len(seen)} ({len(seen) / max(len(rows), 1):.0%})")
    if not seen:
        return
    # expected end = base XOR server_row XOR (changeovers % 2); one unknown base per video, fitted by majority
    z = [(r[5] == "near") ^ bool(r[1]) ^ bool(r[4] % 2) for r in seen]
    base = np.mean(z) > 0.5
    agree = [zz == base for zz in z]
    print(f"  server end agrees with the scoreboard's serving team + changeovers: {np.mean(agree):.1%} of {len(z)}")
    games = {}
    for r in seen:
        games.setdefault((r[2], r[3]), []).append(r[5])
    mixed = sum(1 for g in games.values() if len(set(g)) > 1)
    print(f"  games with a mixed server end: {mixed}/{len(games)}")
    # first point of a new game: predicted (new_game_flags) vs the scoreboard, on adjacent labelled points
    ev_t = []
    for t0, t1, *_ in L:
        ev = serve_events(P, t0, min(t1, t0 + win), thr)
        ev_t.append(first_serve(ev)[:3] if ev else None)
    idx = [i for i, f in enumerate(ev_t) if f]
    lab = np.full((len(L), 3), np.nan)
    lab[idx] = server_colours(mid, [ev_t[i] for i in idx], P)
    ng = new_game_flags(ev_t, lab)
    tp = fp = fn = tn = unk = 0
    for k in range(1, len(L)):
        if abs(L[k][0] - L[k - 1][1]) > 0.6:
            continue                                      # not adjacent (a point is missing between them)
        truth = (L[k][3], L[k][4]) != (L[k - 1][3], L[k - 1][4])
        if ng[k] == "":
            unk += 1
        elif ng[k] == 1:
            tp += truth; fp += not truth
        else:
            fn += truth; tn += not truth
    print(f"  new game (adjacent points): true pos {tp}, false pos {fp}, missed {fn}, true neg {tn}, unknown {unk}")
    json.dump({"points": len(rows), "found": len(seen), "agree": float(np.mean(agree)), "n_agree": len(z),
               "games": len(games), "mixed_games": mixed, "newgame": [tp, fp, fn, tn, unk]},
              open(cache_dir(mid) / "yt_eval.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("args", nargs="*")
    ap.add_argument("--clips", default="gt"); ap.add_argument("--pad", type=float, default=1.5)
    ap.add_argument("--thr", type=float, default=THR)
    ap.add_argument("--max-len", type=float, default=None, help="only the first N s of each window")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.args[0], a.clips, a.pad, a.thr, a.max_len)
    elif a.cmd == "refar":
        refar(a.args[0])
    elif a.cmd == "faults":
        cmd_faults(a.args[0])
    elif a.cmd == "eval":
        cmd_eval(a.args[0], a.thr)
    elif a.cmd == "yt":
        cmd_yt(a.args[0], a.thr)
    elif a.cmd == "sheet":
        draw_sheet(a.args[0], float(a.args[1]), float(a.args[2]), a.args[3])
    elif a.cmd == "events":
        mid, t0, t1 = a.args[0], float(a.args[1]), float(a.args[2])
        ensure(mid, [(t0, t1)])
        for e in serve_events(Pose(mid), t0, t1, a.thr):
            print(e)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
