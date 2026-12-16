"""Full-resolution player tracking for the visual "point is over" detector (2026-11-24, history "full-res players").

    python track_full.py all MATCH               run + tracks (the app's cut job does this before rally_reader.py;
                                                 off with BWEH_VIS_END=0 / --no-vis-end, then the reader reads whole clips)
    python track_full.py run MATCH [--limit N]   pose at 15 fps on the 1080p60 video over every clip window
                                                 -> work/<id>/track15/seg_*.npz (raw detections, both passes)
    python track_full.py tracks MATCH            own-court mask + 4 tracks per window -> work/<id>/players15.pkl
    python track_full.py quality MATCH           detection rate per player (near / far) inside the user's points
    python track_full.py sheet MATCH T0 T1 out.jpg   frames with the court mask, detections and track slots (check)
    MATCH may be "<id>B" (camera B, work/<id>B/, its own court fit); its times are mapped to the main clock by
    work/<id>/camB.json and its court flipped (camera B films from the other end) when tracks are fused.

Why: the first visual end detector (vis_end.py) read YOLOv8m boxes on the 640x360 proxy at 7.5 fps: far players
were 15-20 px, walking and rally footwork looked alike, neighbour-court players leaked in.
Here: YOLO11x-pose (work/models/yolo11x-pose.pt, the largest ultralytics pose model) on the full 1080p frame at
15 fps, two passes per frame like serve_pose.py:
  near = the whole frame at imgsz 1280 (near players are 100-400 px tall);
  far  = a crop of the FAR HALF of our court (+ margin), upscaled up to 3x (far players 40-90 px -> 120-270 px).
Own-court mask: feet (ankles, else box bottom) in court metres of that stretch's court fit, |x| <= HW + MX and
|y| <= HL + MY (MX = 2.0 m: the neighbour courts' doubles sidelines are >= 3.7 m out on all five matches, checked
on frames; MY = 6 m of back run-off). Far-side detections come from the far pass, near-side ones from the near pass.
Tracking (per window = one point plus its tail): Hungarian matching in court metres (gate 1.2 m + 9 m/s x dt),
tracks end after 1 s unseen; then per half of the net the fragments are chained into 2 player slots (no overlap in
time, nearest hand-over), longest first. Identity per point only (side of the net = team, as player_ids.py).
Per detection we keep pose cues computed in its own camera: knee angle, stance width, wrist height, torso lean
(bending for a ball), facing the net or not (shoulder order + nose seen), box height.
"""
import argparse
import csv
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import court as courtmod  # noqa: E402
import gpu  # noqa: E402

WEIGHTS = ROOT / "work" / "models" / "yolo11x-pose.pt"
FPS = 15.0
FW, FH = 1920, 1080
BATCH = gpu.batch(6)
HW, HL = courtmod.HW, courtmod.HL
MX, MY = float(os.environ.get("TRACK_MX", "2.0")), 6.0
NCOL = 58          # k, pass, conf, x1, y1, x2, y2, 17 x (x, y, c)
KPC = 0.3
PRE, POST = 1.5, 11.0     # window around each clip: vis_end reads [s - 1.5, e + 6 + 4 + 0.5]

_model = None


def wdir(mid):
    return ROOT / "work" / mid


def cache_dir(mid):
    d = wdir(mid) / "track15"
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_b(mid):
    """camera B of a match = "<id>B" next to work/<id>/camB.json (any other id ending in B is a match of its own)"""
    return mid.endswith("B") and (wdir(mid[:-1]) / "camB.json").exists()


def main_id(mid):
    """the main camera's match id (camera B "<id>B" -> "<id>"); not mid[:4]: app ids can be any length"""
    return mid[:-1] if is_b(mid) else mid


def camb(mid):
    """(a, b): main time = a + (1 + b) * camera-B time."""
    j = json.loads((wdir(main_id(mid)) / "camB.json").read_text())
    return float(j["a"]), float(j["b"])


def to_main(mid, t):
    if not is_b(mid):
        return t
    a, b = camb(mid)
    return a + (1 + b) * np.asarray(t, float)


def to_own(mid, t):
    if not is_b(mid):
        return t
    a, b = camb(mid)
    return (np.asarray(t, float) - a) / (1 + b)


def clip_lists(mid):
    m = main_id(mid)
    out = []
    for f in (ROOT / "output" / m / "points_cfy2.csv", wdir(m) / "winner_labels.csv", ROOT / "output" / m / "points.csv"):
        if f.exists():
            out += [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(f))]
    return out


def windows(mid, clips=None):
    """Union of [s - PRE, e + POST] over the clips (main clock), in this camera's own clock."""
    W = sorted((s - PRE, e + POST) for s, e in (clips if clips is not None else clip_lists(mid)))
    U = []
    for a, b in W:
        if U and a <= U[-1][1] + 0.5:
            U[-1][1] = max(U[-1][1], b)
        else:
            U.append([a, b])
    return [(float(to_own(mid, a)), float(to_own(mid, b))) for a, b in U]


def video(mid):
    return wdir(mid) / f"match_{mid}.mp4"


# ---------------------------------------------------------------- detection
def far_crop(cz):
    """Far half of our court + margin, in 1080p px."""
    P = cz.to_img([[-HW - MX, HL + 4], [HW + MX, HL + 4], [-HW - MX, 0], [HW + MX, 0]])
    x0 = int(max(0, P[:, 0].min() - 60)); x1 = int(min(FW, P[:, 0].max() + 60))
    y0 = int(max(0, P[:2, 1].min() - 170)); y1 = int(min(FH, P[2:, 1].max() + 60))
    ups = min(3.0, 3200.0 / max(1, x1 - x0))
    return (x0, y0, x1, y1), ups


def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        from ultralytics.utils import LOGGER
        LOGGER.setLevel(40)
        _model = gpu.yolo_model(WEIGHTS)
    return _model


def decode(path, t0, n):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "fatal", *gpu.hw(), "-ss", f"{t0:.3f}", "-i", str(path),
           "-t", f"{n / FPS + 0.05:.3f}", "-vf", f"fps={FPS:g},scale={FW}:{FH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    sz = FW * FH * 3
    try:
        for i in range(n):
            buf = p.stdout.read(sz)
            if len(buf) < sz:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(FH, FW, 3)
    finally:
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


def detect(path, k0, n, crop, ups):
    m = get_model(); x0, y0, x1, y1 = crop
    fsz = int(math.ceil((x1 - x0) * ups / 32) * 32)
    rows, done, buf = [], [], []

    def flush():
        r1 = m.predict([f for _, f in buf], imgsz=1280, conf=0.2, verbose=False, **gpu.yolo())
        crops = [cv2.resize(f[y0:y1, x0:x1], None, fx=ups, fy=ups, interpolation=cv2.INTER_CUBIC) for _, f in buf]
        r2 = m.predict(crops, imgsz=fsz, conf=0.15, verbose=False, **gpu.yolo())
        for (k, _), a, b in zip(buf, r1, r2):
            rows.extend(_rows(a, k, 0, 1.0, 0, 0)); rows.extend(_rows(b, k, 1, ups, x0, y0)); done.append(k)
        buf.clear()

    import queue
    import threading
    q = queue.Queue(maxsize=3 * BATCH)

    def reader():
        for i, f in decode(path, k0 / FPS, n):
            q.put((k0 + i, f))
        q.put(None)
    th = threading.Thread(target=reader, daemon=True); th.start()
    while True:
        it = q.get()
        if it is None:
            break
        buf.append(it)
        if len(buf) == BATCH:
            flush()
    if buf:
        flush()
    th.join()
    return np.array(rows, np.float32).reshape(-1, NCOL), done


def cached(mid):
    done, rows = set(), []
    for p in sorted(cache_dir(mid).glob("seg_*.npz")):
        z = np.load(p)
        done.update(z["done"].tolist()); rows.append(z["rows"])
    return done, (np.concatenate(rows) if rows else np.zeros((0, NCOL), np.float32))


def cmd_run(mid, limit=None):
    done, _ = cached(mid)
    W = windows(mid)
    if limit:
        W = W[:limit]
    path = video(mid)
    tot = sum(int((b - a) * FPS) for a, b in W); n_done = 0; t_start = time.time()
    for a, b in W:
        ka, kb = int(math.ceil(max(0.0, a) * FPS)), int(math.floor(b * FPS))
        if kb <= ka:
            continue
        if all(k in done for k in range(ka, kb + 1)):
            n_done += kb - ka + 1; continue
        # split at camera-move boundaries is not needed: the far crop comes from the court at the window's middle
        crop, ups = far_crop(courtmod.load(mid, (a + b) / 2))
        rows, dn = detect(path, ka, kb - ka + 1, crop, ups)
        np.savez_compressed(cache_dir(mid) / f"seg_{ka}_{kb}.npz", rows=rows, done=np.array(dn, np.int64))
        n_done += kb - ka + 1
        el = time.time() - t_start
        print(f"  track15 {mid}: {n_done}/{tot} frames, {n_done / el:.1f} f/s, {el / 60:.0f} min", flush=True)
    (cache_dir(mid) / "run_time.json").write_text(json.dumps({"frames": tot, "seconds": time.time() - t_start}))


# ---------------------------------------------------------------- per-detection geometry + pose cues
def _ang(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    return np.degrees(np.arccos(np.clip((v1 * v2).sum(-1) / np.maximum(n, 1e-6), -1, 1)))


def detections(mid):
    """All usable detections of a camera in MAIN court metres + main clock:
    array columns t, x, y, conf, h(px), knee, stance, wrist, lean, facing, nose, + raw index."""
    _, R = cached(mid)
    if not len(R):
        return np.zeros((0, 12))
    k = R[:, 0]; pas = R[:, 1]; conf = R[:, 2]; box = R[:, 3:7]; kp = R[:, 7:].reshape(-1, 17, 3)
    vis = kp[:, :, 2] > KPC
    fx = (box[:, 0] + box[:, 2]) / 2; fy = box[:, 3].copy()
    an = vis[:, 15] & vis[:, 16]
    fx[an] = (kp[an, 15, 0] + kp[an, 16, 0]) / 2; fy[an] = np.maximum(kp[an, 15, 1], kp[an, 16, 1])
    t = k / FPS
    feet = np.zeros((len(R), 2)); net = np.zeros(len(R))
    segs = courtmod.segments(mid)
    if segs:
        for a, b, cz in segs:
            m = (t >= a) & (t < b)
            if m.any():
                cz = cz or courtmod.load(mid, (a + b) / 2)
                feet[m] = cz.to_court(np.c_[fx[m], fy[m]]); net[m] = cz.net_y(fx[m])
        rest = ~np.isfinite(net) | (net == 0)
    else:
        rest = np.ones(len(R), bool)
    if rest.any():
        cz = courtmod.load(mid)
        feet[rest] = cz.to_court(np.c_[fx[rest], fy[rest]]); net[rest] = cz.net_y(fx[rest])
    # far-crop pass: anywhere inside its crop except boxes cut by the crop's bottom edge (near players); the near pass
    # everywhere; duplicates are merged by the 0.6 m NMS in track_window (a near player standing at the net is too
    # small for the near pass but sits inside the far crop)
    cy1 = np.zeros(len(R))
    for tt in np.unique(np.round(t / 30.0)):
        m = np.round(t / 30.0) == tt
        cy1[m] = far_crop(courtmod.load(mid, tt * 30.0))[0][3]
    use = ((pas == 1) & (box[:, 3] < cy1 - 8)) | (pas == 0)
    mask = (np.abs(feet[:, 0]) <= HW + MX) & (np.abs(feet[:, 1]) <= HL + MY)
    keep = use & mask
    kp, vis, box, conf, feet, t = kp[keep], vis[keep], box[keep], conf[keep], feet[keep], t[keep]
    h = box[:, 3] - box[:, 1]
    P = kp[:, :, :2]
    nanv = lambda ok, v: np.where(ok, v, np.nan)  # noqa: E731
    kl = nanv(vis[:, 11] & vis[:, 13] & vis[:, 15], _ang(P[:, 11], P[:, 13], P[:, 15]))
    kr = nanv(vis[:, 12] & vis[:, 14] & vis[:, 16], _ang(P[:, 12], P[:, 14], P[:, 16]))
    knee = np.nanmin(np.c_[kl, kr], 1) if len(kl) else np.zeros(0)
    sh = nanv((vis[:, 5] & vis[:, 6])[:, None], (P[:, 5] + P[:, 6]) / 2)
    hp = nanv((vis[:, 11] & vis[:, 12])[:, None], (P[:, 11] + P[:, 12]) / 2)
    torso = np.linalg.norm(sh - hp, axis=1)
    torso = np.where(torso > 3, torso, np.nan)
    stance = nanv(vis[:, 15] & vis[:, 16], np.abs(P[:, 15, 0] - P[:, 16, 0])) / torso
    wr = np.where(vis[:, [9, 10]], P[:, [9, 10], 1], np.inf).max(1)      # lower wrist
    wrist = np.where(np.isfinite(wr), (hp[:, 1] - wr) / torso, np.nan)    # > 0: wrists above the hips
    lean = np.degrees(np.arctan2(np.abs(sh[:, 0] - hp[:, 0]), np.maximum(hp[:, 1] - sh[:, 1], 1e-3)))
    # facing the net: near player (y < 0, back to the camera) -> left shoulder left of the right one in the image
    side = np.where(feet[:, 1] > 0, 1.0, -1.0)
    if is_b(mid):
        side = -side                   # camera B: its near half is the main camera's far half
    shw = nanv(vis[:, 5] & vis[:, 6], (P[:, 5, 0] - P[:, 6, 0])) / torso
    facing = side * shw                # > 0: facing the net
    nose = side * np.where(vis[:, 0], 1.0, -1.0)
    D = np.c_[to_main(mid, t), feet, conf, h, knee, stance, wrist, lean, facing, nose, np.nonzero(keep)[0]]
    if is_b(mid):
        D[:, 1:3] *= -1.0              # camera B's court coordinates -> the main camera's
    return D


# ---------------------------------------------------------------- tracking
def track_window(D, t0, t1):
    """D rows inside one window -> 4 slot arrays (rows of D), slots 0-1 near half, 2-3 far half.
    Per half of the net: at most 2 people per frame (the most confident after a 0.6 m NMS), matched to the half's 2
    slots by Hungarian on distance to each slot's last position (gate 1.5 m + 9 m/s x dt; a slot unseen > 2 s takes
    anyone). Identity holds within the window (= the point); partners crossing may swap slots (both are the same team)."""
    W = D[(D[:, 0] >= t0) & (D[:, 0] <= t1)]
    out = [[] for _ in range(4)]
    last = [None] * 4                      # (t, xy)
    for t in np.unique(W[:, 0]):
        idx = np.nonzero(W[:, 0] == t)[0]
        idx = idx[np.argsort(-W[idx, 3])]
        sel = []
        for i in idx:
            if all(np.hypot(*(W[i, 1:3] - W[j, 1:3])) > 0.6 for j in sel):
                sel.append(i)
        for half in (0, 1):
            dets = [i for i in sel if (W[i, 2] > 0) == bool(half)][:3]
            if not dets:
                continue
            sl = [2 * half, 2 * half + 1]
            C = np.full((2, len(dets)), 1e6)
            for p, s_ in enumerate(sl):
                for q, i in enumerate(dets):
                    if last[s_] is None or t - last[s_][0] > 2.0:
                        C[p, q] = 20.0 + q            # free slot: take the most confident first
                    else:
                        d = np.hypot(*(W[i, 1:3] - last[s_][1]))
                        if d < 1.5 + 9.0 * (t - last[s_][0]):
                            C[p, q] = d
            rr, cc = linear_sum_assignment(C)
            for p, q in zip(rr, cc):
                if C[p, q] < 1e5:
                    s_ = sl[p]; out[s_].append(dets[q]); last[s_] = (t, W[dets[q], 1:3])
    return [W[o] if o else np.zeros((0, W.shape[1])) for o in out]


def cmd_tracks(mid):
    D = detections(mid)
    if mid[:4] == "3274" and os.environ.get("TRACK_CAMB", "1") == "1" and not is_b(mid) and (wdir("3274B") / "track15").exists():
        pass   # fusion is done in features (track_full.fused), the single-camera tracks stay pure
    res = []
    for a, b in windows(mid):
        ta, tb = float(to_main(mid, a)), float(to_main(mid, b))
        res.append(dict(t0=ta, t1=tb, slots=track_window(D, ta, tb)))
    (wdir(mid) / "players15.pkl").write_bytes(pickle.dumps(res))
    print(mid, len(res), "windows tracked", flush=True)


def fused(mid):
    """3274 with camera B: per window the near slots from camera A, the far slots from camera B's near half where
    camera B saw them (B tracks its own near players at 100-400 px), else camera A's far slots."""
    A = pickle.loads((wdir(mid) / "players15.pkl").read_bytes())
    fb = wdir(mid + "B") / "players15.pkl"
    if not fb.exists():
        return A
    B = pickle.loads(fb.read_bytes())
    out = []
    for w in A:
        bw = [x for x in B if x["t1"] > w["t0"] and x["t0"] < w["t1"]]
        slots = list(w["slots"])
        for s in (2, 3):
            cand = [x["slots"][s][(x["slots"][s][:, 0] >= w["t0"]) & (x["slots"][s][:, 0] <= w["t1"])] for x in bw]
            cand = [c for c in cand if len(c)]
            if cand:
                c = max(cand, key=len)
                if len(c) >= 0.8 * len(slots[s]):
                    slots[s] = c
        out.append(dict(t0=w["t0"], t1=w["t1"], slots=slots))
    return out


_TR = {}


def load_tracks(mid, camb=False):
    key = (mid, camb)
    if key not in _TR:
        T = fused(mid) if camb else pickle.loads((wdir(mid) / "players15.pkl").read_bytes())
        _TR[key] = (np.array([w["t0"] for w in T]), T)
    return _TR[key]


def slots_in(mid, t0, t1, camb=False):
    """4 arrays (rows of detections() in [t0, t1]) from the window(s) covering [t0, t1]."""
    st, T = load_tracks(mid, camb)
    best = None
    for w in T:
        ov = min(w["t1"], t1) - max(w["t0"], t0)
        if ov > 0 and (best is None or ov > best[0]):
            best = (ov, w)
    if best is None:
        return [np.zeros((0, 12))] * 4
    return [s[(s[:, 0] >= t0) & (s[:, 0] <= t1)] for s in best[1]["slots"]]


# ---------------------------------------------------------------- checks
def cmd_quality(mid, camb=False):
    import ab_cut
    gt = ab_cut.gt_of(mid[:4])
    near, far, all4 = [], [], []
    for s, e in gt:
        S = slots_in(mid[:4], s, e, camb)
        n = max(1, int((e - s) * FPS))
        r = [min(1.0, len(np.unique(x[:, 0])) / n) for x in S]
        near += r[:2]; far += r[2:]
        k = [set(np.round(x[:, 0] * FPS).astype(int)) for x in S]
        all4.append(len(set.intersection(*k)) / n if all(k) else 0.0)
    print(f"{mid}{' +B' if camb else ''}: {len(gt)} points; detection rate per player near {np.mean(near):.1%} "
          f"(p10 {np.percentile(near, 10):.0%}), far {np.mean(far):.1%} (p10 {np.percentile(far, 10):.0%}), "
          f"all 4 in a frame {np.mean(all4):.1%}", flush=True)
    return np.mean(near), np.mean(far)


def cmd_sheet(mid, t0, t1, out, n=6):
    _, R = cached(mid)
    D = detections(mid)
    ts = np.linspace(t0, t1, n)
    tiles = []
    for t in ts:
        k = int(round(float(to_own(mid, t)) * FPS))
        f = next(decode(video(mid), k / FPS, 1))[1].copy()
        cz = courtmod.load(mid, k / FPS)
        poly = cz.to_img([[-HW - MX, -HL], [HW + MX, -HL], [HW + MX, HL + MY], [-HW - MX, HL + MY]])
        cv2.polylines(f, [poly.astype(np.int32)], True, (0, 255, 255), 2)
        crop, _ = far_crop(cz)
        cv2.rectangle(f, crop[:2], crop[2:], (255, 0, 255), 1)
        for r in R[R[:, 0] == k]:
            b = r[3:7].astype(int)
            cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (90, 90, 90), 1)
        S = slots_in(mid[:4], t - 0.05, t + 0.05)
        for si, s in enumerate(S):
            for row in s:
                if abs(row[0] - t) < 0.04 and not is_b(mid):
                    rr = R[int(row[11])]; b = rr[3:7].astype(int)
                    col = [(0, 0, 255), (0, 160, 255), (255, 0, 0), (255, 200, 0)][si]
                    cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), col, 2)
                    kp = rr[7:].reshape(17, 3)
                    for x, y, c in kp:
                        if c > KPC:
                            cv2.circle(f, (int(x), int(y)), 2, col, -1)
                    cv2.putText(f, f"{si} f{row[9]:+.1f} k{row[5]:.0f}", (b[0], b[1] - 4), 0, 0.5, col, 1)
        cv2.putText(f, f"{mid} {t:.1f}", (20, 40), 0, 1.2, (255, 255, 255), 2)
        tiles.append(cv2.resize(f, (960, 540)))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(out, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("mid"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--limit", type=int); ap.add_argument("--camb", action="store_true")
    ap.add_argument("--no-vis-end", action="store_true")
    a = ap.parse_args()
    if a.cmd == "all":                  # the app's cut job (before rally_reader): pose + tracks; off: BWEH_VIS_END=0
        if os.environ.get("BWEH_VIS_END") == "0" or "--no-vis-end" in sys.argv:
            print("full-res player tracking off (BWEH_VIS_END=0)")
            return
        cmd_run(a.mid); cmd_tracks(a.mid)
    elif a.cmd == "run":
        cmd_run(a.mid, a.limit)
    elif a.cmd == "tracks":
        cmd_tracks(a.mid)
    elif a.cmd == "quality":
        cmd_quality(a.mid, a.camb)
    elif a.cmd == "sheet":
        cmd_sheet(a.mid, float(a.rest[0]), float(a.rest[1]), a.rest[2])


if __name__ == "__main__":
    main()
