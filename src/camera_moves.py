"""Camera bumped or knocked over during a match: find when the view moved, and fit the court again per stretch.

    python camera_moves.py MATCH [--video PATH] [--step 2]   -> work/<id>/camera_moves.json (+ court_segments.json)

1. One small frame (640x360 proxy, or the given video scaled down) every --step seconds. Each is matched to the
   first frame of the current stretch with ORB features + RANSAC (the background - fences, lights, court lines -
   dominates; players move and are outvoted). The view moved when the image corners shift by > MOVE_PX for two
   samples in a row, or when too few features match (camera fallen over / pointing elsewhere): a new stretch starts.
2. Stretches of at least MIN_STRETCH s get their own court fit (court.detect_range); shorter ones (the camera on the
   ground, someone picking it up) are marked "no court".
3. Only when the view moved: work/<id>/court_segments.json = [{"from", "to", "court": {...} | null}], which
   court.load(mid, t) then uses. With no move nothing is written, so matches with a steady camera stay exactly as
   they were.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 360
MOVE_PX = 8.0          # corner shift in the 640x360 frame (= 24 px at 1080p) that counts as a moved camera
MIN_MATCH = 25         # RANSAC inliers below this: the view is not the same place at all
MIN_STRETCH = 20.0     # seconds; shorter stretches get no court fit


def frames(video, step):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf",
           f"fps=1/{step},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    k = 0
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H:
            break
        yield k * step, np.frombuffer(b, np.uint8).reshape(H, W)
        k += 1


def shift(orb, bf, ref, img):
    """(corner shift px, inliers) of img against ref; (inf, n) when they don't match."""
    k1, d1 = ref
    k2, d2 = orb.detectAndCompute(img, None)
    if d1 is None or d2 is None or len(k2) < 10:
        return float("inf"), 0
    m = bf.match(d1, d2)
    if len(m) < 10:
        return float("inf"), len(m)
    a = np.float32([k1[x.queryIdx].pt for x in m])
    b = np.float32([k2[x.trainIdx].pt for x in m])
    Hm, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    n = int(inl.sum()) if inl is not None else 0
    if Hm is None or n < MIN_MATCH:
        return float("inf"), n
    c = np.float32([[0, 0], [W, 0], [W, H], [0, H]]).reshape(-1, 1, 2)
    d = np.linalg.norm(cv2.perspectiveTransform(c, Hm) - c, axis=2)
    return float(np.median(d)), n


LINES_SAME = 0.85      # share of the old view's line edges still within 2 px: steady 93-100 %, real moves 53-86 % (3268 set-up)


def line_overlap(before, after):
    """Share of the static edges (court lines, fences: the median of a few frames removes the players) of `before`
    that are still within 2 px in `after`. A real move shifts every line; players walking by don't."""
    a = cv2.Canny(np.median(np.stack(before), 0).astype(np.uint8), 60, 150)
    b = cv2.Canny(np.median(np.stack(after), 0).astype(np.uint8), 60, 150)
    if a.sum() == 0:
        return 1.0
    near = cv2.dilate(b, np.ones((5, 5), np.uint8)) > 0
    return float((near & (a > 0)).sum()) / float((a > 0).sum())


def find_moves(video, step=2.0, log=print):
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    stretches, ref, start, pending, last_t, recent = [], None, 0.0, None, 0.0, []
    for t, img in frames(video, step):
        last_t = t
        if ref is None:
            ref, start, recent = orb.detectAndCompute(img, None), t, [img]
            continue
        d, n = shift(orb, bf, ref, img)
        if d > MOVE_PX:
            if pending is None:
                pending = (t, img)
                continue
            # suspected for two samples in a row: confirm with the court lines (players can fool the features)
            ov = line_overlap(recent[-5:], [pending[1], img])
            if ov >= LINES_SAME:
                pending = None
                recent = (recent + [img])[-5:]
                continue
            stretches.append((start, pending[0]))
            log(f"  view moved at {pending[0]:.0f} s (shift {d:.0f} px, {n} matches, lines still in place {ov:.0%})")
            ref, start, pending, recent = orb.detectAndCompute(img, None), t, None, [pending[1], img]
        else:
            pending = None
            recent = (recent + [img])[-5:]
    stretches.append((start, last_t + step))
    return stretches


def run(mid, video=None, step=2.0, log=print):
    import court as courtmod
    proxy = ROOT / "work" / mid / "raw_proxy.mp4"
    full = ROOT / "work" / mid / f"match_{mid}.mp4"
    src = Path(video) if video else (proxy if proxy.exists() else full)
    st = find_moves(src, step, log)
    out = {"video": str(src), "step": step, "stretches": [[round(a, 1), round(b, 1)] for a, b in st]}
    done = ROOT / "work" / mid / "camera_moves.json"       # autocut skips this step once it's there: written last (2026-12-29)
    segf = ROOT / "work" / mid / "court_segments.json"
    if len(st) <= 1:
        log(f"{mid}: camera steady (no moves)")
        if segf.exists():
            segf.unlink()
        done.write_text(json.dumps(out, indent=1))
        return out
    segs = []
    longest = max(st, key=lambda x: x[1] - x[0])
    cj = ROOT / "work" / mid / "court.json"
    main_img = None
    for a, b in st:
        c = None
        if (a, b) == longest and cj.exists():
            c = json.loads(cj.read_text())          # the existing fit (already checked on this match): unchanged
        elif b - a >= MIN_STRETCH and full.exists():
            try:
                c, img = courtmod.detect_range(full, a + 1.0, b - 1.0)
                if (a, b) == longest:
                    main_img = img
            except Exception as ex:  # noqa: BLE001
                log(f"  court fit failed for {a:.0f}-{b:.0f} s: {ex}")
        segs.append({"from": a, "to": b, "court": c})
    flat = []                       # a small shift inside a stretch (court.detect_verified): one entry per part
    for x in segs:
        sub = (x["court"] or {}).get("segments")
        if sub:
            sub = [dict(y) for y in sub]
            sub[0]["from"], sub[-1]["to"] = x["from"], x["to"]
            flat += sub
        else:
            flat.append(x)
    segs = flat
    segf.write_text(json.dumps(segs, indent=1))
    main = next((x["court"] for x in segs if x["from"] <= longest[0] + (longest[1] - longest[0]) / 2 <= x["to"]
                 and x["court"]), None)
    if main is not None and not cj.exists():
        cj.write_text(json.dumps(main, indent=1))       # the main view's fit (a whole-match median would blur)
        if main_img is not None:
            courtmod.save_check(mid, main, main_img)
    done.write_text(json.dumps(out, indent=1))
    log(f"{mid}: {len(st)} stretches, court fitted on {sum(s['court'] is not None for s in segs)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--video"); ap.add_argument("--step", type=float, default=2.0)
    a = ap.parse_args()
    run(a.mid, a.video, a.step)
