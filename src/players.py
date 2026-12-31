"""Who is playing: singles or doubles, and one group of crops per player for naming (DESIGN.md "Players").

    python players.py MATCH [--video PATH] [--start S] [--window 900] [--no-scan]
        -> output/<id>/players.json, output/<id>/players/p<k>_<j>.jpg, output/<id>/players_sheet.jpg
    python players.py synth          # robustness check on simulated 2- and 4-player position data

Inputs: work/<id>/people.npy (YOLO boxes on the 640x360 @ 15 fps proxy, people.py), work/<id>/court.json (court.py),
the full-res video (work/<id>/match_<id>.mp4, or --video), and the point list (output/<id>/points.csv from autocut,
else the user's ground truth for a labelled match, else "the whole video is play").

1. Format. During the points of the first ~10 min after the match start, count people standing on OUR court
   (court metres via the homography, so the neighbouring court and the bench drop out) on each half of the net.
   Doubles = 2 per half most of the time; singles = 1. Score = share of point frames with >= 2 people on a half.
2. Players. Positions are linked into short tracklets (7.5 fps; a tracklet stops when two boxes overlap, so it
   cannot jump between people). Every 8th proxy frame the full-res box is cropped and described by HSV colour
   histograms of torso and legs. Tracklets are merged by colour (average linkage) into N = 2 or 4 players, never
   merging two tracklets seen at the same moment. Teams = the pairing whose members are most often on the same
   side of the net during points.
3. Later in the match (unless --no-scan): two frames per later point are compared with the player colours; the
   colour model follows the light (dusk -> floodlights) with confident matches. Reported: a timeline of which
   pairing is on court (partners changing between sets is flagged), how often the near pair fits it (an identity
   check), and a flag when people that match nobody keep appearing (a new player).
The decoded crops are cached in work/<id>/players_cache.pkl (the decode is the slow part, ~3-5 min a match).
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import court as courtmod
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)

ROOT = Path(__file__).resolve().parents[1]
FPS = 15.0                 # proxy fps; people.npy frame index is a proxy frame
STEP = 8                   # appearance sample every 8 proxy frames (0.53 s) = every 4th YOLO frame
FW, FH = 1920, 1080
HW, HL = 10.97 / 2, 23.77 / 2
ON_X, ON_BACK = HW + 2.0, 6.0   # "on our court": within 2 m outside the doubles sidelines, 6 m behind the baselines
CONF = 0.3
FORMAT_WINDOW = 600.0      # s of match used for singles/doubles
DOUBLES_T = 0.35           # share of point frames with >= 2 people on a half; doubles 0.70-0.98, singles <= 0.02


# ---------------------------------------------------------------- inputs
def load_points(mid):
    p = ROOT / "output" / mid / "points.csv"
    if p.exists():
        return [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(p))], "points.csv"
    g = ROOT / "results" / mid / "ground_truth_segments.csv"
    if g.exists():
        return [(float(r["raw_start"]), float(r["raw_end"])) for r in csv.DictReader(open(g))], "ground truth"
    return None, "none (whole video treated as play)"


def find_video(mid):
    v = ROOT / "work" / mid / f"match_{mid}.mp4"
    if v.exists():
        return v
    idx = ROOT / "work" / "yt_index.json"
    if idx.exists():
        d = json.loads(idx.read_text())
        if mid in d:
            return Path(d[mid]["file"])
    raise SystemExit(f"no video for {mid}: pass --video")


def load_people(mid, crt):
    P = np.load(ROOT / "work" / mid / "people.npy")
    P = P[P[:, 5] > CONF]
    feet = np.c_[(P[:, 1] + P[:, 3]) / 2, P[:, 4]] * 3          # proxy -> 1080p-equivalent px
    m = crt.to_court(feet)
    # the camera can move mid-match (3274: bumped at ~1:50, players then mapped onto the old court = wrong half /
    # "off court"): each stretch of camera_moves.py's court_segments.json uses its own court fit
    segs = courtmod.segments(mid)
    if segs:
        t = P[:, 0] / FPS
        for a, b, _ in segs:
            sel = (t >= a) & (t < b)
            if sel.any():
                m[sel] = courtmod.load(mid, (a + b) / 2).to_court(feet[sel])
    on =(np.abs(m[:, 0]) < ON_X) & (np.abs(m[:, 1]) < HL + ON_BACK)
    return {"f": P[:, 0].astype(int), "box": P[:, 1:5], "conf": P[:, 5], "xy": m, "on": on}


def in_points(t, pts, pad0=1.5, pad1=1.0):
    if pts is None:
        return np.ones(len(t), bool)
    s = np.array([a for a, b in pts]); e = np.array([b for a, b in pts])
    k = np.searchsorted(s, t) - 1
    ok = k >= 0
    kk = np.clip(k, 0, len(s) - 1)
    return ok & (t >= s[kk] + pad0) & (t <= e[kk] - pad1)


# ---------------------------------------------------------------- 1. singles or doubles
def format_score(pp, pts, t0, window=FORMAT_WINDOW):
    t = pp["f"] / FPS
    sel = pp["on"] & (t >= t0) & (t < t0 + window) & in_points(t, pts)
    frames = np.unique(pp["f"][(t >= t0) & (t < t0 + window) & in_points(t, pts)])
    if len(frames) < 50:
        return None
    f = pp["f"][sel]; far = pp["xy"][sel, 1] > 0
    idx = np.searchsorted(frames, f)
    nfar = np.bincount(idx[far], minlength=len(frames)); nnear = np.bincount(idx[~far], minlength=len(frames))
    return format_from_counts(nnear, nfar)


def format_from_counts(nnear, nfar):
    two = float(np.mean((nnear >= 2) | (nfar >= 2)))
    p_doubles = 1 / (1 + np.exp(-(two - DOUBLES_T) * 20))
    fmt = "doubles" if p_doubles >= 0.5 else "singles"
    return {"format": fmt, "confidence": round(float(max(p_doubles, 1 - p_doubles)), 3),
            "share_2_on_a_half": round(two, 3), "share_2_near": round(float(np.mean(nnear >= 2)), 3),
            "share_2_far": round(float(np.mean(nfar >= 2)), 3), "frames": int(len(nnear))}


# ---------------------------------------------------------------- tracking
def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def tracklets(pp, idx, max_miss=3):
    """Greedy-optimal frame-to-frame linking in proxy pixels (gate = 0.6 box heights). A tracklet ends at any overlap
    with another box, so a tracklet is (almost) never two people. Returns det -> tracklet id (-1 = not tracked)."""
    tid = np.full(len(pp["f"]), -1)
    order = idx[np.argsort(pp["f"][idx], kind="stable")]
    frames, starts = np.unique(pp["f"][order], return_index=True)
    starts = list(starts) + [len(order)]
    live = []      # [tid, last_det, last_frame]
    nxt = 0
    for k, fr in enumerate(frames):
        d = order[starts[k]:starts[k + 1]]
        B = pp["box"][d]
        ov = iou(B, B); np.fill_diagonal(ov, 0)
        crowded = ov.max(1) > 0.05 if len(d) > 1 else np.zeros(len(d), bool)
        live = [l for l in live if fr - l[2] <= max_miss * 2]
        used = set()
        if live and len(d):
            L = pp["box"][[l[1] for l in live]]
            fl = np.c_[(L[:, 0] + L[:, 2]) / 2, L[:, 3]]; fd = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]]
            h = np.maximum(L[:, 3] - L[:, 1], 8)[:, None]
            dist = np.linalg.norm(fl[:, None] - fd[None], axis=2) / h
            r, c = linear_sum_assignment(np.where(dist < 0.6, dist, 1e6))
            for i, j in zip(r, c):
                if dist[i, j] < 0.6 and not crowded[j]:
                    tid[d[j]] = live[i][0]; live[i][1] = d[j]; live[i][2] = fr; used.add(j)
                    live[i].append(True)
        for j in range(len(d)):
            if j in used:
                continue
            if crowded[j]:
                continue
            tid[d[j]] = nxt; live.append([nxt, d[j], fr]); nxt += 1
        # tracks touched by a crowded box this frame are closed
        if crowded.any() and live:
            cb = B[crowded]
            L = pp["box"][[l[1] for l in live]]
            bad = iou(L, cb).max(1) > 0.05
            live = [l for l, b in zip(live, bad) if not b]
    return tid


# ---------------------------------------------------------------- appearance
def frames_iter(video, t0, dur):
    """full-res frames every STEP proxy frames from t0 (t0 must be on a proxy frame), as (proxy_frame, image)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *gpu.hw(), "-ss", f"{t0:.4f}", "-i", str(video),
           "-t", f"{dur:.2f}", "-vf", f"fps={FPS}/{STEP},scale={FW}:{FH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    f0 = int(round(t0 * FPS)); k = 0; n = FW * FH * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield f0 + k * STEP, np.frombuffer(b, np.uint8).reshape(FH, FW, 3)
        k += 1
    p.wait()


def grab(video, t):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.4f}", "-i", str(video),
                        "-frames:v", "1", "-vf", f"scale={FW}:{FH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                       capture_output=True, stdin=subprocess.DEVNULL)
    return np.frombuffer(r.stdout, np.uint8).reshape(FH, FW, 3) if len(r.stdout) == FW * FH * 3 else None


HB, SB, VB = 16, 4, 4


def crop(img, box, pad=0.12, out_h=256):
    x1, y1, x2, y2 = np.asarray(box) * 3
    w, h = x2 - x1, y2 - y1
    x1, x2 = int(max(0, x1 - pad * w)), int(min(FW, x2 + pad * w)); y1, y2 = int(max(0, y1 - pad * h)), int(min(FH, y2 + pad * h / 2))
    c = img[y1:y2, x1:x2]
    s = out_h / max(c.shape[0], 1)
    return cv2.resize(c, (max(1, int(c.shape[1] * s)), out_h), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


# ---------------------------------------------------------------- clustering
def cluster(groups, n):
    """groups: list of dict(desc=(k,D) array, frames=set). Average-linkage on Bhattacharyya distance between all
    descriptor pairs, cannot-link = seen in the same frame. Merges until n groups remain or nothing can merge."""
    cl = [{"m": [i], "D": g["desc"], "fr": set(g["frames"])} for i, g in enumerate(groups)]
    while len(cl) > n:
        best, bi, bj = 9, -1, -1
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                if cl[i]["fr"] & cl[j]["fr"]:
                    continue
                d = 1 - float((cl[i]["D"] @ cl[j]["D"].T).mean())
                # mild preference for merging small groups first (noise tracklets), so big clean ones anchor
                if d < best:
                    best, bi, bj = d, i, j
        if bi < 0:
            break
        a, b = cl[bi], cl.pop(bj)
        a["m"] += b["m"]; a["D"] = np.vstack([a["D"], b["D"]]); a["fr"] |= b["fr"]
    return cl


# ---------------------------------------------------------------- crops cache (the slow part: video decoding)
def tight(img, box, size=(96, 192)):
    x1, y1, x2, y2 = (np.asarray(box) * 3).astype(int)
    c = img[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    return None if c.size == 0 else cv2.resize(c, size, interpolation=cv2.INTER_AREA if c.shape[0] > size[1] else cv2.INTER_CUBIC)


def jpg(im, q=92):
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def unjpg(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def clear(pp, d):
    """detections of one frame that overlap no other box and are not cut by the frame edge (a crop = one whole person)."""
    d = [i for i in d if pp["box"][i, 0] > 2 and pp["box"][i, 2] < 638 and pp["box"][i, 3] < 358]
    if len(d) < 2:
        return d
    B = pp["box"][d]; ov = iou(B, B); np.fill_diagonal(ov, 0)
    return [i for j, i in enumerate(d) if ov[j].max() <= 0.02]


def gather(mid, pp, video, t0, window, pts, scan):
    """window: every STEP-th proxy frame from t0 for `window` s; later: 2 frames per later point (1/3, 2/3 through).
    Cached in work/<id>/players_cache.pkl: tight crops (96x192) of every clear on-court detection, naming crops
    (256 px high, padded) of the big ones."""
    import pickle
    cp = ROOT / "work" / mid / "players_cache.pkl"
    key = (round(t0, 2), window, bool(scan), len(pts or []))
    if cp.exists():
        c = pickle.loads(cp.read_bytes())
        if c["key"] == key:
            return c
    t_all = pp["f"] / FPS
    by_f = {}
    for i in np.nonzero(pp["on"] & (t_all >= t0) & (t_all < t0 + window))[0]:
        by_f.setdefault(int(pp["f"][i]), []).append(i)
    c = {"key": key, "tight": {}, "name": {}, "later": []}
    print(f"  decoding {window:.0f} s of {video.name} ...", flush=True)
    for fr, img in frames_iter(video, t0, window):
        for i in clear(pp, by_f.get(fr, [])):
            t = tight(img, pp["box"][i])
            if t is None:
                continue
            c["tight"][int(i)] = jpg(t)
            if pp["box"][i, 3] - pp["box"][i, 1] >= 40:
                c["name"][int(i)] = jpg(crop(img, pp["box"][i]), 90)
    if scan and pts:
        later = [q for q in pts if q[0] >= t0 + window]
        print(f"  sampling {len(later)} later points ...", flush=True)
        for k, (a, b) in enumerate(later):
            for q in (1 / 3, 2 / 3):
                f = int(round((a + (b - a) * q) * FPS / 2) * 2)
                d = clear(pp, np.nonzero((pp["f"] == f) & pp["on"])[0])
                if not d:
                    continue
                img = grab(video, f / FPS)
                if img is None:
                    continue
                ok = []
                for i in d:
                    t = tight(img, pp["box"][i])
                    if t is not None:
                        c["tight"][int(i)] = jpg(t); ok.append(int(i))
                c["later"].append({"point": k, "t": round(f / FPS, 2), "dets": ok})
    cp.write_bytes(pickle.dumps(c))
    return c


# ---------------------------------------------------------------- appearance embeddings
# Body bands of the tight box (fraction of its height) and their weights. v2 (2026-11-22, 3274: Jon gray shirt +
# black hat + black shoes vs Jing white shirt + white hat + white shoes were mixed): the hat and the shoes are their
# own bands, and grays get 8 brightness levels instead of 4 (gray vs white). PLAYER_DESC=1 = the old two bands.
BANDS = {"1": [((0.2, 0.5), 1.0, 4), ((0.55, 0.85), 1.0, 4)],
         "2": [((0.0, 0.14), 1.0, 8), ((0.2, 0.5), 1.0, 8), ((0.55, 0.85), 0.7, 8), ((0.88, 1.0), 1.0, 8)]}
DESC = __import__("os").environ.get("PLAYER_DESC", "2")


def describe_tight(im):
    """HSV histograms per body band (hat, torso, legs, shoes; central half of the width): chromatic pixels by hue x
    saturation, gray ones by brightness. Unit vector of sqrt(hist) per band, weighted, so a dot product is a weighted
    Bhattacharyya coefficient."""
    h, w = im.shape[:2]
    out, tot = [], 0.0
    for (a, b), wt, vb in BANDS[DESC]:
        r = im[int(a * h):max(int(a * h) + 1, int(b * h)), w // 4:w - w // 4]
        hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
        col = (hsv[:, 1] >= 50) & (hsv[:, 2] >= 50)
        hc = np.bincount((hsv[col, 0] * HB // 180) * SB + np.minimum(hsv[col, 1] * SB // 256, SB - 1), minlength=HB * SB)
        hg = np.bincount(np.minimum(hsv[~col, 2] * vb // 256, vb - 1), minlength=vb)
        v = np.r_[hc, hg * 2].astype(np.float64)
        out.append(np.sqrt(v / (v.sum() + 1e-9)) * np.sqrt(wt))
        tot += wt
    return np.concatenate(out) / np.sqrt(tot)


REFINE = __import__("os").environ.get("PLAYER_REFINE", "1") == "1"
V3 = __import__("os").environ.get("PLAYER_V3", "1") == "1"       # per-point identity (player_ids.py)
MIN_PAIR_S = float(__import__("os").environ.get("PLAYER_MIN_PAIR_S", "900"))   # a partner change must hold 15 min


def refine(samples, pp, tids, keys, members, cent, n, iters=10, pts=None):
    """One person per player in every frame (2026-11-22, 3274 Jon / Jing): k-means on the samples where the people
    seen in the same frame must go to DIFFERENT players (Hungarian assignment per frame), starting from the
    tracklet clustering. Then each tracklet goes to the player most of its samples went to. Returns (members, cent)."""
    by_f = {}
    for i in samples:
        by_f.setdefault(int(pp["f"][i]), []).append(i)
    C = cent.copy()
    assign = {}
    for _ in range(iters):
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        new = {}
        for ids in by_f.values():
            D = 1 - np.array([samples[i] for i in ids]) @ Cn.T
            if len(ids) <= n:
                r, c = linear_sum_assignment(D)
                new.update({ids[a]: int(b) for a, b in zip(r, c)})
            else:                                       # more people than players (someone off court): nearest
                new.update({i: int(np.argmin(D[j])) for j, i in enumerate(ids)})
        if new == assign:
            break
        assign = new
        C = np.array([np.mean([samples[i] for i in assign if assign[i] == p], 0) if any(v == p for v in assign.values())
                      else C[p] for p in range(n)])
    if n == 4 and pts is not None:
        assign, C = _by_side(samples, pp, by_f, assign, C, pts)
    out = dict(members)
    for k in keys:
        v = [assign[i] for i in tids.get(k, []) if i in assign]
        if v:
            out[k] = int(np.bincount(v, minlength=n).argmax())
    refine.assign = assign                         # per-sample players (naming crops use them)
    return out, C


def _by_side(samples, pp, by_f, assign, C, pts, iters=6):
    """Doubles: during a point the two people on one half of the net are one team. Teams from the current assignment
    (who is most often on the same half), then per point frame: the team on each half by majority, and within each
    half the two people go to that team's two players by colour (partners are easy to tell apart; opponents with
    similar shirts, 3274 Jon gray / Jing white, never have to be). Returns (assign, C)."""
    t_all = pp["f"] / FPS
    for _ in range(iters):
        same = np.zeros((4, 4)); both = np.zeros((4, 4))
        for ids in by_f.values():
            ids = [i for i in ids if i in assign and in_points(np.array([t_all[i]]), pts)[0]]
            for a in ids:
                for b in ids:
                    if assign[a] != assign[b]:
                        both[assign[a], assign[b]] += 1
                        same[assign[a], assign[b]] += (pp["xy"][a, 1] > 0) == (pp["xy"][b, 1] > 0)
        rate = same / np.maximum(both, 1)
        pairs = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        teams = max(pairs, key=lambda pr: rate[pr[0]] + rate[pr[1]])
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        new = dict(assign)
        for ids in by_f.values():
            ids = [i for i in ids if in_points(np.array([t_all[i]]), pts)[0]]
            if len(ids) < 3:
                continue
            far = [i for i in ids if pp["xy"][i, 1] > 0]; near = [i for i in ids if pp["xy"][i, 1] <= 0]
            if len(far) > 2 or len(near) > 2:
                continue
            best = None
            for tf, tn in (teams, teams[::-1]):         # which team is on the far half in this frame
                cost, sol = 0.0, {}
                for grp, tm in ((far, tf), (near, tn)):
                    if not grp:
                        continue
                    D = 1 - np.array([samples[i] for i in grp]) @ Cn[list(tm)].T
                    r, c = linear_sum_assignment(D)
                    cost += float(D[r, c].sum())
                    sol.update({grp[a]: tm[b] for a, b in zip(r, c)})
                if best is None or cost < best[0]:
                    best = (cost, sol)
            new.update(best[1])
        if new == assign:
            break
        assign = new
        C = np.array([np.mean([samples[i] for i in assign if assign[i] == p], 0) if any(v == p for v in assign.values())
                      else C[p] for p in range(4)])
    return assign, C


def merge_runs(runs, pr, min_s):
    """Pairing runs [value, first, last] (indices into pr): runs of < 6 samples, or shorter than min_s seconds, are
    merged into a neighbour (the longer one), shortest first; equal neighbours are joined."""
    ln = lambda r: pr[r[2]]["t"] - pr[r[1]]["t"]
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for j in sorted(range(len(runs)), key=lambda j: ln(runs[j])):
            v, a, b = runs[j]
            if b - a + 1 < 6 or ln(runs[j]) < min_s:
                if 0 < j < len(runs) - 1:
                    nb = j - 1 if ln(runs[j - 1]) >= ln(runs[j + 1]) else j + 1
                else:
                    nb = j - 1 if j > 0 else j + 1
                runs[nb][1] = min(runs[nb][1], a); runs[nb][2] = max(runs[nb][2], b)
                runs.pop(j); changed = True
                break
        merged = []
        for run in runs:
            if merged and merged[-1][0] == run[0]:
                merged[-1][2] = run[2]
            else:
                merged.append(run)
        runs = merged
    return runs


def embed(cache, ids, kind="hist"):
    ids = list(ids)
    if kind == "hist":
        return {i: describe_tight(unjpg(cache["tight"][i])) for i in ids}
    # hook for a learned re-ID embedding (e.g. OSNet-AIN): return {id: unit vector} the same way
    raise ValueError(kind)


# ---------------------------------------------------------------- main
NEAR_H = 40        # proxy px box height: a "near" (big, clear) detection


def _old_numbers(mid):
    """(work/<id>/player_ids.json as text, its content, players.json) when the user has named the people, else Nones."""
    out = ROOT / "output" / mid
    try:
        if not json.loads((out / "score.json").read_text(encoding="utf-8")).get("player_names"):
            return None, None, None
        txt = (ROOT / "work" / mid / "player_ids.json").read_text()
        return txt, json.loads(txt), json.loads((out / "players.json").read_text())
    except (OSError, ValueError):
        return None, None, None


def same_numbers(old, oldp, new):
    """The user's names hang on the player numbers, and every new cut numbers the people afresh (2026-12-30: a friend
    changed the match start of a named match, and each team got one of the other team's names). new (player_ids.run's
    result) gets the old numbers, in place, from the people both cuts found. -> False when that isn't clear."""
    from collections import Counter
    from scipy.optimize import linear_sum_assignment
    import player_ids
    n = int(new["n_players"])
    pairs = lambda ts: frozenset(frozenset(int(x) for x in t) for t in ts)
    a, b = (oldp.get("pairing_runs") or [{}])[0].get("teams"), (old.get("pairing_runs") or [{}])[0].get("teams")
    if (not oldp.get("identity") or oldp.get("splits") or not a or not b or pairs(a) != pairs(b)
            or int(old.get("n_players") or 0) != n or int(oldp.get("n_players") or 0) != n):
        return False
    od = {int(k): int(v) for k, v in old["det_player"].items()}
    M = np.zeros((n, n))
    for (i, p) in new["det_player"].items():
        if int(i) in od:
            M[int(p), od[int(i)]] += 1
    r, c = linear_sum_assignment(-M)
    if any(M[i, j] < 20 or M[i, j] < 0.6 * M[i].sum() for i, j in zip(r, c)):
        return False
    to = {int(i): int(j) for i, j in zip(r, c)}
    known = {pairs(x["teams"]): x["teams"] for x in reversed((oldp.get("pairing_runs") or []) + [oldp])}

    def teams(ts):                                    # the same two teams in the same order as before: Team 1 stays Team 1
        t2 = [[to[int(x)] for x in t] for t in ts]
        return [list(t) for t in known.get(pairs(t2)) or sorted(sorted(t) for t in t2)]
    new["det_player"] = {i: to[int(p)] for i, p in new["det_player"].items()}
    for u in new["points"]:
        u["far_team"] = sorted(to[int(x)] for x in u["far_team"])
        u["teams"] = teams(u["teams"])
        if n == 4:
            u["pairing"] = next(k for k, pr in enumerate(player_ids.PAIRS4) if pairs(pr) == pairs(u["teams"]))
    for x in (new.get("pairing_runs") or []):
        x["teams"] = teams(x["teams"])
    for L in new.get("lineups") or []:
        L.update(teams=teams(L["teams"]), players=[to[int(x)] for x in L["players"]], new=[to[int(x)] for x in L.get("new") or []])
    return True


def run(mid, video=None, start=None, window=900.0, scan=True, kind="hist", write=True):
    crt = courtmod.load(mid)
    pp = load_people(mid, crt)
    pts, pts_src = load_points(mid)
    t_all = pp["f"] / FPS
    t0 = start if start is not None else (pts[0][0] if pts else float(t_all.min()))
    if pts:
        pts = [p for p in pts if p[1] > t0]
    fmt = format_score(pp, pts, t0)
    print(f"{mid}: start {t0:.1f} s (points: {pts_src}); format {fmt}", flush=True)
    n = 4 if fmt["format"] == "doubles" else 2
    video = Path(video) if video else find_video(mid)
    t0 = round(t0 * FPS / 2) * 2 / FPS                    # on an even (YOLO) proxy frame
    idx = np.nonzero(pp["on"] & (t_all >= t0) & (t_all < t0 + window))[0]
    tid = tracklets(pp, idx)
    cache = gather(mid, pp, video, t0, window, pts, scan)
    hgt = pp["box"][:, 3] - pp["box"][:, 1]
    whole = lambda i: pp["box"][i, 0] > 2 and pp["box"][i, 2] < 638 and pp["box"][i, 3] < 358   # not cut by the frame
    cache["tight"] = {i: v for i, v in cache["tight"].items() if whole(i)}     # (caches made before this filter)
    cache["name"] = {i: v for i, v in cache["name"].items() if whole(i)}
    for r in cache["later"]:
        r["dets"] = [i for i in r["dets"] if whole(i)]
    win_ids = [i for i in cache["tight"] if t0 <= t_all[i] < t0 + window]
    samples = embed(cache, win_ids, kind)

    tids, frames_of = {}, {}
    for i in samples:
        if tid[i] >= 0:
            tids.setdefault(int(tid[i]), []).append(i)
    for i in idx:
        if tid[i] >= 0:
            frames_of.setdefault(int(tid[i]), set()).add(int(pp["f"][i]))
    keys = sorted([k for k, v in tids.items() if len(v) >= 2], key=lambda k: -len(tids[k]))
    groups = {k: {"desc": np.array([samples[i] for i in tids[k]]), "frames": frames_of[k]} for k in keys}
    # cluster tracklets with >= 6 samples (~3 s) jointly, near and far: the cannot-links between the 2-4 people seen
    # at the same moment carry most of the structure (near-only clustering was tried and mixed people up)
    big_keys = [k for k in keys if len(tids[k]) >= 6]
    cl = cluster([groups[k] for k in big_keys], n)
    if len(cl) > n:   # could not merge further: keep the n biggest, drop the rest (noise people)
        cl.sort(key=lambda c: -len(c["D"])); cl = cl[:n]
    members = {big_keys[m]: c_i for c_i, c in enumerate(cl) for m in c["m"]}
    cent = np.array([c["D"].mean(0) for c in cl])
    for k in keys:
        if k in members:
            continue
        g = groups[k]
        sims = [float((g["desc"] @ c["D"].T).mean()) if not (g["frames"] & c["fr"]) else -1 for c in cl]
        b = int(np.argmax(sims))
        if sims[b] > 0:
            members[k] = b; cl[b]["fr"] |= g["frames"]
    if REFINE:
        members, cent = refine(samples, pp, tids, keys, members, cent, n, pts=pts)
    side_assign = getattr(refine, "assign", {}) if REFINE else {}
    det_player, kept = np.full(len(pp["f"]), -1), False
    for i in idx:
        if tid[i] in members:
            det_player[i] = members[int(tid[i])]

    # swap check inside the window: per sample, is the nearest player centroid the tracklet's player?
    C = cent / np.linalg.norm(cent, axis=1, keepdims=True)
    within, is_near, near_d = [], [], []
    for i, ds in samples.items():
        if det_player[i] >= 0:
            s = C @ ds
            within.append(int(np.argmax(s)) == det_player[i]); is_near.append(hgt[i] >= NEAR_H)
            if is_near[-1]:
                near_d.append(1 - s[det_player[i]])
    within, is_near = np.array(within), np.array(is_near)

    # teams: the pairing whose members are most often on the same side of the net during points
    # (near-half-only co-occurrence was tried: worse, because far labels are not needed for it but near ones then
    # carry all the weight)
    side = {}
    for i in idx[(det_player[idx] >= 0) & in_points(t_all[idx], pts)]:
        side.setdefault(int(pp["f"][i]), {})[int(det_player[i])] = pp["xy"][i, 1] > 0
    same = np.zeros((n, n)); both = np.zeros((n, n))
    for d in side.values():
        for a in d:
            for b in d:
                if a < b:
                    both[a, b] += 1; same[a, b] += d[a] == d[b]
    if n == 4:
        pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
        sc = [sum(same[a] for a in p) / max(sum(both[a] for a in p), 1) for p in pairings]
        teams = [list(t) for t in pairings[int(np.argmax(sc))]]
        team_conf = round(float(max(sc)), 3)
    else:
        teams = [[0], [1]]
        team_conf = round(float(1 - same[0, 1] / max(both[0, 1], 1)), 3)  # singles: opponents on opposite sides
    team_of = {p: k for k, t in enumerate(teams) for p in t}
    v3 = None
    if V3 and pts:
        # players v3 (player_ids.py): who is who in every point, decided per point with the side-of-net rule. It
        # replaces the per-crop labels above for the pictures, teams and partner changes.
        import player_ids
        was, old, oldp = _old_numbers(mid) if write and not __import__("os").environ.get("PLAYERS_OVERWRITE") else (None,) * 3
        v3 = player_ids.run(mid, n)
        if old is not None:
            fresh = json.dumps(v3)
            try:
                kept = same_numbers(old, oldp, v3)
            except (KeyError, IndexError, TypeError, ValueError, StopIteration) as ex:   # an odd old file: the cut goes on
                v3 = json.loads(fresh)
                print(f"{mid}: numbers not compared ({ex!r})", flush=True)
            print(f"{mid}: players already named; " + ("they keep their numbers" if kept else
                                                       "the new cut's people can't be matched to them, the old ones stay"), flush=True)
            (ROOT / "work" / mid / "player_ids.json").write_text(json.dumps(v3) if kept else was)
        det_player = np.full(len(pp["f"]), -1)
        for i, p in v3["det_player"].items():
            det_player[int(i)] = p
        idx = np.array(sorted(int(i) for i in v3["det_player"]))
        if n == 4:
            from collections import Counter
            cnt = Counter(u["pairing"] for u in v3["points"])
            teams = [list(t) for t in oldp["teams"]] if kept and v3["pairing_runs"][0]["teams"] in (oldp["teams"], oldp["teams"][::-1]) else [list(t) for t in (v3["points"][0].get("teams") or player_ids.PAIRS4[v3["points"][0]["pairing"]])]
            team_conf = round(cnt.most_common(1)[0][1] / len(v3["points"]), 3)
        team_of = {p: k for k, t in enumerate(teams) for p in t}

    res = {"match": mid, "format": fmt["format"], "format_confidence": fmt["confidence"], "format_stats": fmt,
           "match_start": round(t0, 2), "window_s": window, "points_source": pts_src, "embedding": kind,
           "n_players": int(v3["n_players"]) if v3 else len(cl), "teams": teams, "team_confidence": team_conf, "players": [],
           "checks": {"window_sample_agreement": round(float(within.mean()), 3) if len(within) else None,
                      "agreement_near": round(float(within[is_near].mean()), 3) if is_near.any() else None,
                      "agreement_far": round(float(within[~is_near].mean()), 3) if (~is_near).any() else None,
                      "tracked_share": round(float(np.mean(det_player[idx] >= 0)), 3)},
           "later": None}
    if cache["later"]:
        res["later"] = scan_later(pp, cache, kind, C, teams, near_d, hgt)
    if not write:
        return res
    out = ROOT / "output" / mid
    try:
        named = bool(json.loads((out / "score.json").read_text()).get("player_names"))
    except Exception:
        named = False
    if named and not kept and (out / "players.json").exists() and not __import__("os").environ.get("PLAYERS_OVERWRITE"):
        # The user's names (score.json player_names) are keyed by these player numbers: a new run can number the people
        # differently (3207, 2026-11-22: players 2 and 3 swapped) and put his names on the wrong pictures
        print(f"{mid}: players already named; not overwriting players.json (PLAYERS_OVERWRITE=1 to force)", flush=True)
        return res
    pdir = out / "players"; pdir.mkdir(parents=True, exist_ok=True)
    for f in pdir.glob("p*_*.jpg"):
        f.unlink()
    for p in range(res["n_players"]):
        dets = [i for i in idx if det_player[i] == p]
        ranges = []
        for t in np.sort(t_all[dets]):
            if ranges and t - ranges[-1][1] <= 5:
                ranges[-1][1] = t
            else:
                ranges.append([t, t])
        ranges = [[round(float(a), 1), round(float(b), 1)] for a, b in ranges if b - a >= 2]
        # naming crops: biggest boxes x best fit to the player, >= 30 s apart
        cand = [i for i in cache["name"] if i in samples and det_player[i] == p]
        # only crops that look most like THIS player (a big, close crop of someone mislabelled used to win: 3274)
        if v3 is not None:
            sure = set(v3.get("sure", []))
            ok = _consistent(v3, pts, t_all, pp, p)
            # the user 2026-12-02: a gray-shirt opponent among Caleb's pictures. Only crops that look most like this
            # player AND stand at his team's end in a point the identities are sure of; more pictures from the
            # identity samples when the big naming crops run short
            cand = [i for i in cand if i in sure and ok(i)] or [i for i in cand if i in sure] or cand
            if True:                                  # the naming crops come from the first 15 min only
                small = _id_crops(mid)
                extra = [i for i in small if det_player[i] == p and i in sure and ok(i) and i not in cache["name"]]
                extra.sort(key=lambda i: -hgt[i])
                ref = next(iter(cache["name"].values()), None)
                hw = cv2.imdecode(np.frombuffer(ref, np.uint8), 1).shape[:2] if ref is not None else (256, 128)
                for i in extra[:200]:                 # same size as the naming crops (the sheet stacks them)
                    im = cv2.imdecode(np.frombuffer(small[i], np.uint8), 1)
                    if im is not None:
                        im = cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_CUBIC)
                        cache["name"][i] = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                extra = [i for i in extra[:200] if i in cache["name"]]
                cand = [i for i in cand if i not in extra] + extra
        if REFINE and v3 is None:
            cand = ([i for i in cand if side_assign.get(i) == p and in_points(np.array([t_all[i]]), pts)[0]] or
                    [i for i in cand if int(np.argmax(C @ samples[i])) == p] or cand)
        cand.sort(key=lambda i: -hgt[i] * (float(C[p] @ samples[i]) if i in samples and p < len(C) else 0.5))
        pick = []
        gap = 120 if v3 is not None else 30           # spread over the match
        for i in cand:
            if all(abs(t_all[i] - t_all[j]) >= gap for j in pick):
                pick.append(i)
            if len(pick) == 4:
                break
        paths = []
        for j, i in enumerate(pick):
            fp = pdir / f"p{p}_{j}.jpg"
            fp.write_bytes(cache["name"][i])
            paths.append(f"players/{fp.name}")
        res["players"].append({"id": p, "team": team_of.get(p, 0), "crops": paths,
                               "crop_times": [round(float(t_all[i]), 1) for i in pick], "seen": ranges,
                               "detections": len(dets),
                               "near_share": round(float(np.mean(pp["xy"][dets, 1] <= 0)), 3) if dets else 0})
    if v3 is not None:
        res["identity"] = "v3 per point (player_ids.py)"
        res["pairing_runs"] = v3["pairing_runs"]
        res["lineups"] = v3.get("lineups")
        if res.get("later"):
            # v3 sees the whole match per point: its line-ups and partner changes replace the near-pair scan's
            fl = [f for f in res["later"]["new_player_flags"] if f["kind"] not in ("partners_changed", "new_player")]
            runs = v3["pairing_runs"]
            for a, r in zip(runs, runs[1:]):
                if r.get("lineup", 0) != a.get("lineup", 0) and (v3.get("lineups") or [])[r["lineup"]].get("new"):
                    L = (v3.get("lineups") or [])[r["lineup"]]
                    fl.append({"kind": "new_lineup", "from_s": r["from_s"], "teams": r["teams"], "new": L.get("new", []),
                               "note": f"{len(L.get('new', []))} new {'person' if len(L.get('new', [])) == 1 else 'people'} on court"})
                else:
                    fl.append({"kind": "partners_changed", "from_s": r["from_s"], "teams": r["teams"],
                               "note": "the partners seem to change here (same players, new pairs)"})
            res["later"]["new_player_flags"] = fl
    sheet(out, res, None)
    (out / "players.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("format", "format_confidence", "teams", "team_confidence", "checks")}), flush=True)
    if res["later"]:
        print(json.dumps({k: v for k, v in res["later"].items() if k != "rows"}), flush=True)
    return res


PAIRINGS = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def _consistent(v3, pts, t_all, pp, p, min_margin=2.0):
    """det i -> True when, in the point it was seen in, player p's team was at that end (and the identities were
    clear there: margin >= min_margin)."""
    units = []
    for u in v3.get("points", []):
        k = u["point"] - 1
        if 0 <= k < len(pts) and u.get("margin", 0) >= min_margin:
            units.append((pts[k][0] - 1.0, pts[k][1] + 1.0, p in set(u["far_team"])))

    def ok(i):
        t = float(t_all[i])
        far_here = bool(pp["xy"][i, 1] > 0)
        hits = [far == far_here for a, b, far in units if a <= t <= b]
        return bool(hits) and all(hits)
    return ok


def _id_crops(mid):
    """The identity step's own crops (player_ids cache: 64x128 jpg per sampled detection)."""
    try:
        import pickle
        c = pickle.loads((ROOT / "work" / mid / "player_ids_cache.pkl").read_bytes())
        return {int(k): v for k, v in c.get("jpg", {}).items()}
    except Exception:
        return {}


def pairing_of(a, b):
    """index into PAIRINGS of the pairing in which players a and b are partners (4 players)."""
    return next(k for k, pr in enumerate(PAIRINGS) if tuple(sorted((a, b))) in pr)


def scan_later(pp, cache, kind, C0, teams, near_d, hgt):
    """Near players at 2 frames per later point, matched to the known players (Hungarian on appearance), in time
    order. The adaptive variant follows slow changes (dusk -> floodlights): a confident match whose near pair fits the
    pairing currently on court (or a lone near player) nudges those players' centroids (EMA 0.1).
    Partners can change between sets (casual mixed: same 4 people, new pairs): the pairing on court is tracked as a
    smoothed timeline of the near pairs, and each change is flagged. New people (match nobody) are flagged too.
    Checks (no labels needed): near pair = a team of the pairing in force; same near player(s) at both frames of a point."""
    from collections import Counter, deque
    n = len(C0)
    p0 = pairing_of(*teams[0]) if n == 4 else None
    thr = float(np.percentile(near_d, 95)) * 1.25 if near_d else 0.5
    ids = [i for r in cache["later"] for i in r["dets"]]
    E = embed(cache, ids, kind)
    out = {}
    for adapt in (False, True):
        C = C0.copy(); rows = []; recent = deque(maxlen=8)
        for r in cache["later"]:
            d = [i for i in r["dets"] if hgt[i] >= NEAR_H and pp["xy"][i, 1] <= 0]
            if not d:
                continue
            S = np.array([E[i] for i in d]) @ C.T
            ri, ci = linear_sum_assignment(-S)
            dist = 1 - S[ri, ci]
            pl = [int(x) for x in ci]
            conf = bool((dist <= thr).all())
            pg = pairing_of(*pl) if n == 4 and len(pl) == 2 else None
            rows.append({"t": r["t"], "point": r["point"], "players": pl, "dist": [round(float(x), 3) for x in dist],
                         "unknown": int((dist > thr).sum()), "pairing": pg, "confident": conf})
            cur = Counter(recent).most_common(1)[0][0] if recent else p0
            if pg is not None and conf:
                recent.append(pg)
            if adapt and conf and (pg is None or pg == cur):
                for j, p in zip(ri, ci):
                    C[p] = 0.9 * C[p] + 0.1 * E[d[j]]; C[p] /= np.linalg.norm(C[p])
        res = {"rows": rows}
        by_pt = {}
        for r in rows:
            by_pt.setdefault(r["point"], []).append(frozenset(r["players"]))
        cons = [v[0] == v[1] for v in by_pt.values() if len(v) == 2 and len(v[0]) == len(v[1])]
        res["same_players_within_point"] = round(float(np.mean(cons)), 3) if cons else None
        res["points"] = len(cons)
        if n == 4:
            pr = [r for r in rows if r["pairing"] is not None and r["confident"]]
            res["near_pair_is_start_team"] = round(float(np.mean([r["pairing"] == p0 for r in pr])), 3) if pr else None
            # pairing timeline: rolling mode over 9 pair samples, runs shorter than 6 samples merged into neighbours
            lab = [r["pairing"] for r in pr]
            sm = [Counter(lab[max(0, k - 4):k + 5]).most_common(1)[0][0] for k in range(len(lab))]
            runs0 = []
            for k, v in enumerate(sm):
                if runs0 and runs0[-1][0] == v:
                    runs0[-1][2] = k
                else:
                    runs0.append([v, k, k])
            runs = merge_runs([list(r) for r in runs0], pr, 0.0)
            if len(runs) > 3:
                # the pairing flips back and forth: that is two people being confused (3274: Jon / Jing "swapped" at
                # every end change, sun vs shade), not partners changing, which happens once or twice between sets
                # (3207: once, the last 8 min). Then a pairing must hold MIN_PAIR_S to count.
                runs = merge_runs([list(r) for r in runs0], pr, MIN_PAIR_S)
            tl = [{"from_s": pr[a]["t"], "to_s": pr[b]["t"], "teams": [list(t) for t in PAIRINGS[v]], "samples": b - a + 1,
                   "fit": round(float(np.mean([lab[k] == v for k in range(a, b + 1)])), 3)} for v, a, b in runs]
            res["pairing_timeline"] = tl
            in_force = {}
            for v, a, b in runs:
                for k in range(a, b + 1):
                    in_force[k] = v
            res["near_pair_fits_pairing_in_force"] = round(float(np.mean([lab[k] == in_force[k] for k in range(len(lab))])), 3) if lab else None
        out["adaptive" if adapt else "static"] = res
    rows = out["adaptive"]["rows"]
    unk = np.array([r["unknown"] / max(len(r["players"]), 1) for r in rows], float)
    flags = []
    if len(unk) >= 12:
        roll = np.convolve(unk, np.ones(12) / 12, mode="valid")
        on = False
        for k, v in enumerate(roll):
            if v >= 0.4 and not on:
                flags.append({"kind": "new_player", "from_s": rows[k]["t"], "share_unknown": round(float(v), 2),
                              "note": "people who match none of the named players keep appearing: new partner/player?"})
                on = True
            elif v < 0.2:
                on = False
    for prev, seg in zip(out["adaptive"].get("pairing_timeline", []), out["adaptive"].get("pairing_timeline", [])[1:]):
        flags.append({"kind": "partners_changed", "from_s": seg["from_s"], "teams": seg["teams"],
                      "note": "the partners seem to change here (same players, new pairs)"})
    strip = lambda r: {k: v for k, v in r.items() if k != "rows"}
    return {"samples": len(rows), "unknown_threshold": round(thr, 3),
            "unknown_share": round(float(unk.mean()), 3) if len(unk) else None,
            "static": strip(out["static"]), "adaptive": strip(out["adaptive"]),
            "new_player_flags": flags, "rows": rows}


def sheet(out, res, descs):
    rows = []
    for p in res["players"]:
        ims = [cv2.imread(str(out / c)) for c in p["crops"]]
        ims = [im for im in ims if im is not None] or [np.zeros((256, 128, 3), np.uint8)]
        row = np.hstack([np.pad(im, ((0, 0), (4, 4), (0, 0))) for im in ims])
        lab = np.full((256, 230, 3), 30, np.uint8)
        cv2.putText(lab, f"player {p['id']}", (10, 40), 0, 0.9, (255, 255, 255), 2)
        cv2.putText(lab, f"team {p['team'] + 1}", (10, 80), 0, 0.8, (80, 200, 255), 2)
        cv2.putText(lab, f"{p['detections']} dets", (10, 120), 0, 0.6, (200, 200, 200), 1)
        cv2.putText(lab, "t " + ", ".join(f"{t:.0f}" for t in p["crop_times"]), (10, 160), 0, 0.45, (200, 200, 200), 1)
        rows.append(np.hstack([lab, row]))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((4, 4), (0, w - r.shape[1]), (0, 0))) for r in rows]
    hdr = np.full((50, w, 3), 20, np.uint8)
    cv2.putText(hdr, f"{res['match']}: {res['format']} ({res['format_confidence']:.2f}), teams {res['teams']}", (10, 34), 0, 0.9,
                (255, 255, 255), 2)
    cv2.imwrite(str(out / "players_sheet.jpg"), np.vstack([hdr] + rows))


# ---------------------------------------------------------------- synthetic check
def synth():
    """Format rule on simulated per-frame counts: N players, each visible with prob pv per frame (YOLO misses,
    out of frame), plus occasional extra people on court (ball pickers, a neighbour chasing a ball)."""
    rng = np.random.default_rng(0)
    print("players  p_visible  extra/frame -> format (conf), share 2-on-a-half")
    for n in (2, 4):
        for pv in (0.95, 0.8, 0.6):
            for extra in (0.0, 0.05, 0.15):
                F = 800
                vis = rng.random((F, n)) < pv
                half = np.zeros(n, bool); half[n // 2:] = True        # n/2 per half during points
                near = (vis & ~half).sum(1) + (rng.random(F) < extra)
                far = (vis & half).sum(1) + (rng.random(F) < extra / 2)
                r = format_from_counts(near, far)
                ok = r["format"] == ("doubles" if n == 4 else "singles")
                print(f"{n:7d}  {pv:9.2f}  {extra:11.2f} -> {r['format']} ({r['confidence']}), {r['share_2_on_a_half']}"
                      f"{'' if ok else '   WRONG'}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "synth":
        return synth()
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("--video"); ap.add_argument("--start", type=float)
    ap.add_argument("--window", type=float, default=900.0); ap.add_argument("--no-scan", action="store_true")
    ap.add_argument("--embed", default="hist", choices=["hist"])
    a = ap.parse_args()
    run(a.mid, a.video, a.start, a.window, not a.no_scan, a.embed)


if __name__ == "__main__":
    main()
