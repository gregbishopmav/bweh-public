"""Quick look (2026-12-23): a few minutes after footage is added, find the first and last serve of the match and a
picture of the players in their places, so the Quick questions can be answered long before the cut is done.

    python quick_look.py MATCH            -> work/<id>/quick/quick.json + people.npy + court.json

The owner's definition of match play: "this is the first/last serve, and people are standing in the spots you would
expect". One look a second at the recording (its keyframes only, so 2 hours decode in well under a minute), the people
in each look (the cut's own detector), and the places they stand in on the court:
- a doubles set-up = at BOTH ends somebody at / behind the baseline and a partner clearly further up, held for two looks
  running. During play it is seen in 4-30 % of the looks (8 matches), in a warm-up 1-4 %, after the last point never.
- the first serve = the start finder's answer (warm-up, break, first set-up; match_start.py) when there is one, else
  the first set-up with match-like play in the 5 minutes after it. The last serve = the last set-up with play before it.
Singles: a rally and a warm-up look the same from here, so there is no guess and the window asks.

It never touches the cut: it writes to its own folder only (its court too: an early court.json could change the cut),
and a failure only means the questions come without a guess.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

import match_start as ms

ROOT = Path(__file__).resolve().parents[1]
W, H = 1280, 720                 # the looks' size
HL = ms.HL
BACK, SPREAD = 2.5, 3.5          # at the baseline: within 2.5 m of it; the partner at least 3.5 m further up
NEXT = 300.0                     # "match-like play" = set-ups within 5 minutes
KEY_MAX = 2.2                    # keyframes further apart than this: read every frame instead
VERSION = 1


def qdir(mid):
    return ROOT / "work" / mid / "quick"


def video(mid):
    return ROOT / "work" / mid / f"match_{mid}.mp4"


def load(mid):
    """quick.json, or None when there is no quick look (an older match, or it failed)."""
    try:
        return json.loads((qdir(mid) / "quick.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ where the match starts and ends
def setups(f, xy, on):
    """Times (s) of the looks showing a doubles set-up that the next look (within 1.5 s) shows too."""
    f, y = f[on], xy[on, 1]
    o = np.argsort(f, kind="stable")
    f, y = f[o], y[o]
    fr, at = np.unique(f, return_index=True)
    if len(fr) < 2:
        return np.zeros(0)

    def side(v):
        return len(v) >= 2 and v.max() > HL - BACK and v.max() - v.min() > SPREAD
    form = np.array([side(-v[v < 0]) and side(v[v > 0]) for v in np.split(y, at[1:])])
    ft = fr / ms.FPS
    return ft[:-1][form[:-1] & form[1:] & (np.diff(ft) < 1.5)]


def edges(r):
    """(first, last) set-up that belongs to a match, or (None, None)."""
    if len(r) < 10:
        return None, None
    ahead = np.array([((r >= x) & (r < x + NEXT)).sum() for x in r])
    behind = np.array([((r <= x) & (r > x - NEXT)).sum() for x in r])
    med = np.median(ahead)
    a = np.nonzero(ahead >= 0.4 * med)[0]
    b = np.nonzero(behind >= max(2, 0.15 * med))[0]
    return (float(r[a[0]]) if len(a) else None), (float(r[b[-1]]) if len(b) else None)


def guess(mid, f, t, xy, on):
    """-> {"start", "end", "sure", "why"} from one look a second (seconds in the recording; None = no idea)."""
    r = setups(f, xy, on)
    a, b = edges(r)
    out = {"start": a, "end": b, "sure": False, "why": f"{len(r)} doubles set-ups seen", "setups": len(r)}
    if a is None:
        return out
    w = ms.find(mid, r, pos=(f, t, xy, on))
    if w.get("serve") is not None and (b is None or w["serve"] < b):
        out.update(start=float(w["serve"]), sure=bool(w.get("confident")), why=w["why"])
    return out


# ------------------------------------------------------------------ the looks
def _probe(v):
    """(duration s, seconds between keyframes) of a video."""
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(v)],
                             capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.split()[0])
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+40", "-show_entries",
                        "packet=pts_time,flags", "-of", "csv=p=0", str(v)], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL).stdout
    k = [float(x.split(",")[0]) for x in r.splitlines() if ",K" in x and x[0].isdigit()]
    return d, (float(np.max(np.diff(k))) if len(k) > 2 else 99.0)


def looks(v, gap, hw):
    """(second, frame) once a second. Close keyframes: only those are decoded."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", *hw, *(["-skip_frame", "nokey"] if gap <= KEY_MAX else []),
           "-i", str(v), "-map", "0:v:0", "-vf", f"fps=1,scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         bufsize=W * H * 3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    n = 0
    try:
        while True:
            b = p.stdout.read(W * H * 3)
            if len(b) < W * H * 3:
                break
            yield n, np.frombuffer(b, np.uint8).reshape(H, W, 3)
            n += 1
    finally:
        p.kill()
        p.wait()


def people(v, gap, log=print, total=0):
    """Every person in every look, as people.npy has them (frame at 15 fps, box in 640x360 px, confidence)."""
    import gpu
    model = gpu.yolo_model("yolov8m.pt")
    size, out, buf = gpu.batch(16), [], []

    def flush():
        for (n, _), r in zip(buf, model.predict([x for _, x in buf], imgsz=1280, classes=[0], conf=0.15, verbose=False,
                                                **gpu.yolo())):
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                out.append((n * ms.FPS, *(b * 640.0 / W), c))
        buf.clear()
    n = -1
    for hw in ([gpu.hw()] if not gpu.hw() else [gpu.hw(), []]):   # a card that can't decode this video: the processor
        for n, img in looks(v, gap, hw):
            buf.append((n, img))
            if len(buf) == size:
                flush()
                if n % 600 < size and total:
                    log(f"quick look {n}/{int(total)}", flush=True)
        if n >= 0:
            break
    if buf:
        flush()
    return np.array(out, np.float32).reshape(-1, 6), n + 1


def positions(mid, P):
    """match_start.positions for the quick look's people and its own court."""
    import court as courtmod
    d = json.loads((qdir(mid) / "court.json").read_text())
    P = P[P[:, 5] > ms.CONF]
    t = P[:, 0] / ms.FPS
    feet = np.c_[(P[:, 1] + P[:, 3]) / 2, P[:, 4]] * 3
    xy = courtmod.Court(d).to_court(feet)
    for s in d.get("segments") or []:                       # a small camera shift: each part has its own court
        k = (t >= s["from"]) & (t < s["to"])
        if s.get("court") and k.any():
            xy[k] = courtmod.Court(s["court"]).to_court(feet[k])
    on = (np.abs(xy[:, 0]) < ms.ON_X) & (np.abs(xy[:, 1]) < HL + ms.ON_BACK)
    return P[:, 0].astype(int), t, xy, on


def picture(mid, t, within=6.0):
    """The look nearest to t with the most players in place, for the "who is who" picture:
    {"t", "people": [{"box": [x1, y1, x2, y2] in 1920x1080 px, "far": bool, "server": bool}]} or None."""
    try:
        P = np.load(qdir(mid) / "people.npy")
        f, ts, xy, on = positions(mid, P)
    except (OSError, ValueError, KeyError):
        return None
    P = P[P[:, 5] > ms.CONF]
    best = None
    for n in np.unique(f[(np.abs(ts - t) <= within) & on]):
        i = np.nonzero((f == n) & on)[0]
        i = i[np.argsort(-P[i, 5])]
        far, near = [k for k in i if xy[k, 1] > 0], [k for k in i if xy[k, 1] <= 0]
        # which end is far: the one higher in the picture
        if far and near and np.mean(P[far, 4]) > np.mean(P[near, 4]):
            far, near = near, far
        pick = far[:2] + near[:2]
        key = (len(pick), -abs(n / ms.FPS - t))
        if best is None or key > best[0]:
            best = (key, n, far[:2], near[:2])
    if best is None or best[0][0] < 2:
        return None
    _, n, far, near = best
    return {"t": float(n / ms.FPS), "people": [{"box": [round(float(v) * 3, 1) for v in P[k, 1:5]], "far": k in far}
                                                for k in far + near]}


def run(mid, log=print):
    t0 = time.time()
    v, d = video(mid), qdir(mid)
    d.mkdir(parents=True, exist_ok=True)
    dur, gap = _probe(v)
    court = {}

    def find_court():                       # on the processor (~50 s), beside the people on the graphics card
        try:
            import court as courtmod
            court["d"] = courtmod.detect(v)[0]
        except Exception as ex:  # noqa: BLE001
            court["error"] = ex
    th = threading.Thread(target=find_court, daemon=True)
    th.start()
    P, n = people(v, gap, log, dur)
    np.save(d / "people.npy", P)
    t1 = time.time()
    res = {"v": VERSION, "duration": round(dur, 1), "looks": n, "start": None, "end": None, "sure": False}
    try:
        th.join()
        c = court.get("d")
        if c is None:
            raise RuntimeError(court.get("error"))
        (d / "court.json").write_text(json.dumps(c))
        res.update(guess(mid, *positions(mid, P)), court_ok=bool(c.get("verified", True)))
        if not res["court_ok"]:
            res["sure"] = False
    except Exception as ex:  # noqa: BLE001  (no court: the questions still come, without a guess)
        res["why"] = f"no court: {ex}"
    res["seconds"] = round(time.time() - t0, 1)
    res["seconds_people"] = round(t1 - t0, 1)
    tmp = d / "quick.part.json"
    tmp.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    tmp.replace(d / "quick.json")
    log(f"quick look: first serve {res['start']}, last serve {res['end']} ({res['why']}) in {res['seconds']:.0f} s",
        flush=True)
    return res


if __name__ == "__main__":
    run(sys.argv[1])
