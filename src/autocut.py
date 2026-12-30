"""Automatic cut of one match: raw GoPro chapters, one video file, or a YouTube link in; points-only video out.

    python autocut.py CHAPTER_DIR [--id 3290] [--start SECONDS] [--t2 0.19] [--out path.mp4] [--no-render]
    python autocut.py https://www.youtube.com/watch?v=x1xkfmg2Q9w   -> match id yt_x1xkfmg2Q9w
    python autocut.py "D:/videos/some match.mp4"                                     -> match id some_match

Input: a folder of GoPro chapters (stitched by file name), a single video file (.mp4/.mov/...; remuxed, never
modified), or a URL (downloaded by fetch_url.py into work/url/<video id>/, then used like a file).

Steps (each one is skipped if its output already exists, so a re-run with --start is quick):
 0. fetch_url.py  (URL input only) download <= 1080p mp4 with yt-dlp
 1. prepare.py    stitch GX??<id>.MP4 by file name (stream copy) or take the one file + 16 kHz wav + 640x360 proxy
 2. features.py   audio strike onsets + court pixel motion
 3. people.py     YOLO player boxes (the slow step, ~20-40 min per match on the RTX 4060)
 4. detect        bin features + production model work/model_v3_all.pkl -> list of points
 5. review aids   output/<id>/points.csv, start_check.jpg (thumbnails of the first detected points with times)
 6. render        each point re-encoded (NVENC) from the stitched file, then joined -> output/<id>/<id>_points.mp4

Match start: the automatic warm-up guess often fails (it returned 0 s on 3207/3268). Look at start_check.jpg,
then re-run with --start <seconds of the first real point minus a few seconds>. Points before it are dropped.
"""
import argparse
import csv
import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
from fetch_url import FetchError, fetch, is_url, match_id, video_id_offline
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)

from local_config import LABELLED_MATCHES  # noqa: E402
from safe_write import concat_line, concat_paths  # noqa: E402
LABELLED = set(LABELLED_MATCHES)   # ids with hand-edit ground truth on this PC (local.json); none in a shared copy
# Boundaries after the user's review of the 3268 cut (2026-11-11): starts were ~0.65 s later than his (median) and ends
# often too early to see whether the last ball landed in. Calibrated on the holdout cuts of 3207+3268:
# start = serve strike - 1.75 s (was ~1.0), end = last strike + 1.45 s (was ~0.45).
PRE, POST = 1.75, 2.0   # POST raised 1.45 -> 2.0 after the user's v2 review ("many still cut too short")
RESTART_DB = float(os.environ.get("RESTART_DB", 18))
END_POST = {"low": 3.0, "medium": POST, "high": 1.2}   # --end: seconds kept after the last strike
PRE_LOW = 4.0           # --start low: a few ball bounces before the toss (the user: new server's first point)
# v6 (2026-11-12): when pose saw the serve, start relative to it. The user's own cuts of all 4 matches (pose on his clips):
# serve - his start = 1.2-1.6 s on ordinary points (median per match), 3.1-4.1 s on a new server's first point.
LEAD_SERVE, LEAD_SERVE_NEW = 1.4, 3.5
# v6 tried "an end never comes sooner than 1 s after the last strike the detector kept" (for 3268 points 8 / 49, cut
# 3-4 s early). Off: the last kept "strike" is usually a ball hit back after the point, and the ball end model is
# right to end before it. Ends within 1 s of the user's: 3268 87 % without vs 73 % with; 3207 73 % vs 47 %.
MIN_POST = None
NEW_GAME_GAP = 50.0     # serve-to-serve gap that marks a new game (the user's edits: median 29-37 s, 85th pct 45-65 s)
WARMUP_MARGIN = 120.0     # s analysed before an early-found match start (neighbours for the fault / new-game rules)
SAME_SIDE_GAP = 20.0    # serve-to-serve seconds; same-side consecutive kept points are always >= 24.6 s apart
# strike-time gap to the next point / strike span of the short one. Tested as clip gap < 10 s and clip length <= 4 s
# with the frozen model's rolls (pre 0.98 + post 0.45), i.e. strike gap < 11.4 s, strike span <= 2.6 s.
FAULT_GAP, FAULT_SPAN = 11.4, 2.6


def sh(args, env=None, log=None):
    print(">", " ".join(map(str, args))[:200], flush=True)
    at = os.path.getsize(log.name) if log else 0
    try:
        subprocess.run(list(map(str, args)), check=True, env=env, cwd=SRC, stdout=log,
                       stderr=subprocess.STDOUT if log else None)
    except subprocess.CalledProcessError as ex:
        if log:
            why_stopped(log.name, at, ex.returncode)
        raise


def why_stopped(logfile, at, rc):
    """A step that writes to autocut.log failed: its reason on our own output, which is what the app reads (2026-12-29: the
    card said only "Traceback (most recent call last):"). Its own message (sys.exit) ends the cut: trying again can't help."""
    with open(logfile, "rb") as fh:
        fh.seek(at)
        lines = [x.strip() for x in fh.read().decode("utf-8", "replace").splitlines() if x.strip()]
    text = "\n".join(lines)
    if re.search(r"No space left on device|WinError 112|not enough space on the disk", text, re.I):
        sys.exit("ERROR: The disk is full. Free some space, then press Try again: finished steps are kept.")
    last = lines[-1] if lines else ""
    if rc == 1 and last and not re.match(r"[\w.]+(Error|Exception|File|Interrupt|Exit)(:|$)", last) and "Traceback" not in text:
        sys.exit("ERROR: " + last[:400])
    if last:
        print(last[:400], flush=True)


def moves_unfinished(work):
    """The camera-move step still has to run: never done, or Bweh was closed while it fitted the courts (moves found, but
    no court for each stretch; before 2026-12-29 the moves were noted first)."""
    f = work / "camera_moves.json"
    try:
        return not f.exists() or (len(json.loads(f.read_text()).get("stretches") or []) > 1
                                  and not (work / "court_segments.json").exists())
    except (OSError, ValueError):
        return True


def merge(points, gap=0.3):
    out = []
    for s, e, p in sorted(points):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e); out[-1][2] = max(out[-1][2], p)
        else:
            out.append([s, e, p])
    return out


def start_sheet(proxy, pts, path, n=32):
    import cv2
    cap = cv2.VideoCapture(str(proxy))
    tiles = []
    for i, (s, e, p) in enumerate(pts[:n]):
        cap.set(cv2.CAP_PROP_POS_MSEC, (s + 1.5) * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.resize(f, (320, 180))
        cv2.rectangle(f, (0, 160), (320, 180), (0, 0, 0), -1)
        cv2.putText(f, f"#{i + 1}  {s:.0f}s ({time.strftime('%H:%M:%S', time.gmtime(s))})  p={p:.2f}", (4, 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(f)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


ALL_GROUPS = []   # every strike group with its confidence, also those below the threshold (cutfix2 "nobody served")
DUMP = {}     # AUTOCUT_DUMP=path: pickle the pipeline stages (diagnosis / offline A/B of cut rules)


def predict_groups(model, m, gap_in):
    """detect_v3.predict, but a group that opens with a lone serve (1-2 strikes), then a pause of >= gap_in s,
    then play again, starts at the strike after the pause: the lone serve was a fault or let (seen at 4:11 of the
    3268 v2 cut: fault and second serve in one clip). Rally strikes come ~1-1.5 s apart."""
    import numpy as np
    cfg = model["cfg"]
    p1 = np.zeros(len(m.t))
    p1[m.after] = model["s1"].predict_proba(m.F[m.after])[:, 1]
    gr = m.groups(p1, m.after, cfg)
    G, gs, ge = m.group_table(gr, p1)
    if not len(G):
        return []
    p2 = model["s2"].predict_proba(G)[:, 1]
    ALL_GROUPS[:] = [(float(a), float(b), float(c)) for a, b, c in zip(gs, ge, p2)]   # any confidence (cutfix2)
    out = []
    for g, s, e, p in zip(gr, gs, ge, p2):
        if p <= model["T2"]["f1"]:
            continue
        t, pr = m.t[g], m.prom[g]
        if gap_in > 0 and len(t) >= 3:
            # restart = a loud strike (>= RESTART_DB) after >= gap_in s of silence, within the first 12 s of the clip,
            # with a loud strike (the first serve) before it. Start at the LAST such restart.
            d = np.diff(t)
            for k in range(1, len(t)):
                if t[k] - t[0] > 12:
                    break
                if d[k - 1] >= gap_in and pr[k] >= RESTART_DB and (pr[:k] >= RESTART_DB).any():
                    s = t[k]
        out.append((float(s), float(e), float(p)))
    return out


# Cut fix (2026-11-24, the user's review of 3274: long tails, faults left in front of a second serve): cutfix.py +
# the end model curves from ball_cut. --cut-fix / --no-cut-fix override; CUT_FIX env = the default.
# Cut fix 2 (2026-11-23, the user's finished 3274 cut): cutfix2.py = nobody-served extras dropped, lasting dead ball ends,
# starts at a serve the strike test skipped, serve-led recovery of missed short points. --cut-fix2 / --no-cut-fix2.
CUT_FIX2 = os.environ.get("CUT_FIX2", "1") == "1"   # adopted 2026-11-23 (A/B: 3268 / 3272 / 3273 / 3274 better, 3207 unchanged)
CUT_FIX = os.environ.get("CUT_FIX", "1") == "1"   # adopted 2026-11-24 (A/B: 3272 + 3274 better, 3207 / 3268 / 3273 unchanged)
SPLIT_MERGED = os.environ.get("SPLIT_MERGED", "1") == "1"   # adopted 2026-11-17 (strong-serve test, 4-match A/B)


def split_merged(mid, spans, serve_info, ksides, min_len=12.0, min_after=6.0, still=0.15):
    """Two points heard as one strike group (3272: the user's clips 29 + 30 in one 22 s clip; coaching hits between
    them). In a long group, a later serve with the receiver standing still, from the other end or the same end's
    other side, starts a new point: split there. Returns (spans, serve_info, ksides, number of splits)."""
    import serve_pose as sp
    long_ = [(s, e) for s, e, p in spans if e - s > min_len]
    if not long_:
        return spans, serve_info, ksides, 0
    sp.ensure(mid, [(s + min_after - 1.0, e) for s, e in long_])
    P = sp.Pose(mid)
    hits = P.hits[:, 0] if P.hits is not None and len(P.hits) else np.array([])
    out_s, out_i, out_k, n = [], [], [], 0
    for k, (s, e, p) in enumerate(spans):
        info = serve_info[k]
        cut = None
        if e - s > min_len and info and info.get("first_t") is not None and info.get("end"):
            f_end, f_side = info["end"], info.get("side")
            for x in sp.serve_events(P, s + min_after - 1.0, e):
                t, end, xx = float(x[0]), x[1], x[2]
                if t - info["first_t"] < min_after or t > e - 1.0:
                    continue
                side = {1: "deuce", -1: "ad"}.get(sp.side_of(end, xx))
                if not (end != f_end or (side and f_side and side != f_side)):
                    continue
                rm = sp.receiver_move(P, t, end, xx)
                # a real serve: a long clear arm-up (>= 5 frames, score >= 1.0) by a server who stood still before it
                # (3272 clip 29/30: 10 frames, 1.08, moved 0.03; the 3207 false splits: 1-3 frames, <= 0.97)
                strong = int(x[4]) >= 5 and float(x[3]) >= 1.0 and np.isfinite(float(x[5])) and float(x[5]) <= 0.1
                if strong and np.isfinite(rm) and rm <= still:
                    cut = (t, end, side, float(x[3]))
                    break
        if cut is None:
            out_s.append((s, e, p)); out_i.append(info); out_k.append(ksides[k])
            continue
        t = cut[0]
        before = hits[(hits > s) & (hits < t - 3.0)]
        e1 = float(before.max()) if len(before) else t - 3.0
        out_s += [(s, max(s + 1.0, e1), p), (t, e, p)]
        out_i += [info, {"new_game": None, "reserve_t": None, "first_t": t, "end": cut[1], "side": cut[2],
                         "events": [(t, cut[1], cut[3])], "split": True}]
        out_k += [ksides[k], 0]
        n += 1
    return out_s, out_i, out_k, n


def render(stitched, pts, out, tmp):
    tmp.mkdir(parents=True, exist_ok=True)
    lst = []
    import straighten
    mid = Path(stitched).stem.replace("match_", "", 1)
    if not (ROOT / "work" / mid / "straighten.json").exists():
        try:
            print("measuring camera tilt (straighten.py)...", flush=True)
            straighten.measure(mid, log=lambda m: print(m, flush=True))
        except Exception as ex:  # noqa: BLE001  (never stop a render over this)
            print(f"tilt not measured: {ex}", flush=True)
    cap = gpu.fps_cap(stitched)                    # a 120 fps recording makes a 60 fps video
    names = []
    for s, e, _ in pts:
        vf = straighten.vf(mid, s)                 # tilted camera stretch: rotated + zoomed (straighten.py), else None
        tag = "" if vf is None else f"_r{straighten.roll_at(mid, s):+.1f}{straighten.style(mid)[0]}"
        names.append((vf, tmp / f"seg_{s:09.2f}_{e:09.2f}{tag}.mp4"))   # keyed by time, so re-runs with other points never reuse stale ones
    from review import whole_clips
    whole = whole_clips([(seg, e - s) for (_, seg), (s, e, _) in zip(names, pts) if seg.exists()])
    for (vf, seg), (s, e, _) in zip(names, pts):
        if seg not in whole:
            # NVENC needs a newer NVIDIA driver (>= 610) than this PC has; libx264 with CUDA decode runs ~4x real time
            sh(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *gpu.hw(), "-ss", f"{s:.3f}", "-i", stitched,
                "-t", f"{e - s:.3f}", "-map", "0:v:0", "-map", "0:a:0", *(["-vf", vf] if vf else []),
                *cap, "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-ar", "48000", "-avoid_negative_ts", "make_zero", seg.with_suffix(".tmp.mp4")])
            seg.with_suffix(".tmp.mp4").replace(seg)
        lst.append(concat_line(seg))
    (tmp / "concat.txt").write_text("".join(lst), encoding="utf-8")
    sh(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", tmp / "concat.txt",
        "-c", "copy", "-movflags", "+faststart", out])
    # real segment lengths (each is ~0.03 s longer than end - start), so the review list stays in sync with the video
    try:
        import json as _json
        from review import seg_durations
        segs = concat_paths(lst)
        Path(str(out) + ".offsets.json").write_text(_json.dumps({"names": [p.name for p in segs],
                                                                "durations": seg_durations(segs)}))
    except Exception as ex:  # noqa: BLE001
        print("could not save segment durations:", ex, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters", metavar="INPUT", help="folder of GoPro chapters, a video file, or a URL")
    ap.add_argument("--id", help="GoPro recording number (default: the only one in the folder)")
    ap.add_argument("--start", type=float, help="confirmed match start (s); points before it are dropped")
    ap.add_argument("--t2", type=float, default=0.19, help="point threshold (median of the 4-match LOMO choices)")
    ap.add_argument("--model", type=Path, default=ROOT / "work" / "model_v3_all.pkl")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--pre", type=float, default=PRE, help="seconds kept before the first strike (serve)")
    ap.add_argument("--post", type=float, default=POST, help="seconds kept after the last strike")
    ap.add_argument("--start-new-game", choices=["low", "high"], default="low",
                    help="first point of a game: low = from the ball bounces before the serve, high = at the toss")
    ap.add_argument("--start-other", choices=["low", "high"], default="high", help="every other point")
    ap.add_argument("--end", choices=["low", "medium", "high"], default="medium",
                    help="low = keep more after the last shot (catches every ending, some dead time); high = shorter")
    ap.add_argument("--no-ball", action="store_true", help="audio-only point ends (skip ball tracking)")
    ap.add_argument("--no-pose", action="store_true",
                    help="skip serve detection by pose (used for new-game starts and fault + second serve in one clip)")
    ap.add_argument("--keep-faults", action="store_true", help="keep first-serve faults / lets (DESIGN.md setting)")
    ap.add_argument("--legacy-cut", action="store_true", help="v5 rules (no pose veto on the fault rule, strike-based "
                    "starts, no minimum post-roll)")
    ap.add_argument("--cut-fix", dest="cut_fix", action="store_true", default=None,
                    help="2026-11-24 fixes: end at the first dead ball, cut a fault before a second serve (cutfix.py)")
    ap.add_argument("--no-cut-fix", dest="cut_fix", action="store_false", help="the cut rules before 2026-11-24")
    ap.add_argument("--cut-fix2", dest="cut_fix2", action="store_true", default=None,
                    help="2026-11-23 fixes from the user's 3274 cut (cutfix2.py): drop clips nobody served, end at a lasting "
                         "dead ball, start at a skipped serve, find short points the sound missed")
    ap.add_argument("--no-cut-fix2", dest="cut_fix2", action="store_false", help="without the 2026-11-23 fixes")
    ap.add_argument("--skip-warmup", action="store_true",
                    help="looking for the match start (the app's first job): find it from the players first and only "
                         "analyse (pose, ball) candidates from shortly before it; earlier ones are listed unanalysed")
    ap.add_argument("--more-points", action="store_true",
                    help="Find more points (slower): track the players in the odd gaps between clips (vcut.cut_gaps)")
    ap.add_argument("--no-gap-scan", action="store_true", help="skip the pose scan for points the audio missed")
    ap.add_argument("--full-pose-fps", type=float, default=None,
                    help="pose over the whole match at this many frames/s before cutting (default BWEH_FULL_POSE_FPS / "
                         "serve_pose.FULL_POSE_FPS); 0 = only around candidate points and flagged gaps")
    ap.add_argument("--no-full-pose", action="store_true", help="same as --full-pose-fps 0")
    ap.add_argument("--tag", help="write points_<tag>.csv / <id>_points_<tag>.mp4 and leave points.csv alone "
                    "(e.g. a test cut of a match that is being scored)")
    ap.add_argument("--trim-fault-gap", type=float, default=0.0,
                    help="split off a lone serve followed by a pause >= this many s at a point's start (0 = off)")
    ap.add_argument("--get-recording", action="store_true",
                    help="only make the app's full-size copy of the video (match_<id>.mp4) again from the original, "
                         "then stop: no cutting (Library: Get the full recording back)")
    ap.add_argument("--allow-playlist", action="store_true", help="URL input: use the first video of a playlist link")
    ap.add_argument("--max-height", type=int, default=1080, help="URL input: download at most this resolution")
    ap.add_argument("--print-id", action="store_true", help="only print the match id this input maps to, then exit")
    a = ap.parse_args()
    if a.cut_fix is None:
        a.cut_fix = CUT_FIX and not a.legacy_cut
    if a.cut_fix2 is None:
        a.cut_fix2 = CUT_FIX2 and a.cut_fix
    try:
        src = resolve_input(a)
    except FetchError as e:
        sys.exit("ERROR: " + " ".join(str(e).split()))     # one line: the app reads only that one
    mid = src["mid"]
    if a.print_id:
        print(mid)
        return
    env = dict(os.environ, MATCH=mid, FOOTAGE_DIR=str(src["folder"]))
    if src["file"]:
        env.update(SOURCE_FILE=str(src["file"]), SOURCE_LINK="1" if src["kind"] == "url" else "0")
    if src.get("list"):
        env["SOURCE_LIST"] = str(src["list"])
    work, outdir = ROOT / "work" / mid, ROOT / "output" / mid
    if os.environ.get("AUTOCUT_OUT_ROOT"):     # A/B runs: write points_<tag>.csv / logs to a scratch folder, not output/<id>
        outdir = Path(os.environ["AUTOCUT_OUT_ROOT"]) / mid
    work.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    if src["kind"] != "folder":
        (work / "source.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in src.items()
                                                      if k != "info"} | {"info": src.get("info")}, indent=1),
                                          encoding="utf-8")
    print(f"match id {mid} ({src['kind']}: {src.get('title') or src['input']})", flush=True)
    if a.get_recording:
        ensure_stitched(a, src, env, work / f"match_{mid}.mp4", work)
        print("full recording ready", flush=True)
        return
    t0 = time.time()
    with open(outdir / "autocut.log", "a") as log:
        if not (work / "raw_proxy.mp4").exists():
            sh([sys.executable, "prepare.py"], env, log)
        if not (work / "motion.npy").exists():
            sh([sys.executable, "features.py"], env, log)
        if not (work / "people.npy").exists():
            sh([sys.executable, "people.py"], env, log)
        if not (work / "bins.npz").exists():
            sh([sys.executable, "-c", "import detect; detect.bin_features()"], env, log)
    print(f"features ready ({time.time() - t0:.0f}s)", flush=True)
    if not a.legacy_cut and not a.no_pose and not a.keep_faults:      # pose + court read the full-size video
        ensure_stitched(a, src, env, work / f"match_{mid}.mp4", work)
    # camera bumped / knocked over: find the moves before pose and ball tracking need the court (cached)
    if moves_unfinished(work) and (work / "raw_proxy.mp4").exists():
        try:
            import camera_moves
            print("checking whether the camera moved...", flush=True)
            camera_moves.run(mid, log=lambda m: print(m, flush=True))
        except Exception as ex:  # noqa: BLE001  (never stop a cut over this)
            print(f"camera move check skipped: {ex}", flush=True)
    # 2026-12-05: when the strike sounds do not separate rallies from gaps (a distant microphone at a busy venue hears
    # the neighbouring courts all the time), cut from the players' movement on our court instead (vcut.py). Recordings
    # whose sound separates well (every labelled one) keep the path below unchanged.
    if not a.legacy_cut and not a.no_pose and not a.keep_faults:
        try:
            import vcut
            path, sep, why = vcut.choose(mid)
            print(f"cut from: {'players on court (vision)' if path == 'vision' else 'strike sounds'} - {why}", flush=True)
        except Exception as ex:  # noqa: BLE001  (never stop a cut over this check)
            path = "sound"
            print(f"cut path check skipped: {ex!r}", flush=True)
        if path == "vision":
            vision_cut(a, mid, src, env, work, outdir, t0)
            return

    # 2026-11-28: full-match pose before cutting, so new matches get the pose coverage the labelled matches had from
    # earlier labelling runs. Off by default (cold A/B: no net gain; history "pose coverage for new matches"). Pose input only.
    if not a.legacy_cut and not a.no_pose and not a.keep_faults and not a.no_full_pose:
        try:
            import serve_pose as sp
            if a.full_pose_fps is not None:
                os.environ["BWEH_FULL_POSE_FPS"] = str(a.full_pose_fps)
            step = sp.full_step()
            if step:
                import serve_cut
                serve_cut.ensure_court(mid)
                n_f, dt = sp.ensure_full(mid, step, t0=max(0.0, (a.start or 0.0) - 30.0))
                print(f"full-match pose: {n_f} frames in {dt / 60:.1f} min", flush=True)
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this optional step)
            print(f"full-match pose skipped: {ex!r}", flush=True)
    sys.path.insert(0, str(SRC))
    from detect_v3 import Match, predict
    model = pickle.loads(a.model.read_bytes())
    model["T2"]["f1"] = a.t2
    model["pre"] = model["post"] = 0.0          # predict raw strike spans; boundaries are set below
    m = Match(mid, model["cfg"], labels=False, start=a.start)
    spans = sorted(predict_groups(model, m, a.trim_fault_gap))
    raw_starts = [s[0] for s in spans]          # for the automatic match start (match_start.py)
    # 2026-12-06: the gate above can be fooled (a busy venue's strike sounds come in bursts); when the sound path finds
    # far too few points for the footage, cut from the players on court instead. The user's matches never trigger it.
    if not a.legacy_cut and not a.no_pose and not a.keep_faults:
        try:
            import vcut
            t_s = a.start or 0.0
            import numpy as _np
            mins = (float(_np.load(work / "hits.npy")[-1, 0]) - t_s) / 60
            why = vcut.too_few(sum(1 for x in spans if x[0] >= t_s), mins)
        except Exception as ex:  # noqa: BLE001  (never stop a cut over this check)
            why = ""
            print(f"too-few-points check skipped: {ex!r}", flush=True)
        if why:
            print(f"cut from: players on court (vision) - {why}", flush=True)
            vision_cut(a, mid, src, env, work, outdir, t0)
            return
    DUMP["spans_raw"] = list(spans)
    # The user 2026-12-02: don't spend the slow steps on the warm-up. The start comes from player positions only, so it
    # is found here, before pose and ball tracking; with a confident answer, candidates more than WARMUP_MARGIN s before
    # it are not analysed (they stay in the list, unanalysed, so a different start can still be picked).
    early_r, skipped = None, []
    if a.skip_warmup and not a.start and not a.tag:
        try:
            import match_start
            import serve_cut
            serve_cut.ensure_court(mid)     # 3277 (2026-12-10): a new match has no court.json yet at this point, so
            early_r = match_start.find(mid, raw_starts)     # the start check failed and that failure was reused below
            if early_r.get("serve") is not None and early_r.get("confident"):
                cut_t = early_r["serve"] - WARMUP_MARGIN
                skipped = [x for x in spans if x[0] < cut_t]
                spans = [x for x in spans if x[0] >= cut_t]
                print(f"match start found early ({early_r['serve']:.0f}s): {len(skipped)} warm-up candidates before "
                      f"{cut_t:.0f}s not analysed", flush=True)
            else:
                import quick                    # answered in the Quick questions, else the quick look's guess
                q = quick.start_hint(mid)
                if q is not None:
                    cut_t = q - WARMUP_MARGIN
                    skipped, spans = [x for x in spans if x[0] < cut_t], [x for x in spans if x[0] >= cut_t]
                    print(f"match start from the quick look ({q:.0f}s): {len(skipped)} candidates before "
                          f"{cut_t:.0f}s not analysed", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"early match start skipped: {ex!r}", flush=True)
            early_r = None
    # Hindsight fault/let rule (the user 2026-11-11: "a serve followed by another serve to me = a fault or let").
    # A short span followed by the next one within FAULT_GAP s is dropped. The user's own kept points are never closer
    # than 10.2 s apart (462 gaps over 4 matches).
    n_faults = 0
    # v6: pose on every candidate first, so the fault rule can ask it. A short point followed quickly by the next one
    # (an ace, a return error) looked like a fault to the timing rules; a fault is followed by a re-serve from the
    # SAME end and side. 4 of the 6 points v5 missed on 3268 were real points thrown out this way.
    pose_all = None
    if not a.legacy_cut and not a.no_pose and not a.keep_faults:
        import serve_cut
        if serve_cut.available():
            print("serve detection by pose (all candidate points, first 8 s)...", flush=True)
            pose_all = serve_cut.analyze(mid, spans, a.pre)
    if not a.keep_faults:
        # (1) same serving side as the next point, served < SAME_SIDE_GAP s earlier: a fault or let (the user: two serves
        #     from the same position in a row). Validated on the user's 4 edits: 410 of 431 consecutive kept points
        #     alternate side, and the same-side ones are always >= 24.6 s apart serve-to-serve.
        from serve_side import load_people, side_at
        pp = load_people(mid)
        sides = [side_at(pp, s) for s, e, p in spans]
        keep, keep_idx, n_vetoed = [], [], 0
        for k, x in enumerate(spans):
            nxt = spans[k + 1] if k + 1 < len(spans) else None
            same_side = nxt is not None and sides[k] != 0 and sides[k] == sides[k + 1] and nxt[0] - x[0] < SAME_SIDE_GAP
            # (2) fallback when the side is unknown: a short span followed closely by the next point
            short_close = nxt is not None and nxt[0] - x[1] < FAULT_GAP and x[1] - x[0] <= FAULT_SPAN
            if (same_side or short_close) and pose_all is not None:
                a_, b_ = pose_all[k], pose_all[k + 1] if nxt is not None else None
                if a_ and b_ and a_.get("end") and b_.get("end") and a_.get("side") and b_.get("side"):
                    # pose saw both serves: only a re-serve from the same end and side is a fault / let
                    if a_["end"] != b_["end"] or a_["side"] != b_["side"]:
                        same_side = short_close = False
                        n_vetoed += 1
            if same_side or short_close:
                n_faults += 1
                DUMP.setdefault("dropped_fault", []).append((x, bool(same_side), bool(short_close)))
            else:
                keep.append(x)
                keep_idx.append(k)
        spans = keep
    # Cut aggressiveness (DESIGN.md, the user 2026-11-12). A new game = the same serving side twice in a row (a game with
    # an odd number of points) or a long serve-to-serve gap (changeover / new server). Even-length games with a quick
    # turnover are missed until the server's end (near/far) is detected from the ball or pose.
    post = a.post if a.end == "medium" else END_POST[a.end]
    try:
        from serve_side import load_people, side_at
        pp = load_people(mid)
        ksides = [side_at(pp, s) for s, e, p in spans]
    except Exception:
        ksides = [0] * len(spans)
    # Serve detection by pose (serve_cut.py): game starts, and a fault + second serve left inside one clip, which
    # The user wants cut: the point then starts at the second serve. Runs before the ball step (ball windows use the new start).
    serve_info = [None] * len(spans)
    if pose_all is not None and not a.keep_faults:
        print(f"fault rule: {n_vetoed} short points kept because pose saw a serve from another end or side next",
              flush=True)
        serve_info = [pose_all[k] for k in keep_idx]
        # new_game flags compare neighbouring points: recompute them on the kept points only
        import serve_cut
        serve_info = serve_cut.analyze(mid, spans, a.pre, log=lambda *x, **y: None)
        for k, info in enumerate(serve_info):         # a fault + second serve inside the clip: start at the 2nd
            if info and info["reserve_t"] and info["reserve_t"] > spans[k][0] + 2.0:
                spans[k] = (info["reserve_t"], max(spans[k][1], info["reserve_t"] + 1.0), spans[k][2])
                info["first_t"] = info["reserve_t"]
                n_faults += 1
    elif not a.no_pose:
        import serve_cut
        if serve_cut.available():
            print("serve detection by pose (first 8 s of each point)...", flush=True)
            serve_info = serve_cut.analyze(mid, spans, a.pre)
            if not a.keep_faults:
                for k, info in enumerate(serve_info):
                    if info and info["reserve_t"] and info["reserve_t"] > spans[k][0] + 2.0:
                        spans[k] = (info["reserve_t"], max(spans[k][1], info["reserve_t"] + 1.0), spans[k][2])
                        n_faults += 1
    if SPLIT_MERGED and not a.no_pose and serve_info and any(serve_info):
        spans, serve_info, ksides, n_split = split_merged(mid, spans, serve_info, ksides)
        print(f"merged points split at a second serve: {n_split}", flush=True)
    DUMP["spans_kept"], DUMP["serve_info"] = list(spans), list(serve_info)
    ends = [None] * len(spans)
    end_curves = []
    if not a.no_ball:
        import ball_cut
        if ball_cut.available():
            print("ball tracking inside each point (ends)...", flush=True)
            ends, curves = ball_cut.ball_ends(mid, work / f"match_{mid}.mp4", spans, a.end, return_curves=True)
            end_curves = [(spans[k][0], c) for k, c in enumerate(curves) if c is not None]
            print(f"ball end used on {sum(x is not None for x in ends)}/{len(spans)} points", flush=True)
    end_of = [ends[k] if ends[k] is not None else spans[k][1] + post for k in range(len(spans))]
    dbg_end = [(spans[k][0], spans[k][1], ends[k]) for k in range(len(spans))]       # for diag: strike end, ball end
    if not a.legacy_cut and MIN_POST is not None:
        end_of = [max(x, spans[k][1] + MIN_POST) for k, x in enumerate(end_of)]
    for k in range(len(spans) - 1):        # a split: the first point ends before the second one's serve
        if serve_info[k + 1] and serve_info[k + 1].get("split"):
            end_of[k] = max(spans[k][0] + 1.0, min(end_of[k], spans[k + 1][0] - LEAD_SERVE - 0.4))
    out_pts, n_new = [], 0
    for k, (s, e, p) in enumerate(spans):
        new_game = k == 0 or s - spans[k - 1][0] > NEW_GAME_GAP or (ksides[k] != 0 and ksides[k] == ksides[k - 1])
        if serve_info[k] and serve_info[k]["new_game"] is not None:      # pose knows better when it saw the serve
            new_game = serve_info[k]["new_game"]
        n_new += new_game
        pre = PRE_LOW if (a.start_new_game if new_game else a.start_other) == "low" else a.pre
        if k and pre > a.pre:          # never reach back into the previous point
            pre = max(a.pre, min(pre, s - end_of[k - 1] - 0.3))
        start = s - pre
        fs = serve_info[k]["first_t"] if serve_info[k] else None
        if not a.legacy_cut and serve_info[k] and serve_info[k].get("events"):
            # the serve near the first strike heard: among pose events from 1 s before it, the clearest arm-up within
            # 2 s of the earliest (serve_pose.first_serve's rule, restricted to that range)
            # (3268 clip 35: a far player's arm 1-3 s before the first strike; clip 67: an arm-up after the point
            # ended) -> from 0.5 s before the first strike to 1 s before the end, serve_pose's first_serve rule
            evs = [x for x in serve_info[k]["events"] if s - 0.5 <= x[0] <= min(s + 6.0, end_of[k] - 1.0)]
            fs = max((x for x in evs if x[0] - evs[0][0] <= 2.0), key=lambda x: x[2])[0] if evs else None
        # the serve comes at or after the first strike heard (bounces come before it); a "serve" more than 1 s
        # before the first strike was another player's raised arm (3268 clip 35: far player 3 s early)
        if not a.legacy_cut and fs is not None and s - 0.5 <= fs <= min(s + 6.0, end_of[k] - 1.0):
            # v6: pose saw the serve: the user's own lead-in before it (bounces before the toss only on a new server)
            lead = LEAD_SERVE_NEW if (new_game and a.start_new_game == "low") else LEAD_SERVE
            start = fs - lead
            if k:
                start = max(start, end_of[k - 1] + 0.3)
        out_pts.append((start, end_of[k], p))
    DUMP["ends"], DUMP["end_curves"], DUMP["out_pts"] = list(ends), list(end_curves), list(out_pts)
    pts = merge(out_pts)
    # keep the clip that contains the picked start too: as a game's first point it gets the lead-in and can begin a
    # few seconds before the picked start (3268 cold run 2026-11-28: the user's first point was dropped)
    pts = [p for p in pts if p[0] >= (a.start or 0) - 1 or p[0] < (a.start or 0) < p[1] - 1.0]
    pts = [[max(0.0, float(s)), float(e), float(p)] for s, e, p in pts]
    if not a.legacy_cut and not a.no_pose and not a.no_gap_scan:
        # v6: points with (almost) no sound. Ask the score logic where a point must be missing, scan only there.
        try:
            import serve_cut
            import gap_scan
            from serve_side import load_people, side_at
            pp = load_people(mid)
            info = serve_cut.analyze(mid, [(s0 + LEAD_SERVE, e0, p0) for s0, e0, p0 in pts], LEAD_SERVE,
                                     log=lambda *x, **y: None)
            proxy = [{1: "deuce", -1: "ad"}.get(side_at(pp, s0 + LEAD_SERVE)) for s0, e0, p0 in pts]
            pts, rep = gap_scan.recover(mid, work / f"match_{mid}.mp4", pts, info, proxy, LEAD_SERVE, a.end)
            for line in rep:
                print("  " + line, flush=True)
            pts = [[float(s0), float(e0), float(p0)] for s0, e0, p0 in merge(pts)]
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this optional step)
            print(f"missed-point scan skipped: {ex!r}", flush=True)
    DUMP["pts_gapscan"] = [list(p) for p in pts]
    if a.cut_fix and not a.no_pose and not a.keep_faults:
        try:
            import cutfix
            pts, rep = cutfix.refine(mid, pts, end_curves, a.end)
            for line in rep:
                print("  " + line, flush=True)
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this optional step)
            print(f"cut fix skipped: {ex!r}", flush=True)
    if a.cut_fix2 and not a.no_pose and not a.keep_faults:
        try:
            import cutfix2
            pts, rep = cutfix2.refine(mid, pts, end_curves, np.array(ALL_GROUPS).reshape(-1, 3), a.end)
            import cutfix3       # 2026-12-03, every part off by default (CUTFIX3_* env switches)
            if cutfix3.enabled():
                pts, rep3 = cutfix3.refine(mid, pts, DUMP.get("dropped_fault", []), LEAD_SERVE, post)
                rep += rep3
            if cutfix2.GAPSCAN and not a.no_gap_scan:
                pts, rep2 = cutfix2.recover(mid, work / f"match_{mid}.mp4", pts, LEAD_SERVE, a.end)
                rep += rep2
            for line in rep:
                print("  " + line, flush=True)
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this optional step)
            print(f"cut fix 2 skipped: {ex!r}", flush=True)
    if os.environ.get("CUTFIX3_VISEND") == "1" and not a.no_pose and not a.keep_faults:   # 2026-12-03, off by default
        try:
            import cutfix3
            pts, rep = cutfix3.vis_ends(mid, pts)
            for line in rep:
                print("  " + line, flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"visual end skipped: {ex!r}", flush=True)
    import rally_on
    if rally_on.ON and not a.no_pose and not a.legacy_cut and pts:       # 2026-12-28
        try:
            pts, rep = rally_on.extend(mid, pts)
            for line in rep:
                print("  " + line, flush=True)
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this optional step)
            print(f"rally still on: not checked: {ex!r}", flush=True)
    import vcut as _vc
    if a.more_points and not _vc.ADD_ON and a.no_render and not a.start and not a.tag:
        # first pass (looking for the match start, nothing rendered): the cut from the start picked next re-runs this
        # step over the same gaps after the start, so here it would only cost time, partly on the warm-up (2026-12-23)
        print("find more points: after the match start is picked", flush=True)
        a.more_points = False
    if a.more_points and not _vc.ADD_ON:
        import gpu as _gpu
        if not (_gpu.torch_gpu() or _gpu.dml()):        # hours on the processor: not worth it there
            print("find more points: skipped (no graphics card)", flush=True)
            a.more_points = False
    if (_vc.ADD_ON or a.more_points) and not a.no_pose and pts:   # 2026-12-22: points the sound missed (off by default)
        try:
            vcut = _vc
            # the setting tracks only the odd gaps between clips; CUT_VISION_ADD=1 (tests) the whole match
            vis = vcut.cut(mid, a.start) if _vc.ADD_ON else vcut.cut_gaps(
                mid, [w for w in vcut.gap_windows(pts) if a.start is None or w[1] > a.start])
            pts, added = vcut.add_missing([list(p) for p in pts], vis, lo=a.start)
            print(f"  vision additions: {len(added)} point(s) the sound missed, seen from the players' movement", flush=True)
        except Exception as ex:  # noqa: BLE001  (never lose the cut over this optional step)
            print(f"vision additions skipped: {ex!r}", flush=True)
    DUMP["pts_final"] = [list(p) for p in pts]
    if os.environ.get("AUTOCUT_DUMP"):
        Path(os.environ["AUTOCUT_DUMP"]).write_bytes(pickle.dumps(DUMP))
    pfile = outdir / (f"points_{a.tag}.csv" if a.tag else "points.csv")
    try:
        with open(work / f"end_debug{'_' + a.tag if a.tag else ''}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["span_start", "last_strike", "ball_end"])
            w.writerows([[f"{x:.2f}", f"{y:.2f}", "" if z is None else f"{z:.2f}"] for x, y, z in dbg_end])
    except Exception:  # noqa: BLE001
        pass
    if skipped:                                    # the warm-up candidates, as plain clips, for the start check list (after every other step)
        lim = pts[0][0] - 0.3 if pts else 1e9
        pts = [[s0 - a.pre, min(e0 + post, lim), p0] for s0, e0, p0 in skipped if s0 - a.pre < lim] + list(pts)
    with open(pfile, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["n", "start_s", "end_s", "dur_s", "confidence"])
        for i, (s, e, p) in enumerate(pts):
            w.writerow([i + 1, f"{s:.2f}", f"{e:.2f}", f"{e - s:.2f}", f"{p:.3f}"])
    if not pts:
        sys.exit("ERROR: No points found in this video. Check that the camera shows the whole court and that people are playing.")
    start_sheet(work / "raw_proxy.mp4", pts, outdir / (f"start_check_{a.tag}.jpg" if a.tag else "start_check.jpg"))
    total = sum(e - s for s, e, _ in pts)
    if not a.start and not a.tag:
        # first pass (from 0): the match start from the warm-up -> the point holding that serve. Printed for the app,
        # which then carries on without asking (setting auto_start); nothing in this cut changes.
        try:
            import match_start
            r = early_r if early_r is not None and early_r.get("serve") is not None else match_start.find(mid, raw_starts)
            hit = [p for p in pts if r["serve"] is not None and p[1] > r["serve"]]
            (work / "auto_start.json").write_text(json.dumps(dict(r, start=hit[0][0] if hit else None), default=float,
                                                             indent=1))
            if hit and not r.get("confident"):      # a guess only: the app stops and asks (start pre-selected)
                print(f"Auto match start unsure: {hit[0][0]:.1f}s (confidence {r.get('confidence')}; {r['why']})",
                      flush=True)
            elif hit:
                print(f"Auto match start: {hit[0][0]:.1f}s (confidence {r.get('confidence')}; {r['why']})", flush=True)
            else:
                print(f"Auto match start: none ({r['why']})", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"Auto match start: none (error {ex})", flush=True)
    print(f"{len(pts)} points ({n_faults} faults/lets cut, {n_new} marked as a game's first point), {total / 60:.1f} min of play. Match-start guess {m.ms_guess:.0f}s, used {m.ms:.0f}s. "
          f"-> {pfile}, start_check.jpg", flush=True)
    stitched = work / f"match_{mid}.mp4"
    if not a.no_render:
        ensure_stitched(a, src, env, stitched, work)
        out = a.out or outdir / f"{mid}_points{'' if a.start is None else f'_from{a.start:.0f}s'}.mp4"
        if a.tag and not a.out:     # not *points*.mp4: the review window must keep using the cut its score belongs to
            out = outdir / f"{mid}_cut_{a.tag}.mp4"
        render(stitched, pts, out, outdir / "segments")
        print(f"rendered {out} ({time.time() - t0:.0f}s total)", flush=True)


def ensure_stitched(a, src, env, stitched, work):
    """The app's own full-size copy of the video (match_<id>.mp4), made again when it was removed (Free up space, or the
    old "Delete the downloaded video after cutting" setting, gone since 2026-12-24): re-cutting needs it before cutting
    (serve pose, court), rendering after (2026-12-18: a friend's re-cut crashed 4 times on "no stitched video")."""
    if stitched.exists():
        return
    if src["kind"] == "folder" and not list(Path(src["folder"]).glob(f"GX??{a.id or src['mid']}.MP4")):
        sys.exit(f"ERROR: The GoPro files of this match aren't in {src['folder']} any more, and the app's own joined "
                 f"copy was deleted. Put them back and try again.")
    if src["kind"] == "url" and not Path(src["file"]).exists():
        src["file"] = Path(fetch(src["url"], a.allow_playlist, a.max_height)["file"])
        env["SOURCE_FILE"] = str(src["file"])
    missing = [f for f in src.get("files") or [] if not Path(f).exists()]
    if missing:
        sys.exit(f"ERROR: {len(missing)} of this match's video files aren't there any more (e.g. {missing[0]}), and "
                 f"the app's own joined copy was deleted. Put them back and try again.")
    if src.get("file") and not Path(src["file"]).exists():
        sys.exit(f"ERROR: The original video {src['file']} isn't there any more, and the app's own copy was "
                 f"deleted. Put the video back (same name and folder) and try again.")
    print("the app's copy of the video was deleted: making it again", flush=True)
    sh([sys.executable, "prepare.py"], env)
    # the cut's times only fit the same recording: a missing chapter or a swapped file must not pass for it
    was, now = video_seconds(work / "raw_proxy.mp4"), video_seconds(stitched)
    if was and now and abs(was - now) > max(3.0, 0.001 * was):
        stitched.unlink()
        sys.exit(f"ERROR: The original video is now {now / 60:.1f} min long, but this match was cut from "
                 f"{was / 60:.1f} min: some of its files are missing or have changed, so the cut wouldn't fit it.")


def video_seconds(p):
    """Length of a video file in seconds (None if it can't be read)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def vision_cut(a, mid, src, env, work, outdir, t0):
    """The vision-first cut (vcut.py) with the same outputs as the sound path: points file, start sheet, automatic
    match start (first pass), render."""
    import vcut
    try:
        pts = [[float(s), float(e), float(p)] for s, e, p in vcut.cut(mid, a.start)]
    except RuntimeError as ex:
        if "court not found" in str(ex):          # four tries and "stopped with an error" before (2026-12-29)
            sys.exit("ERROR: No tennis court found in this video. Bweh needs one camera that stands still behind the court, with "
                     "the whole court in the picture.")
        raise
    serves = [s + vcut.LEAD for s, e, p in pts]
    pts = [p for p in pts if p[0] >= (a.start or 0) - 1 or p[0] < (a.start or 0) < p[1] - 1.0]
    pfile = outdir / (f"points_{a.tag}.csv" if a.tag else "points.csv")
    with open(pfile, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["n", "start_s", "end_s", "dur_s", "confidence"])
        for i, (s, e, p) in enumerate(pts):
            w.writerow([i + 1, f"{s:.2f}", f"{e:.2f}", f"{e - s:.2f}", f"{p:.3f}"])
    if not pts:
        sys.exit("ERROR: No points found in this video. Check that the camera shows the whole court and that people are playing.")
    start_sheet(work / "raw_proxy.mp4", pts, outdir / (f"start_check_{a.tag}.jpg" if a.tag else "start_check.jpg"))
    if not a.start and not a.tag:
        try:
            import match_start
            r = match_start.find(mid, serves)
            hit = [p for p in pts if r["serve"] is not None and p[1] > r["serve"]]
            (work / "auto_start.json").write_text(json.dumps(dict(r, start=hit[0][0] if hit else None), default=float,
                                                             indent=1))
            if hit and not r.get("confident"):
                print(f"Auto match start unsure: {hit[0][0]:.1f}s (confidence {r.get('confidence')}; {r['why']})",
                      flush=True)
            elif hit:
                print(f"Auto match start: {hit[0][0]:.1f}s (confidence {r.get('confidence')}; {r['why']})", flush=True)
            else:
                print(f"Auto match start: none ({r['why']})", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"Auto match start: none (error {ex})", flush=True)
    total = sum(e - s for s, e, _ in pts)
    # same summary line as the sound path (the app reads it); vision cut: no faults counted, no game starts marked
    print(f"{len(pts)} points (0 faults/lets cut, 0 marked as a game's first point), {total / 60:.1f} min of play. "
          f"Match-start guess 0s, used {a.start or 0:.0f}s. -> {pfile}, start_check.jpg (cut from the players on court)",
          flush=True)
    stitched = work / f"match_{mid}.mp4"
    if not a.no_render:
        ensure_stitched(a, src, env, stitched, work)
        out = a.out or outdir / f"{mid}_points{'' if a.start is None else f'_from{a.start:.0f}s'}.mp4"
        if a.tag and not a.out:
            out = outdir / f"{mid}_cut_{a.tag}.mp4"
        render(stitched, pts, out, outdir / "segments")
        print(f"rendered {out} ({time.time() - t0:.0f}s total)", flush=True)


def resolve_input(a):
    """What the positional input is: a URL (downloaded), one video file, or a folder of GoPro chapters.
    Returns dict(kind, input, mid, folder, file, ...)."""
    raw = str(a.chapters)
    if is_url(raw):
        if a.id:
            mid = a.id
        else:
            vid = video_id_offline(raw)
            mid = match_id(vid) if vid else None
        if a.print_id and mid:
            return {"kind": "url", "input": raw, "mid": mid, "folder": None, "file": None}
        info = fetch(raw, a.allow_playlist, a.max_height)
        f = Path(info["file"])
        return {"kind": "url", "input": raw, "url": info.get("webpage_url") or raw, "mid": a.id or info["match_id"],
                "folder": f.parent, "file": f, "title": info.get("title"), "info": info}
    p = Path(raw).resolve()   # subprocesses run in src/, so relative paths must not leak through
    if p.is_file() and p.suffix.lower() == LIST_EXT:     # several video files joined into one match (in this order)
        files = read_file_list(p)
        if not files:
            raise FetchError(f"{p.name}: none of the video files it lists are there any more")
        mid = a.id or file_match_id(p)
        return {"kind": "files", "input": raw, "mid": mid, "folder": files[0].parent, "file": None,
                "files": [str(f) for f in files], "list": str(p),
                "title": f"{len(files)} videos: {files[0].name} to {files[-1].name}"}
    if p.is_file():
        if p.suffix.lower() not in VIDEO_EXT:
            raise FetchError(f"{p} does not look like a video file ({', '.join(sorted(VIDEO_EXT))})")
        m = re.fullmatch(r"GX\d\d(\d{4})", p.stem, re.I)
        if m and not a.id:   # one GoPro chapter given directly: treat its folder as the recording
            return {"kind": "folder", "input": raw, "mid": m.group(1), "folder": p.parent, "file": None}
        parts = camera_parts(p)   # also with --id: jobs always pass the id inspect_input gave
        if len(parts) > 1:   # one part of a DJI recording the camera split into several files: the whole recording
            return dji_source(raw, parts, a)
        mid = a.id or file_match_id(p)
        return {"kind": "file", "input": raw, "mid": mid, "folder": p.parent, "file": p.resolve(), "title": p.name}
    if p.is_dir():
        ids = sorted({re.match(r"GX\d\d(\d{4})\.MP4", q.name, re.I).group(1)
                      for q in p.glob("GX*.MP4") if re.match(r"GX\d\d\d{4}\.MP4", q.name, re.I)})
        if not ids:
            groups = dji_recordings(p)
            if a.id:
                groups = [g for g in groups if file_match_id(g[0]) == a.id]
            if len(groups) == 1:
                return dji_source(raw, groups[0], a)
            if groups:
                raise FetchError(f"several recordings in folder {[file_match_id(g[0]) for g in groups]}: pass --id")
        if a.id:
            mid = a.id
        elif len(ids) == 1:
            mid = ids[0]
        elif not ids:
            raise FetchError(f"no GoPro chapters (GX01xxxx.MP4 ...) or DJI videos (DJI_....MP4) in {p}. "
                             f"For a single video pass the file itself.")
        else:
            raise FetchError(f"several recordings in folder {ids}: pass --id")
        return {"kind": "folder", "input": raw, "mid": mid, "folder": p, "file": None}
    raise FetchError(f"input not found: {raw}\n(expected a YouTube/video URL, a video file, or a folder of GoPro chapters)")


VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".ts"}
LIST_EXT = ".bwehfiles"     # New match with several video files picked: one path per line, joined in that order


def read_file_list(p):
    """The video files a .bwehfiles list names (those that exist), in order."""
    out = []
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        f = Path(ln.strip().strip('"'))
        if ln.strip() and f.is_file():
            out.append(f)
    return out


# DJI cameras (Osmo Action 4/5: DJI_<yyyymmddhhmmss>_<nnnn>_D.MP4; older ones DJI_<nnnn>.MP4) split one long
# recording into several files that share no id (GoPro chapters do: GX01xxxx, GX02xxxx). Parts are found by time:
# a file belongs to the recording before it when it starts where that one ends.
DJI_RE = re.compile(r"DJI_(?:(\d{14})_)?(\d{4})(?:_[A-Za-z]+)?", re.I)
DJI_JOIN_GAP = 5.0          # seconds between one part's end and the next part's start
DJI_SPLIT_BYTES = 3e9       # the camera only splits at a file size limit (4 GB or more)
_PROBE = {}


def _start_len(f):
    """(start, seconds) of a video file: start from the DJI name (local time) or its creation_time tag (None if
    neither), length from ffprobe. Cached by path, size and time."""
    st = f.stat()
    key = (str(f), st.st_size, st.st_mtime)
    if key not in _PROBE:
        start, dur = None, 0.0
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags=creation_time",
                                "-of", "json", str(f)], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                               timeout=60)
            fmt = json.loads(r.stdout or "{}").get("format", {})
            dur = float(fmt.get("duration") or 0)
            ct = (fmt.get("tags") or {}).get("creation_time")
            if ct:
                import datetime as _dt
                start = _dt.datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp()
        except Exception:  # noqa: BLE001
            pass
        m = DJI_RE.fullmatch(f.stem)
        if m and m.group(1):
            start = time.mktime(time.strptime(m.group(1), "%Y%m%d%H%M%S"))
        _PROBE[key] = (start, dur)
    return _PROBE[key]


def dji_recordings(folder):
    """The DJI recordings in a folder: lists of files, each list one recording in order (most are one file)."""
    fs = [q for q in Path(folder).iterdir() if q.is_file() and q.suffix.lower() in VIDEO_EXT and DJI_RE.fullmatch(q.stem)]
    fs.sort(key=lambda q: (DJI_RE.fullmatch(q.stem).group(1) or "", int(DJI_RE.fullmatch(q.stem).group(2)), q.name))
    groups = []
    for f in fs:
        if groups:
            (s0, d0), (s1, _) = _start_len(groups[-1][-1]), _start_len(f)
            # "same start" = a camera that stamps every part with the recording's start. Only after a file big enough to
            # have been split: a clock that resets at every power-on gives separate recordings nearly the same time too.
            same = abs(s1 - s0) <= 1 and groups[-1][-1].stat().st_size >= DJI_SPLIT_BYTES if None not in (s0, s1) else False
            if s0 is not None and s1 is not None and (abs(s1 - (s0 + d0)) <= DJI_JOIN_GAP or same):
                groups[-1].append(f)
                continue
        groups.append([f])
    return groups


def camera_parts(p):
    """Every file of the recording video file `p` is part of: its DJI split parts, else just [p]."""
    p = Path(p)
    if not DJI_RE.fullmatch(p.stem):
        return [p]
    return next((g for g in dji_recordings(p.parent) if any(q.samefile(p) for q in g)), [p])


def dji_source(raw, parts, a):
    """resolve_input's answer for a DJI recording: its parts joined in order (a .bwehfiles list next to the work)."""
    mid = a.id or file_match_id(parts[0])
    lst = None
    if not getattr(a, "print_id", False):
        d = ROOT / "work" / mid
        d.mkdir(parents=True, exist_ok=True)
        lst = d / f"parts_{mid}{LIST_EXT}"
        lst.write_text("".join(f"{q.resolve()}\n" for q in parts), encoding="utf-8")
    return {"kind": "files", "input": raw, "mid": mid, "folder": parts[0].parent, "file": None,
            "files": [str(q) for q in parts], "list": str(lst) if lst else None,
            "title": parts[0].name if len(parts) == 1 else f"{parts[0].name} + {len(parts) - 1} more part(s)"}


# folders every match shares under work/ (caches, models): a match called "ball" would put its files in there, and
# deleting it would take every match's ball tracks along (2026-12-29)
SHARED_DIRS = {"ball", "clips", "courtv", "models", "packs", "pose", "rr", "shared", "thirdparty", "url", "vcut", "vis_end", "reid", "ext"}


def file_match_id(p):
    """A safe match id from a file name: letters, digits, '-', '_' only; never starting with '-'; and never one of
    the labelled GoPro matches (those ids carry the user's ground truth)."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_-")[:60]
    if not s:                                     # a name all in Cyrillic, Japanese ...: every one of them was "video"
        import zlib
        s = f"video_{zlib.crc32(p.stem.encode('utf-8')):08x}"
    if s in LABELLED or s.lower().startswith("yt") or not s[0].isalnum() or s.lower() in SHARED_DIRS:
        s = "f_" + s
    return s


if __name__ == "__main__":
    main()
