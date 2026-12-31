"""Tennis Editor app: one local web server for everything (DESIGN.md "App").

    python app.py [--port 8765] [--no-browser]        (or double-click "Tennis Editor" / run tennis_app.ps1)

Screens (app.html, a single page with tabs):
  Library      every processed match in output/<id>/: thumbnail, points, play time, scored or not, videos, folder.
  New match    a YouTube link, a GoPro chapter folder or a video file + cut settings -> an autocut.py job.
  Jobs         one heavy job at a time (queue), live step + log, retry-on-crash like tennis.ps1, cancel / resume.
  Start check  thumbnails of the detected points; click the first real point -> autocut --start S (cached steps skip).
  Settings     defaults for the cut settings, export folder, port (output/_app/settings.json).
The review / scoring page (review.html, unchanged keys) is mounted per match at /m/<id>/ by reusing review.py's routes.

State lives in output/_app/ (settings.json, jobs.json, logs/), so jobs and progress survive a page reload and a
restart of the app (a job that was running when the app stopped is shown as "interrupted" with a Resume button).
New panels (automatic who-won, rally callouts, intro card...) plug in as extra tabs in app.html + routes in API_GET/API_POST.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = ROOT / "output"
WORK = ROOT / "work"
APPDIR = OUT / "_app"
LOGS = APPDIR / "logs"
SETTINGS_F = APPDIR / "settings.json"
JOBS_F = APPDIR / "jobs.json"
sys.path.insert(0, str(SRC))

import review                                           # noqa: E402  (review page routes + Match)
import match_end                                       # noqa: E402  (clips after the match: guess)
import quick                                           # noqa: E402  (Quick questions: the answers, step states)
from safe_write import concat_paths, write_whole                       # noqa: E402
from awake import AWAKE                                 # noqa: E402  (no idle sleep while a job / render runs)

def watch_left(pts, score, wins):
    """Clips of the video not yet watched in Preview cuts?"""
    kept = [i for i in range(len(pts)) if wins.get(str(i)) != "x"]
    at = score.get("watched_at")
    w = int(score.get("watched", -1)) if at is None else review.watched_to([(p["s"], p["e"]) for p in pts], kept, at)
    return w < max(kept, default=-1)


DEFAULTS = {
    # How your videos look (Settings, 2026-12-23): what a new match starts with; Before rendering changes one match,
    # and its "Make this my default" link writes these (a match's choice no longer carries over by itself)
    "video_speed_default": 1.0,   # Final video speed of scored videos
    "rumble_default": True,       # Reduce rumble in scored videos (rumble.py)
    "watermark_default": "off",   # the Bweh mark on scored videos: off | top_right | bottom_right
    "board_style_default": "classic",   # scoreboard style (scoreboard_overlay.STYLES key, or none)
    "big_points_default": True,  # the break / set / match point tab under the scoreboard
    "ending_default": "walkoff",  # how the scored video ends (review.Match.ENDINGS key)
    "auto_cut_inbox": True,       # new footage in the inbox starts cutting by itself once the copy has finished
    "library_order": "",          # the Library's order once the user drags a card (match ids, comma-separated)
    "setup_size": "",             # Match setup window: "w,h" as the user last left it
    "review_layout": "",          # review window: "max" or "x,y,w,h", then ";" + the score list's divider sizes
    "preview_edges": "whole",     # Preview cuts: "whole" clips, "fast" (edges at 1x, middle at 4x) or "edges" only
    "text_style": "",                # the look of the last text put on a video (gui.TextDialog)
    "review_cols": "",            # the point list's column widths, once the user drags one (review window)
    "speed_dead_note": "",        # the day the "can't use your card right now" box was last shown (once a day)
    "theme": "system",             # system (follow Windows) / light / dark: the ☀/☾ button at the top right
    "show_faults": False,          # --keep-faults
    "start_new_game": "low",       # first point of a game: low = bounces before the serve, high = at the toss
    "start_other": "high",         # every other point
    "end": "medium",               # low = keep more after the last shot, high = shorter
    "confirm_start": True,         # stop after detection so the match start can be picked before rendering
    "auto_start": True,            # ...unless the warm-up makes the start clear (match_start.py, confident): carry on;
                                   # off: this setting or env BWEH_AUTO_START=0
    "straighten": "zoom",          # tilted camera stretches in the finished videos: zoom (to fill) | blur | off
    "use_ball": True,              # ball tracking for point ends (GPU)
    "use_pose": True,              # serve detection by pose (GPU)
    "thorough_cut": False,         # "Thorough cutting (overnight, slower)": full-res player tracking (track_full.py,
                                   # 1-3 h GPU) in the cut job + the reader's visual end; off = fast, reader reads
                                   # whole clips (2026-11-28: ~1 point of who-won, not worth the wait before review)
    "more_points": True,           # "Find more points": autocut --more-points (vcut.cut_gaps, ~20-30 min GPU; skipped
                                   # on a PC without a usable graphics card). On by default: the owner 2026-12-22
    "show_training": True,         # Library: "Deep analysis (for training)" (off in a build shared with friends)
    "speed_pack_skip": "",         # "Don't ask again" for this graphics-card speed-up (speed_pack.py kind)
    "boost_skip": "",              # "Don't ask again" for the standard speed boost of this card (boosts.default_boost)
    "speed_note_seen": False,      # the one-time "no graphics card speed-up for this PC" note was shown
    "export_dir": "",              # finished videos go here, named after the match (empty = output/<id>/)
    "inbox_dir": "",               # folder where raw footage is dropped; the Library offers new recordings in it
    "show_howto": True,            # Library: the "How it works" steps panel is open
    "library_view": "", "library_view_archived": "",      # Tiles or Details, each view its own
    "layout_default": {},          # where new matches put the scoreboard and the Bweh mark (dragged in Match setup)
    "update_skip": "",             # "Skip this version" in the update offer (updater.py): that version isn't offered again
    "port": 8765,
    "open_browser": True,
}
MAX_TRIES = 4                       # same as tennis.ps1: every autocut step caches, so a crash resumes
ID_RE = r"[A-Za-z0-9_-]+"


def refresh_path():
    """Windows: take PATH from the registry (User + Machine), so ffmpeg / python installed after this shell started
    are found. Same as the PowerShell line in CLAUDE.md."""
    if os.name != "nt":
        return
    try:
        import winreg
        parts = []
        for hive, key in ((winreg.HKEY_CURRENT_USER, "Environment"),
                          (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    parts.append(os.path.expandvars(winreg.QueryValueEx(k, "Path")[0]))
            except OSError:
                pass
        if parts:
            os.environ["PATH"] = ";".join(parts + [os.environ.get("PATH", "")])
    except Exception:
        pass


# ---------------------------------------------------------------- settings
# A copy made with "Make a copy to share" (share_build.py) has shared_copy.json beside Bweh.exe: its version and its
# own setting defaults (no "for training" buttons). Kept out of settings.json so a newer copy unzipped over an older
# one keeps the friend's settings.
SHARED_F = ROOT / "shared_copy.json"


def shared_copy():
    try:
        return json.loads(SHARED_F.read_text(encoding="utf-8"))
    except Exception:
        return {}


SHARED = shared_copy()


def match_end_on():
    """Match end (match_end.py, 2026-12-22): for everyone since 2026-12-29. BWEH_MATCH_END=0 turns it off."""
    return os.environ.get("BWEH_MATCH_END") != "0"


HIDDEN_SETTINGS = ("use_ball", "use_pose", "thorough_cut")


def load_settings():
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (SHARED.get("defaults") or {}).items() if k in DEFAULTS})
    try:
        s.update(json.loads(SETTINGS_F.read_text(encoding="utf-8")))
    except ValueError:                 # damaged: the defaults, and the old file is kept for a look (2026-12-29)
        try:
            SETTINGS_F.replace(SETTINGS_F.with_name("settings_damaged.json"))
        except OSError:
            pass
    except Exception:
        pass
    # gone 2026-12-24: it deleted the recording before the final video was made (a friend had it on). Dropped from old
    # settings files too, so nobody keeps it; Free up space does it once a match is finished.
    s.pop("delete_source", None)
    # taken off the Settings screen 2026-12-23 (turning them off only made the cut worse): always the default now, so
    # nobody stays stuck with an old choice. BWEH_TEST_SWITCHES=1 lets settings.json change them, for testing only.
    if os.environ.get("BWEH_TEST_SWITCHES") != "1":
        for k in HIDDEN_SETTINGS:
            s[k] = DEFAULTS[k]
    return s


def save_settings(new):
    s = load_settings()
    for k, v in new.items():
        if k in DEFAULTS:
            t = type(DEFAULTS[k])
            s[k] = int(v) if t is int else bool(v) if t is bool else dict(v or {}) if t is dict else str(v)
    for k, ok in (("start_new_game", ("low", "high")), ("start_other", ("low", "high")),
                  ("end", ("low", "medium", "high"))):
        if s[k] not in ok:
            s[k] = DEFAULTS[k]
    APPDIR.mkdir(parents=True, exist_ok=True)
    write_whole(SETTINGS_F, json.dumps(s, indent=1))      # never half a file: that read as "all settings gone"
    return s


# ---------------------------------------------------------------- matches on disk
def read_points(mid, name="points.csv"):
    f = OUT / mid / name
    if not f.exists():
        return []
    def conf(v):                                  # "added" = a point the user added by hand (Find missing point)
        try:
            return float(v or 0)
        except ValueError:
            return 1.0
    try:
        return [{"n": int(r["n"]), "s": float(r["start_s"]), "e": float(r["end_s"]),
                 "conf": conf(r.get("confidence")), "added": r.get("confidence") == "added"}
                for r in csv.DictReader(open(f, newline=""))]
    except Exception:
        return []


def read_json(f, default=None):
    try:
        return json.loads(Path(f).read_text(encoding="utf-8"))
    except Exception:
        return default


def write_job(d, aj):
    """output/<id>/app_job.json. A damaged one read as empty and was then written over (2026-12-29): kept beside it."""
    f = Path(d) / "app_job.json"
    if f.exists() and read_json(f) is None:
        f.replace(f.with_name("app_job_damaged.json"))
    write_whole(f, json.dumps(aj, indent=1))


def match_title(mid):
    sc = read_json(OUT / mid / "score.json", {}) or {}
    if sc.get("title"):
        return sc["title"]                       # the name set in Match setup (review page)
    aj = read_json(OUT / mid / "app_job.json", {}) or {}
    if aj.get("title"):
        return aj["title"]
    src = read_json(WORK / mid / "source.json", {}) or {}
    if src.get("title"):
        return src["title"]
    if re.fullmatch(r"\d{4}", mid):
        return f"GoPro recording {mid}"
    return mid


KINDS = ["Doubles", "Men's Doubles", "Women's Doubles", "Mixed Doubles", "Singles"]


def looks_like_kind(k):
    """A match TYPE ("Mixed 8.5 Doubles"), not a whole title (the user 2026-12-04: an imported video's title, with
    date and names, was offered as the type of every new match): short, no team names, no dates, no separators."""
    k = str(k or "").strip()
    # rejects " - " separators, "AB/CD" names, " v " / " vs ", years and dates (2024.03.28, 3/28/24); keeps "8.5"
    return bool(k) and len(k) <= 40 and not re.search(
        r"\s[-–—|]\s|/|\bvs?\b\.?|\d{4}|\d{1,2}[./-]\d{1,2}[./-]\d{1,4}", k)


def past_kinds():
    """Match types offered in New match / Match setup: the ones used before (newest first), then the usual ones."""
    seen = []
    for p in sorted(OUT.glob("*/score.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        d = read_json(p, {}) or {}
        k = d.get("kind")                                # set in Match setup
        # a type equal to that match's whole name was the name taken as the type (fixed 2026-12-07), not a type
        if k and k not in seen and looks_like_kind(k) and k != d.get("title"):
            seen.append(k)
    return seen + [k for k in KINDS if k not in seen]


def date_text(t):
    return time.strftime("%a %b ", time.localtime(t)) + str(time.localtime(t).tm_mday)


def recording_date(inp, mid=None):
    """'Sat Nov 29' from the footage itself: the GoPro chapter / video file's time. '' for a link or when unknown."""
    try:
        p = Path(str(inp or "").strip().strip('"'))
        if not str(inp or "").strip() or not p.exists():
            return ""
        if p.suffix.lower() == ".bwehfiles":                  # several files joined: the first one's date
            from autocut import read_file_list
            fs = read_file_list(p)
            if not fs:
                return ""
            p = fs[0]
        if p.is_dir():
            fs = sorted(p.glob(f"G[HXL]??{mid}.MP4" if mid else "G[HXL]????*.MP4")) or sorted(p.glob("*.MP4"))
            if not fs:
                return ""
            p = fs[0]
        t = p.stat().st_mtime
        if time.localtime(t).tm_year < 2017:     # camera clock never set (GoPro default: Jan 1 2016): no date
            return ""
        return date_text(t)
    except OSError:
        return ""


def match_date(mid):
    return recording_date(guess_input(mid), mid if re.fullmatch(r"\d{4}", mid or "") else None)


def guess_input(mid):
    """The autocut input for a match the app did not start (e.g. made from the command line): the URL / file from
    work/<id>/source.json, else the GoPro folder from work/<id>/concat_<id>.txt."""
    aj = read_json(OUT / mid / "app_job.json", {}) or {}
    if aj.get("input"):
        return aj["input"]
    src = read_json(WORK / mid / "source.json", {}) or {}
    if src.get("url") or src.get("input"):
        return src.get("url") or src.get("input")
    cc = WORK / mid / f"concat_{mid}.txt"
    if cc.exists():
        fs = concat_paths(cc.read_text(encoding="utf-8", errors="replace"))
        if fs:
            return str(fs[0].parent)
    return ""


def video_files(mid):
    d = OUT / mid
    res = []
    for p in sorted(d.glob("*.mp4"), key=os.path.getmtime, reverse=True):
        kind = "scored" if "scored" in p.name else "points" if ("points" in p.name or "_cut" in p.name) else "other"
        res.append({"name": p.name, "mb": round(p.stat().st_size / 1e6), "mtime": p.stat().st_mtime, "kind": kind})
    import review
    p = review.final_file(mid, d)               # the finished video, in the folder picked in Settings
    if p.parent != d and p.is_file():
        res = [v for v in res if v["kind"] != "scored"]
        res.insert(0, {"name": p.name, "path": str(p), "mb": round(p.stat().st_size / 1e6), "mtime": p.stat().st_mtime,
                       "kind": "scored"})
    return res


def court_warning(mid):
    """Plain-words warning when the court fit of a new match could not be verified (court.warning), else None."""
    try:
        import court
        return court.warning(mid)
    except Exception:  # noqa: BLE001
        return None


def lens_warning(mid):
    """Plain-words warning when the picture looks hazy or blurry (haze.warning: a smudged or wet lens), else None."""
    try:
        import haze
        return haze.warning(mid)
    except Exception:  # noqa: BLE001
        return None


def library():
    jobs = JOBS.snapshot()
    live = [j for j in jobs if j.get("mid") and j["status"] in ("queued", "running")]
    # a deep analysis (training) job does not block anything the user does with the match: kept apart from "job"
    active = {j["mid"]: j for j in live if j.get("task") != "deep"}
    deep = {j["mid"]: j for j in live if j.get("task") == "deep"}
    last = {}                                   # each match's newest cut: one that stopped shows on the card (Try again)
    for j in jobs:
        if j.get("mid") and not j.get("task") and (j.get("created") or 0) >= (last.get(j["mid"], {}).get("created") or 0):
            last[j["mid"]] = j
    failed = {m: {"id": j["id"], "status": j["status"], "error": j.get("error") or ""} for m, j in last.items()
              if j["status"] in ("failed", "cancelled", "interrupted")}
    ids = set()
    if OUT.exists():
        ids |= {p.name for p in OUT.iterdir() if p.is_dir() and not p.name.startswith("_") and re.fullmatch(ID_RE, p.name)
                and not (p / "_test").exists()}     # a test copy (marker file _test) never shows in the Library
    ids |= set(active)
    rows = []
    for mid in ids:
        d = OUT / mid
        pts = read_points(mid)
        vids = video_files(mid)
        rv = review.newest_video(mid)
        pc = d / "points.csv"
        stale = bool(rv and pc.exists() and pc.stat().st_mtime > rv.stat().st_mtime + 2)
        score = read_json(d / "score.json", {}) or {}
        wins = score.get("winners", {}) or {}
        aj = read_json(d / "app_job.json", {}) or {}
        # "last worked on" = the files the user's own work changes (marks, the point list, the app's jobs, the scored
        # video), not test cuts / start sheets written by experiments (they put 3268 above the match being scored)
        own = ["score.json", "points.csv", "app_job.json", f"{mid}_scored.mp4", "start_candidates.csv"]
        times = [(d / f).stat().st_mtime for f in own if (d / f).exists()] if d.exists() else []
        if not times and d.exists():
            times = [p.stat().st_mtime for p in d.glob("*") if p.is_file()]
        rows.append({
            "mid": mid, "title": match_title(mid), "points": len(pts),
            "play_min": round(sum(p["e"] - p["s"] for p in pts) / 60, 1),
            "first_s": pts[0]["s"] if pts else None,
            "sheet": (d / "start_check.jpg").exists(), "proxy": (WORK / mid / "raw_proxy.mp4").exists(),
            "videos": vids, "review_video": rv.name if rv else None, "stale": stale,
            "scored": sum(1 for w in wins.values() if w in (0, 1)), "not_points": sum(1 for w in wins.values() if w == "x"),
            "names": score.get("names") if wins or score.get("player_names") else None,
            "archived": bool(aj.get("archived")),
            "recording_removed": bool(aj.get("recording_removed")) and not (WORK / mid / f"match_{mid}.mp4").exists(),
            "no_recording": bool(pts) and not (WORK / mid / f"match_{mid}.mp4").exists(),
            "players": (d / "players.json").exists(), "players_named": bool(score.get("player_names")),
            "roster": aj.get("roster") or ((active[mid].get("opts") or {}).get("roster") if mid in active and
                                           isinstance(active[mid].get("opts"), dict) else None),
            "replays": len(score.get("replays", []) or []),
            "upload": read_json(d / "upload.json", None),
            "needs_start": bool(aj.get("needs_start")), "start": aj.get("start"),
            "start_unsure": bool(aj.get("start_unsure")) and not aj.get("needs_start"),
            "job": (dict({k: active[mid].get(k) for k in ("id", "status", "step", "detail")},
                         progress=job_progress(active[mid])) if mid in active else None),
            "deep_job": ({k: deep[mid].get(k) for k in ("id", "status", "step", "detail")} if mid in deep else None),
            "analysed": deep_done(mid),
            "quick": quick.state(mid, live=mid in active),
            "failed": failed.get(mid) if mid not in active else None,
            "final_missing": (d / "final_video.json").exists() and not review.final_file(mid, d).exists(),
            "scored_fresh": quick.scored_fresh(d, mid), "rendering": rendering(mid),
            "court_warning": court_warning(mid),
            "lens_warning": lens_warning(mid),
            # clips after a very long break late in the match, end not yet checked (match_end.py, 2026-12-22)
            "end_check": (match_end_on() and not score.get("match_end") and bool(pts)
                          and not (read_json(d / "upload.json", None) or {}).get("url")
                          and match_end.guess([(p["s"], p["e"]) for p in pts]) is not None),
            "left_out": sum(1 for k, w in wins.items() if w == "x" and k not in (score.get("keep_clips") or {})),
            "to_check": (check_count(mid, rv) if rv and not stale and not (read_json(d / "upload.json", None) or {}).get("url")
                         and not active.get(mid) else None),
            # step 2 of scoring (the user 2026-12-04): the video watched through in Preview cuts?
            "watch_left": watch_left(pts, score, wins),
            "mtime": max(times) if times else time.time(),
        })
    # a match with a job running first, then by last worked on (one whose cut stopped too: it waits
    # for Try again); folders without a cut go last
    rows.sort(key=lambda r: (not r["job"], not (r["points"] or r["job"] or r["failed"]), -r["mtime"]))
    return rows


_CHECKS = {}
_CHECKS_LOCK = threading.Lock()
_CHECKS_F = WORK / "check_counts.json"      # kept between launches (the user 2026-12-04: tiles were ~3 s late)
_CHECKS_BUSY = set()


def _checks_load():
    if not _CHECKS and _CHECKS_F.exists():
        for mid, (key, n) in (read_json(_CHECKS_F, {}) or {}).items():
            _CHECKS[mid] = (tuple(key), n)


def check_count(mid, video):
    """Points still worth a look in the review (review.Match.to_check), for the Library card's "N to check · about M
    min" (the user 2026-12-04). Its own Match (not the open review's), cached until the marks / points / guesses change,
    on disk too. Never makes the Library wait: an unknown count is worked out in the background and "pending" is
    returned meanwhile (the Library asks again). None if it can't be worked out."""
    d = OUT / mid
    key = tuple((d / f).stat().st_mtime if (d / f).exists() else 0
                for f in ("score.json", "points.csv", "suggested_winners.json", "players.json")) + (str(video),)
    with _CHECKS_LOCK:
        _checks_load()
        if mid in _CHECKS and _CHECKS[mid][0] == key:
            return _CHECKS[mid][1]
        if mid in _CHECKS_BUSY:
            return "pending"
        _CHECKS_BUSY.add(mid)

    def work():
        try:
            n = len(review.Match(mid, video).to_check())
        except Exception:  # noqa: BLE001
            n = None
        with _CHECKS_LOCK:
            _CHECKS[mid] = (key, n)
            _CHECKS_BUSY.discard(mid)
            try:
                _CHECKS_F.write_text(json.dumps({k: [list(v[0]), v[1]] for k, v in _CHECKS.items()}))
            except OSError:
                pass
    threading.Thread(target=work, daemon=True).start()
    return "pending"


# ---------------------------------------------------------------- workflow + inbox
STEP_NAMES = quick.STEPS

def set_title(mid, title):
    """Rename a match from its card (the user 2026-12-06): the job's name, and Match setup's when it has one; a name
    typed by hand is kept (Match setup stops filling in its own)."""
    title = (title or "").strip()
    if not title:
        return
    d = OUT / mid
    aj = read_json(d / "app_job.json", {}) or {}
    aj.update(title=title, title_fixed=True)
    d.mkdir(parents=True, exist_ok=True)
    write_job(d, aj)
    sf = d / "score.json"
    if sf.exists():
        sc = read_json(sf, None)
        if isinstance(sc, dict):
            sc.update(title=title, title_auto=False)
            write_whole(sf, json.dumps(sc, indent=1))


def workflow_step(r):
    """(the step that is lit 1..4, 5 = all done, what to do next) for a Library row (quick.flow has the details)."""
    f = quick.flow(r)
    return f["now"], f["next"]


UPLOAD_URL = "https://www.youtube.com/upload"      # opens YouTube Studio's upload page for the signed-in channel


def upload_info(mid):
    """For the guided upload (match card -> Upload): the video to post (the scored one, else the points-only one), a
    title and a description to paste into YouTube Studio, and the saved link if it was uploaded already."""
    vids = video_files(mid)
    scored = [v for v in vids if v["kind"] == "scored"]
    named = None
    if scored:
        p0 = Path(scored[0].get("path") or OUT / mid / scored[0]["name"])
        for v in vids:                                    # the copy named after the match (same file): nicer to drag
            q = OUT / mid / v["name"]
            try:
                if q != p0 and os.path.samefile(q, p0):
                    named = q
            except OSError:
                pass
        video = named or p0
    else:
        import review
        rv = review.newest_video(mid)
        video = rv if rv else None
    title = match_title(mid)
    lines = []                                   # no result here (the user 2026-12-04): the video shows who won, no spoilers
    d = match_date(mid)
    if d and d not in title:
        lines.append(d)
    return {"mid": mid, "video": str(video) if video else "", "title": title[:100],
            "description": "\n".join(lines), "upload": read_json(OUT / mid / "upload.json", None),
            "studio": UPLOAD_URL}


def mark_uploaded(mid, url, title=""):
    """Step 7 done: remember the video's link (output/<id>/upload.json). url '' = not uploaded after all."""
    f = OUT / mid / "upload.json"
    url = (url or "").strip()
    if not url:
        if f.exists():
            f.unlink()
        return None
    if not re.match(r"^https?://", url):
        url = "https://" + url
    if not re.search(r"(youtube\.com|youtu\.be)/", url):
        raise ValueError("That doesn't look like a YouTube link (youtube.com/... or youtu.be/...).")
    rec = {"url": url, "title": title, "at": time.strftime("%Y-%m-%d %H:%M")}
    f.write_text(json.dumps(rec, indent=1))
    return rec


def _protected(p):
    """Never clean up inside the training footage folder (read-only by project rule)."""
    try:
        from common import FOOTAGE_ROOT
        p, root = Path(p).resolve(), Path(FOOTAGE_ROOT).resolve()
        return p == root or root in p.parents
    except Exception:
        return False


def _known_mid(f, mid):
    """The match this recording was cut as before 2026-12-29, when names without Latin letters were all "video" and a
    name like ball.mp4 kept that id: else an update would cut the same recording a second time."""
    if (OUT / mid).exists():
        return mid
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(f).stem).strip("_-")[:60] or "video"
    if s == mid or not (OUT / s / "points.csv").exists():
        return mid
    try:
        return s if os.path.normcase(os.path.abspath(guess_input(s) or "")) == os.path.normcase(os.path.abspath(f)) else mid
    except (OSError, ValueError, TypeError):
        return mid


def inbox_scan():
    """Recordings in the inbox folder: [{mid, input, files, gb, state: new | copying | stopped | cutting | cut}]
    (empty if not set)."""
    d = load_settings().get("inbox_dir") or ""
    if not d or not Path(d).is_dir():
        return []
    from autocut import VIDEO_EXT
    jobs = JOBS.snapshot() if JOBS else []
    active = {j.get("mid") for j in jobs if j["status"] in ("queued", "running")}
    items, gopro = [], {}
    from autocut import DJI_RE, dji_recordings, file_match_id
    for g in dji_recordings(d):      # DJI: one recording may be split into several files
        items.append({"mid": file_match_id(g[0]), "input": str(g[0]), "files": [str(f) for f in g]})
    for q in sorted(Path(d).iterdir()):
        if not q.is_file() or q.suffix.lower() not in VIDEO_EXT or DJI_RE.fullmatch(q.stem):
            continue
        m = re.fullmatch(r"GX\d\d(\d{4})\.MP4", q.name, re.I)
        if m:
            gopro.setdefault(m.group(1), []).append(q)
        else:
            info = inspect_input(str(q), same=False)
            if info.get("ok") and info.get("mid"):
                items.append({"mid": info["mid"], "input": str(q), "files": [str(q)]})
    for rid, fs in gopro.items():
        items.append({"mid": rid, "input": str(fs[0]), "files": [str(f) for f in fs]})
    tried = {j.get("mid") for j in jobs if j["status"] in ("cancelled", "failed", "done", "needs_start")}
    for it in items:
        it["mid"] = _known_mid(it["input"], it["mid"])
        sz = sum(Path(f).stat().st_size for f in it["files"])
        it["gb"] = round(sz / 1e9, 1)
        # "stopped": cut before but cancelled / failed / no points. Only the Cut it button starts it again: auto-cut
        # queued the same clip again every scan (2026-12-18, a friend's inbox: one clip 4 times in 5 minutes).
        it["state"] = ("cutting" if it["mid"] in active else
                       "cut" if (OUT / it["mid"] / "points.csv").exists() else
                       "stopped" if it["mid"] in tried else "new")
        if it["state"] in ("new", "stopped") and any(_being_copied(f) for f in it["files"]):
            it["state"] = "copying"
        key = (tuple(it["files"]), sz)
        if _INBOX_MIN.get(key) is None:     # None is asked again: a file still being copied can't be read yet
            _INBOX_MIN[key] = None if it["state"] == "copying" else _media_minutes(it["files"])
        it["min"] = _INBOX_MIN[key]
        it["short"] = it["min"] is not None and it["min"] < INBOX_MIN_MINUTES
    return sorted(items, key=lambda x: x["mid"])


def _being_copied(f):
    """True while another program holds the file, as Windows does until a copy is complete. The size can't tell: a
    copied file has its full size from the first second (2026-12-27: 16 GB DJI parts, minutes each)."""
    try:
        with open(f, "rb"):
            return False
    except OSError:
        return True


INBOX_MIN_MINUTES = 20      # shorter inbox videos (phone clips, highlights) aren't cut by themselves; Cut it still works
_INBOX_MIN = {}             # (files, total size) -> minutes (ffprobe once per file)


def inbox_add(item):
    """Queue one inbox recording as a new match (same as New match with that file / folder)."""
    return new_match_job({"input": item["input"], "mid": item["mid"]})


def inbox_files(mid):
    """The inbox files that belong to match mid (what 'Clean up raw files' would remove)."""
    return next((with_previews(it["files"]) for it in inbox_scan() if it["mid"] == mid), [])


def with_previews(files):
    """These raw files plus the small .LRF preview a DJI camera writes next to each video (never used by Bweh)."""
    return list(files) + [str(q) for q in (Path(f).with_suffix(".LRF") for f in files) if q.is_file()]


def recycle(paths):
    """Send files to the Recycle Bin (Windows shell, undoable). Only files inside the inbox folder, never the
    project's training footage. Returns how many went."""
    inbox = Path(load_settings().get("inbox_dir") or "")
    ok = [str(Path(p).resolve()) for p in paths
          if inbox.is_dir() and inbox.resolve() in Path(p).resolve().parents and Path(p).is_file() and not _protected(p)]
    return _shell_recycle(ok)


def _shell_recycle(ok):
    """Windows shell delete with undo (Recycle Bin). Windows itself warns before deleting outright anything too big
    for the Recycle Bin (FOF_WANTNUKEWARNING). Returns how many of the paths are gone."""
    import ctypes
    from ctypes import wintypes
    if not ok:
        return 0

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                    ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]
    FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_WANTNUKEWARNING = 3, 0x40, 0x10, 0x4000
    op = SHFILEOPSTRUCTW(None, FO_DELETE, "\0".join(ok) + "\0\0", None,
                         FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_WANTNUKEWARNING, False, None, None)
    if ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) != 0 or op.fAnyOperationsAborted:
        raise OSError("Windows could not move the files to the Recycle Bin (or it was cancelled).")
    return sum(1 for p in ok if not Path(p).exists())


# ---------------------------------------------------------------- archive / free up space / delete (the user 2026-12-06)
def set_archived(mid, on=True):
    """Archive: the card moves to the Library's Archived view; nothing is deleted."""
    d = OUT / mid
    aj = read_json(d / "app_job.json", {}) or {}
    aj["archived"] = bool(on)
    d.mkdir(parents=True, exist_ok=True)
    write_job(d, aj)


def _size(paths):
    """Bytes on disk of files / folders, a hard-linked file (the same file under two names) counted once."""
    seen, tot = set(), 0

    def add(f):
        nonlocal tot
        try:
            st = os.stat(f)
        except OSError:
            return
        if (st.st_dev, st.st_ino) not in seen or not st.st_ino:
            seen.add((st.st_dev, st.st_ino))
            tot += st.st_size
    for p in paths:
        if Path(p).is_file():
            add(p)
        else:
            for r, _, fs in os.walk(p):
                for f in fs:
                    add(os.path.join(r, f))
    return tot


def full_recordings(mid):
    """The match's full-length recordings in the app's own folders (the joined recording, camera B, the YouTube
    download): what Free up space removes. Never the user's own footage folders."""
    w = WORK / mid
    out = [w / f"match_{mid}.mp4", w / "camB.mp4"]
    src = read_json(w / "source.json", {}) or {}
    f = Path(src.get("file") or "")
    if src.get("kind") == "url" and f.name and (WORK / "url") in f.parents:
        out.append(f)
    return [p for p in out if p.exists() and not _protected(p)]


def match_folders(mid):
    """Everything the app keeps for a match: its output and work folders, its download, and its caches in the shared
    work folders (pose, ball, clips ...). What Delete removes."""
    out = [OUT / mid, WORK / mid] + ([] if (OUT / f"{mid}B").exists() else [WORK / f"{mid}B"])   # B = camera 2, unless
    # a match of its own is called that
    src = read_json(WORK / mid / "source.json", {}) or {}
    f = Path(src.get("folder") or "")
    if src.get("kind") == "url" and f.name and (WORK / "url") in f.parents:
        out.append(f)
    for d in WORK.iterdir():
        if d.is_dir() and d.name not in (mid, f"{mid}B", "url"):
            out += [d / mid] if (d / mid).is_dir() else []
    return [p for p in out if p.exists() and not _protected(p) and p.resolve() != ROOT.resolve()]


_DETAILS = {}


def match_details(mids):
    """Library Details view extras per match, slow-ish (file sizes), cached while the match folder is unchanged:
    {mid: {"date": "Sat Nov 29 2026" | "", "date_ts": seconds | 0, "bytes": everything the app keeps}}."""
    res = {}
    for mid in mids:
        try:
            key = (mid, (OUT / mid).stat().st_mtime)
        except OSError:
            key = (mid, 0)
        if key not in _DETAILS:
            ts = 0.0
            try:
                p = Path(str(guess_input(mid) or "").strip().strip('"'))
                if str(p) not in ("", ".") and p.exists():
                    if p.is_dir():
                        fs = (sorted(p.glob(f"G[HXL]??{mid}.MP4")) if re.fullmatch(r"\d{4}", mid) else []) or \
                            sorted(p.glob("*.MP4"))
                        p = fs[0] if fs else None
                    ts = p.stat().st_mtime if p else 0.0
                if not ts or time.localtime(ts).tm_year < 2017:
                    ts = 0.0
            except OSError:
                ts = 0.0
            # footage gone (inbox cleaned up, a link): the day the app first cut it, nearly always the same day
            for q in (WORK / mid / f"match_{mid}.mp4", OUT / mid / "points.csv"):
                if ts:
                    break
                try:
                    ts = q.stat().st_mtime
                except OSError:
                    pass
            try:
                b = match_space(mid)["total"]
            except Exception:  # noqa: BLE001
                b = 0
            _DETAILS[key] = {"date": (date_text(ts) + time.strftime(" %Y", time.localtime(ts))) if ts else "",
                             "date_ts": ts, "bytes": b}
        res[mid] = _DETAILS[key]
    return res


def match_space(mid):
    """{full: bytes of the full recordings, total: bytes of everything, marks: the user's own work on it}."""
    sc = read_json(OUT / mid / "score.json", {}) or {}
    marks = bool(sc.get("winners") or sc.get("player_names") or sc.get("cut_edits") or sc.get("added"))
    return {"full": _size(full_recordings(mid)),
            "total": _size(match_folders(mid)),
            "marks": marks}


def free_space(mid):
    """Free up space: the full recordings go to the Recycle Bin; the finished videos, marks and what the app worked
    out stay. Returns bytes freed."""
    ps = full_recordings(mid)
    n = _size(ps)
    _shell_recycle([str(p.resolve()) for p in ps])
    d = OUT / mid
    aj = read_json(d / "app_job.json", {}) or {}
    aj["recording_removed"] = True
    write_job(d, aj)
    return n


def delete_match(mid):
    """Delete this match: all its folders to the Recycle Bin. The user's own footage (inbox, footage folder) is not
    touched. Returns bytes freed."""
    ps = match_folders(mid)
    n = _size(ps)
    _shell_recycle([str(p.resolve()) for p in ps])
    if JOBS:                                # "1 match waiting for your quick answers" stayed for a deleted match
        for j in JOBS.snapshot():
            if j.get("mid") == mid and j["status"] == "needs_start":
                JOBS.remove(j["id"])
    return n


# ---------------------------------------------------------------- input inspection
def inspect_input(raw, same=True):
    """What a pasted link / path is, without downloading anything: kind, match id, recordings in a folder. same: when the
    match exists already, check that this is its recording (reads the video's length)."""
    raw = (raw or "").strip().strip('"')
    if not raw:
        return {"ok": False, "message": ""}
    from autocut import FetchError, resolve_input, VIDEO_EXT
    from fetch_url import full_link, is_url
    raw = full_link(raw)
    res = {"ok": True, "input": raw}
    if raw.lower().endswith(".bwehfiles") and Path(raw).is_file():
        from autocut import read_file_list, file_match_id
        fs = read_file_list(raw)
        if not fs:
            return {"ok": False, "message": "None of the picked video files are there any more."}
        gb = sum(f.stat().st_size for f in fs) / 1e9
        return dict(res, kind="files", mid=file_match_id(Path(raw)), files=[str(f) for f in fs],
                    message=f"{len(fs)} video files, {gb:.1f} GB (never modified).")
    if is_url(raw):
        # a playlist link (no single video in it) can't be cut (the user 2026-12-04 pasted one: the job failed)
        if re.search(r"[?&]list=", raw) and not re.search(r"[?&]v=|youtu\.be/|/shorts/|/live/", raw):
            return {"ok": False, "kind": "url",
                    "message": "That's a playlist link (a list of videos). Open the one video you want and paste "
                               "its own link (it looks like youtube.com/watch?v=…)."}
        res.update(kind="url", message="Link: the video is downloaded first (at most 1080p), then cut." +
                   (" (Only this video, not the playlist it's in.)" if "list=" in raw else ""))
    else:
        p = Path(raw)
        if p.is_dir():
            ids = {}
            for q in p.glob("GX*.MP4"):
                m = re.fullmatch(r"GX\d\d(\d{4})\.MP4", q.name, re.I)
                if m:
                    e = ids.setdefault(m.group(1), {"id": m.group(1), "chapters": 0, "gb": 0.0})
                    e["chapters"] += 1
                    e.setdefault("nums", set()).add(int(q.name[2:4]) if q.name[2:4].isdigit() else 0)
                    e["gb"] += q.stat().st_size / 1e9
            dji = False
            if not ids:                 # DJI camera: recordings found by time (a long one is split into parts)
                from autocut import dji_recordings, file_match_id
                for g in dji_recordings(p):
                    i = file_match_id(g[0])
                    ids[i] = {"id": i, "chapters": len(g), "gb": sum(q.stat().st_size for q in g) / 1e9}
                dji = bool(ids)
            res.update(kind="folder", recordings=sorted(ids.values(), key=lambda x: x["id"]))
            for r in res["recordings"]:
                r["gb"] = round(r["gb"], 1)
                nums = r.pop("nums", None) or {1}
                r["hole"] = next((n for n in range(1, max(nums)) if n not in nums), 0)
            if not ids:
                return {"ok": False, "kind": "folder",
                        "message": "No GoPro chapters (GX01xxxx.MP4 ...) or DJI videos (DJI_….MP4) in this folder. "
                                   "For one video, pick the file itself."}
            if len(ids) > 1:
                res["message"] = "This folder holds several recordings: choose one."
                res["mid"] = None
                return res
            res["message"] = ("DJI recording: {chapters} part(s), {gb} GB." if dji else
                              "GoPro folder: {chapters} chapter(s), {gb} GB.").format(**res["recordings"][0])
            if res["recordings"][0].get("hole"):
                res["message"] += f" Chapter {res['recordings'][0]['hole']} isn't there: that part of the match will be missing."
        elif p.is_file():
            if p.suffix.lower() not in VIDEO_EXT:
                return {"ok": False, "message": f"Not a video file ({', '.join(sorted(VIDEO_EXT))})."}
            res.update(kind="file", message=f"Video file, {p.stat().st_size / 1e9:.1f} GB (never modified).")
        else:
            return {"ok": False, "message": "Not found. Paste a YouTube link, a folder of GoPro chapters, or a video file."}
    try:
        a = SimpleNamespace(chapters=raw, id=None, print_id=True, allow_playlist=False, max_height=1080)
        r = resolve_input(a)
        res["mid"] = r["mid"]
        if r["kind"] == "folder" and res.get("kind") == "file":
            res["kind"] = "folder"
            res["message"] = "One GoPro chapter: its whole recording in that folder is used."
        if r["kind"] == "files" and res.get("kind") == "file":
            res["message"] = (f"One part of a DJI recording the camera split into {len(r['files'])} files: "
                              f"all {len(r['files'])} are joined, in order.")
    except FetchError as e:
        if res.get("kind") == "url":
            res["mid"] = None      # id known after the download
        else:
            return {"ok": False, "message": str(e)}
    if res.get("mid") and (OUT / res["mid"] / "points.csv").exists():
        have = WORK / res["mid"] / f"match_{res['mid']}.mp4"
        if same and res.get("kind") == "file" and have.exists():
            fs = [Path(f) for f in r.get("files") or [r.get("file") or raw]]
            a, b = _media_minutes(fs), _media_minutes([have])
            if a and b and abs(a - b) > 0.1:            # "video.mp4" twice: the first match was cut again, renamed
                return {"ok": False, "message": "Another recording with this file name is already in Bweh ("
                                                f"{match_title(res['mid'])}). Rename the file, then add it."}
        res["exists"] = True
        res["message"] += f" Match {res['mid']} was cut before: finished steps are reused."
    return res


# ---------------------------------------------------------------- jobs
STEPS = [  # (substring of an autocut stdout line, step shown to the user)
    ("prepare.py", "Preparing the video (join chapters / audio / small preview copy)"),
    ("features.py", "Listening for ball strikes + court motion"),
    ("people.py", "Finding the players (whole recording)"),
    ("bin_features", "Combining the features"),
    ("features ready", "Detecting the points"),
    ("full-match pose (", "Body pose over the whole match (optional, for cutting)"),
    ("serve detection by pose", "Finding serves (body pose)"),
    ("ball tracking inside each point", "Tracking the ball for point ends"),
    ("find more points: tracking", "Looking again at the gaps between clips (Find more points)"),
]


_TIED = None


def tied(p):
    """The programs a job starts (and whatever they start) end when Bweh does, also when Bweh is killed or crashes:
    a cut that went on unseen would work on the same files as the one started after reopening. A Windows job object
    whose only handle is ours does that. Returns p."""
    global _TIED
    if os.name != "nt":
        return p
    try:
        import ctypes
        from ctypes import wintypes as wt
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        if _TIED is None:
            class Basic(ctypes.Structure):
                _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wt.DWORD), ("c", ctypes.c_size_t),
                            ("d", ctypes.c_size_t), ("e", wt.DWORD), ("f", ctypes.c_size_t), ("g", wt.DWORD),
                            ("h", wt.DWORD)]

            class Ext(ctypes.Structure):
                _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]
            k.CreateJobObjectW.restype = wt.HANDLE
            k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
            k.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
            k.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
            h, x = k.CreateJobObjectW(None, None), Ext()
            x.basic.flags = 0x2000                      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not h or not k.SetInformationJobObject(h, 9, ctypes.byref(x), ctypes.sizeof(x)):
                return p
            _TIED = (k, h)
        _TIED[0].AssignProcessToJobObject(_TIED[1], int(p._handle))
    except Exception:  # noqa: BLE001  (only a safety net: the cut itself never depends on it)
        pass
    return p


class Jobs:
    def __init__(self):
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.jobs = read_json(JOBS_F, []) or []
        self.proc = None
        for j in self.jobs:
            if j["status"] == "running":
                j["status"], j["step"] = "interrupted", "The app was closed while this job ran. Carry on continues it."
                j["paused"] = True                      # its step times hold the hours Bweh was closed: not learnt from
        self._save()

    def _save(self):
        """A full disk or a held file must not end the worker (every later job then sat at "Starting" until Bweh was
        opened again, 2026-12-29): the list stays in memory and the next change writes it."""
        try:
            APPDIR.mkdir(parents=True, exist_ok=True)
            tmp = JOBS_F.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.jobs[-200:], indent=1), encoding="utf-8")
            tmp.replace(JOBS_F)
        except OSError as ex:
            print(f"jobs.json not written: {ex!r}", file=sys.stderr, flush=True)

    def snapshot(self):
        with self.lock:
            return [dict(j) for j in self.jobs]

    def get(self, jid):
        with self.lock:
            return next((j for j in self.jobs if j["id"] == jid), None)

    def add(self, inp, mid=None, start=None, render=True, settings=None, title=None, task=None, opts=None):
        s = load_settings()
        s.update({k: v for k, v in (settings or {}).items() if k in DEFAULTS})
        with self.lock:
            j = {"id": time.strftime("%Y%m%d-%H%M%S") + f"-{len(self.jobs) % 1000:03d}", "input": inp, "mid": mid,
                 "start": start, "render": render, "settings": s, "title": title, "status": "queued",
                 "step": "Waiting for the job before it" if self._busy() else "Starting",
                 "detail": "", "attempt": 0, "created": time.time(), "started": None, "ended": None,
                 "error": "", "result": {}, "task": task, "opts": opts or {}}
            j["log"] = str(LOGS / f"{j['id']}.log")
            self.jobs.append(j)
            self._save()
        self.wake.set()
        return j

    def _busy(self):
        return any(j["status"] == "running" for j in self.jobs)

    def update(self, j, **kw):
        with self.lock:
            if kw.get("step") and kw["step"] != j.get("step"):
                j.setdefault("stages", []).append([kw["step"], time.time()])     # when each step began (progress, ETA)
            j.update(kw)
            if kw.get("status") == "done" and not j.get("task") and not j.get("paused"):
                try:
                    learn_step_times(j)
                except Exception:
                    pass
            self._save()

    def cancel(self, jid):
        j = self.get(jid)
        if not j:
            return
        if j["status"] == "queued" or j["status"] == "interrupted":
            self.update(j, status="cancelled", step="Cancelled", ended=time.time())
        elif j["status"] == "running":
            j["cancel"] = True
            for p in [self.proc] + list(getattr(self, "hprocs", ())):
                if p and p.poll() is None:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)

    def requeue(self, jid):
        j = self.get(jid)
        if j and j["status"] in ("failed", "cancelled", "interrupted"):
            self.update(j, status="queued", step="Starting", error="", attempt=0, cancel=False, ended=None, stages=[])
            self.wake.set()

    def remove(self, jid):
        with self.lock:
            self.jobs = [j for j in self.jobs if not (j["id"] == jid and j["status"] not in ("running",))]
            self._save()

    # -- worker
    def run_forever(self):
        awake = False                       # Windows idle sleep is held off while the queue has work (awake.py)
        while not getattr(self, "closing", False):
            nxt = None
            with self.lock:
                q = [j for j in self.jobs if j["status"] == "queued"]   # speed-boost setups wait for other jobs
                nxt = next((j for j in q if j.get("task") != "boost"), q[0] if q else None)
            if nxt is None:
                if awake:
                    AWAKE.release()
                    awake = False
                self.wake.wait(5)
                self.wake.clear()
                continue
            if not awake:
                AWAKE.acquire()
                awake = True
            try:
                self._run(nxt)
            except Exception as ex:
                try:
                    self.update(nxt, status="failed", step="Failed", error=f"app error: {ex!r}", ended=time.time())
                except Exception as ex2:  # noqa: BLE001  (the worker must live on: the next jobs need it)
                    print(f"job {nxt.get('id')} not marked as failed: {ex2!r}", file=sys.stderr, flush=True)
                    nxt["status"] = "failed"

    def _cmd(self, j):
        if j.get("task") == "cam2":                       # camera B analysis (cam2_analyze.py), not a cut
            return [sys.executable, "-u", "cam2_analyze.py", j["mid"]]
        if j.get("task") == "deep":                       # deep analysis for training (deep_analysis.py), not a cut
            return [sys.executable, "-u", "deep_analysis.py", j["mid"]]
        if j.get("task") == "recording":                  # the full recording made again, no cutting (autocut.py)
            return [sys.executable, "-u", "autocut.py", j["input"], "--id", j["mid"], "--get-recording"]
        if j.get("task") == "speedpack":                  # graphics-card PyTorch for this PC (speed_pack.py)
            return [sys.executable, "-u", "speed_pack.py", "install", j["input"]]
        if j.get("task") == "boost":                      # a speed boost: download, set up, self-test (boosts.py)
            return [sys.executable, "-u", "boosts.py", "try", j["input"]]
        if j.get("task") == "share":                      # a copy of the app to give away (share_build.py)
            o = j.get("opts") or {}
            return ([sys.executable, "-u", "share_build.py", j["input"]] + (["--zip"] if o.get("zip") else [])
                    + (["--release"] if o.get("zip") and o.get("release") else []))
        s = j["settings"]
        c = [sys.executable, "-u", "autocut.py", j["input"]]
        if j.get("mid"):
            c += ["--id", j["mid"]]
        if j.get("start") is not None:
            c += ["--start", f"{float(j['start']):.1f}"]
        if not j["render"]:
            c.append("--no-render")
            if (j.get("start") in (None, 0, 0.0) and s.get("confirm_start", True) and s.get("auto_start", True)
                    and os.environ.get("BWEH_AUTO_START", "1") != "0"):
                c.append("--skip-warmup")             # looking for the start: don't analyse the warm-up
        if s.get("show_faults"):
            c.append("--keep-faults")
        c += ["--start-new-game", s["start_new_game"], "--start-other", s["start_other"], "--end", s["end"]]
        if not s.get("use_ball", True):
            c.append("--no-ball")
        if not s.get("use_pose", True):
            c.append("--no-pose")
        if s.get("more_points"):
            c.append("--more-points")
        return c

    def _run(self, j):
        LOGS.mkdir(parents=True, exist_ok=True)
        early, self._early = getattr(self, "_early", None), None
        if early is not None:           # left by a cut that was stopped or failed: this one took it for its own helpers
            early.join(60)              # and got no guesses, players or server (2026-12-29)
            if j["status"] != "queued" or self.get(j["id"]) is None:       # cancelled or removed meanwhile
                return
        self.update(j, status="running", started=time.time(), step="Starting", detail="")
        cmd = self._cmd(j)
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        rc = None
        with open(j["log"], "a", encoding="utf-8") as log:
            log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {subprocess.list2cmdline(cmd)}\n")
            for attempt in range(1, MAX_TRIES + 1):
                self.update(j, attempt=attempt, fatal=False)
                st = {"segs": 0, "tb": []}
                p = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.proc = tied(p)
                if attempt == 1 and not j.get("task") and (j.get("start") in (None, 0, 0.0) or self._look_missing(j)):
                    threading.Thread(target=self._quick_look, args=(j, p, env), daemon=True).start()
                buf = b""
                while True:
                    chunk = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(1)
                    if not chunk:
                        break
                    buf += chunk.replace(b"\r\n", b"\n")    # Windows line ends; a lone \r = progress bar update
                    while True:
                        m = re.search(rb"[\r\n]", buf)
                        if not m:
                            break
                        line, sep, buf = buf[:m.start()].decode("utf-8", "replace"), buf[m.start():m.end()], buf[m.end():]
                        if not line.strip():
                            continue
                        if sep == b"\n":
                            log.write(line + "\n"); log.flush()
                        self._parse(j, line, st)
                if buf.strip():
                    log.write(buf.decode("utf-8", "replace") + "\n")
                    self._parse(j, buf.decode("utf-8", "replace"), st)
                rc = p.wait()
                self.proc = None
                if getattr(self, "closing", False):     # Bweh closes: not a crash. It stays "running", so the next start
                    return                              # finds it interrupted and carries on
                if rc == 0 or j.get("cancel") or j.get("fatal") or j.get("task") in ("share", "speedpack", "boost"):
                    break
                j["error"] = st["tb"][-1] if st["tb"] else ""
                env = _boost_fallback(j, env, attempt, rc, log)
                if attempt < MAX_TRIES:
                    msg = f"The cut stopped with an error (try {attempt} of {MAX_TRIES}); trying again in 10 s"
                    log.write(f"{msg} (code {rc})\n"); log.flush()
                    self.update(j, step="Crashed, resuming (finished steps are kept)", detail=msg)
                    for _ in range(10):
                        if j.get("cancel"):
                            break
                        time.sleep(1)
                    if j.get("cancel"):
                        break
            if rc != 0 and not j.get("cancel") and j.get("blamed"):
                _boost_restore(j, log)
        if j.get("cancel"):
            self.update(j, status="cancelled", step="Cancelled", ended=time.time())
            return
        if rc != 0:
            self.update(j, status="failed", step="Failed", ended=time.time(), error=_plain_error(j, rc))
            return
        self._finish(j)

    def _look_missing(self, j):
        """A cut carried on after Bweh was closed in the middle: the quick look may never have finished."""
        mid = j.get("mid")
        return bool(mid) and quick.look(mid) is None and not (OUT / mid / "score.json").exists()

    def kill(self):
        """Closing Bweh: stop the cut and everything running beside it, and start nothing any more."""
        self.closing = True
        for j in self.jobs:
            if j["status"] == "running":
                j.pop("carried", None)          # closed on purpose, not a crash: it may carry on every time
        self._save()
        for p in [self.proc] + list(getattr(self, "hprocs", ())):
            if p and p.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)

    def interrupted(self, mid):
        """The newest cut of a match, when closing Bweh (or a crash) stopped it in the middle: its id, else None."""
        with self.lock:
            js = [j for j in self.jobs if j.get("mid") == mid and not j.get("task")]
            j = max(js, key=lambda j: j.get("created") or 0, default=None)
            return j["id"] if j and j["status"] == "interrupted" else None

    def carry_on(self):
        """Bweh opens again after it was closed (or crashed) during a cut: the cut goes on by itself. Once per cut:
        one that stops Bweh every time then waits for Carry on. -> the matches it goes on with"""
        out = []
        js = [j for j in self.snapshot() if j["status"] == "interrupted"]
        ids = [self.interrupted(mid) for mid in sorted({j["mid"] for j in js if j.get("mid") and not j.get("task")})]
        # a link still downloading has no match number yet; Get the full recording back is no cut
        ids += [j["id"] for j in js if j.get("task") == "recording" or not (j.get("mid") or j.get("task"))]
        for jid in ids:
            j = self.get(jid or "")
            # a recent one only: an old cut given up on must not start months later
            if j and not j.get("carried") and time.time() - (j.get("started") or j.get("created") or 0) < 3 * 86400:
                j["carried"] = True
                self.requeue(j["id"])
                out.append(j.get("mid") or "")
        return out

    def _quick_look(self, j, cut, env):
        """Beside a new match's cut: as soon as the recording is copied, find the first and last serve and the players
        (quick_look.py), so the Quick questions come after minutes, not after the cut. Never touches the cut."""
        while cut.poll() is None and not (j.get("mid") and quick.video(j["mid"]).exists()):
            time.sleep(1)
        mid = j.get("mid")
        if not mid or j.get("cancel") or not quick.video(mid).exists() or quick.look(mid) is not None:
            return
        LOGS.mkdir(parents=True, exist_ok=True)
        self.hprocs = getattr(self, "hprocs", set())
        with open(LOGS / f"quick_{mid}.log", "a", encoding="utf-8") as log:
            p = subprocess.Popen([self._cmd(j)[0], "-u", "quick_look.py", mid], cwd=SRC, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.hprocs.add(tied(p))
            rc = p.wait()
            self.hprocs.discard(p)
        if rc != 0 and not j.get("cancel"):
            quick.failed(mid, f"exit code {rc}")

    def _parse(self, j, line, st):
        t = line.strip()
        if j.get("task") == "cam2":
            if t.startswith("camera B"):
                self.update(j, step=t[:120])
            return
        if j.get("task") == "speedpack":
            if t.startswith("STEP: "):
                self.update(j, step=t[6:120], detail="")
            elif t.startswith("PROGRESS: "):
                self.update(j, detail=t[10:120])
            elif t.startswith("ERROR: "):
                j["error"] = t[7:]
            elif t.startswith("RESULT "):
                try:
                    j["result"] = json.loads(t[7:])
                except ValueError:
                    pass
            return
        if j.get("task") == "share":
            if t.startswith("STEP: "):
                self.update(j, step=t[6:120], detail="")
            elif t.startswith("PROGRESS: "):
                m = re.match(r"PROGRESS: ([\d.]+)/([\d.]+) \w+ (\w+)", t)     # "1.2/6.5 <unit> copied"
                if m:
                    pct = 100 * float(m.group(1)) / max(float(m.group(2)), 0.01)
                    self.update(j, detail=f"{pct:.0f} % ({m.group(1)} of {m.group(2)} GB {m.group(3)})")
            elif t.startswith("ERROR:"):
                self.update(j, error=t[6:].strip(), fatal=True)
            elif t.startswith("DONE "):
                parts = t[5:].split(" | ")
                self.update(j, result=dict(j.get("result") or {}, folder=parts[0],
                                           zip=parts[1] if len(parts) > 1 else None))
            return
        if j.get("task") == "deep":
            if t.startswith("STEP: "):
                self.update(j, step=t[6:120], detail="")
            elif t.startswith("ERROR:"):
                self.update(j, error=t[6:].strip())
            else:
                det = helper_progress(t)
                if det:
                    self.update(j, detail=det)
            return
        m = re.match(r"match id (\S+) \((\w+): (.*)\)$", t)
        if m:
            title = j.get("title") or (f"GoPro recording {m.group(1)}" if m.group(2) == "folder" else m.group(3)[:120])
            self.update(j, mid=m.group(1), kind=m.group(2), title=title)
            return
        if t.startswith("ERROR:"):
            self.update(j, error=t[6:].strip(), fatal=True)
            return
        if t.startswith("no stitched video"):     # retrying can't bring the video back (2026-12-18: 4 identical crashes)
            self.update(j, error="The app's copy of the video is missing. Cut it again from the original video.",
                        fatal=True)
            return
        if t.startswith("Traceback") or re.match(r"^[\w.]+(Error|Exception|BadZipFile)\b", t):
            st["tb"].append(t[:400])
        if t.startswith("[download]"):
            pm = re.search(r"(\d+(?:\.\d+)?)%", t)
            self.update(j, step="Downloading the video", detail=t[10:].strip()[:120] if pm else j.get("detail", ""))
            return
        if t.startswith("downloaded ") or t.startswith("already downloaded"):
            self.update(j, detail=t[:160])
            return
        for key, name in STEPS:
            if key in t and (t.startswith(">") or not key.endswith(".py")):
                self.update(j, step=name, detail="")
                return
        m = re.match(r"\s*ball: tracked (\d+)/(\d+)", t)
        if m:
            self.update(j, detail=f"{m.group(1)} of {m.group(2)} points")
            return
        m = re.match(r"Auto match start: ([\d.]+)s", t)
        if m:
            self.update(j, result=dict(j.get("result") or {}, auto_start=float(m.group(1))))
            return
        m = re.match(r"Auto match start unsure: ([\d.]+)s", t)
        if m:                                   # not confident: only pre-selects the start the user is asked to confirm
            self.update(j, result=dict(j.get("result") or {}, start_guess=float(m.group(1))))
            return
        if t.startswith("serves: found"):
            self.update(j, detail=t[:160])
            return
        m = re.match(r"(\d+) points \((\d+) faults/lets cut, (\d+) marked.*?, ([\d.]+) min of play\. "
                     r"Match-start guess (\d+)s, used (\d+)s", t)
        if m:
            res = dict(j.get("result") or {}, points=int(m.group(1)), faults=int(m.group(2)), new_games=int(m.group(3)),
                       play_min=float(m.group(4)), guess=float(m.group(5)), used=float(m.group(6)))
            try:          # far too few points for the footage: say so plainly (the cut itself is unchanged)
                fm = _footage_min(j)
                if fm and fm > 20 and res["points"] / fm < FEW_POINTS_PER_MIN:
                    res["few"] = round(fm)
                else:
                    res.pop("few", None)
            except Exception:  # noqa: BLE001
                pass
            self.update(j, result=res, step="Points detected", detail=f"{m.group(1)} points, {m.group(4)} min of play")
            if int(m.group(6)) > 0 or not j["settings"].get("confirm_start", True):   # the final cut (not the start search)
                self._start_helpers_early(j)
            return
        if t.startswith(">") and "ffmpeg" in t and ("seg_" in t or (j.get("render") and " -ss " in t and "-t " in t)):
            # (autocut prints long commands cut short, so "seg_" is often missing: a timed slice = a clip being made)
            st["segs"] += 1
            n = (j.get("result") or {}).get("points")
            self.update(j, step="Rendering the points-only video",
                        detail=f"{st['segs']} new clips encoded" + (f" (of {n} points; already-made clips are reused)" if n else ""))
            return
        if t.startswith(">") and "concat" in t:
            self.update(j, step="Joining the clips", detail="")
            return
        m = re.match(r"rendered (.+?\.mp4)", t)
        if m:
            self.update(j, result=dict(j.get("result") or {}, video=Path(m.group(1)).name))
            return
        if t.startswith("deleted:"):
            self.update(j, detail=t[:200])

    def _scoring_helpers(self, j, mid):
        """After the final cut: pose per point (which end serves, new games -> work/<id>/serves.csv) and the who-won
        guesses (output/<id>/suggested_winners.json, merged into score.json as "suggested"; the user's marks untouched).
        Both feed the review window (camera checks, guesses, "Only points to check"). Failures never fail the cut.
        Speed (the user 2026-12-02): they only need points.csv, so they start as soon as the cut list is written (while
        the points video renders), in two lanes side by side: pose / calls / players, and the rally reader (the
        longest, ~15 min). The guesses wait for both."""
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        py = self._cmd(j)[0]                      # the GUI's job class swaps in a console python here
        thorough = bool(j["settings"].get("thorough_cut"))
        lane_a = [("Finding the server on each point (pose)", ["serve_pose.py", "run", mid, "--clips", "auto"]),
                  ("Listening for score calls", ["score_calls.py", mid]),
                  ("Finding the players (pictures to name them)", ["players.py", mid])]
        if thorough:                # "Thorough cutting (overnight, slower)": 1-3 h GPU, reader stops at the visual end
            lane_b = [("Tracking the players at full resolution (slow)", ["track_full.py", "all", mid]),
                      ("Reading the rallies (ball tracking)", ["rally_reader.py", mid])]
        else:                       # fast (default): no full-res tracking; the reader reads each whole clip
            lane_b = [("Reading the rallies (ball tracking)", ["rally_reader.py", mid, "--no-vis-end"])]
        last = [("Guessing who won each point", ["suggest_winners.py", mid, "--write"])]
        lock = threading.Lock()
        self.hprocs = getattr(self, "hprocs", set())
        with open(j["log"], "a", encoding="utf-8") as log:
            def write(t):
                with lock:
                    log.write(t); log.flush()
            write("=== cutting mode: " + ("THOROUGH (full-res player tracking, reader uses the visual end)\n"
                                        if thorough else "FAST (full-res player tracking skipped; the rally reader "
                                        "reads whole clips; Settings: Thorough cutting = the slow mode)\n"))
            self.update(j, result=dict(j.get("result") or {}, cut_mode="thorough" if thorough else "fast"))

            def run_lane(steps):
                for name, args in steps:
                    if j.get("cancel"):
                        return
                    if self.proc is None:           # not while the render still shows its own progress
                        self.update(j, step=name, detail="")
                    cmd = [py, "-u"] + args
                    write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {subprocess.list2cmdline(cmd)}\n")
                    p = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    self.hprocs.add(tied(p))
                    for raw in p.stdout:            # to the log + a progress line on the card (track15 = 1-3 h)
                        line = raw.decode("utf-8", "replace").rstrip()
                        write(line + "\n")
                        det = helper_progress(line)
                        if det and self.proc is None:
                            self.update(j, detail=det)
                    rc = p.wait()
                    self.hprocs.discard(p)
                    if rc != 0:
                        write(f"{name}: exit code {rc} (the cut is fine; the review just has less help)\n")
            tb =threading.Thread(target=run_lane, args=(lane_b,), daemon=True)
            tb.start()
            run_lane(lane_a)
            tb.join()
            run_lane(last)

    def _start_helpers_early(self, j):
        """The cut list is written and the points video is rendering: start the helpers now (they don't need the video)."""
        mid = j.get("mid")
        d = OUT / mid if mid else None
        if (getattr(self, "_early", None) is None and j["render"] and not j.get("task") and d
                and (d / "points.csv").exists() and os.environ.get("BWEH_HELPERS_EARLY", "1") != "0"):
            self._early = threading.Thread(target=self._scoring_helpers, args=(j, mid), daemon=True)
            self._early.start()

    def _finish(self, j):
        if j.get("task") == "cam2":
            self.update(j, status="done", step="Camera 2 analysed", detail="", ended=time.time())
            return
        if j.get("task") == "recording":
            self.update(j, status="done", step="The full recording is back", detail="", ended=time.time())
            return
        if j.get("task") == "speedpack":
            r = j.get("result") or {}
            self.update(j, status="done", step="Speed-up installed: restart Bweh to use it",
                        detail=r.get("check") or "", ended=time.time())
            try:                             # an RTX card: TensorRT for RTX comes with it (under a minute)
                import boosts
                bid = boosts.default_boost()
                if bid:
                    boost_job(bid)
            except Exception as ex:  # noqa: BLE001
                print(f"(speed boost not queued: {ex})", file=sys.stderr, flush=True)
            return
        if j.get("task") == "boost":
            r = j.get("result") or {}
            self.update(j, status="done", step="Speed boost works: used from the next cut on",
                        detail=(f"checked on {'match ' + r['match'] if r.get('match') else 'sample pictures'}, about "
                                f"{r.get('speed', 0):.1f}x on the AI models" if r.get("speed") else ""),
                        ended=time.time())
            return
        if j.get("task") == "share":
            r = j.get("result") or {}
            self.update(j, status="done", step="Copy ready" + (" (folder + zip)" if r.get("zip") else ""),
                        detail=r.get("zip") or r.get("folder") or "", ended=time.time())
            return
        if j.get("task") == "deep":         # deep_analysis.py wrote its own files + the mark; nothing else to do
            ok = deep_done(j.get("mid"))
            self.update(j, status="done", step="Deep analysis done" if ok else "Deep analysis finished (no mark?)",
                        detail="", ended=time.time())
            return
        mid = j.get("mid")
        res = j.get("result") or {}
        try:
            import boosts
            boosts.count_cut()                  # TensorRT's long setup is offered from the second cut on
        except Exception:  # noqa: BLE001
            pass
        d = OUT / mid if mid else None
        needs_start = not j["render"] and j["settings"].get("confirm_start", True)
        if d and d.exists():
            first = j.get("start") == 0 or (j.get("start") is None and not (d / "start_candidates.csv").exists())
            if first and (d / "points.csv").exists():
                shutil.copy2(d / "points.csv", d / "start_candidates.csv")   # the start check lists these
            aj = read_json(d / "app_job.json", {}) or {}
            # a name typed by hand (card rename / New match) wins over the job's own: the user 2026-12-06 renamed
            # 3276 while it cut and the finished job put "GoPro recording 3276" back
            title = aj.get("title") if aj.get("title_fixed") and aj.get("title") else (j.get("title") or aj.get("title"))
            aj.update(input=j["input"], title=title, settings=j["settings"],
                      last_job=j["id"], needs_start=needs_start, updated=time.time())
            for k in ("sets_plan", "match_tb", "games", "camera_follows", "roster", "lineups", "title_fixed"):   # from the New match window
                if k in (j.get("opts") or {}):
                    aj[k] = j["opts"][k]
            if "guess" in res and j.get("start") in (None, 0, 0.0):
                aj["guess"] = res["guess"]
            if j.get("start") not in (None, 0, 0.0):
                aj["start"] = j["start"]
                aj["start_auto"] = bool(j.get("auto"))
            elif j["render"] and j.get("start") is not None:       # every point kept: an earlier start is no longer it
                aj["start"], aj["start_auto"] = 0.0, bool(j.get("auto"))
            if j["render"]:
                aj["start_unsure"] = bool(j.get("auto") and j.get("unsure"))   # carried on with a guess: check it
            auto = res.get("auto_start")
            if first and (auto is not None or res.get("start_guess") is not None):
                aj["guess"] = auto if auto is not None else res["start_guess"]   # the warm-up finder's pick
            # the user 2026-12-12: an unsure guess carries on too (a wrong one costs no more than asking: re-pick it
            # later); the card then says "Start guessed · check it". No guess at all still asks.
            unsure = auto is None and res.get("start_guess") is not None
            pick = auto if auto is not None else res.get("start_guess")
            told = quick.answers(mid).get("start")      # answered in the Quick questions: the user's word, always used
            if told is not None:
                pick, unsure = quick.cut_start(told), False
                aj["guess"] = pick
            elif pick is None:                          # the finder has no answer: the quick look's guess, else
                pick, unsure = (quick.look(mid) or {}).get("start"), True      # everything from the first point on
                pick = quick.cut_start(pick) if pick is not None else 0.0
            go_on = (needs_start and first and (told is not None or (j["settings"].get("auto_start", True)
                     and os.environ.get("BWEH_AUTO_START", "1") != "0")))
            if go_on:
                aj["needs_start"] = False
            write_job(d, aj)
            if go_on:
                # the warm-up made the start clear: carry on as if it was picked (Match start tab can still change it)
                self.update(j, status="done", step=(f"Match start {'guessed' if unsure else 'found'}: "
                                                    f"{int(pick) // 60}:{int(pick) % 60:02d}"), detail="", result=res,
                            ended=time.time())
                confirm_start(mid, pick, auto=told is None, unsure=unsure)
                return
        early, self._early = getattr(self, "_early", None), None
        if early is not None:                   # started while the video rendered: wait for them to finish
            early.join()
        elif j["render"] and not needs_start and d and (d / "points.csv").exists():
            self._scoring_helpers(j, mid)
        if getattr(self, "closing", False):
            return
        if j.get("cancel"):                     # stopped during the last steps: not Done, Try again carries on
            self.update(j, status="cancelled", step="Cancelled", detail="", ended=time.time())
            return
        self.update(j, status="needs_start" if needs_start else "done",
                    step="Quick questions are waiting" if needs_start else "Done", detail="", result=res, ended=time.time())


def helper_progress(line):
    """A progress text for the job card from a scoring helper's output line, or None."""
    m = re.search(r"(?:track15|pose|far pass) \S+: (\d+)/(\d+) frames(?:.*?, (\d+) min$)?", line)
    if m:
        a, b = int(m.group(1)), max(1, int(m.group(2)))
        txt = f"{100 * a / b:.0f} % of the frames"
        if m.group(3) and line.lstrip().startswith("track15"):
            txt += f" · {int(m.group(3))} min so far"
        return txt
    m = re.match(r"\S+ \w+ (\d+)/(\d+): ", line.strip())      # ext_ball (rally reader): one point per line
    if m:
        return f"point {int(m.group(1)) + 1} of {m.group(2)}"
    return None


# ---------------------------------------------------------------- progress: "Step 9 of 16 · about 35 min left"
# A cut is two jobs to the user's eye: job 1 reads the whole recording and finds the match start, job 2 cuts from the
# start and prepares the review. One step list covers both (the user 2026-12-01: "step 1 of x ... approximate times").
# Each step's time = seconds per unit x units: minutes of footage, candidate points (job 1, warm-up included) or match
# points; the rates are learnt from finished jobs on this PC (step_times.json), starting from the 3275 timings.
PIPE = [  # key, shown name, unit
    ("prepare", "Preparing the video", "min"),
    ("listen", "Listening for ball strikes and court motion", "min"),
    ("people", "Finding the players", "min"),
    ("detect", "Detecting the points", "min"),
    ("serves", "Finding serves", "cand"),
    ("ball", "Tracking the ball for point ends", "cand"),
    ("recut", "Cutting from the match start", "min"),
    ("render", "Making the points video", "pt"),
    ("srvpose", "Finding the server on each point", "pt"),
    ("calls", "Listening for score calls", "pt"),
    ("pics", "Pictures to name the players", "pt"),
    ("track", "Tracking the players at full resolution", "pt"),
    ("rally", "Reading the rallies", "pt"),
    ("guess", "Guessing who won each point", "pt"),
]
PIPE_NAME = {k: n for k, n, _ in PIPE}
PIPE_UNIT = {k: u for k, _, u in PIPE}
RATE0 = {"prepare": 3.5, "listen": 2.1, "people": 8.4, "detect": 0.5, "serves": 8.0, "ball": 11.5, "recut": 2.3,
         "render": 3.2, "srvpose": 0.25, "calls": 0.1, "pics": 1.8, "track": 40.0, "rally": 6.0, "guess": 0.1}   # 3275 (job 1, job 2's cut + clips) and 3274's helpers; replaced by this PC's own runs
# The same on a processor alone, measured (2026-12-24, Ryzen 7 7700, 10 minutes of footage in 98 min; a 2-hour recording
# works out at about 20 h): the card said "10 min left" for hours.
RATE0_CPU = dict(RATE0, prepare=5.6, listen=1.0, people=144.0, detect=5.5, serves=109.0, ball=118.0, recut=1.7,
                 render=12.2, calls=1.3, pics=111.0, guess=0.23)
AI_STEPS = ("people", "serves", "ball", "pics")   # the steps that wait on the AI models
ON_CPU = None             # True / False once the start-up check knows if the AI models have a graphics card (gui.speed_check)
STEP_TIMES_F = APPDIR / "step_times.json"
_STEP_KEYS = [  # (start of a job's step text, key in job 1 / a one-job cut, key in job 2)
    ("Preparing", "prepare", "recut"), ("Listening for ball", "listen", "recut"),
    ("Finding the players (whole", "people", "recut"), ("Finding the players (slowest", "people", "recut"), ("Combining", "detect", "recut"),
    ("Detecting the points", "detect", "recut"), ("Points detected", "detect", "recut"),
    ("Body pose over", "serves", "recut"), ("Finding serves", "serves", "recut"),
    ("Tracking the ball for point ends", "ball", "recut"), ("Rendering", "render", "render"),
    ("Joining the clips", "render", "render"), ("Finding the server on each", "srvpose", "srvpose"),
    ("Listening for score calls", "calls", "calls"), ("Finding the players (pictures", "pics", "pics"),
    ("Tracking the players at full", "track", "track"), ("Reading the rallies", "rally", "rally"),
    ("Guessing who won", "guess", "guess")]


def _job_part(j):
    """1 = reads the whole recording (finds the start), 2 = cuts from a picked start, 0 = one job does it all."""
    if not j.get("render"):
        return 1
    return 2 if j.get("start") not in (None, 0, 0.0) else 0


def _step_key(j, step):
    part = _job_part(j)
    for pre, k1, k2 in _STEP_KEYS:
        if (step or "").startswith(pre):
            return k2 if part == 2 else k1
    return None


def _pipe_keys(j):
    s = j.get("settings") or {}
    keys = [k for k, _, _ in PIPE]
    if _job_part(j) == 0:
        keys.remove("recut")
    if not s.get("thorough_cut"):
        keys.remove("track")
    return keys


def _media_minutes(paths):
    tot = 0.0
    for p in paths:
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                               capture_output=True, text=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            m = float(r.stdout.strip() or 0)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        if not m:           # one part can't be read (still being copied, damaged): the length isn't known
            return None
        tot += m
    return tot / 60 if tot else None


_FOOTAGE = {}
# A doubles match has about 1-1.5 points a minute; under 0.3 a minute over 20+ min means the court or the players
# weren't seen (2026-12-18: a friend's 95-min match came out as 4 points).
FEW_POINTS_PER_MIN = 0.3


def _footage_min(j):
    if j.get("footage_min"):
        return j["footage_min"]
    mid = j.get("mid")
    if (j["id"], mid) in _FOOTAGE:
        return _FOOTAGE[(j["id"], mid)]
    paths = []
    if mid and (WORK / mid / f"match_{mid}.mp4").exists():
        paths = [WORK / mid / f"match_{mid}.mp4"]
    else:
        inp = Path(j.get("input") or "")
        if inp.is_file():
            from autocut import camera_parts
            paths = camera_parts(inp)       # a DJI recording: every part of it, not only the first
        elif inp.is_dir() and mid:
            paths = sorted(x for x in inp.iterdir() if x.suffix.lower() in (".mp4", ".mov") and mid in x.stem)
    m = _media_minutes(paths) if paths else None
    if m:                                          # not known yet (still downloading): asked again
        _FOOTAGE[(j["id"], mid)] = m               # asked once per job (ffprobe), not on every refresh
    if m and JOBS:
        live = JOBS.get(j["id"])
        if live is not None:
            live["footage_min"] = round(m, 2)      # kept in jobs.json for learning the step times
    return m


def _units(j, jobs):
    """{unit: amount} for this job's cut: footage minutes, candidate points, match points (estimated until known)."""
    fm = _footage_min(j)
    firsts = [x for x in jobs if x.get("mid") == j.get("mid") and _job_part(x) == 1
              and (x.get("created") or 0) <= (j.get("created") or 0) and (x.get("result") or {}).get("points")]
    first = max(firsts, key=lambda x: x.get("created") or 0) if firsts else None
    res = j.get("result") or {}
    part = _job_part(j)
    cand = (first or {}).get("result", {}).get("points") if part == 2 else res.get("points")
    if not cand and fm:
        cand = 1.4 * fm                                # 3275: 167 points in 118 min of footage
    pts = res.get("points") if part != 1 else None
    if not pts and cand:
        pts = 0.92 * cand                              # the warm-up's points are left out
    return {"min": fm, "cand": cand, "pt": pts, "fix": 1}


def _too_slow(k, cpu):
    """More seconds per unit than any PC takes: Bweh was closed or the PC slept during that step (2026-12-30: a friend's
    cut was closed for 9 hours, and the next match was shown as 7.5 hours; it took one)."""
    return 12 * (RATE0_CPU if cpu else RATE0)[k]


def _learnt():
    """The step times learnt on this PC; none if they come from before a speed-up was added or taken away."""
    got = read_json(STEP_TIMES_F, {}) or {}
    if got and got.get("_v") != 2:                    # may hold a night Bweh was closed as one slow step: checked once
        got = {k: v if k == "_cpu" else [x for x in v if x <= _too_slow(k, got.get("_cpu"))]
               for k, v in got.items() if k == "_cpu" or (k in RATE0 and isinstance(v, list))}
    return got if ON_CPU is None or got.get("_cpu", ON_CPU) == ON_CPU else {}


def _rates():
    """({key: seconds per unit}, the keys learnt from this PC's own cuts)."""
    got = _learnt()
    out = dict(RATE0_CPU if (got.get("_cpu") if ON_CPU is None else ON_CPU) else RATE0)
    own = {k for k in out if got.get(k)}
    for k in own:
        v = got[k]
        out[k] = sorted(v)[len(v) // 2]               # median of the last few runs
    return out, own


def _pace(est, own, took):
    """How much slower (or faster) this PC runs the AI steps than the starting times say, from the steps of this cut
    that are done ({key: seconds}). 1.0 until there's enough to go by, or once the PC has its own times."""
    ks = [k for k in AI_STEPS if k in took and k not in own and est(k)]
    e = sum(est(k) for k in ks)
    return min(max(sum(took[k] for k in ks) / e, 0.3), 20.0) if e > 60 else 1.0


def _durations(j):
    """{key: seconds} of the steps this job went through (from its stage times)."""
    st = j.get("stages") or []
    end = j.get("ended") or time.time()
    out = {}
    for n, (step, t0) in enumerate(st):
        k = _step_key(j, step)
        t1 = st[n + 1][1] if n + 1 < len(st) else end
        if k:
            out[k] = out.get(k, 0.0) + max(0.0, t1 - t0)
    return out


def learn_step_times(j):
    jobs = JOBS.snapshot() if JOBS else []
    u = _units(j, jobs)
    got = _learnt()
    if ON_CPU is not None:
        got["_cpu"] = ON_CPU
    got["_v"] = 2
    for k, sec in _durations(j).items():
        amt = u.get(PIPE_UNIT.get(k))
        if amt and 2 < sec <= amt * _too_slow(k, got.get("_cpu")):
            got[k] = (got.get(k, []) + [round(sec / amt, 3)])[-8:]
    APPDIR.mkdir(parents=True, exist_ok=True)
    STEP_TIMES_F.write_text(json.dumps(got, indent=1), encoding="utf-8")


def _fraction(detail):
    m = re.search(r"(\d+) of (\d+)", detail or "")
    if m and int(m.group(2)):
        return int(m.group(1)) / int(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?) ?%", detail or "")
    return float(m.group(1)) / 100 if m else None


def mins_text(sec):
    if sec is None:
        return ""
    m = int(round(sec / 60))
    if m < 1:
        return "under a minute"
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def job_progress(j, jobs=None):
    """{"n", "of", "left" (s or None), "text", "lines"} for a running / queued cut, or None for other jobs."""
    if j.get("task") or j.get("status") not in ("running", "queued"):
        return None
    jobs = jobs if jobs is not None else (JOBS.snapshot() if JOBS else [])
    keys = _pipe_keys(j)
    u = _units(j, jobs)
    rates, own = _rates()
    part = _job_part(j)
    cur = _step_key(j, j.get("step")) if j.get("status") == "running" else None
    if cur not in keys:
        cur = "recut" if part == 2 else keys[0]
    i = keys.index(cur)
    done_d = _durations(j)

    def est0(k):
        amt = u.get(PIPE_UNIT[k])
        return rates[k] * amt if amt else None
    left, lines = 0.0, []
    st = j.get("stages") or []
    t_cur = next((t for s_, t in reversed(st) if _step_key(j, s_) == cur), None)
    el = time.time() - t_cur if t_cur and j.get("status") == "running" else 0.0
    f = _fraction(j.get("detail"))
    took = {k: done_d[k] for k in keys[:i] if done_d.get(k)}
    if part == 2:                                     # the first half of this cut is its own job
        for x in jobs:
            if x.get("mid") == j.get("mid") and _job_part(x) == 1 and x.get("status") in ("done", "needs_start"):
                took.update({k: d for k, d in _durations(x).items() if k in AI_STEPS and d > 30})
    if f and f > 0.03 and el > 20:
        took[cur] = el / f
    pace = _pace(est0, own, took)

    def est(k):
        e = est0(k)
        return e * pace if e is not None and k in AI_STEPS and k not in own else e
    for n, k in enumerate(keys):
        e = est(k)
        if n < i:
            lines.append(("done", PIPE_NAME[k], done_d.get(k)))
        elif n == i:
            if f and f > 0.03 and el > 20:
                r = el * (1 - f) / f
            elif e is not None:
                r = max(e - el, 0.1 * e, 0.25 * (el - e))      # well over its time: likely a good while still
            else:
                r = None
            lines.append(("now", PIPE_NAME[k], r))
            left = None if (left is None or r is None) else left + r
        else:
            lines.append(("todo", PIPE_NAME[k], e))
            left = None if (left is None or e is None) else left + e
    text = f"Step {i + 1} of {len(keys)}" + (f" · about {mins_text(left)} left" if left is not None else "")
    # share of the job done, by time where known (the taskbar icon fills with it)
    spent = sum(d for k, d in done_d.items() if d and k in keys[:i]) + el
    frac = spent / (spent + left) if left is not None and spent + left > 0 else i / len(keys)
    return {"n": i + 1, "of": len(keys), "left": left, "text": text, "lines": lines, "frac": min(max(frac, 0.0), 1.0)}


def progress_tip(p):
    if not p:
        return ""
    out = []
    for state, name, sec in p["lines"]:
        mark = {"done": "✓", "now": "▶", "todo": "·"}[state]
        t = mins_text(sec) if sec is not None else ""
        out.append(f"{mark} {name}" + (f"  ({t}{' left' if state == 'now' else ''})" if t else ""))
    return "\n".join(out)


JOBS: Jobs = None


LISTS = APPDIR / "file_lists"


def write_file_list(files):
    """Several video files picked in New match, to be joined into one match: a .bwehfiles list (autocut input).
    Named after the first file, so the match id reads e.g. IMG_5392_and_3_more."""
    from autocut import file_match_id
    fs = [str(Path(f).resolve()) for f in files]
    LISTS.mkdir(parents=True, exist_ok=True)
    p = LISTS / f"{file_match_id(Path(fs[0]))}_and_{len(fs) - 1}_more.bwehfiles"
    p.write_text("\n".join(fs) + "\n", encoding="utf-8")
    return str(p)


def new_match_jobs_like(body, items):
    """The same New match settings for more recordings (Jon 2026-12-18: inbox clips, several files as separate
    matches): each item {"input", "mid"} its own match, named from its own date unless the name was typed."""
    from review import suggest_title
    jobs, errs = [], []
    for k, it in enumerate(items, 2):
        b = dict(body, input=it["input"], mid=it.get("mid") or "")
        if body.get("title_fixed") and body.get("title"):
            b["title"] = f"{body['title']} ({k})"
        else:
            b["title"] = suggest_title(body.get("kind") or "", (), recording_date(it["input"], it.get("mid")))
        try:
            jobs.append(new_match_job(b))
        except Exception as ex:  # noqa: BLE001
            errs.append(f"{Path(str(it['input'])).name}: {ex}")
    return {"queued": len(jobs), "errors": errs}


def new_match_job(body):
    from fetch_url import full_link
    inp = full_link((body.get("input") or "").strip().strip('"'))
    info = inspect_input(inp)
    if not info.get("ok"):
        raise ValueError(info.get("message") or "Nothing to do")
    mid = (body.get("mid") or "").strip() or None
    if info.get("kind") == "folder" and info.get("mid") is None and not mid:
        raise ValueError("This folder holds several recordings: choose one.")
    if mid and not re.fullmatch(ID_RE, mid):
        raise ValueError("Match id: letters, digits, - and _ only.")
    s = load_settings()
    s.update({k: v for k, v in (body.get("settings") or {}).items() if k in DEFAULTS})
    confirm = s.get("confirm_start", True)
    # with the start check on: detect only (no render), from second 0, so every candidate point is listed
    start = 0.0 if confirm else None
    if inp and Path(inp).exists():
        inp = str(Path(inp).resolve())
        if Path(inp).is_file():
            from autocut import camera_parts
            late = [f.name for f in camera_parts(inp) if _being_copied(f)]
            if late:
                raise ValueError(f"{', '.join(late)} is still being copied, or another program has it open. "
                                 "Try again when that's done.")
        if info.get("kind") == "folder" and Path(inp).is_file():
            inp = str(Path(inp).parent)          # one GoPro chapter picked: use its folder + recording id
    mid = mid or (info.get("mid") if info.get("kind") == "folder" else None)
    if info.get("kind") == "file":               # video.mov and video.mp4 waiting together: one match id for both, so the
        from autocut import file_match_id        # second one took over the first one's work (2026-12-30)
        for j in JOBS.snapshot() if JOBS else []:
            o = Path(j.get("input") or "")
            if (j["status"] in ("queued", "running", "needs_start", "interrupted") and not j.get("task") and o.suffix and o.is_file()
                    and o.resolve() != Path(inp) and file_match_id(o) == info.get("mid")):
                raise ValueError(f"Another recording with this file name is already in the list ({o.name}). Rename the file, then add it.")
    title = (body.get("title") or "").strip() or None
    # the match name ('Mixed 8.5 Doubles – Sat Nov 29') goes on the job -> app_job.json -> match_title(); the review
    # page's Match setup starts from it and adds the teams
    # What was played (New match window): kept on the job -> app_job.json -> the match's score.json when it opens
    # the user 2026-12-06: the players' names typed when adding the match (any names, per match: never remembered
    # across matches) -> the Players window offers them to pick from; a name typed by hand is not overwritten by
    # Match setup's automatic name
    opts = {k: body[k] for k in ("sets_plan", "match_tb", "games", "camera_follows", "roster", "lineups", "title_fixed") if k in body}
    return JOBS.add(inp, mid=mid, start=start, render=not confirm, settings=s, title=title, opts=opts)


def deep_done(mid):
    """the match has a deep analysis (work/<id>/deep_analysis.json) made for the points it has now."""
    try:
        import deep_analysis
        return deep_analysis.is_done(mid)
    except Exception:  # noqa: BLE001
        return False


def deep_job(mid):
    """Queue "Deep analysis (for training)" for a finished match (deep_analysis.py: full-res player tracks + the
    reader with the visual end into its own file). Never touches what the user sees; one such job per match at a time."""
    if not (OUT / mid / "points.csv").exists():
        raise ValueError("Cut the match first.")
    for j in JOBS.snapshot():
        if j.get("mid") == mid and j.get("task") == "deep" and j["status"] in ("queued", "running"):
            return j
    return JOBS.add("", mid=mid, render=False, title=f"Deep analysis (for training) · {match_title(mid)}",
                    task="deep")


def share_job(dest, make_zip=False, release=False):
    """Queue "Make a copy to share": share_build.py copies the app to <dest>\\Bweh (+ Bweh.zip) and checks it for
    personal information. Waits like any job (one at a time)."""
    dest = str(Path(dest).resolve())
    if Path(dest) == ROOT or ROOT in Path(dest).parents or Path(dest) / "Bweh" == ROOT:
        raise ValueError("Pick a folder outside the app folder (for example a new folder on the Desktop).")
    for j in JOBS.snapshot():
        if j.get("task") == "share" and j["status"] in ("queued", "running"):
            raise ValueError("A copy is already being made (see the Jobs tab).")
    return JOBS.add(dest, render=False, title=f"Copy to share → {Path(dest) / 'Bweh'}", task="share",
                    opts={"zip": bool(make_zip), "release": bool(release)})


def _plain_error(j, rc):
    """What a failed job says on its card: what to do first, the program's own words last."""
    e = str(j.get("error") or "").strip()
    if j.get("fatal") or j.get("task") in ("share", "speedpack", "boost"):
        return e or f"It stopped with an error (code {rc}). Use Help → Report a problem."
    if re.search(r"No space left|WinError 112", e):
        return "The disk is full. Free some space, then press Try again: finished steps are kept."
    return ("It stopped with an error. Press Try again: finished steps are kept. If it stops again, use Help → Report a "
            f"problem. (Details: {e or f'code {rc}'})")


# reasons that have nothing to do with the graphics card (2026-12-29: a full disk switched the card off for good)
NOT_THE_CARD = re.compile(r"No space left|WinError 112|disk full|FileNotFoundError|PermissionError|IsADirectory|"
                          r"UnicodeDecodeError|JSONDecodeError|the app's copy of the video", re.I)


def _boost_restore(j, log):
    """The cut failed on the processor too, so the card or the boost wasn't the reason: back on."""
    was, j["blamed"] = j.get("blamed") or [], []
    try:
        import boosts
        import speed_pack
        for kind, i in was:
            boosts.set_status(i, status="working", note="")
            (speed_pack.ACTIVE if kind == "pack" else boosts.ACTIVE).write_text(i, encoding="utf-8")
            log.write(f"{i} back on: the cut fails without it too\n")
    except Exception as ex:  # noqa: BLE001
        log.write(f"(speed boost back on: {ex!r})\n")


def _boost_fallback(j, env, attempt, rc, log):
    """A cut crashed. With a speed boost on (boosts.py), it is switched off and the match resumes on the standard
    backend. A speed pack (the card itself) gets a second chance (the DirectX pack crashed once on 2026-12-19 and the
    re-run went through); after a second crash the rest of this match runs on the processor and the pack is off."""
    if j.get("task"):
        return env
    if str(j.get("step") or "").startswith("Preparing"):
        return env      # joining the files uses neither: a missing or unfinished file isn't their fault (2026-12-27)
    err = str(j.get("error") or "")          # a missing file of the speed-up itself (removed by a virus scanner) is its fault
    if NOT_THE_CARD.search(err) and not re.search(r"Could not find module|DLL load failed|[\\/]packs[\\/]", err, re.I):
        return env
    try:
        import boosts
        import speed_pack
        bid = boosts.active()
        if bid and env.get("BWEH_BOOST") != "none":
            boosts.fail(bid, f"the cut stopped (code {rc})")
            j.setdefault("blamed", []).append(["boost", bid])
            log.write(f"speed boost {bid} switched off after the crash; resuming without it\n")
            return dict(env, BWEH_BOOST="none", BWEH_TRT="none")
        pk = speed_pack.active()
        if pk and attempt >= 2 and env.get("BWEH_PACK") != "none":
            speed_pack.off()
            j.setdefault("blamed", []).append(["pack", pk])
            boosts.set_status(pk, status="off", told=False,
                              note=f"switched off after two crashes during a cut (code {rc})")
            log.write(f"speed pack {pk} switched off after two crashes; resuming on the processor\n")
            return dict(env, BWEH_PACK="none", BWEH_BOOST="none", BWEH_TRT="none", BWEH_CUDA="0", BWEH_TGPU="0")
    except Exception as ex:  # noqa: BLE001
        log.write(f"(speed boost fallback: {ex!r})\n")
    return env


def boost_job(bid):
    """Queue a speed boost's download + setup + self-test (boosts.py try ID). It waits for other jobs."""
    for j in JOBS.snapshot():
        if j.get("task") == "boost" and j["status"] in ("queued", "running"):
            raise ValueError("A speed boost is already being set up (see the Jobs tab).")
    import boosts
    return JOBS.add(bid, render=False, title=f"Speed boost: {boosts.BY_ID[bid]['title']}", task="boost")


def speedpack_job(kind):
    """Queue the graphics-card speed-up download (speed_pack.py install KIND). Waits like any job."""
    for j in JOBS.snapshot():
        if j.get("task") == "speedpack" and j["status"] in ("queued", "running"):
            raise ValueError("The speed-up is already being downloaded (see the Jobs tab).")
    import speed_pack
    return JOBS.add(kind, render=False, title=f"Speed-up for the {speed_pack.PACK[kind]['title']}", task="speedpack")


def original(mid):
    """Where the full recording can be made again from, while that is still there: the video link, or the user's own
    file / GoPro folder. "" = nowhere."""
    from autocut import read_file_list
    from fetch_url import is_url
    src = str(guess_input(mid) or "").strip().strip('"')
    if not src or is_url(src):
        return src
    p = Path(src)
    if p.is_dir():
        gopro = re.fullmatch(r"\d{4}", mid)
        return src if any(p.glob(f"GX??{mid}.MP4" if gopro else "*.*")) else ""
    if p.suffix.lower() == ".bwehfiles":
        n = sum(1 for x in p.read_text(encoding="utf-8").splitlines() if x.strip()) if p.exists() else 0
        return src if n and len(read_file_list(p)) == n else ""
    return src if p.is_file() else ""


def recording_job(mid):
    """Queue "Get the full recording back": the app's own full-size copy made again from the original."""
    if (WORK / mid / f"match_{mid}.mp4").exists():
        raise ValueError("This match's full recording is already there.")
    for j in JOBS.snapshot():
        if j.get("mid") == mid and j["status"] in ("queued", "running"):
            raise ValueError("A job for this match is already waiting or running (see the Jobs tab).")
    src = original(mid)
    if not src:
        raise ValueError("The original video of this match isn't where it was any more"
                         + (f" ({guess_input(mid)})" if guess_input(mid) else "") + ". Put it back, then try again.")
    return JOBS.add(src, mid=mid, render=False, title=f"Getting the full recording back · {match_title(mid)}",
                    task="recording")


def cam2_job(mid):
    """Queue the camera B analysis (bumps, court, ball, pose, score calls) as a job: one GPU job at a time."""
    return JOBS.add("", mid=mid, render=False, title=f"Camera 2 analysis · {match_title(mid)}", task="cam2")


def confirm_start(mid, start, render=True, auto=False, unsure=False):
    inp = guess_input(mid)
    if not inp:
        raise ValueError(f"Cannot tell where match {mid} came from (no app_job.json / source.json / concat list).")
    aj = read_json(OUT / mid / "app_job.json", {}) or {}
    s = dict(load_settings())
    s.update(aj.get("settings") or {})
    s["confirm_start"] = True
    for old in JOBS.snapshot():                  # the earlier "pick the start" job is answered now
        if old.get("mid") == mid and old["status"] == "needs_start":
            JOBS.update(JOBS.get(old["id"]), status="done", step="Match start picked")
    review.park_match_end(OUT / mid)
    j = JOBS.add(inp, mid=mid, start=float(start) if start is not None else None, render=render, settings=s,
                 title=match_title(mid))
    if auto:
        JOBS.update(j, auto=True, unsure=bool(unsure))
    return j


def quick_plan(mid, start):
    """What the answer "the first serve is at start" means for the cut: "kept" (it already begins there), "later" (the
    first part is still running and picks it up) or "recut" (the last part is made again from there)."""
    if start is None:
        return "kept"
    aj = read_json(OUT / mid / "app_job.json", {}) or {}
    live = [j for j in JOBS.snapshot() if j.get("mid") == mid and not j.get("task") and j["status"] in ("queued", "running")]
    if any(not j.get("render") for j in live):
        return "later"
    cut2 = next((j for j in live if j.get("render")), None)
    if aj.get("needs_start") and not cut2:
        return "recut"                               # the cut waits for this answer: nothing was made from an older one
    used = cut2.get("start") if cut2 else aj.get("start")
    pts = read_points(mid)
    # after the cut the first clip says it best; before it, the start it cuts from
    return "kept" if quick.same_start(start, used, pts[0] if pts and not cut2 and not aj.get("needs_start") else None) \
        else "recut"


def quick_save(mid, ans, new_end=False):
    """The Quick questions' answers are in: keep them, and cut again from the picked start when the cut used another one
    (finished steps are reused). new_end: the last serve was changed on a match that has its end already. -> the plan,
    "kept:5" when the last serve left out 5 clips"""
    plan = quick_plan(mid, ans.get("start"))
    quick.save(mid, ans)
    f = OUT / mid / "app_job.json"
    aj = read_json(f, {}) or {}
    cut2 = next((j for j in JOBS.snapshot() if j.get("mid") == mid and not j.get("task") and j.get("render")
                 and j["status"] in ("queued", "running")), None)
    if plan == "kept" and ans.get("start") is not None:
        if aj.get("start_unsure"):
            aj["start_unsure"] = False
            write_job(f.parent, aj)
        if cut2:
            JOBS.update(JOBS.get(cut2["id"]), unsure=False)
    if new_end and plan != "kept":                   # the new answer counts once the match is cut again
        review.park_match_end(OUT / mid, forget=True)
    if plan == "recut":
        if cut2:                                     # cutting from another start: stop it, finished steps are kept
            JOBS.cancel(cut2["id"])
        confirm_start(mid, quick.cut_start(ans["start"]))
    elif plan == "kept" and not cut2 and match_end_on() and ans.get("end") is not None:
        m = get_match(mid)                           # already cut: the end counts right away
        if m is not None:
            n = quick.apply_end(m, force=new_end) or getattr(m, "end_note", None)      # opening it may have set it already
            if n:
                return f"kept:{n}"                   # so the window can say how many clips are left out
    return plan


def _own_marks(score):
    """How many points the user marked: the match end's own "not a point" marks don't count."""
    return max(0, len(score.get("winners") or {}) - len((score.get("match_end") or {}).get("marked") or []))


def quick_info(mid):
    """What the Quick questions window starts from: the answers so far, else what the cut uses, else the quick look."""
    aj = read_json(OUT / mid / "app_job.json", {}) or {}
    score = read_json(OUT / mid / "score.json", {}) or {}
    a, q = quick.answers(mid), quick.look(mid) or {}
    waiting = bool(aj.get("needs_start"))
    live = [j for j in JOBS.snapshot() if j.get("mid") == mid and not j.get("task") and j["status"] in ("queued", "running")]
    pts = [] if waiting or live else read_points(mid)      # while it cuts, the list still holds the warm-up
    start, end, set_end = a.get("start"), a.get("end"), (score.get("match_end") or {}).get("t")
    if score.get("match_end") and pts:               # set (or cleared) in the app since: that one counts
        end = None
    cut2 = next((j for j in live if j.get("render") and j.get("start") is not None), None)
    if start is None and cut2:                             # being cut from this start: picked, or found before
        start = cut2["start"] + quick.LEAD if cut2["start"] else 0.0
    if start is None:
        start = pts[0]["s"] + quick.LEAD if pts else q.get("start") if q.get("start") is not None else aj.get("guess")
    if end is None and pts:
        cut = set_end if score.get("match_end") else (match_end.guess([(p["s"], p["e"]) for p in pts]) or (None,))[0]
        before = [p for p in pts if cut is None or p["s"] < cut] or pts
        end = before[-1]["s"] + quick.LEAD
    if end is None:
        end = q.get("end")
    roster = aj.get("roster") or next(((j.get("opts") or {}).get("roster") for j in live
                                       if (j.get("opts") or {}).get("roster")), None) or []
    return {"mid": mid, "title": match_title(mid), "start": start, "end": end, "answers": a, "waiting": waiting,
            "cutting": bool(live), "sure": bool(q.get("sure")) or a.get("start") is not None, "end_on": match_end_on(),
            "look": bool(q) and not q.get("failed"), "roster": [str(x) for x in roster if str(x).strip()],
            "names": score.get("player_names") or {}, "players": (OUT / mid / "players.json").exists() and bool(pts),
            "has_end": bool(score.get("match_end")), "scored": _own_marks(score), "clips": [p["s"] for p in pts],
            "video": str(quick.video(mid)) if quick.video(mid).exists() else str(WORK / mid / "raw_proxy.mp4")}


def start_check(mid):
    d = OUT / mid
    cands = read_points(mid, "start_candidates.csv") or read_points(mid)
    aj = read_json(d / "app_job.json", {}) or {}
    score = read_json(d / "score.json", {}) or {}
    cur = read_points(mid)
    return {"mid": mid, "title": match_title(mid), "candidates": cands[:120], "total": len(cands),
            "guess": aj.get("guess"), "start": aj.get("start"), "start_auto": bool(aj.get("start_auto")),
            "start_unsure": bool(aj.get("start_unsure")),
            "first_now": cur[0]["s"] if cur else None,
            "proxy": (WORK / mid / "raw_proxy.mp4").exists(), "sheet": (d / "start_check.jpg").exists(),
            "scored": _own_marks(score),
            "input": guess_input(mid), "needs_start": bool(aj.get("needs_start")),
            # Match end sits beside the start (the owner 2026-12-22): set end / the app's guess (match_end.py)
            "end_on": match_end_on() and bool(cur) and not aj.get("needs_start"),
            "end_t": (score.get("match_end") or {}).get("t"),
            "end_guess": (match_end.guess([(p["s"], p["e"]) for p in cur]) or (None,))[0] if cur else None}


# ---------------------------------------------------------------- thumbnails
_THUMBS, _THUMB_LOCK = {}, threading.Lock()


def thumb(mid, t, w=320):
    key = (mid, round(t, 1), w)
    with _THUMB_LOCK:
        if key in _THUMBS:
            return _THUMBS[key]
    import cv2
    f = WORK / mid / "raw_proxy.mp4"
    if not f.exists():
        return None
    cap = cv2.VideoCapture(str(f))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    h = round(fr.shape[0] * w / fr.shape[1])
    b = cv2.imencode(".jpg", cv2.resize(fr, (w, h)), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
    with _THUMB_LOCK:
        if len(_THUMBS) > 3000:
            _THUMBS.clear()
        _THUMBS[key] = b
    return b


# ---------------------------------------------------------------- review matches (cached per match)
class AppMatch(review.Match):
    app = True

    def render(self):
        with AWAKE.hold():                  # no idle sleep while the scored video renders
            super().render()

    def final_folder(self):
        return load_settings().get("export_dir")


_MATCHES, _MLOCK = {}, threading.Lock()
OPEN_REVIEWS = set()            # matches whose review window is open: everything works on that window's copy


def _same_as_disk(m):
    """The kept copy still has what score.json holds. An older copy would write its old marks back (2026-12-28)."""
    try:
        disk = json.loads(m.store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return not m.store.exists()
    mine = json.loads(json.dumps(m.data))
    return all(mine.get(k) == v for k, v in disk.items() if k in m.OWN)


def render_points(mid):
    """Make the points-only video again from output/<id>/points.csv as it is (after a point was added by hand), so no
    re-detection can drop the added point. Segments already made are reused, so only new points are encoded."""
    import autocut
    d = OUT / mid
    read = time.time()
    pts = [(float(r["start_s"]), float(r["end_s"]), 1.0) for r in csv.DictReader(open(d / "points.csv"))]
    stitched = ROOT / "work" / mid / f"match_{mid}.mp4"
    if not stitched.exists():
        raise ValueError("This match's full recording isn't there any more. Get it back first: More ▾ → Get the "
                         "full recording back.")
    v = review.newest_video(mid)
    out = v if v is not None else d / f"{mid}_points.mp4"
    # inside the app: no console window per ffmpeg call, no stdin
    autocut.sh = lambda args, env=None, log=None: subprocess.run(
        list(map(str, args)), check=True, env=env, cwd=SRC, stdin=subprocess.DEVNULL, capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with AWAKE.hold():                      # no idle sleep while it renders
        # made beside the old one, then swapped in: closing Bweh halfway leaves the old video, still known as out of date
        new = d / "segments" / f"new_{out.name}"
        autocut.render(str(stitched), pts, new, d / "segments")
        side = Path(str(new) + ".offsets.json")
        try:
            new.replace(out)
        except PermissionError:
            raise ValueError(f"{out.name} is open in another program. Close it there, then make the points video again from "
                             "the match's card.") from None
        if side.exists():
            side.replace(str(out) + ".offsets.json")
        os.utime(out, (read, read))         # as old as the list it was made from: points changed since then show as out of date
    return out


def rendering(mid=None):
    """The scored videos being made right now: {match: "25/176" or ""}; with mid: that one's text, else None. Kept by
    the match itself, so it's known with the review window closed too."""
    with _MLOCK:
        r = {k: m.render_status for k, (_, m) in _MATCHES.items() if m.render_status.startswith("rendering")}
    r = {k: (re.search(r"\d+/\d+", s) or [""])[0] for k, s in r.items()}
    return r if mid is None else r.get(mid)


def _end_again(m):
    """A match end taken off before the match was cut again (review.park_match_end): set it on the new list, once no cut
    is waiting or running (a cancelled one too: then it goes back on the old list)."""
    e = m.data.get("match_end") or {}
    if not e.get("redo") or not match_end_on():
        return
    if any(j.get("mid") == m.mid and not j.get("task") and j["status"] in ("queued", "running") for j in JOBS.snapshot()):
        return
    m.data["match_end"] = {"t": None, "marked": []}      # so Ctrl+Z on it means "keep every clip", for good
    try:
        m.save()
        m.set_match_end(e.get("t"), scored=e["redo"] == 2)
    except Exception as ex:  # noqa: BLE001  (the review opens either way)
        print(f"match end not set again: {ex!r}", flush=True)


def get_match(mid):
    d = OUT / mid
    v = review.newest_video(mid)
    if v is None or not (d / "points.csv").exists():
        return None

    def mt(p):
        return p.stat().st_mtime if p.exists() else 0
    key = (mt(d / "points.csv"), str(v), mt(v), mt(d / "players.json"))
    with _MLOCK:
        old = _MATCHES.get(mid)
        if old and old[0] == key and mid not in OPEN_REVIEWS and not old[1].render_status.startswith("rendering"):
            _end_again(old[1])
        if old and (old[1].render_status.startswith("rendering") or mid in OPEN_REVIEWS
                    or (old[0] == key and _same_as_disk(old[1]))):
            return old[1]
        m = AppMatch(mid, v)
        m.warning = ""
        _end_again(m)
        try:
            m.end_note = quick.apply_end(m, match_end_on())
        except Exception as ex:  # noqa: BLE001  (the review opens either way)
            print(f"quick answers: match end not set: {ex!r}", flush=True)
        # with the full recording the review plays from it, so an older points video (being updated) doesn't matter there
        if mt(d / "points.csv") > mt(v) + 2 and not (ROOT / "work" / mid / f"match_{mid}.mp4").exists():
            m.warning = (f"the point list is newer than {v.name}: render the points video again (Library) "
                         f"before scoring, or the clips will not line up")
        _MATCHES[mid] = (key, m)
        return m


# ---------------------------------------------------------------- folder / file picker (local machine)
_PICK_LOCK = threading.Lock()


def pick(what, initial=""):
    """Native Windows dialog (tkinter) on this PC; returns a path or ''."""
    with _PICK_LOCK:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        init = initial if initial and Path(initial).exists() else str(Path.home() / "Desktop")
        try:
            if what == "file":
                r = filedialog.askopenfilename(parent=root, initialdir=init, title="Choose a match video",
                                               filetypes=[("Videos", "*.mp4 *.mov *.m4v *.mkv *.webm *.avi *.mts *.ts"),
                                                          ("All files", "*.*")])
            else:
                r = filedialog.askdirectory(parent=root, initialdir=init, mustexist=True,
                                            title="Choose the folder with the GoPro chapters (GX01xxxx.MP4 ...)"
                                            if what == "folder" else "Choose a folder")
        finally:
            root.destroy()
        return str(Path(r)) if r else ""


def open_in_explorer(mid=None, name=None, path=None):
    if path:
        target = Path(path)
    else:
        target = OUT / mid / name if name else OUT / mid
    if not target.exists():
        raise ValueError(f"not found: {target}")
    if target.is_file():
        subprocess.Popen(["explorer", "/select,", str(target)])
    else:
        os.startfile(str(target))


# ---------------------------------------------------------------- http
def free_disk_gb():
    try:
        return round(shutil.disk_usage(ROOT).free / 1e9)
    except Exception:
        return None


class AppHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        review.send_json(self, obj, code)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def _redirect(self, to):
        self.send_response(302)
        self.send_header("Location", to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _html(self, text, code=200):
        b = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        try:
            self._get()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass
        except Exception as ex:
            try:
                self._json({"error": repr(ex)}, 500)
            except Exception:
                pass

    def do_POST(self):
        try:
            self._post()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass
        except ValueError as ex:
            self._json({"error": str(ex)}, 400)
        except Exception as ex:
            self._json({"error": repr(ex)}, 500)

    def _get(self):
        path, _, qs = self.path.partition("?")
        q = dict(x.split("=", 1) for x in qs.split("&") if "=" in x)
        if path in ("/", "/index.html"):
            review.send_file(self, SRC / "app.html", "text/html; charset=utf-8", {"Cache-Control": "no-store"})
        elif path == "/api/ping":
            self._json({"app": "tennis-editor"})
        elif path == "/api/library":
            self._json({"matches": library(), "free_gb": free_disk_gb()})
        elif path == "/api/jobs":
            jobs = JOBS.snapshot()[-40:][::-1]
            for j in jobs:
                j["log_tail"] = []
            for j in jobs:
                if j["status"] != "queued":
                    j["log_tail"] = tail(Path(j["log"]), 40)
                    if j["status"] == "running" and j.get("mid"):
                        al = OUT / j["mid"] / "autocut.log"
                        if al.exists() and al.stat().st_mtime >= (j.get("started") or 0):
                            j["tool_tail"] = tail(al, 8)
                            pm = [re.fullmatch(r"(\d+)/(\d+)", x.strip()) for x in j["tool_tail"]]
                            pm = [x for x in pm if x]
                            if pm and "players" in (j.get("step") or ""):
                                a, b = map(int, pm[-1].groups())
                                j["detail"] = f"{100 * a / max(b, 1):.0f} %"
            self._json({"jobs": jobs})
        elif path == "/api/settings":
            self._json({"settings": load_settings(), "defaults": DEFAULTS, "file": str(SETTINGS_F)})
        elif re.fullmatch(rf"/api/start_check/{ID_RE}", path):
            self._json(start_check(path.rsplit("/", 1)[1]))
        else:
            m = re.fullmatch(rf"/m/({ID_RE})(/.*)?", path)
            if not m:
                self.send_error(404)
                return
            mid, rest = m.group(1), m.group(2)
            if rest is None:
                self._redirect(f"/m/{mid}/" + (f"?{qs}" if qs else ""))
                return
            d = OUT / mid
            if rest == "/sheet.jpg" and (d / "start_check.jpg").exists():
                review.send_file(self, d / "start_check.jpg", "image/jpeg", {"Cache-Control": "no-cache"})
            elif rest == "/thumb":
                b = thumb(mid, float(q.get("t", 0)), int(q.get("w", 320)))
                if b is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "max-age=3600")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif rest == "/proxy.mp4" and (WORK / mid / "raw_proxy.mp4").exists():
                review.send_video(self, WORK / mid / "raw_proxy.mp4")
            elif re.fullmatch(r"/file/[^/\\]+\.(mp4|jpg|csv|json)", rest) and (d / rest[6:]).is_file():
                f = d / rest[6:]
                if q.get("dl"):
                    review.send_file(self, f, "application/octet-stream",
                                     {"Content-Disposition": f'attachment; filename="{f.name}"'}) if f.stat().st_size < 5e8 \
                        else self.send_error(413, "too big to download through the browser: use Open folder")
                elif f.suffix == ".mp4":
                    review.send_video(self, f)
                else:
                    review.send_file(self, f, {".jpg": "image/jpeg", ".csv": "text/csv", ".json": "application/json"}[f.suffix])
            else:
                mm = get_match(mid)
                if mm is None:
                    if rest in ("/", ""):
                        self._html(f"<body style='font:16px Segoe UI;background:#0f1622;color:#e8eef6;padding:30px'>"
                                   f"<p>Match {mid} has no points video yet, so there is nothing to review.</p>"
                                   f"<p><a style='color:#f5c828' href='/#/start/{mid}'>Pick the match start and render it</a>"
                                   f" &middot; <a style='color:#93a3b8' href='/'>Library</a></p></body>")
                    else:
                        self.send_error(404)
                    return
                if not review.handle_get(self, mm, rest):
                    self.send_error(404)

    def _post(self):
        path = self.path.split("?")[0]
        body = self._body()
        if path == "/api/inspect":
            self._json(inspect_input(body.get("input")))
        elif path == "/api/jobs":
            j = new_match_job(body)
            self._json({"job": j})
        elif re.fullmatch(r"/api/jobs/[\w-]+/(cancel|retry|remove)", path):
            _, _, _, jid, op = path.split("/")
            {"cancel": JOBS.cancel, "retry": JOBS.requeue, "remove": JOBS.remove}[op](jid)
            self._json({"ok": True})
        elif path == "/api/start":
            mid = body["mid"]
            if not re.fullmatch(ID_RE, mid):
                raise ValueError("bad match id")
            j = confirm_start(mid, body.get("start"), render=body.get("render", True))
            self._json({"job": j})
        elif path == "/api/rerender":
            mid = body["mid"]
            aj = read_json(OUT / mid / "app_job.json", {}) or {}
            j = confirm_start(mid, aj.get("start"), render=True)
            self._json({"job": j})
        elif path == "/api/settings":
            self._json({"settings": save_settings(body)})
        elif path == "/api/pick":
            self._json({"path": pick(body.get("what", "folder"), body.get("initial", ""))})
        elif path == "/api/open":
            open_in_explorer(body.get("mid"), body.get("name"), body.get("path"))
            self._json({"ok": True})
        else:
            m = re.fullmatch(rf"/m/({ID_RE})(/.*)", path)
            mm = get_match(m.group(1)) if m else None
            if mm is None or not review.handle_post(self, mm, m.group(2), body):
                self.send_error(404)


class Server(ThreadingHTTPServer):
    # Windows: SO_REUSEADDR lets a second copy bind the same port; refuse it so a second launch is detected
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        import socket
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def tail(path, n):
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 16000))
            lines = fh.read().decode("utf-8", "replace").splitlines()
        return [x for x in lines if x.strip()][-n:]
    except Exception:
        return []


def main():
    global JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    refresh_path()
    s = load_settings()
    port = a.port or int(s["port"])
    url = f"http://localhost:{port}/"
    try:
        srv = Server(("127.0.0.1", port), AppHandler)
    except OSError:
        # already running (second double-click): just open the browser on it
        try:
            ok = json.loads(urllib.request.urlopen(url + "api/ping", timeout=3).read()).get("app") == "tennis-editor"
        except Exception:
            ok = False
        if ok:
            print(f"The app is already running: {url}")
            if not a.no_browser:
                webbrowser.open(url)
            return
        sys.exit(f"Port {port} is used by another program (an old review.py?). Close it, or start with --port 8766.")
    srv.daemon_threads = True
    JOBS = Jobs()
    threading.Thread(target=JOBS.run_forever, daemon=True).start()
    print(f"Bweh running at {url}  (keep this window open; close it to stop the app)", flush=True)
    if s.get("open_browser", True) and not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
