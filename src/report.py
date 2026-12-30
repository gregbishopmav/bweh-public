"""Problem reports: one small zip a friend sends back when something goes wrong (Help > Send a problem report).

    report.make(note="", job=None) -> Path of output\\_app\\reports\\Bweh-report-<date>-<time>.zip
    report.url()                   -> the upload page (a Dropbox file request): shared_copy.json "report_url" in a
                                      friend's copy, local.json "report_url" on the development PC, else ""

What goes in (no videos, no match files): the note typed by the user, the failed job's log (or the newest job logs),
the end of the app log (gui.log), the job list, settings, the graphics card and speed-up state (speed_pack.py), the
versions. Logs can hold folder names of that PC (e.g. where the footage was), which is why the window lists what's
inside and the user sends it themselves.
"""
import json
import platform
import re
import sys
import time
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
APPDIR = ROOT / "output" / "_app"
REPORTS = APPDIR / "reports"
TAIL = 2_000_000                      # bytes kept from the end of each log


def url():
    for f in (ROOT / "shared_copy.json", ROOT / "local.json"):
        try:
            u = json.loads(f.read_text(encoding="utf-8")).get("report_url") or ""
            if u.startswith("https://"):
                return u
        except (OSError, ValueError):
            pass
    return ""


def name():
    """Who the reports reach, for "Everything you send here reaches <name> directly": shared_copy.json
    "report_name" (put in by share_build from local.json), else "" (the window then says "whoever shared Bweh")."""
    for f in (ROOT / "shared_copy.json", ROOT / "local.json"):
        try:
            n = str(json.loads(f.read_text(encoding="utf-8")).get("report_name") or "").strip()
            if n:
                return n[:40]
        except (OSError, ValueError):
            pass
    return ""


def make_idea(text):
    """Help > Suggest a feature: a small text file (the idea + the Bweh version) to drag onto the upload page."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / f"Bweh-idea-{time.strftime('%Y-%m-%d-%H%M%S')}.txt"
    p.write_text(f"{text}\n\n-- Bweh {app_version()}, {time.strftime('%Y-%m-%d %H:%M')}\n", encoding="utf-8")
    return p


def _tail(p, n=TAIL):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read()
    except OSError:
        return b""


def _system():
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "windows": platform.platform(), "python": sys.version,
            "cpu": platform.processor(), "app_folder": str(ROOT)}
    try:
        info["shared_copy"] = json.loads((ROOT / "shared_copy.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info["shared_copy"] = None
    try:
        import speed_pack
        info["speed_pack"] = speed_pack.detect()
    except Exception as ex:  # noqa: BLE001
        info["speed_pack"] = f"error: {ex!r}"
    try:
        import gpu
        info["gpu"] = gpu.describe()
        import torch
        info["torch"] = f"{torch.__version__} from {Path(torch.__file__).parent}"
    except Exception as ex:  # noqa: BLE001
        info["gpu"] = f"error: {ex!r}"
    return info


def make(note="", job=None, out=None):
    """Write the report zip (to out, if given) and return its path. job = the job dict a failure came from (or None)."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    z = out or REPORTS / f"Bweh-report-{time.strftime('%Y-%m-%d-%H%M%S')}.zip"
    logs = sorted((APPDIR / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    pick = []
    if job and job.get("log") and Path(job["log"]).exists():
        pick.append(Path(job["log"]))
    pick += [p for p in logs[:3] if p not in pick]
    # the match's own cut log and its first job's log (2026-12-18: the first cut of a friend's tiny-output match, the
    # one that said why, was older than the newest three job logs)
    try:
        jobs = json.loads((APPDIR / "jobs.json").read_text(encoding="utf-8")) or []
    except (OSError, ValueError):
        jobs = []
    mids = [job["mid"]] if job and job.get("mid") else []
    mids += [j["mid"] for j in sorted(jobs, key=lambda j: j.get("created") or 0, reverse=True) if j.get("mid")]
    mids = list(dict.fromkeys(mids))[:2]
    for mid in mids:
        first = next((Path(j["log"]) for j in sorted(jobs, key=lambda j: j.get("created") or 0)
                      if j.get("mid") == mid and j.get("log") and Path(j["log"]).exists()), None)
        if first and first not in pick:
            pick.append(first)
    match_logs = [(m, ROOT / "output" / m / "autocut.log") for m in mids]
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("note.txt", note or "(no note)")
        zf.writestr("system.json", json.dumps(_system(), indent=1, default=str))
        if job:
            zf.writestr("failed_job.json", json.dumps(job, indent=1, default=str))
        for p in pick:
            zf.writestr(f"logs/{p.name}", _tail(p))
        for m, p in match_logs:
            if p.exists():
                zf.writestr(f"match_logs/{m}_autocut.log", _tail(p))
        zf.writestr("gui.log", _tail(APPDIR / "gui.log"))
        for n in ("jobs.json", "settings.json"):
            if (APPDIR / n).exists():
                zf.writestr(n, _tail(APPDIR / n))
    return z


def contents():
    """Plain-words list of what a report holds (shown before it's made)."""
    return ["what you type above", "the log of the job that went wrong (and the newest other job logs, plus the cut "
            "log of that match)",
            "the end of the app's own log", "the job list and your settings",
            "this PC's graphics card, Windows and Bweh version, and the speed-up state",
            "no videos and no match files"]


# ---------------------------------------------------------------- share a match for training (2026-12-12)
# The cutter and who-won models learn from what the app measured in a match plus the user's OWN marks and cut edits,
# not from the video itself. So a shared match is those measurement files + the marks, with every player name taken
# out. No video, no sound recording, no pictures unless the user ticks "a still picture of the court".
OUT = ROOT / "output"
WORK = ROOT / "work"
MEASURE = ("court.json", "hits.npy", "serves.csv", "motion.npy", "bins.npz", "audio_level.npy", "people.npy",
           "camera_moves.json", "auto_start.json", "straighten.json", "rally_reader.json", "greg_clips.csv")
MARKS = ("points.csv", "points_auto.csv", "cut_edits.jsonl", "start_candidates.csv", "suggested_winners.json")
DROP = ("names", "player_names", "title", "title_auto")      # score.json keys that hold names


def _score(mid):
    try:
        return json.loads((OUT / mid / "score.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def shareable():
    """[(mid, label)] of matches with the user's own won-by marks or cut edits, newest first. The label shows the
    match title on this PC only (it is not sent)."""
    rows = []
    for d in OUT.iterdir() if OUT.is_dir() else []:
        if not d.is_dir() or d.name.startswith("_") or not (d / "points.csv").exists():
            continue
        s = _score(d.name)
        marks = len(s.get("winners") or {})
        try:
            edits = sum(1 for _ in open(d / "cut_edits.jsonl", encoding="utf-8"))
        except OSError:
            edits = 0
        if marks or edits:
            label = f"{s.get('title') or 'Match ' + d.name}  ({marks} won-by marks, {edits} cut edits)"
            rows.append((d.stat().st_mtime, d.name, label))
    return [(m, lab) for _, m, lab in sorted(rows, reverse=True)]


def _anon(v, names):
    if isinstance(v, str):
        return names.get(v, v)
    if isinstance(v, dict):
        return {names.get(k, k): _anon(x, names) for k, x in v.items()}
    if isinstance(v, list):
        return [_anon(x, names) for x in v]
    return v


def anon_score(s):
    """score.json without names: players become P1..Pn, teams Team 1 / Team 2 (in every line-up's scoreboard too),
    and any player name left in free text is swapped for its P number."""
    import re
    names = {}
    for k, n in (s.get("player_names") or {}).items():
        if isinstance(n, str) and n.strip():
            names[n.strip()] = f"P{int(k) + 1}" if str(k).isdigit() else "P"
    for i, n in enumerate(s.get("names") or []):
        if isinstance(n, str) and n.strip():
            names[n] = f"Team {i + 1}"
    # names typed in Who played / Who serves / a scoreboard that never got a player id (2026-12-12: one did)
    typed = []
    for lu in s.get("lineups") or []:
        typed += [n for t in (lu.get("teams") or []) if isinstance(t, list) for n in t]
    for fs in (s.get("first_servers") or {}).values():
        typed += list(fs.values()) if isinstance(fs, dict) else []
    for sg in s.get("segments") or []:
        typed += [x for n in (sg.get("names") or []) if isinstance(n, str) for x in n.split("/")]
    typed += [x for n in (s.get("names") or []) if isinstance(n, str) for x in n.split("/")]
    k = len(s.get("player_names") or {})
    for n in typed:
        if isinstance(n, str) and n.strip() and n.strip() not in names:
            k += 1
            names[n.strip()] = f"P{k}"

    def walk(v):
        if isinstance(v, dict):
            return {k: (["Team 1", "Team 2"] if k == "names" and isinstance(x, list) else walk(x)) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return names.get(v, v) if isinstance(v, str) else v
    out = walk({k: v for k, v in s.items() if k not in DROP})
    pats = [(re.compile(r"(?<!\w)" + re.escape(n) + r"(?!\w)"), names[n])
            for n in sorted((n for n in names if "/" not in n), key=len, reverse=True)]

    def swap(v):                    # in the texts only: players called 1, 2, 3, 4 broke the whole file (2026-12-29)
        if isinstance(v, dict):
            return {k if str(k).isdigit() else swap(k): swap(x) for k, x in v.items()}
        if isinstance(v, list):
            return [swap(x) for x in v]
        if isinstance(v, str):
            for p, to in pats:
                v = p.sub(to, v)
        return v
    return swap(out)


def _match_files(mid, picture=False):
    """[(name in zip, path)] of the measurement files of one match."""
    out = [(f"match/work/{n}", WORK / mid / n) for n in MEASURE]
    out += [(f"match/output/{n}", OUT / mid / n) for n in MARKS]
    bs = __import__("ballstack").name()                       # the tracker this copy runs (student / wasb640)
    for sub, root in (("pose", WORK / "pose" / mid), (f"ball/{bs}", WORK / "ball" / mid / bs),
                      ("ball/rr", WORK / "ball" / mid / "rr")):
        if root.is_dir():
            out += [(f"match/{sub}/{p.name}", p) for p in sorted(root.glob("*.npz"))]
    if picture:
        out.append(("match/work/court.jpg", WORK / mid / "court.jpg"))
    return [(a, p) for a, p in out if p.is_file()]


def match_size(mid, picture=False):
    return sum(p.stat().st_size for _, p in _match_files(mid, picture))


def make_share(note="", job=None, logs=True, mid=None, picture=False):
    """One zip: the problem report part (logs=True) and/or a match for training (mid). Returns its path."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    kind = "report" if logs and not mid else ("match" if not logs else "report-match")
    z = REPORTS / f"Bweh-{kind}-{time.strftime('%Y-%m-%d-%H%M%S')}.zip"
    # 2026-12-26: the report part used to be made as its own zip and copied into this one; both got the same name, so
    # every "Report a problem" since 12-18 failed ("File is not a zip file"). Now it is written straight into this one.
    if logs:
        make(note, job, z)
    with zipfile.ZipFile(z, "a" if logs else "w", zipfile.ZIP_DEFLATED) as zf:
        if not logs:
            zf.writestr("note.txt", note or "(no note)")
            zf.writestr("system.json", json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                   "shared_copy": _system().get("shared_copy")}, indent=1, default=str))
        if mid:
            zf.writestr("match/output/score.json", json.dumps(anon_score(_score(mid)), indent=1))
            zf.writestr("match/about.json", json.dumps({"shared": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                        "picture": bool(picture), "version": app_version(),
                                                        "measured": _measured(mid),
                                                        "ball": __import__("ballstack").name()}, indent=1))
            wl = _winner_labels(mid)
            if wl:
                zf.writestr("match/work/winner_labels.csv", wl)
            for a, p in _match_files(mid, picture):
                if p.suffix in (".json", ".jsonl", ".csv"):
                    t = _scrub(p.read_text(encoding="utf-8", errors="replace"))
                    # the match's id is the recording's file name, which can hold names
                    zf.writestr(a, re.sub(r"(?<![\w])" + re.escape(mid) + r"(?=[\\/_.\"])", "match", t))
                else:
                    zf.write(p, a)
    return z


def _scrub(text):
    """Take this PC's folder names out of a text file (a few measurement files note the video's path, sometimes
    with doubled backslashes)."""
    import re
    for d in (ROOT, Path.home()):
        pat = r"[\\/]+".join(re.escape(x) for x in d.parts[1:])
        text = re.sub(re.escape(d.drive) + r"[\\/]+" + pat, "<folder>", text, flags=re.I)
    return text


def _winner_labels(mid):
    """The won-by marks in the who-won trainer's format (winner_labels_raw.py's rows: which end the winners were at
    and the server's end, from the score). Read-only: a Match whose save does nothing. "" if it can't be made."""
    try:
        import csv as _csv
        import io as _io
        import review

        class _ReadOnly(review.Match):
            def save(self, *a, **k):
                pass

            def push_undo(self, *a, **k):
                pass
        m = _ReadOnly(mid, review.newest_video(mid))
        ws, best, states, unsure = m.resolve()
        pts = list(_csv.DictReader(open(OUT / mid / "points.csv", encoding="utf-8")))
        buf = _io.StringIO()
        w = _csv.writer(buf, lineterminator="\n")
        w.writerow(["i", "start_s", "end_s", "winner_team", "near_team", "near_won", "server_end_score", "unsure"])
        for i, x in enumerate(ws):
            if x not in (0, 1) or i >= len(pts):
                continue
            st = states[i]
            pe = m.pose_ends[i] if i < len(m.pose_ends) else None
            if pe and pe != st.server_end():
                continue
            w.writerow([i, pts[i]["start_s"], pts[i]["end_s"], best[i][1], st.near, int(best[i][1] == st.near),
                        st.server_end(), int(i in unsure)])
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return ""


def app_version():
    """This copy's version: shared_copy.json in a friend's copy, else the newest date heading in CHANGELOG.md. Stamped
    on every shared match so training never mixes measurements from different trackers by accident."""
    try:
        v = json.loads((ROOT / "shared_copy.json").read_text(encoding="utf-8")).get("version")
        if v:
            return v
    except (OSError, ValueError):
        pass
    try:
        import re
        m = re.search(r"^## (\d{4}\.\d{2}\.\d{2}(?:\.\d+)?)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        return m.group(1) if m else "?"
    except OSError:
        return "?"


def _measured(mid):
    """When the ball track / poses were made (the oldest of those files), as a date."""
    ts = [p.stat().st_mtime for root in (WORK / "ball" / mid / __import__("ballstack").name(), WORK / "pose" / mid)
          if root.is_dir()
          for p in root.glob("*.npz")]
    return time.strftime("%Y-%m-%d", time.localtime(min(ts))) if ts else None


def share_contents(picture=False):
    return ["what the app measured in the match: ball path, hits, where players stood, the court lines' position",
            "your won-by marks and your cut edits (the score, with every name changed to P1, P2…)",
            "a still picture of the court" if picture else "no pictures",
            "no video, no sound recording, no names"]
