"""Shared matches IN (2026-12-12): unpack the "Share a match" zips testers upload, and say what each one can teach.

    python shared_in.py            # unpack new zips from the report folder, print the summary
    python shared_in.py --list     # only print the summary of what is already unpacked

Where: zips arrive in local.json "report_folder" (a Dropbox file request; Dropbox adds the sender's name to the file
name). Each match is unpacked to work/shared/<sid>/ with the same layout as the app's own folders (work/, pose/,
ball/student/, ball/rr/, output/), so training can read it later. Nothing goes into output/ (the Library) and nothing
is trained or changed here: this only unpacks and counts.

The zips are untrusted data: only names under match/ are unpacked, never a path that climbs out ("..", drive, /),
only known file kinds, and .npy / .npz files must load without pickles.

Summary per match: points in the cut, how many have the sender's own won-by marks (% scored), cut edits, what it can
teach (cutter: pose + a cut someone checked; who-won: ball track + won-by marks), and warnings (tiny, duplicate,
missing parts). Written to work/shared/<sid>/summary.json and work/shared/summary.md.
"""
import csv
import hashlib
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "work" / "shared"
KINDS = (".json", ".jsonl", ".csv", ".npy", ".npz", ".txt", ".jpg")
MIN_MARKS = 10          # fewer won-by marks than this teaches who-won almost nothing


def folder():
    try:
        return Path(json.loads((ROOT / "local.json").read_text(encoding="utf-8")).get("report_folder") or "")
    except (OSError, ValueError):
        return None


def _sid(zname):
    m = re.search(r"(\d{4}-\d{2}-\d{2}-\d{6})", zname)
    return "sh" + (m.group(1).replace("-", "") if m else hashlib.md5(zname.encode()).hexdigest()[:10])


def _sender(zname):
    m = re.search(r"\d{4}-\d{2}-\d{2}-\d{6}\s*(.*)\.zip$", zname, re.I)
    return (m.group(1).strip() if m else "") or "?"


def _safe(n):
    p = Path(n)
    return (n.startswith("match/") and ".." not in p.parts and not p.is_absolute() and ":" not in n
            and p.suffix.lower() in KINDS)


def unpack(z):
    """Unpack one zip -> sid, or None if it holds no match. Already unpacked -> sid (no work)."""
    sid = _sid(z.name)
    dest = SHARED / sid
    if (dest / "summary.json").exists():
        return sid
    import numpy as np
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        if "match/about.json" not in names:
            return None
        dest.mkdir(parents=True, exist_ok=True)
        skipped = []
        for n in names:
            if n.endswith("/"):
                continue
            if not _safe(n):
                skipped.append(n)
                continue
            b = zf.read(n)
            if n.endswith((".npy", ".npz")):
                try:
                    np.load(io.BytesIO(b), allow_pickle=False)
                except Exception:  # noqa: BLE001
                    skipped.append(n)
                    continue
            out = dest / n[len("match/"):]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b)
        note = zf.read("note.txt").decode("utf-8", "replace") if "note.txt" in names else ""
    (dest / "received.json").write_text(json.dumps({"zip": z.name, "sender": _sender(z.name), "note": note,
                                                    "unpacked": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                    "skipped": skipped}, indent=1), encoding="utf-8")
    return sid


def _rows(p):
    try:
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def summarize(sid):
    d = SHARED / sid
    rec = json.loads((d / "received.json").read_text(encoding="utf-8"))
    try:
        sc = json.loads((d / "output" / "score.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sc = {}
    pts = _rows(d / "output" / "points.csv")
    auto = _rows(d / "output" / "points_auto.csv")
    marks = len(sc.get("winners") or {})
    try:
        edits = [json.loads(x) for x in open(d / "output" / "cut_edits.jsonl", encoding="utf-8") if x.strip()]
    except (OSError, ValueError):
        edits = []
    kinds = {}
    for e in edits:
        kinds[e.get("kind", "?")] = kinds.get(e.get("kind", "?"), 0) + 1
    pose = len(list((d / "pose").glob("*.npz")))
    ball = sum(len(list(b.glob("*.npz"))) for b in (d / "ball").glob("*") if b.is_dir() and b.name != "rr")   # student / wasb640
    has = {n: (d / "work" / n).exists() for n in ("court.json", "hits.npy", "serves.csv", "people.npy")}
    checked_cut = bool(edits) or (len(pts) != len(auto) and bool(auto))
    warn = []
    if len(pts) < 20:
        warn.append(f"only {len(pts)} points in the cut")
    if not has["court.json"]:
        warn.append("no court fit")
    if not pose:
        warn.append("no player poses (the cutter can't learn from it)")
    if marks and not ball:
        warn.append("won-by marks but no ball track")
    if not checked_cut:
        warn.append("no cut edits: the cut may be the app's own, unchecked")
    dup = _duplicate(sid)
    if dup:
        warn.append(f"same cut as {dup} (sent twice?)")
    try:
        ab = json.loads((d / "about.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ab = {}
    s = {"sid": sid, "version": ab.get("version") or "before 2026.12.12", "measured": ab.get("measured"),
         "ball": ab.get("ball") or "student", "sender": rec.get("sender"), "note": rec.get("note"), "received": rec.get("unpacked"),
         "format": sc.get("format") or sc.get("kind") or "?", "points": len(pts), "app_points": len(auto),
         "won_by_marks": marks, "scored_pct": round(100 * marks / len(pts)) if pts else 0,
         "cut_edits": len(edits), "edit_kinds": kinds, "pose_files": pose, "ball_files": ball, "files": has,
         "picture": (d / "work" / "court.jpg").exists(),
         "teaches_cutter": bool(pose) and checked_cut and not dup,
         "teaches_whowon": marks >= MIN_MARKS and ball > 0 and not dup,
         "skipped_files": len(rec.get("skipped") or []), "warnings": warn}
    (d / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


def _duplicate(sid):
    p = SHARED / sid / "output" / "points.csv"
    if not p.exists():
        return None
    h = hashlib.md5(p.read_bytes()).hexdigest()
    for o in sorted(SHARED.glob("sh*/output/points.csv")):
        if o.parts[-3] < sid and hashlib.md5(o.read_bytes()).hexdigest() == h:
            return o.parts[-3]
    return None


def line(s):
    teach = [x for x, k in (("cutting", "teaches_cutter"), ("who won", "teaches_whowon")) if s.get(k)]
    out = (f"{s['sid']}  from {s['sender']}  ({s['received'][:10]}, {s['format']}, Bweh {s.get('version')})\n"
           f"   {s['points']} points in the cut ({s['app_points']} found by the app), {s['cut_edits']} cut edits\n"
           f"   {s['won_by_marks']} won-by marks = {s['scored_pct']}% of points scored\n"
           f"   can teach: {', '.join(teach) if teach else 'nothing yet'}")
    if s.get("warnings"):
        out += "\n   note: " + "; ".join(s["warnings"])
    if s.get("note"):
        out += f"\n   their note: {s['note'][:200]}"
    return out


def run(unpack_new=True):
    """Unpack new zips (optional), summarise all, write work/shared/summary.md. -> (text, [summaries], [new sids])."""
    SHARED.mkdir(parents=True, exist_ok=True)
    new = []
    f = folder()
    if unpack_new and f and f.is_dir():
        for z in sorted(f.glob("*.zip"), key=lambda p: p.stat().st_mtime):
            if not re.search(r"Bweh-(report-)?match-", z.name):
                continue
            had = (SHARED / _sid(z.name) / "summary.json").exists()
            try:
                sid = unpack(z)
            except (OSError, zipfile.BadZipFile) as ex:
                print(f"couldn't read {z.name}: {ex}", flush=True)
                continue
            if sid and not had:
                summarize(sid)
                new.append(sid)
    sums = []
    for d in sorted(SHARED.glob("sh*")):
        if (d / "received.json").exists():
            sums.append(summarize(d.name))
    tot = sum(s["points"] for s in sums)
    cut = sum(1 for s in sums if s["teaches_cutter"])
    who = sum(1 for s in sums if s["teaches_whowon"])
    head = (f"Shared matches: {len(sums)} ({len(new)} new). {tot} points in all. "
            f"Can teach cutting: {cut}. Can teach who won: {who}.\n"
            "Nothing has been trained from them yet.\n")
    text = head + "\n" + "\n\n".join(("NEW  " if s["sid"] in new else "") + line(s) for s in reversed(sums))
    (SHARED / "summary.md").write_text(text, encoding="utf-8")
    return text, sums, new


if __name__ == "__main__":
    print(run(unpack_new="--list" not in sys.argv)[0])
