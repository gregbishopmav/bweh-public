"""Deep analysis (for training) of a finished match: the slow steps that only matter for training / evaluation
(2026-11-28, history "fast cutting by default"). The app's Library card queues it ("Deep analysis (for training)").

    python deep_analysis.py MATCH [--force]
        1. track_full.py all MATCH   full-res player tracks (1-3 h GPU; cached per frame, so an interrupted run resumes)
                                     -> work/<id>/track15/, work/<id>/players15.pkl
        2. rally_reader.py MATCH --out rally_reader_deep.json   the reader with the visual end -> its OWN file
        3. shadow.py MATCH   once the match is scored: today's ball tracks vs the free WASB 640 tracker, tested on
                             this match (work/shadow/scorecard.csv), then both retrained with it (work/shadow/; never
                             the app's own models). A failure here is reported and does not fail the analysis.
        4. work/<id>/deep_analysis.json = the "analysed" mark (points it was made for, files, minutes)

It never writes what the user sees or has reviewed: output/<id>/ (score.json, points.csv, suggested_winners.json, the
videos) and work/<id>/rally_reader.json (the file his suggestions read) are left alone (a before / after check
logs any change, e.g. his own edits while it ran). Already analysed for the same points -> nothing to do (--force = redo).
"""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MARK = "deep_analysis.json"
READER_OUT = "rally_reader_deep.json"


def clips(mid):
    f = ROOT / "output" / mid / "points.csv"
    return [[round(float(r["start_s"]), 2), round(float(r["end_s"]), 2)] for r in csv.DictReader(open(f))]


def mark(mid):
    f = ROOT / "work" / mid / MARK
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_done(mid):
    """the mark exists and was made for the points the match has now."""
    m = mark(mid)
    try:
        return bool(m) and m.get("clips") == clips(mid)
    except OSError:
        return False


def snapshot(mid):
    d = ROOT / "output" / mid
    files = [d / "points.csv", d / "score.json", d / "suggested_winners.json", ROOT / "work" / mid / "rally_reader.json"]
    files += list(d.glob("*.mp4"))
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in files if p.exists()}


def run(step, args):
    print(f"STEP: {step}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    env.pop("BWEH_VIS_END", None)          # deep analysis always uses the visual end
    rc = subprocess.call([sys.executable, "-u"] + args, cwd=SRC, env=env, stdin=subprocess.DEVNULL)
    if rc != 0:
        print(f"ERROR: {step} failed (exit code {rc}); Try again resumes (finished frames are kept)", flush=True)
        sys.exit(rc)


def main():
    mid = sys.argv[1]
    if not (ROOT / "output" / mid / "points.csv").exists():
        print(f"ERROR: match {mid} has no points.csv (cut it first)", flush=True)
        sys.exit(2)
    if not (ROOT / "work" / mid / f"match_{mid}.mp4").exists():
        print(f"ERROR: the full recording work/{mid}/match_{mid}.mp4 is not on this PC", flush=True)
        sys.exit(2)
    if is_done(mid) and "--force" not in sys.argv:
        print(f"{mid}: already analysed for these points (nothing to do)", flush=True)
        return
    t0 = time.time()
    before = snapshot(mid)
    run("Tracking the players at full resolution (slow)", ["track_full.py", "all", mid])
    run("Reading the rallies with the visual end", ["rally_reader.py", mid, "--out", READER_OUT])
    if (SRC / "shadow.py").exists():         # not in a shared copy (training only)
        rc = subprocess.call([sys.executable, "-u", "shadow.py", mid], cwd=SRC, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
        if rc:
            print(f"note: the shadow models step failed (exit code {rc}); the rest of the analysis is kept", flush=True)
    after = snapshot(mid)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    if changed:                              # deep analysis never writes these; the user may review / render meanwhile
        print("note: changed during the analysis (by your own edits or renders in the app; deep analysis does not "
              "write them): " + ", ".join(changed), flush=True)
    w = ROOT / "work" / mid
    out = {"done": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": round((time.time() - t0) / 60, 1),
           "clips": clips(mid), "files": [p for p in ("players15.pkl", READER_OUT) if (w / p).exists()]}
    (w / MARK).write_text(json.dumps(out), encoding="utf-8")
    print(f"{mid}: deep analysis done ({out['minutes']} min); analysed mark -> work/{mid}/{MARK}", flush=True)


if __name__ == "__main__":
    main()
