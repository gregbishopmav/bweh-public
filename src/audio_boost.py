"""Louder sound for scoring when a recording's sound is very quiet (the user 2026-12-06, Cupertino: "it feels like
someone in the stands recording ... like scoring a muted video").

    python audio_boost.py VIDEO      -> work/<id>/review_audio.m4a when the sound is quiet, + review_audio.json

The Review window plays this file instead of the video's own sound (the video is untouched: a copy of the video with
new sound would double a very large file). Measured over 10 minutes of the middle of the recording: Cupertino's livestream
sound averages -45 dB with peaks at -1 dB (cheering near the microphone), the GoPro test matches -30 to -33 dB. A plain
gain would clip those peaks, so the quiet sound is levelled (EBU R128 loudness normalisation, ffmpeg loudnorm, which
also tames the peaks). Recordings at or above QUIET_DB are left alone and keep their own sound.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUIET_DB = -38.0
NOWIN = 0x08000000 if sys.platform == "win32" else 0     # CREATE_NO_WINDOW: no console flashing up


def ffmpeg():
    exe = ROOT / "ffmpeg" / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    return str(exe) if exe.exists() else "ffmpeg"


def paths(video):
    d = Path(video).parent
    return d / "review_audio.m4a", d / "review_audio.json"


def ready(video):
    """The levelled sound for this video, or None (not quiet, not built yet, or older than the video)."""
    out, meta = paths(video)
    try:
        m = json.loads(meta.read_text())
        v = Path(video).stat()
        if m.get("boosted") and out.exists() and m.get("video_size") == v.st_size and m.get("video_mtime") == int(v.st_mtime):
            return out
    except (OSError, ValueError):
        pass
    return None


def decided(video):
    """True when this video was already measured (boosted or not), so nothing needs to run."""
    out, meta = paths(video)
    try:
        m = json.loads(meta.read_text())
        v = Path(video).stat()
        return m.get("video_size") == v.st_size and m.get("video_mtime") == int(v.st_mtime) and \
            (not m.get("boosted") or out.exists())
    except (OSError, ValueError):
        return False


def duration(video):
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                       creationflags=NOWIN)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


def mean_db(video):
    dur = duration(video)
    ss = max(0.0, dur / 2 - 300)
    r = subprocess.run([ffmpeg(), "-hide_banner", "-ss", f"{ss:.0f}", "-t", "600", "-i", str(video), "-vn",
                        "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True, creationflags=NOWIN)
    m = re.search(r"mean_volume: (-?[\d.]+) dB", r.stderr)
    return float(m[1]) if m else None


def ensure(video):
    """Measure once; build the levelled sound when quiet. Returns the .m4a path or None."""
    video = Path(video)
    if decided(video):
        return ready(video)
    out, meta = paths(video)
    db = mean_db(video)
    boosted = db is not None and db < QUIET_DB
    if boosted:
        tmp = out.with_suffix(".tmp.m4a")
        r = subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vn",
                            "-af", "loudnorm=I=-18:LRA=15:TP=-2", "-ar", "48000", "-c:a", "aac", "-b:a", "160k",
                            str(tmp)], capture_output=True, text=True, creationflags=NOWIN)
        if r.returncode != 0 or not tmp.exists():
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(out)
    v = video.stat()
    meta.write_text(json.dumps({"mean_db": db, "quiet_below_db": QUIET_DB, "boosted": boosted,
                                "video_size": v.st_size, "video_mtime": int(v.st_mtime)}))
    return out if boosted else None


if __name__ == "__main__":
    print(ensure(sys.argv[1]))
