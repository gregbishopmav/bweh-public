"""A second camera for one match (camera B, e.g. behind the far baseline), lined up with the main camera by sound.

    python cam2.py MATCH PATH_TO_CAMERA_B      # a folder of chapters (joined by file name) or one video file
    python cam2.py MATCH --check               # print the saved sync

The cameras' clocks are useless (no date set), so the sync uses the audio: both cameras hear the same ball strikes.
1. Camera B's chapters are joined without re-encoding (ffmpeg concat, -c copy) into work/<id>/camB.mp4; a single
   file is used where it is.
2. A strike envelope (rises in loudness, 200 Hz) of each camera's whole audio, cross-correlated -> the rough offset.
3. Every 5 min of camera B, a 1 kHz envelope correlated within +-0.5 s of it -> local offsets; a straight-line fit
   gives offset + clock drift (two cameras drift apart by up to a few tenths of a second per hour).
Saved: work/<id>/camB.json {"file", "a", "b", "quality", "windows"}: main time = a + (1 + b) * camera B time.
"""
import json
import subprocess
import sys
from pathlib import Path

from safe_write import concat_line

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts", ".ts", ".webm"}


def cfg_path(mid):
    return ROOT / "work" / mid / "camB.json"


def load(mid):
    try:
        return json.loads(cfg_path(mid).read_text())
    except Exception:
        return None


def to_b(cfg, t_main):
    """Camera B time for a main-camera time."""
    return (t_main - cfg["a"]) / (1.0 + cfg["b"])


def _run(args):
    subprocess.run([str(a) for a in args], check=True, stdin=subprocess.DEVNULL, capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _audio(src, wav):
    if not wav.exists():
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-vn", "-ac", "1", "-ar", str(SR),
              "-c:a", "pcm_s16le", wav.with_suffix(".tmp.wav")])
        wav.with_suffix(".tmp.wav").replace(wav)
    from scipy.io import wavfile
    sr, x = wavfile.read(str(wav))
    return x.astype(np.float32) / 32768.0


def envelope(x, rate):
    """Onset strength at `rate` Hz: frame loudness (log), positive rises only."""
    hop = SR // rate
    n = len(x) // hop
    e = np.log(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-4)
    d = np.diff(e, prepend=e[0])
    d = np.clip(d, 0, None)
    return (d - d.mean()) / (d.std() + 1e-9)


def xcorr(a, b):
    """Full cross-correlation via FFT; returns (lags, values): a[t + lag] ~ b[t]."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    c = np.concatenate([c[-(len(b) - 1):], c[: len(a)]])
    return np.arange(-(len(b) - 1), len(a)), c


def join(mid, src, log=print):
    src = Path(src)
    if src.is_file():
        return src
    files = sorted((p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT), key=lambda p: p.name)
    if not files:
        raise ValueError(f"No videos in {src}")
    import re
    gp = [(p, re.fullmatch(r"G[HXP](\d\d)(\d{4})\.MP4", p.name, re.I)) for p in files]
    if gp and all(m for _, m in gp):
        # GoPro names GHccrrrr: cc = chapter, rrrr = recording. Several recordings in the folder (a short test clip
        # before the match): keep the biggest recording, chapters in order
        recs = {}
        for p, m in gp:
            recs.setdefault(m.group(2), []).append((int(m.group(1)), p))
        best = max(recs.values(), key=lambda v: sum(p.stat().st_size for _, p in v))
        files = [p for _, p in sorted(best)]
        if len(recs) > 1:
            log(f"camera B: {len(recs)} recordings in the folder; using the biggest ({len(files)} chapters)")
    if len(files) == 1:
        return files[0]
    out = ROOT / "work" / mid / "camB.mp4"
    lst = ROOT / "work" / mid / "camB_concat.txt"
    lst.write_text("".join(concat_line(p) for p in files), encoding="utf-8")
    if not out.exists():
        log(f"joining {len(files)} camera B files (no re-encode)...")
        _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
              "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-movflags", "+faststart", out.with_suffix(".tmp.mp4")])
        out.with_suffix(".tmp.mp4").replace(out)
    return out


def sync(mid, file_b, log=print):
    wa = ROOT / "work" / mid / "raw_16k.wav"
    if not wa.exists():
        _audio(ROOT / "work" / mid / f"match_{mid}.mp4", wa)
    A = _audio(None, wa) if wa.exists() else None
    B = _audio(file_b, ROOT / "work" / mid / "camB_16k.wav")
    log(f"audio: main {len(A) / SR / 60:.1f} min, camera B {len(B) / SR / 60:.1f} min")
    ea, eb = envelope(A, 200), envelope(B, 200)
    lags, c = xcorr(ea, eb)
    k = int(np.argmax(c))
    lag0 = lags[k] / 200.0
    side = np.r_[c[max(0, k - 2000): max(0, k - 200)], c[k + 200: k + 2000]]
    quality = float(c[k] / (np.abs(side).max() + 1e-9)) if len(side) else 0.0
    log(f"rough offset: main = camera B + {lag0:.2f} s (peak {quality:.1f}x the next best)")
    # fine: 1 kHz envelopes, 120 s windows of camera B every 300 s, +-0.5 s around the rough offset
    fa, fb = envelope(A, 1000), envelope(B, 1000)
    pts = []
    for t in np.arange(30.0, len(B) / SR - 150.0, 300.0):
        b0, b1 = int(t * 1000), int((t + 120) * 1000)
        a0 = int((t + lag0 - 0.5) * 1000)
        a1 = a0 + (b1 - b0) + 1000
        if a0 < 0 or a1 > len(fa):
            continue
        seg_b, seg_a = fb[b0:b1], fa[a0:a1]
        if seg_b.std() == 0:
            continue
        vals = np.array([float(np.dot(seg_a[j: j + len(seg_b)], seg_b)) for j in range(0, len(seg_a) - len(seg_b))])
        if not len(vals):
            continue
        j = int(np.argmax(vals))
        if vals[j] < 3 * np.median(np.abs(vals)) + 1e-9:
            continue                                            # no clear strikes in this window (a break)
        pts.append((t + 60.0, (a0 + j) / 1000.0 - t))           # (camera B time, offset there)
    if len(pts) >= 3:
        tb, off = np.array(pts).T
        for _ in range(2):                                      # fit, drop outliers (> 0.1 s), refit
            p = np.polyfit(tb, off, 1)
            keep = np.abs(off - np.polyval(p, tb)) < 0.1
            if keep.sum() >= 3:
                tb, off = tb[keep], off[keep]
        b_, a_ = np.polyfit(tb, off, 1)                        # offset = a_ + b_ * tB
        resid = float(np.abs(off - (a_ + b_ * tb)).max())
    else:
        a_, b_, resid = lag0, 0.0, None
    cfg = {"file": str(Path(file_b).resolve()), "a": float(a_), "b": float(b_), "quality": round(quality, 2),
           "windows": len(pts), "fit_max_error_s": resid}
    log(f"sync: main = camera B + {a_:.3f} s, drift {b_ * 3600:+.2f} s/hour, {len(pts)} windows, "
        f"max error {resid if resid is None else round(resid, 3)} s")
    if quality < 1.3:
        log("WARNING: the sound match is weak; check the two videos are the same match")
    return cfg


def setup(mid, src, log=print):
    f = join(mid, src, log)
    cfg = sync(mid, f, log)
    cfg_path(mid).write_text(json.dumps(cfg, indent=1))
    return cfg


def main():
    mid = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "--check":
        print(load(mid))
        return
    setup(mid, sys.argv[2])


if __name__ == "__main__":
    main()
