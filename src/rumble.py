"""Reduce rumble: the finished video's steady low noise (helicopter, traffic, the lamps' hum) turned down. Hits, voices and
everything above ~2.9 kHz stay as recorded. Only the sound of the finished video goes through here; cutting never does.

How (work/rumble_1229, picked by ear on three matches 2026-12-29):
- study(): the match's own usual background per frequency, and the lamps' hum tones, from pieces of up to 40 points.
- clean(): where a moment's background is above the usual, it is turned down to it, LIMIT dB at most. A sound well over the
  background is let through. Under 600 Hz a roar with nothing at 700-4000 Hz at that moment is a gust: down too.
A quiet match is left alone, because nothing is above its usual background."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR, N, H = 48000, 4096, 1024
LIMIT, KEEP, TOP = 15.0, 3.0, 1800.0      # dB down at most; dB over the usual that may stay; Hz where it starts to fade out
LONG, SIDE = 20.0, 3.0                    # a longer piece is done in parts (s), each heard with this much around it


def _decode(src, args=(), sr=SR, ch=2):
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *args, "-i", str(src), "-map", "0:a:0", "-vn", "-ac", str(ch),
            "-ar", str(sr), "-f", "f32le", "-"]


def load(src, s, d, sr=SR, ch=2):
    b = subprocess.run(_decode(src, ["-ss", f"{max(0.0, s):.3f}", "-t", f"{d:.3f}"], sr, ch), stdout=subprocess.PIPE,
                       stdin=subprocess.DEVNULL).stdout
    return np.nan_to_num(np.frombuffer(b[:len(b) // (4 * ch) * 4 * ch], np.float32).reshape(-1, ch).T.copy())


def study(src, points, n=40):
    """What this match sounds like: {"ref": usual background (power per STFT bin), "tones": [Hz], "loud": point indexes,
    most rumble first}. None when there is no sound to learn from."""
    from scipy.signal import stft, welch
    pick = list(range(0, len(points), max(1, len(points) // n)))[:n + 5]
    sr, seg = 16000, round(N / 3)

    def one(i):
        s, e = points[i]
        x = load(src, s, min(e - s, 8.0), sr, 1)[0]
        if len(x) < sr or not np.abs(x).max() > 1e-4:
            return None
        f, _, Z = stft(x, sr, nperseg=seg, noverlap=seg * 3 // 4)
        p = welch(x[:4 * sr], sr, nperseg=sr)[1] if len(x) >= 2 * sr else None
        return i, f, np.percentile(np.abs(Z) ** 2, 30, axis=1), p
    with ThreadPoolExecutor(8) as ex:
        got = [r for r in ex.map(one, pick) if r]
    if not got:
        return None
    f = got[0][1]
    beds = np.array([g[2] for g in got])
    usual = np.percentile(beds, 35, axis=0)
    ref = np.interp(np.arange(N // 2 + 1) * SR / N, f, usual)
    over = 10 * np.log10((beds + 1e-14) / (usual + 1e-14))
    b = (f > 30) & (f < TOP)
    loud = [got[k][0] for k in np.argsort(-over[:, b].mean(1))]
    tones, W = [], [g[3] for g in got if g[3] is not None]
    if len(W) >= 5:
        db = 10 * np.log10(np.median(W, axis=0) + 1e-15)
        tones = sorted({h for base in (100, 120) for h in range(base, 2000, base)
                        if db[h - 1:h + 2].max() - np.median(db[h - 25:h + 26]) > 6})
    return {"ref": ref, "tones": tones, "loud": loud}


def clean(x, st):
    """x = (channels, samples) at 48 kHz, one stretch of recording -> the same with its rumble down."""
    from scipy.ndimage import percentile_filter, uniform_filter1d
    from scipy.signal import iirnotch, istft, sosfiltfilt, stft, tf2sos
    if x.shape[1] < N or not np.abs(x).max() > 1e-5:
        return x
    n, was = x.shape[1], x
    if st["tones"]:
        x = sosfiltfilt(np.vstack([tf2sos(*iirnotch(t, t / 10, fs=SR)) for t in st["tones"]]), x).astype(np.float32)
    f, _, Z = stft(x, SR, nperseg=N, noverlap=N - H)
    K = int(np.searchsorted(f, 4000)) + 3                      # nothing above is looked at or changed
    P = (np.abs(Z[:, :K]) ** 2).mean(0)
    f, ref = f[:K], st["ref"][:K]
    w = int(1.6 * SR / H) | 1

    def soft(a, size, axis):
        return np.maximum(uniform_filter1d(a, size, axis=axis, mode="nearest"), 0)
    bed = percentile_filter(P, 30, size=(1, w), mode="nearest")
    bed = np.maximum(soft(soft(bed, w // 2, 1), 5, 0), 1e-13)
    u = ref[:, None] * 10 ** (KEEP / 10) + 1e-14
    down = np.clip(10 * np.log10((bed + 1e-14) / u), 0, LIMIT)
    s = np.clip((10 * np.log10(soft(P, 3, 0) / (bed + 1e-14) + 1e-9) - 6) / 9, 0, 1)       # a sound well over it: let through
    s[:, 1:] = np.maximum(s[:, 1:], .9 * s[:, :-1])
    mid = P[(f >= 700) & (f < 4000)].sum(0)
    mb = percentile_filter(mid, 30, size=w, mode="nearest")
    real = np.clip((10 * np.log10(mid / (mb + 1e-14) + 1e-9) - 3) / 5, 0, 1)               # a hit or a voice right now
    p = np.pad(real, 2)
    real = np.maximum.reduce([p[2:-2], p[1:-3], p[3:-1], .8 * p[:-4]])
    low = np.clip((600 - f) / 250, 0, 1)[:, None]
    gust = np.clip(10 * np.log10((soft(soft(P, 5, 0), 3, 1) + 1e-14) / u), 0, LIMIT)
    s = s * (1 - low * (1 - real[None]))
    down = np.maximum(down, gust * low * (1 - real[None])) * np.clip((TOP * 1.6 - f) / (TOP * .6), 0, 1)[:, None]
    g = soft(soft(10 ** (-down * (1 - s) / 20), 3, 0), 3, 1)
    Z[:, :K] *= g[None].astype(np.float32)
    y = istft(Z, SR, nperseg=N, noverlap=N - H)[1][:, :n].astype(np.float32)
    if y.shape[1] < n:
        y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
    return y if np.isfinite(y).all() else was


def _parts(cuts, total):
    """[(from, to, first sample to hear, last)] over the whole sound; a part never hears across a cut."""
    out, edges = [], [0, *sorted({int(c) for c in cuts if 0 < c < total}), total]
    for a, b in zip(edges, edges[1:]):
        k = max(1, int(np.ceil((b - a) / (LONG * SR))))
        for j in range(k):
            p, q = a + (b - a) * j // k, a + (b - a) * (j + 1) // k
            out.append((p, q, max(a, p - int(SIDE * SR)), min(b, q + int(SIDE * SR))))
    return out


def stream(src, cuts, seconds, st, write, step=lambda share: None):
    """The sound of src, cleaned, to write(bytes) (48 kHz stereo f32le). cuts = seconds where a new clip starts."""
    import os
    workers = max(2, min(8, (os.cpu_count() or 4) // 2))
    parts = _parts([c * SR for c in cuts], int(seconds * SR))
    dec = subprocess.Popen(_decode(src)[:-5] + ["-af", "aresample=async=1000:first_pts=0", "-ar", str(SR), "-f", "f32le", "-"],
                           stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try:
        buf, at = np.zeros((2, 0), np.float32), 0                 # samples from `at` on
        with ThreadPoolExecutor(workers) as ex:
            wait = []

            def put():
                write(wait.pop(0).result().T.astype("<f4").tobytes())
            for i, (p, q, a, b) in enumerate(parts):
                while at + buf.shape[1] < b:
                    r = dec.stdout.read(max(8 * SR, (b - at - buf.shape[1]) * 8))
                    r = r[:len(r) // 8 * 8]
                    if not r:                                     # ends a little before the picture: silence to its end
                        if dec.wait() or b - at - buf.shape[1] > 2 * SR:
                            raise RuntimeError("the sound stopped early")
                        buf = np.pad(buf, ((0, 0), (0, b - at - buf.shape[1])))
                        break
                    buf = np.concatenate([buf, np.nan_to_num(np.frombuffer(r, "<f4").reshape(-1, 2).T)], 1)
                x = buf[:, a - at:b - at].copy()
                wait.append(ex.submit(lambda x=x, i0=p - a, n=q - p: clean(x, st)[:, i0:i0 + n]))
                keep = max(0, (parts[i + 1][2] if i + 1 < len(parts) else b) - at)
                buf, at = buf[:, keep:], at + keep
                if len(wait) > workers + 2:
                    put()
                    step((i + 1) / len(parts))
            while wait:
                put()
    finally:
        dec.kill()
        dec.stdout.close()
        dec.wait()


def finish(joined, out, cuts, seconds, st, speed=1.0, video=None, step=lambda share: None):
    """joined -> out with its rumble down: the picture as it is, or `speed` times faster (video = its frame rate then)."""
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-i", str(joined),
            "-map", "1:v:0", "-map", "0:a:0"]
    if speed != 1.0:
        args += ["-vf", f"setpts=PTS/{speed:g},fps={video}", "-af", f"atempo={speed:g}", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "18", "-pix_fmt", "yuv420p"]
    else:
        args += ["-c:v", "copy"]
    enc = subprocess.Popen([*args, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE)
    try:
        stream(joined, cuts, seconds, st, enc.stdin.write, step)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(f"ffmpeg stopped with {enc.returncode}")
    except BaseException:
        enc.kill()
        enc.wait()
        Path(out).unlink(missing_ok=True)
        raise


def lower(was, now):
    """How far the quiet moments' low noise went down (dB, 40-1800 Hz)."""
    from scipy.signal import butter, sosfilt
    z = butter(4, [40, TOP], "band", fs=SR, output="sos")
    h = SR // 20

    def lev(v):
        v = sosfilt(z, v.mean(0))
        return (v[:len(v) // h * h].reshape(-1, h) ** 2).mean(1) + 1e-12
    a, b = lev(was), lev(now)
    q = a <= np.median(a)
    return float(10 * np.log10(a[q].mean() / b[q].mean()))
