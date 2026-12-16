"""Shared paths, constants and audio/video helpers.

Select the match with the MATCH environment variable (default 3272):  $env:MATCH='3273'; python features.py
"""
import os
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile

from local_config import FOOTAGE_ROOT, LABELLED_MATCHES

ROOT = Path(__file__).resolve().parents[1]
# The training footage root and the hand-edited (labelled) matches come from this PC's local.json (local_config.py);
# a shared copy has neither. MATCHES: recording id -> (sub-folder holding its chapters, the finished hand edit)
MATCHES = LABELLED_MATCHES
MATCH_ID = os.environ.get("MATCH", "3272")
if MATCH_ID in MATCHES and FOOTAGE_ROOT:
    FOOTAGE = FOOTAGE_ROOT / MATCHES[MATCH_ID][0]   # folder with this match's GX??<id>.MP4 chapters
    EDIT_FILE = FOOTAGE / MATCHES[MATCH_ID][1]
else:   # a new match with no hand edit (autocut.py): chapters folder from FOOTAGE_DIR, no ground truth
    FOOTAGE = Path(os.environ.get("FOOTAGE_DIR") or FOOTAGE_ROOT or ROOT / "work")
    EDIT_FILE = None

WORK = ROOT / "work" / MATCH_ID        # large intermediates (stitched video, proxies, wav, caches)
RESULTS = ROOT / "results" / MATCH_ID  # small outputs (csv/json reports)
WORK.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

RAW_WAV = WORK / "raw_16k.wav"
EDIT_WAV = WORK / "edit_16k.wav"
RAW_PROXY = WORK / "raw_proxy.mp4"     # 640x360 @ 15 fps
EDIT_PROXY = WORK / "edit_proxy.mp4"
PROXY_FPS = 15.0
SR = 16000

GT_CSV = RESULTS / "ground_truth_segments.csv"
DET_CSV = RESULTS / "detected_points.csv"


def load_wav(path):
    sr, x = wavfile.read(str(path))
    assert sr == SR, sr
    x = x.astype(np.float32) / 32768.0
    if x.ndim > 1:
        x = x.mean(1)
    return x


def band_features(x, hop=320, n_fft=1024, n_bands=24, fmin=100, fmax=7000):
    """Log band energies (frames x bands), 20 ms hop at 16 kHz. Used for alignment."""
    f, t, Z = signal.stft(x, fs=SR, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    edges = np.geomspace(fmin, fmax, n_bands + 1)
    B = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(edges[:-1], edges[1:])], 1)
    B = np.log(B + 1e-10).astype(np.float32)
    return B  # frame i centred at (i*hop + n_fft/2)/SR


def write_csv(path, rows, header):
    with open(path, "w", newline="") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + "\n")


def read_csv(path):
    lines = Path(path).read_text().strip().splitlines()
    hdr = lines[0].split(",")
    out = []
    for ln in lines[1:]:
        vals = ln.split(",")
        out.append({h: (float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v) for h, v in zip(hdr, vals)})
    return out
