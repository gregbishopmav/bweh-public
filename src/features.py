"""Low-level per-time features from the stitched match.

work/hits.npy     (time_s, strength)  candidate ball-strike onsets from audio
work/motion.npy   (n_frames, 2)       per proxy frame (15 fps): moving-pixel fraction in near / far court
"""
import cv2
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, median_filter
from common import *
from safe_write import save_np  # noqa: E402

# Court region in proxy (640x360) coords: where on-court player pixels can be. Excludes sky/lights,
# the neighbouring court on the left, and the bench.
NEAR_POLY = np.array([[165, 232], [490, 232], [640, 300], [640, 360], [0, 360], [0, 320]], np.int32)
FAR_POLY = np.array([[175, 185], [475, 185], [490, 232], [165, 232]], np.int32)


def audio_hits():
    x = load_wav(RAW_WAV)
    # ball/racket strikes: sharp broadband transients; most distinctive 1.5-6 kHz
    sos = signal.butter(4, [1500, 6000], "bandpass", fs=SR, output="sos")
    y = signal.sosfiltfilt(sos, x)
    hop = 160  # 10 ms
    n = len(y) // hop
    e = np.sqrt((y[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-6
    le = 20 * np.log10(e)
    flux = np.maximum(np.diff(le, prepend=le[0]), 0)           # dB rise per 10 ms
    bg = median_filter(le, 101)                                 # 1 s local background level
    prom = le - bg                                              # dB above background
    # peak = local max of level within 100 ms, sharp attack, well above background
    pk = (le == maximum_filter1d(le, 11))
    attack = maximum_filter1d(flux, 3)
    cand = np.where(pk & (prom > 8) & (attack > 6))[0]
    hits = np.stack([cand * hop / SR, prom[cand]], 1).astype(np.float32)
    save_np(WORK / "hits.npy", hits)
    save_np(WORK / "audio_level.npy", np.stack([le, bg], 1).astype(np.float32))
    print("hits:", len(hits), f"({len(hits) / (len(x) / SR / 60):.1f}/min)")


def motion():
    cap = cv2.VideoCapture(str(RAW_PROXY))
    m_near = np.zeros((360, 640), np.uint8); cv2.fillPoly(m_near, [NEAR_POLY], 1)
    m_far = np.zeros((360, 640), np.uint8); cv2.fillPoly(m_far, [FAR_POLY], 1)
    nn, nf = m_near.sum(), m_far.sum()
    prev, out = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if prev is None:
            out.append((0, 0))
        else:
            d = cv2.absdiff(g, prev) > 18
            out.append(((d & (m_near > 0)).sum() / nn, (d & (m_far > 0)).sum() / nf))
        prev = g
    save_np(WORK / "motion.npy", np.array(out, np.float32))
    print("motion frames:", len(out))


if __name__ == "__main__":
    audio_hits()
    motion()
