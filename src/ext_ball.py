"""WASB ball detection over whole videos in chunks (2026-11-23, rally reader data).

    python ext_ball.py svown IDX [IDX ...] [--every 2] [--scale 0.5] [--weights ftH1|pre]
        The user's own scoreboard-app uploads (read-only footage) -> work/ball/svown<IDX>/<w>/chunk_<k>.npz
    python ext_ball.py tenniset V006 [...]  TenniSet points (+-1 s) -> work/ball/ts_<V>/<w>/pt_<k>.npz

Same output format as ballnet.py (t, blobs (n, 5, 4) 1080p px, clip). Uses ballnet.load / frames / detect.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import ballnet

ROOT = Path(__file__).resolve().parents[1]
STOP = ROOT / "work" / "ball" / "STOP"            # touch to stop between windows (GPU hand-over)
WEIGHTS = {"ftH1": ROOT / "work" / "ball" / "ft_models" / "ftH1.pt", "pre": None}


def run_windows(video, wins, out, every, scale, weights, prefix):
    out.mkdir(parents=True, exist_ok=True)
    model = ballnet.load(WEIGHTS[weights])
    fps_in = ballnet.fps_of(video)
    W, H = ballnet.net_size(scale)
    t_start = time.time()
    for k, (s, e) in enumerate(wins):
        if STOP.exists():
            print("stopped (work/ball/STOP)", flush=True)
            raise SystemExit(0)
        f = out / f"{prefix}_{k:04d}.npz"
        try:                             # kept by point number: after another match start that is another point (2026-12-29)
            with np.load(f) as z:
                if np.allclose(z["clip"], [s, e], atol=0.05):
                    continue
        except Exception:  # noqa: BLE001  (not there yet, or damaged)
            pass
        bl = ballnet.detect(model, ballnet.frames(video, s, e - s, every, (W, H)), scale, 0.3)
        t = s + np.arange(len(bl)) * every / fps_in
        np.savez(f.with_suffix(".part.npz"), t=t, blobs=bl, clip=np.array([s, e]))
        Path(f.with_suffix(".part.npz")).replace(f)
        print(f"{out.parent.name} {prefix} {k}/{len(wins)}: {len(bl)} frames, ball {np.isfinite(bl[:, 0, 0]).mean():.0%} "
              f"({time.time() - t_start:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind"); ap.add_argument("ids", nargs="+")
    ap.add_argument("--every", type=int, default=2); ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--weights", default="ftH1")
    a = ap.parse_args()
    for i in a.ids:
        if a.kind == "svown":
            mm = json.load(open(ROOT / "work" / "svown" / i / "minimap.json"))
            # each point: from 4 s before the map's first dot to 1.5 s after its last frame
            wins = [(max(0.0, p["t0"] - 4.0), p["t1"] + 1.5) for p in mm["points"] if p["shots"]]
            run_windows(Path(mm["video"]), wins, ROOT / "work" / "ball" / f"svown{i}" / a.weights, a.every, a.scale,
                        a.weights, "pt")
        elif a.kind == "tenniset":
            d = json.load(open(ROOT / "work" / "ext" / "tenniset" / "annotations" / f"{i}.json"))["classes"]
            fps = 25.0
            wins = [(max(0.0, p["start"] / fps - 1.0), p["end"] / fps + 1.0) for p in d["Point"]]
            run_windows(ROOT / "work" / "ext" / "tenniset" / "videos" / f"{i}.mp4", wins,
                        ROOT / "work" / "ball" / f"ts_{i}" / a.weights, a.every, a.scale, a.weights, "pt")


if __name__ == "__main__":
    main()
