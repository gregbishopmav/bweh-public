"""Hazy / smudged lens check (2026-12-21): a fingerprint or water on the lens blurs the whole picture, and then the
court fit, the ball and the cut all get worse. Sharpness = variance of the Laplacian on 60 frames spread over the
640x360 preview copy. Every match filmed through a clean lens (9 own matches, 31 others) had no frame under 299; the
smudged-lens test match had every frame under 150. A warning when at least 30% of the frames are under 150."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLURRY = 150.0          # Laplacian variance of a 640x360 frame below this = blurry
SHARE = 0.3             # this share of blurry frames (or more) = warn
SAMPLES = 60
WARNING = ("The picture looks hazy or blurry{where} (a smudged or wet lens?). Bweh finds the court, the ball and the "
           "points less well on footage like this: wipe the lens before your next match.")


def measure(mid, proxy=None):
    """Measure the preview copy's sharpness and save work/<mid>/sharpness.json. Returns the saved dict (None if no
    preview copy)."""
    import cv2
    import numpy as np
    w = ROOT / "work" / mid
    proxy = Path(proxy or w / "raw_proxy.mp4")
    if not proxy.exists():
        return None
    cap = cv2.VideoCapture(str(proxy))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    vals = []
    for k in range(SAMPLES):
        f_i = int(n * (k + 0.5) / SAMPLES)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_i)
        ok, f = cap.read()
        if ok:
            vals.append((f_i / fps, float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())))
    cap.release()
    if not vals:
        return None
    v = np.array([x for _, x in vals])
    blurry = [t for t, x in vals if x < BLURRY]
    res = {"median": round(float(np.median(v)), 1), "blurry_share": round(len(blurry) / len(vals), 3),
           "from_s": round(min(blurry), 1) if blurry else None, "to_s": round(max(blurry), 1) if blurry else None,
           "samples": len(vals), "threshold": BLURRY}
    (w / "sharpness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def warning(mid):
    """Plain-words warning for the match card when the picture looks hazy, else None (also when never measured)."""
    try:
        r = json.loads((ROOT / "work" / mid / "sharpness.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if r.get("blurry_share", 0) < SHARE:
        return None
    where = ""
    if r["blurry_share"] < 0.9 and r.get("from_s") is not None:
        where = f" from about {int(r['from_s'] // 60)} to {int(r['to_s'] // 60) + 1} min"
    return WARNING.format(where=where)
