"""Compare detected points against the ground-truth clips recovered from the finished edit.

Matching is one-to-one, greedy by temporal IoU. A GT point counts as FOUND when matched with IoU >= IOU_MIN.
A detection with no overlap at all with any GT clip is a FALSE point. Detections that overlap a GT clip
but are not its match (fragments / merges) are reported separately.
"""
import json
import numpy as np
from common import *

IOU_MIN = 0.3


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


def evaluate(det, gt, lo=0.0, hi=1e9):
    """det, gt: lists of (start, end) raw seconds. Only items whose midpoint lies in [lo, hi) are scored."""
    gt = [g for g in gt if lo <= (g[0] + g[1]) / 2 < hi]
    det = [d for d in det if lo <= (d[0] + d[1]) / 2 < hi]
    pairs = sorted(((iou(d, g), i, j) for i, d in enumerate(det) for j, g in enumerate(gt)), reverse=True)
    used_d, used_g, matches = set(), set(), []
    for v, i, j in pairs:
        if v < IOU_MIN:
            break
        if i not in used_d and j not in used_g:
            used_d.add(i); used_g.add(j); matches.append((i, j, v))
    overl = {i for i, d in enumerate(det) for g in gt if min(d[1], g[1]) > max(d[0], g[0])}
    false = [i for i in range(len(det)) if i not in overl]
    ds = np.array([det[i][0] - gt[j][0] for i, j, _ in matches])
    de = np.array([det[i][1] - gt[j][1] for i, j, _ in matches])
    return {
        "gt_points": len(gt), "detections": len(det),
        "found": len(matches), "recall": round(len(matches) / max(len(gt), 1), 3),
        "false_points": len(false), "precision": round(len(matches) / max(len(det), 1), 3),
        "overlapping_unmatched": len(overl - used_d),
        "missed_gt": sorted(j for j in range(len(gt)) if j not in used_g),
        "median_abs_start_err_s": round(float(np.median(np.abs(ds))), 2) if len(ds) else None,
        "median_abs_end_err_s": round(float(np.median(np.abs(de))), 2) if len(de) else None,
        # stricter: matched AND start within 1.5 s AND end within 2 s of the user's cut (fixed before holdout run)
        "found_tight": int(((np.abs(ds) <= 1.5) & (np.abs(de) <= 2.0)).sum()) if len(ds) else 0,
        "p90_abs_end_err_s": round(float(np.percentile(np.abs(de), 90)), 2) if len(de) else None,
        "false_point_times": [round(det[i][0], 1) for i in false],
    }


def load_intervals(path, a="raw_start", b="raw_end"):
    return [(r[a], r[b]) for r in read_csv(path)]


if __name__ == "__main__":
    # python evaluate.py [v2]   -> scores results/<match>/detected_points[_v2].csv
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    path = RESULTS / (f"detected_points_{tag}.csv" if tag else "detected_points.csv")
    gt = load_intervals(GT_CSV)
    det = load_intervals(path, "start", "end")
    first = gt[0][0]
    rep = {"whole_recording": evaluate(det, gt),
           "match_after_first_kept_point": evaluate(det, gt, lo=first - 30),
           "before_first_kept_point (warm-up)": evaluate(det, gt, hi=first - 30)}
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("missed_gt", "false_point_times")}
                      for k, v in rep.items()}, indent=1))
    (RESULTS / f"evaluation{'_' + tag if tag else ''}.json").write_text(json.dumps(rep, indent=1))
