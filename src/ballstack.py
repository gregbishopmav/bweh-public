"""Which ball tracker this copy of the app runs, and the models trained on that tracker's tracks.

    student  the distilled student (work/ball/student/student.pt): the main PC's build. Its teacher was TrackNet,
             which has no licence, so it never ships.
    wasb640  the pretrained WASB network (MIT) at 640 px wide: the shared / open-source copy. Its end model, who-won
             GBM and reader combination were trained on WASB 640 tracks (docs/history.md, 2026-12-12 steps 2-3).
    ""       the pretrained TrackNet (old fallback, no licence): only when neither of the above is here.

The choice: BWEH_BALL_STACK (A/B and tests), else BALL_SUB (the older A/B switch), else local.json "ball_stack" (this
PC's own choice: the main PC runs "wasb640" since 2026-12-14; "student" switches back), else student when its weights
are here, else wasb640 when its weights are here. Tracks of each go to work/ball/<id>/<name>/.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BALL = ROOT / "work" / "ball"
STUDENT = BALL / "student" / "student.pt"
WASB = BALL / "thirdparty" / "wasb_w" / "wasb_tennis.pth.tar"

# per stack: end model (work/ball/), who-won GBM (work/), reader + GBM combination (work/rr/), visual-end combination
FILES = {
    "student": {"end": "end_model.pkl", "gbm": "winner_shot_final.pkl", "combine": "final_combine.json",
                "combine_vis": "final_combine_vis.json"},
    "wasb640": {"end": "end_model_wasb640.pkl", "gbm": "winner_shot_final_wasb640.pkl",
                "combine": "final_combine_wasb640.json", "combine_vis": None},
    "": {"end": "end_model.pkl", "gbm": "winner_shot_final.pkl", "combine": "final_combine.json",
         "combine_vis": "final_combine_vis.json"},
}


def name():
    v = os.environ.get("BWEH_BALL_STACK")
    if v is None:
        v = os.environ.get("BALL_SUB")
    if v is not None:
        return v
    try:
        import local_config
        v = local_config.load().get("ball_stack")
    except Exception:  # noqa: BLE001
        v = None
    if v in FILES and (v != "student" or STUDENT.exists()):
        return v
    if STUDENT.exists():
        return "student"
    return "wasb640" if WASB.exists() else ""


def file(kind, stack=None):
    """File name of this stack's model: kind = end | gbm | combine | combine_vis (None: the stack has none)."""
    return FILES.get(name() if stack is None else stack, FILES["student"])[kind]
