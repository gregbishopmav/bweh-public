"""This PC's own setup: local.json next to src\\ (not in git, never copied into a shared app folder).

Holds what only the development PC has, e.g.:
    {
      "footage_root": "D:\\\\Videos\\\\Tennis",                  # read-only training footage (never cleaned up)
      "labelled_matches": {"1234": ["", "my edit.mov"]},        # recording id -> [sub-folder, hand edit file]
      "private_terms": ["Name", "AB"]                           # words a shared copy must not contain (share_build.py)
    }
Without the file (a shared copy) there is no training footage and no labelled match; the app works the same.
BWEH_FOOTAGE_ROOT overrides footage_root.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "local.json"


def load():
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_cfg = load()
_fr = os.environ.get("BWEH_FOOTAGE_ROOT") or _cfg.get("footage_root") or ""
FOOTAGE_ROOT = Path(_fr) if _fr else None
LABELLED_MATCHES = {str(k): tuple(v) for k, v in (_cfg.get("labelled_matches") or {}).items()}
