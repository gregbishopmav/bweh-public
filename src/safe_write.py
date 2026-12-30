"""Small files a match depends on (marks, points, settings), written so that a power cut, a crash or a full disk leaves the
old file, never half a new one: written beside it first, then swapped in (2026-12-29)."""
import os
import re
import threading
import time
from pathlib import Path


def move_file(src, dst, tries=12):
    """os.replace, trying again for ~3 s: a virus scanner or a synced folder often holds a new file for a moment."""
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.25)


def _beside(f):
    """The temporary name: its own for every writer, or two at once would swap in each other's half (2026-12-29)."""
    return f.with_name(f"{f.name}.{os.getpid()}_{threading.get_ident()}.tmp")


def write_whole(f, text):
    """text (or bytes) -> file f, whole or not at all."""
    f = Path(f)
    tmp = _beside(f)
    data = text if isinstance(text, bytes) else text.encode("utf-8")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        move_file(tmp, f)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def concat_line(p):
    """One line of an ffmpeg join list; an apostrophe in the path (O'Brien) ended it early (2026-12-29)."""
    return "file '" + Path(p).as_posix().replace("'", "'\\''") + "'\n"


def concat_paths(lines):
    """The files of a join list (its text or its lines)."""
    lines = lines.splitlines() if isinstance(lines, str) else lines
    return [Path(x.strip()[6:-1].replace("'\\''", "'")) for x in lines if x.startswith("file '")]


def save_np(f, arr=None, packed=False, **kw):
    """np.save (arr) or np.savez (names=...), whole or not at all: a file cut off by a full disk made every later try
    fail, also with space again (2026-12-29)."""
    import numpy as np
    f = Path(f)
    tmp = _beside(f)
    try:
        with open(tmp, "wb") as fh:
            if arr is not None:
                np.save(fh, arr)
            else:
                (np.savez_compressed if packed else np.savez)(fh, **kw)
        move_file(tmp, f)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def plain(ex):
    """What to tell the user when a file couldn't be written."""
    if getattr(ex, "errno", None) == 28 or getattr(ex, "winerror", None) == 112:
        return "The disk is full, so this wasn't saved. Free some space, then do it again."
    if isinstance(ex, PermissionError):
        name = re.sub(r"(\.\d+_\d+)?\.tmp$", "", Path(str(ex.filename2 or ex.filename or "")).name) or "a file of this match"
        return (f"Another program has {name} open (Excel, a backup or a sync program?), so this wasn't saved. Close it there, "
                "then do it again.")
    if isinstance(ex, OSError):
        return f"This wasn't saved: {ex.strerror or ex}. Try it again."
    return str(ex)
