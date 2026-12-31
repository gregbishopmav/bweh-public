"""Local review + scoring page for an auto-cut match (DESIGN.md: local web UI, review mode).

    python review.py 3268 [--video output/3268/3268_auto_points_v3.mp4] [--port 8765]
    then open http://localhost:8765 in a browser.

The user watches the auto-cut and presses 1 / 2 for the team that won each point (X = "not a point", e.g. a fault
or let left in; Backspace = clear). The rules engine (scoring.py) computes every score, server, side and end change.
A point is FLAGGED when the camera disagrees with the score: the serving side seen in the video (serve_side.py)
is not the side the score implies. That usually means a missed or an extra clip just before it.
"Render" makes output/<id>/<id>_scored.mp4 with a broadcast-style score box (scoreboard_overlay.py).
Everything is saved in output/<id>/score.json after every key press.
Optional "Players" step: when output/<id>/players.json exists (players.py), a Players panel shows each detected
player's crops; the names / initials typed there fill the team names (e.g. "AB/CD"). Without the file the page
works exactly as before.
Slow-motion replays (DESIGN.md): press S at the start and again at the end of a moment; a panel sets caption, speed and
zoom (Shift+click on the video = zoom centre), Preview renders that replay between the end of its point and the start of the next. "Render" inserts each replay right after
its point (replay.py). Stored in score.json under "replays" as raw match seconds.
"""
import argparse
import copy
import csv
import dataclasses
import functools
import hashlib
import io
import itertools
import json
import math

import numpy as np
import os
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scoring import State, Fmt, step, start_state
from scoreboard_overlay import Sets, draw
from replay import render_replay
from safe_write import concat_line, concat_paths, move_file, plain, write_whole
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
PRE = 1.75      # autocut: clip start = serve strike - PRE


_STEP_CACHE = {}          # (State, winner, Fmt) -> next State; shared, bounded


def _state_dict(st):
    return {"sets": [list(x) for x in st.sets], "games": list(st.games), "points": list(st.points), "tb": st.tb,
            "server": st.server, "done": st.done, "near": st.near}


def _state_hash(self):
    """State is a frozen dataclass whose hash is recomputed from all fields on every dict lookup; the resolver does
    hundreds of thousands of lookups, so remember it (same value, consistent with ==)."""
    h = self.__dict__.get("_h")
    if h is None:
        h = hash(tuple(getattr(self, fl.name) for fl in dataclasses.fields(self)))
        object.__setattr__(self, "_h", h)
    return h


State.__hash__ = _state_hash



def _same_set(done, typed):
    """A finished set against a typed one. A match tiebreak is kept as a 1-0 "set" but typed as its points (11-9),
    the user 2026-12-11 on 3277: same winner = same set."""
    done, typed = tuple(done), tuple(typed)
    if done == typed:
        return True
    for x, y in ((done, typed), (typed, done)):      # either side can be the 1-0 one (typed 1-0 as for USTA)
        if (sorted(x) == [0, 1] and max(y) >= 7 and y[0] != y[1]
                and (x[0] > x[1]) == (y[0] > y[1])):
            return True
    return False

CHECK_LOW = 0.55          # unmarked guesses below this go on the check list (was 0.65 until 2026-12-23)
PAIR_HIGH = 0.80          # swapped-pair check: guesses below this can be half of a pair (see to_check)


def unmark_end(W, points, end, keep=()):
    """Take back the "not a point" marks a match end made (W is changed). They are remembered by their clip's raw start:
    a clip trimmed since still counts (2026-12-29: "Keep every clip" missed it)."""
    was = {float(k): v for k, v in (end.get("was") or {}).items()}
    for m in end.get("marked") or []:
        i = next((i for i, p in enumerate(points) if abs(p[0] - m) < 0.6), None)
        if i is None:
            i = next((i for i, p in enumerate(points) if W.get(str(i)) == "x" and (p[0] <= m <= p[1] or 0 < p[0] - m <= 5.0)), None)
        if i is None or W.get(str(i)) != "x" or str(i) in keep:
            continue
        old = next((v for k, v in was.items() if abs(k - m) < 0.05), None)
        if old is None:
            W.pop(str(i), None)
        else:
            W[str(i)] = old


def park_match_end(out, forget=False):
    """The match is about to be cut again: its points get other numbers, and marks go by number, so the end's "not a
    point" marks would land on real points (2026-12-29). They are taken off now and set again on the new list
    (app.get_match, "redo"). forget: the end was answered anew, so the old one goes."""
    f = Path(out) / "score.json"
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        rows = list(csv.DictReader(open(Path(out) / "points.csv")))
    except (OSError, ValueError):
        return False
    end = d.get("match_end")
    if not end:
        return False
    unmark_end(d.setdefault("winners", {}), [(float(r["start_s"]), float(r["end_s"])) for r in rows], end,
               d.get("keep_clips") or {})
    if forget:
        d.pop("match_end")
    elif end.get("t") is not None:
        d["match_end"] = {"t": end["t"], "marked": [], "redo": 2 if end.get("was") else 1}
    write_whole(f, json.dumps(d, indent=1))
    return True


def one_step(f):
    """A Match action that saves more than once is still one Ctrl+Z (its first undo label names it)."""
    @functools.wraps(f)
    def g(self, *a, **k):
        with self.undo_group(None):
            return f(self, *a, **k)
    return g


def all_or_nothing(f):
    """A change of the point list writes points.csv, then score.json. When the second couldn't be written, every later mark
    sat one point off after reopening (2026-12-29): now both go back to how they were, and the error says what to do."""
    @functools.wraps(f)
    def g(self, *a, **k):
        files, steps = self._files_now(), self._steps()
        data, points, added = copy.deepcopy(self.data), list(self.points), set(self.added)
        try:
            return f(self, *a, **k)
        except Exception as ex:
            self._put_back(files)
            for x in self._steps():
                if x not in steps:
                    x.unlink(missing_ok=True)
            self.data, self.points, self.added = data, points, added
            if isinstance(ex, OSError):
                raise RuntimeError(plain(ex)) from ex
            raise
    return g


class Match:
    def __init__(self, mid, video):
        self.mid, self.video = mid, Path(video)
        self.out = ROOT / "output" / mid
        pts = point_rows(self.out)
        self.points = [(float(r["start_s"]), float(r["end_s"])) for r in pts]
        self.added = {k for k, r in enumerate(pts) if r.get("confidence") == "added"}   # added by hand (F / A)
        self.offsets = real_offsets(self.video, self.points, self.out)
        self.sides = self._sides()
        self.pose_ends = self._pose_ends()
        self.store = self.out / "score.json"
        self._read_marks()
        # a new match starts with the guesses shown (2026-12-24): the step line, the check list, Enter and the Library
        # card's count all work with them, and with them off that count was far too low (31 on the card, 75 inside)
        self._from_job()
        self.render_status = ""
        self.load_players()

    def _read_marks(self):
        """score.json as it is on disk, or a match nobody marked yet."""
        self.data = json.loads(self.store.read_text()) if self.store.exists() else \
            {"names": ["TEAM A", "TEAM B"], "first_server": 0, "match_tb": True, "winners": {}}
        self.data.setdefault("names", ["TEAM A", "TEAM B"])      # a file with next to nothing in it: the click did nothing
        self.data.setdefault("winners", {})

    fill = None                  # the review window's: what Settings gives a match that never chose (not saved)

    def _from_job(self):
        """What a match starts with before anything is saved, on opening and after undoing back to there (2026-12-30:
        undoing the first mark dropped the choices of New match and Settings until the match was opened again)."""
        self._guesses_on()
        self._sets_from_job()
        if "remembered" not in self.data:            # scores typed with the line-ups (New match)
            mem = [list(x) for r in self.lineups_told() for x in r.get("sets") or []]
            if mem:
                self.data["remembered"] = mem
        if self.fill:
            self.fill()

    def lineups_told(self):
        """"Who played" rows (Match setup, else the New match window): [{"teams": [[..], [..]], "sets": [[a, b]]}]."""
        if self.data.get("lineups") is not None:
            return list(self.data["lineups"])
        try:
            return list(json.loads((self.out / "app_job.json").read_text(encoding="utf-8")).get("lineups") or [])
        except (OSError, ValueError, AttributeError):
            return []

    def load_players(self):
        for a in ("_vnear", "_vteams"):
            self.__dict__.pop(a, None)
        pj = self.out / "players.json"
        self.players = None
        if pj.exists():
            try:
                pl = json.loads(pj.read_text())
                self.players = {k: pl.get(k) for k in ("format", "format_confidence", "teams", "team_confidence")}
                self.players["players"] = [{k: p.get(k) for k in ("id", "team", "crops")} for p in pl.get("players", [])]
                self.players["flags"] = ((pl.get("later") or {}).get("new_player_flags") or [])
                self.players["runs"] = pl.get("pairing_runs") or []
                self.players["lineups"] = pl.get("lineups") or []
                self.players["n_players"] = int(pl.get("n_players") or len(self.players["players"]))
            except Exception:
                self.players = None

    def video_near(self, i):
        """Which score team (0 = Team 1, 1 = Team 2) the video sees at the NEAR end in point i, from the per-point
        player identities (player_ids.py), or None. Lets Up / Down work while the score is unsettled (the user
        2026-12-02: "if the video can just know where, up/down always work")."""
        if not hasattr(self, "_vnear"):
            self._vnear = self._load_video_near()
        tm = self.players and self.players.get("teams")
        if not self._vnear or not tm or i >= len(self.points):
            return None
        s = self.points[i][0]
        t0 = min(self._vnear, key=lambda t: abs(t - s))
        if abs(t0 - s) > 3.0:
            return None
        far, margin = self._vnear[t0]
        if margin < self.VNEAR_MARGIN:          # 3275: below 2 the video's call disagreed with the score 10 of 19 times
            return None
        k, seg = self.seg_of(i)
        if k and seg.get("teams"):               # a later scoreboard made from the video (auto_segments)
            for t in (0, 1):
                if set(seg["teams"][t]) == far:
                    return 1 - t
            return None
        order = self.data.get("team_order", [0, 1])
        for t in (0, 1):
            if set(tm[order[t]]) == far:
                return 1 - t
        return None                              # partners switched: the video's teams aren't the score's teams

    VNEAR_MARGIN = 2.0

    def video_near_trusted(self):
        """The video's near team agrees with the settled part of the score (at least 90 % of 10+ points). Guards
        against a match whose player numbering doesn't fit its teams (3268: the two disagreed on 158 of 166)."""
        states, unsure = getattr(self, "last_states", None), getattr(self, "last_unsure", set())
        if not states:
            return False
        ok = n = 0
        for i, st in enumerate(states):
            if st is None or st.done or st.near is None or i in unsure:
                continue
            v = self.video_near(i)
            if v is not None:
                n += 1
                ok += v == st.near
        return n >= 10 and ok >= 0.9 * n

    def _load_video_near(self):
        """{point start time: frozenset of the far players} from work/<id>/player_ids.json. Older files only number
        the points: they are tied to times once, while points.csv is still the one they were made from."""
        f = ROOT / "work" / self.mid / "player_ids.json"
        try:
            d = json.loads(f.read_text())
            rows = d["points"]
            if rows and "t0" not in rows[0]:
                pc = self.out / "points.csv"
                if pc.stat().st_mtime > f.stat().st_mtime or max(r["point"] for r in rows) > len(self.points):
                    return {}
                for r in rows:
                    r["t0"] = round(self.points[r["point"] - 1][0], 2)
                f.write_text(json.dumps(d))
            vote = {}
            for r in rows:                            # a point comes in 8 s pieces: weigh each by its crops and margin
                key = (r["t0"], frozenset(r["far_team"]))
                vote[key] = vote.get(key, 0.0) + r.get("n", 1) * max(r.get("margin", 0.0), 0.0)
            best, marg = {}, {}
            for r in rows:
                key = (r["t0"], frozenset(r["far_team"]))
                marg[key] = max(marg.get(key, 0.0), r.get("margin", 0.0))
            for (t, far), v in vote.items():
                if v > best.get(t, (None, -1))[1]:
                    best[t] = (far, v)
            return {t: (far, marg[(t, far)]) for t, (far, _) in best.items()}
        except Exception:
            return {}

    def serve_sides(self):
        """Per point (side, end, new game?) of the first serve, from work/<id>/serves.csv matched by start time; None
        where unknown."""
        f = ROOT / "work" / self.mid / "serves.csv"
        rows = [(float(r["t0"]), r.get("first_side") or "", r.get("first_end") or "", r.get("new_game") or "")
                for r in csv.DictReader(open(f))]
        sides = []
        for s, e in self.points:
            t, sd, end, ng = min(rows, key=lambda r: abs(r[0] - s), default=(1e9, "", "", ""))
            ok = abs(t - s) < 3.0 and sd in ("deuce", "ad") and end in ("near", "far")
            sides.append((sd, end, ng in ("1", "True")) if ok else None)
        return sides

    def same_side_check(self, out):
        """{point: note} where the server serves from the same side and end as on the point before, in the same game
        (work/<id>/serves.csv, matched by start time). Neither point marked X, and no missing point assumed between."""
        sides = self.serve_sides()
        notes = {}
        for i in range(1, min(len(out), len(sides))):
            a, b = sides[i - 1], sides[i]
            if not a or not b or b[2] or a[:2] != b[:2]:
                continue
            e, e0 = out[i], out[i - 1]
            if e.get("new_game") or e.get("winner") == "x" or e0.get("winner") == "x" or e.get("missing_before"):
                continue
            notes[i] = (f"served from the {b[0]} side again, like the point before: a point is missing just before "
                        "this one, or the one before doesn't count (a let or a fault: X)")
        return notes

    def _sides(self):
        try:
            from serve_side import load_people, side_at
            pp = load_people(self.mid)
            return [{1: "deuce", -1: "ad", 0: None}[side_at(pp, s + PRE)] for s, e in self.points]
        except Exception:
            return [None] * len(self.points)

    def _pose_ends(self):
        """Server's end ('near'/'far') per point from pose (work/<id>/serves.csv, serve_cut), matched by start time."""
        f = ROOT / "work" / self.mid / "serves.csv"
        try:
            rows = [(float(r["t0"]), r.get("first_end") or "", r.get("new_game") or "") for r in csv.DictReader(open(f))]
        except Exception:
            self.pose_new = [None] * len(self.points)
            return [None] * len(self.points)
        out, self.pose_new = [], []
        for s, e in self.points:
            t, end, ng = min(rows, key=lambda r: abs(r[0] - s), default=(1e9, "", ""))
            ok = abs(t - s) < 3.0
            out.append(end if ok and end in ("near", "far") else None)
            # new_game from pose: the server's end or shirt colours changed, or two deuce serves in a row
            self.pose_new.append((ng in ("1", "True")) if ok and ng in ("0", "1", "True", "False") else None)
        return out

    # keys this page owns in score.json; anything else in the file (e.g. who-won suggestions written by another
    # tool while the page is open) is kept on save and picked up again by reload_foreign()
    OWN = ("games", "camera_follows", "lineups", "auto_segments_made", "names", "first_server", "match_tb", "winners", "title", "kind", "title_auto", "board_style", "big_points", "sets_plan", "player_names", "team_order", "format", "replays", "segments",
           "first_servers",
           "show_guesses", "game_starts", "scoring_view", "missing_winners", "no_missing", "ending", "mark_times", "remembered", "watermark", "video_speed", "straighten", "cleared", "layout", "texts", "watched", "keep_clips", "match_end", "players_asked", "refind", "watched_at", "rumble")

    def _guesses_on(self):
        if "show_guesses" not in self.data and (self.out / "suggested_winners.json").exists():
            self.data["show_guesses"] = True

    def save(self):
        disk = {}
        if self.store.exists():
            try:
                disk = json.loads(self.store.read_text())
            except Exception:
                disk = {}
        for k, v in disk.items():
            if k not in self.OWN:
                self.data[k] = v
        label = self._describe(disk, self.data)
        if label:
            self.push_undo(label)                          # the files as they are now = the state before this change
        write_whole(self.store, json.dumps(self.data, indent=1))

    # ---- undo / redo (the user 2026-11-29: "oh crap I just screwed everything up, go back" must always work)
    # Before every change the match's files (score.json, points.csv, suggested_winners.json) are copied into
    # output/<id>/history/, newest last, so undo also works after the window was closed or the points video remade.
    HIST_MAX = 300
    HIST_FILES = ("score.json", "points.csv", "suggested_winners.json")
    VIEW_KEYS = {"show_guesses", "scoring_view", "mark_times", "title_auto", "sets_from_job", "watched", "watched_at", "players_asked", "refind"}     # not worth an undo step on their own
    LABELS = (("first_server", "Serves first"), ("first_servers", "who serves"), ("names", "team names"),
              ("player_names", "player names"), ("team_order", "Team 1 / Team 2"), ("match_tb", "3rd set"), ("sets_plan", "what was played"),
              ("game_starts", "new game marks"), ("segments", "scoreboards"), ("missing_winners", "a missing point"), ("no_missing", "nothing missing"),
              ("replays", "slo-mo replays"), ("title", "match name"), ("kind", "match type"),
              ("board_style", "scoreboard style"), ("ending", "ending"), ("format", "format"), ("games", "games per set"), ("camera_follows", "camera stays behind one player"),
              ("remembered", "final score you remember"), ("watermark", "Bweh mark"),
              ("video_speed", "final video speed"), ("rumble", "reduce rumble"))

    def _sets_from_job(self):
        """What was played, given in the New match window (app_job.json), becomes the match's own setting once, before
        anything is marked; after that only Match setup changes it."""
        if "sets_from_job" in self.data or self.data.get("winners"):
            return
        try:
            aj = json.loads((self.out / "app_job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not {"sets_plan", "match_tb", "games", "camera_follows"} & set(aj):
            return
        if aj.get("sets_plan"):
            self.data["sets_plan"] = aj["sets_plan"]
        if "match_tb" in aj:
            self.data["match_tb"] = bool(aj["match_tb"])
        if aj.get("games") == 4:
            self.data["games"] = 4
        if aj.get("camera_follows"):
            self.data["camera_follows"] = True
        self.data["sets_from_job"] = True

    def _describe(self, old, new):
        """What a change did, for the Undo button ('mark on point 12', 'Serves first'), or None if nothing worth undoing."""
        keys = {k for k in set(old) | set(new) if old.get(k) != new.get(k)} - self.VIEW_KEYS
        if not keys:
            return None
        parts = []
        if "winners" in keys:
            ow, nw = old.get("winners") or {}, new.get("winners") or {}
            ch = sorted((k for k in set(ow) | set(nw) if ow.get(k) != nw.get(k)), key=lambda k: int(k) if str(k).isdigit() else 0)
            if ch:
                parts.append(f"mark on point {int(ch[0]) + 1}" if len(ch) == 1 else f"marks on {len(ch)} points")
        parts += [name for k, name in self.LABELS if k in keys]
        return ", ".join(parts) or "a change"

    def _hist_dir(self):
        return self.out / "history"

    def _files_now(self):
        out = {}
        for n in self.HIST_FILES:
            f = self.out / n
            out[n] = f.read_text(encoding="utf-8") if f.exists() else None
        return out

    def _steps(self):
        d = self._hist_dir()
        return sorted(d.glob("*.json")) if d.exists() else []

    def _write_back(self, n, txt):
        write_whole(self.out / n, txt.replace("\n", "\r\n") if n.endswith(".csv") else txt)      # line ends as csv writes them

    def _put_back(self, files):
        """The match's files as they were, after a change that couldn't be written completely."""
        now = self._files_now()
        for n, txt in files.items():
            if txt is not None and now.get(n) != txt:
                try:
                    self._write_back(n, txt)
                except OSError:
                    pass

    def push_undo(self, label, keep_redo=False):
        if getattr(self, "_group", None):
            if self._group["pushed"]:
                return
            self._group["pushed"] = True
            label = self._group["label"] or label
        try:
            d = self._hist_dir()
            d.mkdir(exist_ok=True)
            safe = re.sub(r"[^\w ,.()/-]", "", label)[:80].replace("/", "-")
            hs = self._steps()
            t = time.time_ns()
            if hs and hs[-1].name[:20].isdigit():            # the PC's clock was set back: this is still the newest step
                t = max(t, int(hs[-1].name[:20]) + 1)
            write_whole(d / f"{t:020d}__{safe}.json", json.dumps(
                {"label": label, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": self._files_now()}))
            hs = self._steps()
            for f in hs[:-self.HIST_MAX]:
                f.unlink()
        except OSError:
            pass
        if not keep_redo:
            self.redo_stack = []

    class _Group:
        def __init__(self, m, label):
            self.m, self.label = m, label

        def __enter__(self):
            if not getattr(self.m, "_group", None):
                self.m._group = {"label": self.label, "pushed": False}
                self.own = True
            else:
                self.own = False

        def __exit__(self, *a):
            if self.own:
                self.m._group = None

    def undo_group(self, label):
        """with m.undo_group("Players"): several saves = one undo step."""
        return self._Group(self, label)

    def undo_label(self):
        hs = sorted(self._hist_dir().glob("*.json")) if self._hist_dir().exists() else []
        return hs[-1].stem.split("__", 1)[-1] if hs else None

    def redo_label(self):
        rs = getattr(self, "redo_stack", None) or []
        return rs[-1]["label"] if rs else None

    def _restore(self, files):
        """Put the match's files back; returns True if the point list changed (the points video must be made again)."""
        before = (self.out / "points.csv").read_text(encoding="utf-8") if (self.out / "points.csv").exists() else None
        for n, txt in files.items():
            f = self.out / n
            if txt is None:
                if f.exists() and n != "points.csv":
                    f.unlink()
            else:
                self._write_back(n, txt)
        seen, at = self.data.get("watched"), self.data.get("watched_at")
        self._read_marks()
        self._from_job()                           # undone back to before anything was saved
        if seen is not None:                       # how far the video was watched isn't a change to take back
            self.data["watched"] = seen
        if at is not None:
            self.data["watched_at"] = at
        pts = list(csv.DictReader(open(self.out / "points.csv")))
        self.points = [(float(r["start_s"]), float(r["end_s"])) for r in pts]
        self.added = {k for k, r in enumerate(pts) if r.get("confidence") == "added"}
        for a in ("_afs", "last_states"):
            if hasattr(self, a):
                delattr(self, a)
        if files.get("points.csv") != before:      # the clips are other ones: read their serves again (2026-12-29)
            self.sides, self.pose_ends, self._stale = self._sides(), self._pose_ends(), True
        return files.get("points.csv") is not None and files.get("points.csv") != before

    def undo(self):
        """Back one step. Returns (label, points_changed) or None when there is nothing to undo."""
        hs, now = self._steps(), self._files_now()
        while True:
            if not hs:
                return None
            try:
                e = json.loads(hs[-1].read_text(encoding="utf-8"))
                if e["files"].get("score.json"):
                    json.loads(e["files"]["score.json"])
                if e["files"] != now:              # else an edit that changed nothing (the same match end again): not a step
                    break
            except (ValueError, KeyError, AttributeError):       # damaged by a power cut: it blocked every step behind it
                pass
            hs.pop().unlink()
        if not hasattr(self, "redo_stack"):
            self.redo_stack = []
        try:
            changed = self._restore(e["files"])
        except OSError:                            # half put back: as it was, and the step stays
            self._put_back(now)
            raise
        self.redo_stack.append({"label": e["label"], "files": now})
        hs[-1].unlink()
        return e["label"], changed

    def redo(self):
        rs = getattr(self, "redo_stack", None) or []
        if not rs:
            return None
        e = rs.pop()
        self.push_undo(e["label"], keep_redo=True)
        return e["label"], self._restore(e["files"])

    def final_file(self):
        """The finished video of this match (it may not exist)."""
        return final_file(self.mid, self.out)

    def reload_points(self):
        """After points were added, split, joined, removed or re-marked: read the match again in place, so the review
        window can stay open (the user 2026-12-27: no waiting for the points video). Same result as opening it anew;
        the settings not saved yet and the redo steps stay."""
        keep = {k: self.__dict__[k] for k in ("redo_stack", "edit_context", "render_status", "warning", "fill")
                if k in self.__dict__}
        data, out, store = self.data, self.out, self.store
        for k in list(self.__dict__):
            if k not in ("mid", "video", "out", "store"):
                del self.__dict__[k]
        pts = list(csv.DictReader(open(out / "points.csv")))
        self.points = [(float(r["start_s"]), float(r["end_s"])) for r in pts]
        self.added = {k for k, r in enumerate(pts) if r.get("confidence") == "added"}
        self.offsets = real_offsets(self.video, self.points, out)
        self.sides = self._sides()
        self.pose_ends = self._pose_ends()
        self.data = data
        self.render_status = ""
        self.load_players()
        self.__dict__.update(keep)

    def loose(self, i):
        """Point i is marked "not a point" and stays out of the video: its clip may give way to the one next to it."""
        return 0 <= i < len(self.points) and not self.in_video(i)

    def reload_foreign(self):
        """Pick up fields another tool added to score.json (suggested winners); our own keys stay as they are."""
        try:
            disk = json.loads(self.store.read_text()) if self.store.exists() else {}
        except Exception:
            return False
        changed = False
        for k, v in disk.items():
            if k not in self.OWN and self.data.get(k) != v:
                self.data[k] = v
                changed = True
        return changed

    # ---- a point the cut missed: find it in the raw footage between two points, then insert it
    def gap(self, i):
        """(start, end) of the raw footage between point i-1 and point i (i = 0: the minute before the first point)."""
        s = self.points[i - 1][1] if i > 0 else max(0.0, self.points[0][0] - 60.0)
        if i >= len(self.points):            # after the last point: up to the end of the recording (2026-12-28)
            return s, max(s, self.recording_end(s + 600.0))
        return s, self.points[i][0]

    def recording_end(self, default):
        """Length of the full recording in seconds (default when it can't be read)."""
        if not hasattr(self, "_rec_end"):
            f = ROOT / "work" / self.mid / f"match_{self.mid}.mp4"
            d = seg_durations([f])[0] if f.exists() else float("nan")
            self._rec_end = float(d) if d == d and d > 0 else None
        return self._rec_end or default

    @staticmethod
    def _move_extras(d, rows, fn):
        """Slow-motion replays and text boxes stay on their point when the numbering changes (2026-12-28): fn = old
        number -> new one, or None (that point is gone). Both hold a time in the recording, which wins when it lies in
        another clip than the numbering says (a split). On a point that is gone, with no clip there now: dropped."""
        pts = [(float(r["start_s"]), float(r["end_s"])) for r in rows]
        for key, tk in (("replays", "t0"), ("texts", "at")):
            if not d.get(key):
                continue
            out = []
            for x in d[key]:
                k, t = fn(int(x.get("point", 0))), float(x.get(tk, -1.0))
                if k is None or not (0 <= k < len(pts)) or not (pts[k][0] - 0.01 <= t <= pts[k][1] + 0.01):
                    k = next((n for n, (a, b) in enumerate(pts) if a - 0.01 <= t <= b + 0.01), k)
                if k is not None:
                    out.append(dict(x, point=k))
            d[key] = out

    def gap_rallies(self, i):
        """Audio rallies heard in the gap before point i: [(first strike, last strike)], 3+ strikes < 3 s apart."""
        g0, g1 = self.gap(i)
        try:
            h = np.load(ROOT / "work" / self.mid / "hits.npy")
        except Exception:
            return []
        t = np.sort(h[(h[:, 0] > g0 + 0.5) & (h[:, 0] < g1 - 0.5), 0])
        out, run = [], []
        for x in t:
            if run and x - run[-1] > 3.0:
                if len(run) >= 3:
                    out.append((float(run[0]), float(run[-1])))
                run = []
            run.append(x)
        if len(run) >= 3:
            out.append((float(run[0]), float(run[-1])))
        return out

    def gap_candidates(self, j, scores=None):
        """Where the point(s) assumed missing before point j may be (the user 2026-12-09: a double fault the cut missed;
        scrubbing the whole game's raw footage would waste time): the gaps from the first point of the game just
        before j up to the gap before j, longest first. A missed point adds its own length to its gap (3276: both
        points the cut missed sat in one 85 s gap, 9th longest of 147, median 23 s); sound can't tell them apart there
        (other courts are as loud as ours). [(gap before point k, gap start, gap seconds, 0)]."""
        scores = scores if scores is not None else self.scores()
        k0 = j - 1
        while k0 > 0 and j - k0 < 12 and not (scores[k0] or {}).get("new_game"):
            k0 -= 1
        out = []
        for k in range(max(1, k0), j + 1):
            g0, g1 = self.gap(k)
            if g1 - g0 < 4:
                continue
            out.append((k, float(g0), int(round(g1 - g0)), 0))
        out.sort(key=lambda c: -c[2])
        return out

    def suggest_end(self, i, t):
        """End for a point added at raw time t in the gap before point i: the last strike of the rally after t + 2 s."""
        g0, g1 = self.gap(i)
        for a, b in self.gap_rallies(i):
            if b > t:
                return min(b + 2.0, g1 - 0.1)
        return min(t + 10.0, g1 - 0.1)

    @all_or_nothing
    def insert_point(self, i, s, e):
        """Add a point (raw seconds s..e) just before point i: points.csv gets the row (confidence "added") and every
        point-numbered field in score.json / suggested_winners.json moves along, so the user's marks stay on their points.
        Backups: points_before_add.csv / score_before_add.json (overwritten by the next add)."""
        import shutil
        s, e = float(s), float(e)
        g0, g1 = self.gap(i)
        lo = self.points[i - 1][0] + 1.0 if i > 0 else 0.0
        if not (lo <= s < e <= g1 + 0.5):
            raise ValueError("The new point has to start after the previous point's serve and end before the next "
                             "point.")
        self.push_undo(f"add point {i + 1}")
        pc = self.out / "points.csv"
        shutil.copy2(pc, self.out / "points_before_add.csv")
        if self.store.exists():
            shutil.copy2(self.store, self.out / "score_before_add.json")
        rows = list(csv.DictReader(open(pc)))
        cols = list(rows[0].keys()) if rows else ["n", "start_s", "end_s", "dur_s", "confidence"]
        new = {k: "" for k in cols}
        new.update({"start_s": f"{s:.2f}", "end_s": f"{e:.2f}", "dur_s": f"{e - s:.2f}", "confidence": "added"})
        if i > 0 and float(rows[i - 1]["end_s"]) > s - 0.1:
            # the previous clip ran on into this point's serve: it now ends just before it
            pe = max(float(rows[i - 1]["start_s"]) + 0.5, s - 0.1)
            rows[i - 1]["end_s"] = f"{pe:.2f}"
            if "dur_s" in rows[i - 1]:
                rows[i - 1]["dur_s"] = f"{pe - float(rows[i - 1]['start_s']):.2f}"
        rows.insert(i, new)
        for k, r in enumerate(rows, 1):
            if "n" in r:
                r["n"] = str(k)
        write_rows(pc, cols, rows)

        def shift_keys(d):
            return {(str(int(k) + 1) if str(k).isdigit() and int(k) >= i else k): v for k, v in (d or {}).items()}
        d = self.data
        d["winners"] = shift_keys(d.get("winners"))
        d["mark_times"] = shift_keys(d.get("mark_times"))
        d["keep_clips"] = shift_keys(d.get("keep_clips"))
        d["cleared"] = shift_keys(d.get("cleared"))
        mw = shift_keys(d.get("missing_winners"))
        mw.pop(str(i + 1), None)               # the gap before the old point i is now the new point itself
        d["missing_winners"] = mw
        nm = shift_keys(d.get("no_missing"))
        if nm.get(str(i + 1)):                 # nothing else is missing around the point just added
            nm[str(i)] = 1
        d["no_missing"] = nm
        self._move_extras(d, rows, lambda k: k + 1 if k >= i else k)
        d["game_starts"] = sorted(g + 1 if g >= i else g for g in d.get("game_starts") or [])
        d["segments"] = [dict(x, **{"from": int(x["from"]) + 1}) if int(x["from"]) >= i else x
                         for x in d.get("segments") or []]
        if isinstance(d.get("suggested"), dict):
            d["suggested"] = shift_keys(d["suggested"])
        write_whole(self.store, json.dumps(d, indent=1))
        sf = self.out / "suggested_winners.json"
        if sf.exists():
            try:
                x = json.loads(sf.read_text())
                if isinstance(x.get("suggested"), dict):
                    x["suggested"] = shift_keys(x["suggested"])
                write_whole(sf, json.dumps(x, indent=1))
            except Exception:
                pass

    def end_after(self, s, t, limit):
        """End of a point that started at s and that the user called at t: the last strike between s and t + 1 s, plus
        2 s (the cutter's POST); t + 1 s if no strike was heard. Never past limit."""
        try:
            h = np.load(ROOT / "work" / self.mid / "hits.npy")[:, 0]
            k = h[(h > s + 0.3) & (h <= t + 1.0)]
            e = float(k.max()) + 2.0 if len(k) else t + 1.0
        except Exception:
            e = t + 1.0
        return max(s + 1.0, min(e, limit))

    @all_or_nothing
    def replace_stretch(self, i, j, new):
        """Re-mark points i..j (inclusive) from the raw footage: they are replaced by new = [(start, end, winner)]
        (winner 0 / 1 / None), in order. Later points' marks and every point-numbered field move by the difference.
        Backups: points_before_remark.csv / score_before_remark.json."""
        import shutil
        n_old = j - i + 1
        new = sorted(new)
        lo = self.points[i - 1][0] + 1.0 if i > 0 else 0.0
        hi = self.points[j + 1][0] if j + 1 < len(self.points) else 1e12
        if any(not (lo <= s < e <= hi + 0.5) for s, e, _ in new):
            raise ValueError("A marked point falls outside the stretch.")
        for k in range(len(new) - 1):        # a clip stops before the next marked serve (2026-12-28)
            if new[k + 1][0] - new[k][0] < 0.7:
                raise ValueError("Two of the marked serves are less than a second apart. Mark them again.")
            new[k] = (new[k][0], min(new[k][1], new[k + 1][0] - 0.1), new[k][2])
        self.push_undo(f"re-mark points {i + 1}-{j + 1}")
        old_start = [p[0] for p in self.points]
        pc = self.out / "points.csv"
        shutil.copy2(pc, self.out / "points_before_remark.csv")
        if self.store.exists():
            shutil.copy2(self.store, self.out / "score_before_remark.json")
        rows = list(csv.DictReader(open(pc)))
        cols = list(rows[0].keys())
        if i > 0 and new and float(rows[i - 1]["end_s"]) > new[0][0] - 0.1:
            pe = max(float(rows[i - 1]["start_s"]) + 0.5, new[0][0] - 0.1)       # previous clip ran into it
            rows[i - 1]["end_s"] = f"{pe:.2f}"
            if "dur_s" in rows[i - 1]:
                rows[i - 1]["dur_s"] = f"{pe - float(rows[i - 1]['start_s']):.2f}"
        add = []
        for s, e, _ in new:
            r = {k: "" for k in cols}
            r.update({"start_s": f"{s:.2f}", "end_s": f"{e:.2f}", "dur_s": f"{e - s:.2f}", "confidence": "added"})
            add.append(r)
        rows[i:j + 1] = add
        for k, r in enumerate(rows, 1):
            if "n" in r:
                r["n"] = str(k)
        write_rows(pc, cols, rows)
        delta = len(new) - n_old

        def move(d, drop_from=i, drop_to=j):
            out = {}
            for k, v in (d or {}).items():
                if not str(k).isdigit():
                    out[k] = v
                    continue
                k2 = int(k)
                if drop_from <= k2 <= drop_to:
                    continue
                out[str(k2 + delta) if k2 > drop_to else str(k2)] = v
            return out
        d = self.data
        win = move(d.get("winners"))
        for k, (_, _, w) in enumerate(new):
            if w in (0, 1):
                win[str(i + k)] = int(w)
        d["winners"] = win
        d["mark_times"] = move(d.get("mark_times"))
        d["keep_clips"] = move(d.get("keep_clips"))
        self._move_extras(d, rows, lambda k: None if i <= k <= j else k + delta if k > j else k)
        d["cleared"] = move(d.get("cleared"))
        d["missing_winners"] = move(d.get("missing_winners"), i, j + 1)
        nm = move(d.get("no_missing"), i, j + 1)
        after = (d.get("no_missing") or {}).get(str(j + 1))
        if after and new:                      # nothing missing up to the point after it: nor in the stretch just watched
            nm.update({str(k): 1 for k in range(i, i + len(new))}, **{str(i + len(new)): after})
        d["no_missing"] = nm
        d["game_starts"] = sorted({g + delta if g > j else g for g in d.get("game_starts") or [] if not (i <= g <= j)})
        segs = []                             # one inside the stretch goes to the first new clip from its time on (2026-12-29:
        for x in d.get("segments") or []:     # it was dropped, and every later point counted for the old teams)
            f = int(x["from"])
            if i < f <= j:
                f = next((i + k for k, (a, _b, _w) in enumerate(new) if a >= old_start[f] - 3.0), i + len(new))
                if f >= len(rows):
                    continue
            elif f > j:
                f += delta
            if not any(int(y["from"]) == f for y in segs):
                segs.append(dict(x, **{"from": f}))
        d["segments"] = segs
        if isinstance(d.get("suggested"), dict):
            d["suggested"] = move(d["suggested"])
        write_whole(self.store, json.dumps(d, indent=1))
        sf = self.out / "suggested_winners.json"
        if sf.exists():
            try:
                x = json.loads(sf.read_text())
                if isinstance(x.get("suggested"), dict):
                    x["suggested"] = move(x["suggested"])
                write_whole(sf, json.dumps(x, indent=1))
            except Exception:
                pass

    # ---- who serves: the exact player (doubles partners take turns on their team's service games)
    def _player_colours(self):
        """Torso colour (median Lab, like serve_pose.server_colours) of each named player, from the Players crops:
        {initials: Lab}. Cached."""
        if hasattr(self, "_pcol"):
            return self._pcol
        self._pcol = {}
        try:
            import cv2
            pl = json.loads((self.out / "players.json").read_text())
            names = self.data.get("player_names") or {}
            for p in pl.get("players", []):
                nm = str(names.get(str(p["id"]), "")).strip()
                if not nm:
                    continue
                labs = []
                for c in p.get("crops") or []:
                    im = cv2.imread(str(self.out / c))
                    if im is None:
                        continue
                    h, w = im.shape[:2]
                    patch = im[int(h * 0.22): int(h * 0.48), int(w * 0.3): int(w * 0.7)]
                    if patch.size:
                        labs.append(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float), 0))
                if labs:
                    self._pcol[nm] = np.median(np.array(labs), 0)
        except Exception:
            self._pcol = {}
        return self._pcol

    def _serve_colours(self):
        """Server torso Lab per point from work/<id>/serves.csv (matched by start time), or None."""
        if hasattr(self, "_scol"):
            return self._scol
        self._scol = [None] * len(self.points)
        try:
            rows = [r for r in csv.DictReader(open(ROOT / "work" / self.mid / "serves.csv")) if r.get("server_L")]
            for i, (s, e) in enumerate(self.points):
                r = min(rows, key=lambda r: abs(float(r["t0"]) - s), default=None)
                if r and abs(float(r["t0"]) - s) < 3.0:
                    self._scol[i] = np.array([float(r["server_L"]), float(r["server_a"]), float(r["server_b"])])
        except Exception:
            pass
        return self._scol

    def auto_first_servers(self, k, states):
        """Detected first server per team for scoreboard k: the server's shirt colour over each team's first
        service game vs the players' colours (Players crops). {team: initials} for the teams it is clear on."""
        cache = getattr(self, "_afs", {})
        key = (k, len(states), json.dumps(self.data.get("player_names") or {}, sort_keys=True), str(self.names_at(0)))
        if key in cache:
            return cache[key]
        segs = self.segments()
        lo = segs[k]["from"]
        hi = segs[k + 1]["from"] if k + 1 < len(segs) else len(self.points)
        pcol, scol = self._player_colours(), self._serve_colours()
        teams = self.team_players(lo)
        out = {}
        for t in (0, 1):
            pl = teams[t] if t < len(teams) else []
            if len(pl) != 2 or any(p not in pcol for p in pl):
                continue
            idx = [x for x in range(lo, min(hi, len(states))) if states[x].server == t]
            if not idx:
                continue
            first = [idx[0]]                               # the team's first service turn: until the server changes
            for x in idx[1:]:
                if x == first[-1] + 1:
                    first.append(x)
                else:
                    break
            cols = [scol[x] for x in first if scol[x] is not None]
            if not cols:
                continue
            c = np.median(np.array(cols), 0)
            d = [float(np.linalg.norm(c - pcol[p])) for p in pl]
            if min(d) * 1.25 < max(d):                    # clearly closer to one of the two partners
                out[str(t)] = pl[int(np.argmin(d))]
        cache[key] = out
        self._afs = cache
        return out

    def team_players(self, i):
        """The two players of each team on point i's scoreboard, from the team names ("AB/CD")."""
        return [[p for p in str(n).split("/") if p.strip()] for n in self.names_at(i)]

    def server_player(self, i, states=None):
        """Name of the player serving point i, or None if first servers aren't set for this scoreboard. Each time a
        team starts a service turn (a new game, or a tiebreak turn) the other partner serves."""
        k, seg = self.seg_of(i)
        if states is None:
            states = getattr(self, "last_states", None) or self.resolve()[2]
        fs = (self.data.get("first_servers") or {}).get(str(k)) or self.auto_first_servers(k, states)
        if not fs:
            return None
        if i >= len(states):
            return None
        turns, was = [0, 0], None              # service games so far; a tiebreak is one, of the team that opened it
        for x in range(seg["from"], i + 1):
            if x >= len(states):
                return None
            st = states[x]
            game = (len(st.sets), sum(st.games), bool(st.tb))
            if game != was:
                op = st.tb_first if st.tb and st.tb_first in (0, 1) else st.server
                if was and game[0] == was[0]:
                    for k_ in range(game[1] - was[1] - 1):    # a game with no clip at all between the two
                        turns[1 - op if k_ % 2 == 0 else op] += 1
                turns[op] += 1
                was = game
        st, t = states[i], states[i].server
        if st.tb and st.tb_first in (0, 1):    # inside it: one point, then two each, the four in turn
            n = (sum(st.points) + 1) // 2 // 2
            turns = [x + n for x in turns]
            turns[1 - st.tb_first] += 1
        pl = self.team_players(i)[t]
        if len(pl) != 2 or fs.get(str(t)) not in pl:
            return None
        return pl[(pl.index(fs[str(t)]) + turns[t] - 1) % 2]

    def serve_names(self, i, names, states=None):
        """Team names with a * on the serving player (AB*/CD), when set up: the score box draws the ball there instead."""
        try:
            p = self.server_player(i, states)
        except Exception:
            p = None
        if not p:
            return tuple(names)
        out = []
        for n in names:
            pl = str(n).split("/")
            out.append("/".join(x + "*" if x == p else x for x in pl) if p in pl else n)
        return tuple(out)

    def set_first_servers(self, k, fs):
        d = dict(self.data.get("first_servers") or {})
        if fs:
            d[str(k)] = {str(t): v for t, v in fs.items() if v}
        else:
            d.pop(str(k), None)
        self.data["first_servers"] = d
        self.save()

    @all_or_nothing
    def adjust_point(self, i, s=None, e=None):
        """Move point i's start and/or end (raw seconds) in points.csv; the numbering doesn't change, so every mark stays.
        A start moved into the previous clip ends that clip just before it; an end stops just before the next point.
        Returns the new (start, end). Backup: points_before_adjust.csv. The points video is then out of date."""
        import shutil
        self.push_undo(f"start or end of point {i + 1}")
        pc = self.out / "points.csv"
        rows = list(csv.DictReader(open(pc)))
        s0, e0 = self.points[i]
        s = s0 if s is None else float(s)
        e = e0 if e is None else float(e)
        lo = self.points[i - 1][0] + 1.0 if i > 0 else 0.0
        hi = self.points[i + 1][0] - 0.05 if i + 1 < len(self.points) else max(self.recording_end(e + 1e9), e0)
        if self.loose(i + 1):                # a "not a point" clip gives way (the user 2026-12-27), down to half a second
            hi = max(hi, self.points[i + 1][1] - 0.55)
        if self.loose(i - 1):
            lo = self.points[i - 1][0] + 0.55
        least = min(1.0, e0 - s0)            # only the side that was moved gives way (2026-12-28): a short clip's end
        if abs(s - s0) < 0.005:              # used to push its start into the point before
            s, e = s0, min(max(hi, e0) if e <= e0 else hi, max(e, s0 + least))
        elif abs(e - e0) < 0.005:
            s, e = max(lo, min(s, e0 - least)), e0
        else:
            s = max(lo, min(s, e - 1.0))
            e = min(hi, max(e, s + 1.0))
        shutil.copy2(pc, self.out / "points_before_adjust.csv")
        rows[i]["start_s"], rows[i]["end_s"] = f"{s:.2f}", f"{e:.2f}"
        if "dur_s" in rows[i]:
            rows[i]["dur_s"] = f"{e - s:.2f}"
        if i > 0 and float(rows[i - 1]["end_s"]) > s - 0.05:
            pe = max(float(rows[i - 1]["start_s"]) + 0.5, s - 0.05)
            rows[i - 1]["end_s"] = f"{pe:.2f}"
            if "dur_s" in rows[i - 1]:
                rows[i - 1]["dur_s"] = f"{pe - float(rows[i - 1]['start_s']):.2f}"
            self.points[i - 1] = (self.points[i - 1][0], pe)
        if i + 1 < len(self.points) and self.points[i + 1][0] < e + 0.05:
            ns, ne = round(e + 0.05, 2), self.points[i + 1][1]
            rows[i + 1]["start_s"] = f"{ns:.2f}"
            if "dur_s" in rows[i + 1]:
                rows[i + 1]["dur_s"] = f"{ne - ns:.2f}"
            self.points[i + 1] = (ns, ne)
        write_rows(pc, list(rows[0].keys()), rows)
        self.points[i] = (s, e)
        # the serving side and end are read at the clip's start: a joined clip trimmed back to its serve kept the reading
        # of the part cut away until the match was opened again, and the score assumed a missing point (2026-12-29)
        self.sides, self.pose_ends, self._stale = self._sides(), self._pose_ends(), True
        return s, e

    def _drop_stale(self):
        """After a trim: forget what was worked out from the old clip times (scores() does it, so the review window
        works it out in the background instead of while the clip is being dragged)."""
        if getattr(self, "_stale", False):
            for k in ("_base", "_resolve_key", "_resolve_val", "_guess_key", "_guess_val", "_calls_c", "_afs"):
                self.__dict__.pop(k, None)
            self._cue_cache, self._sug_cache, self._stale = {}, {}, False

    @all_or_nothing
    def remove_added_point(self, i):
        """Undo an added point (only rows added by hand): drop it from points.csv and move every point-numbered field
        in score.json / suggested_winners.json back by one. Backups as insert_point."""
        import shutil
        self.push_undo(f"remove added point {i + 1}")
        pc = self.out / "points.csv"
        rows = list(csv.DictReader(open(pc)))
        if not (0 <= i < len(rows)) or rows[i].get("confidence") != "added":
            raise ValueError("Only points you added yourself can be removed (use X for a cut point that isn't a point).")
        shutil.copy2(pc, self.out / "points_before_remove.csv")
        if self.store.exists():
            shutil.copy2(self.store, self.out / "score_before_remove.json")
        cols = list(rows[0].keys())
        del rows[i]
        for k, r in enumerate(rows, 1):
            if "n" in r:
                r["n"] = str(k)
        write_rows(pc, cols, rows)

        def back(d):
            out = {}
            for k, v in (d or {}).items():
                if str(k).isdigit():
                    k2 = int(k)
                    if k2 == i:
                        continue
                    out[str(k2 - 1) if k2 > i else str(k2)] = v
                else:
                    out[k] = v
            return out
        d = self.data
        d["winners"] = back(d.get("winners"))
        d["mark_times"] = back(d.get("mark_times"))
        d["keep_clips"] = back(d.get("keep_clips"))
        d["cleared"] = back(d.get("cleared"))
        d["missing_winners"] = back(d.get("missing_winners"))
        d["no_missing"] = back(d.get("no_missing"))
        self._move_extras(d, rows, lambda k: None if k == i else k - 1 if k > i else k)
        d["game_starts"] = sorted({g - 1 if g > i else g for g in d.get("game_starts") or [] if g != i or i == 0})
        segs = []                             # one that started on the removed clip starts on the next one
        for x in d.get("segments") or []:
            f = int(x["from"]) - (int(x["from"]) > i)
            if f < len(rows) and not any(int(y["from"]) == f for y in segs):
                segs.append(dict(x, **{"from": f}))
        d["segments"] = segs
        if isinstance(d.get("suggested"), dict):
            d["suggested"] = back(d["suggested"])
        write_whole(self.store, json.dumps(d, indent=1))
        sf = self.out / "suggested_winners.json"
        if sf.exists():
            try:
                x = json.loads(sf.read_text())
                if isinstance(x.get("suggested"), dict):
                    x["suggested"] = back(x["suggested"])
                write_whole(sf, json.dumps(x, indent=1))
            except Exception:
                pass

    @all_or_nothing
    def merge_next(self, i):
        """Join point i and point i + 1 into one clip (the cutter split one rally in two; the user 2026-12-09): it runs
        from point i's start to point i + 1's end. Who won comes from the second part (the rally's end decides),
        else the first. Every later point-numbered field moves back by one, so the user's marks stay on their points.
        Logged as "merge" in cut_edits.jsonl (not as "not a point": both parts were real play). Backups:
        points_before_merge.csv / score_before_merge.json."""
        import shutil
        if not (0 <= i < len(self.points) - 1):
            raise ValueError("There is no next point to join this one with.")
        self.push_undo(f"join points {i + 1} and {i + 2}")
        pc = self.out / "points.csv"
        rows = list(csv.DictReader(open(pc)))
        shutil.copy2(pc, self.out / "points_before_merge.csv")
        if self.store.exists():
            shutil.copy2(self.store, self.out / "score_before_merge.json")
        cols = list(rows[0].keys())
        a, b = rows[i], rows[i + 1]
        a["end_s"] = b["end_s"]
        if "dur_s" in a:
            a["dur_s"] = f"{float(a['end_s']) - float(a['start_s']):.2f}"
        del rows[i + 1]
        for k, r in enumerate(rows, 1):
            if "n" in r:
                r["n"] = str(k)
        write_rows(pc, cols, rows)
        j = i + 1

        def back(d, keep_second=False):
            """Keys > j move back by one; key j is dropped (or, keep_second, becomes key i when it has a value)."""
            out = {}
            for k, v in (d or {}).items():
                if not str(k).isdigit():
                    out[k] = v
                    continue
                k2 = int(k)
                if k2 == j:
                    if keep_second:
                        out[str(i)] = v
                    continue
                out[str(k2 - 1) if k2 > j else str(k2)] = v
            return out
        d = self.data
        win = d.get("winners") or {}
        w2, w1 = win.get(str(j)), win.get(str(i))
        d["winners"] = back(win)
        if w2 in (0, 1):
            d["winners"][str(i)] = w2
        elif w1 not in (0, 1):
            d["winners"].pop(str(i), None)            # neither part was decided ("x" / "?" on a part is not the rally's)
        d["mark_times"] = back(d.get("mark_times"), keep_second=str(j) in (d.get("mark_times") or {}))
        d["keep_clips"] = back(d.get("keep_clips"))
        d["cleared"] = back(d.get("cleared"))
        d["no_missing"] = back(d.get("no_missing"))
        d["missing_winners"] = back(d.get("missing_winners"))      # a "missing point" between the two parts: gone
        self._move_extras(d, rows, lambda k: k - 1 if k > i else k)
        d["game_starts"] = sorted({g - 1 if g > j else g for g in d.get("game_starts") or [] if g != j})
        d["segments"] = [dict(x, **{"from": int(x["from"]) - 1}) if int(x["from"]) > j
                         else dict(x, **{"from": i}) if int(x["from"]) == j else x
                         for x in d.get("segments") or []]
        if isinstance(d.get("suggested"), dict):
            d["suggested"] = back(d["suggested"], keep_second=True)
        write_whole(self.store, json.dumps(d, indent=1))
        sf = self.out / "suggested_winners.json"
        if sf.exists():
            try:
                x = json.loads(sf.read_text())
                if isinstance(x.get("suggested"), dict):
                    x["suggested"] = back(x["suggested"], keep_second=True)
                write_whole(sf, json.dumps(x, indent=1))
            except Exception:
                pass
        self.points[i] = (self.points[i][0], self.points[j][1])
        del self.points[j]
        self.added = {k - 1 if k > j else k for k in self.added if k != j}

    # ---- edits (the web routes below and the desktop app gui.py both call these)
    def set_missing_winner(self, i, w):
        """The user says who won the point missing from the video just before point i (Shift+1 / Shift+2); None clears."""
        mw = dict(self.data.get("missing_winners") or {})
        if w is None:
            mw.pop(str(i), None)
        else:
            mw[str(i)] = int(w)
            self._no_missing_off(i)
        self.data["missing_winners"] = mw
        self.save()

    def _no_missing_off(self, i):
        nm = dict(self.data.get("no_missing") or {})
        nm.pop(str(i), None)
        while i > 0 and nm.get(str(i - 1)) == 1:       # down to where K was pressed before (2)
            i -= 1
            nm.pop(str(i))
        self.data["no_missing"] = nm

    def no_missing_at(self):
        """The points K was pressed on: 2 in data["no_missing"], 1 = the earlier ones of that game, filled in."""
        nm = {int(k): v for k, v in (self.data.get("no_missing") or {}).items()}
        out = {k for k, v in nm.items() if v == 2}
        for k in nm:                                   # a run without a 2 (its point was removed): its last one
            if k + 1 not in nm:
                a = k
                while a in nm and nm[a] != 2:
                    a -= 1
                if a not in nm:
                    out.add(k)
        return sorted(out)

    def set_no_missing(self, i, on=True):
        """K on a "1 point missing" note: nothing is missing there, so the score must not assume a point (a friend
        2026-12-29: the note could be hidden, the extra point stayed in the score). Holds from that game's first point on
        to point i, or the assumed point only moves one clip back. K again: the app may assume one again."""
        if not on:
            self._no_missing_off(i)
        else:
            states = self.resolve()[2]
            nm = dict(self.data.get("no_missing") or {})
            nm[str(i)] = 2
            k = i - 1
            while k > 0 and i - k <= 12 and i < len(states) and tuple(states[k].points) != (0, 0):
                nm.setdefault(str(k), 1)
                k -= 1
            for a in range(k + 1, i + 1):
                (self.data.get("missing_winners") or {}).pop(str(a), None)
            self.data["no_missing"] = nm
        self.save()

    def toggle_game_start(self, i):
        """The user's "a new game starts at this point" (N key): the score must be at 0-0 here; points missing from
        the cut before it are filled in by the resolver."""
        gs = set(self.data.get("game_starts") or [])
        gs ^= {i}
        self.data["game_starts"] = sorted(gs)
        self.save()

    def note_mark_time(self, i, t, playing):
        """Raw-video second at which the user marked point i (= when he knew it was over; only meaningful while playing).
        The first mark of a point is kept: later re-marks are corrections, not reactions. Saved with set_winner."""
        mt = self.data.setdefault("mark_times", {})
        if str(i) not in mt:
            mt[str(i)] = {"t": round(float(t), 2), "playing": bool(playing)}

    def set_winner(self, i, w):
        """w = 0 / 1 (team that won), "x" (not a point) or None (clear)."""
        if w is None:
            self.data["winners"].pop(str(i), None)
        else:
            self.data["winners"][str(i)] = w
        if w != "x" and str(i) in (self.data.get("keep_clips") or {}):
            self.data["keep_clips"] = {k: v for k, v in self.data["keep_clips"].items() if k != str(i)}
        self.save()

    # ---- "keep, not a point" (the user 2026-12-05): a clip that isn't a point (a funny moment between points) but goes
    # in the video. It is marked "not a point" (x) for the score, so scoring never sees it; data["keep_clips"] = {i: 1}
    # puts it back in the video, with the scoreboard showing the score as it stands.
    def is_keep_clip(self, i):
        return (self.data.get("winners", {}).get(str(i)) == "x"
                and str(i) in (self.data.get("keep_clips") or {}))

    def in_video(self, i):
        """Point i is in the finished video: not marked 'not a point', or a kept clip."""
        return self.data.get("winners", {}).get(str(i)) != "x" or self.is_keep_clip(i)

    @one_step
    def toggle_keep(self, i):
        """Shift+X: clip i becomes "keep, not a point" (marked not a point, kept in the video); again: back to a plain
        'not a point'. Returns True when it is now kept."""
        self.push_undo(f"keep clip {i + 1}")
        kc = dict(self.data.get("keep_clips") or {})
        if self.is_keep_clip(i):
            kc.pop(str(i), None)
            on = False
        else:
            if self.data.get("winners", {}).get(str(i)) != "x":
                self.set_winner(i, "x")
            kc[str(i)] = 1
            on = True
        self.data["keep_clips"] = kc
        self.save()
        return on

    # ---- match end (the owner 2026-12-22, src/match_end.py): clips after it are marked "not a point"; it remembers
    # which ones it marked so moving the end or "keep everything" undoes only those
    def match_end_guess(self):
        import match_end
        return match_end.guess([(p[0], p[1]) for p in self.points])

    def scored_after(self, t):
        """Clips after t the user has already given to a team."""
        import match_end
        W = self.data.get("winners") or {}
        return [i for i in match_end.after([(p[0], p[1]) for p in self.points], t) if W.get(str(i)) in (0, 1, "?")]

    @one_step
    def set_match_end(self, t, scored=False):
        """t = raw second the match ended (clips starting after it are not points), or None = keep every clip.
        scored: clips after it that are already scored are left out too (their marks come back with "keep every clip")."""
        import match_end
        self.push_undo("match end")
        W = self.data.setdefault("winners", {})
        old = self.data.get("match_end") or {}
        # marked clips are remembered by their raw start time: adding / removing clips renumbers them
        unmark_end(W, self.points, old, self.data.get("keep_clips") or {})
        marked, was = [], {}
        for i in match_end.after([(p[0], p[1]) for p in self.points], t):
            w = W.get(str(i))
            if w is None or (scored and w in (0, 1, "?")):
                s = round(float(self.points[i][0]), 2)
                if w is not None:
                    was[str(s)] = w
                W[str(i)] = "x"
                marked.append(s)
        self.data["match_end"] = dict({"t": None if t is None else round(float(t), 2), "marked": marked},
                                      **({"was": was} if was else {}))
        self.save()
        return marked

    def setup(self, body):
        for k in ("names", "first_server", "match_tb", "show_guesses", "ending", "title", "kind", "title_auto",
                  "board_style", "sets_plan", "big_points", "straighten", "rumble"):
            if k in body:
                self.data[k] = body[k]
        self.save()

    def set_players(self, body):
        """body: player_names {id: name}, team_order [team for "Team 1", team for "Team 2"], format.
        The team names become the players' initials joined by '/' (e.g. AB/CD)."""
        for k in ("player_names", "team_order", "format"):
            if k in body:
                self.data[k] = body[k]
        if self.players and self.players.get("teams"):
            pn = self.data.get("player_names", {})
            order = self.data.get("team_order", [0, 1])
            names = []
            for t in order:
                names.append(self.team_name(self.players["teams"][t]) or f"TEAM {len(names) + 1}")
            self.data["names"] = names
            if len((self.players or {}).get("runs") or []) > 1:
                self.auto_segments()
        self.save()

    def names_from_lineups(self, known=None):
        """Player names from the "Who played" rows, matched to the video's people: every person must play in exactly
        the line-ups the rows say, and each row's two teams should be pairs the video saw in that part. Naming one
        person settles the rest, but the video can't tell e.g. the two people who stayed all evening apart by name, so
        -> (best {id: name}, the next-best other way round or None), or (None, None) when the rows don't fit.
        known: {id: name} that is sure already (the Quick questions): only namings that keep to it."""
        rows = [r for r in self.lineups_told() if any(str(x).strip() for t in r.get("teams") or [] for x in t)]
        P = self.players or {}
        if not rows or not P.get("players"):
            return None, None
        key = lambda x: " ".join(str(x).lower().split())
        disp = {}
        groups = []                                   # (set of names, [rows])
        for r in rows:
            ppl = frozenset(key(x) for t in r["teams"] for x in t if key(x))
            for t in r["teams"]:
                for x in t:
                    if key(x):
                        disp.setdefault(key(x), str(x).strip())
            pk = frozenset(frozenset(key(x) for x in t if key(x)) for t in r["teams"])
            if groups and groups[-1][2] == pk:          # one part per line-up, as player_ids.people_groups
                groups[-1][1].append(r)
            else:
                groups.append((ppl, [r], pk))
        parts = [list(L["players"]) for L in P.get("lineups") or []] or [[p["id"] for p in P["players"]]]
        if len(parts) != len(groups) or any(len(g[0]) != len(pt) for g, pt in zip(groups, parts)):
            return None, None
        seen = {}                                     # part -> the video's pairings there, in order
        for r in P.get("runs") or []:
            part = int(r.get("lineup", 0))
            pr = frozenset(frozenset(int(x) for x in t) for t in r["teams"])
            if pr not in seen.setdefault(part, []):
                seen[part].append(pr)
        ids = sorted({p for pt in parts for p in pt})
        allowed = {p: set.intersection(*[set(g[0]) for g, pt in zip(groups, parts) if p in pt]) for p in ids}
        sols = []

        def score(asg):
            inv = {v: k for k, v in asg.items()}
            sc = 0.0
            for j, (g, rs, _) in enumerate(groups):
                for k, r in enumerate(rs):
                    try:
                        pr = frozenset(frozenset(inv[key(x)] for x in t if key(x)) for t in r["teams"])
                    except KeyError:
                        continue
                    vs = seen.get(j, [])
                    if pr in vs:
                        sc += 1.0 + (0.25 if vs.index(pr) == k else 0.0)
            return sc

        def rec(i, asg, used):
            if i == len(ids):
                sols.append((score(asg), dict(asg)))
                return
            p = ids[i]
            for nm in sorted(allowed[p] - used):
                asg[p] = nm
                rec(i + 1, asg, used | {nm})
                del asg[p]
            if len(sols) > 5000:
                return
        rec(0, {}, set())
        # every part must use exactly its rows' people
        sols = [(sc, a) for sc, a in sols if all({a[p] for p in pt} == set(g[0]) for g, pt in zip(groups, parts))]
        if not sols:
            return None, None
        told = {int(p): key(x) for p, x in (known or {}).items() if str(x).strip()}
        if told:
            sols = [(sc, a) for sc, a in sols if all(a.get(p) == x for p, x in told.items())]
            if not sols:
                return None, None
        sols.sort(key=lambda z: -z[0])
        best = sols[0]
        others = [s_ for s_ in sols[1:] if s_[0] >= best[0] - 0.5 and s_[1] != best[1]]
        alt = others[0] if others else None
        if len(groups) == 1 and others and not told:
            # one line-up: "the other way around" = the two teams change places (2026-12-27; the next in line only
            # swapped two partners). It is also the one the typed score can decide.
            T = [set(t) for t in (self.players or {}).get("teams") or [] if len(t) == 2]
            here = lambda a: [{a.get(p) for p in t} for t in T]
            alt = next((s_ for s_ in others if len(T) == 2 and here(s_[1]) == here(best[1])[::-1]), alt)
        out = lambda a: {str(p): disp[n] for p, n in a.items()}
        return out(best[1]), (out(alt[1]) if alt else None)

    def names_by_score(self, cands):
        """Which of the candidate namings (names_from_lineups: best and the other way around) fits the scores typed
        per line-up: each is tried on a copy (Team 1 = the near team at the first point, a scoreboard per line-up) and
        the one whose most likely score keeps to the typed sets wins (3276: -150 vs -3146). -> index, or None when no
        scores are typed or it can't tell."""
        import copy
        res = []
        for nm in cands:
            c = copy.copy(self)
            c.data = copy.deepcopy(self.data)
            c.save = lambda *a, **k: None
            for a_ in ("_resolve_key", "_resolve_val", "_base", "_vnear", "_vteams"):
                c.__dict__.pop(a_, None)
            c._cue_cache, c._sug_cache = {}, {}
            c.data.pop("auto_segments_made", None)
            c.data["segments"] = [x for x in c.data.get("segments") or [] if not x.get("auto")]
            v0 = (c.video_lineups()[0].get("teams") or [[]])[0]
            T = (c.players or {}).get("teams") or [[], []]
            c.set_players({"player_names": nm, "team_order": [0, 1] if set(T[0]) == set(v0) else [1, 0]})
            if not any(c._targets()):
                return None
            ws = c._marks()
            res.append(c._best_path(ws, c._seg_plan())[0])
        if len(res) < 2 or abs(res[0] - res[1]) < 50:
            return None
        return int(max(range(len(res)), key=lambda k: res[k]))

    def video_teams(self, i):
        """(near players, far players) the video sees in point i (player_ids.json, the point's main piece), or None."""
        if not hasattr(self, "_vteams"):
            self._vteams = {}
            try:
                for r in json.loads((ROOT / "work" / self.mid / "player_ids.json").read_text())["points"]:
                    if "t0" in r and r.get("teams"):
                        far = sorted(int(x) for x in r["far_team"])
                        near = sorted({int(x) for t in r["teams"] for x in t} - set(far))
                        cur = self._vteams.get(r["t0"])
                        if cur is None or r.get("n", 1) > cur[2]:
                            self._vteams[r["t0"]] = (near, far, r.get("n", 1))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if not self._vteams or i >= len(self.points):
            return None
        s = self.points[i][0]
        t0 = min(self._vteams, key=lambda t: abs(t - s))
        return self._vteams[t0][:2] if abs(t0 - s) <= 3.0 else None

    def team_name(self, ids):
        """"AB/CD" from the player names, in the order the Who played rows give the pair (else by number)."""
        pn = self.data.get("player_names") or {}
        nm = [x for x in (str(pn.get(str(p), "")).strip() for p in ids) if x]
        low = [x.lower() for x in nm]
        for r in self.lineups_told():
            for t in r.get("teams") or []:
                tl = [str(x).strip().lower() for x in t]
                if sorted(tl) == sorted(low):
                    return "/".join(nm[low.index(x)] for x in tl)
        return "/".join(nm)

    MIN_RUN_POINTS = 4

    def video_lineups(self):
        """Where the people on court or their pairs change, from the video: [{"point", "teams": [near, far] there,
        "new": new people (bool)}], the first at point 0."""
        runs = (self.players or {}).get("runs") or []
        out, prev, prev_ppl = [], None, None
        for r in runs:
            if r.get("to_point", 0) - r.get("from_point", 0) + 1 < self.MIN_RUN_POINTS and prev is not None:
                continue                             # a flicker of a few points is not a new pairing
            key = (r.get("lineup", 0), frozenset(frozenset(int(x) for x in t) for t in r["teams"]))
            if prev is None or key != prev:
                i = 0 if prev is None else min(range(len(self.points)), key=lambda j: abs(self.points[j][0] - r["from_s"]))
                vt = self.video_teams(i)
                teams = [list(vt[0]), list(vt[1])] if vt and {frozenset(vt[0]), frozenset(vt[1])} == key[1]                     else [list(t) for t in r["teams"]]
                ppl = frozenset(x for t in key[1] for x in t)
                if not out or i > out[-1]["point"]:
                    out.append({"point": i, "teams": teams, "new": prev is not None and ppl != prev_ppl})
                prev_ppl = ppl
            prev = key
        return out or [{"point": 0, "teams": None, "new": False}]

    def auto_segments(self):
        """A scoreboard at every line-up change and partner change the video found (players.json pairing_runs; the
        user 2026-12-06: three line-ups in one evening, 6 people), named from the player names, Team 1 = the near end
        there (as the P window). Made once, when the names are first saved; later saves only rename them. A
        scoreboard the user set or changed (P) is never touched, and one he removed is not made again."""
        segs = [dict(x) for x in self.data.get("segments") or []]
        if not self.data.get("auto_segments_made"):
            for v in self.video_lineups()[1:]:
                if not any(int(x.get("from", -1)) == v["point"] for x in segs) and self._user_seg_near(v["point"], segs) is None:
                    segs.append({"from": v["point"], "kind": "sets", "names": ["", ""], "first_server": 0,
                                 "teams": v["teams"], "auto": True})
            self.data["auto_segments_made"] = True
        for x in segs:
            if x.get("auto") and x.get("teams"):
                x["names"] = [self.team_name(t) or f"TEAM {k + 1}" for k, t in enumerate(x["teams"])]
        self.data["segments"] = sorted(segs, key=lambda x: int(x["from"]))

    def set_replays(self, replays):
        self.data["replays"] = list(replays)
        self.save()

    def preview_replay(self, k):
        """Render replay k alone to output/<id>/replays/r<k>.mp4 and return that path."""
        rp = self.data.get("replays", [])[int(k)]
        d = self.out / "replays"
        d.mkdir(exist_ok=True)
        f = d / f"r{int(k)}.mp4"
        import straighten
        render_replay(rp, ROOT / "work" / self.mid / f"match_{self.mid}.mp4", f, straighten.level(self.mid, float(rp["t0"])))
        return f

    def preview_replay_context(self, k, before=4.0, after=3.0):
        """Replay k as it sits in the scored video (the user 2026-12-04): the last few seconds of its point as cut,
        the replay, then the start of the next kept point. No scoreboard (that needs the full render). Returns the
        path (output/<id>/replays/r<k>_context.mp4)."""
        import shutil
        import tempfile
        import straighten
        rp = self.data.get("replays", [])[int(k)]
        i = int(rp["point"])
        stitched = ROOT / "work" / self.mid / f"match_{self.mid}.mp4"
        d = self.out / "replays"
        d.mkdir(exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="bweh_rpctx_"))
        try:
            w = self.data.get("winners", {})
            nxt = next((j for j in range(i + 1, len(self.points)) if w.get(str(j)) != "x"), None)
            parts = []

            def clip(s, e, name):
                f = tmp / name
                vf = straighten.vf(self.mid, s)
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *gpu.hw(), "-ss", f"{s:.3f}",
                                "-i", str(stitched), "-map", "0:v:0", "-map", "0:a:0", *(["-vf", vf] if vf else []),
                                "-t", f"{e - s:.3f}", *gpu.fps_cap(stitched), "-c:v", "libx264", "-preset",
                                "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(f)],
                               check=True, stdin=subprocess.DEVNULL)
                parts.append(f)
            s0, e0 = self.points[i]
            clip(max(s0, e0 - before), e0, "a.mp4")
            render_replay(rp, stitched, tmp / "r.mp4", straighten.level(self.mid, float(rp["t0"])))
            parts.append(tmp / "r.mp4")
            if nxt is not None:
                s1, e1 = self.points[nxt]
                clip(s1, min(e1, s1 + after), "b.mp4")
            (tmp / "list.txt").write_text("".join(concat_line(f) for f in parts), encoding="utf-8")
            out = d / f"r{int(k)}_context.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                            str(tmp / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(out)], check=True,
                           stdin=subprocess.DEVNULL)
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def final_folder(self):
        """The folder picked for finished videos, or None (the app gives its setting)."""
        return None

    def start_render(self):
        """Start the scored render in a background thread (no-op while one runs); progress is in render_status."""
        if not self.render_status.startswith("rendering"):
            self.render_status = "rendering..."
            threading.Thread(target=self.render, daemon=True).start()
        return self.render_status

    def _suggest_file(self):
        f = self.out / "suggested_winners.json"
        try:
            mt = f.stat().st_mtime
        except OSError:
            return {}
        if getattr(self, "_sf", (None,))[0] != mt:
            try:
                self._sf = (mt, json.loads(f.read_text()))
            except Exception:
                self._sf = (mt, {})
        return self._sf[1]

    def _p_near(self, i):
        """The who-won model's own output for point i: P(the team at the NEAR end won), or None. Turning it into
        Team 1 / Team 2 needs to know who is at which end, which only the score resolver knows (missing points,
        changeovers); suggest_winners.py's own team guess got that wrong on 3268 (47 % vs the model's 70 %)."""
        if not hasattr(self, "_pn"):
            self._pn = (None, {})
        d = self.data.get("suggested")
        if not (isinstance(d, dict) and any(isinstance(v, dict) and "p_near_model" in v for v in d.values())):
            d = self._suggest_file().get("suggested")
        if not isinstance(d, dict):
            return None
        v = d.get(str(i))
        return float(v["p_near_model"]) if isinstance(v, dict) and "p_near_model" in v else None

    def suggestion(self, i):
        """The app's guess for point i as (team, confidence 0.5..1), or None. With the model's near/far
        probabilities available, the team comes from the score resolver (the most likely complete score given the user's
        marks, the camera cues and the model); otherwise from a team-level suggestion file."""
        if not self.data.get("show_guesses", False):
            return None                        # guesses hidden: don't spend time on them (draw() asks every row)
        if self._p_near(i) is not None and getattr(self, "_guessing", False) is False:
            g = self.guesses().get(i)
            if g is not None:
                return g
        return self._team_suggestion(i)

    def posted(self):
        """True once the match's YouTube link is saved (Upload -> Mark as uploaded)."""
        try:
            return bool((json.loads((self.out / "upload.json").read_text()) or {}).get("url"))
        except (OSError, ValueError, AttributeError):
            return False

    def to_check(self, scores=None, low=CHECK_LOW):
        """The points worth the user's eyes (moved here from the review window 2026-12-04 so the Library card can count
        them too): unmarked points whose guess is missing or below `low`, points the Check column flags, and the first
        point of each run of 'not settled' points (where the score starts to go wrong)."""
        w = self.data["winners"]
        scores = scores if scores is not None else self.scores()
        try:
            g = self.guesses()
        except Exception:  # noqa: BLE001
            g = {}
        out = []
        for i in range(len(self.points)):
            sc = scores[i] if i < len(scores) else None
            if w.get(str(i)) is None:
                sg = g.get(i)
                if sg is None or sg[1] < low:
                    out.append(i)
                    continue
            if sc and sc.get("flag"):
                out.append(i)
            elif sc and sc.get("unsure") and not (i > 0 and i - 1 < len(scores) and (scores[i - 1] or {}).get("unsure")):
                out.append(i)
        # a point assumed missing (the user 2026-12-09): if nothing is really missing there, one of the guesses the app
        # was sure of just before it is wrong, so they join the list too (the game it falls in: back to that game's
        # first point). {suspect point: the point with the missing-point note}
        self.check_why = {}
        for i in range(len(self.points)):
            sc = scores[i] if i < len(scores) else None
            if not (sc and sc.get("missing_before") and sc.get("missing_winner") not in (0, 1) and sc.get("flag")):
                continue
            k = i - 1
            while k >= 0 and i - k <= 10:
                if w.get(str(k)) is None and k not in out:
                    self.check_why[k] = i
                if (scores[k] or {}).get("new_game"):
                    break
                k -= 1
        # swapped pairs (2026-12-23): a guess the app is fairly sure of is most often wrong as half of a swap, one point
        # of a game given to the wrong team, so the game still adds up and the score check can't see it. In each game,
        # the shakiest unmarked guess (< PAIR_HIGH) for each team: if both teams have one, both join the list.
        # Replayed on five finished matches with the owner's marks as the answer: 253 -> 175 looks, wrong guesses
        # left for the watch-through 27 -> 2 (together with `low` 0.65 -> 0.55). {point: its pair partner}
        # Not on a posted match (a saved YouTube link; the user 2026-12-24): its score has been watched through, and a pair
        # is only a "could be", unlike the notes above.
        self.check_pair = {}
        if self.posted():
            return sorted(set(out) | set(self.check_why))
        game, cur = {}, 0
        for i in range(len(self.points)):
            sc = scores[i] if i < len(scores) else None
            if (sc or {}).get("new_game"):
                cur += 1
            sg = g.get(i)
            side = (sc or {}).get("winner")
            if w.get(str(i)) is None and sg is not None and sg[1] < PAIR_HIGH and side in (0, 1):
                k = (cur, side)
                if k not in game or sg[1] < g[game[k]][1]:
                    game[k] = i
        for c in {k[0] for k in game}:
            if (c, 0) in game and (c, 1) in game:
                a, b = game[(c, 0)], game[(c, 1)]
                for x, y in ((a, b), (b, a)):
                    if x not in out and x not in self.check_why:
                        self.check_pair[x] = y
        return sorted(set(out) | set(self.check_why) | set(self.check_pair))

    MAYBE_LONG_S = 2.0

    def maybe_long(self):
        """Clips that may run on after the point is over (the user 2026-12-04, "likely long" marks): the clip goes on
        more than MAYBE_LONG_S after the last racket hit the cutter heard inside it (work/<id>/end_debug.csv). On the
        user's own edits of 3274/3275 this flags ~27 clips a match and catches about half the clips he shortened by
        > 1.5 s (1 in 3-4 flagged is really long): a short list to preview, not a verdict. {i: seconds after the hit}."""
        key = tuple(map(tuple, self.points))
        if getattr(self, "_ml_key", None) == key:
            return self._ml
        out = {}
        try:
            import csv
            hits = sorted(float(r["last_strike"]) for r in csv.DictReader(open(ROOT / "work" / self.mid / "end_debug.csv"))
                          if r.get("last_strike"))
            for i, (s, e) in enumerate(self.points):
                inside = [h for h in hits if s <= h <= e]
                if inside and e - inside[-1] > self.MAYBE_LONG_S:
                    out[i] = round(e - inside[-1], 1)
        except Exception:  # noqa: BLE001
            out = {}
        self._ml_key, self._ml = key, out
        return out

    def why(self, i, names=("Team 1", "Team 2")):
        """Plain-language reasons behind point i's suggestion (the user 2026-12-04: "why this guess" on hover): what
        the ball / rally said, which team the ends put where, a score call heard before the serve."""
        out = []
        w = self.data["winners"].get(str(i))
        if w in (0, 1):
            out.append(f"You marked this point: {names[w]} won.")
        pn = self._p_near(i)
        sc = None
        try:
            sc = (self.last_states[i] if getattr(self, "last_states", None) and i < len(self.last_states) else None)
        except Exception:  # noqa: BLE001
            sc = None
        near = getattr(sc, "near", None)
        if pn is not None:
            end, p = ("near", pn) if pn >= 0.5 else ("far", 1 - pn)
            out.append(f"Ball and rally: the {end} end won ({round(p * 100)} %).")
        if near in (0, 1):
            vn = None
            try:
                vn = self.video_near(i)
            except Exception:  # noqa: BLE001
                pass
            src = (" (the video sees them there too)" if vn == near else
                   " (the video sees the other team there: check)" if vn in (0, 1) else "")
            out.append(f"Ends: {names[near]} near, {names[1 - near]} far, from the score{src}.")
            if pn is not None:
                tw = near if pn >= 0.5 else 1 - near
                out.append(f"Guess: {names[tw]} won.")
        try:
            c = self._calls().get(i)
        except Exception:  # noqa: BLE001
            c = None
        if c and c.get("kind") == "points":
            lab = {0: "love", 1: "15", 2: "30", 3: "40"}
            a, b = c.get("a"), c.get("b")
            heard = "deuce" if a == b == 3 else f"{lab.get(a, a)}-{lab.get(b, b)}"
            out.append(f"Heard before the serve: \"{heard}\".")
        elif c and c.get("kind") == "games":
            out.append(f"Heard before the serve: games {c.get('a')}-{c.get('b')}.")
        if not out:
            out.append("No camera cues for this point.")
        return out

    def guesses(self):
        """{i: (team, confidence)} for every point the resolver had to guess (computed as if "show guesses" is on)."""
        key = (tuple(sorted(self.data["winners"].items())), tuple(self.data.get("game_starts") or []),
               self.data.get("first_server", 0), self.data.get("match_tb", True), self._sets_plan(),
               tuple(sorted((self.data.get("missing_winners") or {}).items())), getattr(self, "_sf", (None,))[0], str(self._fmt_extra()),
               json.dumps([self.data.get(k) for k in ("segments", "remembered", "lineups", "first_near", "match_end", "no_missing")],
                          sort_keys=True, default=str))
        if getattr(self, "_guess_key", None) == key:
            return self._guess_val
        old = self.data.get("show_guesses", False)
        self._guessing = True
        try:
            self.data["show_guesses"] = True
            ws, best, states, _ = self.resolve()
        finally:
            self.data["show_guesses"] = old
            self._guessing = False
        out = {}
        for i, w in enumerate(ws):
            if w == "g":
                # The model's own call, turned into a team through the ends the resolver worked out (right on 97.5 %
                # of 3268's points). Letting the resolver also overrule the winner helped the older model (70 -> 73 %)
                # but hurt the bounce model (76 -> 70 %, 3268 held out), so the winner is the model's.
                pn = self._p_near(i)
                near = states[i].near
                tw = near if pn > 0.5 else 1 - near
                out[i] = (tw, max(0.5, min(0.99, max(pn, 1 - pn))))
        self._guess_key, self._guess_val = key, out
        return out

    def _team_suggestion(self, i):
        """Optional pre-filled who-won for point i, if another tool wrote one into score.json. Returns
        (team 0/1, confidence 0.5..1) or None. Accepted shapes (keyed by the point index as a string, or a list):
          "suggested": {"12": {"w": 0, "p": 0.83}}   or {"12": {"p_team1": 0.17}}   or {"12": 0.17}
          "winner_probs": {"12": 0.17} or [..]       (a bare number = probability that TEAM 1 won)"""
        data = self.data
        if not any(data.get(k) for k in ("suggested", "winner_probs", "suggestions")):
            data = self._suggest_file()      # suggest_winners.py without --write: output/<id>/suggested_winners.json
        for key in ("suggested", "winner_probs", "suggestions"):
            src = data.get(key)
            if src is None:
                continue
            v = src[i] if isinstance(src, list) and i < len(src) else src.get(str(i)) if isinstance(src, dict) else None
            if v is None:
                continue
            try:
                if isinstance(v, dict):
                    if v.get("w") in (0, 1):
                        return int(v["w"]), float(v.get("p", v.get("conf", 0.5)))
                    p1 = v.get("p_team1", v.get("p0", v.get("p")))
                    if p1 is None:
                        continue
                    p1 = float(p1)
                else:
                    p1 = float(v)
                return (0, p1) if p1 >= 0.5 else (1, 1 - p1)
            except (TypeError, ValueError):
                continue
        return None

    def effective_winner(self, i):
        """(winner, from_suggestion): the user's own mark if there is one, else the suggested winner (if any). An
        unmarked point with a suggestion counts as that suggestion, so the score runs on through the whole match
        and the user only has to overrule the wrong guesses (Enter still confirms one explicitly)."""
        w = self.data["winners"].get(str(i))
        if w is not None or not self.data.get("show_guesses", False):
            return w, False
        if self._p_near(i) is not None or getattr(self, "blind", False):
            return "g", True                      # decided inside the resolver, together with who is at which end
        sg = self._team_suggestion(i)
        # no guess at all (a point added by hand after the guesses were made, the user 2026-12-11 on 3277): count it as
        # "don't know" instead of ending the score there, which left the rest of the match unscored
        return (sg[0], True) if sg else ("?", True)

    # ---- scoring with "don't know" points (winner "?") and points missing from the cut, resolved by hindsight
    SIDE_ACC, END_ACC, NEWG_ACC, MARGIN = 0.93, 0.97, 0.88, 2.3   # cue reliabilities; a rival within e^2.3 = 10x ties
    MISS_LP, MAX_MISS, BEAM = math.log(0.02), 2, 60
    HORIZON = 30                     # a "?" or assumed point is settled within 30 points (several games) or never                # a point missing from the cut: rare, at most 2 in a row

    # ---- scoreboards: partners change between sets, or a tiebreak to wrap up -> a fresh scoreboard from a point on
    SEG_KINDS = {"sets": "Sets with this pairing", "tb10": "10-point tiebreak", "tb7": "7-point tiebreak"}

    def segments(self):
        """Scoreboards in order: [{"from": first point, "kind", "names", "first_server"}]. The first is the match
        set-up (names / first server / 3rd-set tiebreak at the top of the window); later ones come from
        data["segments"] (set with the P key)."""
        base = {"from": 0, "kind": "match", "names": list(self.data["names"]),
                "first_server": int(self.data.get("first_server", 0))}
        later = sorted((dict(x) for x in self.data.get("segments") or [] if 0 < int(x.get("from", 0)) < len(self.points)),
                       key=lambda x: int(x["from"]))
        return [base] + later

    def _change_window(self, c):
        """(lo, hi): the stretch around the video's line-up change at point c that belongs to it (from the change
        before it to the change after it, exclusive)."""
        pts = [int(v["point"]) for v in self.video_lineups()[1:]]
        before = [x for x in pts if x < c]
        after = [x for x in pts if x > c]
        return (before[-1] if before else 0), (after[0] if after else len(self.points))

    def _user_seg_near(self, c, segs):
        """A scoreboard the user set (P) for the same change as the video's change at point c, else None (the user
        2026-12-12 on 3278: the video saw new people at point 90, they came on at 67; his P at 67 is that change)."""
        try:
            lo, hi = self._change_window(int(c))
        except Exception:  # noqa: BLE001
            return None
        own = [x for x in segs if not x.get("auto") and x.get("kind", "sets") == "sets" and lo < int(x.get("from", 0)) < hi]
        return min(own, key=lambda x: abs(int(x["from"]) - int(c))) if own else None

    def seg_for_change(self, c):
        """Index (in segments()) of the scoreboard for the video's line-up change at point c: the one starting there,
        else the user's own (P) one for the same change, else None."""
        segs = self.segments()
        k = next((q for q, x in enumerate(segs) if q and int(x["from"]) == int(c)), None)
        if k is None:
            near = self._user_seg_near(c, [dict(x) for x in self.data.get("segments") or []])
            if near is not None:
                k = next((q for q, x in enumerate(segs) if q and int(x["from"]) == int(near["from"])), None)
        return k

    def set_segment(self, i, seg):
        """seg = {"kind", "names", "first_server"} starts a new scoreboard at point i; None removes it. A scoreboard
        set here takes the place of the app's own one for the same line-up change (no second one a few points on)."""
        segs = [x for x in self.data.get("segments") or [] if int(x.get("from", 0)) != int(i)]
        if seg is not None and int(i) > 0 and seg.get("kind", "sets") == "sets":   # a new pairing, not a tiebreak
            try:
                drop = set()
                for x in segs:
                    if x.get("auto"):
                        lo, hi = self._change_window(int(x["from"]))
                        if lo < int(i) < hi:
                            drop.add(int(x["from"]))
                segs = [x for x in segs if not (x.get("auto") and int(x["from"]) in drop)]
            except Exception:  # noqa: BLE001
                pass
        if seg is not None and int(i) > 0:
            segs.append({"from": int(i), "kind": seg.get("kind", "sets"), "names": list(seg["names"]),
                         "first_server": int(seg.get("first_server", 0))})
        # who serves first is kept by the scoreboard's place in the list: it moves with its scoreboard (2026-12-29)
        was = [(int(x["from"]), list(x["names"])) for x in self.segments()]
        fs = self.data.get("first_servers") or {}
        self.data["segments"] = sorted(segs, key=lambda x: x["from"])
        if fs:
            now = {int(x["from"]): (k, list(x["names"])) for k, x in enumerate(self.segments())}
            self.data["first_servers"] = {str(now[f][0]): fs[str(k)] for k, (f, nm) in enumerate(was)
                                          if str(k) in fs and f in now and now[f][1] == nm}
        self.save()

    def seg_of(self, i):
        segs = self.segments()
        k = 0
        for j, x in enumerate(segs):
            if x["from"] <= i:
                k = j
        return k, segs[k]

    def _fmt_extra(self):
        """Match setup's games per set (6, or 4 = Fast4: tiebreak at 3-3) and "camera stays behind one player"."""
        g = 4 if self.data.get("games") == 4 else 6
        return {"games": g, "tb_at": 3 if g == 4 else 0, "fixed_ends": bool(self.data.get("camera_follows"))}

    def _seg_fmt(self, seg, multi):
        x = self._fmt_extra()
        if seg["kind"] in ("tb10", "tb7"):
            return Fmt(sets_to_win=1, final_set_match_tb=False, **x)
        if multi:                                     # partners change: sets go on until the next scoreboard
            return Fmt(sets_to_win=99, final_set_match_tb=False, **x)
        return Fmt(final_set_match_tb=self.data.get("match_tb", True), plan=self._sets_plan(), **x)

    def _sets_plan(self):
        """data["sets_plan"] (Match setup's "What was played": [{kind, start: [a, b], if_needed}]) as Fmt.plan rows;
        () = the usual best of 3 (the 3rd set by match_tb)."""
        rows = []
        for r in self.data.get("sets_plan") or []:
            try:
                kind = r.get("kind", "set")
                a, b = (int(x) for x in (r.get("start") or [0, 0])[:2])
                if kind in ("set", "tb10", "tb7") and 0 <= a <= 6 and 0 <= b <= 6:
                    rows.append((kind, a, b, bool(r.get("if_needed"))))
            except (TypeError, ValueError, AttributeError):
                continue
        return tuple(rows)

    def _seg_state(self, seg):
        fs = int(seg.get("first_server", 0))
        if seg["kind"] in ("tb10", "tb7"):
            to = 10 if seg["kind"] == "tb10" else 7
            return State(tb=to, tb_first=fs, server=fs, near=0)
        return State(server=fs, near=0)

    def _seg_plan(self):
        """(fmt per point, {first point of a later scoreboard: its start state})."""
        segs = self.segments()
        multi = len(segs) > 1
        fmts, starts = [], {}
        k = 0
        for i in range(len(self.points)):
            while k + 1 < len(segs) and segs[k + 1]["from"] <= i:
                k += 1
            fmts.append(self._seg_fmt(segs[k], multi))
            if k > 0 and segs[k]["from"] == i:
                starts[i] = self._seg_state(segs[k])
        return fmts, starts

    def pairing_of(self, i):
        """(n, swapped) for point i (the user 2026-12-04): n = which distinct pairing of partners this is, in order of
        first appearance (0 = the match's own teams; a scoreboard with the same two teams again keeps their number),
        swapped = its Team 1 / Team 2 are the other way round from that first time. Drives the colours per pairing."""
        segs = self.segments()
        seen = []
        for x in segs:
            key = frozenset(str(n) for n in x["names"])
            if key not in [k for k, _ in seen]:
                seen.append((key, tuple(str(n) for n in x["names"])))
        _, sg = self.seg_of(i)
        names = tuple(str(n) for n in sg["names"])
        for n, (key, first) in enumerate(seen):
            if key == frozenset(names):
                return n, names != first and names == first[::-1]
        return 0, False

    def names_at(self, i):
        return tuple(self.seg_of(i)[1]["names"])

    def history_at(self, i):
        """[(names, sets)] of the scoreboards finished before point i (shown small under the live box)."""
        k, _ = self.seg_of(i)
        res = self.seg_results()
        return [r for r in res[:k] if r[1]]

    def seg_results(self):
        """[(names, sets)] per scoreboard: its result after its last decided point (unfinished set = games so far)."""
        segs = self.segments()
        ws, best, states, _ = self.resolve()
        fmts, _ = self._seg_plan()
        out = []
        for k, seg in enumerate(segs):
            end = segs[k + 1]["from"] if k + 1 < len(segs) else len(self.points)
            idx = [i for i in range(seg["from"], min(end, len(ws))) if ws[i] in (0, 1, "?", "g")]
            sets, unfinished = [], False
            if idx:
                j = idx[-1]
                st, w = states[j], best[j][1]
                if w in (0, 1) and not st.done:
                    nxt = self._step(st, w, fmts[j])
                    sets = [tuple(x) for x in nxt.sets]
                    if st.tb and st.games == (0, 0) and len(nxt.sets) > len(st.sets):
                        pp = list(st.points); pp[w] += 1
                        sets[-1] = tuple(pp)
                    elif not nxt.done and nxt.tb and nxt.games == (0, 0):     # tiebreak under way: its points
                        sets, unfinished = sets + [tuple(nxt.points)], True
                    elif not nxt.done and nxt.games != (0, 0):
                        sets, unfinished = sets + [tuple(nxt.games)], True
                elif st.done:
                    sets = [tuple(x) for x in st.sets]
            sets = Sets(sets)
            sets.open = unfinished
            out.append((tuple(seg["names"]), sets))
        return out

    def _marks(self):
        """Effective winner per point up to (and including) the first unmarked one: 0 / 1 / "x" / "?" / None."""
        ws = []
        for i in range(len(self.points)):
            w, _ = self.effective_winner(i)
            ws.append(w)
            if w is None:
                break
        return ws

    def _step(self, st, w, fmt):
        k = (st, w, fmt)
        c = _STEP_CACHE.get(k)
        if c is None:
            if len(_STEP_CACHE) > 400_000:
                _STEP_CACHE.clear()
            c = _STEP_CACHE[k] = step(st, w, fmt)[0]
        return c

    def _cue_lp(self, i, st, fmt):
        k = (i, st)
        c = self._cue_cache.get(k)
        if c is None:
            c = self._cue_cache[k] = self._cue_lp_raw(i, st, fmt)
        return c

    def _cue_lp_raw(self, i, st, fmt):
        """How well state st (before point i) fits what is known about point i: the camera's serving side
        (deuce/ad), the server's end and pose's "new game" flag, plus the user's own "new game starts here" (N key)."""
        if st.done:
            # a real point after the match is over can't happen; without this, "match over" was a free state that
            # escaped every later cue, so the decoder ended the match early (3268 at point 110: "6-3 6-3")
            return math.log(1e-6)
        lp = 0.0
        seen = self.sides[i] if i < len(self.sides) else None
        if seen and not (st.tb == 0 and not fmt.ad and st.points == (3, 3)):
            lp += math.log(self.SIDE_ACC if seen == st.side() else 1 - self.SIDE_ACC)
        pe = self.pose_ends[i] if i < len(self.pose_ends) else None
        if pe:
            lp += math.log(self.END_ACC if pe == st.server_end() else 1 - self.END_ACC)
        start = st.points == (0, 0)
        if i in set(self.data.get("game_starts") or []):
            lp += 0.0 if start else math.log(1e-4)
        elif not st.tb:
            # pose's "new game" = the server changed; in a tiebreak the server changes every 2 points, so it says
            # nothing about games there (it was pulling in phantom missing points in 3268's tiebreaks)
            pn = self.pose_new[i] if i < len(getattr(self, "pose_new", [])) else None
            if pn is not None:
                lp += math.log(self.NEWG_ACC if pn == start else 1 - self.NEWG_ACC)
        c = self._calls().get(i)
        if c is not None and not st.tb:
            fits = self._call_fits(c, st)
            if fits is not None:
                lp += math.log(self.CALL_ACC if fits else 1 - self.CALL_ACC)
        pm = getattr(self, "_pair_map", None)
        if pm is not None:
            q = self._pair_o[1][i]               # filled by _pair_choose; a changed line-up list chooses again
            if q is not None:                    # the pair the video sees at the far end (pair_cue.py), by margin
                k, side, acc = q
                lp += math.log(acc if (side ^ pm[k]) == 1 - st.near else 1 - acc)
        if not st.tb and min(st.points) >= 3 and sum(st.points) >= self.LONG_GAME_PTS:
            if (self.data.get("winners") or {}).get(str(i)) not in (0, 1):   # marked: it was played (2026-12-29: an
                lp += self.LONG_GAME_LP                                     # 18-point game got a made-up point in it)
        return lp

    # Long deuce games are rare. With unmarked points every winner sequence costs the same, so nothing stopped the best
    # path from parking in one endless deuce game whenever that dodged a biased cue (3278, hazy lens: the server's end
    # read "near" 44 times of 50, and line-up 1 decoded as one 60-point game). Each point of a game that has already
    # had LONG_GAME_PTS points (i.e. from its 15th point on) costs LONG_GAME_LP. 14 keeps every golden (yt_tMbKfODAxCU
    # has a real 13-point game that 12-13 changed); not in tiebreaks.
    LONG_GAME_PTS = int(os.environ.get("BWEH_LONG_GAME_PTS", "14"))
    LONG_GAME_LP = math.log(float(os.environ.get("BWEH_LONG_GAME_P", "0.25")))

    # ---- far-pair cue (pair_cue.py): who is at which end, from player_ids.json. On since 2026-12-27 (BWEH_PAIR_CUE=0 =
    # off): the first DJI match went from 118 to 128 right of 173, 8 matches with marks together 16 fixed / 7 broken,
    # none more than 1 worse, and the score's idea of who is at the near end was wrong on 14 points instead of 34
    PAIR_CUE = os.environ.get("BWEH_PAIR_CUE", "1") == "1"

    def _pair_obs(self):
        """Per point (scoreboard k, side of that scoreboard's dominant pair split seen far, P(right)) or None."""
        key = json.dumps(self.data.get("segments") or [], sort_keys=True)
        if getattr(self, "_pair_o", (None,))[0] != key:
            import pair_cue
            far = pair_cue.load_far(self.mid, [s for s, _ in self.points], self.out / "points.csv")
            seg = [self.seg_of(i)[0] for i in range(len(self.points))]
            out = [None] * len(self.points)
            for k in sorted(set(seg)):
                idx = [i for i in range(len(seg)) if seg[i] == k]
                po, _ = pair_cue.pair_obs([far[i] for i in idx])
                for i, q in zip(idx, po):
                    if q is not None:
                        out[i] = (k, q[0], q[1])
            self._pair_o = (key, out)
        return self._pair_o[1]

    def _pair_misfit(self, ws):
        """The way round chosen when there were fewer marks doesn't fit the score any more: choose again (once per 5
        more marks; ever more rarely when it comes out the same: a stretch the video reads badly never fits)."""
        pm, last = getattr(self, "_pair_map", None), getattr(self, "last_states", None) or []
        if pm is None or sum(1 for w in ws if w in (0, 1)) < getattr(self, "_pair_tried", 0) + getattr(self, "_pair_wait", 5):
            return False
        fit = {}
        for q, st in zip(self._pair_obs(), last):
            if q is not None and q[0] < len(pm) and st is not None and st.near is not None and not st.done:
                a = fit.setdefault(q[0], [0, 0])
                a[0] += (q[1] ^ pm[q[0]]) == 1 - st.near
                a[1] += 1
        return any(n >= 6 and a < 0.6 * n for a, n in fit.values())

    def _pair_choose(self, ws, fmt):
        """Which side of each scoreboard's pair split is its Team 1: the player numbering is not tied to the score's
        teams, so each scoreboard's way round is the one whose whole-match decode scores higher."""
        was, self._pair_map = getattr(self, "_pair_was", None), None
        obs = self._pair_obs()
        ks = sorted({q[0] for q in obs if q is not None})
        if not ks:
            return
        bits = [0] * len(self.segments())

        def run(b):
            self._pair_map = b
            self._cue_cache = {}
            return self._best_path(ws, fmt)[0]

        best = run(bits)
        for k in ks:
            b = list(bits); b[k] = 1
            s = run(b)
            if s > best:
                best, bits = s, b
        self._pair_map = bits
        self._pair_wait = 2 * getattr(self, "_pair_wait", 5) if was == bits else 5
        self._pair_was = bits
        self._pair_tried = sum(1 for w in ws if w in (0, 1))
        self._cue_cache = {}

    CALL_ACC = float(os.environ.get("BWEH_CALL_ACC", "0.95"))   # research knob; a heard score call ("forty fifteen") was right on 4 of 4 checked (3207, 2026-11-22)

    def _calls(self):
        """Score calls heard before the serves (score_calls.py -> work/<id>/score_calls.json): {point: call}."""
        if not hasattr(self, "_calls_c"):
            self._calls_c = {}
            # camera B's microphone (cam2_analyze.py) first, then the main camera's, which wins where both heard one
            by_time = self.CALLS_BY_TIME and self._call_index()
            for name in ("score_calls_B.json", "score_calls.json"):
                try:
                    for r in json.loads((ROOT / "work" / self.mid / name).read_text()):
                        call = r.get("call")
                        if by_time:
                            import score_calls                      # today's parser (older files: older parses)
                            call = score_calls.parse(r.get("text") or "") if r.get("text") else None
                        if not call or (self.CALLS_NO_GAMES and call.get("kind") == "games"):
                            continue
                        i = by_time(r) if by_time else int(r["i"])
                        if i is not None and 0 <= i < len(self.points):
                            self._calls_c[i] = call
                except Exception:
                    pass
        return self._calls_c

    # BWEH_CALLS_BY_TIME (default ON since 2026-12-03; =0 off): calls are numbered by the points.csv they were heard on; after points are
    # added or removed the numbers point at the wrong points (3274: 162 -> 176 points, 3275: 155 -> 158). With the
    # switch, each call goes to today's point whose listening window starts at the same time (within 1 s), or nowhere,
    # and its text is parsed again with today's parser (3274's "three, two, one" countdown was stored as games 2-1).
    CALLS_BY_TIME = os.environ.get("BWEH_CALLS_BY_TIME", "1") == "1"
    # BWEH_CALLS_NO_GAMES=1 (default off): ignore game-score calls ("seven five"); all 4 heard on the marked matches
    # came in the middle of a game (chat or a set score), while every point call that landed on its point fitted
    CALLS_NO_GAMES = os.environ.get("BWEH_CALLS_NO_GAMES", "0") == "1"

    def _call_index(self):
        try:
            import score_calls
            w0 = np.array([a for a, _ in score_calls.windows(self.mid, self.points)])
        except Exception:
            return None
        cfg = None
        try:
            import cam2
            cfg = cam2.load(self.mid)
        except Exception:
            pass

        def idx(r):
            if "t0" in r:
                t = float(r["t0"])
            elif "t0_b" in r and cfg:
                t = float(r["t0_b"]) * (1.0 + cfg["b"]) + cfg["a"]          # camera B time -> main time
            else:
                return None
            j = int(np.argmin(np.abs(w0 - t)))
            return j if abs(w0[j] - t) <= 1.0 else None
        return idx

    @staticmethod
    def _call_fits(c, st):
        """Does state st (before the point) match the call? None when the call can't be checked."""
        if c.get("kind") == "alts":                 # "five all": 15-all or five games all, whichever fits
            r = [Match._call_fits(x, st) for x in c.get("alts") or []]
            return True if True in r else False if r and all(x is False for x in r) else None
        if c.get("kind") == "points":
            p = st.points[st.server], st.points[1 - st.server]
            if c.get("deuce"):
                return p[0] >= 3 and p[0] == p[1]
            a, b = c.get("a"), c.get("b")
            if "ad" in (a, b):
                return p[0] >= 3 and p[1] >= 3 and ((a == "ad") == (p[0] > p[1])) and p[0] != p[1]
            if a is None or b is None:
                return None
            return (min(p[0], 3), min(p[1], 3)) == (a, b) and not (p[0] >= 3 and p[1] >= 3 and a == b == 3)
        if c.get("kind") == "games":
            g = st.games
            return st.points == (0, 0) and (c["a"], c["b"]) in (tuple(g), tuple(g)[::-1])
        return None

    def _prior(self, i, ww, st=None):
        if i not in self._sug_cache:
            pn = self._p_near(i)
            self._sug_cache[i] = ("near", pn) if pn is not None else ("team", self._team_suggestion(i))
        kind, v = self._sug_cache[i]
        if kind == "near" and st is not None:
            p = v if ww == st.near else 1 - v                    # the who-won model, through this state's ends
        else:
            sg = v if kind == "team" else None
            p = (sg[1] if sg[0] == ww else 1 - sg[1]) if sg else 0.5
        return math.log(min(max(p, 0.03), 0.97))

    TARGET_LP = -1000.0           # a score that leaves the sets the user typed: as good as impossible

    def _targets(self):
        """The sets the user typed, per scoreboard (the user 2026-12-06: "if a score is provided, it needs to fit into
        it as the source of truth"; no score typed = the app guesses on its own). Who played rows per line-up when
        there is one scoreboard per line-up, else Final score you remember for a one-scoreboard match. Each typed
        either team first. -> [tuple of (a, b) | None] per scoreboard."""
        segs = self.segments()
        off = getattr(self, "_tg_off", None) or set()      # scoreboards whose typed score is set aside (resolve)
        if off:
            self._tg_off = set()
            try:
                full = self._targets()
            finally:
                self._tg_off = off
            return [None if k in off else t for k, t in enumerate(full)]
        groups = []
        for r in self.lineups_told():
            key = frozenset(frozenset(" ".join(str(x).lower().split()) for x in t if str(x).strip())
                            for t in r.get("teams") or [])
            t0 = frozenset(" ".join(str(x).lower().split()) for x in (r.get("teams") or [[]])[0] if str(x).strip())
            if groups and groups[-1][0] == key:
                groups[-1][1].extend(r.get("sets") or [])
            else:
                groups.append([key, list(r.get("sets") or []), t0])
        conv = lambda L: tuple((int(a), int(b)) for a, b in L) or None
        if len(segs) > 1 and len(groups) == len(segs):
            out = []
            for g, sg in zip(groups, segs):
                t = conv(g[1])
                # a row's score is its first team's games first: with the names known, turn it to Team 1 first
                n1 = frozenset(" ".join(x.lower().split()) for x in str(sg["names"][0]).split("/") if x.strip())
                if t and n1 and n1 == g[2]:
                    t = ("fixed",) + t
                elif t and n1 and not (n1 & g[2]) and n1 <= frozenset().union(*g[0]) - g[2]:
                    t = ("fixed",) + tuple((b, a) for a, b in t)
                out.append(t)
            return out
        if len(segs) == 1 and self.data.get("remembered"):
            return [conv(self.data["remembered"])]
        return [None] * len(segs)

    @staticmethod
    def _fits(st, tg, final=False):  # noqa: C901
        """Can state st still end as the typed sets tg (either team's games first)? final: st is where that
        scoreboard ended (its last set may be unfinished, e.g. 3-4)."""
        done_sets = [tuple(x) for x in st.sets]
        g = tuple(st.games)
        fixed = bool(tg) and tg[0] == "fixed"
        if fixed:
            tg = tg[1:]
        for o in ((False,) if fixed else (False, True)):
            t = [(b, a) if o else (a, b) for a, b in tg]
            if len(done_sets) > len(t) or any(not _same_set(done_sets[q], t[q]) for q in range(len(done_sets))):
                continue
            if final:
                res = done_sets + ([g] if g != (0, 0) else [])
                if len(res) == len(t) and all(_same_set(x, y) for x, y in zip(res, t)):
                    return True
                continue
            if len(done_sets) == len(t) and g != (0, 0):
                continue                                     # a set more than were played
            if len(done_sets) < len(t) and (g[0] > max(t[len(done_sets)]) + 1 or g[1] > max(t[len(done_sets)]) + 1):
                continue
            return True
        return False

    def _best_path(self, ws, fmt, force=None, start=None, snaps=None, stop=None):
        """Most likely history given every mark before AND after (Viterbi over score states). Unknowns: the winner of
        each "?" point, and points missing from the cut (0-2 hidden points before any point, unknown winners).
        force: {("w", i): winner, ("iw", i, j): winner of hidden point j before i}. Returns (log score, records),
        records[i] = (winners of the hidden points before i, winner of i)."""
        mw = {int(k): v for k, v in (self.data.get("missing_winners") or {}).items()}
        none = {int(k) for k in (self.data.get("no_missing") or {})}      # nothing missing before these (K)
        force = {**{("iw", k, 0): v for k, v in mw.items()}, **(force or {})}
        fmts, seg_starts = fmt
        i0, hyps = start if start else (0, {start_state(fmts[0] if fmts else Fmt(),
                                                        int(self.data.get("first_server", 0))): (0.0, ())})
        tgs = self._targets()
        sidx, k_ = [], 0
        for i in range(len(ws)):
            if i in seg_starts and i > 0:
                k_ += 1
            sidx.append(min(k_, len(tgs) - 1))

        def end_check(hy, k):
            t = tgs[k] if 0 <= k < len(tgs) else None
            if not t:
                return hy
            return {st: (sc + (0.0 if self._fits(st, t, final=True) else self.TARGET_LP), h) for st, (sc, h) in hy.items()}
        for i in range(i0, len(ws) if stop is None else min(stop, len(ws))):
            w = ws[i]
            fmt = fmts[i]
            if i in seg_starts:                               # a new scoreboard: everyone starts from 0-0 again
                if i > 0 and i != i0:
                    hyps = end_check(hyps, sidx[i - 1])
                sc_b, h_b = max(hyps.values(), key=lambda v: v[0])
                hyps = {seg_starts[i]: (sc_b, h_b)}
            if snaps is not None:
                snaps[i] = hyps
            if w in ("x", None):
                hyps = {st: (sc, h + (((), w),)) for st, (sc, h) in hyps.items()}
                continue
            new = {}
            for st0, (sc0, h) in hyps.items():
                pre = [(st0, sc0, ())]                           # hidden points before i
                frontier = pre
                for j in range(0 if i in seg_starts or i in none else self.MAX_MISS):   # no hidden points before a fresh 0-0
                    nxt = []
                    for st, sc, iw in frontier:
                        if st.done:
                            continue
                        for ww in ([force[("iw", i, j)]] if ("iw", i, j) in force else [0, 1]):
                            nxt.append((self._step(st, ww, fmt), sc + self.MISS_LP + math.log(0.5), iw + (ww,)))
                    pre = pre + nxt
                    frontier = nxt
                for st, sc, iw in pre:
                    if i in mw and not iw and i not in none and i not in seg_starts and not st0.done:
                        continue                               # The user said a point is missing here
                    base = sc + self._cue_lp(i, st, fmt)
                    cands = [w] if w in (0, 1) else [force[("w", i)]] if ("w", i) in force else [0, 1]   # "?", "g"
                    tg = tgs[sidx[i]]
                    for ww in cands:
                        lp = base + (self._prior(i, ww, st) if w in ("?", "g") and ("w", i) not in force else 0.0)
                        nst = st if st.done else self._step(st, ww, fmt)
                        if tg and nst is not st and not self._fits(nst, tg) and self._fits(st, tg):
                            lp += self.TARGET_LP
                        if nst not in new or new[nst][0] < lp:
                            new[nst] = (lp, h + ((iw, ww),))
            hyps = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:self.BEAM])
        if stop is None and ws:
            hyps = end_check(hyps, sidx[-1])
        sc, h = max(hyps.values(), key=lambda v: v[0])
        return sc, list(h)

    def _target_notes(self, ws, best, fmt, bad):
        """{last point of a scoreboard: note} for the scoreboards in bad, whose marks (no points invented) end
        somewhere else than the score typed in Who played / Final score."""
        off, self._tg_off = self._tg_off, set()
        tgs = self._targets()
        self._tg_off = off
        fmts, seg_starts = fmt
        states = self._replay(best, fmt)
        starts = sorted({0} | set(seg_starts))
        notes = {}
        for k, a in enumerate(starts):
            b = starts[k + 1] if k + 1 < len(starts) else len(ws)
            t = tgs[min(k, len(tgs) - 1)] if tgs else None
            idx = [i for i in range(a, b) if ws[i] in (0, 1, "?", "g")]
            if min(k, len(tgs) - 1) not in bad or not t or not idx:
                continue
            last = idx[-1]
            st, w = states[last], best[last][1]
            if w in (0, 1) and not st.done:
                st = step(st, w, fmts[last])[0]
            if self._fits(st, t, final=True):
                continue
            got = [tuple(x) for x in st.sets] + ([tuple(st.games)] if tuple(st.games) != (0, 0) else [])
            typed = [x for x in t if x != "fixed"]
            fs = lambda L: ", ".join(f"{x}-{y}" for x, y in L) or "0-0"
            notes[last] = (f"your points give {fs(got)} (Team 1 first), but the score typed in Who played is "
                           f"{fs(typed)}: nothing was added to make them match. A mark is off, a point was missed, or "
                           "the typed score is off; the game chips at the top show where the games went")
        return notes

    def _replay(self, recs, fmt):
        """States before each point (after its hidden points)."""
        fmts, seg_starts = fmt
        st = start_state(fmts[0] if fmts else Fmt(), int(self.data.get("first_server", 0)))
        out = []
        for i, (iw, w) in enumerate(recs):
            fmt = fmts[i]
            if i in seg_starts:
                st = seg_starts[i]
            for x in iw:
                if not st.done:
                    st = step(st, x, fmt)[0]
            out.append(st)
            if w in (0, 1) and not st.done:
                st = step(st, w, fmt)[0]
        return out

    def resolve(self):
        """-> (marks, records, states before each point, undecided set). records[i] = (hidden points before i,
        winner used for i). A "?" point / a hidden point counts as whichever winner makes the rest of the match fit
        best; while a rival winner fits almost as well, the scores that depend on it are shown as unknown."""
        fmt = self._seg_plan()
        ws = self._marks()
        self._suggest_file()                     # make sure the suggestions file time is known before the memo key
        # with every point marked by the user the score stands on the marks alone, as before the cue
        cue = self.PAIR_CUE and "g" in ws
        memo = (tuple(ws), cue, json.dumps(self.data.get("segments") or [], sort_keys=True),
                tuple(self.data.get("game_starts") or []), self.data.get("first_server", 0),
                self.data.get("match_tb", True), str(self._fmt_extra()), self._sets_plan(), bool(self.data.get("show_guesses", False)),
                getattr(self, "_sf", (None,))[0], tuple(sorted((self.data.get("missing_winners") or {}).items())),
                json.dumps([self.data.get("remembered"), sorted(self.data.get("no_missing") or {}), self.lineups_told()], sort_keys=True))
        if getattr(self, "_resolve_key", None) == memo:
            self.last_alt = getattr(self, "_resolve_alt", {})
            self.last_alt_nears = getattr(self, "_resolve_alt_nears", {})
            return self._resolve_val
        # Reuse the previous run's hypotheses for the part of the match whose marks did not change (usually only the
        # newest point changed), and keep the per-state caches while nothing but the marks changed.
        prev = getattr(self, "_base", None)
        snaps, start = {}, None
        if prev and prev["memo"][1:] == memo[1:] and not (cue and self._pair_misfit(ws)):
            old = prev["ws"]
            p = 0
            while p < min(len(old), len(ws)) and old[p] == ws[p]:
                p += 1
            snaps = {i: h for i, h in prev["snaps"].items() if i <= p}
            if p in snaps:
                start = (p, snaps[p])
        else:
            self._cue_cache, self._sug_cache = {}, {}
            self._pair_map = None
            if cue:
                self._pair_choose(ws, fmt)
        sc, best = self._best_path(ws, fmt, snaps=snaps, start=start)
        self._base = {"memo": memo, "ws": list(ws), "snaps": snaps}
        # The typed scores check the marks, they never invent points (the user 2026-12-09, 3276: forcing 6-2 while the
        # cut and the marks were still off made the app assume points that weren't there, which flipped sets, ends and
        # names). If the typed scores can only be reached with more hidden points than the marks need on their own,
        # the marks win, and the line-up's last point gets a note saying the two don't agree.
        self._tg_off, self.target_notes = set(), {}
        hid = lambda b, a=0, e=None: sum(len(iw) for iw, _ in b[a:e])
        tgs = self._targets()
        if hid(best) and any(tgs):
            starts = sorted({0} | set(fmt[1]))
            spans = [(a, starts[k + 1] if k + 1 < len(starts) else len(ws)) for k, a in enumerate(starts)]
            self._tg_off = set(range(len(tgs)))
            best0 = self._best_path(ws, fmt)[1]
            # only the scoreboards whose typed score needs more hidden points than their marks do on their own
            bad = {min(k, len(tgs) - 1) for k, (a, e) in enumerate(spans) if hid(best, a, e) > hid(best0, a, e)}
            bad = {k for k in bad if tgs[k]}
            self._tg_off = bad
            if bad:
                snaps1 = {}
                sc1, best1 = self._best_path(ws, fmt, snaps=snaps1)
                if hid(best1) < hid(best):
                    sc, best, snaps = sc1, best1, snaps1
                    self._base = None               # the next run starts afresh (its hypotheses had the targets on)
                    self.target_notes = self._target_notes(ws, best, fmt, bad)
                else:
                    self._tg_off = set()
        states = self._replay(best, fmt)
        unsure = set()
        alts = [(("w", k), k) for k, w in enumerate(ws) if w == "?"]
        mw = {int(k) for k in (self.data.get("missing_winners") or {})}
        alts += [(("iw", k, j), k) for k, (iw, _) in enumerate(best) for j in range(len(iw)) if not (j == 0 and k in mw)]
        self.last_alt = {}
        self.last_alt_nears = {}                  # point -> which team is near in each rival score
        H = self.HORIZON
        for key, k in alts:
            cur = best[k][1] if key[0] == "w" else best[k][0][key[2]]
            force = {key: 1 - cur}
            if key[0] == "iw":                                  # keep the same number of hidden points
                force.update({("iw", k, j): best[k][0][j] for j in range(len(best[k][0])) if j != key[2]})
            # The rival run starts from the saved hypotheses before point k (everything earlier is identical) and is
            # compared HORIZON points later: by then the games in between have ended and decided it either way.
            stop = k + H if k + H < len(ws) else None
            alt_sc, alt = self._best_path(ws, fmt, force, start=(k, snaps[k]) if k in snaps else None, stop=stop)
            ref = sc if stop is None else max(v[0] for v in snaps[stop].values())
            if ref - alt_sc < self.MARGIN:
                alt_states = self._replay(alt, fmt)
                n = len(alt_states)
                diff = {i for i in range(k + (1 if key[0] == "w" else 0), min(n, len(ws)))
                        if alt_states[i] != states[i]}
                unsure |= diff
                for i in diff:
                    self.last_alt.setdefault(i, alt_states[i])
                    self.last_alt_nears.setdefault(i, set()).add(alt_states[i].near)
                if key[0] == "w":
                    unsure.add(("w", k))
        self._tg_off = set()
        self._resolve_key, self._resolve_val = memo, (ws, best, states, unsure)
        self._resolve_alt = self.last_alt
        self._resolve_alt_nears = self.last_alt_nears
        return ws, best, states, unsure

    ENDINGS = {"walkoff": "Fast walk-off (8x) + final score", "card": "Final score + fade out", "cut": "Just cut"}
    WALKOFF_S, WALKOFF_X, CARD_S = 30.0, 8.0, 4.0     # real seconds of walk-off, its speed-up, final-card length
    GROW_X, GROW_AT, GROW_S = 2.4, 0.3, 1.0           # final box: grows to 2.4x, starting 0.3 s in, over 1 s

    def final(self, before=None):
        """The result after the last marked point (before point `before`, e.g. a scoreboard's end): {"state": State to
        draw (done=True), "sets": [...], "over": bool, "unsure": bool, "last": point}. A 10-point match tiebreak shows
        as its point score (e.g. 12-10). None if nothing is marked."""
        ws, best, states, unsure = self.resolve()
        idx = [i for i, w in enumerate(ws) if w in (0, 1, "?", "g") and (before is None or i < before)]
        if not idx:
            return None
        last = idx[-1]
        fmt = self._seg_plan()[0][last]
        st, w = states[last], best[last][1]
        if w not in (0, 1) or st.done:
            return None
        nxt = self._step(st, w, fmt)
        sets = [tuple(x) for x in nxt.sets]
        if st.tb and st.games == (0, 0) and len(nxt.sets) > len(st.sets):     # a match tiebreak decided the match
            p = list(st.points); p[w] += 1
            sets[-1] = tuple(p)
        elif not nxt.done and nxt.tb and nxt.games == (0, 0):                  # a tiebreak under way: its points
            sets = sets + [tuple(nxt.points)]
        elif not nxt.done and (tuple(nxt.games) != (0, 0) or not sets):       # unfinished: show games so far
            sets = sets + [tuple(nxt.games)]       # (not an empty 0-0 set just begun: 3276 line-up 3 ended at 6-2)
        return {"state": State(sets=tuple(sets), server=nxt.server, near=nxt.near, done=True), "sets": sets,
                "names": self.names_at(last), "history": self.history_at(last), "over": nxt.done, "last": last, "unsure": last in unsure or any(i in unsure for i in range(last + 1))}

    def scores(self):
        """state before each point + flags. Near-baseline player right of centre = deuce point (see serve_side).
        "new_game" = the first point of a game (or tiebreak), "suggested" = the winner is the app's guess,
        "unsure" = the score depends on a "don't know" point the later marks haven't decided yet,
        "inferred" = for a "?" point, the winner the rest of the match points to (None while undecided)."""
        self._drop_stale()
        fmts, seg_starts = self._seg_plan()
        ws, best, states, unsure = self.resolve()
        self.last_states, self.last_unsure = states, unsure       # for the live scoreboard in the app
        out = []
        for i, w in enumerate(ws):
            st = states[i]
            fmt = fmts[i]
            sug = w == "g" or self.effective_winner(i)[1]
            entry = {"i": i, "label": "" if st.done else st.label(fmt).split("] ", 1)[-1].rsplit(" srv", 1)[0],
                     "sets": [list(x) for x in st.sets], "server": st.server,
                     "winner": best[i][1] if w == "g" else w, "flag": "",
                     "suggested": sug, "new_game": (not st.done and st.points == (0, 0)),
                     "near": st.near, "server_end": st.server_end(),
                     "games": list(st.games), "points": list(st.points), "tb": st.tb, "done": st.done,
                     "unsure": i in unsure,
                     # who is at which end is certain when every rival score agrees (e.g. AD-out or AD-in at 1-1)
                     "near_sure": i not in unsure or (st.near is not None and
                                                      getattr(self, "last_alt_nears", {}).get(i, set()) <= {st.near}),
                     "inferred": (None if ("w", i) in unsure else best[i][1]) if w == "?" else None,
                     "missing_before": len(best[i][0]) if i < len(best) else 0,
                     "missing_teams": list(best[i][0]) if i < len(best) else [],      # who the assumed points count for
                     "missing_winner": (self.data.get("missing_winners") or {}).get(str(i)),
                     "alt": _state_dict(self.last_alt[i]) if i in getattr(self, "last_alt", {}) else None,
                     "game_start_mark": i in set(self.data.get("game_starts") or []),
                     "seg_start": i in seg_starts}
            if w == "x":
                entry["label"] = "(not a point)"
                out.append(entry)
                continue
            seen = self.sides[i]
            if entry["missing_before"]:
                mwin = entry["missing_winner"]
                entry["flag"] = (f"{entry['missing_before']} point{'s' if entry['missing_before'] > 1 else ''} "
                                 f"missing from the video just before this one (assumed, to make the score fit)" +
                                 (f"; you said team {mwin + 1} won it" if mwin in (0, 1) else
                                  "; Shift+1 / Shift+2 if you know who won it"))
            elif not entry["unsure"]:
                if seen and not st.done and not (st.tb == 0 and not fmt.ad and st.points == (3, 3)) and seen != st.side():
                    entry["flag"] = f"camera sees a {seen}-side serve; score says {st.side()}"
                pe = self.pose_ends[i] if i < len(self.pose_ends) else None
                if pe and not st.done and pe != st.server_end():
                    where = {"near": "near end (closest to the camera)", "far": "far end"}
                    if i == 0:
                        msg = (f"the first serve is from the {where[pe]}, but the set-up has team {st.server + 1} "
                               f"serving from the {st.server_end()} end. Open Match setup → Players, check that each name is on "
                               f"the right player, then click the ball beside whoever serves first")
                    else:
                        msg = f"camera sees the server at the {where[pe]}; the score has them at the {st.server_end()} end"
                    entry["flag"] = ((entry["flag"] + "; ") if entry["flag"] else "") + msg
            out.append(entry)
        # serving-team check from the video (server_id.py, the user 2026-12-02): the pair at the server's end can't
        # change inside a game, and two games in a row can't be served by the same pair. Caught 43 of 46 simulated
        # merged games on 3207/3268/3272, about one false alarm per match, so it only flags (never changes the score).
        try:
            import server_id
            for i, msg in server_id.game_checks(self, out).items():
                e = out[i]
                if e.get("winner") != "x":
                    e["flag"] = ((e["flag"] + "; ") if e["flag"] else "") + msg
        except Exception:
            pass
        # the same server from the same side twice in a row inside a game (the user 2026-12-09, 3276 points 118/119:
        # the first was a let, a ball rolled onto the court): sides alternate every point, so a point is missing
        # between them, or the first one doesn't count (a let or a fault: X). Advantage scoring only; with no-ad (not
        # in the app yet) the deciding point at 40-40 may be on either side and must be skipped.
        # the typed score and the marks disagree (no points invented to force it), and N marks the score can't honour
        for i, msg in (getattr(self, "target_notes", None) or {}).items():
            if i < len(out):
                out[i]["flag"] = ((out[i]["flag"] + "; ") if out[i]["flag"] else "") + msg
        try:
            for g in self.data.get("game_starts") or []:
                g = int(g)
                if g < len(out) and out[g].get("winner") != "x" and g < len(states) and \
                        tuple(states[g].points) != (0, 0) and not states[g].tb:
                    out[g]["flag"] = ((out[g]["flag"] + "; ") if out[g]["flag"] else "") + (
                        "you marked a new game here (N), but the points before don't finish the game: a mark just "
                        "before is off, or a point was missed before this one")
        except Exception:  # noqa: BLE001
            pass
        try:
            for i, msg in self.same_side_check(out).items():
                out[i]["flag"] = ((out[i]["flag"] + "; ") if out[i]["flag"] else "") + msg
        except Exception:
            pass
        try:
            for i, msg in self.remembered_check(out).items():
                out[i]["flag"] = ((out[i]["flag"] + "; ") if out[i]["flag"] else "") + msg
        except Exception:
            pass
        # notes the user has looked at and cleared (K, the user 2026-12-04): hidden while the note reads exactly the
        # same; if the app's note changes (something new), it shows again
        for k, txt in (self.data.get("cleared") or {}).items():
            i = int(k)
            if i < len(out) and out[i].get("flag") and out[i]["flag"] == txt:
                out[i]["flag"] = ""
                out[i]["cleared"] = txt
        for i in self.no_missing_at():
            if i < len(out) and not out[i].get("flag") and not out[i].get("cleared"):
                out[i]["cleared"] = "nothing missing here"
        return out

    def toggle_cleared(self, i, flag):
        """K: clear point i's Check note (flag = the note as shown), or bring a cleared one back (flag = "").
        Returns True when it is now cleared."""
        cl = dict(self.data.get("cleared") or {})
        if flag:
            cl[str(i)] = flag
            on = True
        else:
            cl.pop(str(i), None)
            on = False
        self.data["cleared"] = cl
        self.save()
        return on

    @staticmethod
    def parse_sets(text):
        """"7-5, 6-2" / "7-5 6-2" / "75 62" / "7-6 (5), 3-6, 1-0 (9)" -> [[7, 5], [6, 2]] (Team 1's games first), or None if
        it can't be read."""
        import re as _re
        # tiebreak points in brackets are left out (the user 2026-12-11): "7-6 (5)", "7-6(7-5)", "1-0 (9)" -> 7-6, 1-0.
        # A match tiebreak can be typed as 1-0 (as for USTA) or as its points (10-8, [10-8]): both match the marks.
        text = _re.sub(r"\([^)]*\)", " ", text or "")
        parts = _re.findall(r"(\d{1,2})\s*[-–:/]\s*(\d{1,2})|\b(\d)(\d)\b", text)
        sets = [[int(a or c), int(b or d)] for a, b, c, d in parts]
        return sets or None

    @staticmethod
    def remembered_oriented(mem, app):
        """The remembered sets in Team 1-first order: typed either way round, the order whose set winners (then exact
        scores) agree more with the app's is used (most people type their own games first)."""
        def fit(ms):
            return (sum((a[0] > a[1]) == (b[0] > b[1]) for a, b in zip(ms, app)), sum(list(a) == list(b) for a, b in zip(ms, app)))
        flip = [[b, a] for a, b in mem]
        return flip if fit(flip) > fit(mem) else [list(x) for x in mem]

    def app_sets(self):
        """[(scoreboard k, its set j, [a, b])] in playing order: every set of the match, across partner changes
        (the user 2026-12-04, "Sunday mixed"); each set's games with ITS scoreboard's Team 1 first."""
        if len(self.segments()) <= 1:
            fin = self.final()
            return [(0, j, list(x)) for j, x in enumerate(fin["sets"])] if fin and fin.get("sets") else []
        return [(k, j, list(x)) for k, (_n, sets) in enumerate(self.seg_results()) for j, x in enumerate(sets or [])]

    def remembered_fit(self, mem, app):
        """The remembered sets turned to the app's Team 1-first order. One way round for the whole match normally;
        with partner changes each set on its own (the user's own games first can be Team 1 in one pairing and Team 2
        in the next): flipped when that agrees with the app's set (exactly, else on who won it)."""
        if len(self.segments()) <= 1:
            return self.remembered_oriented(mem, app)
        out = []
        for j, (a, b) in enumerate(mem):
            x = app[j] if j < len(app) else None
            if x and ([b, a] == list(x) or ([a, b] != list(x) and (b > a) == (x[0] > x[1]) and (a > b) != (x[0] > x[1]))):
                out.append([b, a])
            else:
                out.append([a, b])
        return out

    def remembered_check(self, sc):
        """The user's remembered final score (Match setup, optional) against the app's: on the first set that differs,
        flag its longest games (two short games read as one deuce game is the usual way games go missing) or, with
        too many games, its shortest. {i: text}."""
        mem = self.data.get("remembered")
        al = self.app_sets() if mem else []
        if not mem or not al:
            return {}
        app = [x[2] for x in al]
        mem = self.remembered_fit(mem, app)
        k = next((j for j in range(min(len(mem), len(app))) if not _same_set(app[j], mem[j])), None)
        if k is None:
            return {}
        K, J = al[k][0], al[k][1]          # which scoreboard (partner change) and which of its sets
        games, key = [], None
        for e in sc:
            if e.get("done") or e.get("winner") == "x" or "games" not in e or len(e["sets"]) != J:
                continue
            if K and self.seg_of(e["i"])[0] != K or not K and len(self.segments()) > 1 and self.seg_of(e["i"])[0]:
                continue
            g = (tuple(e["games"]), e.get("tb"))
            if g != key:
                games.append([]); key = g
            games[-1].append(e["i"])
        if not games:
            return {}
        a, m_ = app[k], mem[k]
        more = sum(m_) > sum(a)               # the user remembers more games than the app counted
        pick = sorted(games, key=lambda g: -len(g) if more else len(g))[:2]
        why = ("this long game may really be two games" if more else
               "this short game may not be a game of its own (or a point here belongs elsewhere)")
        if sc[pick[0][0]].get("tb"):          # a tiebreak remembered with other points: points, not games, differ
            why = "a point in this tiebreak may be missing, or one too many, or a mark in it is off"
        txt = (f"you remember set {k + 1} as {m_[0]}-{m_[1]}, the score has {a[0]}-{a[1]}: {why} "
               f"({len(pick[0])} points)")
        return {g[0]: txt.replace(f"({len(pick[0])} points)", f"({len(g)} points)") for g in pick}

    def state_list(self):
        """state BEFORE each point for rendering ("skip" for 'not a point', None after the first unmarked point).
        "Don't know" points use the winner the rest of the match points to."""
        ws, best, states, _ = self.resolve()
        res = []
        for i in range(len(self.points)):
            if i >= len(ws) or ws[i] is None:
                res.append(None) if i >= len(ws) else res.append(states[i])
                continue
            res.append(("skip" if not self.is_keep_clip(i) else states[i]) if ws[i] == "x" else states[i])
        return res

    WATERMARKS = {"off": "Off", "top_right": "Top right", "bottom_right": "Bottom right"}

    # Final video speed (the user 2026-12-21): pro tour videos feel a touch sped up. The whole scored video plays
    # faster, sound kept at its pitch; the labels carry the joke, "Shortens video by" is plain fact.
    SPEEDS = ((1.0, "As it happened"), (1.05, "Nobody will notice"), (1.1, "Make us look faster than we are"),
              (1.15, "How we remember it"))

    def video_speed(self):
        try:
            v = float(self.data.get("video_speed") or 1.0)
        except (TypeError, ValueError):
            v = 1.0
        return min(self.SPEEDS, key=lambda x: abs(x[0] - v))[0]

    def rumble(self):
        """Reduce rumble in the finished video (a new match starts with the choice in Settings, ReviewWindow)."""
        return self.data.get("rumble") is True

    def _watched_at(self):
        """Moments of the clips watched in Preview cuts. A match from before 2026-12-30 only had the last clip's number."""
        at = self.data.get("watched_at")
        if at is None:
            at = [round((s + e) / 2, 1) for s, e in self.points[:int(self.data.get("watched", -1)) + 1]]
        return [float(t) for t in at]

    def watched_to(self):
        """The last clip up to which every clip of the video has been watched (-1: none). Playing only the last one used to
        read as all watched (2026-12-29); moments, not numbers, so trimmed, added and removed points can't shift it."""
        return watched_to(self.points, self.kept_points(), self._watched_at())

    def note_watched(self, i):
        """Clip i was watched. True when that is news."""
        s, e = self.points[i]
        at = self._watched_at()
        if any(s <= t <= e for t in at):
            return False
        self.data["watched_at"] = sorted(at + [round((s + e) / 2, 2)])
        self.data["watched"] = self.watched_to()             # for an older Bweh
        return True

    def _rumble_clip(self, rumble, stitched, i, st):
        """The first seconds of point i: (i, start, as recorded, with less rumble, dB the low noise went down)."""
        s, e = self.points[i]
        d, a = min(e - s, 8.0), max(0.0, s - rumble.SIDE)
        x = rumble.load(stitched, a, d + s - a + rumble.SIDE)
        p, q = int((s - a) * rumble.SR), int((s - a + d) * rumble.SR)
        was, now = x[:, p:q], rumble.clean(x, st)[:, p:q]
        return i, s, was, now, rumble.lower(was, now)

    def _most_rumble(self, rumble, stitched, kept, st):
        """_rumble_clip of the point where the most goes down. study()'s order is only a first guess (its first point can hold
        next to nothing to turn down, and Listen said "no rumble" for a match with a helicopter, 2026-12-30): the likely ones are tried."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(6) as ex:
            return max(ex.map(lambda j: self._rumble_clip(rumble, stitched, kept[j], st), st["loud"][:16]), key=lambda r: r[4])

    def preview_rumble(self):
        """The kept point with the most rumble, as recorded and then with less of it, in one short video. Returns (path,
        point index, dB the low noise went down, 0 = only the lamps' hum went); path None when there is next to nothing to turn down."""
        import tempfile
        import wave
        import numpy as np
        import rumble
        stitched = ROOT / "work" / self.mid / f"match_{self.mid}.mp4"
        kept = self.kept_points()
        if not kept:
            raise RuntimeError("no clip is in the video")
        st = rumble.study(stitched, [self.points[i] for i in kept])
        if not st:
            raise RuntimeError("this recording has no sound")
        found = self._most_rumble(rumble, stitched, kept, st)
        if found[4] < 1.5 and st["tones"]:                    # only the lamps' hum: clearest where it is quiet
            found = self._rumble_clip(rumble, stitched, kept[st["loud"][-1]], st)
        i, s, was, now, db = found
        if db < 1.5 and not st["tones"]:
            return None, i, db
        out = self.out / "replays"
        out.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="bweh_rumble_") as tmp:
            wav, inp, fc = Path(tmp) / "s.wav", [], ""
            with wave.open(str(wav), "wb") as f:
                f.setnchannels(2)
                f.setsampwidth(2)
                f.setframerate(rumble.SR)
                f.writeframes((np.clip(np.concatenate([was, now], 1).T, -1, 1) * 32767).astype("<i2").tobytes())
            n = was.shape[1] / rumble.SR
            for k, t in enumerate(("AS RECORDED", "LESS RUMBLE")):
                self.text_png(t, 0.9).save(Path(tmp) / f"{k}.png")
                inp += ["-ss", f"{s:.3f}", "-t", f"{n:.3f}", "-i", str(stitched), "-i", str(Path(tmp) / f"{k}.png")]
                fc += (f"[{2 * k}:v]scale=1280:-2,fps=30,setpts=PTS-STARTPTS[v{k}];[v{k}][{2 * k + 1}:v]overlay=(W-w)/2:30,"
                       f"tpad=stop_mode=clone:stop_duration=1,trim=duration={n:.3f},setpts=PTS-STARTPTS[o{k}];")
            for old in out.glob("rumble_*.mp4"):
                try:
                    old.unlink()
                except OSError:                              # still playing in another window
                    pass
            f = out / f"rumble_{time.time_ns()}.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inp, "-i", str(wav), "-filter_complex",
                            fc + "[o0][o1]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "4:a", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(f)],
                           check=True, stdin=subprocess.DEVNULL)
        return f, i, db if db >= 1.5 else 0

    def scored_length(self):
        """About how long the scored video runs at 1x, in seconds: the clips that are kept (replays and the ending
        are left out, so the "Shortens video by" figure errs a little low, never high)."""
        try:
            states = self.state_list()
        except Exception:  # noqa: BLE001
            states = [None] * len(self.points)
        return sum(max(0.0, e - s) for (s, e), st in zip(self.points, states) if st != "skip")

    # ---- what sits on the video: the scoreboard, the Bweh mark and text boxes (the user 2026-12-04: drag them where
    # you want them, resize by a corner; text boxes over a moment). Placement is kept as fractions of the frame, so
    # the review window and the render put them on the same pixels whatever the video size.
    BOARD_DEFAULT = {"x": 40 / 1920, "y": 36 / 1080, "s": 1.0}
    MARK_W = 0.15                      # the mark's default width: 15 % of the frame

    def layout(self, name):
        """{"x", "y", "s"} for "board" / "mark": this match's placement, else the default for new matches (Settings
        layout_default), else the built-in spot. x, y = top-left as fractions of the frame; s = size factor."""
        own = (self.data.get("layout") or {}).get(name)
        if own:
            return dict(own)
        try:
            import app as _app
            dflt = (_app.load_settings().get("layout_default") or {}).get(name)
        except Exception:  # noqa: BLE001
            dflt = None
        if dflt:
            return dict(dflt)
        return dict(self.BOARD_DEFAULT) if name == "board" else {}

    def set_layout(self, name, x, y, s, as_default=True):
        """Drag / resize result for "board" / "mark" (fractions of the frame, size factor). Kept with the match and,
        like the other Match setup choices, as the default for new matches."""
        lay = dict(self.data.get("layout") or {})
        lay[name] = {"x": round(float(x), 5), "y": round(float(y), 5), "s": round(float(s), 4)}
        self.data["layout"] = lay
        self.save()
        if as_default:
            try:
                import app as _app
                d = dict(_app.load_settings().get("layout_default") or {})
                d[name] = lay[name]
                _app.save_settings({"layout_default": d})
            except Exception:  # noqa: BLE001
                pass

    def reset_layout(self):
        self.data.pop("layout", None)
        self.save()
        try:
            import app as _app
            _app.save_settings({"layout_default": {}})
        except Exception:  # noqa: BLE001
            pass

    def big_point(self, i, st):
        """"MATCH POINT" / "SET POINT" / "BREAK POINT" for the point played from state st (point i), "" for any other
        point (the tab's row is kept empty, the user 2026-12-11: things moving down is jarring), or None: what
        winning this one point would decide, the biggest first (the user 2026-12-11). Off in Match setup ->
        big_points False. In a tiebreak there is no break point."""
        if st is None or st.done or self.data.get("big_points", True) is False:
            return None
        try:
            fmt = self._seg_plan()[0][i]
        except Exception:  # noqa: BLE001
            return None
        best = None
        for t in (0, 1):
            n = step(st, t, fmt)[0]
            if n.done:
                return "MATCH POINT"
            if len(n.sets) > len(st.sets):
                best = "SET POINT"
            elif best is None and not st.tb and t != st.server and tuple(n.games) != tuple(st.games):
                best = "BREAK POINT"
        return best or ""          # "": no tab, but its row stays, so the lines under the box never jump

    def board_rect(self, vw, vh, bw, bh):
        """(x, y, w, h) in pixels of the scoreboard in a vw x vh frame; bw, bh = its size as drawn for 1080p."""
        L = self.layout("board")
        k = vh / 1080 * float(L.get("s", 1.0))
        w, h = max(1, round(bw * k)), max(1, round(bh * k))
        return round(float(L["x"]) * vw), round(float(L["y"]) * vh), w, h

    def mark_rect(self, vw, vh, iw, ih):
        """(x, y, w, h) in pixels of the Bweh mark (image iw x ih) in a vw x vh frame, or None when it's off."""
        where = self.data.get("watermark", "off")
        if where not in ("top_right", "bottom_right"):
            return None
        L = self.layout("mark")
        w = max(40, round(vw * self.MARK_W * float(L.get("s", 1.0))))
        h = max(1, round(w * ih / max(1, iw)))
        if L.get("x") is not None:
            return round(float(L["x"]) * vw), round(float(L["y"]) * vh), w, h
        x = vw - w - round(vw * 0.021)
        y = round(36 * vh / 1080) if where == "top_right" else vh - h - round(vh * 0.03)
        return x, y, w, h

    # text boxes: data["texts"] = [{"point", "at" (raw second), "dur" (seconds of the video), "text", "x", "y", "s"}] + its look (text_style)
    TEXT_PX = 46                       # letter height at 1080p, size factor 1

    def texts(self):
        return [dict(t) for t in (self.data.get("texts") or [])]

    def set_texts(self, texts):
        self.data["texts"] = [dict(t) for t in texts]
        self.save()

    def kept_points(self):
        """The points that are in the video (not marked 'not a point', or kept clips), in order."""
        return [i for i in range(len(self.points)) if self.in_video(i)]

    def text_pieces(self, tx, kept=None):
        """[(point, raw start, raw end)]: where text box tx shows. It starts at tx["at"] in its point and runs on for
        tx["dur"] seconds of the video, across the next kept clips (gaps between clips aren't in the video)."""
        kept = self.kept_points() if kept is None else kept
        if not kept:
            return []
        k = int(tx.get("point", 0))
        idx = next((n for n, j in enumerate(kept) if j >= k), None)
        if idx is None:
            return []
        at = float(tx.get("at", 0.0))
        left = max(0.1, float(tx.get("dur", 3.0)))
        out, first = [], kept[idx] == k
        while left > 1e-6 and idx < len(kept):
            j = kept[idx]
            s, e = self.points[j]
            a = min(max(at, s), e) if first else s
            b = min(e, a + left)
            if b > a:
                out.append((j, a, b))
                left -= b - a
            idx += 1
            first = False
        return out

    # the looks of a text box: name -> (file in src/fonts, size so that all look about as big). Kept in the text as "font",
    # "col" (the words) and "bg" (the box, or "none": an outline instead); not there = as text boxes always were
    TEXT_FONTS = {"clean": ("DejaVuSans-Bold.ttf", 1.0), "meme": ("Anton-Regular.ttf", 1.2), "marker": ("PermanentMarker-Regular.ttf", 1.15),
                  "comic": ("Bangers-Regular.ttf", 1.3), "board": ("VT323-Regular.ttf", 1.5)}
    TEXT_BG = "#141a24"

    @staticmethod
    def text_style(tx):
        """The look of text box tx, only what differs from the plain one."""
        return {k: tx[k] for k in ("font", "col", "bg") if tx.get(k)}

    @staticmethod
    def text_png(text, scale=1.0, style=None):
        """The text box as a PIL RGBA image (white bold words on a dark rounded box, or as style says), drawn for 1080p x scale.
        Used for the review window and the render alike, so both look the same."""
        from PIL import Image, ImageColor, ImageDraw, ImageFont
        from scoreboard_overlay import FONT_B, font_runs, wrap_text
        style = style or {}

        def rgb(c, other):
            try:
                return ImageColor.getrgb(str(c or other))[:3]
            except ValueError:
                return ImageColor.getrgb(other)
        name, big = Match.TEXT_FONTS.get(style.get("font"), Match.TEXT_FONTS["clean"])
        name = FONT_B if name == Path(FONT_B).name else str(Path(FONT_B).with_name(name))
        col, bare = rgb(style.get("col"), "#ffffff"), style.get("bg") == "none"
        px = max(8, round(46 * scale * big))
        try:
            f = ImageFont.truetype(name, px)
        except OSError:                                        # the font file is gone: the plain one
            name = FONT_B
            f = ImageFont.truetype(name, px)
        edge = max(1, round(px / 12)) if bare else 0
        edge_col = (0, 0, 0, 255) if 0.3 * col[0] + 0.59 * col[1] + 0.11 * col[2] > 90 else (255, 255, 255, 255)
        d0 = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
        lines = [w for ln in str(text or "").split("\n") for w in wrap_text(ln, f, 1700 * scale)] or [""]
        runs, boxes = [], []
        for ln in lines:                                       # [(piece, its font, x)]: emoji and other scripts too
            x, rs, b = 0, [], None
            for t, g in font_runs(ln or " ", f, px, name):
                q = d0.textbbox((x, f.getmetrics()[0]), t, font=g, anchor="ls")
                b = q if b is None else (min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3]))
                rs.append((t, g, x))
                x += g.getlength(t)
            runs.append(rs)
            boxes.append(tuple(round(v) for v in b))
        lh = max(b[3] - b[1] for b in boxes) if boxes else 10
        gap = round(lh * 0.35)
        pad = round(lh * 0.45)
        tw = max(b[2] - b[0] for b in boxes)
        W, H = tw + 2 * pad, len(lines) * lh + (len(lines) - 1) * gap + 2 * pad
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if not bare:
            bg = rgb(style.get("bg"), Match.TEXT_BG)
            d.rounded_rectangle((0, 0, W - 1, H - 1), radius=round(pad * 0.8), fill=(*bg, 190 if bg == (20, 26, 36) else 235))
        y = pad
        for rs, b in zip(runs, boxes):
            for t, g, x in rs:
                d.text((pad + (tw - (b[2] - b[0])) // 2 - b[0] + x, y - b[1] + f.getmetrics()[0]), t, font=g,
                       fill=(*col, 255), anchor="ls", embedded_color=g is not f,
                       **({"stroke_width": edge, "stroke_fill": edge_col} if edge and ord(t[0]) < 0x1F000 else {}))
            y += lh + gap
        return im

    def _watermark_png(self, vw, vh, tmp_dir):
        """The Bweh mark (src/brand/watermark.png) sized and placed for this video (mark_rect: top right level with the
        scoreboard, bottom right, or where it was dragged), and its overlay position, or None when off."""
        src = SRC / "brand" / "watermark.png"
        if not src.exists():
            return None
        from PIL import Image
        im = Image.open(src).convert("RGBA")
        r = self.mark_rect(vw, vh, im.width, im.height)
        if r is None:
            return None
        x, y, w, h = r
        tmp_dir.mkdir(exist_ok=True)
        out = tmp_dir / "watermark.png"
        im.resize((w, h), Image.LANCZOS).save(out)
        return out, f"{x}:{y}"

    @property
    def pic_dir(self):
        return self.out / "pictures"

    def _picture_overlays(self, n, tx, kept, vw, vh, tmp):
        """[(point, (file, x, y, raw start, raw end))] of a meme, GIF or picture over the video. A moving one becomes a small
        film per clip it shows in, going on where it was in the clip before."""
        import pics
        spots = self.text_pieces(tx, kept)
        if not spots:
            return []
        try:
            fr = pics.frames(pics.ensure(self.pic_dir, tx), tx.get("cap"))
        except Exception as ex:  # noqa: BLE001
            raise PictureMissing(f"the picture “{tx.get('name') or 'without a name'}” at point {spots[0][0] + 1} can't be used: {ex}. "
                                 "Check the internet connection and try again, or delete the picture.") from ex
        size = pics.size_in(tx, fr[0][0], vw, vh)
        x, y = round(float(tx.get("x", 0.3)) * vw), round(float(tx.get("y", 0.1)) * vh)
        out, gone = [], 0.0
        still = tmp / f"pic_{n:03d}.png"
        if len(fr) < 2:
            from PIL import Image
            fr[0][0].resize(size, Image.LANCZOS).save(still)
        for q, (j, a, b) in enumerate(spots):
            f = still if len(fr) < 2 else pics.movie(fr, size, gone, b - a, tmp / f"pic_{n:03d}_{q:02d}.mov")
            out.append((j, (f, x, y, a, b)))
            gone += b - a
        return out

    NOT_IN_VIDEO = {"watched", "watched_at", "mark_times", "layout", "scoring_view", "remembered", "auto_segments_made", "title_auto"}

    def render_of(self):
        """What a finished video is made from: the point list and everything of the score that shows in it."""
        return {"points": [[round(a, 2), round(b, 2)] for a, b in self.points],
                "data": json.loads(json.dumps({k: v for k, v in self.data.items()
                                               if k in self.OWN and k not in self.NOT_IN_VIDEO})) | {"rumble": self.rumble()}}

    def render(self):
        try:
            stitched = ROOT / "work" / self.mid / f"match_{self.mid}.mp4"
            if not stitched.exists():   # e.g. Free up space removed it
                self.render_status = (f"render failed: this match's full recording isn't there any more. Get it "
                                      f"back first: Library → More ▾ → Get the full recording back.")
                return
            made_of = self.render_of()       # as it is now: anything changed from here on is not in this video
            # the score box is drawn for 1080p; scale it (and its margin) to the source height (720p .. 4K inputs)
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                "-of", "csv=p=0", str(stitched)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            try:
                vw, vh = (int(x) for x in r.stdout.strip().splitlines()[0].split(",")[:2])
            except Exception:  # noqa: BLE001
                vw, vh = 1920, 1080
            k = vh / 1080
            cap = gpu.fps_cap(stitched)                # a 120 fps recording makes a 60 fps video
            tmp = self.out / "segments_scored"; tmp.mkdir(exist_ok=True)
            two = ["-ac", "2"] if channels(stitched) not in (0, 2) else []     # replays and the ending are stereo: a mono recording's
            # sound ran far out of step with them at 1.05x and faster (2026-12-29)
            made = {f.name for f in tmp.glob("clip_*.mp4")}      # clips of the last render: used again if nothing about
            for f in tmp.glob("*"):                              # them changed (the user 2026-12-27: another speed took
                if f.name not in made:                           # the full 12 minutes again)
                    f.unlink()
            wm = self._watermark_png(vw, vh, tmp_dir=tmp)
            states = self.state_list()
            lst, clips = [], []
            if not (ROOT / "work" / self.mid / "straighten.json").exists():
                try:
                    import straighten
                    self.render_status = "rendering: measuring the camera tilt"
                    straighten.measure(self.mid, log=lambda m: None)
                except Exception:  # noqa: BLE001  (never stop a render over this)
                    pass
            from PIL import Image
            # text boxes (the user 2026-12-04): each drawn once, shown over the stretch of each clip it covers
            text_ovs = {}
            kept = [j for j, st_ in enumerate(states) if st_ != "skip"]
            for n, tx in enumerate(self.texts()):
                if tx.get("pic"):                      # a meme, GIF or picture (pics.py)
                    self.render_status = "rendering: getting the memes and GIFs ready"
                    for j, ov in self._picture_overlays(n, tx, kept, vw, vh, tmp):
                        text_ovs.setdefault(j, []).append(ov)
                    continue
                if not str(tx.get("text", "")).strip():
                    continue
                im = self.text_png(tx["text"], vh / 1080 * float(tx.get("s", 1.0)), self.text_style(tx))
                tpng = tmp / f"text_{n:03d}.png"
                im.save(tpng)
                for j, ta, tb in self.text_pieces(tx, kept):
                    text_ovs.setdefault(j, []).append((tpng, round(float(tx.get("x", 0.3)) * vw),
                                                       round(float(tx.get("y", 0.75)) * vh), ta, tb))
            seg_from = {int(x["from"]) for x in self.segments()[1:]}
            for i, ((s, e), st) in enumerate(zip(self.points, states)):
                if i in seg_from and self.data.get("ending", "walkoff") != "cut":
                    # the user 2026-12-06: each line-up's final score grows to the middle as the next one starts
                    # (no sped-up walk-off: that is for the end of the video)
                    sf = self.final(before=i)
                    if sf and self.seg_of(sf["last"])[0] == self.seg_of(i)[0] - 1:
                        self.render_status = f"rendering the score before point {i + 1}"
                        seg_card = self._render_ending('card', sf, self.points[sf['last']][1], stitched, tmp, k, f'_{i:04d}')
                        lst.append(concat_line(seg_card))
                if st == "skip":
                    continue
                args = ["-ss", f"{s:.3f}", "-i", str(stitched)]
                import straighten
                vf = straighten.vf(self.mid, s)    # tilted camera stretch: rotated + zoomed (straighten.py)
                ovs = []                           # (png, x, y, enable): drawn over the picture in this order
                if st is not None and self.data.get("board_style") != "none":     # Scoreboard: None = no box
                    png = tmp / f"box_{i:04d}.png"
                    box = draw(st, self.serve_names(i, self.names_at(i)), history=self.history_at(i),
                               style=self.data.get("board_style"), tag=self.big_point(i, st))
                    bx, by, bw, bh = self.board_rect(vw, vh, box.width, box.height)
                    if (bw, bh) != (box.width, box.height):
                        box = box.resize((bw, bh), Image.LANCZOS)
                    box.save(png)
                    ovs.append((png, bx, by, None))
                if wm:
                    ovs.append((wm[0], *wm[1].split(":"), None))
                for tpng, tx_, ty_, ta, tb in text_ovs.get(i, []):
                    ovs.append((tpng, tx_, ty_, f"between(t,{ta - s:.3f},{tb - s:.3f})"))
                if ovs:
                    chain = f"[0:v]{vf}[v0]" if vf else "[0:v]null[v0]"
                    for n, (png, ox, oy, en) in enumerate(ovs):
                        args += ["-i", str(png)]
                        src = f"[{n + 1}:v]"
                        if str(png).endswith(".mov"):        # a moving picture starts when it comes up, not with the clip
                            chain += f";{src}setpts=PTS-STARTPTS+{en[len('between(t,'):].split(',')[0]}/TB[m{n}]"
                            src = f"[m{n}]"
                        chain += (f";[v{n}]{src}overlay={ox}:{oy}" + (f":enable='{en}'" if en else "") +
                                  f"[v{n + 1}]")
                    args += ["-filter_complex", chain, "-map", f"[v{len(ovs)}]", "-map", "0:a:0"]
                else:
                    args += ["-map", "0:v:0", "-map", "0:a:0", *(["-vf", vf] if vf else [])]
                args += ["-t", f"{e - s:.3f}", *cap, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", *two]
                seg = tmp / f"clip_{clip_key(args)}.mp4"
                clips.append((i, seg, args))
                lst.append(concat_line(seg))
                for rk, rp in enumerate(self.data.get("replays", [])):
                    if rp.get("point") == i:            # slo-mo replay right after its point
                        self.render_status = f"rendering replay after point {i + 1}"
                        rseg = tmp / f"seg_{i:04d}_r{rk:02d}.mp4"
                        render_replay(rp, stitched, rseg, straighten.level(self.mid, float(rp["t0"])))
                        lst.append(concat_line(rseg))
            want = {seg.name for _, seg, _ in clips}
            for n in made - want:                     # first, so two sets of clips never fill the disk
                (tmp / n).unlink(missing_ok=True)
            whole = whole_clips([(seg, float(args[args.index("-t") + 1])) for _, seg, args in clips if seg.exists()])
            for i, seg, args in clips:
                if seg in whole:
                    continue
                self.render_status = f"rendering point {i + 1}/{len(self.points)}"
                part = seg.with_suffix(".part.mp4")   # a render cut short never leaves half a clip under a good name
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *gpu.hw(), *args, str(part)],
                               check=True, stdin=subprocess.DEVNULL)
                part.replace(seg)
            ending = self.data.get("ending", "walkoff")
            fin = self.final()
            last = max((i for i, w in enumerate(self._marks()) if w in (0, 1, "?", "g")), default=None)
            if ending in ("walkoff", "card") and fin and last is not None:
                self.render_status = "rendering the ending"
                lst.append(concat_line(self._render_ending(ending, fin, self.points[last][1], stitched, tmp, k)))
            (tmp / "concat.txt").write_text("".join(lst), encoding="utf-8")
            local = self.out / f"{self.mid}_scored.mp4"
            out = tmp / "final.mp4"                  # swapped in when it's whole
            speed = self.video_speed()
            quiet, note = None, ""
            if self.rumble():
                self.render_status = "rendering: listening to the background noise"
                try:
                    import rumble
                    quiet = rumble.study(stitched, [self.points[j] for j in kept])
                except Exception as ex:  # noqa: BLE001  (a video with its rumble beats no video)
                    print(f"rumble not measured: {ex!r}", flush=True)
                    note = "The rumble could not be reduced; the sound is as recorded."
                    made_of["data"]["rumble"] = False       # so the match still offers to make it again
            joined = tmp / "joined.mp4" if speed != 1.0 or quiet else out
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                            str(tmp / "concat.txt"), "-c", "copy", "-movflags", "+faststart", str(joined)], check=True,
                           stdin=subprocess.DEVNULL)
            lens, whole_s = clip_seconds(concat_paths(lst)), clip_seconds([joined])[0]
            missing = sum(lens) - whole_s
            if not missing < 2.0:                     # ffmpeg leaves out a clip it can't read, without an error
                raise RuntimeError(f"the joined video is {missing:.0f} s too short; make it again")
            if quiet:                                # same pass as the speed-up, or the picture copied as it is
                def step(share):
                    self.render_status = ("rendering: reducing the rumble" + (f" and speeding up ({speed:g}x)" if speed != 1.0 else "")
                                          + f", {round(share * 100)} %")
                step(0)
                try:
                    rumble.finish(joined, out, list(itertools.accumulate(lens))[:-1], whole_s, quiet, speed, _probe(joined), step)
                    if not abs(clip_seconds([out])[0] - whole_s / speed) < 2.0:
                        raise RuntimeError("the video came out at another length")
                except Exception as ex:  # noqa: BLE001
                    print(f"rumble not reduced: {ex!r}", flush=True)
                    quiet, note = None, "The rumble could not be reduced; the sound is as recorded."
                    made_of["data"]["rumble"] = False
                    if speed == 1.0:
                        joined.replace(out)
                if quiet:
                    joined.unlink(missing_ok=True)
            if speed != 1.0 and not quiet:
                # one pass over the joined video: picture faster (same frame rate, frames dropped evenly), sound
                # faster at the same pitch (atempo), encoded like the point segments
                self.render_status = f"rendering: speeding up the video ({speed:g}x)"
                speed_up(joined, out, speed)
                joined.unlink(missing_ok=True)
            self.render_note, folder, dst = "", self.final_folder(), None
            if folder:
                try:
                    self.render_status = "rendering: moving the video to your folder"
                    dst, self.render_note = place_final(out, folder, self.mid, self.data.get("title"), self.out)
                    drop_named(local)                 # made before the folder was picked: this one replaces it
                    local.unlink(missing_ok=True)
                except OSError as ex:                 # unplugged drive, no rights, full: keep the video here
                    print(f"final video not placed in {folder}: {ex!r}", flush=True)
                    if dst is None:
                        self.render_note = f"Your folder for finished videos couldn't be used ({folder}), so it's in Bweh's folder."
            if dst is None:
                drop_named(local)
                out.replace(local)
                (self.out / "final_video.json").unlink(missing_ok=True)
                named = named_copy(local, self.data.get("title"))
                dst = named or local
            self.render_note = " ".join(x for x in (note, self.render_note) if x)
            try:
                (self.out / "render_of.json").write_text(json.dumps(made_of), encoding="utf-8")
            except OSError as ex:
                print(f"render_of.json not written: {ex!r}", flush=True)
            try:
                import pics                              # what the search downloaded isn't kept (the owner 2026-12-30)
                pics.clear(self.pic_dir, self.texts())
            except OSError as ex:
                print(f"pictures not cleared: {ex!r}", flush=True)
            self.render_status = f"done: {dst}"
        except PictureMissing as ex:
            self.render_status = f"render failed: {ex}"
        except Exception as ex:
            self.render_status = f"render failed: {ex!r}"


class PictureMissing(Exception):
    """A meme or GIF over the video isn't there and couldn't be fetched again: said in plain words, never left out quietly."""


def watched_to(points, kept, at):
    w = -1
    for k in kept:
        s, e = points[k]
        if not any(s <= t <= e for t in at):
            break
        w = k
    return w


def clip_seconds(paths):
    """Lengths of video files (seg_durations), eight at a time. A damaged file: nan."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        return [d[0] for d in ex.map(lambda p: seg_durations([p]), paths)]


def whole_clips(want):
    """want = [(clip, seconds it should last)] -> the clips that are really there whole. A power cut can leave a file with a
    good name and nothing in it, and joining skips it without a word: that point was missing (2026-12-28)."""
    return {p for (p, s), d in zip(want, clip_seconds([p for p, _ in want])) if abs(d - s) < 0.5}


def write_rows(f, cols, rows):
    """points.csv, whole or not at all (safe_write)."""
    b = io.StringIO(newline="")
    w = csv.DictWriter(b, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    write_whole(f, b.getvalue())


def _rows(txt):
    """points.csv's rows; ValueError when the text isn't a whole list of points."""
    rows = list(csv.DictReader(io.StringIO(txt)))
    if "\0" in txt or not txt.startswith("n,start_s,end_s"):
        raise ValueError("points.csv is damaged")
    for r in rows:
        try:
            float(r["start_s"]), float(r["end_s"])
        except (TypeError, KeyError):
            raise ValueError("points.csv is damaged") from None
    return rows


def point_rows(out):
    """The match's points. Cut off or emptied by a power cut, it opened with half its points or none, without a word
    (2026-12-30): ValueError, so the last good copy is offered."""
    txt = (Path(out) / "points.csv").read_text()
    rows = _rows(txt)
    if not rows or not txt.endswith("\n"):         # may be fine (no points found, edited by hand): the history knows
        good = last_good_score(out)
        if good:
            was = json.loads(good[0].read_text(encoding="utf-8"))["files"].get("points.csv")
            if was and len(_rows(was)) > len(rows):
                raise ValueError("points.csv is damaged")
    return rows


def last_good_score(out):
    """The newest entry of the match's history whose marks and points can be read: (file, marked points), else None."""
    for f in sorted((Path(out) / "history").glob("*.json"), reverse=True):
        try:
            files = json.loads(f.read_text(encoding="utf-8"))["files"]
            if files.get("points.csv") is not None:
                _rows(files["points.csv"])
            d = json.loads(files["score.json"])
            return f, len(d.get("winners") or {})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def restore_score(out, f):
    """Put that entry's marks back, with the point list they were made on; what is there now is kept as *_damaged."""
    files = json.loads(Path(f).read_text(encoding="utf-8"))["files"]
    for n in ("score.json", "points.csv"):
        p, txt = Path(out) / n, files.get(n)
        now = p.read_bytes() if p.exists() else None
        if txt is None or (now is not None and now.replace(b"\r\n", b"\n") == txt.encode("utf-8").replace(b"\r\n", b"\n")):
            continue
        if now is not None:                          # a copy, not a move: on a full disk the match opened empty next time
            write_whole(p.with_name(f"{p.stem}_damaged{p.suffix}"), now)
        write_whole(p, txt)


def speed_up(src, out, speed):
    """The whole video `speed` times faster (Final video speed): picture at the same frame rate (frames dropped
    evenly), sound at the same pitch (atempo), encoded like the point segments. The sound is first lined up with its
    timestamps (aresample async): each rendered piece's sound runs a few ms past its picture and the join overlaps
    them, which plays fine at 1x, but atempo would keep every sample and drift ~3 s behind over a 27-min video
    (2026-12-21, full 3277 at 1.15x)."""
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                    "-vf", f"setpts=PTS/{speed:g},fps={_probe(src)}", "-af", f"aresample=async=1000:first_pts=0,atempo={speed:g}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out)],
                   check=True, stdin=subprocess.DEVNULL)


def suggest_title(kind, names, date=""):
    """The match name the app offers: 'Mixed 8.5 Doubles – AB/CD vs EF/GH – Sat Nov 29' (parts left out when unknown)."""
    parts = [str(kind or "Doubles").strip()]
    real = [n for n in (names or ()) if n and not re.fullmatch(r"(?i)team ?\d", str(n).strip())]
    if len(real) == 2:
        parts.append(f"{real[0]} vs {real[1]}")
    if date:
        parts.append(date)
    return " – ".join(p for p in parts if p)


def safe_name(title):
    t = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", str(title or "")).strip(" .")
    return t[:120]


def clip_key(args):
    """A name for one clip of the finished video from everything that decides its picture and sound: the ffmpeg arguments, with
    the pictures laid over it by their contents and the recording by its size and time."""
    h = hashlib.sha1(b"1")
    for a in args:
        a = str(a)
        if a.endswith((".png", ".mov")):
            h.update(Path(a).read_bytes())
        elif a.endswith(".mp4"):
            st = Path(a).stat()
            h.update(f"{a}|{st.st_size}|{st.st_mtime_ns}".encode())
        else:
            h.update(a.encode())
        h.update(b"\0")
    return h.hexdigest()[:20]


def final_file(mid, out=None):
    """Where a match's finished video is: the folder picked in Settings (written down in final_video.json when it was
    made), else output/<id>/<id>_scored.mp4. It may not exist (moved or deleted by the user)."""
    out = Path(out) if out else ROOT / "output" / str(mid)
    try:
        p = json.loads((out / "final_video.json").read_text(encoding="utf-8")).get("path")
        if p:
            return Path(p)
    except (OSError, ValueError, AttributeError):
        pass
    return out / f"{mid}_scored.mp4"


def final_fresh(mid, out):
    """The finished video still shows the points and the score as they are now. Compared with what it was made from
    (2026-12-28: a mark or trim during the render went unnoticed by the file times); videos from before that: by time."""
    out = Path(out)
    try:
        made = final_file(mid, out).stat().st_mtime
        sc, pc = out / "score.json", out / "points.csv"
        try:
            of = json.loads((out / "render_of.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return made >= sc.stat().st_mtime and (not pc.exists() or made >= pc.stat().st_mtime)
        with open(pc) as fh:
            pts = [[round(float(r["start_s"]), 2), round(float(r["end_s"]), 2)] for r in csv.DictReader(fh)]
        now, was = json.loads(sc.read_text(encoding="utf-8")), of["data"]
        return pts == of["points"] and all(was[k] == v if k in was else v in (None, "", [], {}, False)
                                           for k, v in now.items() if k in Match.OWN and k not in Match.NOT_IN_VIDEO)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def place_final(src, folder, mid, title, out):
    """Move the finished video into the folder the user picked, named after the match (the user 2026-12-27: there only,
    no second copy in the app's folder). It takes the place of the one made before, if that file is still as the app
    left it; any other file with that name is left alone and this one gets " (2)". -> (path, note for the user)."""
    folder, out = Path(folder), Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    rec = out / "final_video.json"
    try:
        old = json.loads(rec.read_text(encoding="utf-8"))
        st = Path(old["path"]).stat()
        old = Path(old["path"]) if (st.st_size, round(st.st_mtime)) == (old["size"], old["mtime"]) else None
    except (OSError, ValueError, KeyError, TypeError):
        old = None
    base, note = safe_name(title) or f"{mid}_scored", ""
    part = folder / f"{base} {mid}.mp4.part"         # with the id: two matches of one name can be made at the same time
    try:
        os.replace(src, part)
    except OSError:                                  # another drive: copied under this name, src stays until it's in place
        try:
            shutil.copy2(src, part)
        except OSError:
            part.unlink(missing_ok=True)
            raise
    def free(k=1):
        p = folder / f"{base}.mp4"
        while p.exists():
            k += 1
            p = folder / f"{base} ({k}).mp4"
        return p
    # the old video goes only once the new one is in place (2026-12-28: a virus scanner holding the new file for a
    # moment left neither)
    same = old is not None and old.parent == folder and re.fullmatch(re.escape(base) + r"( \(\d+\))?", old.stem)
    dst = old if same else free()
    try:
        try:
            move_file(part, dst)
        except OSError:
            if old is None or not dst.exists():
                raise
            dst = free()                                   # the old one is open in another program: beside it
            move_file(part, dst)
    except OSError:
        if not Path(src).exists():
            shutil.copy2(part, src)                        # back where it was made, so it's kept there instead
        try:
            part.unlink()
        except OSError:
            pass
        raise
    if old is not None and old != dst and old.exists() and not os.path.samefile(old, dst):
        try:
            old.unlink()
        except OSError:
            note = f"The video made before is open in another program, so it's still there: {old.name}"
    try:
        Path(src).unlink(missing_ok=True)
        st = dst.stat()
        rec.write_text(json.dumps({"path": str(dst), "size": st.st_size, "mtime": round(st.st_mtime)}, indent=1),
                       encoding="utf-8")
    except OSError as ex:                                  # the video is in place: that's what counts
        print(f"final video: where it went could not be written down: {ex!r}", flush=True)
    return dst, note


def drop_named(out):
    """Remove the other names (hard links) of the scored video, before it is re-rendered or re-named."""
    try:
        if out.exists() and out.stat().st_nlink > 1:
            for old in out.parent.glob("*.mp4"):
                if old != out and os.path.samefile(old, out):
                    old.unlink()
    except OSError:
        pass


def named_copy(out, title):
    """The scored video also under the match name (a hard link: no extra disk space), e.g. 'Mixed 8.5 – AB-CD vs EF-GH.mp4'.
    Returns its path, or None (no name / a different drive / any error: the <id>_scored.mp4 file is still there)."""
    n = safe_name(title)
    if not n:
        return None
    dst = out.with_name(n + ".mp4")
    if dst.name.lower() == out.name.lower() or "_points" in dst.name or "_cut" in dst.name:
        return None
    try:
        drop_named(out)
        if dst.exists():
            dst.unlink()
        os.link(out, dst)
        return dst
    except OSError:
        return None


def channels(path):
    """Sound channels of a video (0 = can't tell)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    t = r.stdout.strip().split(",")[0]
    return int(t) if t.isdigit() else 0


def _probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return (r.stdout.strip().splitlines() or ["60000/1001"])[0] or "60000/1001"


def _render_ending_impl(m, ending, fin, t_end, stitched, tmp, k, tag=""):
    """walkoff: the WALKOFF_S seconds after the last point at WALKOFF_X speed (silent); card: CARD_S seconds at normal
    speed with the sound fading. In both the final score box starts in its usual corner, then GROWS to GROW_X times
    its size while gliding to the upper middle of the picture (the user: "the score should be more obvious... one final
    time"), then everything fades to black. The box is drawn at its final size and scaled down at the start, so it
    stays sharp. Encoded like the point segments (same codec, fps and audio) so the concat demuxer can join them."""
    end = m.recording_end(0)
    if end:                                      # the camera stopped right after the last rally: its last seconds again
        t_end = max(0.0, min(t_end, end - (4.0 if ending == "walkoff" else m.CARD_S + 0.3)))
    L = m.GROW_X
    box = draw(fin["state"], tuple(fin.get("names") or m.data["names"]), scale=1.0, out_scale=L * k,
               style=m.data.get("board_style"),
               history=fin.get("history") or ())
    png = tmp / f"box_final{tag}.png"
    box.save(png)
    fr = gpu.out_fps(_probe(stitched))[0]
    out = tmp / f"seg_ending_{ending}{tag}.mp4"
    lay = m.layout("board")                          # starts where the scoreboard sat (dragged or not)
    x0, y0 = round(float(lay["x"]) * 1920 * k), round(float(lay["y"]) * 1080 * k)
    s0 = float(lay.get("s", 1.0)) / L
    dur = m.WALKOFF_S / m.WALKOFF_X if ending == "walkoff" else m.CARD_S
    g = f"min(max((t-{m.GROW_AT})/{m.GROW_S}\\,0)\\,1)"                # 0 -> 1 while the box grows
    e = f"({g})*({g})*(3-2*({g}))"                                        # eased
    import straighten
    tilt = straighten.vf(m.mid, t_end)               # level like the points before it
    tilt = tilt + "," if tilt else ""
    grow = (f"[1:v]format=rgba,scale=w='iw*({s0:.4f}+{1 - s0:.4f}*{e})':h=-1:eval=frame[b];"
            f"[v0][b]overlay=x='{x0}+((W-w)/2-{x0})*{e}':y='{y0}+(H*0.28-h/2-{y0})*{e}':eval=frame,"
            f"fade=t=out:st={max(0.0, dur - 1.2):.2f}:d=1.2[v]")
    img = ["-loop", "1", "-framerate", fr, "-t", f"{dur:.3f}", "-i", str(png)]
    if ending == "walkoff":
        vf = f"[0:v]{tilt}setpts=PTS/{m.WALKOFF_X},fps={fr}[v0];" + grow
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *gpu.hw(), "-ss", f"{t_end:.3f}",
                "-t", f"{m.WALKOFF_S:.3f}", "-i", str(stitched), *img,
                "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                "-filter_complex", vf, "-map", "[v]", "-map", "2:a", "-t", f"{dur:.3f}"]
    else:
        vf = f"[0:v]{tilt}null[v0];" + grow
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *gpu.hw(), "-ss", f"{t_end:.3f}",
                "-t", f"{dur:.3f}", "-i", str(stitched), *img, "-filter_complex", vf,
                "-af", f"afade=t=out:st={max(0.0, dur - 1.5):.2f}:d=1.5", "-map", "[v]", "-map", "0:a:0",
                "-t", f"{dur:.3f}"]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", fr, "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out)]
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL)
    return out


Match._render_ending = lambda self, *a: _render_ending_impl(self, *a)


M: Match = None


def send_json(h, obj, code=200):
    b = json.dumps(obj).encode()
    h.send_response(code); h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(b))); h.end_headers(); h.wfile.write(b)


def send_file(h, path, ctype, extra=None):
    b = Path(path).read_bytes()
    h.send_response(200); h.send_header("Content-Type", ctype)
    for k, v in (extra or {}).items():
        h.send_header(k, v)
    h.send_header("Content-Length", str(len(b))); h.end_headers(); h.wfile.write(b)


def send_video(h, path, ctype="video/mp4"):
    """HTTP range support so the browser can seek in big mp4 files."""
    size = path.stat().st_size
    rng = h.headers.get("Range")
    start, end = 0, size - 1
    if rng:
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        if m.group(1):
            start = int(m.group(1))
        if m.group(2):
            end = int(m.group(2))
        end = min(end, start + 8 * 1024 * 1024 - 1, size - 1)
        h.send_response(206); h.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    else:
        h.send_response(200)
    h.send_header("Content-Type", ctype); h.send_header("Accept-Ranges", "bytes")
    h.send_header("Content-Length", str(end - start + 1)); h.end_headers()
    with open(path, "rb") as fh:
        fh.seek(start)
        left = end - start + 1
        try:
            while left > 0:
                b = fh.read(min(1 << 20, left))
                if not b:
                    break
                h.wfile.write(b); left -= len(b)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass


def handle_get(h, m, path):
    """Review-page GET routes for match m. path is relative to the page (e.g. "/api/state"). True if handled.
    Used by this file's own server (page at "/") and by app.py (page at "/m/<id>/")."""
    p = path.split("?")[0]
    if p in ("/", ""):
        send_file(h, SRC / "review.html", "text/html; charset=utf-8")
    elif p == "/api/state":
        send_json(h, {"mid": m.mid, "points": [{"i": i, "s": s, "e": e, "off": o, "side": sd}
                                               for i, ((s, e), o, sd) in enumerate(zip(m.points, m.offsets, m.sides))],
                      "data": m.data, "scores": m.scores(), "render": m.render_status, "players": m.players,
                      "video_name": m.video.name, "app": getattr(m, "app", False),
                      "warning": getattr(m, "warning", "")})
    elif p.startswith("/video"):
        send_video(h, m.video)
    elif re.fullmatch(r"/replays/r\d+\.mp4", p) and (m.out / p[1:]).exists():
        send_video(h, m.out / p[1:])
    elif re.fullmatch(r"/players/p\d+_\d+\.jpg", p) and (m.out / p[1:]).exists():
        send_file(h, m.out / p[1:], "image/jpeg")
    else:
        return False
    return True


def handle_post(h, m, path, body):
    """Review-page POST routes for match m (see handle_get). True if handled."""
    if path == "/api/winner":
        m.set_winner(body["i"], body.get("w"))
        send_json(h, {"scores": m.scores()})
    elif path == "/api/setup":
        m.setup(body)
        send_json(h, {"scores": m.scores()})
    elif path == "/api/players":
        m.set_players(body)
        send_json(h, {"scores": m.scores(), "data": m.data})
    elif path == "/api/replays":                 # body: {replays: [...]} replaces the list
        m.set_replays(body.get("replays", []))
        send_json(h, {"ok": True})
    elif path == "/api/replay_preview":          # body: {k}; renders that replay alone, returns its URL
        try:
            f = m.preview_replay(body["k"])
            send_json(h, {"url": f"replays/{f.name}"})
        except Exception as ex:
            send_json(h, {"error": repr(ex)}, 500)
    elif path == "/api/render":
        send_json(h, {"render": m.start_render()})
    else:
        return False
    return True


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if not handle_get(self, M, self.path):
            self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if not handle_post(self, M, self.path, body):
            self.send_error(404)


def seg_durations(paths):
    out = []
    for p in paths:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL)
        out.append(float(r.stdout.strip() or "nan"))
    return out


def real_offsets(video, points, out):
    """Where each point starts in the points-only video. Every re-encoded segment comes out a little longer than
    end - start (~0.03 s: frame/audio rounding), so summing end - start drifts ~3 s by point 90. Uses the segment
    durations the render saved next to the video (<video>.offsets.json), or measures the segments listed in
    segments/concat.txt (and saves them); falls back to end - start only if neither matches the points."""
    side = Path(str(video) + ".offsets.json")
    names = [f"seg_{s:09.2f}_{e:09.2f}.mp4" for s, e in points]
    try:
        d = json.loads(side.read_text())
        if d.get("names") == names and len(d.get("durations", [])) == len(points):
            dur = d["durations"]
        else:
            raise ValueError
    except Exception:
        dur = None
        cc = out / "segments" / "concat.txt"
        if cc.exists():
            segs = concat_paths(cc.read_text(encoding="utf-8", errors="replace"))
            if [p.name for p in segs] == names and all(p.exists() for p in segs):
                dur = seg_durations(segs)
                if all(x == x for x in dur):             # no NaN
                    try:
                        side.write_text(json.dumps({"names": names, "durations": dur}))
                    except OSError:
                        pass
                else:
                    dur = None
    if dur is None:
        dur = [e - s for s, e in points]
    offs, o = [], 0.0
    for x in dur:
        offs.append(o); o += x
    return offs


def newest_video(mid):
    """The newest points-only render (it matches the current points.csv); never the scored output. None if none."""
    out = ROOT / "output" / mid
    cands = [p for p in out.glob(f"{mid}*points*.mp4") if "scored" not in p.name]
    return sorted(cands, key=os.path.getmtime)[-1] if cands else None


def main():
    global M
    ap = argparse.ArgumentParser()
    ap.add_argument("mid")
    ap.add_argument("--video")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    video = a.video or newest_video(a.mid)
    if video is None:
        raise SystemExit(f"no points video in output/{a.mid}/ yet: run autocut.py first")
    M = Match(a.mid, video)
    print(f"{len(M.points)} points, video {M.video.name}. Open http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()


# ---- cut edits log (the user 2026-12-04: every clip fix teaches the cutter; it must keep working on any camera)
# Every change to where clips start / end is appended to output/<id>/cut_edits.jsonl, in raw seconds (point numbers
# shift when points are added), with when it was made (scoring or watching = step 2). Before the first edit the
# cutter's own points.csv is kept as points_auto.csv, so cutter vs. final is always one diff away. Nothing here
# changes what the app does; a failure to log never stops an edit.
def _cut_log(m, kind, **info):
    try:
        pc, auto = m.out / "points.csv", m.out / "points_auto.csv"
        if not auto.exists() and pc.exists():
            import shutil
            shutil.copy2(pc, auto)
        rec = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
               "when": getattr(m, "edit_context", "") or "", **info}
        with open(m.out / "cut_edits.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001
        pass


def _snap_auto(m):
    try:
        pc, auto = m.out / "points.csv", m.out / "points_auto.csv"
        if not auto.exists() and pc.exists():
            import shutil
            shutil.copy2(pc, auto)
    except Exception:  # noqa: BLE001
        pass


_adjust0, _insert0, _remove0, _replace0, _winner0 = (Match.adjust_point, Match.insert_point, Match.remove_added_point,
                                                    Match.replace_stretch, Match.set_winner)
_merge0 = Match.merge_next


def _adjust_point(self, i, s=None, e=None):
    _snap_auto(self)
    old = tuple(self.points[i])
    prev = tuple(self.points[i - 1]) if i > 0 else None
    r = _adjust0(self, i, s, e)
    _cut_log(self, "trim", old=[round(old[0], 2), round(old[1], 2)], new=[round(r[0], 2), round(r[1], 2)],
             **({"prev_end_moved": [round(prev[1], 2), round(self.points[i - 1][1], 2)]}
                if prev and abs(prev[1] - self.points[i - 1][1]) > 1e-6 else {}))
    return r


def _insert_point(self, i, s, e):
    _snap_auto(self)
    r = _insert0(self, i, s, e)
    _cut_log(self, "add", new=[round(float(s), 2), round(float(e), 2)])
    return r


def _remove_added_point(self, i):
    _snap_auto(self)
    old = tuple(self.points[i])
    r = _remove0(self, i)
    _cut_log(self, "remove_added", old=[round(old[0], 2), round(old[1], 2)])
    return r


def _replace_stretch(self, i, j, new):
    _snap_auto(self)
    old = [[round(a, 2), round(b, 2)] for a, b in self.points[i:j + 1]]
    r = _replace0(self, i, j, new)
    _cut_log(self, "remark", old=old, new=[[round(float(x[0]), 2), round(float(x[1]), 2)] for x in sorted(new)])
    return r


def _merge_next(self, i):
    _snap_auto(self)
    old = [[round(a, 2), round(b, 2)] for a, b in self.points[i:i + 2]]
    r = _merge0(self, i)
    _cut_log(self, "merge", old=old, new=[old[0][0], old[1][1]])
    return r


def _set_winner(self, i, w):
    before = self.data.get("winners", {}).get(str(i))
    r = _winner0(self, i, w)
    if (w == "x") != (before == "x") and 0 <= i < len(self.points):     # "not a point" is a cutting verdict too
        _snap_auto(self)
        s, e = self.points[i]
        kind = "not_a_point" if w == "x" else "is_a_point"
        if w == "x":
            # a let / a fault replayed in the next clip (the user 2026-12-09): real play the cutter was right to cut,
            # just not a point. Seen as the next point served from the same side and end. Not a cutter mistake.
            try:
                sd = self.serve_sides()
                if i + 1 < len(sd) and sd[i] and sd[i + 1] and sd[i][:2] == sd[i + 1][:2] and not sd[i + 1][2]:
                    kind = "let_or_fault"
            except Exception:  # noqa: BLE001
                pass
        _cut_log(self, kind, clip=[round(s, 2), round(e, 2)])
    return r


Match.adjust_point, Match.insert_point, Match.remove_added_point = _adjust_point, _insert_point, _remove_added_point
Match.replace_stretch, Match.set_winner = _replace_stretch, _set_winner
Match.merge_next = _merge_next


_undo0, _redo0 = Match.undo, Match.redo


def _undo(self, *a, **k):
    r = _undo0(self, *a, **k)
    if (self.out / "cut_edits.jsonl").exists():
        _cut_log(self, "undo")                 # the next edit may have been taken back: points_auto vs points.csv is the truth
    return r


def _redo(self, *a, **k):
    r = _redo0(self, *a, **k)
    if (self.out / "cut_edits.jsonl").exists():
        _cut_log(self, "redo")
    return r


Match.undo, Match.redo = _undo, _redo
