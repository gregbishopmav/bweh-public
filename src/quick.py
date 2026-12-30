"""Quick questions (2026-12-23): the answers, and the four steps shown on every match.

A few minutes after footage is added the app asks three things in one window: the first serve, the last serve, who is
who. The cut never waits for them (unless Settings says so): it carries on with its own best guess, and an answer that
differs only makes the last part of the cut again.

    output/<id>/quick_answers.json   {"start": s | null, "end": s | null, "people_t": s, "saved": time,
                                      "people": [{"box": [x1,y1,x2,y2] 1920x1080, "far": bool, "name", "server"}]}
    work/<id>/quick/                 the quick look (quick_look.py)

Light on purpose (no numpy at import): the app and the cut both read it.
"""
import json
import time
from pathlib import Path

from safe_write import write_whole

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["Add", "Quick questions", "Check and watch", "Finish"]
LEAD = 1.0                      # the cut starts this long before the picked serve
MIN_PER_CHECK = 1.2             # about a minute per point to check (74 s on average, finding it included)


def _json(f):
    try:
        return json.loads(Path(f).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def video(mid):
    return ROOT / "work" / mid / f"match_{mid}.mp4"


def look(mid):
    """The quick look's result (quick.json); {"failed": why} when it could not run; None = not there (yet)."""
    return _json(ROOT / "work" / mid / "quick" / "quick.json")


def failed(mid, why):
    d = ROOT / "work" / mid / "quick"
    d.mkdir(parents=True, exist_ok=True)
    (d / "quick.json").write_text(json.dumps({"failed": why, "start": None, "end": None}), encoding="utf-8")


def _file(mid):
    return ROOT / "output" / mid / "quick_answers.json"


def answers(mid):
    return _json(_file(mid)) or {}


def save(mid, ans):
    f = _file(mid)
    f.parent.mkdir(parents=True, exist_ok=True)
    write_whole(f, json.dumps(dict(ans, saved=time.time()), indent=1))


def cut_start(t):
    return max(0.0, float(t) - LEAD)


def start_hint(mid):
    """Where the match starts, for skipping the warm-up: the answer, else the quick look's guess, else None."""
    a = answers(mid).get("start")
    return a if a is not None else (look(mid) or {}).get("start")


def same_start(told, used, first=None, tol=8.0):
    """The cut already begins at the serve the user picked. first: the cut's first clip {"s", "e"}, when there is one."""
    if first is not None and first["s"] - tol <= told <= first["e"]:
        return True                 # else: that serve's point may have been missed, or there was no warm-up. The start the
        # cut used still says it (2026-12-29: "Looks right" cut the match again although nothing had changed)
    return used is not None and abs(cut_start(told) - float(used)) <= tol


def apply_end(m, on=True, force=False):
    """The answered last serve -> the match end of a review.Match, once: the clip holding that serve is the last one.
    A match end picked in the app is never changed, unless the question was answered anew (force).
    -> the number of clips it left out, or None when nothing was applied.
    Bweh's own guess, taken with "Looks right" without a look, was 28-327 s early on 3 of 8 matches: it only counts when
    a very long break follows it, else every clip stays (2026-12-29)."""
    import match_end
    a = answers(m.mid)
    t = a.get("end")
    if not on or t is None or not m.points or ((m.data.get("match_end") or a.get("end_applied")) and not force):
        return None
    P = m.points
    k = max((i for i, p in enumerate(P) if p[0] <= t + 3.0), default=None)
    if k is None:
        return None
    if a.get("end_picked", True):                # shown a few seconds before the serve: the clip that comes next
        if k < len(P) - 1 and t > P[k][1] and P[k + 1][0] - t <= 15.0:
            k += 1
    elif k < len(P) - 1 and P[k + 1][0] - P[k][1] < match_end.END_GAP_S:
        return None
    n = len(m.set_match_end(P[k][1] + 0.5 if k < len(P) - 1 else None))
    save(m.mid, dict(a, end_applied=True))       # once: taken back with Ctrl+Z, it stays taken back
    return n


FOLLOW = 45.0                   # how long the named people are followed from the picture into the first point
SETTLE = 4.0                    # ... and how much of that point is read: before a long rally mixes them


def _follow(boxes, rows, known, fps, t, scale):
    """The people of the picture through the detections after it, all together, so one detection is never two people:
    [[(row number, seconds after the picture)] per box], up to SETTLE s after the first followed player."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    st = [[(b[0] + b[2]) / 2, b[3], max(b[3] - b[1], 1.0), t] for b in boxes]
    paths, stop = [[] for _ in boxes], None
    for ft, idx, B in rows:
        if stop is not None and ft > stop:
            break
        if stop is None and any(int(k) in known for k in idx):
            stop = ft + SETTLE
        X, Y, H = (B[:, 0] + B[:, 2]) / 2 * scale, B[:, 3] * scale, np.maximum((B[:, 3] - B[:, 1]) * scale, 1.0)
        C = np.full((len(st), len(idx)), 1e3)
        for i, (cx, cy, h, last) in enumerate(st):
            d = np.hypot(X - cx, 2.0 * (Y - cy)) / h + np.abs(np.log(H / h))      # in body heights
            ok = d <= 0.5 + 2.0 * min(max(ft - last, 0.0), 1.0)
            C[i, ok] = d[ok]
        for i, k in zip(*linear_sum_assignment(C)):
            if C[i, k] < 1e3:
                st[i] = [X[k], Y[k], 0.8 * st[i][2] + 0.2 * H[k], ft]
                paths[i].append((int(idx[k]), ft - t))
    return paths


def match_people(ans, dets, dp, teams=None, fps=15.0, scale=3.0, sure_only=False):
    """The names given in the quick picture -> {player number: name}, server's number. dets: people.npy rows,
    dp: {row: player number} (player_ids.json). Players have numbers only inside the clips, and the picture is often a
    little before the first one: everybody in the picture is followed into it. Anything unclear (two names on one
    player, somebody lost, two answers about as likely) -> ({}, None): the Players window asks instead. sure_only: the
    names that are clear are given anyway, for that window to start from."""
    import numpy as np
    ppl, t = ans.get("people") or [], ans.get("people_t")
    if t is None or not any(str(p.get("name") or "").strip() for p in ppl):
        return {}, None
    dets = np.asarray(dets, float)
    ft = dets[:, 0] / fps
    idx = np.nonzero((ft >= t - 0.6) & (ft <= t + FOLLOW))[0]
    if not len(idx):
        return {}, None
    cuts = np.nonzero(np.diff(dets[idx, 0]))[0] + 1
    rows = [(float(ft[g[0]]), g, dets[g, 1:5]) for g in np.split(idx, cuts)]
    everyone = {int(x) for tm in teams or [] for x in tm}
    pids, lost = [], []
    for i, path in enumerate(_follow([p["box"] for p in ppl], rows, dp, fps, t, scale)):
        votes = {}
        for k, _ in path:
            if k in dp:
                votes[dp[k]] = votes.get(dp[k], 0) + 1
        pid = max(votes, key=votes.get) if votes else None
        if sum(votes.values()) < 3:
            lost.append(i)                      # not followed in that point (cut off by the picture's edge, hidden)
            pid = None
        elif votes[pid] < 0.8 * sum(votes.values()) or pid in pids:
            if not sure_only:
                return {}, None
            if pid in pids:                     # two names on one player: neither is sure
                pids[pids.index(pid)] = None
            pid = None
        pids.append(pid)
    if len(lost) == 1 and len(ppl) == 4 and len(everyone - set(pids)) == 1:
        pids[lost[0]] = (everyone - set(pids)).pop()      # three are clear: the fourth is who is left
        lost = []
    if any(str(ppl[i].get("name") or "").strip() for i in lost) and not sure_only:
        return {}, None
    taken = {x for x in pids if x is not None}
    far = {x for x, p in zip(pids, ppl) if x is not None and p.get("far")}
    out = {x: str(p["name"]).strip() for x, p in zip(pids, ppl) if x is not None and str(p.get("name") or "").strip()}
    server = next((x for x, p in zip(pids, ppl) if x in out and p.get("server")), None)
    # the two at one end must be partners in that first point, or somebody was mixed up on the way
    pairs = {frozenset(map(int, x)) for x in teams or []}
    if teams and len(taken) == 4 and {frozenset(far), frozenset(taken - far)} != pairs:
        return {}, None
    if sure_only and any(g & far and g & (taken - far) for g in pairs):
        return {}, None                         # one pair on both ends: somebody was mixed up
    return out, server


def names_for(mid, sure_only=False):
    """(names {player number: name}, server's number, everybody found) for a finished cut."""
    a = answers(mid)
    n = sum(1 for p in a.get("people") or [] if str(p.get("name") or "").strip())
    if not n:
        return {}, None, False
    try:
        import numpy as np
        from players import CONF
        ids = _json(ROOT / "work" / mid / "player_ids.json") or {}
        if not (_json(ROOT / "output" / mid / "players.json") or {}).get("identity"):
            return {}, None, False            # an old match: its two files number the players differently
        P = np.load(ROOT / "work" / mid / "people.npy")
        P = P[P[:, 5] > CONF]                 # the numbering player_ids.json uses (first_serve.py)
        dp = {int(k): int(v) for k, v in (ids.get("det_player") or {}).items()}
        q = next((x for x in ids.get("points") or [] if x.get("teams")), None) or (ids.get("pairing_runs") or [{}])[0]
        names, server = match_people(a, P, dp, q.get("teams"), sure_only=sure_only)
    except Exception:  # noqa: BLE001
        return {}, None, False
    return names, server, len(names) == n and n >= int(ids.get("n_players") or 4)


# ------------------------------------------------------------------ the four steps on a match
def scored_fresh(d, mid):
    """The scored video shows the points and the score as they are now."""
    import review
    return review.final_fresh(mid, d)


def state(mid, live=False):
    """For a Library row: is the quick look there, are the questions answered. live: a job runs on the match."""
    q, a = look(mid), answers(mid)
    return {"ready": q is not None or (not live and video(mid).exists()), "guess": bool(q and q.get("start") is not None),
            "answered": bool(a), "names": sum(1 for p in a.get("people") or [] if str(p.get("name") or "").strip()),
            "start": a.get("start"), "has_look": q is not None}


def flow(r):
    """The steps of a Library row: {"now": the lit step (5 = all done), "next": what to do, "states": {2..4: "done" |
    "now" | "work" | "todo"}, "texts": {2..4: the line on the step's button}}. One step is lit at a time."""
    q, job = r.get("quick") or {}, r.get("job")
    up = bool((r.get("upload") or {}).get("url"))
    video_ok = bool(r.get("points")) and bool(r.get("review_video")) and not r.get("stale")
    rendered = any(v["kind"] == "scored" for v in r.get("videos", []))
    fresh = rendered and bool(r.get("scored_fresh"))
    done_marks = (r.get("scored") or 0) + (r.get("not_points") or 0)
    tc = r.get("to_check")
    unsure = bool(r.get("start_unsure") or r.get("needs_start"))
    # ---- 2: answered there, or settled the older ways (named in Players, or simply scored)
    q_done = up or fresh or bool(q.get("answered")) or (not unsure and bool(r.get("players_named") or done_marks))
    q_can = q_done or bool(q.get("ready")) or (video_ok and bool(r.get("players")))
    # ---- 3: nothing left to check and watched through; a video made after the last change counts as finished too
    c_done = up or fresh or (video_ok and tc == 0 and not r.get("watch_left") and done_marks > 0)
    c_can = video_ok and not job
    st, tx = {}, {}
    st[2] = "done" if q_done else "now" if q_can else "todo"
    tx[2] = ("answered" if q_done else ("the cut waits for you" if r.get("needs_start") else "about a minute") if q_can
             else ("when its turn comes" if job.get("status") == "queued" else "ready in a few minutes") if job else "")
    st[3] = "done" if c_done else "now" if c_can else "todo"
    if c_done:
        tx[3] = "done"
    elif not c_can:
        tx[3] = "after the cut" if job else ""
    elif tc == "pending":
        tx[3] = "counting…"
    elif tc:
        tx[3] = f"{tc} to check, about {max(1, round(tc * MIN_PER_CHECK))} min"
    elif tc == 0:
        tx[3] = f"watch it, about {max(1, round(r.get('play_min') or 0))} min"
    else:
        tx[3] = ""
    st[4] = "done" if up else "now" if c_done and video_ok else "todo"
    tx[4] = ("on YouTube" if up else "upload it" if fresh else "make it again: you changed the score"
             if rendered and c_done else "make it again: the finished one was moved or deleted" if r.get("final_missing")
             and c_done and video_ok else "make the video" if c_done and video_ok else "")
    now = next((k for k in (2, 3, 4) if st[k] == "now"), None)
    if (r.get("failed") or r.get("stale")) and not job:
        now = None                              # red comes first: that is the thing to do
    for k in (2, 3, 4):                         # one lit step at a time: the first that waits for you
        if st[k] == "now" and k != now:
            st[k] = "todo"
    making = r.get("rendering")                  # the video with the score is being made
    if making is not None:
        st = {k: "todo" if v == "now" else v for k, v in st.items()}
        st[4], tx[4], now = "work", "making the video" + (f", {making.replace('/', ' of ')}" if making else ""), 4
    if up:
        nxt, now = "Nothing: it's on YouTube.", 5
    elif making is not None:
        nxt = "Nothing to do: Bweh is making the video. Keep Bweh open."
    elif r.get("failed"):
        nxt = (("Bweh was closed during the cut. Carry on" if r["failed"].get("status") == "interrupted" else
                "The cut stopped. Try again") + " starts from the last finished step.")
    elif now == 2:
        nxt = ("Answer the quick questions: the cut waits for them." if r.get("needs_start") else
               "Answer the quick questions." + (" Bweh keeps cutting meanwhile." if job else ""))
    elif job:
        nxt = ("Nothing to do: it starts when the match before it is done." if job.get("status") == "queued" else
               "Nothing to do: Bweh is cutting.")
    elif not video_ok:
        nxt = ("Make the points video again." if r.get("stale") else "Make the video.") if r.get("points") else "Not cut yet."
    elif now == 3:
        nxt = (("Watch it through and fix what you see." if tc == 0 else
                "Check the points it isn't sure of, then watch it through.") +
               ("" if done_marks else " Or finish now with just the points, no score."))
    elif now == 4:
        nxt = "Upload it." if fresh else "Make the finished video."
    else:
        nxt = ""
    return {"now": now or 1, "next": nxt, "states": st, "texts": tx, "can": {2: q_can, 3: c_can, 4: video_ok and not job and making is None}}
