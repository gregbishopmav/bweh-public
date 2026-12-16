""""Different person here" (the user 2026-12-14, from a hazy recording): the video joined two
people into one person number across line-ups (a player in line-up 1 and the man who took his place in line-up 2 became one
person, so naming one renamed the other). split(mid, pid, from_point) gives that person a new number from that point on,
in output/<id>/players.json and work/<id>/player_ids.json, so each gets his own name. A copy of each file is kept the
first time (*.before_split.json) and every split is listed in players.json "splits"."""
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS = 15.0                                   # proxy fps (players.py): people.npy frame numbers


def _swap(x, pid, new):
    return [_swap(v, pid, new) for v in x] if isinstance(x, list) else (new if x == pid else x)


def _keep_copy(f):
    b = f.with_name(f.stem + ".before_split.json")
    if f.exists() and not b.exists():
        shutil.copy2(f, b)


def split(mid, pid, from_point):
    """Person pid becomes a new person from from_point (1-based point number, as in players.json) to the end.
    -> the new person number, or None when there is nothing to split."""
    mid, pid, from_point = str(mid), int(pid), int(from_point)
    pj = ROOT / "output" / mid / "players.json"
    pi = ROOT / "work" / mid / "player_ids.json"
    P = json.loads(pj.read_text())
    lus = P.get("lineups") or []
    later = [L for L in lus if int(L["from_point"]) >= from_point]
    if not any(pid in L.get("players", []) for L in later):
        return None
    new = int(P.get("n_players") or len(P.get("players") or []))
    new = max([new] + [int(p["id"]) + 1 for p in P.get("players") or []])
    from_s = min(float(L["from_s"]) for L in later)
    _keep_copy(pj)
    _keep_copy(pi)
    for L in later:
        L["players"] = sorted(_swap(L.get("players", []), pid, new))
        L["teams"] = _swap(L.get("teams", []), pid, new)
        L["new"] = sorted(set(L.get("new") or []) | ({new} if new in L["players"] else set()))
    for r in P.get("pairing_runs") or []:
        if int(r["from_point"]) >= from_point:
            r["teams"] = _swap(r["teams"], pid, new)
    for p in list(P.get("players") or []):
        if int(p["id"]) == pid:
            q = {k: v for k, v in p.items()}
            ct = p.get("crop_times") or []
            cr = p.get("crops") or []
            late = [i for i, t in enumerate(ct) if t >= from_s]
            if late and len(late) < len(cr):     # the pictures from before stay with the first person
                q["crops"], q["crop_times"] = [cr[i] for i in late], [ct[i] for i in late]
                p["crops"] = [c for i, c in enumerate(cr) if i not in late]
                p["crop_times"] = [t for i, t in enumerate(ct) if i not in late]
            if p.get("seen"):
                q["seen"] = [s for s in p["seen"] if s[0] >= from_s]
                p["seen"] = [s for s in p["seen"] if s[0] < from_s]
            q["id"] = new
            P["players"].append(q)
    for fl in (P.get("later") or {}).get("new_player_flags") or []:
        if fl.get("teams") and float(fl.get("from_s", 0)) >= from_s - 1:
            fl["teams"] = _swap(fl["teams"], pid, new)
    P["n_players"] = new + 1
    P.setdefault("splits", []).append({"person": pid, "new": new, "from_point": from_point})
    pj.write_text(json.dumps(P))
    if pi.exists():
        I = json.loads(pi.read_text())
        for k in ("lineups", "pairing_runs"):
            if k in P:
                I[k] = P[k]
        for r in I.get("points") or []:
            if int(r.get("point", 0)) >= from_point:
                for k in ("teams", "far_team"):
                    if k in r:
                        r[k] = _swap(r[k], pid, new)
        dp = I.get("det_player") or {}
        pn = ROOT / "work" / mid / "people.npy"
        if dp and pn.exists():
            from players import CONF
            A = np.load(pn)
            A = A[A[:, 5] > CONF]                 # the same filtering as first_serve: det numbers match
            f0 = from_s * FPS - 1
            for d, p in list(dp.items()):
                if int(p) == pid and int(d) < len(A) and A[int(d), 0] >= f0:
                    dp[d] = new
        I["n_players"] = new + 1
        pi.write_text(json.dumps(I))
    return new
