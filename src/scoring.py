"""Tennis scoring rules engine + a decoder that finds the most likely LEGAL score sequence from noisy per-point cues.

Rules (DESIGN.md "Scoring"): doubles, ad scoring (or no-ad), sets to 6 with a 7-point tiebreak at 6-6, third set
replaced by a 10-point match tiebreak (or a full third set). Ends change after odd games of a set, at the end of a
set with an odd number of games, and inside tiebreaks after total points 1, 5, 9, 13, ... (the user's group plays this
newer rule). Serve alternates by team each game. In a tiebreak the first server serves 1 point, then 2 each. The team
that received first in a tiebreak serves first in the next set.

Teams are 0 and 1. "near" = the end of the court nearest the camera. Only teams are modelled, not players: who is
serving within a team doesn't change the score.

What the video can tell us before each point (each with a confidence), and what the decoder uses:
  side      : 'deuce' / 'ad'   (from player positions, serve_side.py)
  server_end: 'near' / 'far'   (who is serving: near or far baseline)
  change    : True/False       (players change ends after this point)
  win_server: P(server won the point) (from ball / reactions / who serves next ... future)
The decoder keeps every rule-consistent hypothesis (beam search) and scores it by how well its predicted
side / server_end / change agree with the cues. Hindsight is automatic: a changeover seen at point 40 rules out
every hypothesis in which that point did not end an odd game.
"""
from dataclasses import dataclass, replace
import math

PT = ["0", "15", "30", "40"]


@dataclass(frozen=True)
class Fmt:
    ad: bool = True
    games: int = 6
    set_tb_to: int = 7
    final_set_match_tb: bool = True
    match_tb_to: int = 10
    sets_to_win: int = 2
    tb_at: int = 0          # set tiebreak at tb_at-all (0 = at games-all: 6-6); Fast4 = games 4, tb_at 3
    fixed_ends: bool = False  # the camera is moved at changeovers to stay behind one player: near never changes
    # What was played (the user's "What was played" list), or () = best of 3 as above. One row per set:
    # (kind "set" / "tb10" / "tb7", games at the start a, b, only_if_undecided). Rows are all played in order (extra
    # sets after the match is won included), except an only-if-undecided row once a team has won sets_to_win sets.
    plan: tuple = ()


@dataclass(frozen=True)
class State:
    sets: tuple = ()             # finished sets as ((a, b), ...)
    games: tuple = (0, 0)
    points: tuple = (0, 0)       # in a game, or tiebreak points
    tb: int = 0                  # 0 = normal game, else tiebreak target (7 or 10)
    tb_first: int = -1           # team that served first in the current tiebreak
    server: int = 0              # team serving the current point
    near: int = 0                # team at the near end
    done: bool = False

    # ---- what this state predicts for the NEXT point
    def side(self):
        n = self.points[0] + self.points[1]
        return "deuce" if n % 2 == 0 else "ad"

    def server_end(self):
        return "near" if self.server == self.near else "far"

    def label(self, fmt=Fmt()):
        s = " ".join(f"{a}-{b}" for a, b in self.sets)
        g = f"{self.games[0]}-{self.games[1]}"
        if self.tb:
            p = f"TB {self.points[0]}-{self.points[1]}"
        else:
            a, b = self.points
            if a >= 3 and b >= 3:
                p = "40-40" if a == b else ("AD-40" if a > b else "40-AD")
            else:
                p = f"{PT[min(a, 3)]}-{PT[min(b, 3)]}"
        return f"[{s}] {g} {p} srv{self.server}"


def _won(a, b, to, by2=True):
    return a >= to and (a - b >= 2 if by2 else a > b)


def step(st: State, winner: int, fmt=Fmt()):
    """Play one point. Returns (new_state, ends_changed_after_this_point)."""
    if st.done:
        raise ValueError("match over")
    pts = list(st.points); pts[winner] += 1
    change = False
    if st.tb:
        n = pts[0] + pts[1]
        if n % 4 == 1:                                   # Coman rule: after point 1, 5, 9, ...
            change = True
        k = n                                            # next point index (0-based) = n
        server = st.tb_first if ((k + 1) // 2) % 2 == 0 else 1 - st.tb_first
        if _won(pts[winner], pts[1 - winner], st.tb):
            g = list(st.games); g[winner] += 1
            sets = st.sets + (tuple(g),)
            # end of a set tiebreak: the set has 13 games (odd) -> players change ends (USTA Coman procedure too)
            change = True
            nxt = State(sets=sets, games=(0, 0), points=(0, 0), tb=0, server=1 - st.tb_first,
                        near=(1 - st.near) if change and not fmt.fixed_ends else st.near)
            return _after_set(nxt, fmt), change
        return replace(st, points=tuple(pts), server=server,
                       near=(1 - st.near) if change and not fmt.fixed_ends else st.near), change
    # normal game
    a, b = pts[winner], pts[1 - winner]
    no_ad_end = (not fmt.ad) and a == 4
    if (fmt.ad and _won(a, b, 4)) or no_ad_end or (not fmt.ad and a >= 4):
        g = list(st.games); g[winner] += 1
        total = g[0] + g[1]
        set_over = g[winner] >= fmt.games and g[winner] - g[1 - winner] >= 2      # 6-x (x<=4) or 7-5
        change = total % 2 == 1
        near = (1 - st.near) if change and not fmt.fixed_ends else st.near
        if set_over:
            nxt = State(sets=st.sets + (tuple(g),), games=(0, 0), points=(0, 0), server=1 - st.server, near=near)
            return _after_set(nxt, fmt), change
        at = fmt.tb_at or fmt.games
        if g[0] == at and g[1] == at:                   # 6-6 (Fast4 3-3) -> tiebreak; next team in rotation serves first
            return State(sets=st.sets, games=tuple(g), points=(0, 0), tb=fmt.set_tb_to, tb_first=1 - st.server,
                         server=1 - st.server, near=near), change
        return State(sets=st.sets, games=tuple(g), points=(0, 0), server=1 - st.server, near=near), change
    return replace(st, points=tuple(pts)), False


def _row_start(st: State, row, fmt=None):
    kind, a, b = row[0], int(row[1]), int(row[2])
    if kind in ("tb10", "tb7"):
        return replace(st, games=(0, 0), points=(0, 0), tb=10 if kind == "tb10" else 7, tb_first=st.server)
    if fmt and a == b == (fmt.tb_at or fmt.games):        # typed as starting at 6-6 (Fast4 3-3): the tiebreak
        return replace(st, games=(a, b), points=(0, 0), tb=fmt.set_tb_to, tb_first=st.server)
    return replace(st, games=(a, b), points=(0, 0), tb=0)


def start_state(fmt, server, near=0):
    """The state before the first point (the first row of the plan may be a tiebreak or start at 2-2)."""
    st = State(server=server, near=near)
    return _row_start(st, fmt.plan[0], fmt) if fmt.plan else st


def match_winner(sets, to_win=2):
    """The team that won the match: the first to win to_win sets (later sets were extra), else the one with more."""
    won = [0, 0]
    for a, b in sets:
        won[0 if a > b else 1] += 1
        if max(won) >= to_win:
            return 0 if won[0] > won[1] else 1
    return None if won[0] == won[1] else (0 if won[0] > won[1] else 1)


def _after_set(st: State, fmt):
    won = [sum(1 for a, b in st.sets if (a > b) == (t == 0)) for t in (0, 1)]
    if fmt.plan:
        n = len(st.sets)
        if n >= len(fmt.plan) or (fmt.plan[n][3] and max(won) >= fmt.sets_to_win):
            return replace(st, done=True)                # all played, or "only if 1 set all" and the match is won
        return _row_start(st, fmt.plan[n], fmt)
    if max(won) >= fmt.sets_to_win:
        return replace(st, done=True)
    if fmt.final_set_match_tb and len(st.sets) == 2 * fmt.sets_to_win - 2:
        return replace(st, tb=fmt.match_tb_to, tb_first=st.server)
    return st


# ------------------------------------------------------------------ decoder
def _lp(p, eps=1e-3):
    return math.log(min(max(p, eps), 1 - eps))


def decode(obs, fmt=Fmt(), beam=4000):
    """obs: list (one per point) of dicts with optional keys
         side=('deuce'|'ad', confidence), server_end=('near'|'far', conf), change=(bool, conf), win_server=p
    Returns (best list of states BEFORE each point, list of winners, total log-score).
    Confidence c means P(cue is right) = c; a missing key = no information."""
    hyps = {}
    for srv in (0, 1):                                   # who serves first is unknown; team 0 starts at the near end
        st = State(server=srv, near=0)
        hyps[st] = (0.0, ())
    for o in obs:
        new = {}
        for st, (score, hist) in hyps.items():
            if st.done:
                continue
            base = score
            if "side" in o:
                v, c = o["side"]
                if not (st.tb == 0 and not fmt.ad and st.points == (3, 3)):   # no-ad deciding point: receiver picks
                    base += _lp(c) if st.side() == v else _lp(1 - c)
            if "server_end" in o:
                v, c = o["server_end"]
                base += _lp(c) if st.server_end() == v else _lp(1 - c)
            for w in (0, 1):
                s = base
                if "win_server" in o:
                    p = o["win_server"]
                    s += _lp(p) if w == st.server else _lp(1 - p)
                nst, ch = step(st, w, fmt)
                if "change" in o:
                    v, c = o["change"]
                    s += _lp(c) if ch == v else _lp(1 - c)
                key = nst
                if key not in new or new[key][0] < s:
                    new[key] = (s, hist + ((st, w),))
        hyps = dict(sorted(new.items(), key=lambda kv: -kv[1][0])[:beam])
    best = max(hyps.values(), key=lambda v: v[0])
    return [h[0] for h in best[1]], [h[1] for h in best[1]], best[0]


# ------------------------------------------------------------------ simulation test
def simulate(rng, fmt=Fmt(), p_srv=0.62):
    st = State(server=int(rng.random() < 0.5), near=0)
    states, winners, changes = [], [], []
    while not st.done:
        w = st.server if rng.random() < p_srv else 1 - st.server
        states.append(st); winners.append(w)
        st, ch = step(st, w, fmt)
        changes.append(ch)
    return states, winners, changes


def noisy_obs(rng, states, winners, changes, side_acc, end_acc, change_acc, win_acc, miss=0.05):
    obs = []
    for st, w, ch in zip(states, winners, changes):
        o = {}
        if rng.random() > miss:
            o["side"] = (st.side() if rng.random() < side_acc else ("ad" if st.side() == "deuce" else "deuce"), side_acc)
        if end_acc and rng.random() > miss:
            o["server_end"] = (st.server_end() if rng.random() < end_acc else ("far" if st.server_end() == "near" else "near"), end_acc)
        if change_acc:
            o["change"] = (ch if rng.random() < change_acc else not ch, change_acc)
        if win_acc:
            right = rng.random() < win_acc
            o["win_server"] = (win_acc if right else 1 - win_acc) if w == st.server else (1 - win_acc if right else win_acc)
        obs.append(o)
    return obs


if __name__ == "__main__":
    import numpy as np
    rng = np.random.default_rng(0)
    print("cue accuracies -> share of points whose decoded score (before the point) is exactly right; "
          "share of games won correctly")
    for side_acc, end_acc, change_acc, win_acc in [(0.95, 0, 0.97, 0), (0.95, 0.9, 0.97, 0), (0.95, 0.9, 0.97, 0.7),
                                                   (0.95, 0.9, 0.97, 0.8), (0.95, 0.9, 0.97, 0.9), (0.9, 0.85, 0.9, 0.8)]:
        ok_pts = n_pts = ok_g = n_g = 0
        for rep in range(12):
            states, winners, changes = simulate(rng)
            obs = noisy_obs(rng, states, winners, changes, side_acc, end_acc, change_acc, win_acc)
            dec, dw, _ = decode(obs, beam=1500)
            # team labels can be swapped (we don't know which team is "0") -> compare up to the swap
            def norm(s, swap):
                if not swap:
                    return (s.sets, s.games, s.points, s.tb)
                return (tuple((b, a) for a, b in s.sets), s.games[::-1], s.points[::-1], s.tb)
            best = max((sum(norm(a, 0) == norm(b, sw) for a, b in zip(states, dec)), sw) for sw in (0, 1))
            ok_pts += best[0]; n_pts += len(states)
            gs = [(a.sets, a.games) for a in states]; gd = [(b.sets, b.games) for b in dec]
            ok_g += sum(x == y for x, y in zip(gs, gd)) if best[1] == 0 else sum(
                (tuple((q, p) for p, q in x[0]), x[1][::-1]) == y for x, y in zip(gs, gd)); n_g += len(gs)
        print(f"side {side_acc} server_end {end_acc} change {change_acc} winner {win_acc}: "
              f"exact score {ok_pts / n_pts:.0%}, games/sets right {ok_g / n_g:.0%}", flush=True)
