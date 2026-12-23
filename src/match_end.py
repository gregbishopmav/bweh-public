"""Match end (the owner 2026-12-22): after the last real point people sometimes keep hitting (a set with a second
group, a tiebreak for fun, singles practice). Those clips land at the end of the points video.

The guess: the last very long break (END_GAP_S, longer than any set break or line-up change seen: up to ~470 s) that
comes late in the match (after END_SHARE of the clips). Everything after it is "after the match". On 8 posted matches
the cut already stopped at the last point (no guess); on 3278 it finds the 19-min break before the two extra clips.

Nothing is deleted: confirming an end marks the clips after it "not a point" (score.json "x"), the same mark as the X
key, and remembers which ones it marked (score.json "match_end": {"t": raw seconds, "marked": [raw start of each
clip it marked]}), so moving the end later or "keep everything" puts back exactly those it marked, never the user's own marks."""

END_GAP_S = 600.0       # a break this long, late in the match, is the end (set breaks / line-up changes: <= ~470 s)
END_SHARE = 0.6         # ... and only after this share of the clips (a long warm-up gap is the match start's job)
MIN_BEFORE = 10


def guess(points):
    """points = [(start, end), ...] raw seconds. -> (t, k): the match ends at raw second t (just after clip k-1), clips
    k.. are after it; None when nothing looks like it comes after the match."""
    n = len(points)
    for k in range(n - 1, 0, -1):
        if k < max(MIN_BEFORE, END_SHARE * n):
            break
        if points[k][0] - points[k - 1][1] >= END_GAP_S:
            return points[k - 1][1] + 1.0, k
    return None


def after(points, t):
    """Indices of the clips that start after the end t."""
    return [i for i, (s, _e) in enumerate(points) if t is not None and s >= t]
