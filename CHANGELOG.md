# Bweh change log

What changed in Bweh, newest first. Versions are named by date (year.month.day).

---

## 2026.12.17 — Fast4, a camera that follows one player, who-won guesses fixed

- **Fixed: no who-won guesses on new matches.** Since 2026.12.15 the guessing step stopped at its very end, so newly cut matches had no suggested winners (the cut itself was fine). Guess winners again (Match setup → Guesses) fills them in for a match cut in the meantime.
- **Fast4 sets.** Match setup → What was played → Sets to: 4 games, with a 7-point tiebreak at 3-3.
- **Camera stays behind one player.** For videos where the camera is carried round at each change of ends so the same player is always nearest: tick it in Match setup → What was played, and the score and the player tracking keep that side near all match instead of expecting the players to swap ends.

---

---

## 2026.12.15 — first public release

Bweh's first public release. Before this, it spent months being built and tested on real club doubles matches filmed by one camera behind the court, and changed almost every week along the way.

What it does:

- **Finds the points and cuts the video.** It finds where the match starts after the warm-up, then every point, and drops the time in between.
- **Guesses who won each point.** It flags the points worth a check, and the score rules fill in the rest.
- **Players and line-ups.** Name the players on the first serve. Partner changes and new people get their own scoreboard.
- **A scoreboard in the finished video**, with break, set and match point tags, plus slow-motion replays and text boxes if you want them.
- **Preview cuts** plays the video as it will be, and any clip can be trimmed with a key press.
- **Optional graphics-card speed-ups**: a one-time download for NVIDIA cards and AMD's newest cards, and a small DirectX download for other AMD and Intel cards.

**Honest limits of this release:** it hasn't yet been tried on a brand-new Windows PC or account. The AMD graphics-card speed-up hasn't been tried on an AMD card, and the DirectX speed-up has only run on one test PC. If the speed-up download misbehaves, Bweh still works on the processor alone, just slower. Bweh is a free hobby project with no support.
