# Bweh change log

What changed in Bweh, newest first. Versions are named by date (year.month.day).

---

## 2026.12.18.3 — Suggest a feature

- **Help → Suggest a feature…** asks for ideas: one box, *What would make Bweh better for you?* It saves a small text file and opens the same upload page as a problem report.
- **One window, three tabs.** Report a problem, Share a match and Suggest a feature now sit in one window. Each Help menu entry, the **🎾 Feed the Bweh a match** button and the offer after a failed job open it on the right tab.
- **Problem reports start with "What went wrong?"** so the report says what happened, not only the logs.
- The window says who your reports reach, when the copy you were given names them.

---

---

## 2026.12.18.2 — Several files, several matches, several jobs at once

- **Pick several video files for a new match.** New match → **Choose video file(s)…**, then Ctrl+click or Shift+click to pick more than one. Choose **One match** to join them in name order (parts of one recording, no folder needed), or **A separate match for each file**, all with the same settings.
- **One setup for a pile of inbox recordings.** With several new recordings, **Cut them** asks once: tick **Use these settings for the other recordings too** and the rest start with the same settings, each its own match named from its own date.
- **Cancel or remove several jobs at once.** On the Jobs tab, Ctrl+click or Shift+click (Ctrl+A: all), then **Cancel N jobs** or **Remove N from list**.

---

---

## 2026.12.18.1 — Fixes from the first outside problem reports

- **Fixed: cutting a match again could fail four times in a row.** With *Delete the downloaded video after cutting* on, a second cut of the same video stopped with "no stitched video". Bweh now makes its copy of the video again from your original. If the original has moved, it says so once instead of retrying.
- **The inbox stops re-queuing the same clip.** A recording whose cut was cancelled or failed is no longer started again by itself every few minutes. **Cut it** still starts it.
- **Short clips in the inbox aren't cut by themselves.** Videos under 20 minutes (phone clips, highlights) wait for **Cut it** instead of starting automatically. The Library's inbox bar says how many and why.
- **A warning when a long video gives almost no points.** If a cut finds under about one point every three minutes, the Jobs tab says the app probably couldn't see the court or the players, instead of quietly making a 30-second video.
- **Problem reports include the match's own cut log**, which says how the points were found.
- **Fixed: the Bweh mark on videos.** The picture it uses was missing from shared copies.

---

---

## 2026.12.18 — Update from inside the app

- **Update without downloading the whole app again.** Bweh checks for a newer version when it starts (Help → Check for updates… any time). Update downloads only what changed, usually a few MB; when Python or an AI model changes it says how big the download is first. Then Bweh closes, swaps in the new files and opens again by itself. Your matches, settings and graphics-card speed-up stay. *Skip this version* stops it asking about that one. Copies from before 2026.12.18 need this one last full download.
- **The version is easy to find.** It's in the window title, and Help → About Bweh links to the newest release so you can compare.

---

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
