# Bweh

Bweh turns raw footage of a recreational tennis match into a points-only video. You set a camera on a tripod
behind one baseline and record the whole match. Bweh cuts out the time between points, helps you score each point,
and adds a scoreboard. It runs on your own Windows PC. Nothing is uploaded anywhere.

Bweh is free and open source (AGPL-3.0). It comes with no support: a recreational player made it and shares it
as-is.

## Download and run

1. Download the newest zip from **Releases** (on the right of this page) and unzip it anywhere.
2. Double-click `Bweh.exe` in the unzipped folder. There's no installer. The folder holds its own Python, FFmpeg and
   code, and it can be moved or renamed.
3. Windows may show "Windows protected your PC" because the app isn't code-signed. Click **More info**, then
   **Run anyway**.

`QUICK_START.txt` is the guide (also under Help, or F1, in the app).

## What you need

- Windows 10 or 11, 64-bit.
- Video from one fixed camera behind a baseline, showing the whole court (a GoPro folder, a DJI recording, a video file, or a
  YouTube link).
- A graphics card helps a lot. Bweh offers the speed-up for an NVIDIA or AMD card when it starts. Without one it
  still works, just more slowly.

## Honest limits

- It's tuned mostly on doubles. Singles works.
- Who won each point is a guess, right roughly 8 times in 10. You check and fix it while scoring.
- Some clips start or end a little early or late. Preview cuts lets you trim them.
- One fixed camera only. A camera that moves, or a busy venue with people walking behind the court, makes it
  less accurate.

## Building from source

From a checkout with Python 3.12 and FFmpeg installed:

```
powershell -ExecutionPolicy Bypass -File build_gui.ps1                 # in place: runtime\ + ffmpeg\ + Bweh.exe
powershell -ExecutionPolicy Bypass -File build_gui.ps1 -Dest D:\Bweh   # a stand-alone copy to share
```

The app runs `src\` directly, so code changes need no rebuild. `python src\gui.py` runs the same app from a
checkout (needs `pip install PySide6-Essentials PySide6-Addons`). The model files a new match needs are in the
release zip, not in this repository.

Command-line use (from `src\`):

```
python autocut.py "D:\Videos\<folder with the GoPro chapters>"          # writes output\<id>\start_check.jpg
python autocut.py "D:\Videos\<folder with the GoPro chapters>" --start 1235   # after picking the real match start
python autocut.py https://www.youtube.com/watch?v=<id>                 # a link (downloads <= 1080p first)
python autocut.py "D:\Videos\some match.mp4"                           # one video file (any frame rate, 720p-4K)
python review.py <match id>                                             # score a cut match in the browser
```

## Licence

Bweh's own code is under the GNU Affero General Public License v3.0 (`LICENSE`). Third-party software keeps its own
licence: see [docs/third_party.md](docs/third_party.md).
