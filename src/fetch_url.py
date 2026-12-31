"""Download one match video from a URL (YouTube or anything yt-dlp supports) for autocut.py.

    python fetch_url.py URL [--allow-playlist] [--max-height 1080]
    from fetch_url import fetch; info = fetch(url)   # -> dict from source.json, info["file"] = local mp4

Writes work/url/<video id>/video.mp4 + source.json (url, id, title, uploader, upload date, duration, fps,
resolution, codecs, download time). A finished download is reused; a partial one is resumed by yt-dlp.

Format: the best stream up to 1080p (H.264 preferred: CUDA decode and libx264 render handle it best),
merged with the best audio into an mp4 by FFmpeg. The detector works on a 640x360 @ 15 fps proxy, so more
than 1080p only costs disk and decode time. Download-then-process is deliberate (DESIGN.md, Portability):
reading a live stream for an hour of decoding breaks on any network hiccup and cannot be resumed.

One match per run: a playlist URL is rejected unless --allow-playlist (then the FIRST entry is used).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL_WORK = ROOT / "work" / "url"

YT_ID = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|live/|embed/|v/)|youtu\.be/)([A-Za-z0-9_-]{11})")


class FetchError(RuntimeError):
    """A download problem with a message meant for the user."""


def is_url(s):
    return bool(re.match(r"^https?://", str(s), re.I))


def full_link(s):
    """A YouTube link copied without its https:// gets it back; anything else stays as it is."""
    return "https://" + s if re.match(r"(www\.|m\.)?(youtube\.com|youtu\.be)/\S+$", str(s), re.I) else s


def match_id(video_id):
    """Pipeline match id for a downloaded video. Prefixed so it never starts with '-' (argparse) and never
    collides with GoPro recording numbers or the yt01..yt25 Takeout ids."""
    return "yt_" + re.sub(r"[^A-Za-z0-9_-]", "_", video_id)


def video_id_offline(url):
    """YouTube id from the URL text alone (no network), or None."""
    m = YT_ID.search(url)
    return m.group(1) if m else None


def _explain(err, url):
    msg = str(err)
    low = msg.lower()
    if "private video" in low:
        return f"This video is private: {url}\nAsk the owner to make it public or unlisted, or download it yourself and add the file with + New match."
    if "sign in to confirm your age" in low or "age-restricted" in low or "inappropriate for some users" in low:
        return f"This video is age-restricted and needs a signed-in account: {url}\nDownload it yourself and add the file with + New match."
    if "members-only" in low or "join this channel" in low:
        return f"This video is for channel members only: {url}"
    if "video unavailable" in low or "is unavailable" in low or "has been removed" in low or "does not exist" in low or "http error 404" in low:
        return f"This video is unavailable (removed, blocked, or a wrong link): {url}"
    if "live event will begin" in low or "is live" in low or "premieres in" in low:
        return f"This is a live stream / premiere that has not finished: {url}\nWait until it has been processed, then retry."
    if "unsupported url" in low:
        return f"yt-dlp does not know how to download this link: {url}"
    if any(k in low for k in ("getaddrinfo", "failed to resolve", "name or service not known", "timed out",
                              "connection", "network is unreachable", "temporary failure in name resolution",
                              "unable to download webpage", "urlopen error")):
        return f"Network problem while downloading {url}\n({msg.strip().splitlines()[-1]})\nCheck the internet connection and press Try again: the download carries on where it stopped."
    if "sign in to confirm you" in low and "bot" in low:
        return f"YouTube asked for a sign-in to prove this is not a bot: {url}\nTry again later, or download the video yourself and add the file with + New match."
    return f"Download failed for {url}:\n{msg.strip()}"


def _probe(path):
    import subprocess
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate,codec_name:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    j = json.loads(r.stdout or "{}")
    s = (j.get("streams") or [{}])[0]
    num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {"width": s.get("width"), "height": s.get("height"), "fps": round(fps, 3), "vcodec_file": s.get("codec_name"),
            "duration_file": float(j.get("format", {}).get("duration", 0) or 0)}


def _here(d, info):
    """source.json's notes with the video where it is now: the Bweh folder may have been moved (2026-12-29)."""
    return dict(info, file=str(d / "video.mp4"))


def fetch(url, allow_playlist=False, max_height=1080, quiet=False):
    try:
        import yt_dlp
    except ImportError:
        raise FetchError("yt-dlp is not installed. Run:  pip install -U \"yt-dlp[default]\"")
    base = {"quiet": quiet, "no_warnings": quiet, "noprogress": quiet, "socket_timeout": 30, "retries": 10,
            "fragment_retries": 10, "noplaylist": True}

    # 1. resolve metadata (also tells a playlist from a single video)
    vid = video_id_offline(url)
    if vid and (URL_WORK / vid / "source.json").exists() and (URL_WORK / vid / "video.mp4").exists():
        info = _here(URL_WORK / vid, json.loads((URL_WORK / vid / "source.json").read_text(encoding="utf-8")))
        if not quiet:
            print(f"already downloaded: {info['file']}", flush=True)
        return info
    try:
        # noplaylist: a watch?v=X&list=Y link means video X; a pure playlist link still comes back as a playlist
        with yt_dlp.YoutubeDL({**base, "extract_flat": "in_playlist"}) as y:
            meta = y.extract_info(url, download=False, process=False)
    except yt_dlp.utils.DownloadError as e:
        raise FetchError(_explain(e, url)) from None
    if meta.get("_type") in ("playlist", "multi_video"):
        entries = [e for e in (meta.get("entries") or []) if e]
        if not allow_playlist:
            raise FetchError(f"This link is a playlist ({len(entries)} videos, \"{meta.get('title')}\"), not one video. "
                             "Open the one match you want and use its own link (youtube.com/watch?v=...). "
                             "(Command line: --allow-playlist uses the playlist's first video.)")
        if not entries:
            raise FetchError(f"The playlist is empty: {url}")
        first = entries[0]
        url = first.get("url") or first.get("webpage_url") or first.get("id")
        if not is_url(url):
            url = f"https://www.youtube.com/watch?v={url}"
        print(f"playlist: using its first video {url}", flush=True)
        return fetch(url, allow_playlist=False, max_height=max_height, quiet=quiet)
    if meta.get("is_live") or meta.get("live_status") in ("is_live", "is_upcoming"):
        raise FetchError(f"This is a live stream that has not finished: {url}")

    vid = meta.get("id") or vid
    d = URL_WORK / re.sub(r"[^A-Za-z0-9_-]", "_", vid)
    d.mkdir(parents=True, exist_ok=True)
    out = d / "video.mp4"
    if out.exists() and (d / "source.json").exists():
        return _here(d, json.loads((d / "source.json").read_text(encoding="utf-8")))

    # 2. download (yt-dlp resumes its .part files) and merge to mp4
    h = int(max_height)
    fmt = (f"bv*[height<={h}][vcodec^=avc1]+ba[ext=m4a]/bv*[height<={h}][vcodec^=avc1]+ba/"
           f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b")
    opts = {**base, "format": fmt, "merge_output_format": "mp4", "outtmpl": str(d / "video.%(ext)s"),
            "continuedl": True, "overwrites": False, "noplaylist": True,
            "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": "mp4"}]}
    t0 = time.time()
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        raise FetchError(_explain(e, url)) from None
    if not out.exists():
        got = sorted(p for p in d.glob("video.*") if p.suffix not in (".part", ".json", ".ytdl"))
        raise FetchError(f"yt-dlp finished but no mp4 was produced in {d} (found {[p.name for p in got]})")
    pr = _probe(out)
    src = {
        "url": url, "webpage_url": info.get("webpage_url"), "id": vid, "match_id": match_id(vid),
        "title": info.get("title"), "uploader": info.get("uploader"), "channel": info.get("channel"),
        "upload_date": info.get("upload_date"), "duration": info.get("duration"),
        "fps": pr["fps"] or info.get("fps"), "width": pr["width"], "height": pr["height"],
        "format_id": info.get("format_id"), "vcodec": info.get("vcodec"), "acodec": info.get("acodec"),
        "vcodec_file": pr["vcodec_file"], "duration_file": pr["duration_file"],
        "file": str(out), "size_bytes": out.stat().st_size,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "download_seconds": round(time.time() - t0, 1),
        "yt_dlp_version": yt_dlp.version.__version__,
    }
    (d / "source.json").write_text(json.dumps(src, indent=1), encoding="utf-8")
    if not quiet:
        print(f"downloaded {out} ({src['size_bytes'] / 1e6:.0f} MB, {src['width']}x{src['height']} @ {src['fps']} fps, "
              f"{src['duration_file'] / 60:.1f} min) in {src['download_seconds']:.0f}s", flush=True)
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url")
    ap.add_argument("--allow-playlist", action="store_true", help="use the first video of a playlist link")
    ap.add_argument("--max-height", type=int, default=1080)
    a = ap.parse_args()
    try:
        info = fetch(a.url, a.allow_playlist, a.max_height)
    except FetchError as e:
        sys.exit(f"ERROR: {e}")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
