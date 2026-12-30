"""Label-free preparation of one match: stitch chapters, extract wavs and 640x360@15fps proxies.

$env:MATCH='3273'; python prepare.py
Chapters are joined by FILE NAME (GX01xxxx, GX02xxxx, ...): the GoPro clock is not set, so never use dates.

Single-file input (a downloaded YouTube video or any .mp4/.mov): set SOURCE_FILE to its path. It becomes
work/<id>/match_<id>.mp4: a hard link when SOURCE_LINK=1 (our own download, same drive: no copy), otherwise a
lossless stream-copy remux (the user's file is never linked, so nothing can ever write through to it).
Any frame rate / resolution works: the proxy is always resampled to 640x360 @ 15 fps.
"""
import json
import os
import subprocess
from common import *
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)
from safe_write import concat_line


def ff(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True,
                   stdin=subprocess.DEVNULL)


def ff_to(out, *args):
    """ffmpeg into a temp name, renamed only when complete: autocut.py treats an existing output as done, so a run
    killed half-way must never leave a truncated file under the final name."""
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    ff(*args, tmp)
    tmp.replace(out)


def probe_streams(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "json", str(path)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return [(s.get("codec_type"), s.get("codec_name")) for s in json.loads(r.stdout or "{}").get("streams", [])]


def join(files, lst, out):
    """Several files into one, without re-encoding. ffmpeg leaves out what it can't read without an error, so the parts are
    checked first and the length afterwards (2026-12-29: a damaged part cost the rest of the match, in silence)."""
    want, kinds = 0.0, []
    for p in files:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name:format=duration", "-of",
                            "json", str(p)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        j = json.loads(r.stdout or "{}")
        dur = float((j.get("format") or {}).get("duration") or 0)
        st = {s.get("codec_type"): s.get("codec_name") for s in reversed(j.get("streams") or [])}
        if not dur or "video" not in st:
            raise SystemExit(f"{p.name} can't be read: it's damaged or wasn't copied completely. Copy it from the camera again, or "
                             "leave it out.")
        if "audio" not in st:
            raise SystemExit(f"{p.name} has no sound. Bweh needs the sound of the ball: leave this file out.")
        kinds.append(st["video"])
        want += dur
    if len(set(kinds)) > 1:
        odd = min(set(kinds), key=kinds.count)
        raise SystemExit(f"These files can't be joined into one match: {files[kinds.index(odd)].name} has another video format "
                         "than the rest. Add it as a match of its own.")
    lst.write_text("".join(concat_line(p) for p in files), encoding="utf-8")
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    ff("-f", "concat", "-safe", "0", "-i", lst, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-movflags", "+faststart", tmp)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(tmp)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    got = float(r.stdout.strip() or 0)
    if got < want - max(3.0, 0.005 * want):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Joining the files stopped after {got / 60:.0f} of {want / 60:.0f} min: one of them can't be read all the "
                         "way through. Check that the drive is connected, or copy the files from the camera again.")
    tmp.replace(out)


def single_file(src, stitched, link):
    """match_<id>.mp4 from one video file (no stitching)."""
    src = Path(src)
    if not src.exists():
        raise SystemExit(f"input file not found: {src}")
    kinds = [k for k, _ in probe_streams(src)]
    if "video" not in kinds:
        raise SystemExit(f"{src.name} has no picture that can be read.")
    if "audio" not in kinds:
        raise SystemExit(f"{src.name} has no sound. Bweh finds the points by the sound of the ball, so it can't cut this video.")
    if link:
        try:
            os.link(src, stitched)
            print(f"linked {src} -> {stitched.name}", flush=True)
            return
        except OSError as e:   # other drive / file system without hard links: fall back to a copy
            print(f"hard link failed ({e}); remuxing instead", flush=True)
    tmp = stitched.with_suffix(".tmp.mp4")
    try:
        ff("-i", src, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-movflags", "+faststart", tmp)
    except subprocess.CalledProcessError:   # e.g. PCM audio in a .mov: keep the video, re-encode only the audio
        ff("-i", src, "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", tmp)
    tmp.replace(stitched)
    print(f"remuxed {src} -> {stitched.name}", flush=True)


def card_format(video):
    """The picture format the NVIDIA decoder hands back: 10-bit video (DJI Osmo Action) comes as p010le, the rest as
    nv12. ffmpeg doesn't pick the right one itself: with both offered it chose nv12 and stopped (2026-12-25)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return "p010le" if "10" in r.stdout.replace("yuv410", "") else "nv12"


def main():
    stitched = WORK / f"match_{MATCH_ID}.mp4"
    source_file = os.environ.get("SOURCE_FILE")
    source_list = os.environ.get("SOURCE_LIST")
    if stitched.exists():
        pass
    elif source_list:                    # several video files picked in New match: joined in the listed order
        from autocut import read_file_list
        files = read_file_list(source_list)
        gone = [ln.strip() for ln in open(source_list, encoding="utf-8") if ln.strip() and not os.path.isfile(ln.strip().strip('"'))]
        if gone or not files:
            raise SystemExit("This video file isn't there any more: " + (gone or [source_list])[0])
        lst = WORK / f"concat_{MATCH_ID}.txt"
        print(f"{len(files)} video files -> {stitched.name}", flush=True)
        join(files, lst, stitched)
    elif source_file:
        single_file(source_file, stitched, os.environ.get("SOURCE_LINK") == "1")
    else:
        chunks = sorted(FOOTAGE.glob(f"GX??{MATCH_ID}.MP4"), key=lambda p: p.name)
        assert chunks, f"no chapters for {MATCH_ID}"
        lst = WORK / f"concat_{MATCH_ID}.txt"
        print(f"{len(chunks)} chapters -> {stitched.name}", flush=True)
        join(chunks, lst, stitched)
    if not RAW_WAV.exists():
        ff_to(RAW_WAV, "-i", stitched, "-map", "0:a:0", "-ac", 1, "-ar", SR)
    if EDIT_FILE is not None and not EDIT_WAV.exists():
        ff("-i", EDIT_FILE, "-map", "0:a:0", "-ac", 1, "-ar", SR, EDIT_WAV)
    vf = f"fps={PROXY_FPS:g},scale=640:360"
    if EDIT_FILE is not None and not EDIT_PROXY.exists():
        ff("-i", EDIT_FILE, "-map", "0:v:0", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", 26, "-an", EDIT_PROXY)
    if not RAW_PROXY.exists():
        enc = ["-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", 26, "-an"]
        done = False
        if gpu.hw() == ["-hwaccel", "cuda"] and os.environ.get("BWEH_PROXY_ONCARD") != "0":
            # Drop 3 of every 4 frames while they are still on the NVIDIA card, then copy only the kept ones back
            # (2026-12-19, 3272: byte-identical frames, 35% faster). A video the card can't decode makes this fail:
            # then the usual way below.
            try:
                ff_to(RAW_PROXY, "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", stitched,
                      "-vf", f"fps={PROXY_FPS:g},hwdownload,format={card_format(stitched)},scale=640:360", *enc)
                done = True
            except subprocess.CalledProcessError:
                print("proxy: card-side frame dropping failed, using the usual way", flush=True)
        if not done:
            ff_to(RAW_PROXY, *gpu.hw(), "-i", stitched, "-vf", vf, *enc)
    if not (WORK / "sharpness.json").exists():
        try:
            import haze
            haze.measure(MATCH_ID, RAW_PROXY)
            w = haze.warning(MATCH_ID)
            if w:
                print("WARNING: " + w, flush=True)
        except Exception as ex:  # noqa: BLE001  (a check only: never stops the cut)
            print(f"sharpness check skipped: {ex!r}", flush=True)
    print("prepared", flush=True)


if __name__ == "__main__":
    main()
