"""Slow-motion replays (DESIGN.md "Slow-motion replays"): a chosen stretch repeated in slo-mo right after its point,
with optional zoom, text overlay and sound effect.

    python replay.py MATCH T0 T1 [--speed 0.35] [--zoom X Y W] [--text "..."] [--sfx file.wav] [--audio slow|mute]
                     [--smooth] [--out f.mp4]

Times are raw match seconds (the stitched recording). Output encoding matches autocut/review segments (libx264 crf 18,
yuv420p, AAC 48 kHz stereo 192k, source fps and size), so a replay can be concatenated between point clips by stream copy.
render_replay(spec, stitched, out) is the function the review page calls; spec keys:
  t0, t1        raw seconds of the moment (keep it short: 2-6 s)
  speed         0.2-0.5 (0.35 default)
  zoom          optional [cx, cy, w] in 1080p-equivalent px: a crop centred there, w wide, 16:9, scaled back up
  text          optional caption (bottom centre, fades in)
  sfx           optional audio file mixed in at the start of the replay
  audio         "slow" (court sound slowed, pitch kept) or "mute"
  smooth        motion-interpolated slo-mo (much slower to render) instead of repeated frames
A small "REPLAY" tag sits in the top-right corner.
"""
import argparse
import json
import subprocess
from pathlib import Path

import gpu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT = str(Path(__file__).resolve().parent / "fonts" / "DejaVuSans-Bold.ttf").replace("\\", "/").replace(":", r"\:")  # ffmpeg drawtext path; free font


def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate", "-of", "json", str(video)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    st = json.loads(r.stdout)["streams"][0]
    rate = gpu.out_fps(st["r_frame_rate"])[0]      # nominal rate (60000/1001): same timescale as the point segments;
    num, den = rate.split("/")                     # 60 at most (a 120 fps recording: twice the frames for slow motion)
    return st["width"], st["height"], rate, float(num) / float(den)


def _esc(text):
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "’").replace("%", "\\%")


def _atempo(speed):
    """atempo accepts 0.5..2 per stage: chain stages to reach e.g. 0.35."""
    parts, s = [], speed
    while s < 0.5:
        parts.append("atempo=0.5"); s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def render_replay(spec, stitched, out, level=None):
    """level: straighten.level(match, t0), so a replay is as level as the clips around it (the user 2026-12-27)."""
    w, h, fr, fps = probe(stitched)
    t0, t1 = float(spec["t0"]), float(spec["t1"])
    speed = float(spec.get("speed", 0.35))
    dur = (t1 - t0) / speed
    sc = h / 1080.0
    v = [level[0]] if level else []
    if spec.get("zoom"):
        cx, cy, zw = [float(x) * sc for x in spec["zoom"]]
        if level:                                 # the spot picked on the recording, where it is once straightened
            cx, cy = level[1](cx, cy)
        zw = min(zw, w); zh = zw * h / w
        x0 = min(max(cx - zw / 2, 0), w - zw); y0 = min(max(cy - zh / 2, 0), h - zh)
        v.append(f"crop={int(zw) // 2 * 2}:{int(zh) // 2 * 2}:{int(x0)}:{int(y0)},scale={w}:{h}:flags=lanczos")
    v.append(f"setpts=PTS/{speed}")
    v.append(f"minterpolate=fps={fps:.3f}:mi_mode=mci" if spec.get("smooth") else f"fps={fr}")
    fs = int(54 * sc)
    v.append(f"drawtext=fontfile='{FONT}':text='REPLAY':fontsize={int(34 * sc)}:fontcolor=white@0.9:"
             f"box=1:boxcolor=0xC81E1E@0.85:boxborderw={int(10 * sc)}:x=w-tw-{int(40 * sc)}:y={int(36 * sc)}")
    if spec.get("text"):
        v.append(f"drawtext=fontfile='{FONT}':text='{_esc(spec['text'])}':fontsize={fs}:fontcolor=white:"
                 f"borderw={int(4 * sc)}:bordercolor=black@0.8:x=(w-tw)/2:y=h-th-{int(90 * sc)}:"
                 f"alpha='min(1,max(0,(t-0.3)/0.5))'")
    v.append("format=yuv420p")
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
            "-i", str(stitched)]
    sfx = spec.get("sfx")
    if sfx:
        args += ["-i", str(sfx)]
    if spec.get("audio", "slow") == "slow":
        a = f"[0:a]{_atempo(speed)},aresample=48000,aformat=channel_layouts=stereo[ca]"
    else:
        a = f"anullsrc=r=48000:cl=stereo,atrim=0:{dur:.3f}[ca]"
    fc = f"[0:v]{','.join(v)}[v];{a}"
    if sfx:
        fc += f";[1:a]aresample=48000,aformat=channel_layouts=stereo[fx];[ca][fx]amix=inputs=2:duration=first:normalize=0[a]"
    else:
        fc += ";[ca]anull[a]"
    args += ["-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", fr,
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out)]
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mid"); ap.add_argument("t0", type=float); ap.add_argument("t1", type=float)
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--zoom", nargs=3, type=float, metavar=("CX", "CY", "W"))
    ap.add_argument("--text"); ap.add_argument("--sfx"); ap.add_argument("--audio", default="slow")
    ap.add_argument("--smooth", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args()
    stitched = ROOT / "work" / a.mid / f"match_{a.mid}.mp4"
    out = Path(a.out or ROOT / "output" / a.mid / f"replay_{a.t0:.0f}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    render_replay({"t0": a.t0, "t1": a.t1, "speed": a.speed, "zoom": a.zoom, "text": a.text, "sfx": a.sfx,
                   "audio": a.audio, "smooth": a.smooth}, stitched, out)
    print(out)


if __name__ == "__main__":
    main()
