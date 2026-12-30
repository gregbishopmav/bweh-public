"""Speed boosts: optional downloads that make cutting faster on this PC, each tested by Bweh itself (docs/speed_packs.md, "Speed boosts").

Every boost is a layer on top of a standard backend (the processor, PyTorch on an NVIDIA / AMD card, or DirectX):
    nvidia, amd, directx   the speed packs (speed_pack.py): the standard backend for a graphics card
    tensorrt               NVIDIA: TensorRT engines for the player and serve-pose models (~30 min build, background)
    trt_rtx                NVIDIA RTX: TensorRT for RTX through ONNX Runtime (builds on this PC in seconds; the default)
    openvino               processor: Intel's OpenVINO for the player and pose models
    ort_cpu                processor: ONNX Runtime (already in Bweh, nothing to download)
    winml                  AMD / Intel: Windows ML (Windows picks the card maker's engine; experimental)
MIGraphX (AMD) has no Windows build yet (2026-12): AMD cards reach it through Windows ML.

Rules (the user's): every boost is optional; the app tests each one itself (it must run, and its detections on a
short piece of one of the user's own matches must match the standard backend); there is always a fallback (any error
during a cut = that match finishes on the standard backend and the boost turns itself off); first use never waits.

    python boosts.py list            -> JSON for the "Speed boosts" window: what fits this PC, estimates, status
    python boosts.py try ID          -> download + set up + self-test; on a failure the boost is switched off
    python boosts.py selftest ID     -> the self-test alone (runs in a fresh Python with BWEH_BOOST=ID)
    python boosts.py off [ID]        -> switch the active boost off (or mark ID off)
    python boosts.py on ID           -> switch a working boost back on
    python boosts.py remove ID       -> delete its files

State: runtime\\packs\\boosts.json ({id: {status, note, minutes, checked, speed}}, "cut_runs"), the active layer in
runtime\\packs\\boost.txt (one id; sitecustomize puts packs\\<id> before the speed pack on sys.path). BWEH_BOOST=none
turns boosts off for one process, BWEH_BOOST=<id> forces one (self-test). Progress lines like speed_pack.py.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
PACKS = Path(os.environ.get("BWEH_PACKS_DIR") or ROOT / "runtime" / "packs")   # BWEH_PACKS_DIR: tests only
STATE = PACKS / "boosts.json"
ACTIVE = PACKS / "boost.txt"
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# (cpu: 2026-12-24, worked out from a measured 10-minute cut without a card.)
# Minutes to cut a 90-minute match on the RTX 4060 PC (scaled from the 105-min 3272 runs, docs/speed_packs.md),
# and the part of it the YOLO models take (players + serve pose), which most boosts speed up.
BASE = {"cpu": (920, 660), "cuda": (42, 35), "directx": (75, 49), "amd": (48, 28)}
YMODELS = {"yolov8m": SRC / "yolov8m.pt",
        "yolo11m-pose": ROOT / "work" / "thirdparty" / "artifacts" / "pose" / "yolo11m-pose.pt"}

BOOSTS = [
    {"id": "nvidia", "title": "NVIDIA card speed-up", "base": "cpu", "minutes": 42, "pack": "nvidia",
     "setup": "about 10 min (2.5 GB download)", "setup_min": 10, "tested": True, "fits": "nvidia",
     "what": "Runs Bweh's AI models on your NVIDIA card instead of the processor. This is the big step."},
    {"id": "amd", "title": "AMD Radeon card speed-up", "base": "cpu", "minutes": 48, "pack": "amd",
     "setup": "about 20 min (2 GB download, then a long first check)", "setup_min": 20, "tested": False, "fits": "amd_list",
     "what": "Runs Bweh's AI models on your Radeon card with AMD's own software. Needs Windows 11 and a recent AMD driver.", "guess": True},
    {"id": "directx", "title": "DirectX speed-up (AMD / Intel)", "base": "cpu", "minutes": 75, "pack": "directx",
     "setup": "about 5 min (small download, then the models are converted)", "setup_min": 5, "tested": True,
     "fits": "dx", "what": "Runs Bweh's AI models on your graphics card through DirectX, which works with most AMD and Intel cards."},
    {"id": "trt_rtx", "title": "TensorRT for RTX (NVIDIA)", "base": "cuda", "minutes": 31, "needs_pack": "nvidia",
     "setup": "about 100 MB download, under a minute to set up", "setup_min": 1, "tested": True, "fits": "rtx",
     "what": "NVIDIA's own engine for RTX cards, on top of the speed-up above: about a quarter less time per match, and the same cuts.",
     "pip": ["onnxruntime-ep-nv-tensorrt-rtx-cu12==0.5.1", "onnx==1.24.0",
             "onnxslim==0.1.101", "protobuf==7.37.1", "ml_dtypes==0.7.0"], "gb": 0.15, "host": "pypi.org"},
    {"id": "tensorrt", "title": "TensorRT (NVIDIA)", "base": "cuda", "minutes": 31, "needs_pack": "nvidia",
     "setup": "about 2.5 GB download, then about 30 min to tune the models for your card", "setup_min": 35,
     "long": True, "second_run": True, "tested": True, "fits": "nvidia",
     "what": "NVIDIA's engine for any of its cards, tuned to yours: about a quarter less time per match, and the same cuts. Mainly for cards without RTX.",
     "pip": ["tensorrt-cu12==10.13.3.9", "tensorrt-cu12-bindings==10.13.3.9", "tensorrt-cu12-libs==10.13.3.9",
             "nvidia-cuda-runtime-cu12==12.9.79", "onnx==1.24.0", "onnxslim==0.1.101", "protobuf==7.37.1",
             "ml_dtypes==0.7.0"], "gb": 2.5, "host": "pypi.org (NVIDIA's packages)"},
    {"id": "openvino", "title": "OpenVINO (processor)", "base": "cpu", "minutes": 700, "no_card": True,
     "setup": "about 0.1 GB download, a few minutes to convert the models", "setup_min": 4, "tested": True,
     "fits": "any", "what": "Intel's engine for processors, AMD ones too: about a quarter less time per match, and the same cuts.",
     "pip": ["openvino==2026.5.1", "openvino-telemetry==2025.2.0", "onnx==1.24.0", "onnxslim==0.1.101",
             "protobuf==7.37.1", "ml_dtypes==0.7.0"], "gb": 0.1, "host": "pypi.org"},   # 1.35-1.5x on the YOLO models; 10-min stretch of 3272 identical (2026-12-20)
    {"id": "ort_cpu", "title": "ONNX Runtime (processor)", "base": "cpu", "minutes": 885, "no_card": True,
     "setup": "nothing to download, a few minutes to convert the models", "setup_min": 3, "tested": False,
     "fits": "any", "what": "Microsoft's engine on the processor. OpenVINO is usually faster.",
     "pip": ["onnx==1.24.0", "onnxslim==0.1.101", "protobuf==7.37.1", "ml_dtypes==0.7.0"], "gb": 0.05,
     "host": "pypi.org", "guess": True},
    {"id": "winml", "title": "Windows ML (AMD / Intel)", "base": "directx", "minutes": 70, "needs_pack": "directx",
     "setup": "a small download; Windows may add the card maker's engine", "setup_min": 5, "tested": False,
     "fits": "dx", "what": "Lets Windows use the card maker's own engine (AMD's or Intel's) in place of plain DirectX.",
     "pip": ["onnxruntime-windowsml==1.30.1.202610302006", "windowsml==2.1.71"], "gb": 0.1, "host": "pypi.org",
     "guess": True},
]
BY_ID = {b["id"]: b for b in BOOSTS}
ONNX_BOOSTS = ("trt_rtx", "ort_cpu", "winml")      # run the YOLO models from ONNX files (gpu.yolo_model)


def say(kind, text):
    print(f"{kind}: {text}", flush=True)


# ---------------------------------------------------------------- state
def state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(st):
    PACKS.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)


def set_status(bid, **kw):
    st = state()
    st.setdefault(bid, {}).update(kw, when=time.strftime("%Y-%m-%d %H:%M"))
    _save(st)


def count_cut():
    """A cut job finished: TensorRT's long setup is offered from the second cut on."""
    st = state()
    st["cut_runs"] = int(st.get("cut_runs", 0)) + 1
    _save(st)


def active():
    """The boost switched on for this process ('' = none). BWEH_BOOST=none / <id> overrides boost.txt."""
    v = os.environ.get("BWEH_BOOST", "")
    if v == "none":
        return ""
    if v in BY_ID:
        return v
    try:
        v = ACTIVE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return v if v in BY_ID and state().get(v, {}).get("status") == "working" and suits(v, _pack_now()) else ""


def default_boost():
    """The boost an NVIDIA RTX PC should have: 'trt_rtx' when the card's speed-up is in place and it was never set up,
    switched off or refused here, else ''. (The owner 2026-12-23: the default for NVIDIA, after a from-scratch
    4-match A/B: same misses / extras / ends, about 28 % less time.)"""
    b, st = BY_ID["trt_rtx"], state()
    if st.get("trt_rtx", {}).get("status") or st.get("tensorrt", {}).get("status") in ("working", "testing"):
        return ""
    p = pc()
    return "trt_rtx" if p["pack"] == b["needs_pack"] and fits(b, p) else ""


def folder(bid):
    return PACKS / bid


def fail(bid, why):
    """Runtime fallback: a boost broke during a cut. Switch it off for good (the user can try again) and say so in
    the job log; the caller carries on with the standard backend."""
    try:
        set_status(bid, status="off", note=f"switched off after an error during a cut: {str(why)[:200]}")
        if ACTIVE.exists() and ACTIVE.read_text(encoding="utf-8").strip() == bid:
            ACTIVE.unlink()
    except OSError:
        pass
    os.environ["BWEH_BOOST"] = "none"
    print(f"WARNING: speed boost {BY_ID.get(bid, {}).get('title', bid)} failed ({str(why)[:200]}); this match "
          "finishes without it and the boost is switched off", flush=True)


def repair():
    """At start. Until 2026-12-29 closing Bweh during a cut, or a full disk, looked like a crash of the card: what that
    switched off (code 1, a plain program error) gets one new chance. -> True when a crash switched the card's speed-up
    off since the last start (the user is told once)."""
    st = state()
    if not st.get("repaired"):
        import speed_pack
        for bid in ("trt_rtx", "tensorrt", "openvino", "nvidia", "amd", "directx"):
            s = st.get(bid) or {}
            if (s.get("status") == "off" and str(s.get("note", "")).startswith("switched off after")
                    and str(s.get("note")).endswith("(code 1)")):
                p = BY_ID[bid].get("pack")
                if p and (not (PACKS / p).is_dir() or speed_pack.outdated(p)):
                    continue
                f = speed_pack.ACTIVE if p else ACTIVE
                if not f.exists():
                    f.write_text(p or bid, encoding="utf-8")
                s.update(status="working", note="")
        st["repaired"] = 1
        if len(st) > 1:
            _save(st)
    told = False
    for bid in ("nvidia", "amd", "directx"):
        s = st.get(bid) or {}
        if s.get("status") == "off" and str(s.get("note", "")).startswith("switched off after two") and not s.get("told"):
            s["told"] = told = True
            _save(st)
    return told


# ---------------------------------------------------------------- what fits this PC
def pc():
    import speed_pack
    names = speed_pack.cards()
    kind, card, _ = speed_pack.suggest(names)
    cpu = os.environ.get("PROCESSOR_IDENTIFIER", "")
    try:
        if os.name == "nt" and "BWEH_FAKE_GPU" not in os.environ:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                               capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL,
                               creationflags=_NOWIN)
            cpu = r.stdout.strip().splitlines()[0] if r.stdout.strip() else cpu
    except Exception:  # noqa: BLE001
        pass
    pack = speed_pack.active() or _builtin()
    return {"cards": names, "kind": kind, "card": card, "cpu": cpu, "pack": pack,
            "installed": sorted(set(speed_pack.installed()) | ({pack} if pack else set()))}


def _builtin():
    """The standard backend when no pack is switched on: the PyTorch this Python imports (the main PC runs CUDA
    PyTorch built in), read from its version without importing it."""
    if os.environ.get("BWEH_CUDA") == "0":
        return ""
    try:
        from importlib.metadata import version
        v = version("torch")
    except Exception:  # noqa: BLE001
        return ""
    return "nvidia" if "+cu" in v else "amd" if "rocm" in v else ""


def fits(b, p):
    f, k = b["fits"], p["kind"]
    if f == "any":
        return True
    if f == "nvidia":
        return k == "nvidia"
    if f == "rtx":
        return k == "nvidia" and "rtx" in (p["card"] or "").lower()
    if f == "amd_list":
        return k == "amd"
    if f == "dx":
        return k in ("amd", "directx")
    return False


def _pack_now():
    """The speed pack this process runs on ('' = the processor), as sitecustomize picks it."""
    import speed_pack
    v = os.environ.get("BWEH_PACK", "")
    if v == "none":
        return _builtin()
    return (os.path.basename(v).replace(".new", "") if v else speed_pack.active()) or _builtin()


def suits(bid, pack):
    """This boost can work on top of this speed pack ('' = the processor). A processor boost left on when a card's
    speed-up was added would have moved the players step back to the processor (2026-12-26)."""
    b = BY_ID[bid]
    return pack == b["needs_pack"] if b.get("needs_pack") else not pack if b.get("no_card") else True


def built_in(card):
    """Graphics built into the processor (Intel UHD / Iris, "AMD Radeon(TM) Graphics", 780M...): often no faster than it."""
    c = re.sub(r"\((r|tm)\)", "", card or "", flags=re.I)
    if re.search(r"intel", c, re.I):
        return not re.search(r"\barc\b.*\b[AB]\d{2,3}", c, re.I)
    return bool(re.search(r"radeon\s+(rx\s+)?(vega\s+\d+\s+|vega\s+)?graphics|vega\s+\d\b|radeon\s+\d{3}M\b", c, re.I))


def _ever_cut(st):
    return int(st.get("cut_runs", 0)) > 0 or any((ROOT / "output").glob("*/points.csv"))


def _when(d):
    try:
        t = time.strptime(d, "%Y-%m-%d")
        return time.strftime("%B ", t) + str(t.tm_mday)
    except (TypeError, ValueError):
        return ""


def mins(m):
    m = int(round(m))
    return f"{m} min" if m < 90 else f"{m / 60:.0f} hours"


def _expect(b, p, st):
    """(what to expect for a 90-minute match, where that comes from)."""
    before = {"cpu": "on the processor alone", "cuda": "with the NVIDIA speed-up alone",
              "directx": "with DirectX alone"}[b["base"]]
    t = f"about {mins(BASE[b['base']][0])} {before}, about <b>{mins(b['minutes'])}</b> with it"
    i = b["id"]
    if i == "nvidia":
        if fits(BY_ID["trt_rtx"], p) and not st.get("trt_rtx", {}).get("status"):
            t += (f", then about <b>{mins(BY_ID['trt_rtx']['minutes'])}</b> with TensorRT for RTX, which Bweh adds "
                  "by itself afterwards")
        return t, "Measured on an RTX 4060. A slower or older card takes longer."
    if i == "amd":
        return t, "A rough guess: no full match has been timed on a Radeon card yet."
    if i == "directx":
        if built_in(p["card"]):
            return ("depends on the graphics chip. Yours is built into the processor, and those are often no faster: "
                    "then Bweh says so and keeps using the processor", "")
        return t, "Measured on an RTX 4060 running through DirectX. A slower card takes longer."
    if i == "winml":
        return "unknown: perhaps a little faster than DirectX alone", "A guess: not tried on a real AMD or Intel card yet."
    if b["base"] == "cuda":
        return t, "From full matches on an RTX 4060. Another card has other times, but should gain about the same share."
    return t, "Measured on a Ryzen 7 7700. An older processor takes longer."


NOT_ITS_FAULT = re.compile(r"download .*failed|disk space|still in use", re.I)     # no internet, full disk: still worth adding


def _row(b, p, st, busy, using):
    """One card of the window: group (now / next / other), state, texts and its buttons."""
    s, bid, pack = st.get(b["id"], {}), b["id"], b.get("pack")
    status, note = s.get("status", ""), s.get("note", "")
    mine = note == "switched off by you"
    old = False
    if pack:
        import speed_pack
        old = speed_pack.outdated(pack)
        if status == "off" and not mine and speed_pack.old_result(pack, s):     # an older version failed here: the new
            status, note = "", ""                                               # one is worth a try
        if old and p["pack"] != pack:              # downloaded by an older Bweh, not in use: get the new one
            status, note, mine = "", "", False
        ready, inuse = pack in p["installed"], p["pack"] == pack
    else:
        ready, inuse = folder(bid).is_dir() and bool(s.get("checked")), active() == bid
    text, tone, act, why = "Not added yet", "grey", "add", ""
    if bid in busy:
        text, tone, act = "Being set up: see the Jobs tab", "blue", ""
    elif inuse:
        text, tone, act = "In use", "green", "off"
        if b.get("needs_pack") and using is False:
            text, tone = "On, for when your card is in use", "grey"
        if pack and using is False:
            text, tone, act = "Ready: restart Bweh to use it", "blue", "off" if speed_pack.active() == pack else ""
            why = "Still not in use after a restart? Restart the PC, then update the graphics driver."
        elif pack:
            act = "off" if speed_pack.active() == pack else ""        # built into this copy: nothing to switch off
    elif ready and (pack or mine or status == "working"):
        text, act = "Switched off", "on"
        why = note if status == "off" and not mine else ""
    elif status == "off" and NOT_ITS_FAULT.search(note):
        text, tone, act, why = "The download didn't finish", "amber", "again", note
    elif status == "off":
        text, tone, act, why = "Didn't work here, so it's off", "red", "again", note
    elif status == "testing":
        text, tone, act, why = "Setup didn't finish", "amber", "again", "Bweh was closed or the setup was stopped."
    exp, basis = _expect(b, p, st)
    chk = ""
    if s.get("speed") and s.get("checked") and tone != "red":
        than = {"cpu": "on the processor" if pack else "without it", "cuda": "without it", "directx": "without it"}[b["base"]]
        chk = (f"Quick check on this PC{', ' + _when(s['checked']) if _when(s['checked']) else ''}: same answers, AI "
               f"models about {s['speed']:.2g}x as fast as {than}.")
    return {"id": bid, "title": b["title"], "what": b["what"], "setup": b["setup"], "long": bool(b.get("long")),
            "tested": bool(b["tested"]), "state": text, "tone": tone, "act": act, "why": why, "expect": exp,
            "basis": basis, "checked": chk, "active": inuse, "pack": pack or "",
            "hint": ("AMD has a newer version. To get it: switch this off, restart Bweh, then add it again."
                     if old and inuse and act == "off" else ""), "group": "other",
            "failed": status == "off" and not mine and not NOT_ITS_FAULT.search(note)}


def speed_pack_kinds():
    return {b["pack"] for b in BOOSTS if b.get("pack")}


def listing(busy=(), using=None):
    """The "Speed boosts" window, all of it worked out here (tests/run_tests.py checks every kind of PC): what this PC
    has, what is worth adding, what else there is. busy: boosts with a job waiting or running; using: False when
    the open app still runs on the processor (a speed-up added since it started)."""
    p, st = pc(), state()
    pack, act, rows = p["pack"], active(), {}
    for b in BOOSTS:
        bid = b["id"]
        if not fits(b, p):
            continue
        if b.get("pack") and pack and b["pack"] != pack and not (bid == "amd" and pack == "directx"):
            continue                                   # a better speed-up is in place
        if not b.get("pack") and not suits(bid, pack):
            continue                                   # not with what this PC runs on now
        if bid == "ort_cpu" and not st.get(bid):
            continue                                   # measured slower than the standard way (0.94x): not offered
        rows[bid] = _row(b, p, st, busy, using)
    for r in rows.values():
        if r["active"]:
            r["group"] = "now"

    def best(*ids):
        """The first of these that's there and hasn't failed is the one to add, unless one is in use already."""
        have = [rows[i] for i in ids if i in rows]
        if any(r["active"] for r in have):
            return
        for r in have:
            if not r["failed"] and not (r["id"] == "tensorrt" and r["act"] == "add" and not _ever_cut(st)):
                r["group"] = "next"
                return
    if pack == "nvidia":
        best("trt_rtx", "tensorrt")
    elif not pack:
        best("nvidia", "amd", "directx")
        if not any(r["group"] == "next" for r in rows.values()):
            best("openvino")
    t = rows.get("tensorrt")
    if t and t["act"] == "add":
        if "trt_rtx" in rows and not rows["trt_rtx"]["failed"]:
            t["hint"] = "You don't need this one: it's no faster than TensorRT for RTX, and only one of the two runs."
        elif not _ever_cut(st):
            t["act"], t["hint"] = "", "You can add it after your first cut, because its setup is long."
    o = rows.get("openvino")
    if o and any(r["pack"] and r["group"] == "next" for r in rows.values()):
        o["hint"] = "Only for cutting without the graphics card. Bweh stops using it once the card's speed-up is on."
    a = rows.get("amd")
    if a and pack == "directx":
        a["hint"] = "Used instead of DirectX. Probably faster, but no full match has been cut on a Radeon card yet."
    out = [r for g in ("now", "next", "other") for r in rows.values() if r["group"] == g]

    card = re.sub(r"\s*\((r|tm)\)", "", p["card"] or "", flags=re.I)
    now = [r for r in out if r["group"] == "now"]
    nxt = [r for r in out if r["group"] == "next"]
    waiting = any(r["state"].startswith("Ready") for r in out)
    extra = "".join(f" with {r['title'].split(' (')[0]}" for r in now if not r["pack"] and r["state"] == "In use")
    if pack and using is not False:
        head = f"The AI models run on your {card}{extra}."
    elif card:
        an = "an" if re.match(r"[aeio]|nvidia|rtx|rx", card, re.I) else "a"
        head = f"Your PC has {an} {card}, but the AI models run on the processor{extra}."
    else:
        head = f"Bweh found no graphics card it can use, so the AI models run on the processor{extra}."
    if pack and using is False and pack in speed_pack_kinds() and pack not in rows:
        todo = ("The speed-up of another graphics card is still on. Switch it off (Settings → Graphics-card speed-up), restart "
                "Bweh, and it offers the right one.")
    elif waiting:
        todo = "Restart Bweh to start using the speed-up."
    elif any(r["id"] in busy for r in out):
        todo = "A speed boost is being set up: see the Jobs tab."
    elif nxt:
        verb = ("switching on" if nxt[0]["act"] == "on" else "a try" if nxt[0]["id"] == "directx" and built_in(p["card"])
                else "adding")
        todo = f"Worth {verb}: {nxt[0]['title']}."
    elif t and not t["act"] and not t["active"] and not (rows.get("trt_rtx") or {}).get("active"):
        todo = f"Nothing to do for now. After your first cut you can also add {t['title']}."
    else:
        todo = "This is the best setup Bweh has for this PC. Nothing to do."
    times = ("Times are for finding the points in a 90-minute match. Making the final video comes on top"
             + (", and so does looking for more missed points (about 15 to 25 min)." if pack else "."))
    return {"pc": p, "head": head, "todo": todo, "times": times, "boosts": out}


# ---------------------------------------------------------------- install
def _pip(b, dest):
    import speed_pack
    speed_pack._pip(["--target", str(dest)] + b["pip"], b.get("gb", 0.1))


def _export_onnx(dest, gpu_half=False):
    """The YOLO models as ONNX (dynamic shapes, same export as the DirectX pack) into dest. gpu_half: exported in
    half precision on the NVIDIA card (TensorRT for RTX takes its precision from the model file)."""
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    dest.mkdir(parents=True, exist_ok=True)
    for stem, w in YMODELS.items():
        if not w.exists() or (dest / f"{stem}.onnx").exists():
            continue
        tmp = dest / w.name
        shutil.copy2(w, tmp)
        say("STEP", f"Converting {stem}")
        YOLO(str(tmp)).export(format="onnx", dynamic=True, simplify=True, opset=17, half=gpu_half,
                              device=0 if gpu_half else "cpu")
        tmp.unlink()


def _export_openvino(dest):
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO as Y
    dest.mkdir(parents=True, exist_ok=True)
    for stem, w in YMODELS.items():
        if not w.exists() or (dest / f"{stem}_openvino_model").is_dir():
            continue
        tmp = dest / w.name
        shutil.copy2(w, tmp)
        say("STEP", f"Converting {stem} for OpenVINO")
        Y(str(tmp)).export(format="openvino", dynamic=True, half=False, device="cpu")
        tmp.unlink()


def _winml_ready():
    """Ask Windows for the card maker's engines (Windows downloads them; 24H2 or newer). None ready = it fails."""
    import windowsml
    cat = windowsml.EpCatalog()
    ok = []
    for ep in cat.find_all_providers():
        if ep.name in ("WebGpuExecutionProvider",):          # not faster than DirectX for these models
            continue
        say("STEP", f"Windows is getting {ep.name} ready")
        try:
            if int(ep.ready_state) != int(windowsml.EpReadyState.Ready):
                ep.ensure_ready()
            if int(ep.ready_state) == int(windowsml.EpReadyState.Ready):
                ok.append(ep.name)
        except Exception as ex:  # noqa: BLE001
            say("STEP", f"  {ep.name}: {str(ex)[:120]}")
    if not ok:
        raise RuntimeError("Windows has no card maker's engine for this graphics card")
    say("STEP", "Ready: " + ", ".join(ok))


def setup(bid):
    """Runs in a Python with the boost's folder on sys.path (BWEH_BOOST=<id>): convert / build what it needs."""
    d = folder(bid)
    if bid == "tensorrt":
        import trt_build
        trt_build.build_all(d / "engines")
    elif bid == "openvino":
        _export_openvino(d / "models")
    elif bid == "trt_rtx":
        _export_onnx(d / "models", gpu_half=True)
    elif bid == "winml":
        _winml_ready()
        _export_onnx(d / "models")
    elif bid == "ort_cpu":
        _export_onnx(d / "models")


def _run_child(args, env_extra, show=("STEP:", "PROGRESS:", "  ", "CHECK")):
    env = {k: v for k, v in os.environ.items() if k != "BWEH_TGPU"} | {"PYTHONUNBUFFERED": "1"} | env_extra
    p = subprocess.Popen([sys.executable, "-u", str(SRC / "boosts.py")] + args, cwd=str(SRC), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         stdin=subprocess.DEVNULL, creationflags=_NOWIN)
    tail = []
    for ln in p.stdout:
        ln = ln.rstrip()
        if ln.startswith(show):
            print(ln, flush=True)
        if ln.strip():
            tail = (tail + [ln])[-8:]
    return p.wait(), tail


def try_boost(bid):
    """Download, set up and self-test one boost. Any failure: the boost is off, with the reason."""
    if bid not in BY_ID:
        raise RuntimeError(f"unknown boost {bid!r}")
    b = BY_ID[bid]
    import speed_pack
    speed_pack.ensure_hook()
    if b.get("pack"):                                  # a speed pack: speed_pack.py downloads and checks it
        set_status(bid, status="testing", note="")
        try:
            speed_pack.install(b["pack"])
        except Exception as ex:  # noqa: BLE001
            set_status(bid, status="off", note=str(ex)[:300])
            raise
        set_status(bid, status="installed", note="restart Bweh, then Bweh checks it on one of your matches")
        rc, tail = _run_child(["selftest", bid], {"BWEH_PACK": b["pack"], "BWEH_BOOST": "none"})
        return _finish(bid, rc, tail)
    if b.get("needs_pack") and (speed_pack.active() or _builtin()) != b["needs_pack"]:
        raise RuntimeError(f"this boost needs the {BY_ID[b['needs_pack']]['title']} speed-up first")
    set_status(bid, status="testing", note="")
    d = folder(bid)
    if b.get("pip"):
        new = PACKS / f"{bid}.new"
        if not d.is_dir():
            shutil.rmtree(new, ignore_errors=True)
            say("STEP", f"Downloading {b['title']} from {b.get('host', 'pypi.org')}")
            try:
                _pip(b, new)
            except Exception as ex:  # noqa: BLE001
                shutil.rmtree(new, ignore_errors=True)
                set_status(bid, status="off", note=f"the download failed: {str(ex)[:200]}")
                raise
            new.rename(d)
    d.mkdir(parents=True, exist_ok=True)
    say("STEP", "Setting it up" + (" (about 30 min; you can keep reviewing meanwhile)" if b.get("long") else ""))
    rc, tail = _run_child(["setup", bid], {"BWEH_BOOST": bid})
    if rc != 0:
        set_status(bid, status="off", note="setting it up failed: " + (tail[-1] if tail else "no answer")[:200])
        raise RuntimeError("setting it up failed, so it stays off: " + (tail[-1] if tail else "no answer")[:300])
    rc, tail = _run_child(["selftest", bid], {"BWEH_BOOST": bid})
    return _finish(bid, rc, tail)


def _finish(bid, rc, tail):
    ok = [t for t in tail if t.startswith("CHECK OK")]
    if rc != 0 or not ok:
        why = next((t[len("ERROR: "):] for t in reversed(tail) if t.startswith("ERROR: ")), tail[-1] if tail else "")
        set_status(bid, status="off", note=f"didn't pass Bweh's check: {why[:200]}")
        if ACTIVE.exists() and ACTIVE.read_text(encoding="utf-8").strip() == bid:
            ACTIVE.unlink()
        raise RuntimeError(f"the self-test failed, so it stays off ({why[:300]})")
    res = json.loads(ok[-1][len("CHECK OK "):])
    set_status(bid, status="working", note="results checked on " + (res.get("match") or "sample pictures"),
               minutes=res.get("minutes"), speed=res.get("speed"), checked=time.strftime("%Y-%m-%d"))
    if not BY_ID[bid].get("pack"):
        ACTIVE.write_text(bid, encoding="utf-8")
    print("RESULT " + json.dumps({"boost": bid} | res), flush=True)
    say("STEP", "Done: it is used from the next cut on")
    return res


# ---------------------------------------------------------------- self-test on one of the user's matches
def _pick_match():
    v = os.environ.get("BWEH_SELFTEST_MATCH")
    if v:
        return v
    cands = [p for p in (ROOT / "work").glob("*/raw_proxy.mp4") if not p.parent.name.startswith("ab")]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime).parent.name


def _frames(path, n, size=None):
    import cv2
    cap = cv2.VideoCapture(str(path))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tot * (0.3 + 0.4 * k / max(n - 1, 1))))
        ok, f = cap.read()
        if ok:
            out.append(f if size is None or f.shape[:2] == size else cv2.resize(f, size[::-1]))
    cap.release()
    return out


def _sample_frames(n, size):
    """No match on this PC yet: n pictures of people made from the two photos the detector's own package brings
    (mirrored, at different sizes and places), so a new user's speed-up can be checked before the first cut."""
    import cv2
    import numpy as np
    import ultralytics
    pics = [cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / f)) for f in ("bus.jpg", "zidane.jpg")]
    pics = [p for p in pics if p is not None]
    if not pics:
        return []
    h, w = size
    out = []
    for k in range(n):
        p = pics[k % len(pics)]
        p = p[:, ::-1] if (k // 2) % 2 else p
        s = min(h / p.shape[0], w / p.shape[1]) * (0.55 + 0.45 * ((k * 7) % n) / max(n - 1, 1))
        p = cv2.resize(p, (max(2, int(p.shape[1] * s)), max(2, int(p.shape[0] * s))))
        f = np.full((h, w, 3), 90, np.uint8)
        x = int((w - p.shape[1]) * ((k * 5) % n) / max(n - 1, 1))
        y = h - p.shape[0]
        f[y:y + p.shape[0], x:x + p.shape[1]] = p
        out.append(f)
    return out


def _boxes(results, cmin=0.5):
    out = []
    for r in results:
        b = r.boxes
        keep = b.conf.cpu().numpy() >= cmin
        out.append(b.xyxy.cpu().numpy()[keep])
    return out


def compare(ref, new):
    """Detections per frame (conf >= 0.5): counts must match within 5 % (1 box), matched boxes within 2 px median."""
    import numpy as np
    n_ref = sum(len(a) for a in ref)
    n_new = sum(len(a) for a in new)
    diffs = []
    for a, b in zip(ref, new):
        used = set()
        for box in a:
            if not len(b):
                break
            d = np.abs(b - box).max(1)
            for j in np.argsort(d):
                if j not in used:
                    if d[j] < 20:
                        used.add(j)
                        diffs.append(d[j])
                    break
    med = float(np.median(diffs)) if diffs else 0.0
    ok = abs(n_ref - n_new) <= max(1, 0.05 * n_ref) and len(diffs) >= 0.95 * min(n_ref, n_new) and med <= 2.0
    return ok, n_ref, n_new, med


def selftest(bid):
    """In a Python with the boost on: the player model on 16 proxy frames and the pose model on 8 full-size frames
    of one of the user's matches, boost vs the standard backend. Prints CHECK OK {json} or raises."""
    os.environ["YOLO_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(SRC))
    import gpu
    from ultralytics import YOLO as Y
    b = BY_ID[bid]
    mid = _pick_match()
    if mid:
        work = ROOT / "work" / mid
        prox = _frames(work / "raw_proxy.mp4", 32)
        full = work / f"match_{mid}.mp4"
        big = _frames(full, 8, (1080, 1920)) if full.exists() else [cv2_up(f) for f in prox[:8]]
    else:
        prox, big = _sample_frames(32, (360, 640)), _sample_frames(8, (1080, 1920))
    if len(prox) < 16:
        raise RuntimeError(f"couldn't read frames of match {mid}" if mid else
                           "no match to test with yet: cut one match first, then try again")
    base = b["base"] if not b.get("pack") else "cpu"
    ref_kw = ({"device": 0, "half": gpu.half()} if base in ("cuda", "amd") else {"device": "cpu", "half": False})
    # the same batch sizes as a cut (people.py 32, serve_pose.py 8): 2026-12-23 a boost passed on 8 and broke on 32
    tests = [("yolov8m", prox, 1280, {"classes": [0], "conf": 0.15}, 32),
             ("yolo11m-pose", big, 1280, {"conf": 0.25}, 8)]
    gain, out = [], []
    for stem, frames, sz, kw, full_b in tests:
        w = YMODELS[stem]
        if not w.exists():
            continue
        ref_m = Y(str(w))
        nb = gpu.batch(full_b)

        def run(m, k):
            res, t0 = [], None
            m.predict(frames[:nb], imgsz=sz, verbose=False, **kw, **k)     # warm up on a full batch (some engines
            m.predict(frames[:nb], imgsz=sz, verbose=False, **kw, **k)     # compile once per batch size)
            t0 = time.time()
            for i in range(0, len(frames), nb):
                res += m.predict(frames[i:i + nb], imgsz=sz, verbose=False, **kw, **k)
            return res, (time.time() - t0) / len(frames)
        t_dx = None
        if base == "directx":                    # speed against the DirectX models it would replace, not the processor
            os.environ["BWEH_BOOST"] = "none"
            dx_m = gpu.yolo_model(w)
            os.environ["BWEH_BOOST"] = bid
            t_dx = run(dx_m, gpu.yolo())[1]
            del dx_m
        new_m = gpu.yolo_model(w)
        r_ref, t_ref = run(ref_m, ref_kw)
        r_new, t_new = run(new_m, gpu.yolo())
        t_ref = t_dx or t_ref
        if not b.get("pack") and (type(new_m).__name__ not in ("_Guarded", "TrtYolo") or
                                  getattr(new_m, "std", None) is not None or getattr(new_m, "_broken", False)):
            why = state().get(bid, {}).get("note", "") or "its model files weren't used"
            raise RuntimeError(f"it didn't run on this PC ({why[:200]})")
        ok, a, c, med = compare(_boxes(r_ref), _boxes(r_new))
        print(f"  {stem}: {a} vs {c} people, boxes within {med:.2f} px median; "
              f"{t_ref * 1000:.0f} -> {t_new * 1000:.0f} ms a frame", flush=True)
        if not ok:
            raise RuntimeError(f"{stem} finds different people with the boost ({a} vs {c}, {med:.1f} px)")
        gain.append(t_ref / max(t_new, 1e-6))
        out.append(stem)
    if not gain:
        raise RuntimeError("no model files found to test with")
    s = sum(gain) / len(gain)
    if s < 1.1 and not b.get("pack"):
        raise RuntimeError(f"it gives the same answers but isn't faster on this PC (about {s:.2f}x), so it stays off")
    tot, yolo = BASE.get(base, BASE["cpu"])
    minutes = round(tot - yolo * (1 - 1 / s)) if not b.get("pack") else round(BY_ID[bid]["minutes"])
    print("CHECK OK " + json.dumps({"match": mid or "", "speed": round(s, 2), "minutes": minutes}), flush=True)


def cv2_up(f):
    import cv2
    return cv2.resize(f, (1920, 1080))


# ---------------------------------------------------------------- switch
def off(bid=None):
    if BY_ID.get(bid, {}).get("pack"):
        import speed_pack
        speed_pack.off()
        return
    cur = ACTIVE.read_text(encoding="utf-8").strip() if ACTIVE.exists() else ""
    if bid or cur:
        set_status(bid or cur, status="off", note="switched off by you")
    if not bid or bid == cur:
        try:
            ACTIVE.unlink()
        except OSError:
            pass


def on(bid):
    if BY_ID.get(bid, {}).get("pack"):
        import speed_pack
        speed_pack.on(BY_ID[bid]["pack"])
        return
    if not folder(bid).is_dir() or not state().get(bid, {}).get("checked"):
        raise RuntimeError("it hasn't passed Bweh's check on this PC yet: add it first")
    set_status(bid, status="working", note="")
    ACTIVE.write_text(bid, encoding="utf-8")


def remove(bid):
    off(bid)
    if BY_ID.get(bid, {}).get("pack"):
        import speed_pack
        speed_pack.remove(BY_ID[bid]["pack"])
    else:
        shutil.rmtree(folder(bid), ignore_errors=True)
    st = state()
    st.pop(bid, None)
    _save(st)


def main(argv):
    try:
        cmd = argv[0] if argv else "list"
        if cmd == "list":
            print(json.dumps(listing(), indent=1))
        elif cmd == "try":
            try_boost(argv[1])
        elif cmd == "setup":
            setup(argv[1])
        elif cmd == "selftest":
            selftest(argv[1])
        elif cmd == "off":
            off(argv[1] if len(argv) > 1 else None)
        elif cmd == "on":
            on(argv[1])
        elif cmd == "remove":
            remove(argv[1])
        else:
            print(__doc__)
            return 2
    except Exception as ex:  # noqa: BLE001
        say("ERROR", str(ex).replace("\n", " | "))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
