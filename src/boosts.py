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
BASE_TITLE = {"cpu": "the processor", "cuda": "the NVIDIA card", "directx": "the card (DirectX)",
              "amd": "the AMD card"}
YMODELS = {"yolov8m": SRC / "yolov8m.pt",
        "yolo11m-pose": ROOT / "work" / "thirdparty" / "artifacts" / "pose" / "yolo11m-pose.pt"}

BOOSTS = [
    {"id": "nvidia", "title": "NVIDIA graphics card", "base": "cpu", "minutes": 42, "pack": "nvidia",
     "setup": "about 10 min (2.5 GB download)", "setup_min": 10, "tested": True, "fits": "nvidia",
     "what": "PyTorch for NVIDIA cards: the AI models run on the card."},
    {"id": "amd", "title": "AMD Radeon graphics card", "base": "cpu", "minutes": 48, "pack": "amd",
     "setup": "about 15 min (4.5 GB download)", "setup_min": 15, "tested": False, "fits": "amd_list",
     "what": "AMD's PyTorch for Radeon cards (RX 7000 / 9000 on AMD's list).", "guess": True},
    {"id": "directx", "title": "Graphics card (DirectX)", "base": "cpu", "minutes": 75, "pack": "directx",
     "setup": "about 5 min (small download, then the models are converted)", "setup_min": 5, "tested": True,
     "fits": "dx", "what": "Microsoft's DirectML: any DirectX 12 card."},
    {"id": "trt_rtx", "title": "TensorRT for RTX (NVIDIA)", "base": "cuda", "minutes": 31, "needs_pack": "nvidia",
     "setup": "about 100 MB download, under a minute to set up", "setup_min": 1, "tested": True, "fits": "rtx",
     "what": "NVIDIA's engine for RTX cards, the standard on them: about a quarter less time per match, same cuts (tested on four matches).",
     "pip": ["onnxruntime-ep-nv-tensorrt-rtx-cu12==0.5.1", "onnx==1.24.0",
             "onnxslim==0.1.101", "protobuf==7.37.1", "ml_dtypes==0.7.0"], "gb": 0.15, "host": "pypi.org"},
    {"id": "tensorrt", "title": "TensorRT (NVIDIA)", "base": "cuda", "minutes": 31, "needs_pack": "nvidia",
     "setup": "about 2.5 GB download, then about 30 min to tune the models for your card", "setup_min": 35,
     "long": True, "second_run": True, "tested": True, "fits": "nvidia",
     "what": "NVIDIA's engine tuned to your exact card, instead of TensorRT for RTX (for cards without RTX, or to compare): the player and serve-pose models about 1.8x faster (6-match cutting A/B: 27% less time, same cuts).",
     "pip": ["tensorrt-cu12==10.13.3.9", "tensorrt-cu12-bindings==10.13.3.9", "tensorrt-cu12-libs==10.13.3.9",
             "nvidia-cuda-runtime-cu12==12.9.79", "onnx==1.24.0", "onnxslim==0.1.101", "protobuf==7.37.1",
             "ml_dtypes==0.7.0"], "gb": 2.5, "host": "pypi.org (NVIDIA's packages)"},
    {"id": "openvino", "title": "OpenVINO (processor)", "base": "cpu", "minutes": 700, "no_card": True,
     "setup": "about 0.1 GB download, a few minutes to convert the models", "setup_min": 4, "tested": True,
     "fits": "any", "what": "Intel's engine for processors (Intel and AMD): exactly the same detections, so the same cuts.",
     "pip": ["openvino==2026.5.1", "openvino-telemetry==2025.2.0", "onnx==1.24.0", "onnxslim==0.1.101",
             "protobuf==7.37.1", "ml_dtypes==0.7.0"], "gb": 0.1, "host": "pypi.org"},   # 1.35-1.5x on the YOLO models; 10-min stretch of 3272 identical (2026-12-20)
    {"id": "ort_cpu", "title": "ONNX Runtime (processor)", "base": "cpu", "minutes": 885, "no_card": True,
     "setup": "nothing to download, a few minutes to convert the models", "setup_min": 3, "tested": False,
     "fits": "any", "what": "Microsoft's ONNX Runtime on the processor (already part of Bweh).",
     "pip": ["onnx==1.24.0", "onnxslim==0.1.101", "protobuf==7.37.1", "ml_dtypes==0.7.0"], "gb": 0.05,
     "host": "pypi.org", "guess": True},
    {"id": "winml", "title": "Windows ML (AMD / Intel)", "base": "directx", "minutes": 70, "needs_pack": "directx",
     "setup": "a small download; Windows may add the card maker's engine", "setup_min": 5, "tested": False,
     "fits": "dx", "what": "Windows' own AI engine: it picks the card maker's engine (AMD MIGraphX, Intel OpenVINO).",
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
    return v if v in BY_ID and state().get(v, {}).get("status") == "working" else ""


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


def base_now(p):
    """The standard backend this PC runs on now."""
    pk = p["pack"]
    return {"nvidia": "cuda", "amd": "amd", "directx": "directx"}.get(pk, "cpu")


def listing():
    p = pc()
    st = state()
    now = base_now(p)
    act = active()
    rows = []
    for b in BOOSTS:
        if not fits(b, p):
            continue
        if b.get("pack") and p["pack"] and b["pack"] != p["pack"]:
            continue                                   # another speed pack is already the standard here
        if b.get("no_card") and p["pack"]:
            continue                                   # processor boosts: only for PCs without a usable card
        s = st.get(b["id"], {})
        status = s.get("status") or ("working" if b.get("pack") and p["pack"] == b["pack"] else "not installed")
        if b.get("pack") and b["pack"] in p["installed"] and status == "not installed":
            status = "working" if p["pack"] == b["pack"] else "installed"
        why = ""
        if b.get("needs_pack") and p["pack"] != b["needs_pack"]:
            why = f"needs the {BY_ID[b['needs_pack']]['title']} speed-up first"
        elif b.get("second_run") and int(st.get("cut_runs", 0)) < 1:
            why = "offered after your first cut (its setup is long)"
        base = b["base"] if b.get("pack") is None else "cpu"
        rows.append({
            "id": b["id"], "title": b["title"], "what": b["what"], "setup": b["setup"], "long": bool(b.get("long")),
            "tested": bool(b["tested"]), "status": status, "note": s.get("note", ""), "checked": s.get("checked", ""),
            "now_min": BASE[now][0] if now in BASE else BASE["cpu"][0],
            "with_min": s.get("minutes") or b["minutes"], "measured": bool(s.get("minutes")),
            "guess": bool(b.get("guess")) and not s.get("minutes"), "active": act == b["id"] or (
                b.get("pack") is not None and p["pack"] == b["pack"]),
            "base": base, "why_not": why, "pack": b.get("pack") or "",
        })
    return {"pc": p, "now": now, "now_title": BASE_TITLE.get(now, "the processor"), "boosts": rows,
            "cut_runs": int(st.get("cut_runs", 0))}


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
    ref_kw = ({"device": 0, "half": True} if base in ("cuda", "amd") else {"device": "cpu", "half": False})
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
    cur = ACTIVE.read_text(encoding="utf-8").strip() if ACTIVE.exists() else ""
    if bid and bid != cur:
        set_status(bid, status="off", note="switched off by you")
        return
    if cur:
        set_status(cur, status="off", note="switched off by you")
    try:
        ACTIVE.unlink()
    except OSError:
        pass


def on(bid):
    s = state().get(bid, {})
    if BY_ID.get(bid, {}).get("pack") or not folder(bid).is_dir():
        raise RuntimeError("try it first")
    if not s.get("checked"):
        raise RuntimeError("it hasn't passed Bweh's check yet: use Try it")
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
