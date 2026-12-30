"""Speed packs: the graphics-card version of PyTorch for this PC, installed beside the app (docs/speed_packs.md).

A shared copy ships PyTorch for the processor only (small download). The first time it starts, the app looks at the
PC's graphics card and offers the matching download:
    nvidia   NVIDIA card: PyTorch 2.6.0 + CUDA 12.4 from download.pytorch.org (the version the main PC runs)
    amd      AMD card on AMD's PyTorch-for-Windows list: PyTorch 2.15.0 + ROCm 10.2.0 from
             stable.repo.amd.com, only the parts for that card's chip (amd_pip)
    directx  any other DirectX 12 card (older AMD, Intel): ONNX Runtime with DirectML from pypi.org (~0.1 GB); the
             app then converts its networks to ONNX on this PC (export) into runtime\\packs\\directx\\models
             (2026-12-14; same answers within 0.3 px / 1e-5 on the main PC; gpu.yolo_model, ballnet.OnnxNet).

    python speed_pack.py detect          -> JSON: cards, the suggested pack, what is installed / active
    python speed_pack.py install KIND    -> download into runtime\\packs\\KIND.new, self-check, switch it on
    python speed_pack.py check           -> the self-check alone (in this Python, with whatever pack is active)
    python speed_pack.py check DIR       -> the DirectX self-check on the converted models in DIR
    python speed_pack.py export DIR      -> convert the networks to ONNX in DIR (DirectX pack)
    python speed_pack.py off             -> back to the processor (the pack stays on disk)
    python speed_pack.py remove KIND     -> delete a pack

How a pack is switched on: runtime\\packs\\active.txt names it, and runtime\\Lib\\site-packages\\sitecustomize.py
(written by ensure_hook) puts that folder first on sys.path in every Python the app starts. BWEH_PACK=none turns
it off for one process, BWEH_PACK=<folder> tries a pack that isn't switched on yet (the self-check does that).
Why a separate folder: a failed or half download can never break the working app, and removing a pack is deleting
one folder.

Tests: BWEH_FAKE_GPU="AMD Radeon RX 9070 XT" (or "none", or several names joined by ";") pretends to have that card.
Progress lines for the job card: "STEP: ...", "PROGRESS: done/total (in gigabytes) downloaded"; a failure prints "ERROR: ...".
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
RUNTIME = ROOT / "runtime"
PACKS = RUNTIME / "packs"
ACTIVE = PACKS / "active.txt"
_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

PACK = {
    "nvidia": {
        "title": "NVIDIA graphics card",
        "gb": 2.5, "host": "download.pytorch.org",
        "pip": ["torch==2.6.0+cu124", "torchvision==0.21.0+cu124",
                "--index-url", "https://download.pytorch.org/whl/cu124"],
        "maker": "PyTorch, built for NVIDIA cards",
        "help": "Your NVIDIA graphics driver should be recent. Bweh doesn't install drivers: if yours is old, "
                "update it first with the NVIDIA app or from nvidia.com.",
    },
    "amd": {
        "title": "AMD Radeon graphics card",
        "gb": 2.0, "host": "stable.repo.amd.com", "ver": "2.15.0+rocm10.2.0",
        "pip": [],                                             # depends on the card: amd_pip()
        "maker": "PyTorch, built by AMD for Radeon cards",
        "help": "Your AMD graphics driver should be recent: AMD made this version for Windows 11 and driver 26.11.2 or "
                "so. Bweh doesn't install drivers: if yours is older, update it first with AMD Software: Adrenalin "
                "Edition (amd.com).",
    },
    "directx": {
        "title": "graphics card (DirectX)",
        "gb": 0.1, "host": "pypi.org",
        "pip": ["onnxruntime-directml==1.24.4", "onnx==1.23.2", "onnxslim==0.1.99", "ml_dtypes==0.7.0",
                "colorama==0.4.6"],
        "maker": "ONNX Runtime with DirectML, Microsoft's engine for any DirectX 12 card",
        "help": "Your graphics driver should be recent (Windows Update or the card maker's app). The download is "
                "small; the app then converts its AI models for your card, which takes a few minutes.",
        "promise": "cutting is several times faster than on the processor (how much depends on the card)",
    },
}
# DirectX (2026-12-14): the models Bweh converts for ONNX Runtime + DirectML after the download (src-relative)
DX_MODELS = [SRC / "yolov8m.pt", ROOT / "work" / "thirdparty" / "artifacts" / "pose" / "yolo11m-pose.pt",
             ROOT / "work" / "models" / "yolo11x-pose.pt"]
# AMD's list for PyTorch on Windows (ROCm 10.2.0, 2026-12-28), desktop cards: the chip name AMD's downloads go by.
# Laptop chips (RX 7600M, 7700S, ...) aren't on it. Until 2026-12-28 Bweh used ROCm 7.2.1 from repo.radeon.com, where
# AMD stopped adding versions in March 2026.
AMD_GFX = [("gfx1201", r"RX\s*9070|PRO\s*R9700"), ("gfx1200", r"RX\s*90[56]0"),
           ("gfx1100", r"RX\s*7900\s*(XTX?|GRE)|PRO\s*W7[89]00"), ("gfx1101", r"RX\s*7[78]00|PRO\s*W7700"),
           ("gfx1102", r"RX\s*7600")]


def amd_gfx(name):
    """The AMD chip ("gfx1201") of a card AMD's PyTorch runs on, or "". BWEH_AMD_GFX: tests on another Radeon."""
    if os.environ.get("BWEH_AMD_GFX"):
        return os.environ["BWEH_AMD_GFX"]
    return next((g for g, pat in AMD_GFX if re.search(rf"(?:{pat})(?![\dMS])", name, re.I)), "")


def amd_pip(gfx):
    """pip's list for one chip. Without the two device packages for torch and torchvision a cut fails on real pictures
    ("invalid device function") although the networks themselves run."""
    ver, tv, rocm = PACK["amd"]["ver"], "0.29.2+rocm10.2.0", "10.2.0"
    fam = "gfx12-0" if gfx.startswith("gfx120") else "gfx110x" if gfx.startswith("gfx110") else ""
    return ([f"torch=={ver}", f"amd-torch-device-{gfx}=={ver}"] + ([f"amd-torch-device-{fam}=={ver}"] if fam else [])
            + [f"torchvision=={tv}", f"amd-torchvision-device-{gfx}=={tv}", f"rocm=={rocm}", f"rocm-sdk-core=={rocm}",
               f"rocm-sdk-libraries=={rocm}", f"rocm-sdk-device-{gfx}=={rocm}", "rocm-bootstrap==0.3.0", "sympy==1.14.0",
               "--index-url", "https://stable.repo.amd.com/rocm/whl-next/"])


SITECUSTOMIZE = '''# Bweh: put the active speed pack (graphics-card PyTorch) and speed boost first on the import path. Written by src/speed_pack.py.
import os, sys
def _bweh_pack():
    base = os.path.join(sys.prefix, "packs")
    v = os.environ.get("BWEH_PACK", "")
    if v == "none":
        return
    if not v:
        try:
            with open(os.path.join(base, "active.txt"), encoding="utf-8") as f:
                v = f.read().strip()
        except OSError:
            return
    d = v if os.path.isabs(v) else os.path.join(base, v)
    if v and os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)
        try:                              # AMD: only the card the pack is for (not the Radeon built into the processor)
            with open(os.path.join(d, "hip_device.txt"), encoding="utf-8") as f:
                os.environ.setdefault("HIP_VISIBLE_DEVICES", f.read().strip())
        except OSError:
            pass
def _bweh_boost():
    # a speed boost (boosts.py) goes before the pack: boost.txt names it, BWEH_BOOST=none / <id> overrides
    base = os.path.join(sys.prefix, "packs")
    v = os.environ.get("BWEH_BOOST", "")
    if v == "none":
        return
    if not v:
        try:
            with open(os.path.join(base, "boost.txt"), encoding="utf-8") as f:
                v = f.read().strip()
        except OSError:
            return
    d = os.path.join(base, v)
    if v and v.isidentifier() and os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)
_bweh_pack()
_bweh_boost()
'''


def say(kind, text):
    print(f"{kind}: {text}", flush=True)


def ensure_hook():
    """Write runtime\\Lib\\site-packages\\sitecustomize.py if it's missing or old. Harmless when no pack is active."""
    f = RUNTIME / "Lib" / "site-packages" / "sitecustomize.py"
    try:
        if f.parent.is_dir() and (not f.exists() or f.read_text(encoding="utf-8") != SITECUSTOMIZE):
            f.write_text(SITECUSTOMIZE, encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- what's in this PC
def cards():
    """Names of the graphics cards Windows knows about (built-in graphics included)."""
    fake = os.environ.get("BWEH_FAKE_GPU")
    if fake is not None:
        return [] if fake.strip().lower() in ("", "none") else [c.strip() for c in fake.split(";") if c.strip()]
    if os.name != "nt":
        return []
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"],
                           capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL, creationflags=_NOWIN)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        return []


def suggest(names):
    """(pack kind or None, the card it's for, plain-words note)."""
    for n in names:
        if "nvidia" in n.lower():
            # the NVIDIA pack's PyTorch (cu124) isn't built for the RTX 50 chips: DirectX works on any card (2026-12-29)
            return "directx" if re.search(r"RTX\s*50[5-9]0|blackwell", n, re.I) else "nvidia", n, ""
    for n in names:
        if amd_gfx(n):
            return "amd", n, ""
    for n in names:
        if re.search(r"\bamd\b|radeon|intel", n, re.I) and not re.search(r"microsoft|basic display|virtual", n, re.I):
            return "directx", n, ""
    return None, "", "No graphics card found that can speed up the AI models, so the processor does the work."


def outdated(kind):
    """A pack on the disk that an older Bweh downloaded, for which there's a newer version now (AMD, 2026-12-28)."""
    ver = PACK.get(kind, {}).get("ver")
    if not ver or not (PACKS / kind).is_dir():
        return False
    try:
        return (PACKS / kind / "version.txt").read_text(encoding="utf-8").strip() != ver
    except OSError:
        return True


def old_result(kind, st):
    """This boosts.json note is about an older version of the pack than the one offered now, so a failure then says nothing
    about the new one (2026-12-28: a Radeon owner whose first try failed was never offered the fixed pack)."""
    ver = PACK.get(kind or "", {}).get("ver")
    return bool(ver) and st.get("ver") != ver


def installed():
    """Packs on the disk; an outdated one counts only while it's in use (else it is downloaded again)."""
    return sorted(p.name for p in PACKS.iterdir() if p.is_dir() and not p.name.endswith((".new", ".old"))
                  and (not outdated(p.name) or p.name == active())) if PACKS.is_dir() else []


def active():
    try:
        v = ACTIVE.read_text(encoding="utf-8").strip()
        return v if (PACKS / v).is_dir() else ""
    except OSError:
        return ""


def detect():
    names = cards()
    kind, card, note = suggest(names)
    return {"cards": names, "suggest": kind, "card": card, "note": note, "installed": installed(), "active": active(),
            "gb": PACK[kind]["gb"] if kind else 0, "host": PACK[kind]["host"] if kind else "",
            "title": PACK[kind]["title"] if kind else ""}


# ---------------------------------------------------------------- self-check
def check():
    """Run the app's own networks on the same input on the graphics card and on the processor: the answers must
    agree in full precision. If only half precision (faster) is off, prints 'HALF OFF' and the pack runs in full
    precision (gpu.half). Prints 'CHECK OK <card> <speed-up>' or raises. Uses whatever PyTorch this Python imports (the pack)."""
    import torch
    print(f"PyTorch {torch.__version__} from {Path(torch.__file__).parent.parent}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch can't see the graphics card (is the graphics driver up to date?)")
    card = torch.cuda.get_device_name(0)
    print(f"graphics card: {card}", flush=True)
    from ultralytics import YOLO
    torch.manual_seed(0)
    nets = []
    for w in (SRC / "yolov8m.pt", ROOT / "work" / "thirdparty" / "artifacts" / "pose" / "yolo11m-pose.pt"):
        if w.exists():
            nets.append((w.stem, YOLO(str(w)).model.float().eval(), torch.rand(1, 3, 640, 640)))
    try:
        sys.path.insert(0, str(SRC))
        import ballnet
        W, H = ballnet.net_size(0.5)
        nets.append(("ball (WASB)", ballnet.load(dev="cpu").float().eval(), torch.rand(4, 9, H, W)))
    except Exception as ex:  # noqa: BLE001
        print(f"  (ball network skipped: {ex})", flush=True)
    if not nets:
        raise RuntimeError("no model files found to check with")

    def first(y):
        while isinstance(y, (list, tuple, dict)):
            y = y[0] if not isinstance(y, dict) else next(iter(y.values()))
        return y.float().cpu()

    speed, half_ok = None, True
    for name, m, x in nets:
        with torch.no_grad():
            ref = first(m(x))
            m.to("cuda")
            g32 = first(m(x.to("cuda")))
            m.half()
            g16 = first(m(x.to("cuda").half()))
            scale = float(ref.abs().max()) or 1.0
            e32, e16 = float((g32 - ref).abs().max()) / scale, float((g16 - ref).abs().max()) / scale
            print(f"  {name}: difference card vs processor {e32:.1e} (full precision), {e16:.1e} (half)", flush=True)
            if not e32 < 2e-2 or not torch.isfinite(g32).all():
                raise RuntimeError(f"{name} gives different answers on the graphics card ({e32:.1e}), so it isn't "
                                   "safe to use")
            if not e16 < 6e-2 or not torch.isfinite(g16).all():
                half_ok = False
            if speed is None:                              # rough speed-up on the first network
                m.float().cpu()
                t = time.time(); m(x); m(x); tc = (time.time() - t) / 2
                m.to("cuda")
                xg = x.to("cuda")
                m(xg); torch.cuda.synchronize()
                t = time.time()
                for _ in range(10):
                    m(xg)
                torch.cuda.synchronize()
                speed = tc / max((time.time() - t) / 10, 1e-6)
            m.cpu()
    half_ok = _check_pictures(half_ok)
    if not half_ok:
        print("HALF OFF: half precision gives different answers on this card, so Bweh uses full precision on it "
              "(right, a little slower)", flush=True)
    print(f"CHECK OK {card} | about {speed:.0f}x faster than the processor", flush=True)
    return card, speed


def _check_pictures(half):
    """Real pictures through the whole detector, at a cut's image and batch size (2026-12-28: the check above passed on
    a Radeon while every real picture failed, a part of torchvision was missing). The boxes must match the processor's.
    -> half precision still fine? Raises when full precision fails too."""
    import boosts
    import torch
    from ultralytics import YOLO
    pics = boosts._sample_frames(8, (720, 1280))
    if not pics:
        raise RuntimeError("no sample pictures to check with")
    for stem, n, kw in (("yolov8m", 32, {"classes": [0], "conf": 0.15}), ("yolo11m-pose", 8, {"conf": 0.25})):
        w = boosts.YMODELS[stem]
        if not w.exists():
            continue

        def go(**d):
            m = YOLO(str(w))
            k = n if d["half"] or d["device"] == "cpu" else n // 2           # as gpu.batch
            fr = pics if d["device"] == "cpu" else (pics * (n // len(pics)))[:k]
            return [boosts._boxes([r])[0] for r in m.predict(fr, imgsz=1280, verbose=False, **kw, **d)]
        ref = go(device="cpu", half=False)
        if not sum(map(len, ref)):
            raise RuntimeError(f"{stem} found nobody in the sample pictures")
        for h in ([True, False] if half else [False]):
            got = go(device=0, half=h)
            ok, a, b, px = boosts.compare((ref * (len(got) // len(ref) + 1))[:len(got)], got)
            print(f"  {stem}, pictures: processor {a}, card {b} found, {px:.2f} px apart ({'half' if h else 'full'})",
                  flush=True)
            if ok:
                break
            half = False
        if not ok:
            raise RuntimeError(f"{stem} finds different players on the graphics card ({b} instead of {a}), so it isn't "
                               "safe to use")
        torch.cuda.empty_cache()
    return half


def pick(gfx):
    """Print which AMD card to use ('DEVICE n'): the one with this chip, else the one with the most memory."""
    import torch
    d = [(torch.cuda.get_device_properties(i), i) for i in range(torch.cuda.device_count())]
    for p, i in d:
        print(f"  AMD card {i}: {p.name}, {getattr(p, 'gcnArchName', '')}, {p.total_memory / 1e9:.0f} GB", flush=True)
    if not d:
        raise RuntimeError("PyTorch can't see the graphics card (is the graphics driver up to date?)")
    print("DEVICE", max(d, key=lambda x: (str(getattr(x[0], "gcnArchName", "")).startswith(gfx), x[0].total_memory))[1])


def export(dest):
    """DirectX pack: convert the app's networks to ONNX in dest (the pack's models folder). Runs with the pack on
    the import path (it brings the onnx converter)."""
    os.environ["YOLO_AUTOINSTALL"] = "false"       # never let ultralytics pip-install anything
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    for w in DX_MODELS:
        if not w.exists():
            continue
        tmp = dest / w.name
        shutil.copy2(w, tmp)
        say("STEP", f"Converting {w.stem} for your graphics card")
        YOLO(str(tmp)).export(format="onnx", dynamic=True, simplify=True, opset=17, half=False, device="cpu")
        tmp.unlink()
    try:
        import torch
        sys.path.insert(0, str(SRC))
        import ballnet
        m0 = ballnet.load(dev="cpu").float().eval()

        class One(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(x)[0]
        W, H = ballnet.net_size(1 / 3)
        say("STEP", "Converting the ball tracker for your graphics card")
        torch.onnx.export(One(m0).eval(), torch.rand(2, 9, H, W), str(dest / "wasb.onnx"), opset_version=17,
                          input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "n", 2: "h", 3: "w"},
                                                                               "y": {0: "n"}}, dynamo=False)
    except Exception as ex:  # noqa: BLE001
        print(f"  (ball tracker not converted: {ex})", flush=True)
    if not list(dest.glob("*.onnx")):
        raise RuntimeError("no model could be converted")


def check_dx(models):
    """DirectX pack: each converted network on the card (DirectML) vs PyTorch on the processor, same input."""
    import numpy as np
    import onnxruntime as ort
    import torch
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectX (DirectML) isn't available on this PC")
    sys.path.insert(0, str(SRC))
    import gpu
    from ultralytics import YOLO
    models = Path(models)
    torch.manual_seed(0)
    card = suggest(cards())[1] or "graphics card"
    # which card: time each DirectX adapter on the ball network (or the first model) and keep the fastest
    probe = models / "wasb.onnx" if (models / "wasb.onnx").exists() else next(iter(sorted(models.glob("*.onnx"))), None)
    if probe is None:
        raise RuntimeError("no converted model found to check with")
    shape = [1, 9, 352, 640] if probe.stem == "wasb" else [1, 3, 640, 640]
    xp = np.random.rand(*shape).astype(np.float32)
    best = None
    for d in range(4):
        try:
            s = gpu.ort_session(str(probe), device=d)
            if s.get_providers()[0] != "DmlExecutionProvider":
                continue
            s.run(None, {s.get_inputs()[0].name: xp})
            t = time.time()
            for _ in range(3):
                s.run(None, {s.get_inputs()[0].name: xp})
            dt = (time.time() - t) / 3
            print(f"  DirectX card {d}: {dt * 1000:.0f} ms", flush=True)
            if best is None or dt < best[1]:
                best = (d, dt)
        except Exception:  # noqa: BLE001
            continue
    if best is None:
        raise RuntimeError("DirectX didn't start on any graphics card")
    (models / "device.txt").write_text(str(best[0]), encoding="utf-8")
    speed = None
    for o in sorted(models.glob("*.onnx")):
        if o.stem == "wasb":
            import ballnet
            W, H = ballnet.net_size(1 / 3)
            m, x = ballnet.load(dev="cpu").float().eval(), torch.rand(1, 9, H, W)
            ref = lambda: m(x)[0]                                        # noqa: E731
        else:
            w = next((p for p in DX_MODELS if p.stem == o.stem), None)
            if not w or not w.exists():
                continue
            m, x = YOLO(str(w)).model.float().eval(), torch.rand(1, 3, 640, 640)
            ref = lambda: m(x)[0]                                        # noqa: E731
        s = gpu.ort_session(str(o), device=best[0])
        if s.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectX didn't start on the graphics card")
        with torch.no_grad():
            r = ref().float().numpy()
        y = s.run(None, {s.get_inputs()[0].name: x.numpy()})[0]
        e = float(np.abs(y - r).max()) / (float(np.abs(r).max()) or 1.0)
        print(f"  {o.stem}: difference card vs processor {e:.1e}", flush=True)
        if not e < 2e-2 or not np.isfinite(y).all():
            raise RuntimeError(f"{o.stem} gives different answers on the graphics card ({e:.1e}), so it isn't safe "
                               "to use")
        if speed is None:
            t = time.time(); m(x); m(x); tc = (time.time() - t) / 2
            s.run(None, {s.get_inputs()[0].name: x.numpy()})
            t = time.time()
            for _ in range(5):
                s.run(None, {s.get_inputs()[0].name: x.numpy()})
            speed = tc / max((time.time() - t) / 5, 1e-6)
    if speed is None:
        raise RuntimeError("no converted model found to check with")
    if speed < 1.5:
        raise RuntimeError(f"your graphics card isn't faster than the processor here (about {speed:.1f}x), so the "
                           "app keeps using the processor")
    print(f"CHECK OK {card} (DirectX) | about {speed:.0f}x faster than the processor", flush=True)


# ---------------------------------------------------------------- install / switch
def _pip(args, total_gb):
    cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-input", "install", "--no-deps",
           "--no-compile", "--progress-bar", "raw"] + args
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         stdin=subprocess.DEVNULL, env=dict(os.environ, BWEH_PACK="none"))
    base, prev_a, prev_b, last, tail = 0, 0, 0, 0.0, []
    for line in p.stdout:
        t = line.strip()
        m = re.match(r"Progress (\d+) of (\d+)", t)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a < prev_a:                                     # pip moved on to the next file
                base += prev_b
            prev_a, prev_b = a, b
            cur = (base + a) / 2**30
            if time.time() - last > 1.5:
                last = time.time()
                say("PROGRESS", f"{cur:.1f}/{max(total_gb, cur):.1f} GB downloaded")
            continue
        if t:
            print(t, flush=True)
            tail = (tail + [t])[-15:]
    if p.wait() != 0:
        text = "\n".join(tail)
        if re.search(r"NewConnectionError|getaddrinfo|from versions: none|ConnectTimeout|Max retries|ReadTimeout", text):
            raise RuntimeError("the download failed: the download site couldn't be reached. Check the internet connection "
                               "and try again")
        why = next((t for t in reversed(tail) if t.startswith("ERROR")), tail[-1] if tail else "no answer")
        raise RuntimeError(f"the download failed: {why[:300]}")


def _note(kind, **kw):
    """Tell the Speed boosts window how it went (boosts.json)."""
    try:
        import boosts
        boosts.set_status(kind, **kw, ver=PACK.get(kind, {}).get("ver", ""))
    except Exception:  # noqa: BLE001
        pass


def why_failed(kind, out, err):
    """Plain words for a failed self-check: its own reason. The driver is only brought up when the card wasn't seen
    (2026-12-28: a friend with the newest driver was told it had to be newer)."""
    why = next((ln[len("ERROR:"):].strip() for ln in reversed(out.splitlines()) if ln.startswith("ERROR:")), "")
    why = why or (err.strip().splitlines() or ["no answer"])[-1]
    text = f"the self-check failed, so the app keeps using the processor: {why[:300].rstrip('.')}."
    seen = "graphics card: " in out or "DirectX card " in out
    return text if seen else f"{text} {PACK[kind]['help']}"


def install(kind):
    if kind not in PACK:
        raise RuntimeError(f"unknown pack {kind!r}")
    try:
        ok = _install(kind)
    except Exception as ex:
        _note(kind, status="off", note=str(ex).splitlines()[0][:300])
        raise
    m = re.search(r"about (\d+)x", ok)
    _note(kind, status="working", note="", checked=time.strftime("%Y-%m-%d"),
          speed=int(m.group(1)) if m else None)


def _install(kind):
    ensure_hook()
    PACKS.mkdir(parents=True, exist_ok=True)
    new, final, old = PACKS / f"{kind}.new", PACKS / kind, PACKS / f"{kind}.old"
    shutil.rmtree(new, ignore_errors=True)
    if final.exists():
        # set aside before the download: an open Bweh still using it holds its files, and finding that out after 2 GB
        # wasted the download and left half a pack (2026-12-28)
        shutil.rmtree(old, ignore_errors=True)
        try:
            final.rename(old)
        except OSError:
            raise RuntimeError("the old version is still in use. Restart Bweh, then add it again") from None
    try:
        return _install_new(kind, new, final)
    except BaseException:
        if old.exists() and not final.exists():
            old.rename(final)
        raise
    finally:
        if final.exists():
            shutil.rmtree(old, ignore_errors=True)


def _install_new(kind, new, final):
    free = shutil.disk_usage(PACKS).free / 1e9
    if free < PACK[kind]["gb"] * 3:
        raise RuntimeError(f"not enough free disk space: about {PACK[kind]['gb'] * 3:.0f} GB needed, {free:.0f} GB free")
    say("STEP", f"Downloading the {PACK[kind]['title']} speed-up from {PACK[kind]['host']}")
    gfx = next((g for g in map(amd_gfx, cards()) if g), "") if kind == "amd" else ""
    if kind == "amd" and not gfx:
        raise RuntimeError("AMD's PyTorch doesn't support this graphics card")
    _pip(["--target", str(new)] + (amd_pip(gfx) if gfx else PACK[kind]["pip"]), PACK[kind]["gb"])
    if PACK[kind].get("ver"):
        (new / "version.txt").write_text(PACK[kind]["ver"], encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("BWEH_TGPU", "BWEH_CUDA", "BWEH_HALF", "HIP_VISIBLE_DEVICES")}
    env |= {"BWEH_PACK": str(new), "BWEH_BOOST": "none"}
    if gfx:
        r = subprocess.run([sys.executable, "-u", str(SRC / "speed_pack.py"), "pick", gfx], cwd=str(SRC),
                           capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, env=env,
                           timeout=60 * 60)
        print(r.stdout.strip(), flush=True)
        n = re.search(r"^DEVICE (\d+)", r.stdout, re.M)
        if n:                                      # none: the self-check below says what's wrong
            (new / "hip_device.txt").write_text(n.group(1), encoding="utf-8")
    if kind == "directx":
        r = subprocess.run([sys.executable, "-u", str(SRC / "speed_pack.py"), "export", str(new / "models")],
                           cwd=str(SRC), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                           stdin=subprocess.DEVNULL, env=env)
        for ln in r.stdout.splitlines():
            if ln.startswith(("STEP:", "  (")):
                print(ln, flush=True)
        if r.returncode != 0:
            shutil.rmtree(new, ignore_errors=True)
            raise RuntimeError("converting the models failed, so the app keeps using the processor. "
                               f"({(r.stdout.strip().splitlines() or ['no answer'])[-1][:300]})")
    say("STEP", "Checking that it gives the same answers as the processor (can take 15 minutes the first time)")
    try:                                               # a stuck driver never answers, and every cut waited behind it
        r = subprocess.run([sys.executable, "-u", str(SRC / "speed_pack.py"), "check"]
                           + ([str(new / "models")] if kind == "directx" else []), cwd=str(SRC),
                           capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=60 * 60,
                           env=env | ({"BWEH_CUDA": "0", "BWEH_TGPU": "0"} if kind == "directx" else {}))
    except subprocess.TimeoutExpired:
        shutil.rmtree(new, ignore_errors=True)
        raise RuntimeError("the self-check didn't finish in an hour, so the app keeps using the processor. Restart the PC "
                           "and try again") from None
    print(r.stdout.strip(), flush=True)
    ok = [ln for ln in r.stdout.splitlines() if ln.startswith("CHECK OK")]
    if r.returncode != 0 or not ok:
        shutil.rmtree(new, ignore_errors=True)
        raise RuntimeError(why_failed(kind, r.stdout, r.stderr))
    if any(ln.startswith("HALF OFF") for ln in r.stdout.splitlines()):
        import gpu
        (new / gpu.FULL).write_text("half precision failed the self-check on this card\n", encoding="utf-8")
    new.rename(final)
    ACTIVE.write_text(kind, encoding="utf-8")
    print("RESULT " + json.dumps({"pack": kind, "check": ok[-1][len("CHECK OK "):]}), flush=True)
    say("STEP", "Done: restart Bweh to use it")
    return ok[-1]


def on(kind):
    """Switch a pack that is already on the disk back on."""
    if kind not in PACK or not (PACKS / kind).is_dir() or outdated(kind):
        raise RuntimeError("it isn't on this PC any more: download it again")
    ACTIVE.write_text(kind, encoding="utf-8")
    _note(kind, status="working", note="")


def off():
    try:
        ACTIVE.unlink()
    except OSError:
        pass


def remove(kind):
    if active() == kind:
        off()
    shutil.rmtree(PACKS / kind, ignore_errors=True)


def main(argv):
    try:
        if not argv or argv[0] == "detect":
            print(json.dumps(detect(), indent=1))
        elif argv[0] == "install" and len(argv) > 1:
            install(argv[1])
        elif argv[0] == "check":
            check_dx(argv[1]) if len(argv) > 1 else check()
        elif argv[0] == "pick" and len(argv) > 1:
            pick(argv[1])
        elif argv[0] == "export" and len(argv) > 1:
            export(argv[1])
        elif argv[0] == "off":
            off()
        elif argv[0] == "remove" and len(argv) > 1:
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
