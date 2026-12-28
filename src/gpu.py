"""Graphics card or not: one place that decides, so Bweh runs on any PC (faster with a graphics card).

    gpu.has_cuda()   True when an NVIDIA GPU + driver is there (nvidia-smi answers). Cached for this process and
                     handed to child processes through BWEH_CUDA. BWEH_CUDA=0 forces the non-NVIDIA path (tests).
    gpu.hw()         ffmpeg decode args: NVIDIA -> ["-hwaccel", "cuda"]; any other Windows graphics card (AMD, Intel)
                     -> ["-hwaccel", "d3d11va"] when a one-frame test decode works; else [] (software decode).
                     BWEH_HWDEC=none forces software decode.
    gpu.torch_gpu()  True when PyTorch can use the card: NVIDIA (CUDA) or AMD (ROCm, also seen as "cuda").
    gpu.dev()        torch device: "cuda" (NVIDIA or AMD), a DirectML device (AMD / Intel, only if the optional torch-directml package
                     is installed in runtime\\), or "cpu".
    gpu.yolo()       ultralytics predict kwargs: GPU 0 (half precision when half()), or the CPU in full precision.
    gpu.half()       True when fp16 is worth using: a card PyTorch can use, unless the speed-up's self-check found that
                     half precision goes wrong on it (FULL in the pack's folder). BWEH_HALF=0 / 1 forces it (tests).
    gpu.dml()        True when the DirectX speed pack is on (ONNX Runtime with DirectML: any DirectX 12 card) and
                     PyTorch can't use the card itself. BWEH_DML=0 switches it off.
    gpu.yolo_model() the YOLO model to use: its DirectX copy (packs\\directx\\models\\<name>.onnx) with dml(), else the .pt.
    gpu.ort_session() an ONNX Runtime session on the card (DirectML first, the processor as a fallback).
    gpu.boost_model() the YOLO model through the active speed boost (boosts.py: OpenVINO, ONNX Runtime, half-precision
                     DirectX, TensorRT for RTX, Windows ML), guarded: any error = the standard model, boost off.
    gpu.describe()   one line for the log / Settings > About.
"""
import os
os.environ["YOLO_AUTOINSTALL"] = "false"     # never let ultralytics pip-install into the app (it tries for .onnx on CUDA)
import shutil
import subprocess

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def every(fps):
    """The ball models learned on about 30 pictures a second: use every how-many-th frame of a video at `fps`.
    1 up to 45 fps, 2 at 50-60 (as always), 4 at 120, 8 at 240 (2026-12-25, DJI Osmo Action at 120 fps: every 2nd
    frame would have made the ball look half as fast as the models know it)."""
    return max(2, int(round(fps / 30))) if fps > 45 else 1


MAX_OUT_FPS = 61.0      # finished videos: YouTube shows 60 at most


def video_rate(path):
    """'60000/1001': a video's frame rate as ffprobe writes it."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return (r.stdout.strip().splitlines() or ["60000/1001"])[0].strip(",") or "60000/1001"


def fps_cap(path):
    """ffmpeg output args for a finished video made from `path`: [] up to 60 fps (nothing changes), else ["-r", ...]."""
    rate, lowered = out_fps(video_rate(path))
    return ["-r", rate] if lowered else []


def out_fps(rate):
    """Frame rate for a finished video from a recording at `rate` ('120000/1001'): the same, or a whole fraction of
    it when it is above 60 (120 -> 60, 240 -> 60). Returns (rate text, True when it was lowered)."""
    num, den = (int(x) for x in (rate.split("/") + ["1"])[:2])
    k = 1
    while den and num / den / k > MAX_OUT_FPS:
        k += 1
    return (f"{num}/{den * k}", True) if k > 1 else (rate, False)


def has_cuda():
    # BWEH_CUDA is a switch (tests, the processor fallback); what was found is kept apart in BWEH_CUDA_SEEN. Until
    # 2026-12-26 both were BWEH_CUDA, so "no NVIDIA card" on an AMD PC also told torch_gpu() to skip AMD's PyTorch.
    v = os.environ.get("BWEH_CUDA") or os.environ.get("BWEH_CUDA_SEEN")
    if v in ("0", "1"):
        return v == "1"
    ok = False
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL,
                               creationflags=_NOWIN)
            ok = r.returncode == 0 and "GPU" in r.stdout
        except Exception:
            ok = False
    os.environ["BWEH_CUDA_SEEN"] = "1" if ok else "0"
    return ok


def _d3d11va_works():
    """Decode one frame of a tiny test video with D3D11VA (Windows' own hardware decoding: AMD, Intel, NVIDIA).
    Cached in BWEH_HWDEC so child processes don't test again."""
    v = os.environ.get("BWEH_HWDEC")
    if v:
        return v == "d3d11va"
    ok = False
    if os.name == "nt" and shutil.which("ffmpeg"):
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                                "testsrc2=size=320x240:rate=5:duration=1", "-c:v", "libx264", "-f", "h264", "-"],
                               capture_output=True, timeout=20, stdin=subprocess.DEVNULL, creationflags=_NOWIN)
            if r.returncode == 0 and r.stdout:
                d = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "d3d11va", "-f", "h264",
                                    "-i", "-", "-frames:v", "1", "-f", "null", "-"], input=r.stdout,
                                   capture_output=True, timeout=20, creationflags=_NOWIN)
                ok = d.returncode == 0 and not d.stderr.strip()
        except Exception:
            ok = False
    os.environ["BWEH_HWDEC"] = "d3d11va" if ok else "none"
    return ok


def hw():
    if os.environ.get("BWEH_HWDEC") == "none":
        return []
    if has_cuda():
        return ["-hwaccel", "cuda"]
    return ["-hwaccel", "d3d11va"] if _d3d11va_works() else []


def torch_gpu():
    """True when PyTorch can use a graphics card: NVIDIA's PyTorch (CUDA) or AMD's (ROCm, which answers through
    torch.cuda too). The processor-only PyTorch a shared copy ships says no until a speed pack is installed
    (speed_pack.py). BWEH_CUDA=0 forces the processor (tests). Cached in BWEH_TGPU for child processes."""
    v = os.environ.get("BWEH_TGPU")
    if v in ("0", "1"):
        return v == "1"
    ok = False
    if os.environ.get("BWEH_CUDA") != "0":
        try:
            import torch
            ok = bool(torch.cuda.is_available())
        except Exception:
            ok = False
    os.environ["BWEH_TGPU"] = "1" if ok else "0"
    return ok


def card_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch_gpu() else ""
    except Exception:
        return ""


def dev():
    if torch_gpu():
        return "cuda"
    if os.environ.get("BWEH_DML", "1") != "0":
        try:
            import torch_directml          # optional (pip install torch-directml): AMD / Intel graphics on Windows
            return torch_directml.device()
        except Exception:
            pass
    return "cpu"


FULL = "full_precision.txt"     # in a pack's folder: its self-check found half precision wrong on this card


def _full_only():
    import sys
    base = os.path.join(sys.prefix, "packs")
    v = os.environ.get("BWEH_PACK", "")
    if v == "none":
        return False
    if not v:
        try:
            with open(os.path.join(base, "active.txt"), encoding="utf-8") as f:
                v = f.read().strip()
        except OSError:
            return False
    return bool(v) and os.path.isfile(os.path.join(base, v, FULL))      # an absolute v stays as it is


def half():
    # 2026-12-28, the first AMD card (RX 9070 XT): full precision matched the processor to 3e-6, half precision was
    # far off in the pose model (0.52; an NVIDIA card: 1e-3). Such a card runs everything in full precision.
    if dev() != "cuda":
        return False
    v = os.environ.get("BWEH_HALF")
    return v == "1" if v in ("0", "1") else not _full_only()


def yolo():
    # ultralytics has no DirectML device: YOLO runs on the card PyTorch sees (NVIDIA or AMD) or on the processor
    return {"device": 0, "half": half()} if torch_gpu() else {"device": "cpu", "half": False}


def describe():
    d = dev()
    name = (f"{card_name() or 'graphics card'} ({'NVIDIA CUDA' if has_cuda() else 'AMD ROCm'})" if d == "cuda"
            else "graphics card (DirectX)" if dml() else "processor" if d == "cpu" else "DirectML (AMD / Intel)")
    dec = {"cuda": "NVIDIA", "d3d11va": "Windows hardware (D3D11VA)"}.get((hw() or ["", "software"])[1], "software")
    return f"AI models: {name} · video decoding: {dec}"


# ---------------------------------------------------------------- DirectX (speed_pack.py "directx")
_DML = None


def dml():
    """The DirectX speed pack is on: ONNX Runtime with DirectML runs the models on any DirectX 12 graphics card
    (AMD and Intel cards AMD's PyTorch doesn't cover; 2026-12-14). Only when PyTorch can't use the card itself."""
    global _DML
    if _DML is None:
        _DML = False
        if os.environ.get("BWEH_DML", "1") != "0" and not torch_gpu():
            try:
                import onnxruntime
                _DML = "DmlExecutionProvider" in onnxruntime.get_available_providers()
            except Exception:
                _DML = False
    return _DML


def batch(n):
    """Frames per model call. DirectX: 2 (BWEH_DML_BATCH), because Windows resets a card that takes more than ~2 s
    on one call (2026-12-14: 32 frames at 1280 px hung the 4060 under DirectML, error 887A0006), and a weaker card
    takes longer per frame. A card in full precision: half of n (32 player frames
    took 5.8 GB instead of 2.7 on 2026-12-28, too much for an 8 GB card with Windows on it). Elsewhere n."""
    if dml():
        return max(1, min(n, int(os.environ.get("BWEH_DML_BATCH", "2"))))
    return max(1, n // 2) if torch_gpu() and not half() else n


def onnx_dir():
    import sys
    v = os.environ.get("BWEH_PACK", "")
    if os.path.isabs(v):                           # a pack being tried before it's switched on (tests, self-check)
        return os.path.join(v, "models")
    return os.path.join(sys.prefix, "packs", "directx", "models")


def onnx_of(name):
    """packs\\directx\\models\\<name>.onnx when dml() and the file is there, else None."""
    if not dml():
        return None
    p = os.path.join(onnx_dir(), name + ".onnx")
    return p if os.path.isfile(p) else None


def dml_device():
    """Which DirectX card: the fastest one the self-check found (packs\\directx\\models\\device.txt; the main PC's
    built-in AMD graphics was slower than its processor, its RTX 4060 13x faster), else Windows' first."""
    try:
        with open(os.path.join(onnx_dir(), "device.txt"), encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 0


def _dml_providers(device=None):
    return [("DmlExecutionProvider", {"device_id": dml_device() if device is None else device}), "CPUExecutionProvider"]


def ort_session(path, device=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_mem_pattern = False                  # DirectML wants these two (ONNX Runtime's DirectML notes)
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 3                      # no warnings in the job log
    return ort.InferenceSession(path, so, providers=_dml_providers(device))


_PATCHED = False


def _patch_ort():
    """ultralytics opens ONNX models on the processor unless it sees CUDA: open them on the card instead."""
    global _PATCHED
    if _PATCHED:
        return
    import onnxruntime as ort
    real = getattr(ort, "_bweh_real_session", ort.InferenceSession)
    ort._bweh_real_session = real

    def session(path, sess_options=None, providers=None, **k):
        so = sess_options or ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return real(path, so, providers=_dml_providers(), **k)
    ort.InferenceSession = session
    _PATCHED = True


def yolo_model(path, task=None):
    """YOLO(path), or its DirectX copy with the DirectX pack on (same answers: within 0.3 px on 3272)."""
    from ultralytics import YOLO
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    import trt_yolo
    try:
        if trt_yolo.wants(stem):                 # TensorRT (BWEH_TRT=<engine folder>, or the "tensorrt" boost)
            return trt_yolo.TrtYolo(path, stem)
    except Exception as ex:  # noqa: BLE001       (an engine that won't load: the standard model)
        if not os.environ.get("BWEH_TRT"):
            import boosts
            boosts.fail("tensorrt", ex)
    b = boost_model(path, stem, task)
    if b is not None:
        return b
    o = onnx_of(stem)
    if o:
        _patch_ort()
        return YOLO(o, task=task or ("pose" if "pose" in stem else "detect"))
    return YOLO(str(path))


# ---------------------------------------------------------------- speed boosts (boosts.py)
class _Guarded:
    """A boosted YOLO model: on any error the boost is switched off (boosts.fail) and this match carries on with the
    standard model."""
    # Most frames per call an engine takes (TensorRT for RTX: its size range below; people.py sends 32 at a time)
    MAX_BATCH = {"trt_rtx": 16}

    def __init__(self, bid, model, path, task):
        self.bid, self.m, self.path, self.task, self.std = bid, model, path, task, None

    def predict(self, *a, **k):
        if self.std is None:
            try:
                n = self.MAX_BATCH.get(self.bid)
                if n and a and isinstance(a[0], (list, tuple)) and len(a[0]) > n:
                    out = []
                    for i in range(0, len(a[0]), n):
                        out += self.m.predict(list(a[0][i:i + n]), *a[1:], **k)
                    return out
                return self.m.predict(*a, **k)
            except Exception as ex:  # noqa: BLE001
                import boosts
                boosts.fail(self.bid, ex)
                self.std = yolo_model(self.path, self.task)
        return self.std.predict(*a, **k)

    def __getattr__(self, name):
        return getattr(self.std or self.m, name)


def _ep_options(so, bid, folder):
    """ONNX Runtime plugin engines (TensorRT for RTX, Windows ML): register them and put the best device first."""
    import glob
    import onnxruntime as ort
    if bid == "winml":                          # Windows ML: the card maker's engines Windows already fetched
        try:                                    # (boosts.setup asked Windows for them; a cut never waits on one)
            import windowsml
            cat = windowsml.EpCatalog()
            for ep in cat.find_all_providers():
                try:
                    if int(ep.ready_state) == int(windowsml.EpReadyState.Ready) and ep.library_path:
                        ort.register_execution_provider_library(ep.name, ep.library_path)
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass
    else:
        for dll in glob.glob(os.path.join(folder, "**", "*nv_tensorrt_rtx*.dll"), recursive=True):
            try:
                ort.register_execution_provider_library("NvTensorRTRTXExecutionProvider", dll)
                break
            except Exception:  # noqa: BLE001
                continue
    prefer = (["NvTensorRTRTXExecutionProvider"] if bid == "trt_rtx" else
              ["MIGraphXExecutionProvider", "OpenVINOExecutionProvider", "VitisAIExecutionProvider",
               "NvTensorRTRTXExecutionProvider", "QNNExecutionProvider"])
    devs = [d for d in ort.get_ep_devices() if d.ep_name in prefer]
    devs.sort(key=lambda d: prefer.index(d.ep_name))
    if not devs:
        raise RuntimeError("no " + ("TensorRT for RTX" if bid == "trt_rtx" else "card maker's") + " engine found")
    opts = {}
    if devs[0].ep_name == "NvTensorRTRTXExecutionProvider":     # size range for our variable-size images
        opts = {"nv_profile_min_shapes": "images:1x3x320x320", "nv_profile_opt_shapes": "images:8x3x736x1280",
                "nv_profile_max_shapes": "images:16x3x1088x2560"}
    so.add_provider_for_devices([devs[0]], opts)
    return devs[0].ep_name


_EP_PATCHED = None


def _patch_ort_boost(bid, folder):
    global _EP_PATCHED
    if _EP_PATCHED == bid:
        return
    import onnxruntime as ort
    real = getattr(ort, "_bweh_real_session", ort.InferenceSession)
    ort._bweh_real_session = real

    def session(path, sess_options=None, providers=None, **k):
        so = sess_options or ort.SessionOptions()
        so.log_severity_level = 3
        if bid == "ort_cpu":
            return real(path, so, providers=["CPUExecutionProvider"], **k)
        _ep_options(so, bid, folder)
        s = real(path, so, **k)
        # 2026-12-23: on an error ONNX Runtime quietly carries on on the processor (hours instead of minutes, and no
        # error for _Guarded to see). Off: the error reaches _Guarded, which goes back to the standard model.
        s.disable_fallback()
        return s
    ort.InferenceSession = session
    _EP_PATCHED = bid


def boost_model(path, stem, task=None):
    """The YOLO model through the active speed boost, or None (no boost on, or this model isn't converted)."""
    try:
        import boosts
        bid = boosts.active()
    except Exception:  # noqa: BLE001
        return None
    if bid not in ("openvino",) + tuple(getattr(boosts, "ONNX_BOOSTS", ())):
        return None
    from ultralytics import YOLO
    d = boosts.folder(bid) / "models"
    task = task or ("pose" if "pose" in stem else "detect")
    try:
        if bid == "openvino":
            p = d / f"{stem}_openvino_model"
            if not p.is_dir():
                return None
            m = YOLO(str(p), task=task)
        else:
            p = d / f"{stem}.onnx"
            if not p.is_file():
                return None
            _patch_ort_boost(bid, str(boosts.folder(bid)))
            m = YOLO(str(p), task=task)
    except Exception as ex:  # noqa: BLE001
        boosts.fail(bid, ex)
        return None
    return _Guarded(bid, m, path, task)
