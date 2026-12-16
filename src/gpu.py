"""Graphics card or not: one place that decides, so Bweh runs on any PC (faster with a graphics card).

    gpu.has_cuda()   True when an NVIDIA GPU + driver is there (nvidia-smi answers). Cached for this process and
                     handed to child processes through BWEH_CUDA. BWEH_CUDA=0 forces the non-NVIDIA path (tests).
    gpu.hw()         ffmpeg decode args: NVIDIA -> ["-hwaccel", "cuda"]; any other Windows graphics card (AMD, Intel)
                     -> ["-hwaccel", "d3d11va"] when a one-frame test decode works; else [] (software decode).
                     BWEH_HWDEC=none forces software decode.
    gpu.torch_gpu()  True when PyTorch can use the card: NVIDIA (CUDA) or AMD (ROCm, also seen as "cuda").
    gpu.dev()        torch device: "cuda" (NVIDIA or AMD), a DirectML device (AMD / Intel, only if the optional torch-directml package
                     is installed in runtime\\), or "cpu".
    gpu.yolo()       ultralytics predict kwargs: GPU 0 in half precision, or the CPU in full precision.
    gpu.half()       True when fp16 is worth using (a card PyTorch can use).
    gpu.dml()        True when the DirectX speed pack is on (ONNX Runtime with DirectML: any DirectX 12 card) and
                     PyTorch can't use the card itself. BWEH_DML=0 switches it off.
    gpu.yolo_model() the YOLO model to use: its DirectX copy (packs\\directx\\models\\<name>.onnx) with dml(), else the .pt.
    gpu.ort_session() an ONNX Runtime session on the card (DirectML first, the processor as a fallback).
    gpu.describe()   one line for the log / Settings > About.
"""
import os
import shutil
import subprocess

_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def has_cuda():
    v = os.environ.get("BWEH_CUDA")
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
    os.environ["BWEH_CUDA"] = "1" if ok else "0"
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


def half():
    return dev() == "cuda"


def yolo():
    # ultralytics has no DirectML device: YOLO runs on the card PyTorch sees (NVIDIA or AMD) or on the processor
    return {"device": 0, "half": True} if torch_gpu() else {"device": "cpu", "half": False}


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
    takes longer per frame. Elsewhere n."""
    return max(1, min(n, int(os.environ.get("BWEH_DML_BATCH", "2")))) if dml() else n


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
    real = ort.InferenceSession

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
    o = onnx_of(stem)
    if o:
        _patch_ort()
        return YOLO(o, task=task or ("pose" if "pose" in stem else "detect"))
    return YOLO(str(path))
