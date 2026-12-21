"""Build the TensorRT engines for this PC's NVIDIA card (the "tensorrt" speed boost, boosts.py; trt_yolo.py uses them).

Engines are tied to the card and the TensorRT version, so they are built on the user's PC: ~30 min on an RTX 4060,
once. Same engines as the 2026-12-20 trial (docs/speed_packs.md):
  yolov8m.engine       players on the 640x360 proxy, imgsz 736x1280, batch 16 (32 ran out of memory to build on 8 GB)
  pose_near.engine     serve pose near pass on 1080p frames, imgsz 736x1280, batch 8
  pose_fardyn.engine   serve pose far crop, batch 1-8, any size up to 800x2560 (ultralytics' own dynamic range ran
                       out of memory, so this one is built with TensorRT's API from a dynamic ONNX export)

    python trt_build.py DEST     (with the tensorrt boost folder on sys.path: BWEH_BOOST=tensorrt)
Each engine is written as <name>.engine.tmp and renamed when done, so a stopped build resumes where it was.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
PLAYERS = SRC / "yolov8m.pt"
POSE = ROOT / "work" / "thirdparty" / "artifacts" / "pose" / "yolo11m-pose.pt"


def say(text):
    print(f"STEP: {text}", flush=True)


def _ultra(src, dest, name, imgsz, batch):
    from ultralytics import YOLO
    out = dest / f"{name}.engine"
    if out.exists():
        return out
    pt = dest / f"{name}.pt"
    shutil.copy2(src, pt)
    t = time.time()
    YOLO(str(pt)).export(format="engine", imgsz=imgsz, batch=batch, half=True, device=0, workspace=4, verbose=False)
    pt.unlink(missing_ok=True)
    (dest / f"{name}.onnx").unlink(missing_ok=True)
    print(f"  {name}: built in {time.time() - t:.0f} s", flush=True)
    return out


def _fardyn(dest, meta_from):
    import tensorrt as trt
    from ultralytics import YOLO
    out = dest / "pose_fardyn.engine"
    if out.exists():
        return out
    pt = dest / "pose_fardyn.pt"
    shutil.copy2(POSE, pt)
    YOLO(str(pt)).export(format="onnx", imgsz=[544, 2496], batch=8, dynamic=True, simplify=True, opset=17,
                         half=False, device=0, verbose=False)
    onnx = dest / "pose_fardyn.onnx"
    raw = meta_from.read_bytes()
    n = int.from_bytes(raw[:4], "little", signed=True)
    meta = json.loads(raw[4:4 + n])
    meta["imgsz"] = [544, 2496]
    meta["batch"] = 8
    meta.setdefault("args", {})["dynamic"] = True
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(0)
    p = trt.OnnxParser(net, log)
    if not p.parse_from_file(str(onnx)):
        raise RuntimeError("TensorRT couldn't read the pose model: " + "; ".join(str(p.get_error(i))
                                                                             for i in range(p.num_errors)))
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    prof = b.create_optimization_profile()
    prof.set_shape("images", min=(1, 3, 32, 320), opt=(8, 3, 544, 2496), max=(8, 3, 800, 2560))
    cfg.add_optimization_profile(prof)
    t = time.time()
    eng = b.build_serialized_network(net, cfg)
    if eng is None:
        raise RuntimeError("TensorRT couldn't build the far-court pose engine")
    tmp = out.with_suffix(".engine.tmp")
    with open(tmp, "wb") as f:
        s = json.dumps(meta)
        f.write(len(s).to_bytes(4, "little", signed=True))
        f.write(s.encode())
        f.write(eng)
    os.replace(tmp, out)
    pt.unlink(missing_ok=True)
    onnx.unlink(missing_ok=True)
    print(f"  pose_fardyn: built in {time.time() - t:.0f} s", flush=True)
    return out


def build_all(dest):
    os.environ["YOLO_AUTOINSTALL"] = "false"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch can't see the NVIDIA card")
    say("Tuning the player model for your card (1 of 3, about 10 min)")
    _ultra(PLAYERS, dest, "yolov8m", [736, 1280], 16)
    say("Tuning the serve-pose model (2 of 3, about 10 min)")
    near = _ultra(POSE, dest, "pose_near", [736, 1280], 8)
    say("Tuning the far-court pose model (3 of 3, about 10 min)")
    _fardyn(dest, near)


if __name__ == "__main__":
    build_all(sys.argv[1])
