"""TensorRT engines for the YOLO models (NVIDIA only; trial 2026-12-20, docs/speed_packs.md).

Off unless BWEH_TRT names a folder of engines, or the "tensorrt" speed boost is on (boosts.py: its engines in
runtime\\packs\\tensorrt\\engines, built by trt_build.py). Any TensorRT error during a cut = the model carries on
in PyTorch and the boost switches itself off (boosts.fail). gpu.yolo_model() then hands
out a TrtYolo for the models listed in ENGINES; every other model, and any image shape no engine fits, stays on
PyTorch. Same predict() calls as ultralytics YOLO.

Engines (ultralytics export(format="engine", half=True), built on the PC that runs them):
  yolov8m.engine       players on the 640x360 proxy, imgsz 736x1280, batch 16 (32 ran out of memory to build)
  pose_near.engine     serve pose near pass, 1080p frames, imgsz 736x1280, batch 8
  pose_fardyn.engine   serve pose far crop, any size up to 800x2560, batch 1-8 (tuned at 544x2496;
                       work/packs/trt_models/build_fardyn.py: ultralytics' own 2x range ran out of memory)
"""
import math
import os
import threading

import numpy as np

_LOCK = threading.Lock()

ENGINES = {
    "yolov8m": [("yolov8m.engine", "detect", (360, 640), (736, 1280), 16)],
    "yolo11m-pose": [("pose_near.engine", "pose", (1080, 1920), (736, 1280), 8),
                     ("pose_fardyn.engine", "pose", None, None, 8)],
}


def folder():
    d = os.environ.get("BWEH_TRT", "")
    if d == "none":
        return None
    if not d:
        try:
            import boosts
            if boosts.active() == "tensorrt":
                d = str(boosts.folder("tensorrt") / "engines")
        except Exception:  # noqa: BLE001
            return None
    return d if d and os.path.isdir(d) else None


def wants(stem):
    d = folder()
    return bool(d and stem in ENGINES and any(os.path.exists(os.path.join(d, e[0])) for e in ENGINES[stem]))


def _rect(h, w, long_side, stride=32):
    """The padded size ultralytics' own rect letterbox gives a PyTorch model at imgsz=long_side."""
    r = min(long_side / h, long_side / w)
    nh, nw = round(h * r), round(w * r)
    return [int(math.ceil(nh / stride) * stride), int(math.ceil(nw / stride) * stride)]


class TrtYolo:
    def __init__(self, path, stem):
        from ultralytics import YOLO
        d = folder()
        self.path = str(path)
        self.engines = [(YOLO(os.path.join(d, f), task=t), shape, sz, b) for f, t, shape, sz, b in ENGINES[stem]
                        if os.path.exists(os.path.join(d, f))]
        self._torch = None
        self._broken = False
        with _LOCK:                           # load each engine now, one at a time (ultralytics loads on first use)
            for m, shape, sz, b in self.engines:
                h, w = shape or (544, 2496)
                m.predict([np.zeros((h, w, 3), np.uint8)] * b, imgsz=sz or [544, 2496], device=0, half=True,
                          verbose=False)

    def _fallback(self):
        if self._torch is None:
            from ultralytics import YOLO
            self._torch = YOLO(self.path)
        return self._torch

    def predict(self, imgs, imgsz=640, **kw):
        if self._broken:
            return self._fallback().predict(imgs, imgsz=imgsz, **kw)
        try:
            return self._predict(imgs, imgsz, **dict(kw))
        except Exception as ex:  # noqa: BLE001   (runtime fallback: PyTorch for the rest of this match)
            self._broken = True
            if not os.environ.get("BWEH_TRT"):
                import boosts
                boosts.fail("tensorrt", ex)
            return self._fallback().predict(imgs, imgsz=imgsz, **kw)

    def _predict(self, imgs, imgsz=640, **kw):
        if not isinstance(imgs, (list, tuple)):
            imgs = [imgs]
        if not imgs:
            return []
        h, w = imgs[0].shape[:2]
        same = all(im.shape[:2] == (h, w) for im in imgs)
        for m, shape, sz, b in self.engines:
            if shape is not None and same and (h, w) == shape:
                break
            if shape is None and same:          # the flexible engine: the size PyTorch would have used
                long_side = imgsz if isinstance(imgsz, int) else max(imgsz)
                sz = _rect(h, w, long_side)
                if sz[0] <= 800 and sz[1] <= 2560:
                    break
        else:
            return self._fallback().predict(list(imgs), imgsz=imgsz, **kw)
        kw.pop("half", None); kw.pop("device", None)
        out = []
        for i in range(0, len(imgs), b):
            chunk = list(imgs[i:i + b]); n = len(chunk)
            if shape is not None:                # fixed batch: pad with copies, drop their results
                chunk += [chunk[-1]] * (b - n)
            out += m.predict(chunk, imgsz=sz, device=0, half=True, **kw)[:n]
        return out
