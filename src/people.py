"""Person detection on the raw proxy with YOLO (GPU). Saves every detection as
(frame_idx, x1, y1, x2, y2, conf) in proxy pixel coords (640x360) to work/people.npy.

usage: python people.py            # full match, every STEP-th proxy frame
       python people.py test T...  # draw detections at proxy times T (s) into work/people_test_*.jpg
"""
import sys
import cv2
import numpy as np
from ultralytics import YOLO
from common import *
import gpu  # noqa: E402  (NVIDIA or not: gpu.py)
from safe_write import save_np  # noqa: E402

STEP = 2            # 15 fps proxy -> 7.5 fps detections
IMGSZ = 1280        # upscale: far-court players are only ~20 px tall in the proxy
MODEL = "yolov8m.pt"


def run_full():
    model = gpu.yolo_model(MODEL)
    cap = cv2.VideoCapture(str(RAW_PROXY))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out, batch, idxs, i = [], [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % STEP == 0:
            _, f = cap.retrieve()
            batch.append(f); idxs.append(i)
        if len(batch) == gpu.batch(32) or (not ok and batch):
            for j, r in zip(idxs, model.predict(batch, imgsz=IMGSZ, classes=[0], conf=0.15, verbose=False, **gpu.yolo())):
                for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    out.append((j, *b, c))
            batch, idxs = [], []
            if i % 3000 < STEP:
                print(f"{i}/{n}", flush=True)
        i += 1
    if batch:
        for j, r in zip(idxs, model.predict(batch, imgsz=IMGSZ, classes=[0], conf=0.15, verbose=False, **gpu.yolo())):
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                out.append((j, *b, c))
    save_np(WORK / "people.npy", np.array(out, np.float32).reshape(-1, 6))      # nobody seen: 0 rows of 6
    print("done", len(out))


def run_test(times):
    model = gpu.yolo_model(MODEL)
    cap = cv2.VideoCapture(str(RAW_PROXY))
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        _, f = cap.read()
        r = model.predict(f, imgsz=IMGSZ, classes=[0], conf=0.15, verbose=False)[0]
        for b, c in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
            cv2.rectangle(f, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 1)
            cv2.putText(f, f"{c:.2f}", (b[0], b[1] - 2), 0, 0.35, (0, 255, 255), 1)
        cv2.imwrite(str(WORK / f"people_test_{t}.jpg"), f)


if __name__ == "__main__":
    run_test(sys.argv[2:]) if len(sys.argv) > 1 and sys.argv[1] == "test" else run_full()
