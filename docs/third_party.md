# Third-party software

Bweh is built on the following software. Each keeps its own licence; the licence texts are in the app folder
(`runtime\` for Python and its packages, `ffmpeg\LICENSE.txt` for FFmpeg, `src\fonts\` for the font).

| Component | Used for | Licence |
|---|---|---|
| Python 3.12 | runs the app | PSF-2.0 |
| Qt for Python (PySide6) | the app window and video player | LGPL-3.0 (Qt libraries are kept as separate, replaceable DLLs; source at qt.io) |
| NumPy, SciPy, scikit-learn | maths, detectors | BSD-3-Clause |
| OpenCV (opencv-python) | reading video, court lines | Apache-2.0 (bundles an LGPL-2.1 FFmpeg build) |
| PyTorch, torchvision | neural networks | BSD-3-Clause (GPU builds include NVIDIA CUDA runtime libraries under NVIDIA's licence) |
| Ultralytics YOLO and its pose / person models | finding players and their poses | AGPL-3.0 |
| Pillow | drawing the scoreboard | MIT-CMU (HPND) |
| yt-dlp | downloading a match from a link | Unlicense |
| FFmpeg (separate program in `ffmpeg\`) | joining, converting and rendering video | GPL-3.0 (source at ffmpeg.org) |
| DejaVu Sans font | scoreboard text | Bitstream Vera / DejaVu licence |
| Anton, Bangers and VT323 fonts | text on the video | SIL Open Font License 1.1 (texts in src/fonts) |
| Permanent Marker font | text on the video | Apache 2.0 (text in src/fonts) |
| ONNX Runtime with DirectML (onnxruntime-directml) | the optional DirectX speed-up, downloaded only when the user agrees | MIT |
| ONNX, onnxslim, ml_dtypes, colorama | converting the models for the DirectX speed-up (same download) | Apache-2.0 / MIT / Apache-2.0 / BSD-3-Clause |
| WASB ball network (nttcom/WASB-SBDT) | finding the ball and following it in each rally | MIT |
| faster-whisper and the Whisper small.en model | hearing score calls | MIT |
