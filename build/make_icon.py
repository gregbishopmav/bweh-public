"""Writes the app icon (the ECG line drawn by a tennis ball, src/brand/icon.svg) as a Windows .ico, and the video
watermark (src/brand/watermark.svg) as a PNG the render overlays:   python make_icon.py OUT.ico [WATERMARK.png]"""
import io
import sys
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

BRAND = Path(__file__).resolve().parents[1] / "src" / "brand"


def render(svg, w, h):
    app = QGuiApplication.instance() or QGuiApplication([])
    img = QImage(w, h, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(str(svg)).render(p, QRectF(0, 0, w, h))
    p.end()
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")


if __name__ == "__main__":
    big = render(BRAND / "icon.svg", 256, 256)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    big.save(sys.argv[1], sizes=[(s, s) for s in sizes],
             append_images=[render(BRAND / "icon.svg", s, s) for s in sizes[:-1]])
    print("icon", sys.argv[1])
    if len(sys.argv) > 2:
        render(BRAND / "watermark.svg", 1152, 360).save(sys.argv[2])
        print("watermark", sys.argv[2])
