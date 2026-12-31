"""Tennis Editor desktop app: a normal Windows program (Qt / PySide6), no browser and no web server.

    python gui.py                      (from src/, for development)
    "Bweh.exe"                         (in the project folder, made by build_gui.ps1: runtime\\pythonw.exe src\\gui.py)

Same features as the browser app (app.py + app.html + review.html), calling the same Python code directly:
  Library       every match in output/<id>/: thumbnail, points, play time, scored count, videos (Play / Show), folder.
  New match     (Library button, a dialog) YouTube link, GoPro folder or video file, default settings -> an autocut.py job.
  Jobs          one heavy job at a time (queue), live step + log, crash -> resume (app.Jobs), cancel / try again.
  Match start   a picture per detected point; click the first real point -> autocut --start S.
  Review        own window per match: the clips, point list, keys 1 / 2 / X / Backspace / arrows / Space / R / S
                / Enter (accept the suggested winner), live score (scoring.py via review.Match), flags, Players panel,
                slo-mo replays (replay.py), Render scored video (scoreboard_overlay.py).
  Settings      output/_app/settings.json (shared with the browser app).
State and formats are unchanged: output/_app/{settings,jobs}.json, output/<id>/score.json, app_job.json.
Back-end: app.py (library, jobs, inspect, start check, thumbnails) and review.Match (scores, edits, render) are
imported as plain modules; nothing goes over HTTP.
"""
import functools
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request

from safe_write import plain
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
os.chdir(SRC)                                     # the pipeline scripts expect to run from src/

try:
    import PySide6  # noqa: F401
except ImportError as _ex:                         # no console under pythonw: say it in a message box
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, f"Qt for Python (PySide6) is missing:\n{_ex}\n\nRun build_gui.ps1 again, or "
                                     f"pip install PySide6-Essentials PySide6-Addons.", "Bweh", 0x10)
    raise SystemExit(1)
from PySide6.QtCore import (QObject, QStringListModel, QRunnable, QPoint, QRect, QSize, QSizeF, Qt, QThreadPool, QTimer, QUrl, Signal, QLockFile,
                            QPointF, QRectF, QEvent)
from PySide6.QtGui import (QDesktopServices, QTextDocument, QAction, QBrush, QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap,
                           QPalette, QShortcut)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem, QVideoWidget
from PySide6.QtWidgets import (QMenu, QCompleter, QSystemTrayIcon, QToolButton, QGraphicsItem, QGraphicsRectItem, QGraphicsTextItem, QGraphicsPixmapItem, QStyledItemDelegate, QStyleOptionViewItem, QTextBrowser, QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
                               QFileDialog, QFormLayout, QFrame, QGraphicsEllipseItem, QGraphicsScene, QGraphicsView,
                               QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QTableWidget, QTableWidgetItem, QStackedWidget, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QLayout, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton,
                               QScrollArea, QSizePolicy, QSpacerItem, QSlider, QSpinBox, QSplitter, QStyle, QTabWidget, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

PORTABLE = (ROOT / "runtime" / "python.exe").exists()
LOW_CONF = 0.55          # = review.CHECK_LOW: suggested winners below this are highlighted for checking
APP_NAME = "Bweh"
RELEASES = "https://github.com/gregbishopmav/bweh-public/releases/latest"


def app_version():
    """"2026.12.17" in a copy (shared_copy.json), else the newest CHANGELOG heading + " (development)": the owner's
    build is always current, but should still show which public release it matches (the user 2026-12-17)."""
    try:
        import app
        if app.SHARED.get("version"):
            return str(app.SHARED["version"])
    except Exception:  # noqa: BLE001
        pass
    try:
        m = re.search(r"^## (\d{4}\.\d{2}\.\d{2}(?:\.\d+)?)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        return (m.group(1) + " (development)") if m else "development"
    except OSError:
        return "development"


def log_event(msg):
    """One line per user action in gui.log, so a crash shows what led to it."""
    try:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass


def setup_env():
    """PATH for the pipeline: the bundled ffmpeg (portable build) first, then this Python, then the Windows PATH."""
    import app
    app.refresh_path()
    parts = []
    ff = ROOT / "ffmpeg" / "bin"
    if ff.exists():
        parts.append(str(ff))
    parts.append(str(Path(sys.executable).parent))
    os.environ["PATH"] = ";".join(parts + [os.environ.get("PATH", "")])
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if PORTABLE:
        os.environ["PYTHONNOUSERSITE"] = "1"      # the bundled runtime never mixes in packages from the PC
        os.environ.pop("PYTHONPATH", None)
        os.environ.pop("PYTHONHOME", None)
    if os.name == "nt":
        # the app runs under pythonw.exe (no console): without this every ffmpeg / ffprobe call made from the app
        # (scored render, replay preview) would flash a black console window
        orig = subprocess.Popen.__init__

        def popen_init(self, *a, **kw):
            if not kw.get("creationflags") and len(a) < 12:
                kw["creationflags"] = subprocess.CREATE_NO_WINDOW
            orig(self, *a, **kw)
        subprocess.Popen.__init__ = popen_init


def console_python():
    """python.exe next to the running interpreter (the GUI itself runs under pythonw.exe, which has no console)."""
    p = Path(sys.executable)
    q = p.with_name("python.exe")
    return str(q if q.exists() else p)


# ---------------------------------------------------------------- small helpers
def hms(s, full=False):
    s = max(0, int(round(s or 0)))
    h, m, x = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{x:02d}" if (h or full) else f"{m}:{x:02d}"


def dur(s):
    return f"{round(s)} s" if s < 60 else f"{round(s / 60)} min" if s < 3600 else f"{s / 3600:.1f} h"


def esc(s):
    return str(s if s is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def open_path(p):
    p = Path(p)
    if not p.exists():
        QMessageBox.warning(None, APP_NAME, f"Not found:\n{p}")
        return
    if p.is_file():
        subprocess.Popen(["explorer", "/select,", str(p)])
    else:
        os.startfile(str(p))


def play_file(p):
    """Play a finished video in the PC's normal video player."""
    try:
        os.startfile(str(p))
    except OSError as ex:
        QMessageBox.warning(None, APP_NAME, f"Could not open {p}:\n{ex}")


# ---------------------------------------------------------------- light / dark theme
# The user 2026-12-01: a dark mode toggle at the top right. "system" follows Windows. Qt switches the widgets' own
# colours; the colours written into the app's labels and style sheets go through th(), which swaps each light-theme
# colour for its dark partner while the dark theme is on.
DARK = {
    "#5a6578": "#9ba7b9", "#7d8796": "#95a0b0", "#8a93a3": "#9aa3b2", "#9aa3b2": "#8a93a3", "#7d8fa6": "#9fb0c6",
    "#1d2633": "#e6e9ef", "#3c4656": "#cdd4de",
    "#c4314b": "#ff7085", "#b3261e": "#ff7a70", "#d32f2f": "#ff6b6b",
    "#1f8f5a": "#4fc98e", "#2f9e5b": "#5fd394", "#2e7d32": "#6cc070",
    "#8a6d00": "#e3bd4f", "#b36b00": "#f2a24a", "#c47f00": "#f0b03c", "#e08a00": "#f5a623", "#8a4b00": "#f0a060",
    "#7a4a00": "#f0b070",
    "#fff1d6": "#4a3a17", "#fff8e6": "#382f1c", "#ffe2b0": "#5c4519", "#fde8a6": "#51441a", "#f3cf9a": "#8a6a32",
    "#f0d28a": "#8a7232", "#c8f0d8": "#1e4a32", "#e8f0fb": "#1f2c40",
    "#e6e9ee": "#2c3038", "#fafbfc": "#23262d", "#f6f8fb": "#262a31", "#eef1f5": "#2c3038", "#dfe4ea": "#3a404a",
    "#dde3ea": "#3a404a", "#cfd6df": "#4a515c", "#c8ced8": "#4f5763", "#b0b7c3": "#5d6573",
    "#1f6fd1": "#5ea2f2", "#d1561f": "#f2804d", "#2e8540": "#5cc06e", "#8e44ad": "#c08ae0", "#00838f": "#3fc1cc",
    "#c2185b": "#f06292", "#3e5f8f": "#8fb2e6", "#5b7fb0": "#8fb0dd", "#7d9cc7": "#9fbbe0",
}
_HEXRE = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_THEME = {"dark": False}


def th(x):
    """A colour, style sheet or rich text with its colours swapped for the dark theme (unchanged in light)."""
    if _THEME["dark"] and isinstance(x, str) and "#" in x:
        return _HEXRE.sub(lambda m: DARK.get(m.group(0).lower(), m.group(0)), x)
    return x


def _spd(v):
    return "1×" if v == 1.0 else f"{v:.2f}×"


def _mmss(sec):
    sec = max(0, round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def apply_theme(mode):
    """mode: "system" (follow Windows), "light" or "dark". Returns True when the dark theme is now on.
    Dark = Qt's Fusion style with a dark palette: the Windows 11 style drew ticked boxes and radio buttons empty on
    dark (2026-12-01). Light = the normal Windows look."""
    qa = QApplication.instance()
    hints = qa.styleHints()
    if "base_style" not in _THEME:                # the normal Windows look, as the app started
        _THEME["base_style"] = qa.style().name()
        _THEME["base_pal"] = QPalette(qa.palette())
    want = {"dark": Qt.ColorScheme.Dark, "light": Qt.ColorScheme.Light}.get(mode, Qt.ColorScheme.Unknown)
    try:
        hints.setColorScheme(want)
    except AttributeError:                       # Qt before 6.8: no scheme switch
        pass
    dark = hints.colorScheme() == Qt.ColorScheme.Dark if mode == "system" else mode == "dark"
    if MODERN:
        qa.setStyle("Fusion")
        qa.setPalette(_dark_palette() if dark else _light_palette())
        qa.setStyleSheet(_modern_qss(dark))
    elif dark:
        qa.setStyle("Fusion")
        qa.setPalette(_dark_palette())
    else:
        qa.setStyle(_THEME["base_style"])
        bp = _THEME["base_pal"]
        qa.setPalette(bp if bp.color(QPalette.Window).lightness() > 128 else qa.style().standardPalette())
    _THEME["dark"] = dark
    return dark


# The modern look (the user 2026-12-02 "go ahead and try it"): rounded buttons and boxes, flat tabs, thin scroll
# bars, a softly tinted window, on Fusion in both light and dark. MODERN = False puts back the previous look.
# (Drop-down and number boxes keep Fusion's own drawing: a style sheet border there loses their arrows.)
MODERN = True
_LOOK = {
    False: {"win": "#f3f5f8", "base": "#ffffff", "btn": "#ffffff", "btn_h": "#eef3fa", "btn_p": "#e1e9f5",
            "bd": "#d3dae3", "bd_s": "#aeb7c4", "txt": "#1d2633", "mut": "#5a6578", "dis": "#9aa3b2",
            "acc": "#1f6fd1", "acc_s": "#e3eefc", "hnd": "#c3cad4", "hnd_h": "#a3acb9", "tab": "#e7ebf0"},
    True: {"win": "#1e2127", "base": "#17191e", "btn": "#2b2f37", "btn_h": "#343944", "btn_p": "#3c4250",
           "bd": "#3a404a", "bd_s": "#566070", "txt": "#e6e9ef", "mut": "#9ba7b9", "dis": "#6b7380",
           "acc": "#5ea2f2", "acc_s": "#23344d", "hnd": "#454c57", "hnd_h": "#5b6370", "tab": "#262a31"},
}
_QSS = """
QPushButton {{ background:{btn}; color:{txt}; border:1px solid {bd}; border-radius:6px; padding:4px 12px; }}
QPushButton:hover {{ background:{btn_h}; border-color:{bd_s}; }}
QPushButton:pressed, QPushButton:checked {{ background:{btn_p}; }}
QPushButton:default {{ border-color:{acc}; }}
QPushButton:disabled {{ color:{dis}; background:{win}; border-color:{bd}; }}
QPushButton:focus {{ border-color:{acc}; }}
QRadioButton::indicator {{ width:13px; height:13px; border:1px solid {bd_s}; border-radius:7px; background:{base}; }}
QRadioButton::indicator:hover {{ border-color:{acc}; }}
QRadioButton::indicator:checked {{ border-color:{acc}; background:qradialgradient(cx:0.5, cy:0.5, radius:0.5,
    fx:0.5, fy:0.5, stop:0 {acc}, stop:0.55 {acc}, stop:0.65 {base}, stop:1 {base}); }}
QToolButton {{ border-radius:6px; padding:2px 6px; }}
QToolButton:hover {{ background:{btn_h}; }}
QLineEdit, QPlainTextEdit, QTextEdit {{
    background:{base}; color:{txt}; border:1px solid {bd}; border-radius:6px; padding:3px 6px; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border-color:{acc}; }}
QComboBox QAbstractItemView {{ background:{base}; border:1px solid {bd}; border-radius:6px;
    selection-background-color:{acc_s}; selection-color:{txt}; outline:0; }}
QGroupBox {{ border:1px solid {bd}; border-radius:8px; margin-top:12px; padding-top:6px; }}
QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 4px; color:{mut}; font-weight:600; }}
QTabWidget::pane {{ border:1px solid {bd}; border-radius:8px; top:-1px; background:{win}; }}
QTabBar::tab {{ background:transparent; color:{mut}; padding:6px 14px; margin-right:2px;
    border-top-left-radius:6px; border-top-right-radius:6px; border-bottom:2px solid transparent; }}
QTabBar::tab:hover {{ background:{tab}; color:{txt}; }}
QTabBar::tab:selected {{ color:{txt}; border-bottom:2px solid {acc}; font-weight:600; }}
QTreeView, QListView, QTableView, QTreeWidget, QListWidget, QTableWidget {{ border:1px solid {bd}; border-radius:6px; }}
QHeaderView::section {{ background:{win}; color:{mut}; border:none; border-bottom:1px solid {bd};
    border-right:1px solid {bd}; padding:4px 6px; font-weight:600; }}
QScrollArea {{ border:none; }}
QScrollBar:vertical {{ background:transparent; width:11px; margin:2px; }}
QScrollBar:horizontal {{ background:transparent; height:11px; margin:2px; }}
QScrollBar::handle:vertical {{ background:{hnd}; border-radius:3px; min-height:28px; }}
QScrollBar::handle:horizontal {{ background:{hnd}; border-radius:3px; min-width:28px; }}
QScrollBar::handle:hover {{ background:{hnd_h}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QProgressBar {{ border:1px solid {bd}; border-radius:6px; background:{base}; text-align:center; color:{txt}; }}
QProgressBar::chunk {{ background:{acc}; border-radius:5px; }}
QMenu {{ background:{base}; border:1px solid {bd}; border-radius:8px; padding:4px; }}
QMenu::item {{ padding:5px 18px; border-radius:5px; }}
QMenu::item:selected {{ background:{acc_s}; color:{txt}; }}
QToolTip {{ background:{base}; color:{txt}; border:1px solid {bd}; border-radius:6px; padding:5px; }}
QStatusBar {{ background:{win}; color:{mut}; }}
"""


def _modern_qss(dark):
    q = _QSS.format(**_LOOK[bool(dark)])
    if dark:                                    # Fusion's own empty tick box can't be seen on dark (2026-12-29)
        q += """
QCheckBox::indicator {{ width:14px; height:14px; border:1px solid #7d8796; border-radius:3px; background:{base}; }}
QCheckBox::indicator:hover {{ border-color:{acc}; }}
QCheckBox::indicator:disabled {{ border-color:{bd}; }}
QCheckBox::indicator:checked {{ border-color:{acc}; background:#3d7fd6; image:url("{tick}"); }}
QCheckBox::indicator:checked:disabled {{ border-color:{bd}; background:{bd}; image:url("{tick}"); }}
""".format(**_LOOK[True], tick=(Path(__file__).resolve().parent / "tick.png").as_posix())
    return q


def _light_palette():
    p = QPalette()
    c = {QPalette.Window: "#f3f5f8", QPalette.WindowText: "#1d2633", QPalette.Base: "#ffffff",
         QPalette.AlternateBase: "#f6f8fb", QPalette.ToolTipBase: "#ffffff", QPalette.ToolTipText: "#1d2633",
         QPalette.Text: "#1d2633", QPalette.Button: "#ffffff", QPalette.ButtonText: "#1d2633",
         QPalette.BrightText: "#c4314b", QPalette.Link: "#1f6fd1", QPalette.Highlight: "#2f74d0",
         QPalette.HighlightedText: "#ffffff", QPalette.PlaceholderText: "#8a93a3", QPalette.Accent: "#1f6fd1",
         QPalette.Light: "#ffffff", QPalette.Midlight: "#eef1f5", QPalette.Mid: "#c8ced8", QPalette.Dark: "#9aa3b2",
         QPalette.Shadow: "#5a6578"}
    for role, col in c.items():
        p.setColor(role, QColor(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor("#9aa3b2"))
    return p


def _dark_palette():
    p = QPalette()
    c = {QPalette.Window: "#202329", QPalette.WindowText: "#e6e9ef", QPalette.Base: "#181a1f",
         QPalette.AlternateBase: "#23262d", QPalette.ToolTipBase: "#2c3038", QPalette.ToolTipText: "#e6e9ef",
         QPalette.Text: "#e6e9ef", QPalette.Button: "#2c3038", QPalette.ButtonText: "#e6e9ef",
         QPalette.BrightText: "#ff7085", QPalette.Link: "#5ea2f2", QPalette.Highlight: "#3d6fb6",
         QPalette.HighlightedText: "#ffffff", QPalette.PlaceholderText: "#8a93a3", QPalette.Accent: "#3d7fd6",
         QPalette.Light: "#3a3f48", QPalette.Midlight: "#30343c", QPalette.Mid: "#25282e", QPalette.Dark: "#15171b",
         QPalette.Shadow: "#000000"}
    for role, col in c.items():
        p.setColor(role, QColor(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor("#6b7380"))
    return p


# One meaning per colour on a match card (2026-12-23): background, text, border; light then dark theme.
STEP_COL = {"done": (("#e3f4ea", "#1b6e43", "#a9d9bd"), ("#1d3a2a", "#7ed3a4", "#2f6b4a")),       # green: done
            "now": (("#ffedc9", "#7a4a00", "#e0a030"), ("#54400f", "#ffd27a", "#c08a20")),        # orange: your turn
            "work": (("#e3eefc", "#1d4f91", "#b9d0ee"), ("#1c2b40", "#a9c8f5", "#34507a")),       # blue: Bweh works
            "todo": (("#f4f6f8", "#6b7585", "#dde3ea"), ("#2a2e35", "#949eae", "#3a404a")),       # grey: not yet
            "bad": (("#fde7ea", "#a3172f", "#f0b3bd"), ("#4a1f27", "#ff9aa8", "#8a3a48"))}        # red: a problem


def step_col(state):
    return STEP_COL[state][1 if _THEME["dark"] else 0]


class StepButton(QPushButton):
    """A step on a match card: its name on the left, what it needs on the right, in its state's colour."""

    def __init__(self, left, right="", state="todo"):
        super().__init__()
        self.state = state
        self.setAccessibleName(left + (": " + right if right else ""))
        bg, fg, br = step_col(state)
        self.setStyleSheet("QPushButton{background:%s;border:1px solid %s;border-radius:4px;padding:0}"
                           "QPushButton:hover:enabled{border:1px solid %s}QLabel{color:%s;background:transparent;border:0}"
                           % (bg, br, fg, fg))
        self.setCursor(Qt.PointingHandCursor)
        l = QHBoxLayout(self)
        l.setContentsMargins(9, 0, 9, 0)
        a, b = QLabel(left), QLabel(right)
        f = a.font()
        f.setBold(state in ("now", "bad"))
        a.setFont(f)
        b.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        for w in (a, b):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
        l.addWidget(a)
        l.addWidget(b, 1)
        self.setMinimumHeight(max(30, a.sizeHint().height() + 12))
        self.setMinimumWidth(l.sizeHint().width())


def chip(text, color=None, href=None):
    """A status dot + text on a match card; with href, a link the card opens (the chip asks you to do something)."""
    c = {"ok": "#1f8f5a", "warn": "#b36b00", "bad": "#c4314b", "gold": "#8a6d00", None: "#5a6578"}.get(color, color)
    if href:
        return f"<a href='{href}' style='color:{c}'>&#9679; {esc(text)}</a>"
    return f"<span style='color:{c}'>&#9679; {esc(text)}</span>"


def tennis_icon():
    """The app's window icon (tennis.ico = the Bweh mark in the portable build), else a drawn ball."""
    if (ROOT / "tennis.ico").exists():               # the portable build's icon (build/make_icon.py)
        return QIcon(str(ROOT / "tennis.ico"))
    return ball_icon()


def ball_icon():
    """A tennis ball, always drawn (the server buttons: it must read as a ball, not the app's logo; the emoji draws as
    a racket on Windows)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(th("#d6f03c")))
    p.setPen(QPen(QColor(th("#6b7a12")), 2))
    p.drawEllipse(4, 4, 56, 56)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(th("#ffffff")), 4))
    p.drawArc(-22, 8, 48, 48, -60 * 16, 120 * 16)
    p.drawArc(38, 8, 48, 48, 120 * 16, 120 * 16)
    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------- background work
POOL = QThreadPool()
POOL.setMaxThreadCount(4)
_TASKS = set()


class _Sig(QObject):
    done = Signal(object)
    fail = Signal(str)


class _Task(QRunnable):
    def __init__(self, fn, args):
        super().__init__()
        self.fn, self.args, self.sig = fn, args, _Sig()

    def run(self):
        try:
            r = self.fn(*self.args)
        except Exception as ex:  # noqa: BLE001  (shown to the user)
            self.sig.fail.emit(str(ex) or repr(ex))
        else:
            self.sig.done.emit(r)


_REMAKE = {}   # mid -> {"again": bool, "cbs": [(done, fail)]}: a points-video remake in progress


def remake_video(win, mid, done=None, fail=None):
    """Remake a match's points video from points.csv (after adding / removing / re-marking points), in the
    background: the match's card says it's being updated, and everything else keeps working (the user 2026-12-27; until
    then a window blocked the app while the card called the video out of date)."""
    # one remake per match at a time: two at once (closing the review after [ / ] AND adding a point) rendered the
    # same segment twice and one failed renaming its temp file (3274). A second request waits for the first.
    if mid in _REMAKE:
        _REMAKE[mid]["again"] = True
        _REMAKE[mid]["cbs"].append((done, fail))
        return
    _REMAKE[mid] = {"again": False, "cbs": [(done, fail)]}
    _lib_refresh(win)

    def end():
        cbs = (_REMAKE.pop(mid, None) or {"cbs": [(done, fail)]})["cbs"]
        _lib_refresh(win)
        return cbs

    def ok(r):
        st = _REMAKE.get(mid)
        if st and st["again"]:                     # points.csv changed again while this one ran: once more
            st["again"] = False
            run_bg(win.app.render_points, mid, done=ok, fail=bad)
            return
        for d, _ in end():
            if d:
                d(r)

    def bad(m):
        for _, f in end():
            if f:
                f(m)
    run_bg(win.app.render_points, mid, done=ok, fail=bad)


def _lib_refresh(win):
    lib = getattr(win, "lib", None)
    if lib is not None:
        lib.refresh()


def run_bg(fn, *args, done=None, fail=None):
    """Run fn(*args) on a worker thread; done(result) / fail(message) run back on the GUI thread."""
    t = _Task(fn, args)
    t.setAutoDelete(False)
    _TASKS.add(t)

    def fin(*_):
        _TASKS.discard(t)
    if done:
        t.sig.done.connect(done)
    if fail:
        t.sig.fail.connect(fail)
    else:
        t.sig.fail.connect(lambda m: QMessageBox.warning(None, APP_NAME, m))
    t.sig.done.connect(fin)
    t.sig.fail.connect(fin)
    POOL.start(t)


def fit_size(w, wide, high):
    """The window's usual opening size, or what the screen has room for (2026-12-29: too tall for a laptop)."""
    s = (w.screen() or QApplication.primaryScreen()).availableGeometry()
    w.resize(min(wide, s.width() - 16), min(high, s.height() - 44))


def fit_window(d, area, shrink=False):
    """Make window d as tall as the contents of its scroll area (or list) need, up to what the screen has room for (the user
    2026-12-26: Speed boosts opened a little short, with a scroll bar, on a screen with plenty of room). shrink: also
    make it shorter when there is less to show. Call it after filling the area; runs once the layout has settled."""
    def go():
        try:
            vp = area.viewport()
            if not d.isVisible():
                return
            d.layout().activate()
            if isinstance(area, QListWidget):
                need = sum(area.sizeHintForRow(i) for i in range(area.count()))
            elif area.widget() is None:
                return
            else:
                lay, bar = area.widget().layout(), area.verticalScrollBar()
                lay.activate()
                wide = vp.width() + (bar.width() if bar.isVisible() else 0)
                need = max(lay.totalHeightForWidth(wide) if lay.hasHeightForWidth() else lay.totalSizeHint().height(),
                           area.widget().minimumSizeHint().height())
            h = d.height() - vp.height() + need + 2
            scr = (d.screen() or QApplication.primaryScreen()).availableGeometry()
            title = max(32, d.frameGeometry().height() - d.height())
            room = scr.height() - title - 8
            h = min(h, room)
            if h > d.height() or (shrink and h < d.height()) or d.height() > room:
                h = h if shrink or h > d.height() else min(d.height(), room)
                d.resize(d.width(), h)
                low = d.frameGeometry().top() + h + title - scr.bottom()
                if low > 0:                              # it grew past the bottom of the screen: up a little
                    d.move(d.x(), max(scr.top(), d.y() - low))
        except RuntimeError:                             # closed meanwhile
            pass
    QTimer.singleShot(0, go)


def jpeg_pixmap(b):
    img = QImage.fromData(b, "JPG")
    return QPixmap.fromImage(img)


# ---------------------------------------------------------------- video player widget
class VideoView(QGraphicsView):
    clicked = Signal(float, float, object)       # x, y as fractions of the picture, keyboard modifiers
    boxClicked = Signal()                         # the score box was clicked (-> scoreboard style)
    overlayMoved = Signal(str, float, float, float)   # name, new x, y (fractions of the frame), size factor change
    overlayDouble = Signal(str)
    overlayPicked = Signal(str)                   # a text box or picture was clicked ("" = something else was)
    overlayMenu = Signal(str, QPoint)             # ... right-clicked, and where on the screen

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        # the picture sits in a clipping frame so a tilted camera can be shown straightened (rotated + zoomed inside
        # the frame) the way the finished video will look (straighten.py)
        self.clip = QGraphicsRectItem(0, 0, 1920, 1080)
        self.clip.setPen(QPen(Qt.NoPen))
        self.clip.setFlag(QGraphicsItem.ItemClipsChildrenToShape, True)
        self.scene().addItem(self.clip)
        self.item = QGraphicsVideoItem(self.clip)
        self.tilt = (0.0, 1.0)
        self.marker = QGraphicsEllipseItem(-9, -9, 18, 18)
        self.marker.setPen(QPen(QColor(th("#f5c828")), 3))
        self.marker.setZValue(5)
        self.marker.hide()
        self.scene().addItem(self.marker)
        # things drawn over the picture, same look and place as the scored video: the score box ("board"), the Bweh
        # mark ("mark"), text boxes ("text:n"). Drag one to move it, drag its bottom-right corner to resize it (the
        # user 2026-12-04); overlayMoved tells the review window, which keeps the placement for the render.
        self.ovl = {}
        self.sel = None                  # the picked text box / picture: its frame stays on
        self.setRenderHints(self.renderHints() | QPainter.SmoothPixmapTransform | QPainter.Antialiasing)
        self.outline = QGraphicsRectItem()
        self.outline.setPen(QPen(QColor("#f5c828"), 0, Qt.DashLine))
        self.outline.setZValue(9)
        self.outline.hide()
        self.scene().addItem(self.outline)
        self.grip = QGraphicsRectItem()
        self.grip.setBrush(QBrush(QColor("#f5c828")))
        self.grip.setPen(QPen(Qt.NoPen))
        self.grip.setZValue(10)
        self.grip.hide()
        self.scene().addItem(self.grip)
        self._odrag = None
        self.viewport().setMouseTracking(True)
        self.setBackgroundBrush(QBrush(Qt.black))
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.NoFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 180)
        self.item.nativeSizeChanged.connect(self._native)
        self.item.setSize(QSizeF(1920, 1080))
        self._fit()

    def frame_size(self):
        sz = self.item.size()
        return (sz.width(), sz.height()) if sz.height() > 0 else (1920.0, 1080.0)

    TIPS = {"board": "Drag to move the scoreboard, drag its corner to resize it. Its style is in Before rendering",
            "mark": "Drag to move the Bweh mark, drag its corner to resize it"}

    def set_overlay(self, name, pil_img, rect=None, z=4):
        """Show PIL RGBA image pil_img as overlay `name` in rect (x, y, w, h in frame pixels), or hide it (None).
        Passing rect only (pil_img = "keep") moves the one shown."""
        it = self.ovl.get(name)
        if pil_img is None:
            if it is not None:
                it.hide()
                if name == self.sel:
                    self._show_outline(None)
            return
        if it is None:
            it = QGraphicsPixmapItem()
            it.setTransformationMode(Qt.SmoothTransformation)
            it.setZValue(z)
            it.setToolTip(self.TIPS.get(name, "Text box: drag to move, drag its corner to resize, double-click to "
                                                 "change the words, Delete or right-click to remove it"))
            self.scene().addItem(it)
            self.ovl[name] = it
        if pil_img != "keep":
            im = pil_img.convert("RGBA")
            q = QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4, QImage.Format_RGBA8888).copy()
            it.setPixmap(QPixmap.fromImage(q))
        if rect is not None:
            x, y, w, h = rect
            pw = max(1, it.pixmap().width())
            it.setScale(w / pw)
            it.setPos(x, y)
        it.show()
        if name == self.sel and self._odrag is None:
            self._show_outline(None)

    def set_box(self, pil_img, rect=None):
        """The live score box (drawn at 2x) at rect, or hidden."""
        if pil_img is None:
            self.set_overlay("board", None)
            return
        if rect is None:
            fw, fh = self.frame_size()
            k = fh / 1080
            rect = (40 * k, 36 * k, pil_img.width / 2 * k, pil_img.height / 2 * k)
        self.set_overlay("board", pil_img, rect)

    def _ovl_at(self, p):
        """(name, item) of the topmost shown overlay under scene point p, else (None, None)."""
        best = (None, None)
        for name, it in self.ovl.items():
            if it.isVisible() and it.sceneBoundingRect().contains(p):
                if best[1] is None or it.zValue() >= best[1].zValue():
                    best = (name, it)
        return best

    def _near_corner(self, it, p):
        r = it.sceneBoundingRect()
        tol = 14 / max(1e-6, self.transform().m11())
        return abs(p.x() - r.right()) <= tol and abs(p.y() - r.bottom()) <= tol

    def set_sel(self, name):
        self.sel = name
        self._show_outline(None)

    def _show_outline(self, it):
        if it is None:                   # nothing under the mouse: the picked one keeps its frame
            it = self.ovl.get(self.sel)
            it = it if it is not None and it.isVisible() else None
        if it is None:
            self.outline.hide()
            self.grip.hide()
            return
        r = it.sceneBoundingRect()
        self.outline.setRect(r)
        g = 10 / max(1e-6, self.transform().m11())
        self.grip.setRect(r.right() - g, r.bottom() - g, g, g)
        self.outline.show()
        self.grip.show()

    def _native(self, sz):
        if sz.width() > 0:
            self.item.setSize(sz)
            self.clip.setRect(0, 0, sz.width(), sz.height())
            self._apply_tilt()
            self._fit()

    def set_tilt(self, deg=0.0, zoom=1.0):
        """Show the picture rotated by deg (clockwise, like ffmpeg's rotate) and zoomed, inside the frame."""
        if (deg, zoom) != self.tilt:
            self.tilt = (deg, zoom)
            self._apply_tilt()

    def _apply_tilt(self):
        self.item.setTransformOriginPoint(self.item.boundingRect().center())
        self.item.setRotation(self.tilt[0])
        self.item.setScale(self.tilt[1])

    def _fit(self):
        r = self.item.boundingRect()
        self.scene().setSceneRect(r)
        self.fitInView(r, Qt.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def showEvent(self, e):
        super().showEvent(e)
        self._fit()

    def set_marker(self, xf=None, yf=None):
        if xf is None:
            self.marker.hide()
            return
        r = self.item.boundingRect()
        self.marker.setPos(self.item.mapToScene(QPointF(r.x() + xf * r.width(), r.y() + yf * r.height())))
        self.marker.show()

    def mousePressEvent(self, e):
        p = self.mapToScene(e.position().toPoint())
        name, it = self._ovl_at(p)
        if e.button() == Qt.RightButton and it is not None and name.startswith("text:"):
            self.overlayMenu.emit(name, e.globalPosition().toPoint())
            return
        if e.button() == Qt.LeftButton:
            self.overlayPicked.emit(name if it is not None and name.startswith("text:") else "")
        if it is not None and not e.modifiers() and e.button() == Qt.LeftButton:
            self._odrag = {"name": name, "it": it, "p0": p, "pos0": it.pos(), "sc0": it.scale(),
                           "w0": it.sceneBoundingRect().width(), "resize": self._near_corner(it, p), "moved": False}
            return
        q = self.item.mapFromScene(p)                 # picture coordinates, also when shown straightened
        r = self.item.boundingRect()
        if r.contains(q) and r.width() > 0:
            self.clicked.emit((q.x() - r.x()) / r.width(), (q.y() - r.y()) / r.height(), e.modifiers())
        super().mousePressEvent(e)


def _vv_move(self, e):
    p = self.mapToScene(e.position().toPoint())
    d = self._odrag
    if d is not None:
        dx, dy = p.x() - d["p0"].x(), p.y() - d["p0"].y()
        if not d["moved"] and max(abs(dx), abs(dy)) * self.transform().m11() < 3:
            return
        d["moved"] = True
        it = d["it"]
        fw, fh = self.frame_size()
        if d["resize"]:
            w = max(d["w0"] * 0.3, min(d["w0"] * 4, d["w0"] + dx, fw))
            it.setScale(d["sc0"] * w / d["w0"])
        else:
            r = it.sceneBoundingRect()
            x = min(max(0.0, d["pos0"].x() + dx), max(0.0, fw - r.width()))
            y = min(max(0.0, d["pos0"].y() + dy), max(0.0, fh - r.height()))
            it.setPos(x, y)
        self._show_outline(it)
        return
    name, it = self._ovl_at(p)
    self._show_outline(it)
    self.viewport().setCursor(Qt.SizeFDiagCursor if it is not None and self._near_corner(it, p) else
                              Qt.SizeAllCursor if it is not None else Qt.ArrowCursor)
    QGraphicsView.mouseMoveEvent(self, e)


def _vv_release(self, e):
    d = self._odrag
    if d is None:
        return QGraphicsView.mouseReleaseEvent(self, e)
    self._odrag = None
    if not d["moved"]:
        if d["name"] == "board":
            self.boxClicked.emit()
        return
    it = d["it"]
    fw, fh = self.frame_size()
    self.overlayMoved.emit(d["name"], it.pos().x() / fw, it.pos().y() / fh, it.scale() / max(1e-9, d["sc0"]))


def _vv_double(self, e):
    name, it = self._ovl_at(self.mapToScene(e.position().toPoint()))
    if it is not None:
        self.overlayDouble.emit(name)
        return
    QGraphicsView.mouseDoubleClickEvent(self, e)


def _vv_leave(self, e):
    if self._odrag is None:
        self._show_outline(None)
    QGraphicsView.leaveEvent(self, e)


VideoView.mouseMoveEvent = _vv_move
VideoView.mouseReleaseEvent = _vv_release
VideoView.mouseDoubleClickEvent = _vv_double
VideoView.leaveEvent = _vv_leave


class VideoPanel(QWidget):
    """A video with play / pause, a position slider and a time label. position(): seconds."""
    positionChanged = Signal(float)

    def __init__(self, parent=None, time_fn=None):
        super().__init__(parent)
        self.time_fn = time_fn or (lambda s: hms(s))
        self.view = VideoView(self)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.view.item)
        self.btn = QPushButton()
        self.btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn.setFocusPolicy(Qt.NoFocus)
        self.btn.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setFocusPolicy(Qt.NoFocus)
        self.slider.sliderMoved.connect(lambda v: self.player.setPosition(v))
        self.slider.sliderPressed.connect(lambda: self.player.setPosition(self.slider.value()))
        self.tl = QLabel("0:00")
        self.tl.setMinimumWidth(110)
        self.vol = QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(80)
        self.vol.setMaximumWidth(90)
        self.vol.setFocusPolicy(Qt.NoFocus)
        self.vol.valueChanged.connect(lambda v: self.audio.setVolume(v / 100))
        self.audio.setVolume(0.8)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.btn)
        row.addWidget(self.slider, 1)
        row.addWidget(self.tl)
        self.rate = 1.0
        self.ratebtn = QPushButton("1×")
        self.ratebtn.setFocusPolicy(Qt.NoFocus)
        self.ratebtn.setFixedWidth(54)
        self.ratebtn.setToolTip("Playback speed (click, or Ctrl+↑ faster / Ctrl+↓ slower): 1×, 1.25×, 1.5×, 2×. For long rallies where "
                                "only the ending matters.")
        self.ratebtn.clicked.connect(lambda: self.step_rate(1, wrap=True))
        row.addWidget(self.ratebtn)
        spk = QLabel("🔊")
        spk.setToolTip("Volume")
        self.spk = spk
        row.addWidget(spk)
        row.addWidget(self.vol)
        self.row = row
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view, 1)
        lay.addLayout(row)
        self._pending = None
        self._ap = None                         # levelled sound played beside the video (use_audio)
        self._ap_seek = 0.0
        self.player.playbackStateChanged.connect(self._ap_state)
        self.player.durationChanged.connect(lambda d: self.slider.setRange(0, int(d)))
        self.player.positionChanged.connect(self._pos)
        self.player.playbackStateChanged.connect(self._state)
        self.player.mediaStatusChanged.connect(self._status)
        self.player.errorOccurred.connect(self._error)
        self.on_error = None                  # the review window says it in its banner

    def _error(self, _e, s):
        self.tl.setText(th("video error: " + s))
        if self.on_error:
            self.on_error(s)

    def load(self, path):
        self._ap_detach()
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.player.setPlaybackRate(self.rate)

    def use_audio(self, path):
        """Play this sound file in step with the video instead of the video's own sound (audio_boost.py: a very quiet
        recording levelled louder). self.audio becomes the file's output, so volume / mute keep working."""
        self._ap_detach()
        out = QAudioOutput(self)
        out.setVolume(self.audio.volume())
        out.setMuted(self.audio.isMuted())
        ap = QMediaPlayer(self)
        ap.setAudioOutput(out)
        ap.setSource(QUrl.fromLocalFile(str(path)))
        ap.setPlaybackRate(self.rate)
        self._own = self.audio
        self._own.setMuted(True)
        self.audio, self._ap = out, ap
        ap.setPosition(self.player.position())
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            ap.play()
        self.spk.setToolTip("Volume. This recording's sound is very quiet, so it plays levelled louder here (the "
                            "video file is unchanged).")

    def _ap_detach(self):
        if self._ap is None:
            return
        self._ap.stop()
        self._ap.setSource(QUrl())
        self._own.setVolume(self.audio.volume())
        self._own.setMuted(self.audio.isMuted())
        self.audio, self._ap = self._own, None
        self.spk.setToolTip("Volume")

    def _ap_state(self, st):
        if self._ap is None:
            return
        if st == QMediaPlayer.PlaybackState.PlayingState:
            self._ap.setPosition(self.player.position())
            self._ap.play()
        elif st == QMediaPlayer.PlaybackState.PausedState:
            self._ap.pause()
        else:
            self._ap.stop()

    def _ap_sync(self, ms):
        """Keep the sound within ~0.3 s of the picture (after seeks, and any drift); at most one re-seek a second, so
        a sound that is still buffering is not seeked over and over."""
        if self._ap is None or abs(self._ap.position() - ms) < 300 or time.time() - self._ap_seek < 1.0:
            return
        self._ap_seek = time.time()
        self._ap.setPosition(ms)

    RATES = (1.0, 1.25, 1.5, 2.0)

    def fast(self, on, rate=4.0):
        """Preview cuts' fast middle: play at `rate`, sound off; off -> back to the chosen speed and sound."""
        r = rate if on else self.rate
        self.player.setPlaybackRate(r)
        if self._ap is not None:
            self._ap.setPlaybackRate(r)
        if on:
            self._was_muted = self.audio.isMuted()
            self.audio.setMuted(True)
        else:
            self.audio.setMuted(getattr(self, "_was_muted", False))

    def step_rate(self, d, wrap=False):
        """Faster / slower playback (the user 2026-12-04). Keeps the speed for the next points until changed."""
        i = self.RATES.index(self.rate) if self.rate in self.RATES else 0
        i = (i + d) % len(self.RATES) if wrap else max(0, min(len(self.RATES) - 1, i + d))
        self.rate = self.RATES[i]
        self.player.setPlaybackRate(self.rate)
        if self._ap is not None:
            self._ap.setPlaybackRate(self.rate)
        self.ratebtn.setText(f"{self.rate:g}×")
        self.ratebtn.setStyleSheet("" if self.rate == 1.0 else "font-weight: bold; color: #e08a00;")
        return self.rate

    def _status(self, st):
        if st in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia) and self._pending:
            ms, play = self._pending
            self._pending = None
            if play:
                self.player.setPosition(ms)
                self.player.play()
            else:
                self._peek(ms)                     # first frame on screen, not black

    def _peek(self, ms):
        """Show the frame at ms without playing (the user 2026-12-02: the review opened on a black frame until Play).
        The Windows player draws nothing before it has played: play a moment muted, then pause there."""
        was = self.audio.isMuted()
        self.audio.setMuted(True)
        self.player.setPosition(ms)
        self.player.play()

        def back():
            self.player.pause()
            self.player.setPosition(ms)
            self.audio.setMuted(was)
        QTimer.singleShot(250, self, back)       # tied to the panel: never runs after its window is gone

    def seek(self, sec, play=True):
        ms = int(max(0.0, sec) * 1000)
        if self.player.mediaStatus() in (QMediaPlayer.MediaStatus.LoadingMedia, QMediaPlayer.MediaStatus.NoMedia):
            self._pending = (ms, play)
            return
        self.player.setPosition(ms)
        if play:
            self.player.play()

    def toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def position(self):
        return self.player.position() / 1000.0

    def _pos(self, ms):
        if not self.slider.isSliderDown():
            self.slider.setValue(ms)
        self.tl.setText(th(self.time_fn(ms / 1000.0)))
        self._ap_sync(ms)
        self.positionChanged.emit(ms / 1000.0)

    def _state(self, st):
        icon = QStyle.SP_MediaPause if st == QMediaPlayer.PlaybackState.PlayingState else QStyle.SP_MediaPlay
        self.btn.setIcon(self.style().standardIcon(icon))

    def stop(self):
        self._ap_detach()
        self.player.stop()
        self.player.setSource(QUrl())


class RawTimeline(QWidget):
    """The timeline under the review video (the user 2026-11-22: "you know where you are in the raw footage the whole
    time"). Top strip: the whole thing; middle strip: a zoomed stretch (mouse wheel zooms); bottom strip (only when
    there are text boxes): the text track. The cut points are blocks (number inside when there is room; current point
    orange, added by hand green, marked points darker); the playhead is red. Click or drag the strips to seek.
    Two views:
    - raw (scoring): the whole recording, gaps and all;
    - cut (Preview cuts, the user 2026-12-04): the video as it will be rendered, the kept clips end to end with the
      slo-mo replays as blocks between them, so the timeline is the real length.
    Overview zoom (the user 2026-12-04): drag across the top strip to zoom the middle strip to that stretch, mouse wheel
    over it zooms around the pointer, double-click = back to following the playhead.
    Clip handles (the user 2026-11-24): when a point is picked, the middle strip shows just that clip plus room on each
    side; dragging its left / right edge moves the start / end (0.1 s steps, never into the neighbouring clips) and emits
    edgeDragged(which, change) on release. Dragging anywhere else pans like a map (and follows again).
    Text track: each text box is a bar; drag it to move, drag its right end to change how long it shows, double-click
    to change the words, click to pick it (Delete removes it), right-click for a menu (textChanged / textEdit / textPicked /
    textMenu)."""
    seekRequested = Signal(float)
    edgeDragged = Signal(str, float)        # "start" / "end", change in seconds (on release)
    edgeGrabbed = Signal()                  # a handle was taken: the video pauses, so the current clip stays the same one
    edgeMoving = Signal(float)              # the dragged edge's time, while dragging (to show that frame)
    hovered = Signal(float, QPoint)         # time under the mouse and where (t < 0 = left the timeline), for a preview
    textChanged = Signal(int, float, float)  # text box n moved / stretched: new raw start, new length (video seconds)
    textEdit = Signal(int)
    clipEdit = Signal()             # double-click on the clips strip: Preview cuts <-> the clip in the raw view
    textPicked = Signal(int)        # its bar was clicked (-1 = the timeline somewhere else)
    textMenu = Signal(int, QPoint)
    HANDLE_PX = 7                           # hit zone each side of a clip edge
    TRACK_H = 13

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points, self.added, self.marked, self.cur = [], set(), set(), -1
        self.loose = set()                  # points marked "not a point": their clips give way to a neighbour's edge
        self.trouble, self.longs = {}, {}   # {point: "flag" | "check"}, {point: seconds after the last hit}
        self.rdur, self.t, self.span = 1.0, 0.0, 180.0
        self.focus = False                  # middle strip fixed on the current clip (not following the playhead)
        self.view = None                    # middle strip fixed on a stretch picked on the overview (axis times)
        self.zoomed = False                 # the user zoomed (wheel / overview): keep it from point to point
        self.cut = None                     # cut view: {"pieces": [(k, s, e)], "reps": {k: seconds}}
        self.texts = []                     # [(raw pieces [(s, e)], label)] for the text track
        self._axis = None
        self._edge = None                   # while dragging a handle: (which, s0, e0, new value, frozen window, u0)
        self._sel = None                    # dragging a zoom range on the overview: (u0, u1)
        self._tdrag = None                  # dragging a text bar
        self.tsel = None                    # the picked one
        self._ttop = []                     # the texts from back to front, where several share the row
        self._tcycle = None                 # the bar a click brings forward when it is let go
        self._fix_height()
        self.setMouseTracking(True)
        self.setToolTip("Click or drag to go there; mouse wheel zooms the middle strip. Drag across the top strip to zoom "
                        "to that stretch, double-click it to zoom out. B = a point starts here, D = the point ends here. "
                        "Drag the orange clip's edges to trim it.")

    # ---- data
    def _fix_height(self):
        h = 52 + (self.TRACK_H + 2 if self.texts else 0)
        self.setMinimumHeight(h)
        self.setMaximumHeight(h)

    def set_data(self, points, added, marked, cur, dur=None):
        self._axis = None
        if cur != self.cur and 0 <= cur < len(points):
            self.points = list(points)
            blk = self._block(cur)
            if self.view and blk and self.view[0] <= blk[0] and blk[1] <= self.view[1]:
                pass                        # in the zoomed stretch: stay on it
            elif self.view and self.zoomed:  # left the zoomed stretch: follow the playhead at that zoom
                self.span = self.view[1] - self.view[0]
                self.view = None
            elif not self.zoomed:
                self.focus = True           # a point was picked: show that clip, still
            # zoomed by hand (the user 2026-12-04): keep that zoom from point to point, following the playhead
        self.points, self.added, self.marked, self.cur = list(points), set(added), set(marked), cur
        if dur:
            self.rdur = max(dur, 1.0)
        elif points:
            self.rdur = max(self.rdur, points[-1][1] + 60.0)
        self._axis = None
        self.update()

    def set_cut(self, cut):
        """cut = {"pieces": [(k, s, e)], "reps": {k: seconds}} for the cut view (Preview cuts), None for the raw view."""
        if cut != self.cut:
            if (cut is None) != (self.cut is None):
                self.view = None            # other time axis: a zoomed stretch means nothing there
            self.cut = cut
            self._axis = None
            self.update()

    def set_texts(self, texts):
        """[(raw pieces [(s, e)], label)] = the text track (hidden when empty)."""
        if texts != self.texts:
            had = bool(self.texts)
            if len(texts) != len(self.texts):        # one came or went: the numbers are others now
                self._ttop = []
            self.texts = list(texts)
            if had != bool(self.texts):
                self._fix_height()
            self.update()

    def set_marks(self, trouble, longs):
        """Trouble map (the user 2026-12-04): flagged points red and points to check amber on the whole-match strip;
        clips that may run long get their part after the last racket hit striped in the middle strip."""
        if trouble != self.trouble or longs != self.longs:
            self.trouble, self.longs = dict(trouble), dict(longs)
            self.update()

    def set_pos(self, t):
        self.t = t
        if self.focus and self._edge is None:
            a, b = self._win()
            if not a <= self._u(t) <= b:      # played / jumped away from the clip: follow the playhead again
                self.focus = False
        self.update()

    # ---- the time axis: raw seconds (raw view) or seconds of the rendered video (cut view)
    def _ax(self):
        """[(kind, k, u0, u1, s, e)]: every block on the axis; kind "pt" (s, e raw) or "rep" (slo-mo after point k)."""
        if self._axis is not None:
            return self._axis
        out = []
        if self.cut is None:
            out = [("pt", k, s, e, s, e) for k, (s, e) in enumerate(self.points)]
        else:
            u = 0.0
            for k, s, e in self.cut["pieces"]:
                out.append(("pt", k, u, u + (e - s), s, e))
                u += e - s
                if self.cut["reps"].get(k):
                    out.append(("rep", k, u, u + self.cut["reps"][k], e, e))
                    u += self.cut["reps"][k]
        self._axis = out
        return out

    def _dur(self):
        if self.cut is None:
            return self.rdur
        ax = self._ax()
        return max(1.0, ax[-1][3]) if ax else 1.0

    def _u(self, t):
        """Raw second -> axis time (cut view: a moment in a gap goes to the start of the next clip)."""
        if self.cut is None:
            return t
        last = 0.0
        for kind, k, u0, u1, s, e in self._ax():
            if kind != "pt":
                continue
            if s <= t <= e:
                return u0 + (t - s)
            if t < s:
                return u0
            last = u1
        return last

    def _raw(self, u):
        """Axis time -> raw second (cut view: inside a replay block = the end of its point)."""
        if self.cut is None:
            return u
        ax = self._ax()
        for kind, k, u0, u1, s, e in ax:
            if u0 <= u < u1 or (kind == "pt" and u == u1):
                return s + (u - u0) if kind == "pt" else e
        pts = [x for x in ax if x[0] == "pt"]
        return pts[-1][5] if pts and u > 0 else (pts[0][4] if pts else 0.0)

    def _block(self, k):
        """(u0, u1) of point k on the axis, or None (cut view: a dropped clip)."""
        if self.cut is None:
            return tuple(self.points[k]) if 0 <= k < len(self.points) else None
        for kind, kk, u0, u1, s, e in self._ax():
            if kind == "pt" and kk == k:
                return u0, u1
        return None

    def _focus_win(self):
        a, b = self._block(self.cur)
        m = max(10.0, 0.25 * (b - a))
        return max(0.0, a - m), b + m

    def _win(self):
        if self._edge is not None:
            return self._edge[4]
        if self.focus and self._block(self.cur):
            return self._focus_win()
        if self.view:
            return self.view
        dur = self._dur()
        span = min(self.span, dur)
        a = min(max(0.0, self._u(self.t) - span / 2), max(0.0, dur - span))
        return a, a + span

    def _x(self, u, a, b):
        return (u - a) / max(1e-6, b - a) * self.width()

    def _ov_h(self):
        return 14

    def _mid(self):
        """(top, height) of the middle strip."""
        return self._ov_h() + 4, 52 - self._ov_h() - 6

    def pick(self, n):
        """Text or meme n is the picked one (None = none): its bar comes to the front of the row."""
        self.tsel = n
        if n is not None:
            self._ttop = [k for k in self._ttop if k != n] + [n]
        self.update()

    def _stack(self, a, b):
        """The text bars from back to front, each with the bars it shares its time with: [(bar, [the others' numbers])].
        They share one row: a row each took height from the video (the user 2026-12-30)."""
        top = {n: k for k, n in enumerate(self._ttop)}
        if self.tsel is not None:
            top[self.tsel] = 1e6
        bars = sorted(self._text_bars(a, b), key=lambda x: (top.get(x[0], -1), x[0]))
        ext = {x[0]: (min(s for s, _ in x[4]), max(e for _, e in x[4])) for x in bars}
        return [(x, [m for m, (s, e) in ext.items() if m != x[0] and s < ext[x[0]][1] - 0.02 and ext[x[0]][0] < e - 0.02])
                for x in bars]

    def _track_y(self):
        return 52 + 1 if self.texts else None

    def _text_us(self, n):
        return [(self._u(s), self._u(e)) for s, e in self.texts[n][0]]

    def _text_bars(self, a, b):
        """[(n, x0, x1, label, axis pieces)] of the text bars: each text's pieces drawn on the axis."""
        out = []
        for n, (pieces, label) in enumerate(self.texts):
            us = self._text_us(n)
            if not us:
                continue
            u0, u1 = min(x for x, _ in us), max(y for _, y in us)
            out.append((n, self._x(u0, a, b), self._x(u1, a, b), label, us))
        return out

    def _handle_at(self, pos):
        """"start" / "end" when pos is on the current clip's edge in the middle strip, else None."""
        y0, zh = self._mid()
        if not y0 <= pos.y() <= y0 + zh or not self._block(self.cur):
            return None
        a, b = self._win()
        s, e = self._block(self.cur)
        dxs, dxe = abs(pos.x() - self._x(s, a, b)), abs(pos.x() - self._x(e, a, b))
        if min(dxs, dxe) > self.HANDLE_PX:
            return None
        return "start" if dxs < dxe or (dxs == dxe and pos.x() >= self._x(s, a, b)) else "end"

    def _edge_limits(self, which):
        """Where the dragged edge may go (raw seconds): at least 1 s of clip, never into a neighbouring clip, unless that one is marked "not a
        point": it gives way."""
        i, (s, e) = self.cur, self.points[self.cur]
        least = min(1.0, e - s)              # a clip already under 1 s: pulling its start in pushed it out (2026-12-29)
        if which == "start":
            lo = (self.points[i - 1][0] + 0.55 if i - 1 in self.loose else self.points[i - 1][1] + 0.05) if i > 0 else 0.0
            return min(lo, s), e - least
        hi = self.points[i + 1][0] - 0.05 if i + 1 < len(self.points) else self.rdur
        if i + 1 in self.loose:
            hi = max(hi, self.points[i + 1][1] - 0.55)
        return s + least, max(hi, e)

    # ---- drawing
    def paintEvent(self, ev):
        p = QPainter(self)
        w, h = self.width(), self.height()
        oh = self._ov_h()
        dur = self._dur()
        ax = self._ax()
        p.fillRect(0, 0, w, h, QColor(th("#eef1f5")))
        # overview: the whole match (raw) / the whole video (cut)
        p.fillRect(0, 0, w, oh, QColor(th("#dfe4ea")))
        for kind, k, u0, u1, s, e in ax:
            x0, x1 = u0 / dur * w, u1 / dur * w
            if kind == "rep":
                p.fillRect(QRect(int(x0), 2, max(1, int(x1 - x0)), oh - 4), QColor(th("#8e44ad")))
                continue
            tr = self.trouble.get(k)
            col = ("#e08a00" if k == self.cur else "#d32f2f" if tr == "flag" else "#f0b400" if tr == "check" else
                   "#2f9e5b" if k in self.added else "#5b7fb0")
            wd = max(1 if not tr else 3, int(x1 - x0))
            if self.cut is not None:
                wd = max(1, int(x1) - int(x0) - 1)        # end to end: a hairline between clips
            p.fillRect(QRect(int(x0), 2, wd, oh - 4), QColor(th(col)))
        a, b = self._win()
        if self.view and not self.focus and self._edge is None:
            p.fillRect(QRect(int(a / dur * w), 0, max(2, int((b - a) / dur * w)), oh), QColor(31, 111, 209, 50))
        p.setPen(QPen(QColor(th("#1d2633")), 1))
        p.drawRect(QRect(int(a / dur * w), 0, max(2, int((b - a) / dur * w)), oh - 1))
        if self._sel:
            u0, u1 = sorted(self._sel)
            p.fillRect(QRect(int(u0 / dur * w), 0, max(2, int((u1 - u0) / dur * w)), oh), QColor(224, 138, 0, 110))
        # middle strip
        y0, zh = self._mid()
        p.fillRect(0, y0, w, zh, QColor(th("#fafbfc")))
        f = QFont(self.font()); f.setPointSize(8); p.setFont(f)
        for kind, k, u0, u1, s, e in ax:
            if u1 < a or u0 > b:
                continue
            x0, x1 = self._x(u0, a, b), self._x(u1, a, b)
            if kind == "rep":
                r = QRect(int(x0), y0 + 2, max(2, int(x1 - x0) - 1), zh - 4)
                p.fillRect(r, QColor(th("#8e44ad")))
                p.fillRect(r, QBrush(QColor(255, 255, 255, 90), Qt.Dense6Pattern))
                if r.width() > 34:
                    p.setPen(QColor("white"))
                    p.drawText(r, Qt.AlignCenter, "slo-mo")
                continue
            col = ("#f3cf9a" if k == self.cur and self._edge is not None else    # dragging: the old extent, faint
                   "#e08a00" if k == self.cur else "#2f9e5b" if k in self.added else
                   "#3e5f8f" if k in self.marked else "#7d9cc7")
            r = QRect(int(x0), y0 + 2, max(2, int(x1 - x0) - (1 if self.cut is not None else 0)), zh - 4)
            p.fillRect(r, QColor(th(col)))
            if k in self.longs and k != self.cur:     # maybe long: the stretch after the last racket hit, striped
                xl = self._x(u1 - self.longs[k], a, b)
                tr_ = QRect(int(xl), y0 + 2, max(3, int(x1 - xl)), zh - 4)
                p.fillRect(tr_, QColor(th("#8e44ad")))
                p.fillRect(tr_, QBrush(QColor(255, 255, 255, 110), Qt.BDiagPattern))
            if r.width() > 18:
                p.setPen(QColor("white"))
                p.drawText(r, Qt.AlignCenter, str(k + 1))
        blk = self._block(self.cur)
        if blk:                                       # drag handles on the current clip's edges
            s, e = blk
            if self._edge is not None:
                which, s0, e0, v, _, u0 = self._edge
                if which == "start":
                    s = u0 + (v - s0)
                else:
                    e = u0 + (v - e0)
                xs, xe = self._x(s, a, b), self._x(e, a, b)    # the clip as it will be
                p.fillRect(QRect(int(xs), y0 + 2, max(2, int(xe - xs)), zh - 4), QColor(th("#e08a00")))
            for which, tt in (("start", s), ("end", e)):
                if a <= tt <= b:
                    x = int(self._x(tt, a, b))
                    hx = x if which == "start" else x - 4
                    p.fillRect(QRect(hx, y0, 4, zh), QColor(th("#7a4a00")))
                    p.fillRect(QRect(hx + 1, y0 + zh // 2 - 4, 2, 8), QColor("white"))
            if self._edge is not None:
                which, s0, e0, v, _, u0 = self._edge
                d = v - (s0 if which == "start" else e0)
                txt = f"{which} {d:+.1f} s  ({hms(int(v))}.{int(round(v * 10)) % 10})"
                fm = p.fontMetrics()
                tw, th_ = fm.horizontalAdvance(txt) + 8, fm.height() + 2
                x = int(self._x(u0 + d, a, b))
                bx = min(max(0, x - tw // 2), max(0, w - tw))
                br = QRect(bx, y0 + (zh - th_) // 2, tw, th_)
                p.fillRect(br, QColor(29, 38, 51, 225))
                p.setPen(QColor("white"))
                p.drawText(br, Qt.AlignCenter, txt)
        # time ticks every 30 s (every 5 min when zoomed far out)
        p.setPen(QPen(QColor(th("#9aa3b2")), 1))
        step = 30 if b - a <= 1800 else 300
        t0 = (int(a) // step + 1) * step
        for tt in range(t0, int(b), step):
            x = int(self._x(tt, a, b))
            p.drawLine(x, y0 + zh - 4, x, y0 + zh)
        # text track
        ty = self._track_y()
        if ty is not None:
            p.fillRect(0, ty, w, self.TRACK_H, QColor(th("#e6e9ee")))
            stack = self._stack(a, b)
            order = [x[0] for x, _ in stack]
            for (n, x0, x1, label, us), others in stack:
                behind = any(order.index(m) > order.index(n) for m in others)
                if self._tdrag and self._tdrag[0] == n:      # being dragged: drawn where it will go
                    _, _, _, _, _, nu, nl = self._tdrag
                    us = [(nu, nu + nl)]
                    x0, x1 = self._x(nu, a, b), self._x(nu + nl, a, b)
                for u0, u1 in us:
                    r = QRect(int(self._x(u0, a, b)), ty + 1, max(3, int(self._x(u1, a, b) - self._x(u0, a, b))),
                              self.TRACK_H - 2)
                    p.fillRect(r, QColor(th("#a9cdb1" if behind else "#2e8540")))
                r = QRect(int(x0), ty + 1, max(3, int(x1 - x0)), self.TRACK_H - 2)
                count = 16 if others and not behind and r.width() > 40 else 0
                if count:                                # how many are here at the same time
                    c = QRect(r.right() - 3 - count, r.top() + 1, count - 2, r.height() - 2)
                    p.fillRect(c, QColor("#ffffff"))
                    p.setPen(QColor("#1b5e2a"))
                    p.drawText(c, Qt.AlignCenter, str(len(others) + 1))
                if r.width() > 24:
                    p.setPen(QColor(th("#1b5e2a") if behind else "white"))
                    p.drawText(r.adjusted(3, 0, -3 - count, 0), Qt.AlignVCenter | Qt.AlignLeft,
                               p.fontMetrics().elidedText(label if label.startswith("🖼") else "T " + label, Qt.ElideRight, max(1, r.width() - 6 - count)))
                p.fillRect(QRect(int(x1) - 3, ty + 1, 3, self.TRACK_H - 2), QColor(th("#1b5e2a")))
                if n == self.tsel:
                    p.setPen(QPen(QColor("#f59e0b"), 2))
                    p.drawRect(r.adjusted(0, 0, -1, -1))
        # playhead
        pin = getattr(self, "_pin_t", None)
        if self._edge is not None and pin is not None:        # dragging an edge: where the video was paused, dashed
            p.setPen(QPen(QColor(th("#d32f2f")), 2, Qt.DashLine))
            xp = int(self._x(self._u(pin), a, b))
            p.drawLine(xp, y0, xp, y0 + zh)
        p.setPen(QPen(QColor(th("#d32f2f")), 2))
        uu = self._u(self.t)
        x = int(self._x(uu, a, b))
        p.drawLine(x, y0, x, y0 + zh + (self.TRACK_H + 3 if ty is not None else 0))
        x = int(uu / dur * w)
        p.drawLine(x, 0, x, oh)
        p.end()

    # ---- mouse
    def _u_at(self, pos):
        w = max(1, self.width())
        if pos.y() <= self._ov_h():
            return max(0.0, min(self._dur(), pos.x() / w * self._dur()))
        a, b = self._win()
        return a + pos.x() / w * (b - a)

    def _t_at(self, pos):
        return self._raw(self._u_at(pos))

    def _several(self, pos):
        return sum(x0 <= pos.x() <= x1 for _, x0, x1, _, _ in self._text_bars(*self._win())) > 1

    def _text_at(self, pos):
        """(n, "move" | "end") for a text bar under pos, else None."""
        ty = self._track_y()
        if ty is None or not ty <= pos.y() <= ty + self.TRACK_H:
            return None
        a, b = self._win()
        for (n, x0, x1, label, us), _ in reversed(self._stack(a, b)):       # the front one first
            if abs(pos.x() - x1) <= 5:
                return n, "end"
            if x0 <= pos.x() <= x1:
                return n, "move"
        return None

    def mousePressEvent(self, ev):
        self.hovered.emit(-1.0, QPoint())             # no preview while dragging: the video itself follows
        pos = ev.position().toPoint()
        self._ignore_release = ev.button() != Qt.LeftButton
        if self._ignore_release:            # right / middle button: only the text bar menu, never a seek
            hit = self._text_at(pos)
            if hit and ev.button() == Qt.RightButton:
                self.textMenu.emit(hit[0], ev.globalPosition().toPoint())
            return
        hit = self._text_at(pos)
        self._tcycle = None
        if hit:
            n, what = hit
            self._tpress = n
            if n == self.tsel and what == "move":        # already the front one: a plain click brings the next one forward
                a, b = self._win()
                self._tcycle = next((x[0] for x, _ in self._stack(a, b) if x[0] != n and x[1] <= pos.x() <= x[2]), None)
        self.textPicked.emit(hit[0] if hit else -1)
        if hit:
            us = self._text_us(n)
            u0 = us[0][0]
            length = sum(e - s for s, e in self.texts[n][0])
            self._tdrag = (n, what, self._u_at(pos), u0, length, u0, length)
            return
        h = self._handle_at(pos) if ev.button() == Qt.LeftButton else None
        if h:                                       # grab the current clip's edge
            s0, e0 = self.points[self.cur]
            bs, be = self._block(self.cur)
            self._edge = (h, s0, e0, s0 if h == "start" else e0, self._win(), bs if h == "start" else be)
            self._edge_k, self._edge_w = self.cur, max(1, self.width())     # the width it was grabbed at, whatever moves meanwhile
            self.edgeGrabbed.emit()
            # where the video was paused stays marked while dragging (the video itself follows the edge), and the
            # edge snaps to it: pause on the moment, then drag the edge to it (the user 2026-12-09)
            self._pin_t = self.t
            self._drag_ov, self._dragged = False, True
            self.update()
            return
        self._drag_ov = pos.y() <= self._ov_h()
        self._drag_win = self._win()
        self._drag_x = ev.position().x()
        self._cur_at_press = self._u(self.t)
        self._drag_u = self._u_at(pos)
        self._dragged = False
        self._sel = None

    def mouseMoveEvent(self, ev):
        pos = ev.position().toPoint()
        if self._tdrag is not None:
            n, what, up, u0, ln, _, _ = self._tdrag
            d = self._u_at(pos) - up
            if what == "move":
                nu, nl = max(0.0, min(self._dur() - 0.5, u0 + d)), ln
            else:
                nu, nl = u0, max(0.5, round((ln + d) * 10) / 10)
            self._tdrag = (n, what, up, u0, ln, nu, nl)
            self.setCursor(Qt.SizeHorCursor if what == "end" else Qt.ClosedHandCursor)
            self.update()
            return
        if self._edge is not None:
            which, s0, e0, _, (a, b), ue0 = self._edge
            t0 = s0 if which == "start" else e0
            t = t0 + (a + pos.x() / self._edge_w * (b - a) - ue0)
            pin = getattr(self, "_pin_t", None)
            if pin is not None:
                up = self._u(pin)
                if abs(ue0 + (t - t0) - up) / max(1e-6, b - a) * self._edge_w <= 8:
                    t = t0 + (up - ue0)                                # snap to where the video was paused
            lo, hi = self._edge_limits(which)
            d = round((min(hi, max(lo, t)) - t0) * 10) / 10.0      # 0.1 s steps
            while t0 + d < lo - 1e-6:
                d = round(d + 0.1, 1)
            while t0 + d > hi + 1e-6:
                d = round(d - 0.1, 1)
            v = t0 + d
            if abs(v - self._edge[3]) > 1e-6:
                self._edge = (which, s0, e0, v, (a, b), ue0)
                self.edgeMoving.emit(v)
                self.update()
            return
        if not ev.buttons() & Qt.LeftButton:
            # the middle strip is dragged like a map: a grab hand there (the user 2026-12-02); <-> on the clip edges
            hit = self._text_at(pos)
            self.setCursor(Qt.SizeHorCursor if (self._handle_at(pos) or (hit and hit[1] == "end")) else
                           Qt.OpenHandCursor if hit else
                           Qt.CrossCursor if pos.y() <= self._ov_h() else Qt.OpenHandCursor)
            if hit:
                self.setToolTip(f"{self.texts[hit[0]][1]}\nDrag to move it, drag its right end to show it longer "
                                f"or shorter, double-click to change it. Delete or right-click removes it."
                                + ("\nThere is more than one here: click again for the next." if self._several(pos) else ""))
            self.hovered.emit(self._t_at(pos), self.mapToGlobal(pos))
            return
        if getattr(self, "_drag_ov", True):
            # the overview: a drag picks a stretch to zoom the middle strip to (the user 2026-12-04)
            u = self._u_at(pos)
            if abs(ev.position().x() - self._drag_x) >= 4 or self._dragged:
                self._dragged = True
                self._sel = (self._drag_u, u)
                self.update()
            return
        # the zoomed strip is grabbed like a map (the user 2026-11-22: dragging right moved it left): dragging right
        # pulls the footage right = earlier; a plain click still seeks (on release)
        a, b = self._drag_win
        dx = pos.x() - self._drag_x
        if abs(dx) < 3 and not self._dragged:
            return
        if not self._dragged and (self.focus or self.view):   # panning: leave the still view and follow again
            self.focus = False
            self.view = None
            self.span = b - a
        if not self._dragged:
            self.setCursor(Qt.ClosedHandCursor)
        self._dragged = True
        u = self._cur_at_press - dx / max(1, self.width()) * (b - a)
        self.seekRequested.emit(self._raw(max(0.0, min(self._dur(), u))))

    def mouseReleaseEvent(self, ev):
        if getattr(self, "_ignore_release", False):
            self._ignore_release = False
            return
        if self._tdrag is not None:
            n, what, up, u0, ln, nu, nl = self._tdrag
            self._tdrag = None
            self.update()
            if abs(nu - u0) > 0.05 or abs(nl - ln) > 0.05:
                self.textChanged.emit(n, self._raw(nu), nl)
            elif self._tcycle is not None:
                self.textPicked.emit(self._tcycle)
            self._tcycle = None
            return
        if self._edge is not None:
            which, s0, e0, v, _, _ = self._edge
            self._edge = None
            self._pin_t = None
            d = round(v - (s0 if which == "start" else e0), 1)
            self.update()
            if d and self._edge_k == self.cur:           # else another clip became the current one meanwhile: not that one's edge
                self.edgeDragged.emit(which, d)
            return
        if getattr(self, "_drag_ov", True):
            if self._sel:
                u0, u1 = sorted(self._sel)
                self._sel = None
                if u1 - u0 >= 5.0:
                    self.view = (u0, u1)
                    self.focus = False
                    self.zoomed = True
                    self.update()
                    return
            if not getattr(self, "_dragged", False):
                self.seekRequested.emit(self._raw(self._drag_u))
            self.update()
            return
        if not getattr(self, "_dragged", False):
            self.clicked_clip = True                    # a plain click (not a pan): the review may select that clip
            self.seekRequested.emit(self._raw(max(0.0, min(self._dur(), self._drag_u))))
            self.clicked_clip = False
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, ev):
        self._ignore_release = True          # Qt sends one more release: it read as a click on the other time axis (2026-12-29)
        pos = ev.position().toPoint()
        hit = self._text_at(pos)
        if hit:
            n = getattr(self, "_tpress", hit[0])     # the one under the first click: that click may have brought the next one forward
            n = n if n < len(self.texts) else hit[0]
            self.textPicked.emit(n)
            self.textEdit.emit(n)
            return
        if pos.y() > self._ov_h():                     # the clips strip: Preview cuts round trip (the user 2026-12-11)
            self.clipEdit.emit()
            return
        if pos.y() <= self._ov_h():                    # back to following the playhead, at the usual zoom
            self.view = None
            self.focus = False
            self.zoomed = False
            self.span = 180.0
            self.update()

    def leaveEvent(self, ev):
        if self._edge is None:
            self.setCursor(Qt.ArrowCursor)
        self.hovered.emit(-1.0, QPoint())

    def wheelEvent(self, ev):
        f = 0.8 if ev.angleDelta().y() > 0 else 1.25
        pos = ev.position().toPoint()
        dur = self._dur()
        if pos.y() <= self._ov_h() or self.view:      # zoom around the pointer and hold that stretch
            a, b = self._win()
            on_ov = pos.y() <= self._ov_h()
            c = self._u_at(pos) if on_ov else a + pos.x() / max(1, self.width()) * (b - a)
            span = max(10.0, min(dur, (b - a) * f))
            fr = 0.5 if on_ov else (c - a) / max(1e-6, b - a)
            na = min(max(0.0, c - fr * span), max(0.0, dur - span))
            self.focus = False
            self.view = (na, na + span) if span < dur * 0.999 else None
            self.span = span
            self.zoomed = True
            self.update()
            return
        if self.focus:                      # zooming: leave the still clip view, starting from its width
            a, b = self._win()
            self.focus = False
            self.span = b - a
        self.span = max(10.0, min(max(1800.0, dur), self.span * f))
        self.zoomed = True
        self.update()


class FramePeek(QLabel):
    """A small picture of the recording at the moment under the mouse on the timeline (the user 2026-12-02), so a
    spot can be found without scrubbing. Frames come from a second reader on a background thread; only the newest
    request is decoded, and frames already seen (to 0.5 s) are kept."""
    W = 288
    ready = Signal(float, QImage)

    def __init__(self, parent):
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setStyleSheet(th("background:#1d2633; color:#ffffff; border:1px solid #5a6578; padding:2px"))
        self.path, self.want, self.cache, self.busy = None, None, {}, False
        self.ready.connect(self._got)
        self._pos = QPoint()

    def peek(self, path, t, gpos, label=""):
        if t < 0 or not path:
            self.want = None
            self.hide()
            return
        if str(path) != self.path:
            self.path, self.cache = str(path), {}
        key = round(t * 2) / 2
        self.want, self._pos, self._label = key, gpos, label
        if key in self.cache:
            self._show(self.cache[key])
        elif not self.busy:
            self.busy = True
            threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        import cv2
        cap = None
        try:
            cap = cv2.VideoCapture(self.path)
            while True:
                key = self.want
                if key is None or key in self.cache:
                    break
                cap.set(cv2.CAP_PROP_POS_MSEC, key * 1000.0)
                ok, fr = cap.read()
                if not ok:
                    break
                h = int(fr.shape[0] * self.W / fr.shape[1])
                fr = cv2.cvtColor(cv2.resize(fr, (self.W, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                img = QImage(fr.data, self.W, h, 3 * self.W, QImage.Format_RGB888).copy()
                self.ready.emit(key, img)
                if self.want == key:
                    break
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
            self.busy = False

    def _got(self, key, img):
        if len(self.cache) > 400:
            self.cache.clear()
        self.cache[key] = QPixmap.fromImage(img)
        if key == self.want:
            self._show(self.cache[key])
        elif self.want is not None and self.want not in self.cache and not self.busy:
            self.busy = True
            threading.Thread(target=self._work, daemon=True).start()

    def _show(self, pm):
        self.setPixmap(pm)
        self.setToolTip("")
        self.adjustSize()
        g = self._pos
        scr = QApplication.screenAt(g) or QApplication.primaryScreen()
        r = scr.availableGeometry()
        x = min(max(r.left(), g.x() - self.width() // 2), r.right() - self.width())
        y = g.y() - self.height() - 14
        self.move(x, y if y > r.top() else g.y() + 20)
        self.show()


_REFINDING = set()        # matches whose players are being found again right now


def say_unsaved(kind, ex, tb):
    """An error in a button or key only reached gui.log: when a file couldn't be written, the user has to know (2026-12-29).
    One box at a time, at most every 30 s."""
    sys.__excepthook__(kind, ex, tb) if sys.stderr is sys.__stderr__ else traceback.print_exception(kind, ex, tb, file=sys.stderr)
    if isinstance(ex.__cause__, OSError):            # review.all_or_nothing wraps it
        ex = ex.__cause__
    if not (isinstance(ex, PermissionError) or getattr(ex, "errno", None) == 28 or getattr(ex, "winerror", None) == 112):
        return
    if threading.current_thread() is not threading.main_thread() or time.time() - say_unsaved.last < 30:
        return
    say_unsaved.last = time.time()
    QTimer.singleShot(0, lambda: QMessageBox.warning(QApplication.activeWindow(), APP_NAME, plain(ex)))


say_unsaved.last = 0.0


class UndoToast(QFrame):
    """"Point 14: Ann/Bo won · Undo" over the bottom of the video for a few seconds after each mark (the user
    2026-12-02), so a wrong key is seen and put right with one click. Never takes the keyboard focus."""
    def __init__(self, host, on_undo):
        super().__init__(host)
        self.setObjectName("toast")
        self.setStyleSheet(th("#toast {background:rgba(29,38,51,225); border-radius:8px} "
                              "QLabel {color:#ffffff; background:transparent} "
                              "QPushButton {color:#ffffff; background:#3e5f8f; border:none; border-radius:5px; "
                              "padding:3px 12px; font-weight:600} QPushButton:hover {background:#5b7fb0}"))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 6, 8, 6)
        self.txt = QLabel()
        lay.addWidget(self.txt)
        self.btn = QPushButton("↶ Undo")
        self.btn.setFocusPolicy(Qt.NoFocus)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.clicked.connect(lambda: (self.hide(), on_undo()))
        lay.addWidget(self.btn)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)
        self.setFocusPolicy(Qt.NoFocus)
        self.hide()

    def pop(self, html, sec=4.0):
        self.txt.setText(html)
        self.adjustSize()
        h = self.parentWidget()
        self.move(max(8, (h.width() - self.width()) // 2), h.height() - self.height() - 70)
        self.raise_()
        self.show()
        self.timer.start(int(sec * 1000))


class PlayerDialog(QDialog):
    def __init__(self, path, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        scr = (self.screen() or QApplication.primaryScreen()).availableGeometry()
        self.resize(min(960, scr.width() - 20), min(600, scr.height() - 40))
        lay = QVBoxLayout(self)
        # path None = still being made: the window opens at once with a busy sign (the user 2026-12-04: ~4 s of
        # nothing on screen after Preview), then set_path() plays it
        self.busy = QWidget()
        bl = QVBoxLayout(self.busy)
        bl.addStretch(1)
        self.busylbl = QLabel("⏳ Making the preview…")
        self.busylbl.setAlignment(Qt.AlignCenter)
        self.busylbl.setStyleSheet("font-size: 13pt;")
        bl.addWidget(self.busylbl)
        bar = QProgressBar()
        bar.setRange(0, 0)                 # moving bar: no percentage known
        bar.setTextVisible(False)
        bar.setFixedSize(280, 8)
        bl.addWidget(bar, 0, Qt.AlignHCenter)
        bl.addStretch(1)
        lay.addWidget(self.busy)
        self.vp = VideoPanel(self)
        lay.addWidget(self.vp)
        self.vp.setVisible(False)
        if path is not None:
            self.set_path(path)

    def set_path(self, path):
        self.busy.setVisible(False)
        self.vp.setVisible(True)
        self.vp.load(path)
        self.vp.seek(0, True)

    def set_failed(self, msg):
        self.say(f"⚠ The preview could not be made: {msg}")

    def say(self, msg):
        self.busylbl.setText(msg)
        for b in self.busy.findChildren(QProgressBar):
            b.setVisible(False)

    def closeEvent(self, e):
        self.vp.stop()
        super().closeEvent(e)


# ---------------------------------------------------------------- cut settings form (New match + Settings)
STRAIGHTEN = [("zoom", "Zoom to fill", "Rotate it level and zoom in just enough to hide the corners (recommended)"),
              ("blur", "Blurred corners", "Rotate it level with no zoom; the corners are filled with a blur"),
              ("off", "Off", "Leave the footage as filmed")]


def look_options():
    """How your videos look (2026-12-23): [(settings key, match key, label, [(value, text)])]. Settings holds the
    defaults; Before rendering changes one match and can make its choice the default."""
    import review
    from scoreboard_overlay import STYLES
    return [
        ("straighten", "straighten", "Straighten a tilted camera", [(v, t) for v, t, _ in STRAIGHTEN]),
        ("board_style_default", "board_style", "Scoreboard",
         [(k, v["label"]) for k, v in STYLES.items()] + [("none", "None (no scoreboard)")]),
        ("watermark_default", "watermark", "Bweh mark", list(review.Match.WATERMARKS.items())),
        ("ending_default", "ending", "Ending", list(review.Match.ENDINGS.items())),
        ("video_speed_default", "video_speed", "Final video speed",
         [(v, f"{n} ({_spd(v)})") for v, n in review.Match.SPEEDS]),
    ]


def look_default(s, skey):
    v = s.get(skey)
    return float(v or 1.0) if skey == "video_speed_default" else v


def scoreboard_pixmap(style, names=("Name1/Name2", "Name3*/Name4"), big=True):
    """A sample score box in `style` on a grey court-like ground (None for no scoreboard)."""
    if not style or style == "none":
        return None
    from scoreboard_overlay import draw
    from scoring import State
    im = draw(State(sets=((6, 4),), games=(3, 5), points=(1, 3), server=1), tuple(names), scale=0.5,
              out_scale=0.5, style=style, tag="SET POINT" if big else None)
    bg = QPixmap(im.width + 16, im.height + 16)
    bg.fill(QColor(th("#7d8fa6")))
    p = QPainter(bg)
    p.drawImage(8, 8, QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4,
                             QImage.Format_RGBA8888).copy())
    p.end()
    return bg


BIG_TAB = "Break / set / match point tab"
BIG_TIP = ("A small tab under the score box on the points that could decide a game against the server, a set or the match")


RUMBLE = "Reduce rumble"
RUMBLE_TIP = ("Turns down steady low noise in the finished video: a helicopter, traffic, the lamps' hum. Hits and voices stay. It can't "
              "take out strong wind. Adds about a second for each minute of video.")


class LookForm(QWidget):
    """Settings → How your videos look: one dropdown per look option (the defaults new matches start with), and one
    sketch of the whole screen beside them that shows the picks together (the owner 2026-12-24)."""
    PV_W = 330

    def __init__(self, s, note="", parent=None):
        super().__init__(parent)
        across = QHBoxLayout(self)
        across.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        f = QFormLayout()
        f.setVerticalSpacing(6)
        left.addLayout(f)
        self.boxes = {}
        for skey, _, label, opts in look_options():
            b = QComboBox()
            b.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            for v, t in opts:
                b.addItem(t, v)
            self.boxes[skey] = b
            r = QHBoxLayout()
            r.addWidget(b)
            if skey == "board_style_default":
                self.big = QCheckBox(BIG_TAB)
                self.big.setToolTip(BIG_TIP)
                self.big.toggled.connect(lambda _: self._preview())
                r.addSpacing(10)
                r.addWidget(self.big)
            r.addStretch(1)
            f.addRow(label, r)
            if skey in ("straighten", "board_style_default", "watermark_default"):       # what a still can show
                b.currentIndexChanged.connect(lambda _: self._preview())
        self.rumble = QCheckBox(RUMBLE + " (helicopters, traffic, lamp hum)")
        self.rumble.setToolTip(RUMBLE_TIP)
        f.addRow("Sound", self.rumble)
        if note:
            n = QLabel(note)
            n.setWordWrap(True)
            n.setStyleSheet(th("color:#5a6578"))
            left.addWidget(n)
        left.addStretch(1)
        across.addLayout(left)
        across.addSpacing(24)
        right = QVBoxLayout()
        right.setSpacing(2)
        self.pv = QLabel()
        self.pv.setFixedSize(self.PV_W, self.PV_W * 9 // 16)
        self.pv.setAccessibleName("Sketch of how a video looks with these choices")
        self.pv.setToolTip("A sketch, not to scale: the scoreboard and the Bweh mark are smaller in the video")
        right.addWidget(self.pv)
        right.addStretch(1)
        across.addLayout(right)
        across.addStretch(1)
        self.set(s)

    def _preview(self):
        try:
            from look_preview import sketch
            v = self.get()
            self.big.setEnabled(v["board_style_default"] != "none")
            k = max(1.0, self.devicePixelRatioF())
            im = sketch(v["straighten"], v["board_style_default"], v["big_points_default"], v["watermark_default"],
                        round(self.PV_W * k))
            pm = QPixmap.fromImage(QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4,
                                          QImage.Format_RGBA8888).copy())
            pm.setDevicePixelRatio(k)
            self.pv.setPixmap(pm)
        except Exception as ex:  # noqa: BLE001
            log_event(f"look preview failed: {ex}")

    def set(self, s):
        for w in (*self.boxes.values(), self.big):
            w.blockSignals(True)
        for skey, b in self.boxes.items():
            b.setCurrentIndex(max(0, b.findData(look_default(s, skey))))
        self.big.setChecked(s.get("big_points_default", True) is not False)
        self.rumble.setChecked(s.get("rumble_default") is True)
        for w in (*self.boxes.values(), self.big):
            w.blockSignals(False)
        self._preview()

    def get(self):
        return {**{k: b.currentData() for k, b in self.boxes.items()}, "big_points_default": self.big.isChecked(),
                "rumble_default": self.rumble.isChecked()}


CUT_FIELDS = [
    ("show_faults", "First-serve faults and lets", [
        (False, "Cut them", "Keep second serves only (recommended)"),
        (True, "Show them", "Keep the fault before the second serve")]),
    ("start_new_game", "Start of the first point of each game", [
        ("low", "A few bounces before the serve", "Include the server bouncing the ball (a moment to see who serves)"),
        ("high", "At the serve toss", "Start right at the serve toss")]),
    ("start_other", "Start of every other point", [
        ("low", "A few bounces before the serve", "Include the bounces before the serve"),
        ("high", "At the serve toss", "Start right at the serve toss (recommended)")]),
    ("end", "End of each point", [
        ("low", "Wait longer", "Almost never cuts a point short; some dead time after"),
        ("medium", "Medium", "Waits for the last ball to land (recommended)"),
        ("high", "Cut tight", "Shortest video; may cut before the last ball lands")]),
    # one choice for what used to be two linked checkboxes (confirm_start + auto_start), 2026-12-23
    ("match_start", "Quick questions (the first serve, who is who)", [
        ("auto", "Carry on if I don't answer", "Bweh cuts on with its best guess; answer any time (recommended)"),
        ("ask", "Wait for my answers", "The cut stops after finding the points until you answered")]),
]
FILE_CHECKS = [            # shown under Files, beside the inbox folder: (key, label, grey text beside it, tooltip)
    ("auto_cut_inbox", "Start cutting new footage in the inbox by itself",
     "Off: it waits in the Library until you press Cut it.",
     "Starts about 2 minutes after a recording has finished copying into the inbox folder, with these settings, and a "
     "notification says so. Off: the inbox bar at the top of the Library shows the recording with a Cut it button."),
]
CHECKS = [
    ("more_points", "Find more missed points (recommended)",
     "Looks again at the odd gaps between clips, where a quiet point may have been missed, by watching the players. "
     "About 20-30 extra minutes for a 2-hour match. Finds most missed points; may add a few extra clips you remove "
     "in Review. Needs a graphics card: skipped on a PC without one."),
]


class CutForm(QWidget):
    def __init__(self, s, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.groups, self.checks = {}, {}
        # one row per choice (the owner 2026-12-23: the boxes took too much height): the choices side by side, and
        # what the picked one does in grey after them (each choice's own line is its tooltip)
        fl = QFormLayout()
        fl.setVerticalSpacing(6)
        for k, q, opts in CUT_FIELDS:
            row = QHBoxLayout()
            g = QButtonGroup(self)
            for n, (v, t, d) in enumerate(opts):
                rb = QRadioButton(t)
                rb.setToolTip(th(d))
                rb.setProperty("val", json.dumps(v))
                g.addButton(rb, n)
                row.addWidget(rb)
            dl = QLabel()
            dl.setWordWrap(True)
            dl.setStyleSheet(th("color:#5a6578; margin-left:10px"))
            row.addWidget(dl, 1)
            g.idToggled.connect(lambda i, on, dl=dl, opts=opts: on and dl.setText(th(opts[i][2])))
            self.groups[k] = (g, opts)
            fl.addRow(q.split(" (")[0], row)
        lay.addLayout(fl)
        for k, q, d in CHECKS:
            lay.addWidget(self._check(k, q, d))
        self.set(s)

    def file_checks(self, s):
        """FILE_CHECKS as one widget, for the Settings page's Files box (they are still this form's checks)."""
        w = QWidget(self)               # owned by the form until a layout takes it
        l = QVBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        for k, q, d, tip in FILE_CHECKS:            # the text beside the choice, as in How it cuts (2026-12-24)
            r = QHBoxLayout()
            cb = self.checks[k] = QCheckBox(q)
            dl = QLabel(th(f"<span style='color:#5a6578'>{esc(d)}</span>"))
            for x in (cb, dl):
                x.setToolTip(th(f"<p>{esc(tip)}</p>"))
            r.addWidget(cb)
            r.addSpacing(8)
            r.addWidget(dl, 1)
            l.addLayout(r)
        for k, *_ in FILE_CHECKS:
            self.checks[k].setChecked(bool(s.get(k)))
        return w

    def _check(self, k, q, d):
        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(0, 2, 0, 2)
        cb = QCheckBox(q)
        self.checks[k] = cb
        l.addWidget(cb)
        dl = QLabel(th(d))
        dl.setWordWrap(True)
        dl.setStyleSheet(th("color:#5a6578; margin-left:22px"))
        l.addWidget(dl)
        return w

    def set(self, s):
        s = dict(s, match_start="auto" if (s.get("auto_start", True) or not s.get("confirm_start", True)) else "ask")
        for k, (g, opts) in self.groups.items():
            for n, (v, _, _) in enumerate(opts):
                if s.get(k) == v:
                    g.button(n).setChecked(True)
        for k, cb in self.checks.items():
            cb.setChecked(bool(s.get(k)))

    def get(self):
        o = {}
        for k, (g, opts) in self.groups.items():
            if g.checkedId() >= 0:
                o[k] = opts[g.checkedId()][0]
        for k, cb in self.checks.items():
            o[k] = cb.isChecked()
        ms = o.pop("match_start", None)
        if ms:
            o["confirm_start"], o["auto_start"] = True, ms == "auto"
        return o


LOW_SCREEN = 640                                  # a screen with less room than this (a 1280×720 laptop at 125 %)


def low_screen(w):
    return (w.screen() or QApplication.primaryScreen()).availableGeometry().height() < LOW_SCREEN


class KeysHelp(QLabel):
    """The scoring keys table, showing as many of its column groups as fit (the user 2026-12-02: the right-hand groups
    were hidden behind the point list). variants: the table's HTML, widest first; the full table is the tooltip."""

    def __init__(self, variants, short=False):
        super().__init__()
        self.variants, self.short = variants, short              # short: always the last one (a low screen)
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # never widens the window
        self.setMinimumWidth(200)
        self._widths = None
        self._pop = None
        self.setText(variants[-1])

    # the full table on hover (the user 2026-12-04: the tooltip version wrapped into a narrow, hard to read box): a
    # pop-up panel at the table's own width, just above the strip
    def enterEvent(self, e):
        super().enterEvent(e)
        if self.text() == self.variants[0]:
            return                                  # everything already shows
        if self._pop is None:
            self._pop = QLabel(None, Qt.ToolTip | Qt.FramelessWindowHint)
            self._pop.setWordWrap(False)
            self._pop.setTextFormat(Qt.RichText)
        # the window's own colours, so it matches light and dark (the user 2026-12-04: white in dark mode)
        self._pop.setStyleSheet("QLabel { background: palette(window); border: 1px solid palette(mid); "
                                "border-radius: 6px; padding: 8px 10px; }")
        self._pop.setFont(self.font())
        self._pop.setText(self.variants[0])
        self._pop.adjustSize()
        g = self.mapToGlobal(QPoint(0, 0))
        scr = (self.screen() or QApplication.primaryScreen()).availableGeometry()
        x = min(max(scr.left(), g.x()), scr.right() - self._pop.width())
        y = g.y() - self._pop.height() - 4
        if y < scr.top():
            y = g.y() + self.height() + 4
        self._pop.move(x, y)
        self._pop.show()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        if self._pop is not None:
            self._pop.hide()

    def hideEvent(self, e):
        super().hideEvent(e)
        if self._pop is not None:
            self._pop.hide()

    def _measure(self):
        doc = QTextDocument()
        doc.setDefaultFont(self.font())
        out = []
        for v in self.variants:
            doc.setHtml(v)
            out.append(doc.idealWidth() + 8)
        return out

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._widths is None:
            self._widths = self._measure()
        w = 0 if self.short else self.width()
        pick = next((v for v, need in zip(self.variants, self._widths) if need <= w), self.variants[-1])
        if pick != self.text():
            self.setText(pick)


# ---------------------------------------------------------------- What was played (Match setup)
def no_enter(w):
    """Enter in a text box presses the window's first button unless told not to: not these."""
    for b in w.findChildren(QPushButton):
        b.setAutoDefault(False)


class LineupsEditor(QWidget):
    """"Who played" (the user 2026-12-06: a set and a half, then two people left and two others came in, then the
    partners swapped: 6 people, 3 line-ups in one recording). One row per line-up, in the order played: the two
    teams' names and, optionally, the scores remembered for it. Colour alone can't tell a new person from the same
    person in other light, so these rows tell the player finder how many times people changed and who stayed; the
    names are then filled in for the pictures. -> [{"teams": [[a, b], [c, d]], "sets": [[6, 0], [3, 4]]}]."""

    def __init__(self, on_change, singles=False):
        super().__init__()
        self.on_change = on_change
        self.singles = singles
        self.rows = []                                   # [(4 name boxes, score box)]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(6)
        lay.addLayout(self.grid)
        h = QHBoxLayout()
        self.addbtn = QPushButton("+ Partners or players changed")
        self.addbtn.setToolTip("Add the next line-up: new partners, or someone left and someone else came in")
        self.addbtn.clicked.connect(lambda: (self._add_row(), self._changed()))
        h.addWidget(self.addbtn)
        h.addStretch(1)
        lay.addLayout(h)
        self.note = QLabel(th("<span style='color:#5a6578'>Optional. Any names or initials. Partners or players "
                              "changed during the recording? Add a row per line-up, in the order played: the app "
                              "then knows who is who in each part and starts a fresh scoreboard there.</span>"))
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.completer_model = QStringListModel()
        self._add_row()

    def _name_box(self, ph):
        e = QLineEdit()
        e.setPlaceholderText(ph)
        e.setFixedWidth(110)
        c = QCompleter(self.completer_model, e)
        c.setCaseSensitivity(Qt.CaseInsensitive)
        e.setCompleter(c)
        e.editingFinished.connect(self._changed)
        return e

    def _add_row(self, row=None):
        k = len(self.rows)
        boxes = [self._name_box(f"player {j + 1}") for j in range(4)]
        sc = QLineEdit()
        sc.setPlaceholderText("score, e.g. 6-0 3-4")
        sc.setFixedWidth(130)
        sc.setToolTip("Optional: the games of each set this line-up played, in order (an unfinished set too)")
        sc.editingFinished.connect(self._changed)
        if row:
            t = (row.get("teams") or [[], []]) + [[], []]
            for j, nm in enumerate(((t[0] + ["", ""])[:2]) + ((t[1] + ["", ""])[:2])):
                boxes[j].setText(str(nm))
            sc.setText(" ".join(f"{a}-{b}" for a, b in row.get("sets") or []))
        lab = QLabel(th(f"<b>{k + 1}.</b>"))
        cells = [lab, boxes[0], QLabel("/"), boxes[1], QLabel(th("<b>vs</b>")), boxes[2], QLabel("/"), boxes[3], sc]
        if self.singles:
            for w in (cells[2], boxes[1], cells[6], boxes[3]):
                w.setVisible(False)
        x = QPushButton("✕")
        x.setStyleSheet("padding:0")         # the normal 12 px sides left only a dot of the ✕
        x.setFixedWidth(28)
        x.setToolTip("Remove this line-up")
        x.clicked.connect(lambda _=0, k=k: self._remove(k))
        cells.append(x)
        for c, w in enumerate(cells):
            self.grid.addWidget(w, k, c)
        self.rows.append((boxes, sc, cells))
        self._refresh()
        QTimer.singleShot(0, self._grow_window)

    def _grow_window(self):
        """The user 2026-12-06: a third row came out squished until he resized Match setup by hand."""
        w = self.window()
        if isinstance(w, NewMatchDialog):
            w._grow()
        elif w is not None and w is not self and w.isVisible():
            h = w.sizeHint().height()
            if h > w.height():
                scr = w.screen().availableGeometry().height() if w.screen() else h
                w.resize(w.width(), min(h, scr - 40))

    def set_singles(self, on):
        if on != self.singles:
            self.singles = on
            self.set_rows(self.get(keep_empty=True))

    def _remove(self, k):
        rows = self.get(keep_empty=True)
        del rows[k]
        self.set_rows(rows or [None])
        self._changed()

    def _refresh(self):
        no_enter(self)
        for j, (_, _, cells) in enumerate(self.rows):
            cells[-1].setVisible(len(self.rows) > 1)

    def set_rows(self, rows):
        for boxes, sc, *_ in self.rows:              # a box that goes away while it's being typed in must not save
            for b in (*boxes, sc):
                b.blockSignals(True)
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().setParent(None)
        self.rows = []
        for r in rows or [None]:
            self._add_row(r)
        self._names()

    @staticmethod
    def parse_sets(text):
        text = re.sub(r"\([^)]*\)", " ", text or "")     # tiebreak points in brackets: "7-6 (5)", "7-6 (7-5)"
        return [[int(a), int(b)] for a, b in re.findall(r"(\d+)\s*[-–:/]\s*(\d+)", text)]

    def get(self, keep_empty=False):
        out = []
        for boxes, sc, _ in self.rows:
            nm = [b.text().strip() for b in boxes]
            r = {"teams": [[x for x in nm[:2] if x], [x for x in nm[2:] if x]], "sets": self.parse_sets(sc.text())}
            if keep_empty or any(nm) or r["sets"]:
                out.append(r)
        return out

    def names(self):
        seen = []
        for r in self.get():
            for t in r["teams"]:
                for x in t:
                    if x.lower() not in [y.lower() for y in seen]:
                        seen.append(x)
        return seen

    def _names(self):
        self.completer_model.setStringList(self.names())

    def _changed(self):
        self._names()
        self.on_change(self.get())


class SetsEditor(QWidget):
    """Match setup's "What was played" (the user 2026-12-01: a bonus 3rd set after a 2-0 win, now and then a 4th set,
    3 sets then a tiebreak, or a set started at 2-2 when short on time). One row per set, in order. The default list
    is the usual best of 3 and is stored as no list at all (the 3rd set kind = match_tb)."""
    KINDS = (("set", "Full set"), ("tb10", "10-point tiebreak"), ("tb7", "7-point tiebreak"))

    def __init__(self, on_change):
        super().__init__()
        self.on_change = on_change
        self.rows = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(8)
        lay.addLayout(self.grid)
        h = QHBoxLayout()
        self.addbtn = QPushButton("+ Add a set or tiebreak")
        self.addbtn.clicked.connect(self._add)
        h.addWidget(self.addbtn)
        self.resetbtn = QPushButton("Back to best of 3")
        self.resetbtn.clicked.connect(self._reset)
        h.addWidget(self.resetbtn)
        h.addStretch(1)
        lay.addLayout(h)
        note = QLabel("Every set in the list is scored, extra sets after the match is won too, and the final "
                      "scoreboard shows them all. The winner is still decided by best of 3.")
        note.setWordWrap(True)
        note.setStyleSheet(th("color:#5a6578"))
        lay.addWidget(note)
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Sets to"))
        self.games = QComboBox()
        self.games.addItem("6 games", 6)
        self.games.addItem("4 games (Fast4: tiebreak at 3-3)", 4)
        self.games.setToolTip("Fast4: a set is first to 4 games, with a 7-point tiebreak at 3-3")
        self.games.currentIndexChanged.connect(lambda _: self._changed())
        h2.addWidget(self.games)
        h2.addSpacing(16)
        self.follow = QCheckBox("Camera stays behind one player")
        self.follow.setToolTip("Tick when the camera was carried round at each change of ends, so the same "
                               "player (or team) is always nearest the camera")
        self.follow.toggled.connect(lambda _: self._changed())
        h2.addWidget(self.follow)
        h2.addStretch(1)
        lay.addLayout(h2)

    def extra(self):
        """{"games": 6 or 4, "camera_follows": bool} as stored in score.json."""
        return {"games": int(self.games.currentData() or 6), "camera_follows": self.follow.isChecked()}

    @staticmethod
    def default(match_tb=True):
        return [["set", 0, 0, False], ["set", 0, 0, False], ["tb10" if match_tb else "set", 0, 0, True]]

    def set_from(self, data):
        plan = data.get("sets_plan")
        if plan:
            self.rows = [[r.get("kind", "set"), *(list(r.get("start") or [0, 0]) + [0, 0])[:2], bool(r.get("if_needed"))]
                         for r in plan]
        else:
            self.rows = self.default(data.get("match_tb", True) is not False)
        if hasattr(self, "games"):
            for w in (self.games, self.follow):
                w.blockSignals(True)
            self.games.setCurrentIndex(1 if data.get("games") == 4 else 0)
            self.follow.setChecked(bool(data.get("camera_follows")))
            for w in (self.games, self.follow):
                w.blockSignals(False)
        self._build()

    def _build(self):
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().setParent(None)            # gone now (deleteLater left the old rows on screen a moment)
        for k, r in enumerate(self.rows):
            self.grid.addWidget(QLabel(th(f"Set {k + 1}")), k, 0)
            cb = QComboBox()
            for key, name in self.KINDS:
                cb.addItem(name, key)
            cb.setCurrentIndex(max(0, cb.findData(r[0])))
            cb.activated.connect(lambda _=0, k=k, cb=cb: self._set(k, 0, cb.currentData()))
            self.grid.addWidget(cb, k, 1)
            st = QWidget()
            sl = QHBoxLayout(st)
            sl.setContentsMargins(0, 0, 0, 0)
            sl.addWidget(QLabel("starts at"))
            for j in (1, 2):
                sp = QSpinBox()
                sp.setRange(0, 6)
                sp.setValue(int(r[j]))
                sp.valueChanged.connect(lambda v, k=k, j=j: self._set(k, j, v))
                sl.addWidget(sp)
                if j == 1:
                    sl.addWidget(QLabel("–"))
            st.setVisible(r[0] == "set")
            self.grid.addWidget(st, k, 2)
            if k >= 2:
                ch = QCheckBox("only if 1 set all")
                ch.setChecked(bool(r[3]))
                ch.setToolTip("Ticked: played only when it's one set all (a deciding set). Unticked: played anyway, "
                              "e.g. a bonus set after a 2-0 win.")
                ch.toggled.connect(lambda v, k=k: self._set(k, 3, v))
                self.grid.addWidget(ch, k, 3)
            if len(self.rows) > 1:
                x = QPushButton("✕")
                x.setStyleSheet("padding:0")         # the normal 12 px sides left only a dot of the ✕
                x.setFixedWidth(28)
                x.setToolTip("Remove this set")
                x.clicked.connect(lambda _=False, k=k: self._remove(k))
                self.grid.addWidget(x, k, 4)
        self.resetbtn.setVisible(self.plan() is not None)
        no_enter(self)

    def _set(self, k, j, v):
        if self.rows[k][j] == v:
            return
        self.rows[k][j] = v
        if j == 0:
            self._build()
        self._changed()

    def _add(self):
        self.rows.append(["set", 0, 0, False])
        self._build()
        self._changed()

    def _remove(self, k):
        del self.rows[k]
        self._build()
        self._changed()

    def _reset(self):
        self.rows = self.default(self.match_tb() if len(self.rows) >= 3 else True)
        self._build()
        self._changed()

    def match_tb(self):
        return len(self.rows) >= 3 and self.rows[2][0] == "tb10"

    def plan(self):
        """None while the list is the usual best of 3, else the list as stored in score.json."""
        rows = [[r[0], int(r[1]) if r[0] == "set" else 0, int(r[2]) if r[0] == "set" else 0, bool(r[3])]
                for r in self.rows]
        if rows in (self.default(True), self.default(False)):
            return None
        return [{"kind": r[0], "start": [r[1], r[2]], "if_needed": r[3]} for r in rows]

    def _changed(self):
        self.resetbtn.setVisible(self.plan() is not None)
        if hasattr(self, "games"):
            self.on_change(self.plan(), self.match_tb(), self.extra())


# ---------------------------------------------------------------- Upload (step 7)
class UploadDialog(QDialog):
    """Guided upload to YouTube (the user 2026-11-29): open YouTube Studio and the video file, paste the ready title and
    description, then paste the video's link back here so the match shows as done. No YouTube account access: an app
    Google hasn't audited may only upload private videos, and each user would need their own API setup."""

    def __init__(self, win, mid):
        super().__init__(win)
        self.win, self.mid = win, mid
        self.setWindowTitle("Upload to YouTube")
        self.resize(720, 520)
        lay = QVBoxLayout(self)
        self.info = win.app.upload_info(mid)
        i = self.info
        steps = QLabel(th("<b>1</b> Open YouTube Studio &nbsp; <b>2</b> Drag the video in &nbsp; <b>3</b> Paste the title and "
                       "description &nbsp; <b>4</b> When it's published, paste its link at the bottom.<br>"
                       "<span style='color:#5a6578'>Privacy, playlist and audience come from YouTube Studio → Settings → "
                       "Upload defaults, so set them there once.</span>"))
        steps.setWordWrap(True)
        lay.addWidget(steps)
        r1 = QHBoxLayout()
        b = QPushButton("1 · Open YouTube Studio")
        b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(i["studio"])))
        r1.addWidget(b)
        b = QPushButton("2 · Show the video file")
        b.setEnabled(bool(i["video"]))
        b.clicked.connect(self._show_video)
        r1.addWidget(b)
        r1.addStretch(1)
        lay.addLayout(r1)
        vf = QLabel(th(f"<span style='color:#5a6578'>Video: {esc(Path(i['video']).name) if i['video'] else 'none yet'}</span>"))
        vf.setWordWrap(True)
        lay.addWidget(vf)
        lay.addWidget(QLabel("<b>3 · Title</b>"))
        r2 = QHBoxLayout()
        self.title = QLineEdit(i["title"])
        self.title.setMaxLength(100)                      # YouTube's limit
        r2.addWidget(self.title, 1)
        b = QPushButton("Copy")
        b.clicked.connect(lambda: self._copy(self.title.text(), "Title"))
        r2.addWidget(b)
        lay.addLayout(r2)
        lay.addWidget(QLabel("<b>Description</b>"))
        r3 = QHBoxLayout()
        self.desc = QPlainTextEdit(i["description"])
        self.desc.setFixedHeight(110)
        r3.addWidget(self.desc, 1)
        b = QPushButton("Copy")
        b.clicked.connect(lambda: self._copy(self.desc.toPlainText(), "Description"))
        r3.addWidget(b, 0, Qt.AlignTop)
        lay.addLayout(r3)
        lay.addWidget(QLabel(th("<b>4 · The video's link</b> <span style='color:#5a6578'>(YouTube Studio shows it while "
                             "uploading, e.g. https://youtu.be/…)</span>")))
        r4 = QHBoxLayout()
        self.link = QLineEdit((i.get("upload") or {}).get("url", ""))
        self.link.setPlaceholderText("https://youtu.be/…")
        r4.addWidget(self.link, 1)
        b = QPushButton("Mark as uploaded")
        b.setDefault(True)
        b.clicked.connect(self.mark)
        r4.addWidget(b)
        lay.addLayout(r4)
        self.msg = QLabel()
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        lay.addStretch(1)
        foot = QHBoxLayout()
        if i.get("upload"):
            b = QPushButton("Not uploaded after all")
            b.clicked.connect(self.unmark)
            foot.addWidget(b)
        foot.addStretch(1)
        b = QPushButton("Close")
        b.clicked.connect(self.reject)
        foot.addWidget(b)
        lay.addLayout(foot)

    def _show_video(self):
        """YouTube titles the upload after the file name, and a file name can't hold '/' (Ann/Bo comes in as
        'Ann-Bo'): copy the real title as the file is shown, so it only needs pasting over YouTube's."""
        open_path(self.info["video"])
        QApplication.clipboard().setText(self.title.text())
        self.msg.setText(th("<span style='color:#1f8f5a'>✓ Title copied. After dragging the video in, click YouTube's "
                            "title box, press Ctrl+A then Ctrl+V.</span>"))

    def _copy(self, text, what):
        QApplication.clipboard().setText(text)
        self.msg.setText(th(f"<span style='color:#1f8f5a'>✓ {what} copied: paste it into YouTube Studio (Ctrl+V).</span>"))

    def mark(self):
        if not self.link.text().strip():
            self.msg.setText(th("<span style='color:#c4314b'>⚠ Paste the video's YouTube link first.</span>"))
            return
        try:
            self.win.app.mark_uploaded(self.mid, self.link.text(), self.title.text().strip())
        except ValueError as ex:
            self.msg.setText(th(f"<span style='color:#c4314b'>⚠ {esc(str(ex))}</span>"))
            return
        self.win.lib.refresh()
        self.accept()

    def unmark(self):
        self.win.app.mark_uploaded(self.mid, "")
        self.win.lib.refresh()
        self.accept()


# ---------------------------------------------------------------- Library
class MatchCard(QFrame):
    STEPS_OPEN = set()                          # matches whose job step list is open on the card
    MIME = "application/x-bweh-match"

    def mousePressEvent(self, e):
        p = e.position().toPoint()
        g = self.grip.geometry()
        self._press = p if g.adjusted(-4, -4, 4, 4).contains(p) else None
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._press is None or (e.position().toPoint() - self._press).manhattanLength() < QApplication.startDragDistance():
            return super().mouseMoveEvent(e)
        self._press = None
        from PySide6.QtCore import QMimeData
        from PySide6.QtGui import QDrag
        md = QMimeData()
        md.setData(self.MIME, self.r["mid"].encode())
        dr = QDrag(self)
        dr.setMimeData(md)
        dr.setPixmap(self.grab().scaledToWidth(180, Qt.SmoothTransformation))
        dr.exec(Qt.MoveAction)

    def mouseReleaseEvent(self, e):
        self._press = None
        super().mouseReleaseEvent(e)

    def contextMenuEvent(self, e):
        """Right-click a card: the same menu as a row in the Details view (the owner 2026-12-22: it did nothing)."""
        lib = getattr(self.win, "lib", None)
        mn = lib._build_menu([self.r]) if lib is not None and hasattr(lib, "_build_menu") else None
        if mn is not None:
            mn.exec(e.globalPos())

    def __init__(self, win, r):
        super().__init__()
        self.win, self.r = win, r
        self.setFrameShape(QFrame.StyledPanel)
        self.setFixedWidth(360)
        lay = QVBoxLayout(self)
        self.th = QLabel()
        self.th.setFixedSize(336, 189)
        self.th.setAlignment(Qt.AlignCenter)
        self.th.setStyleSheet(th("background:#000; color:#888"))
        lay.addWidget(self.th)
        t = QLabel(th(f"<b style='font-size:11pt'>{esc(r['title'])}</b> "
                      f"<a href='rename' style='color:#1f6fd1; font-size:8.5pt; text-decoration:none'>✎ rename</a>"))
        t.setWordWrap(True)
        t.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        t.linkActivated.connect(lambda _l, mid=r["mid"], cur=r["title"]: win.rename_match(mid, cur))
        tr = QHBoxLayout()
        # drag handle: move the match in the Library (the user 2026-12-11)
        self.grip = QLabel("⠿")
        self.grip.setToolTip("Drag to move this match in the Library")
        self.grip.setCursor(Qt.OpenHandCursor)
        self.grip.setStyleSheet("color:#8a94a6; font-size:15pt")
        tr.addWidget(self.grip)
        self._press = None
        tr.addWidget(t, 1)
        mb = QToolButton()
        mb.setText("More ▾")
        mb.setToolTip("Everything you can do with this match (right-click gives the same)")
        mb.setPopupMode(QToolButton.InstantPopup)
        mb.setAutoRaise(True)
        mb.setStyleSheet("QToolButton::menu-indicator{image:none; width:0}")
        lib_ = getattr(win, "lib", None)
        if lib_ is not None:
            self.menu_ = lib_._build_menu([r])
            mb.setMenu(self.menu_)
        tr.addWidget(mb, 0, Qt.AlignTop)
        lay.addLayout(tr)
        sub = f"Match {esc(r['mid'])}"
        if r.get("names"):
            sub += " · " + esc(" vs ".join(r["names"]))
        elif r.get("roster"):
            sub += " · " + esc(", ".join(r["roster"]))
        if r.get("start"):
            sub += " · starts " + hms(r["start"])
        s = QLabel(th(f"<span style='color:#5a6578'>{sub}</span>"))
        s.setWordWrap(True)
        lay.addWidget(s)
        # the step line, warnings and buttons (2026-12-23): 3 step buttons, one lit; one colour per meaning (STEP_COL)
        line = []
        if r["points"]:                          # total points and the cut's length
            line.append(f"<b>{r['points']} points · {r['play_min']} min</b>")
        if r.get("replays"):
            line.append(f"{r['replays']} replay{'s' if r['replays'] != 1 else ''}")
        if any(v["kind"] == "scored" for v in r["videos"]):
            line.append("scored video made")
        if r.get("archived"):
            line.append("archived")
        if r.get("recording_removed"):
            line.append("full recording removed")
        if line:
            pl = QLabel(th("<span style='color:#3c4656'>" + " · ".join(line) + "</span>"))
            pl.setWordWrap(True)
            lay.addWidget(pl)
        for w_ in (r.get("court_warning"), r.get("lens_warning")):
            if w_:
                cw = QLabel(th(f"<span style='color:#b3261e'>⚠ {esc(w_)}</span>"))
                cw.setWordWrap(True)
                cw.setStyleSheet(th("font-size:8.5pt"))
                if w_ == r.get("court_warning"):
                    cw.setToolTip("The court lines the app fitted are drawn on work/<match>/court.jpg.")
                lay.addWidget(cw)
        job = r.get("job")
        if job:                                  # "Step 9 of 16 · about 35 min left"; every step on a click
            pg = job.get("progress")
            opened = r["mid"] in MatchCard.STEPS_OPEN
            txt = "Waiting for its turn" if job["status"] == "queued" else (pg or {}).get("text") or job.get("step") or "Cutting"
            what = "" if job["status"] == "queued" else (job.get("step") or "")
            jl = QLabel(f"<b>{esc(txt)}</b>" + (f"<br>{esc(what)}" if what and pg else "") +
                        (f" · <a href='steps' style='color:{step_col('work')[1]}'>"
                         f"{'hide the steps' if opened else 'show every step'}</a>" if pg else ""))
            jl.setWordWrap(True)
            jl.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
            jl.setContextMenuPolicy(Qt.NoContextMenu)
            jl.setStyleSheet("QLabel{background:%s;color:%s;border:1px solid %s;border-radius:4px;padding:5px 8px}"
                             % step_col("work"))
            jl.setToolTip(th(win.app.progress_tip(pg)))
            jl.setToolTipDuration(10 * 60 * 1000)     # stays while the mouse stays (Qt closes it after ~10 s otherwise)

            def _toggle(_l, mid=r["mid"]):
                MatchCard.STEPS_OPEN.symmetric_difference_update({mid})
                lib = getattr(win, "lib", None)
                if lib is not None:
                    lib.sig = None
                    lib.refresh()
            jl.linkActivated.connect(_toggle)
            lay.addWidget(jl)
            if opened and pg:
                sl_ = QLabel(th("<br>".join(esc(x) for x in win.app.progress_tip(pg).split(chr(10)))))
                sl_.setWordWrap(True)
                sl_.setStyleSheet(th("font-size:8.5pt; color:#3c4656; padding-left:14px"))
                lay.addWidget(sl_)
        fl = win.app.quick.flow(r)
        if r.get("failed"):                      # what went wrong, with the button that fixes it
            stop = {"failed": "The cut stopped with an error", "cancelled": "The cut was cancelled"}.get(
                r["failed"]["status"], "The cut was interrupted")
            b = StepButton(stop, "Try again" if r["failed"]["status"] != "interrupted" else "Carry on", "bad")
            b.setToolTip(th(esc(r["failed"]["error"][:400]) or "Finished steps are kept."))
            b.clicked.connect(lambda: win.retry_job(r["failed"]["id"]))
            lay.addWidget(b)
        elif (r.get("no_recording") and not r.get("recording_removed") and not job and not r.get("archived")
              and not (r.get("upload") or {}).get("url") and not r.get("scored_fresh")):
            # the old "delete after cutting" setting left matches like this (a friend's, 2026-12): the final video needs it
            b = StepButton("The full recording is missing", "Get it back", "bad")
            b.setToolTip("The final video is made from the full recording. Bweh can make its copy again from the "
                         "original video or link.")
            b.clicked.connect(lambda: win.get_recording(r["mid"]))
            lay.addWidget(b)
        elif r.get("remaking") and not job:
            b = QLabel("Updating the points video with your changes. You can carry on meanwhile.")
            b.setWordWrap(True)
            b.setStyleSheet(th("color:#5a6578; padding:2px"))
            lay.addWidget(b)
        elif r.get("stale") and not job:
            b = StepButton("The video is older than the points", "Make it again", "bad")
            b.clicked.connect(lambda: win.rerender(r["mid"]))
            lay.addWidget(b)
        if r.get("end_check") and not job:       # clips after a very long break near the end
            b = StepButton("Played on after the match?", "Check the match end", "now")
            b.setToolTip("There are clips after a very long break near the end. If the match was over by then, pick the last "
                         "real point and they stay out of the video.")
            b.clicked.connect(lambda: win.open_review(r["mid"], end=True))
            lay.addWidget(b)
        for k, go, tip in ((2, win.open_quick, "The first serve, the last serve, who is who"
                            if win.app.match_end_on() else "The first serve, who is who"),
                           (3, win.open_review, "Mark who won the points Bweh isn't sure of, then watch it through"),
                           (4, win.finish_match, "Make the video with the score, and upload it. Or just the points, "
                                                 "without a score")):
            b = StepButton(f"{'✓' if fl['states'][k] == 'done' else k}  {win.app.STEP_NAMES[k - 1]}", fl["texts"][k],
                           fl["states"][k])
            b.setEnabled(fl["can"][k])
            b.setToolTip(tip if fl["can"][k] or not job else tip + ". Available when the job on this match finishes.")
            b.clicked.connect(lambda _=False, go=go: go(r["mid"]))
            lay.addWidget(b)
        sl = QLabel(th(f"<span style='color:#3c4656'><b>Next:</b> {esc(fl['next'])}</span>" if fl["next"] else ""))
        sl.setWordWrap(True)
        sl.setStyleSheet(th("font-size:8.5pt"))
        lay.addWidget(sl)
        up = (r.get("upload") or {}).get("url")
        if up:
            b = QPushButton("▶ Watch on YouTube")
            b.clicked.connect(lambda _=False, u=up: QDesktopServices.openUrl(QUrl(u)))
            lay.addWidget(b)
            if r.get("inbox_files") and not job:
                b = QPushButton(f"🗑 Clean up raw files ({len(r['inbox_files'])} in the inbox)")
                b.setToolTip("Sends this match's raw footage in your inbox folder to the Recycle Bin. "
                             "The cut videos stay.")
                b.clicked.connect(lambda: win.cleanup_inbox(r["mid"], r["inbox_files"]))
                lay.addWidget(b)
        # done with it (uploaded or archived): the time to give the disk space back (2026-12-24, instead of a setting
        # that deleted the recording before the final video was made). Not on a PC that keeps matches for training.
        if ((up or r.get("archived")) and r["points"] and not r.get("no_recording") and not job
                and r.get("rendering") is None and not win.app.load_settings().get("show_training", True)):
            b = QPushButton("🗑 Free up space…")
            b.setToolTip("Finished with this match? Removes its full recording, the biggest file by far. The finished "
                         "videos and your marks stay.")
            b.clicked.connect(lambda: win.free_match_space(r["mid"]))
            lay.addWidget(b)
        if r["videos"]:
            line = QFrame()
            line.setFrameShape(QFrame.HLine)
            lay.addWidget(line)
        # only the two videos that matter: the points-only video the app uses now, and the newest scored video
        main = [v for v in r["videos"] if v["name"] == r.get("review_video")][:1]
        main += [v for v in r["videos"] if v["kind"] == "scored"][:1]
        others = len(r["videos"]) - len(main)
        for v in main:
            vr = QHBoxLayout()
            size = f"{v['mb'] / 1000:.1f} GB" if v["mb"] >= 1000 else f"{v['mb']} MB"
            tag, tip = {"scored": ("Scored", "the video with the scoreboard"),
                        "points": ("Points only", "the cut points, no scoreboard")}.get(
                v["kind"], ("Video", "another video in the match folder"))
            nl = QLabel(th(f"<b>{tag}</b> <span style='color:#5a6578'>· {esc(v['name'])}</span>"))
            nl.setToolTip(th(f"{tag}: {tip}\n{v['name']}"))
            nl.setMinimumWidth(10)
            nl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            vr.addWidget(nl, 1)
            vr.addWidget(QLabel(th(f"<span style='color:#5a6578'>{size}</span>")))
            p = Path(v.get("path") or win.app.OUT / r["mid"] / v["name"])
            b = QPushButton("Play")
            b.clicked.connect(lambda _=False, p=p: play_file(p))
            vr.addWidget(b)
            b = QPushButton("Show")
            b.clicked.connect(lambda _=False, p=p: open_path(p))
            vr.addWidget(b)
            lay.addLayout(vr)
        if others > 0:
            ol = QLabel(th(f"<span style='color:#5a6578'>+ {others} other video{'s' if others > 1 else ''} in the "
                        f"folder (older cuts, tests)</span>"))
            ol.setToolTip(th("\n".join(v["name"] for v in r["videos"] if v not in main)))
            lay.addWidget(ol)
        lay.addStretch(1)

    def set_thumb(self, pm):
        if pm and not pm.isNull():
            self.th.setPixmap(pm.scaled(self.th.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))


def note_text(flag):
    """A Check note as shown: without the keys for a point that was never filmed (the user 2026-12-29: that isn't a thing in
    one continuous video). The note itself keeps its words, or notes cleared before would come back."""
    return str(flag or "").replace("; Shift+1 / Shift+2 if you know who won it", "")


def short_note(flag):
    """The Check column's short form of a note (the user 2026-12-09: the notes were cut off); the full note is the
    tooltip and the step line."""
    out = []
    for part in str(flag or "").split("; "):
        t = part.strip()
        m_ = re.match(r"(\d+) points? missing from the video just before this one", t)
        if m_:
            t = f"{m_.group(1)} missing before"
        elif t.startswith("Shift+1 / Shift+2"):
            continue
        elif t.startswith("the same team seems to serve this game and the one before"):
            t = "same team served two games running"
        elif t.startswith("your points give"):
            t = "the score typed doesn't match the marks"
        elif t.startswith("you marked a new game here (N)"):
            t = "N here, but the game before isn't over"
        elif t.startswith("the other team seems to serve from here"):
            t = "the server changes here, the score doesn't"
        elif t.startswith("served from the") and "side again" in t:
            t = "same serve side as the point before"
        elif t.startswith("the first serve is from the"):
            t = "first server's end ≠ set-up"
        else:
            for cut in (" (", ": "):
                if cut in t:
                    t = t[:t.index(cut)]
            if len(t) > 48:
                t = t[:46].rstrip() + "…"
        out.append(t)
    return " · ".join(out)


class StatusBanner(QLabel):
    """The review's messages, floating over the top of the video (the user 2026-12-09: the 3-line strip kept above
    the video for them was mostly empty and made the video smaller). Not in a layout, so a message never resizes the
    video. Click hides it; it also hides by itself after 20 s."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setStyleSheet("QLabel{background:palette(base); color:palette(text); border:2px solid #c9a24a; "
                           "border-radius:6px; padding:5px 10px}")
        self.setToolTip("Click to hide")
        self.setCursor(Qt.PointingHandCursor)
        self._linked = False
        self.linkActivated.connect(lambda _: setattr(self, "_linked", True))
        self._t = QTimer(self)
        self._t.setSingleShot(True)
        self._t.setInterval(20000)
        self._t.timeout.connect(self.hide)
        parent.installEventFilter(self)
        self.hide()

    def setText(self, t):
        super().setText(t)
        on = bool(t and str(t).strip())
        self.setVisible(on)
        if on:
            self._place()
            self._t.start()

    def _place(self):
        p = self.parentWidget()
        w = max(260, int(p.width() * 0.4))           # between the scoreboard (top left) and the logo
        self.setFixedWidth(w)
        self.setFixedHeight(self.heightForWidth(w))
        self.move((p.width() - w) // 2, 8)
        self.raise_()

    def eventFilter(self, o, e):
        if e.type() == QEvent.Resize and self.isVisible():
            self._place()
        return False

    def mousePressEvent(self, e):
        self._linked = False
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        if not self._linked:                         # a click on a link does what the link says, the rest hides the box
            self.hide()


class SortItem(QTableWidgetItem):
    """A table cell that sorts by its key (numbers as numbers, dates by time), not by its text."""

    def __init__(self, text, key):
        super().__init__(str(text))
        self.key = key

    def __lt__(self, other):
        try:
            return self.key < other.key
        except (TypeError, AttributeError):
            return super().__lt__(other)


class LibraryPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.sig = None
        self.cards = []
        self.thumbs = {}
        top = QHBoxLayout()
        h = QLabel("<b style='font-size:14pt'>Library</b>")
        top.addWidget(h)
        # Details view and search (planned with the user 2026-12-06): a sortable table of every match, for when the
        # tiles get many; the search box filters both views
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search: name, player, match number")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(260)
        self.search.textChanged.connect(lambda _: (setattr(self, "sig", None), self._render()))
        top.addSpacing(16)
        top.addWidget(self.search)
        self.vtiles = QPushButton("Tiles")
        self.vdet = QPushButton("Details")
        vg = QButtonGroup(self)
        vg.setExclusive(True)
        for b in (self.vtiles, self.vdet):
            b.setCheckable(True)
            vg.addButton(b)
            top.addWidget(b)
        self.vtiles.setToolTip("A card per match, with its steps and buttons")
        self.vdet.setToolTip("A table of every match: click a column to sort, double-click to open, right-click for "
                             "more; Ctrl/Shift-click to pick several")
        self.vtiles.setChecked(True)
        self.vdet.toggled.connect(lambda on: self._set_view(on))
        top.addStretch(1)
        self.free = QLabel()
        top.addWidget(self.free)
        self.archbtn = QPushButton("Archived")
        self.archbtn.setCheckable(True)
        self.archbtn.setToolTip("Show the archived matches instead of the ones in progress")
        self.archbtn.toggled.connect(lambda _: (setattr(self, "sig", None), self._view_from_settings(), self.refresh()))
        top.addWidget(self.archbtn)
        b = QPushButton("Refresh")
        b.clicked.connect(self.refresh)
        top.addWidget(b)
        b = QPushButton("+ New match")
        b.clicked.connect(lambda: NewMatchDialog(win).exec())
        top.addWidget(b)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.inner = QWidget()
        self.grid = QGridLayout(self.inner)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.area.setWidget(self.inner)
        self.inner.setAcceptDrops(True)              # Library cards dragged by their handle (MatchCard.grip)
        self.inner.installEventFilter(self)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Name", "Recorded", "Players", "Points", "Step", "Size", "Full recording"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setStretchLastSection(False)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(1, Qt.DescendingOrder)
        self.table.cellDoubleClicked.connect(lambda row, _c: self._open_row(row))
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.views = QStackedWidget()
        self.views.addWidget(self.area)
        self.views.addWidget(self.table)
        self.rows_now, self.details = [], {}
        steps = [("1", "Add", ("Copy footage into your inbox folder: cutting starts by itself. Or <b>+ New match</b>, "
                               if (self.win.app.load_settings().get("inbox_dir") or "").strip() else
                               "Set up your inbox folder below and copy footage into it, or use <b>+ New match</b>, ") +
                              "with who played and the score if you remember it."),
                 ("2", "Quick questions", "A few minutes later: the first serve, who is who. Skip them and Bweh uses "
                                          "its best guess." if not self.win.app.match_end_on() else
                  "A few minutes later: the first serve, the last serve, who is who. Skip them and Bweh uses its best "
                  "guess."),
                 ("3", "Check and watch", "When the cut is done: mark the points it isn't sure of, then watch it through."),
                 ("4", "Finish", "Choose the look, make the video, upload it. Or upload just the points, no score.")]
        sep = "<td width='1' bgcolor='#cfd6df'></td>"            # thin divider between the steps
        cells = sep.join(
            f"<td valign='top' style='padding:4px 12px 4px 12px'><span style='font-size:13pt;color:#c47f00'>"
            f"<b>{n}</b></span> <b>{t}</b><br><span style='color:#5a6578'>{d}</span></td>" for n, t, d in steps)
        how_box = QWidget()
        hb = QVBoxLayout(how_box)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setSpacing(0)
        tog = QPushButton()
        tog.setFlat(True)
        how = QLabel()
        how.setWordWrap(True)
        self.inbox = QFrame()

        def paint():                                 # again after a light / dark switch (recolour)
            tog.setStyleSheet(th("QPushButton{text-align:left;color:#3c4656;font-weight:bold;padding:2px}"))
            how.setText(th(f"<table width='100%'><tr>{cells}</tr></table>"
                           "<span style='color:#5a6578'>On each match: orange = your turn, green = done, blue = Bweh "
                           "is working, red = something to fix.</span>"))
            how.setStyleSheet(th("QLabel{background:#f6f8fb;border:1px solid #dde3ea;border-radius:4px;padding:4px 8px}"))
            self.inbox.setStyleSheet(th("QFrame{background:#fff8e6;border:1px solid #f0d28a;border-radius:4px}"))
        self._paint = paint
        paint()

        def show_how(on, save=True):
            how.setVisible(on)
            tog.setText(th(("▾ " if on else "▸ ") + "How it works"))
            if save:
                try:
                    self.win.app.save_settings({"show_howto": on})
                except Exception:
                    pass
        tog.clicked.connect(lambda: show_how(not how.isVisible()))
        hb.addWidget(tog)
        hb.addWidget(how)
        show_how(bool(self.win.app.load_settings().get("show_howto", True)), save=False)
        il = QHBoxLayout(self.inbox)
        self.inbox_l = QLabel()
        self.inbox_l.setWordWrap(True)
        il.addWidget(self.inbox_l, 1)
        self.inbox_b = QPushButton()
        self.inbox_b.clicked.connect(self.process_inbox)
        il.addWidget(self.inbox_b)
        b = QPushButton("Open inbox")
        b.clicked.connect(lambda: open_path(self.win.app.load_settings().get("inbox_dir") or "."))
        il.addWidget(b)
        self.inbox_open = b
        self.inbox.hide()
        self.new_items = []
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(how_box)
        lay.addWidget(self.inbox)
        lay.addWidget(self.views, 1)
        self.empty = QLabel("No matches yet. Drop footage in your inbox folder (Settings) or use + New match.")
        self.empty.setAlignment(Qt.AlignCenter)
        self.cols = 0
        self.busy = False
        self._view_from_settings()

    def recolour(self):
        """Light / dark switched: every card and panel is made again in the new colours."""
        self._paint()
        self.sig = None
        for c in self.cards:
            c.row_sig = None
        self.refresh()

    # ---- Tiles / Details
    def _view_key(self):
        return "library_view_archived" if self.archbtn.isChecked() else "library_view"

    def _view_from_settings(self):
        """The view last used, remembered apart for the main Library and the Archived view."""
        det = self.win.app.load_settings().get(self._view_key()) == "details"
        for b in (self.vtiles, self.vdet):
            b.blockSignals(True)
        self.vdet.setChecked(det)
        self.vtiles.setChecked(not det)
        for b in (self.vtiles, self.vdet):
            b.blockSignals(False)
        self.views.setCurrentWidget(self.table if det else self.area)

    def _set_view(self, det):
        try:
            self.win.app.save_settings({self._view_key(): "details" if det else "tiles"})
        except Exception:  # noqa: BLE001
            pass
        self.views.setCurrentWidget(self.table if det else self.area)
        self.sig = None
        self._render()

    def _match(self, r, q):
        hay = " ".join([str(r.get("title") or ""), str(r.get("mid") or ""), " ".join(r.get("names") or []),
                        " ".join(str(x) for x in r.get("roster") or [])]).lower()
        return all(w in hay for w in q.lower().split())

    def _fill_table(self, rows):
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            step, nxt = self.win.app.workflow_step(r)
            up = bool((r.get("upload") or {}).get("url"))
            d = self.details.get(r["mid"]) or {}
            players = " vs ".join(r.get("names") or []) or ", ".join(str(x) for x in r.get("roster") or [])
            cells = [
                (r["title"], str(r["title"]).lower()),
                (d.get("date", "…") if r["mid"] in self.details else "…", d.get("date_ts", 0)),
                (players, players.lower()),
                (str(r["points"]) if r.get("points") else "", int(r.get("points") or 0)),
                ("✓ On YouTube" if up else "The cut stopped" if r.get("failed") else "Updating the points video" if r.get("remaking") else "Video out of date" if r.get("stale") else "Cutting" if r.get("job") and step == 1
                 else f"{step} · {self.win.app.STEP_NAMES[step - 1]}" if step < 5 else "✓ Done", step),
                (f"{d['bytes'] / 1e9:.1f} GB" if d.get("bytes") else ("…" if r["mid"] not in self.details else ""),
                 d.get("bytes", 0)),
                ("removed" if r.get("recording_removed") else "missing" if r.get("no_recording") and r.get("points") else "kept"
                 if r.get("points") else "", 1 if r.get("recording_removed") or r.get("no_recording") else 0),
            ]
            for c, (txt, key) in enumerate(cells):
                it = SortItem(txt, key)
                if c == 0:
                    it.setData(Qt.UserRole + 1, r["mid"])
                    it.setToolTip(f"Match {r['mid']}. Next: {nxt}")
                if c in (3, 5):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(i, c, it)
        t.setSortingEnabled(True)
        for c in range(1, 7):                   # the name takes the rest of the width
            t.resizeColumnToContents(c)
            t.setColumnWidth(c, t.columnWidth(c) + 12)
        missing = [r["mid"] for r in rows if r["mid"] not in self.details]
        if missing and not getattr(self, "_det_busy", False):
            self._det_busy = True

            def done(res):
                self._det_busy = False
                self.details.update(res)
                self.sig = None
                self._render()
            run_bg(self.win.app.match_details, missing, done=done, fail=lambda m: setattr(self, "_det_busy", False))

    def _sel_rows(self):
        mids = []
        for ix in self.table.selectionModel().selectedRows():
            it = self.table.item(ix.row(), 0)
            if it is not None:
                mids.append(it.data(Qt.UserRole + 1))
        return [r for r in self.rows_now if r["mid"] in mids]

    def _open_row(self, row):
        it = self.table.item(row, 0)
        r = next((x for x in self.rows_now if it is not None and x["mid"] == it.data(Qt.UserRole + 1)), None)
        if r is None:
            return
        fl = self.win.app.quick.flow(r)                  # the lit step, else the review
        if fl["now"] == 2 and fl["can"][2]:
            self.win.open_quick(r["mid"])
        elif fl["can"][3]:
            self.win.open_review(r["mid"])
        else:
            self.win.status_msg("Nothing to open yet: the app is still cutting this match (see Jobs).")

    def _table_menu(self, pos):
        mn = self._build_menu(self._sel_rows())
        if mn is not None:
            mn.exec(self.table.viewport().mapToGlobal(pos))

    def _build_menu(self, rows):
        """The menu of the picked matches: a card's More ▾, a right-click on a card and one in the Details view are this
        same menu (2026-12-23), so every action is reachable from each. Built apart from showing it, so it can be
        checked without a menu popping up."""
        if not rows:
            return None
        mn = QMenu(self)
        mn.setToolTipsVisible(True)
        win = self.win
        busy = any(r.get("job") or r.get("rendering") is not None for r in rows)
        if len(rows) == 1:
            r = rows[0]
            mid, can = r["mid"], win.app.quick.flow(r)["can"]

            def add(text, go, on=True, tip=""):
                a = mn.addAction(text)
                a.setEnabled(bool(on))
                a.setToolTip(tip)
                a.triggered.connect(lambda _=False: go())
            if r.get("failed"):
                add("Try the cut again", lambda: win.retry_job(r["failed"]["id"]), tip="Finished steps are kept")
            if r.get("job") and not (r["job"].get("task") or ""):
                add("Stop the cut…", lambda: win.stop_cut(r["job"]["id"], r["title"]),
                    tip="Finished steps are kept: Try again on the card carries on from there")
            add("Quick questions…", lambda: win.open_quick(mid), can[2])
            add("Check and watch", lambda: win.open_review(mid), can[3])
            add("Players…", lambda: win.open_review(mid, players=True), can[3] and r.get("players"),
                "Names, line-ups and who serves first")
            add("Match start…", lambda: win.open_start(mid), r.get("points"),
                "Every point found, to pick the first one from; or type a time")
            if win.app.match_end_on():
                add("Match end…", lambda: win.open_review(mid, end=True), can[3],
                    "Pick the last real point: the clips after it stay out of the video")
            add("Cut again with the latest rules…", lambda: win.recut_match(mid), r.get("points") and not busy,
                "Same start, newest cutting rules. Your marks are kept only if the points don't change")
            if r.get("stale"):
                add("Make the points video again", lambda: win.rerender(mid), not busy)
            mn.addSeparator()
            add("Make the video with the score…", lambda: win.render_match(mid), can[3] and not busy)
            add("Upload…" if not (r.get("upload") or {}).get("url") else "Upload details…",
                lambda: UploadDialog(win, mid).exec(), r.get("videos") and not busy)
            up = (r.get("upload") or {}).get("url")
            if up:
                add("Watch on YouTube", lambda: QDesktopServices.openUrl(QUrl(up)))
            mn.addSeparator()
            add("Open folder", lambda: open_path(win.app.OUT / mid), tip="The match's folder: the finished videos")
            add("Rename…", lambda: win.rename_match(mid, r["title"]))
            if r.get("inbox_files"):
                add(f"Clean up raw files ({len(r['inbox_files'])} in the inbox)…",
                    lambda: win.cleanup_inbox(mid, r["inbox_files"]), r["videos"] and not busy,
                    "Sends this match's raw footage in your inbox folder to the Recycle Bin. The cut videos stay")
            mn.addSeparator()
        arch = all(r.get("archived") for r in rows)
        n = f" ({len(rows)})" if len(rows) > 1 else ""
        a = mn.addAction(("Move back to the Library" if arch else "Archive") + n)
        a.setToolTip("Archived matches are kept (nothing is deleted) but only show in the Library's Archived view")
        a.triggered.connect(lambda: self._archive_many(rows, not arch))
        if len(rows) == 1 and rows[0].get("no_recording"):
            a = mn.addAction("Get the full recording back…")
            a.setToolTip("Makes Bweh's copy of the full recording again from the original video or link")
            a.setEnabled(not busy)
            a.triggered.connect(lambda: win.get_recording(rows[0]["mid"]))
        a = mn.addAction("Free up space" + n + "…")
        a.setEnabled(not busy and any(not r.get("no_recording") for r in rows))
        a.triggered.connect(lambda: win.free_match_space(rows[0]["mid"]) if len(rows) == 1 else self._free_many(rows))
        if len(rows) == 1:
            mn.addSeparator()
            a = mn.addAction("Delete this match…")
            a.setEnabled(not busy)
            a.triggered.connect(lambda: win.delete_match(rows[0]["mid"], rows[0]["title"]))
        return mn

    def _archive_many(self, rows, on):
        for r in rows:
            self.win.app.set_archived(r["mid"], on)
        self.win.status_msg((f"{len(rows)} matches archived: they're in the Archived view" if len(rows) > 1 else
                             "Archived: it's in the Library's Archived view") if on else
                            f"{len(rows)} match(es) moved back to the Library")
        self.sig = None
        self.refresh()

    def _free_many(self, rows):
        """Free up space on several matches at once: one question with the total."""
        win = self.win
        rows = [r for r in rows if not r.get("no_recording") and not win._match_busy(r["mid"])]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            sp = {r["mid"]: win.app.match_space(r["mid"])["full"] for r in rows}
        finally:
            QApplication.restoreOverrideCursor()
        sp = {k: v for k, v in sp.items() if v / 1e9 >= 0.05}
        if not sp:
            QMessageBox.information(self, APP_NAME, "None of these matches has a full recording left to remove.")
            return
        if QMessageBox.question(self, APP_NAME, f"Free up {sum(sp.values()) / 1e9:.1f} GB by removing the full recording "
                                f"of {len(sp)} matches?\n\nThe finished videos, your marks and fixes, and everything "
                                "the app worked out stay: you can still watch them, change marks and upload them. "
                                "Changing points or clips, cutting them again or making the scored videos again needs the full recording: More ▾ → Get the "
                                "full recording back makes it again, if the original video or link is still there."
                                "\n\nThey go to the Recycle "
                                "Bin (Windows asks first if they're too big for it). Your own footage folders are not "
                                "touched.") != QMessageBox.Yes:
            return
        tot = 0
        for mid in sp:
            try:
                tot += win.app.free_space(mid)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, APP_NAME, f"{mid}: {e}")
        win.status_msg(f"Freed {tot / 1e9:.1f} GB")
        self.sig = None
        self.refresh()

    def refresh(self):
        if self.busy:
            return
        self.busy = True

        def fin(res):
            self.busy = False
            self._show(*res)
        run_bg(lambda: (self.win.app.library(), self.win.app.free_disk_gb(), self.win.app.inbox_scan()), done=fin,
               fail=lambda m: (setattr(self, "busy", False), self.free.setText(th("⚠ " + m))))

    def _show(self, rows, free, inbox=()):
        self.free.setText(th(f"{free} GB free on disk" if free is not None else ""))
        self._show_inbox(inbox)
        files = {it["mid"]: self.win.app.with_previews(it["files"]) for it in inbox}
        for r in rows:
            r["inbox_files"] = files.get(r["mid"], [])
            r["remaking"] = r["mid"] in _REMAKE       # its points video is being made again: not "out of date"
            r["stale"] = bool(r.get("stale")) and not r["remaking"]
        if any(r.get("to_check") == "pending" for r in rows):   # counts still being worked out: ask again shortly
            QTimer.singleShot(1500, self.refresh)
        arch = self.archbtn.isChecked()
        n_arch = sum(1 for r in rows if r.get("archived"))
        self.archbtn.setText(f"Archived ({n_arch})" if n_arch else "Archived")
        self.rows_arch = self._ordered([r for r in rows if bool(r.get("archived")) == arch])
        self._render()

    def _render(self):
        arch = self.archbtn.isChecked()
        q = self.search.text().strip()
        rows = [r for r in getattr(self, "rows_arch", []) if not q or self._match(r, q)]
        det = self.vdet.isChecked()
        sig = json.dumps([arch, det, q, sorted(self.details)] + [{k: v for k, v in r.items() if k != "mtime"}
                                                                  for r in rows], sort_keys=True, default=str)
        if sig == self.sig:
            return
        # a cut's progress changes every few seconds: never swap a card under a click that is half done or an open menu
        if self.isVisible() and (QApplication.mouseButtons() != Qt.NoButton or QApplication.activePopupWidget()):
            if not getattr(self, "_held", False):
                self._held = True
                QTimer.singleShot(250, lambda: (setattr(self, "_held", False), self._render()))
            return
        fresh = self.sig is None                     # asked for by name: build every card anew
        self.sig = sig
        self.rows_now = rows
        # keep where the user was scrolled (the user 2026-12-11: actions reloaded the list and left it at the bottom)
        bars = [w.verticalScrollBar() for w in (self.area, self.table)]
        keep = [b.value() for b in bars]

        def back():
            for b, v in zip(bars, keep):
                b.setValue(min(v, b.maximum()))
        QTimer.singleShot(0, back)
        QTimer.singleShot(120, back)                 # again once the cards' sizes have settled
        if det:
            self._fill_table(rows)
            return
        # only the cards whose match changed are built again: the others keep their buttons, tips and pictures
        had = {} if fresh else {c.r["mid"]: c for c in self.cards if getattr(c, "row_sig", None)}
        sigs = {r["mid"]: json.dumps({k: v for k, v in r.items() if k != "mtime"}, sort_keys=True, default=str)
                for r in rows}
        same = {m: c for m, c in had.items() if sigs.get(m) == c.row_sig}
        for c in self.cards:
            if same.get(c.r["mid"]) is c:
                self.grid.removeWidget(c)
                continue
            # NOT setParent(None) + deleteLater(): that hands the card to Python AND has Qt delete it, so it was freed
            # twice (Qt, then Python's garbage collector) -> random crashes (access violation / 0xc0000374, 2026-11-14).
            self.grid.removeWidget(c)
            c.hide()
            c.deleteLater()
        self.cards = []
        self.empty.setParent(None)
        if not rows:
            self.empty.setText(f"No match matches “{q}”." if q else
                               "No archived matches. Archive one from its card's More ▾ menu." if arch else
                               "No matches yet. Drop footage in your inbox folder (Settings) or use + New match.")
            self.grid.addWidget(self.empty, 0, 0)
        for r in rows:
            c = same.get(r["mid"])
            if c is None:
                c = MatchCard(self.win, r)
                c.row_sig = sigs[r["mid"]]
                self._thumb(c, r)
            self.cards.append(c)
        self.cols = 0
        self._relayout()

    def _show_inbox(self, inbox):
        d = self.win.app.load_settings().get("inbox_dir") or ""
        self.new_items = [it for it in inbox if it["state"] in ("new", "stopped")]
        self.inbox.show()
        self.inbox_open.setVisible(bool(d))
        if not d:
            self.inbox_l.setText("<b>Inbox:</b> not set up yet. Pick a folder for new footage: copy a recording into it and "
                                 "Bweh " + ("cuts it by itself." if self.win.app.load_settings().get("auto_cut_inbox", True)
                                            else "shows it here with a <b>Cut it</b> button.")
                                 + " (Or use + New match.)")
            self.inbox_b.setText("Set inbox folder…")
            self.inbox_b.show()
            return
        if not Path(d).is_dir():
            self.inbox_l.setText(th(f"<b>Inbox:</b> <span style='color:#c4314b'>the folder {esc(d)} can't be found</span> (moved, "
                                    "renamed or unplugged?). Bweh looks again by itself."))
            self.inbox_b.setText("Set inbox folder…")
            self.inbox_b.show()
            return
        if self.new_items:
            names = ", ".join(f"{it['mid']} ({it['gb']} GB)" for it in self.new_items[:4])
            auto = self.win.app.load_settings().get("auto_cut_inbox", True)
            short = sum(1 for it in self.new_items if it.get("short"))
            stopped = sum(1 for it in self.new_items if it["state"] == "stopped" and not it.get("short"))
            why = []
            if auto and short:
                why.append(f"{short} under {self.win.app.INBOX_MIN_MINUTES} min (clips, not matches)")
            if auto and stopped:
                why.append(f"{stopped} stopped or failed before")
            soon = auto and len(self.new_items) > short + stopped
            self.inbox_l.setText(th(f"<b>Inbox:</b> {len(self.new_items)} new recording"
                                 f"{'s' if len(self.new_items) != 1 else ''}: {esc(names)}"
                                 + (f"<br><span style='color:#5a6578'>Not cut by themselves: {esc('; '.join(why))}. "
                                    f"Cut it starts them.</span>" if why else "")
                                 + ("<br><span style='color:#5a6578'>Cutting starts by itself about 2 minutes after the "
                                    "copy has finished.</span>" if soon else "")))
            self.inbox_b.setText(th(f"Cut {'them' if len(self.new_items) > 1 else 'it'}"))
            self.inbox_b.show()
        else:
            busy = sum(1 for it in inbox if it["state"] == "cutting")
            coming = [it for it in inbox if it["state"] == "copying"]
            self.inbox_l.setText(th(f"<b>Inbox</b> <span style='color:#5a6578'>({esc(d)}):</span> "
                                 + (f"{esc(', '.join(it['mid'] for it in coming))} is still being copied." if coming else
                                    f"{busy} being cut." if busy else "nothing new. Drop the next match's footage here.")))
            self.inbox_b.hide()

    def process_inbox(self):
        d = self.win.app.load_settings().get("inbox_dir") or ""
        if not d or not Path(d).is_dir():
            self.win.tabs.setCurrentWidget(self.win.setp)          # the Inbox folder row is in Settings > Files
            self.win.status_msg("Settings > Files > Inbox folder: Choose…, then Save.")
            return
        # the user 2026-12-06: Cut it should be the same as New match, so who played (and the scores) can go in
        # before the cut; one New match window per new recording, filled in (Cancel skips that one)
        n = 0
        items = list(self.new_items)
        for k, it in enumerate(items):
            dlg = NewMatchDialog(self.win, prefill=it, step=(k + 1, len(items)))
            if dlg.exec() == QDialog.Accepted:
                n += 1
                if dlg.same is not None and dlg.same.isChecked():     # the rest with the same settings, no more windows
                    rest = [{"input": x["input"], "mid": x["mid"]} for x in items[k + 1:]]

                    def queued(r, n=n):
                        self.win.status_msg(f"{n + r['queued']} recording(s) added to Jobs")
                        self.refresh()
                        if r["errors"]:
                            QMessageBox.warning(self, APP_NAME, "Not started:\n" + "\n".join(r["errors"][:10]))
                    self.win.status_msg(f"Adding {len(rest)} more recording(s) with the same settings…")
                    run_bg(self.win.app.new_match_jobs_like, dlg.body, rest, done=queued)
                    return
        if n:
            self.win.status_msg(f"{n} recording(s) added to Jobs")
            self.sig = None
            self.refresh()

    def _thumb(self, card, r):
        mid = r["mid"]
        sheet = self.win.app.OUT / mid / "start_check.jpg"
        key = (mid, round(r["mtime"]), r.get("first_s"))
        if key in self.thumbs:
            card.set_thumb(self.thumbs[key])
            return

        def load():
            if sheet.exists():
                return ("img", str(sheet))
            if r.get("proxy") and r.get("first_s") is not None:
                return ("jpg", self.win.app.thumb(mid, r["first_s"] + 1.5, 336))
            return None

        def done(res):
            if not res:
                return
            if res[0] == "img":
                pm = QPixmap(res[1])
                pm = pm.copy(0, 0, min(320, pm.width()), min(180, pm.height()))     # first tile of the sheet
            elif res[1]:
                pm = jpeg_pixmap(res[1])
            else:
                return
            self.thumbs[key] = pm
            try:
                card.set_thumb(pm)
            except RuntimeError:
                pass                               # the card was rebuilt meanwhile
        run_bg(load, done=done, fail=lambda m: None)

    def _order(self):
        return [x for x in str(self.win.app.load_settings().get("library_order") or "").split(",") if x]

    def _ordered(self, rows):
        """The user's dragged order (Settings library_order); matches not in it yet (new ones) stay on top as before."""
        pos = {m: k for k, m in enumerate(self._order())}
        if not pos:
            return rows
        return [r for r in rows if r["mid"] not in pos] + sorted((r for r in rows if r["mid"] in pos),
                                                                  key=lambda r: pos[r["mid"]])

    def move_match(self, mid, target, after=False):
        """Drop of card `mid` on card `target`: before it (or after it, dropped on its right half)."""
        if mid == target:
            return
        order = [r["mid"] for r in getattr(self, "rows_arch", [])]
        if mid not in order or target not in order:
            return
        order.remove(mid)
        order.insert(order.index(target) + (1 if after else 0), mid)
        rest = [m for m in self._order() if m not in order]           # archived / not shown: keep their places after
        self.win.app.save_settings({"library_order": ",".join(order + rest)})
        log_event(f"library: moved {mid} {'after' if after else 'before'} {target}")
        self.rows_arch = self._ordered(self.rows_arch)
        self.sig = None
        self._render()

    def _drop_filter(self, ev):
        t = ev.type()
        if t in (QEvent.DragEnter, QEvent.DragMove):
            if ev.mimeData().hasFormat(MatchCard.MIME):
                ev.acceptProposedAction()
                return True
        elif t == QEvent.Drop and ev.mimeData().hasFormat(MatchCard.MIME):
            mid = bytes(ev.mimeData().data(MatchCard.MIME)).decode()
            p = ev.position().toPoint()
            cards = [c for c in self.cards if c.isVisible()]
            if cards:
                tgt = min(cards, key=lambda c: (c.geometry().center() - p).manhattanLength())
                self.move_match(mid, tgt.r["mid"], after=p.x() > tgt.geometry().center().x())
            ev.acceptProposedAction()
            return True
        return False

    def eventFilter(self, o, e):
        if o is getattr(self, "inner", None) and self._drop_filter(e):
            return True
        return super().eventFilter(o, e)

    def _relayout(self):
        cols = max(1, (self.area.viewport().width() - 10) // 372)
        if cols == self.cols:
            return
        self.cols = cols
        for c in self.cards:
            self.grid.removeWidget(c)
        for i, c in enumerate(self.cards):
            self.grid.addWidget(c, i // cols, i % cols)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()


# ---------------------------------------------------------------- New match
class NewMatchDialog(QDialog):
    """+ New match (Library): a folder, a video file or a YouTube link, cut with the defaults from Settings."""

    def __init__(self, win, prefill=None, step=None):
        super().__init__(win)
        self.win = win
        self.info = None
        self.setWindowTitle("New match" + (f" – from the inbox ({step[0]} of {step[1]})" if step and step[1] > 1
                                           else " – from the inbox" if prefill else ""))
        self.resize(760, 260)
        # the form scrolls, Start cutting stays in sight: with 4 line-ups it went off the bottom of a laptop (2026-12-29)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 8)
        area = self.area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        area.setWidget(inner)
        outer.addWidget(area, 1)
        lay = QVBoxLayout(inner)
        box = QGroupBox("YouTube link, GoPro chapter folder, or video file(s)")
        bl = QVBoxLayout(box)
        self.inp = QLineEdit()
        self.inp.setPlaceholderText("https://www.youtube.com/watch?v=…   or   a folder / video file on this PC")
        f = self.inp.font()
        f.setPointSize(f.pointSize() + 2)
        self.inp.setFont(f)
        bl.addWidget(self.inp)
        row = QHBoxLayout()
        b = QPushButton("📁 Choose folder…")
        b.clicked.connect(self.pick_folder)
        row.addWidget(b)
        b = QPushButton("🎞 Choose video file(s)…")
        b.setToolTip("Ctrl+click or Shift+click in the file window to pick several")
        b.clicked.connect(self.pick_file)
        row.addWidget(b)
        row.addStretch(1)
        bl.addLayout(row)
        self.msg = QLabel()
        self.msg.setWordWrap(True)
        bl.addWidget(self.msg)
        self.recbox = QWidget()
        self.recl = QVBoxLayout(self.recbox)
        self.recl.setContentsMargins(0, 0, 0, 0)
        self.recg = QButtonGroup(self)
        bl.addWidget(self.recbox)
        # several files picked (Jon 2026-12-18): one match joined in name order, or one match each, same settings
        self.files = []
        self.multi = QWidget()
        ml = QVBoxLayout(self.multi)
        ml.setContentsMargins(0, 0, 0, 0)
        self.m_join = QRadioButton("One match: they're parts of one recording, join them in this order")
        self.m_each = QRadioButton("A separate match for each file, all with the settings below")
        self.m_join.setChecked(True)
        self.m_list = QLabel()
        self.m_list.setWordWrap(True)
        self.m_list.setStyleSheet(th("color:#5a6578"))
        for w_ in (self.m_join, self.m_each, self.m_list):
            ml.addWidget(w_)
        self.multi.hide()
        bl.addWidget(self.multi)
        lay.addWidget(box)
        # the match's name from the start (the user: "that's the match with me and J against S and J"); the teams are
        # added in Match setup once the players are named
        nb = QGroupBox("Match name")
        nl = QHBoxLayout(nb)
        nl.addWidget(QLabel("Type"))
        self.kind = QComboBox()
        self.kind.setEditable(True)
        try:
            self.kind.addItems(self.win.app.past_kinds())
        except Exception:  # noqa: BLE001
            self.kind.addItems(["Doubles"])
        self.kind.setToolTip("e.g. Mixed 8.5 Doubles. Types you used before are in the list.")
        self.kind.setMinimumWidth(190)
        nl.addWidget(self.kind)
        nl.addWidget(QLabel("Name"))
        self.title = QLineEdit()
        self.title.setPlaceholderText("Mixed 8.5 Doubles – Sat Nov 29")
        nl.addWidget(self.title, 1)
        self.date = ""
        self._auto_title = True
        self.title.textEdited.connect(lambda _: setattr(self, "_auto_title", False))
        self.kind.currentTextChanged.connect(lambda _: self._suggest())
        self._suggest()
        lay.addWidget(nb)
        # the user 2026-12-06: the players' names now, so the Players window (after the match start) only asks who is
        # who; any names or nicknames, for this match only
        # 2026-12-06: rows of line-ups (partners or players changing during the recording), the teams as pairs
        pb = QGroupBox("Who played (optional: any names, initials or nicknames, for this match only)")
        pl = QVBoxLayout(pb)
        self.lineups = LineupsEditor(lambda rows: self._sets_title())
        pl.addWidget(self.lineups)
        self.kind.currentTextChanged.connect(lambda t: self.lineups.set_singles("singles" in t.lower()))
        self.lineups.set_singles("singles" in self.kind.currentText().lower())
        lay.addWidget(pb)
        sb = QGroupBox("What was played (normally leave it: best of 3)")
        self.sb = sb
        sbl = QVBoxLayout(sb)
        self.sets = SetsEditor(lambda *a: None)
        self.sets.set_from({})
        sbl.addWidget(self.sets)
        lay.addWidget(sb)
        lay.addWidget(QLabel(th("<span style='color:#5a6578'>Cut with your default settings (Settings tab). "
                             "Progress shows on the match's card in the Library.</span>")))
        self.same = None                               # inbox, several new recordings: these settings for all
        if step and step[1] > step[0]:
            rest = step[1] - step[0]
            self.same = QCheckBox(f"Use these settings for the other {rest} new recording{'s' if rest > 1 else ''} "
                                  f"too (each its own match, named from its own date)")
            lay.addWidget(self.same)
        self.mid = ""                                  # the picked recording when a folder holds several, ...
        self.mid_for = ""                              # ... and the input it was picked for
        r3 = QHBoxLayout()
        self.go = QPushButton("Start cutting")
        self.go.setEnabled(False)
        self.go.setMinimumWidth(140)
        self.go.clicked.connect(self.start)
        r3.addWidget(self.go)
        self.gomsg = QLabel()
        r3.addWidget(self.gomsg, 1)
        b = QPushButton("Cancel")
        b.clicked.connect(self.reject)
        r3.addWidget(b)
        r3.setContentsMargins(11, 0, 11, 0)
        outer.addLayout(r3)
        lay.addStretch(1)
        self.setMinimumWidth(inner.minimumSizeHint().width() + 24)
        no_enter(self)                                 # Enter in a name box opened the folder picker
        self.go.setDefault(True)
        self.t = QTimer(self)
        self.t.setSingleShot(True)
        self.t.setInterval(400)
        self.t.timeout.connect(self.inspect)
        self.inp.textChanged.connect(lambda _: self.t.start())
        self.seq = 0
        if prefill:
            self.mid, self.mid_for = prefill.get("mid") or "", str(prefill.get("input") or "").strip()
            self.inp.setText(str(prefill.get("input") or ""))

    def _sets_title(self):
        many = len({json.dumps(sorted(sorted(str(x).strip().lower() for x in t) for t in r.get("teams") or []))
                    for r in self.lineups.get()}) > 1
        self.sb.setTitle("How each line-up was played (its own scoreboard; normally leave it: best of 3)" if many
                         else "What was played (normally leave it: best of 3)")

    def _suggest(self):
        if self._auto_title:
            from review import suggest_title
            self.title.setText(th(suggest_title(self.kind.currentText(), (), self.date)))

    def _start_dir(self):
        v = self.inp.text().strip().strip('"')
        if v and Path(v).exists():
            return str(Path(v) if Path(v).is_dir() else Path(v).parent)
        d = Path.home() / "Desktop" / "Tennis"
        return str(d if d.exists() else Path.home() / "Desktop")

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose the folder with the GoPro chapters (GX01xxxx.MP4 …)",
                                             self._start_dir())
        if d:
            self.inp.setText(th(str(Path(d))))

    def pick_file(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Choose the match video (Ctrl+click: several)", self._start_dir(),
                                             "Videos (*.mp4 *.mov *.m4v *.mkv *.webm *.avi *.mts *.ts);;All files (*.*)")
        if len(fs) == 1:
            self.inp.setText(th(str(Path(fs[0]))))
        elif fs:
            fs = sorted(fs, key=lambda f: Path(f).name.lower())
            try:
                lst = self.win.app.write_file_list(fs)
            except OSError as ex:
                QMessageBox.warning(self, APP_NAME, f"Couldn't note the picked files: {ex}")
                return
            self.files = fs
            names = [Path(f).name for f in fs]
            self.m_list.setText(th(esc(", ".join(names[:12]) + (f" … ({len(names)} files)" if len(names) > 12 else ""))))
            self.multi.show()
            self.inp.setText(th(lst))

    def _clear_recs(self):
        for b in self.recg.buttons():
            self.recg.removeButton(b)
        while self.recl.count():
            it = self.recl.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    def _grow(self):
        """The list of recordings needs its own room: without this the rows below it were squashed (2026-12-24)."""
        fit_window(self, self.area)

    def showEvent(self, e):
        super().showEvent(e)
        fit_window(self, self.area)

    def inspect(self):
        v = self.inp.text().strip()
        if v != self.mid_for:                             # another input: the number picked before isn't its (2026-12-29:
            self.mid = ""                                 # a new video went in under another match's number)
        if not v.lower().endswith(".bwehfiles"):          # typed / picked something else: no longer several files
            self.files = []
            self.multi.hide()
        self._clear_recs()
        self.go.setEnabled(False)
        self.info = None
        self.seq += 1
        seq = self.seq
        if not v:
            self.msg.setText("")
            return
        self.msg.setText("Checking…")

        def done(r):
            if seq != self.seq:
                return
            self.info = r
            ok = r.get("ok")
            try:
                self.date = self.win.app.recording_date(v, r.get("mid"))
            except Exception:  # noqa: BLE001
                self.date = ""
            self._suggest()
            txt = ("✓ " if ok else "⚠ ") + (r.get("message") or "") + (f"  →  match id {r['mid']}" if r.get("mid") else "")
            self.msg.setText(th(f"<span style='color:{'#1f8f5a' if ok else '#c4314b'}'>{esc(txt)}</span>"))
            if ok and len(r.get("recordings") or []) > 1:
                for x in r["recordings"]:
                    rb = QRadioButton(f"Recording {x['id']}  ({x['chapters']} chapter(s), {x['gb']} GB)")
                    rb.toggled.connect(lambda on, i=x["id"]: on and (setattr(self, "mid", i), setattr(self, "mid_for", v), self.go.setEnabled(True)))
                    self.recg.addButton(rb)
                    self.recl.addWidget(rb)
                    if str(x["id"]) == str(self.mid):      # from the inbox: that recording
                        rb.setChecked(True)
                QTimer.singleShot(0, self._grow)
                return
            self.go.setEnabled(bool(ok))

        def fail(m):
            if seq == self.seq:
                self.msg.setText(th(f"<span style='color:#c4314b'>⚠ {esc(m)}</span>"))
        run_bg(self.win.app.inspect_input, v, done=done, fail=fail)

    def start(self):
        self.go.setEnabled(False)
        body = {"input": self.inp.text().strip(), "mid": self.mid, "settings": {},
                "title": self.title.text().strip(), "kind": self.kind.currentText().strip(),
                "sets_plan": self.sets.plan(), "match_tb": self.sets.match_tb(), **self.sets.extra(),
                "roster": self.lineups.names(), "lineups": self.lineups.get(),
                "title_fixed": not self._auto_title}

        self.body = body

        def done(j):
            self.win.status_msg("Added. Its card shows here once the video is downloaded; until then see the Jobs tab."
                                if re.match(r"https?://|www\.", body["input"], re.I) else
                                "Cutting started. Progress shows on the match's card (details: Jobs tab).")
            self.win.tabs.setCurrentWidget(self.win.lib)
            self.win.lib.refresh()
            self.accept()

        def fail(m):
            self.gomsg.setText(th(f"<span style='color:#c4314b'>⚠ {esc(m)}</span>"))
            self.go.setEnabled(True)
        if len(self.files) > 1 and self.m_each.isChecked():     # one match per file, same settings
            first = dict(body, input=self.files[0], mid="")
            items = [{"input": f, "mid": ""} for f in self.files[1:]]

            def each():
                self.win.app.new_match_job(first)
                r = self.win.app.new_match_jobs_like(first, items)
                return r["queued"] + 1, r["errors"]

            def each_done(r):
                done(None)                    # closed: Start cutting again would have started the first ones twice
                if r[1]:
                    QMessageBox.warning(self.win, APP_NAME, f"{r[0]} started. Not started: " + "; ".join(r[1][:5]))
            run_bg(each, done=each_done, fail=fail)
            return
        run_bg(self.win.app.new_match_job, body, done=done, fail=fail)


# ---------------------------------------------------------------- Jobs
STATUS_TXT = {"queued": "Queued", "running": "Running", "done": "Done", "failed": "Failed", "cancelled": "Cancelled",
              "needs_start": "Questions waiting", "interrupted": "Interrupted"}
STATUS_COL = {"running": "#8a6d00", "done": "#1f8f5a", "failed": "#c4314b", "needs_start": "#b36b00",
              "interrupted": "#b36b00"}


def job_view(app, j):
    """The extra live fields the browser's /api/jobs added: log tail, tool output, YOLO percentage."""
    j = dict(j)
    j["log_tail"] = app.tail(Path(j["log"]), 60) if j["status"] != "queued" else []
    j["tool_tail"] = []
    if j["status"] == "running" and j.get("mid"):
        al = app.OUT / j["mid"] / "autocut.log"
        if al.exists() and al.stat().st_mtime >= (j.get("started") or 0):
            j["tool_tail"] = app.tail(al, 8)
            pm = [re.fullmatch(r"(\d+)/(\d+)", x.strip()) for x in j["tool_tail"]]
            pm = [x for x in pm if x]
            if pm and (j.get("step") or "").startswith(("Finding the players (whole", "Finding the players (slowest")):   # people.py, not the helpers
                a, b = map(int, pm[-1].groups())
                j["detail"] = f"{100 * a / max(b, 1):.0f} %"
    return j


class BoostsDialog(QDialog):
    """Speed boosts (boosts.listing works out all the texts): what this PC runs on now, what is worth adding, and what
    else there is, each with what to expect for a 90-minute match and only the buttons that make sense."""
    HEADS = {"now": "What you have", "next": "Worth adding", "other": "Other options"}
    TONE = {"green": "#1f8f5a", "blue": "#1f6fd1", "red": "#c4314b", "amber": "#b36b00", "grey": "#5a6578"}

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Speed boosts")
        self.resize(780, 700)
        lay = QVBoxLayout(self)
        self.head = QLabel("Looking at this PC…")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.box = QWidget()
        self.rows = QVBoxLayout(self.box)
        self.rows.addStretch(1)
        sc.setWidget(self.box)
        self.area, self._sized = sc, False
        lay.addWidget(sc, 1)
        foot = QLabel(th("<span style='color:#5a6578'>Everything here is optional. When you add something, Bweh downloads "
                         "it, sets it up and checks it on this PC: it has to give the same answers and be faster, or it "
                         "stays off. If it ever fails during a cut, that match finishes without it. <b>Tested by Bweh</b> "
                         "means it cut real matches just as well on Bweh's own test PC. <b>Experimental</b> means it "
                         "hasn't been tried on the kind of card it's for.</span>"))
        foot.setWordWrap(True)
        lay.addWidget(foot)
        r = QHBoxLayout()
        r.addStretch(1)
        b = QPushButton("Close")
        b.clicked.connect(self.accept)
        r.addWidget(b)
        lay.addLayout(r)
        self.refresh()

    def refresh(self):
        a = self.win.app
        busy = {j.get("input") for j in (a.JOBS.snapshot() if a.JOBS else [])
                if j.get("task") in ("boost", "speedpack") and j["status"] in ("queued", "running")}
        using = None if a.ON_CPU is None else not a.ON_CPU

        def look():
            import boosts
            return boosts.listing(busy, using)
        run_bg(look, done=self._show, fail=lambda m: self.head.setText(f"Couldn't look at this PC: {esc(m)}"))

    def _show(self, d):
        while self.rows.count() > 1:
            w = self.rows.takeAt(0).widget()
            if w:
                w.deleteLater()
        self.head.setText(th(f"<span style='font-size:12pt'>{esc(d['head'])}</span><br><b style='font-size:12pt'>"
                             f"{esc(d['todo'])}</b><br><span style='color:#5a6578'>{esc(d['times'])}</span>"))
        last, i = None, 0
        for b in d["boosts"]:
            if b["group"] != last:
                last = b["group"]
                t = QLabel(f"<b>{self.HEADS[last]}</b>")
                t.setContentsMargins(2, 8 if i else 0, 0, 0)
                self.rows.insertWidget(i, t)
                i += 1
            self.rows.insertWidget(i, self._card(b))
            i += 1
        fit_window(self, self.area, shrink=not self._sized)
        self._sized = True

    def _card(self, b):
        f = QFrame()
        f.setFrameShape(QFrame.StyledPanel)
        f.setStyleSheet(th("QFrame{border:1px solid #dfe4ea;border-radius:6px;background:#fafbfc}"
                           "QLabel{border:none;background:transparent}"))
        g = QVBoxLayout(f)

        def line(html):
            w = QLabel(th(html))
            w.setWordWrap(True)
            g.addWidget(w)
        grey = "<span style='color:#5a6578'>{}</span>".format
        line(f"<b style='font-size:11pt'>{esc(b['title'])}</b> &nbsp; <span style='color:{self.TONE[b['tone']]}'>● "
             f"{esc(b['state'])}</span> &nbsp; " + grey("Tested by Bweh" if b["tested"] else "Experimental"))
        if b["why"]:
            line(f"<span style='color:{self.TONE['amber']}'>{esc(b['why'][0].upper() + b['why'][1:])}</span>")
        if b["hint"]:
            line(f"<b>{esc(b['hint'])}</b>")
        line(esc(b["what"]))
        line(f"What to expect: {b['expect']}{'' if b['expect'].endswith('.') else '.'} " + grey(esc(b["basis"])))
        if b["checked"]:
            line(grey(esc(b["checked"])))
        if b["act"] in ("add", "again"):
            line(grey(f"One-time setup: {esc(b['setup'])}." + (" It runs in the background, and cuts go first."
                                                               if b["long"] else "")))
        r = QHBoxLayout()
        text, fn = {"on": ("Switch on", lambda: self._do("on", b)), "off": ("Switch off", lambda: self._do("off", b)),
                    "add": ("Add it", lambda: self._try(b)), "again": ("Try again", lambda: self._try(b))
                    }.get(b["act"], ("", None))
        if text:
            x = QPushButton(text)
            x.clicked.connect(fn)
            r.addWidget(x)
            r.addStretch(1)
            g.addLayout(r)
        return f

    def _do(self, what, b):
        import boosts
        if b["pack"] and what == "off" and QMessageBox.question(
                self, APP_NAME, "Switch it off and use the processor instead? Cutting then takes many hours. The download "
                "stays on this PC, so you can switch it back on here.", QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            (boosts.on if what == "on" else boosts.off)(b["id"])
            if b["pack"]:
                QMessageBox.information(self, APP_NAME, f"Switched {what}. Restart Bweh to use the "
                                        + ("graphics card." if what == "on" else "processor."))
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, str(ex))
        self.refresh()

    def _try(self, b):
        msg = (f"Add {b['title']}?\n\nSetup: {b['setup']}. Bweh then checks it on this PC before using it. It runs as a "
               "job on the Jobs tab" + (" and waits for any cut, so Bweh works normally meanwhile" if b["long"] else "")
               + "." + (" Restart Bweh when it's done." if b["pack"] else ""))
        if QMessageBox.question(self, APP_NAME, msg, QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        try:                                            # a card's speed-up: the same job as Settings and the first start
            j = self.win.app.speedpack_job(b["pack"]) if b["pack"] else self.win.app.boost_job(b["id"])
        except ValueError as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        self.win.status_msg("Setting it up: progress on the Jobs tab")
        self.win.jobsp.select(j["id"])
        self.refresh()


class JobsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.cur = None
        self.jobs = []
        lay = QVBoxLayout(self)
        jh = QHBoxLayout()
        jh.addWidget(QLabel("<b style='font-size:14pt'>Jobs</b>"))
        jh.addStretch(1)
        bb = QPushButton("Explore speed boosts…")
        bb.setToolTip("Optional downloads that make cutting faster on this PC (each one checked by Bweh first)")
        bb.clicked.connect(lambda: BoostsDialog(self.win).exec())
        jh.addWidget(bb)
        lay.addLayout(jh)
        n = QLabel("One heavy job runs at a time; the others wait. A crash (e.g. the graphics card busy) resumes by itself "
                   "up to 4 times, keeping finished steps. Closing the app stops a running job; it carries on when you open the app again. "
                   "Ctrl+click or Shift+click picks several jobs to cancel or remove at once (Ctrl+A: all).")
        n.setWordWrap(True)
        n.setStyleSheet(th("color:#5a6578"))
        lay.addWidget(n)
        sp = QSplitter(Qt.Vertical)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Status", "Match", "Title", "Step", "Time"])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)   # Jon 2026-12-18: cancel / remove several
        self.tree.header().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tree.setColumnWidth(0, 110)
        self.tree.setColumnWidth(1, 120)
        self.tree.setColumnWidth(3, 330)
        self.tree.itemSelectionChanged.connect(self._sel)
        sp.addWidget(self.tree)
        det = QWidget()
        dl = QVBoxLayout(det)
        dl.setContentsMargins(0, 0, 0, 0)
        self.d_title = QLabel()
        self.d_title.setWordWrap(True)
        self.d_title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.d_step = QLabel()
        self.d_step.setWordWrap(True)
        self.d_res = QLabel()
        self.d_res.setWordWrap(True)
        self.d_err = QLabel()
        self.d_err.setWordWrap(True)
        self.d_err.setStyleSheet(th("color:#c4314b"))
        self.d_err.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.d_set = QLabel()
        self.d_set.setStyleSheet(th("color:#5a6578"))
        for x in (self.d_title, self.d_step, self.d_res, self.d_err, self.d_set):
            dl.addWidget(x)
        br = QHBoxLayout()
        self.b_cancel = QPushButton("Cancel")
        self.b_retry = QPushButton("Try again")
        self.b_start = QPushButton("Quick questions…")
        self.b_review = QPushButton("Check and watch")
        self.b_folder = QPushButton("Open folder")
        self.b_remove = QPushButton("Remove from list")
        for b in (self.b_cancel, self.b_retry, self.b_start, self.b_review, self.b_folder, self.b_remove):
            br.addWidget(b)
        br.addStretch(1)
        dl.addLayout(br)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        dl.addWidget(self.log, 1)
        sp.addWidget(det)
        sp.setSizes([260, 420])
        lay.addWidget(sp, 1)
        self.b_cancel.clicked.connect(lambda: self._op("cancel"))
        self.b_retry.clicked.connect(lambda: self._op("retry"))
        self.b_remove.clicked.connect(lambda: self._op("remove"))
        self.b_start.clicked.connect(lambda: self.cur and self.cur.get("mid") and win.open_quick(self.cur["mid"]))
        self.b_review.clicked.connect(lambda: self.cur and self.cur.get("mid") and win.open_review(self.cur["mid"]))
        self.b_folder.clicked.connect(self._open_folder)
        self._show_detail(None)

    def _open_folder(self):
        j = self.cur
        if not j:
            return
        if j.get("task") == "share":                  # the folder the copy (and the zip) went into
            open_path(Path(j.get("input") or ""))
        elif j.get("mid"):
            open_path(self.win.app.OUT / j["mid"])

    def select(self, jid):
        self._want = jid
        self.refresh()

    def refresh(self):
        app = self.win.app
        jobs = app.JOBS.snapshot()[-60:][::-1]
        self.jobs = jobs
        want = getattr(self, "_want", None) or (self.cur or {}).get("id")
        keep = set() if getattr(self, "_want", None) else {it.data(0, Qt.UserRole) for it in self.tree.selectedItems()}
        self._want = None
        self.tree.blockSignals(True)
        if self.tree.topLevelItemCount() != len(jobs) or any(
                self.tree.topLevelItem(i).data(0, Qt.UserRole) != j["id"] for i, j in enumerate(jobs)):
            self.tree.clear()
            for j in jobs:
                it = QTreeWidgetItem()
                it.setData(0, Qt.UserRole, th(j["id"]))
                self.tree.addTopLevelItem(it)
        for i, j in enumerate(jobs):
            it = self.tree.topLevelItem(i)
            el = dur((j.get("ended") or time.time()) - j["started"]) if j.get("started") else ""
            it.setText(0, th(STATUS_TXT.get(j["status"], j["status"])))
            it.setForeground(0, QBrush(QColor(th(STATUS_COL.get(j["status"], "#5a6578")))))
            it.setText(1, j.get("mid") or "")
            it.setText(2, j.get("title") or j.get("input") or "")
            it.setToolTip(2, j.get("input") or "")
            pg = self.win.app.job_progress(j, jobs) if j["status"] == "running" else None
            it.setText(3, th((f"{pg['text']} · " if pg else "") + (j.get("step") or "")
                       + (f" · {j['detail']}" if j.get("detail") else "")))
            it.setToolTip(3, th(self.win.app.progress_tip(pg)))
            it.setText(4, th(el))
            if j["id"] == want:
                it.setSelected(True)
                self.tree.setCurrentItem(it)
            elif j["id"] in keep:
                it.setSelected(True)
        if want is None and jobs and not self.tree.selectedItems():
            self.tree.topLevelItem(0).setSelected(True)
        self.tree.blockSignals(False)
        self._sel()

    def _picked(self):
        """The selected jobs (several with Ctrl / Shift + click)."""
        ids = {it.data(0, Qt.UserRole) for it in self.tree.selectedItems()}
        return [j for j in self.jobs if j["id"] in ids]

    def _sel(self):
        its = self.tree.selectedItems()
        cur = self.tree.currentItem()
        it0 = cur if cur is not None and cur.isSelected() else (its[0] if its else None)
        jid = it0.data(0, Qt.UserRole) if it0 else None
        j = next((x for x in self.jobs if x["id"] == jid), None)
        self._show_detail(job_view(self.win.app, j) if j else None)

    def _show_detail(self, j):
        self.cur = j
        for b in (self.b_cancel, self.b_retry, self.b_start, self.b_review, self.b_folder, self.b_remove):
            b.setVisible(False)
        if not j:
            self.d_title.setText(th("<span style='color:#5a6578'>No jobs yet. Add a match with + New match on the Library tab.</span>"))
            for x in (self.d_step, self.d_res, self.d_err, self.d_set):
                x.setText("")
            self.log.setPlainText("")
            return
        s = j.get("settings") or {}
        what = f"from {hms(j['start'])}" if j.get("start") else "find points" if j.get("start") == 0 else ""
        share = j.get("task") == "share"
        kind = ("copy to share" if share else "graphics-card speed-up" if j.get("task") == "speedpack"
                else "speed boost" if j.get("task") == "boost" else "full recording" if j.get("task") == "recording"
                else "cut and make the video" if j.get("render") else "find the points first")
        el = dur((j.get("ended") or time.time()) - j["started"]) if j.get("started") else ""
        meta = " · ".join(x for x in [f"match {j['mid']}" if j.get("mid") else "", kind, what, el,
                                      f"attempt {j['attempt']}" if j.get("attempt", 0) > 1 else ""] if x)
        self.d_title.setText(th(f"<b>{esc(j.get('title') or j['input'])}</b><br><span style='color:#5a6578'>{esc(meta)}</span>"))
        col = STATUS_COL.get(j["status"], "#5a6578")
        self.d_step.setText(th(f"<b style='color:{col}'>{STATUS_TXT.get(j['status'], j['status'])}</b>{'' if str(j.get('step')) == STATUS_TXT.get(j['status']) else ' · ' + esc(j.get('step'))}"
                            + (f" <span style='color:#5a6578'>· {esc(j['detail'])}</span>" if j.get("detail") else "")))
        r = j.get("result") or {}
        res = ""
        if r.get("points"):
            res = f"{r['points']} points, {r.get('play_min')} min of play, {r.get('faults')} faults/lets cut"
            if r.get("guess") is not None and j.get("start") == 0:
                res += f", warm-up guess {hms(r['guess'])}"
            if r.get("video"):
                res += f" → {r['video']}"
            if r.get("exported"):
                res += f" (copied to {r['exported']})"
        self.d_res.setText(th(esc(res)))
        few = (f"Only {r.get('points')} points found in {r['few']} min of video: the app probably couldn't see the "
               f"court or the players (camera angle, light, or not a tennis match). Check that the camera shows the "
               f"whole court, or send a problem report (Help menu)." if r.get("few") else "")
        self.d_err.setText(th("⚠ " + j["error"] if j.get("error") else ("⚠ " + few if few else "")))
        self.d_set.setText(th(" · ".join(x for x in ["faults " + ("shown" if s.get("show_faults") else "cut"),
                                                   "new-game start " + str(s.get("start_new_game")),
                                                   "other starts " + str(s.get("start_other")),
                                                   "end " + str(s.get("end"))])
                           if not j.get("task") else ""))
        st = j["status"]
        self.b_cancel.setVisible(st in ("running", "queued"))
        self.b_retry.setVisible(st in ("failed", "cancelled", "interrupted"))
        self.b_retry.setText(th("Carry on" if st == "interrupted" else "Try again"))
        self.b_start.setVisible(st == "needs_start" and bool(j.get("mid")))
        self.b_review.setVisible(st == "done" and bool(j.get("mid")) and bool(j.get("render")) and not any(
            x.get("mid") == j["mid"] and not x.get("task") and x["status"] in ("queued", "running")      # being cut again, as on its card
            for x in self.win.app.JOBS.snapshot()))
        self.b_folder.setVisible((bool(j.get("mid")) or (share and st == "done")) and st != "queued")
        self.b_remove.setVisible(st != "running")
        self.b_cancel.setText("Cancel")
        self.b_remove.setText("Remove from list")
        many = self._picked()
        if len(many) > 1:                       # several picked: Cancel / Remove act on all that allow it
            nc = sum(x["status"] in ("running", "queued") for x in many)
            nr = sum(x["status"] != "running" for x in many)
            for b in (self.b_retry, self.b_start, self.b_review, self.b_folder):
                b.setVisible(False)
            self.b_cancel.setVisible(nc > 0)
            self.b_cancel.setText(th(f"Cancel {nc} job{'s' if nc != 1 else ''}"))
            self.b_remove.setVisible(nr > 0)
            self.b_remove.setText(th(f"Remove {nr} from list"))
        lines = list(j.get("log_tail") or [])
        if j.get("tool_tail"):
            lines += ["--- tool output ---"] + j["tool_tail"]
        txt = "\n".join(lines)
        if txt != self.log.toPlainText():
            sb = self.log.verticalScrollBar()
            at_end = sb.value() >= sb.maximum() - 2
            self.log.setPlainText(txt)
            if at_end:
                sb.setValue(sb.maximum())

    def _op(self, op):
        j = self.cur
        if not j:
            return
        many = self._picked() if op in ("cancel", "remove") else []
        if len(many) > 1:
            ok = {"cancel": ("running", "queued")}.get(op)
            sel = [x for x in many if (x["status"] in ok if ok else x["status"] != "running")]
        else:
            sel = [j]
        if op == "cancel" and QMessageBox.question(
                self, APP_NAME, ("Cancel this job?" if len(sel) == 1 else f"Cancel these {len(sel)} jobs?")
                + " Finished steps are kept.") != QMessageBox.Yes:
            return
        jobs = self.win.app.JOBS
        if op == "cancel":
            # queued ones first: cancelling the running one first would let the next queued one start
            def cancel_all(ids=[x["id"] for x in sorted(sel, key=lambda x: x["status"] == "running")]):
                for i in ids:
                    jobs.cancel(i)
            threading.Thread(target=cancel_all, daemon=True).start()
        else:
            for x in sel:
                {"retry": jobs.requeue, "remove": jobs.remove}[op](x["id"])
        QTimer.singleShot(300, self.refresh)


# ---------------------------------------------------------------- Quick questions (step 2)
def clip_pictures(lst, w=224, rows=False):
    """The clip pictures of the start, end and first / last serve windows, one look for all (2026-12-29). Fill lst with
    items holding the clip's number (rows) or start, then call load_pictures. rows: one a line, text beside it."""
    lst.setIconSize(QSize(w, w * 9 // 16))
    if not rows:
        lst.setViewMode(QListWidget.IconMode)
        lst.setGridSize(QSize(w + 16, w * 9 // 16 + 46))
        lst.setResizeMode(QListWidget.Adjust)
        lst.setMovement(QListWidget.Static)
        lst.setWordWrap(True)
        lst.setUniformItemSizes(True)
    ph = QPixmap(w, w * 9 // 16)
    ph.fill(QColor("#000000"))
    return QIcon(ph)


def load_pictures(lst, app, mid, at):
    """at: [(row, seconds in the recording)]; the pictures come in one by one."""
    if not (app.WORK / mid / "raw_proxy.mp4").exists():
        return

    def show(i, b):
        try:
            if b:
                lst.item(i).setIcon(QIcon(jpeg_pixmap(b)))
        except RuntimeError:                         # closed meanwhile
            pass
    for i, t in at:
        run_bg(app.thumb, mid, t + 1.5, 320, done=lambda b, i=i: show(i, b), fail=lambda m: None)


class MomentDialog(QDialog):
    """Pick a moment in the recording: the video, jumps, and one button that takes the moment on screen. Only while there
    are no clips yet; after the cut the questions open Match start and Match end (the owner 2026-12-29: two versions of each)."""

    def __init__(self, parent, path, t, what, title):
        super().__init__(parent)
        self.t = None
        self.setWindowTitle(title)
        fit_size(self, 980, 660)
        lay = QVBoxLayout(self)
        n = QLabel(th(f"Find <b>{esc(what.lower())}</b> and stop there. A few seconds early or late is fine."))
        n.setWordWrap(True)
        lay.addWidget(n)
        self.vp = VideoPanel(self, time_fn=lambda s: hms(s, True))
        self.vp.load(path)
        lay.addWidget(self.vp, 1)
        jr = QHBoxLayout()
        for txt, d in (("−10 min", -600), ("−1 min", -60), ("−10 s", -10), ("+10 s", 10), ("+1 min", 60), ("+10 min", 600)):
            b = QPushButton(txt)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, d=d: self.vp.seek(max(0.0, self.vp.position() + d), True))
            jr.addWidget(b)
        jr.addStretch(1)
        ok = QPushButton("Use this moment")
        ok.setDefault(True)
        ok.setFocusPolicy(Qt.NoFocus)                    # Space plays and pauses here too, it took the moment (2026-12-29)
        ok.setEnabled(False)                             # until the video is there: it would have taken 0:00:00
        self.vp.player.durationChanged.connect(lambda d: ok.setEnabled(d > 0))
        ok.clicked.connect(self._use)
        jr.addWidget(ok)
        b = QPushButton("Cancel")
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(self.reject)
        jr.addWidget(b)
        lay.addLayout(jr)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.vp.toggle)
        QTimer.singleShot(0, lambda: self.vp.seek(max(0.0, (t or 0.0) - 3.0), True))

    def _use(self):
        self.t = self.vp.position()
        self.accept()

    def done(self, r):
        self.vp.stop()
        super().done(r)


class QuickDialog(QDialog):
    """Quick questions (2026-12-23), a few minutes after footage is added: the first serve, the last serve, who is who,
    one under the other with pictures, prefilled with the quick look's guesses. One button takes it all. Nothing waits
    for it: Bweh cuts on with its guesses, and an answer that differs only makes the last part again."""
    PIC, WHO = 272, 860

    def __init__(self, win, mid):
        super().__init__(win)
        self.win, self.mid = win, mid
        self.i = i = win.app.quick_info(mid)
        self.start0, self.end0 = i["start"], i["end"]
        self.start, self.end, self.new_end, self.seq = i["start"], i["end"], False, 0
        self.people, self.people_t, self.edits, self.balls = [], None, [], []
        self.setWindowTitle(f"Quick questions – {i['title']}")
        scr = self.screen().availableGeometry() if self.screen() else None
        self.resize(940, min(960, scr.height() - 60) if scr else 900)
        lay = QVBoxLayout(self)
        sub = ("The cut waits for your answers." if i["waiting"] else
               "Bweh keeps cutting meanwhile: skip these and it uses its best guess." if i["cutting"] else
               "Changing the first serve cuts the match again from there (finished steps are reused).")
        h = QLabel(th(f"<span style='font-size:14pt'><b>{esc(i['title'])}</b></span><br>"
                      f"<span style='color:#5a6578'>{sub}</span>"))
        h.setWordWrap(True)
        lay.addWidget(h)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        self.bl = QVBoxLayout(body)
        self.bl.setContentsMargins(0, 0, 8, 0)
        self.rows = {}
        self._moment("start", "Is this the first serve of the match?", "The first serve")
        if i["end_on"]:
            self._moment("end", "Is this the last serve of the match?", "The last serve")
        self.who = QGroupBox("Who is who?")
        self.wl = QVBoxLayout(self.who)
        self.bl.addWidget(self.who)
        self.bl.addStretch(1)
        area.setWidget(body)
        lay.addWidget(area, 1)
        self.area = area
        self.msg = QLabel()
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        f = QHBoxLayout()
        f.addStretch(1)
        b = QPushButton("Not now")
        b.setToolTip("Nothing is saved. The questions stay on the match's card.")
        b.clicked.connect(self.reject)
        f.addWidget(b)
        self.ok = QPushButton("Looks right")
        self.ok.setMinimumWidth(130)
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.save)
        f.addWidget(self.ok)
        lay.addLayout(f)
        for k in self.rows:
            self._show(k)
        self._who()

    # ---- the first / last serve
    def _moment(self, key, q, what):
        g = QGroupBox(q)
        r = QHBoxLayout(g)
        pic = QLabel()
        pic.setFixedSize(self.PIC, self.PIC * 9 // 16)
        pic.setAlignment(Qt.AlignCenter)
        pic.setStyleSheet("background:#000; color:#888")
        r.addWidget(pic)
        v = QVBoxLayout()
        lab = QLabel()
        lab.setWordWrap(True)
        v.addWidget(lab)
        b = QPushButton("Watch it, or pick another moment…")
        b.clicked.connect(lambda: self._pick(key, what))
        v.addWidget(b, 0, Qt.AlignLeft)
        if key == "start":
            b2 = QPushButton("There's no warm-up")
            b2.setToolTip("The match is already on when the recording begins: keep everything from the start")
            b2.clicked.connect(lambda: self._set(key, 0.0))
            v.addWidget(b2, 0, Qt.AlignLeft)
        v.addStretch(1)
        r.addLayout(v, 1)
        self.bl.addWidget(g)
        self.rows[key] = (pic, lab, b)

    def _pick(self, key, what):
        app, title = self.win.app, f"Match {key} – {self.i['title']}"
        if self.i["cutting"] or not app.read_points(self.mid):          # no clips yet
            d = MomentDialog(self, self.i["video"], getattr(self, key), what, title)
        elif key == "start":
            d = StartDialog(self.win, self.mid, self, pick=True, t=self.start)
        else:
            d = MatchEndDialog(self, _EndInfo(app, self.mid, self.end))
        if d.exec() == QDialog.Accepted and d.t is not None:
            self._set(key, d.t)

    def _set(self, key, t):
        setattr(self, key, float(t))
        self.new_end = self.new_end or key == "end"
        self._show(key)
        if key == "start":
            self._who()

    def _show(self, key):
        pic, lab, b = self.rows[key]
        t = getattr(self, key)
        if t is None:
            pic.setText("no guess")
            if key == "end":
                lab.setText(th("<b>Bweh couldn't tell.</b> Nothing played after the match? Leave this as it is: every clip "
                               "is kept. Otherwise show it the last serve."))
                b.setText("Show the last serve…")
                return
            lab.setText(th("<b>Bweh couldn't tell.</b> A warm-up and a match look alike here (always so in singles): "
                           "please show it the moment."))
            b.setText("Show the moment…")
            return
        b.setText("Watch it, or pick another moment…")
        mine = t != getattr(self, key + "0") or self.i["answers"].get(key) is not None
        lab.setText(th(f"<span style='font-size:12pt'><b>{hms(t, True)}</b></span> "
                       f"<span style='color:#5a6578'>in the recording · {'your pick' if mine else 'Bweh’s guess'}</span>"
                       + ("<br>Everything before it (the warm-up) is left out." if key == "start" else
                          "<br>Anything after that point is left out. Nothing is deleted.")))
        import first_serve
        run_bg(first_serve.frame, self.mid, t, done=lambda im, t=t: self._pic(pic, im) if getattr(self, key) == t else None,
               fail=lambda m: None)

    def _pic(self, pic, im):
        try:
            if im is None:
                pic.setText("no picture")
                return
            h, w = im.shape[:2]
            q = QImage(im.data, w, h, w * 3, QImage.Format_RGB888).copy()
            pic.setPixmap(QPixmap.fromImage(q).scaled(pic.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except RuntimeError:                     # the window was closed meanwhile
            pass

    # ---- who is who
    def _clear_who(self):
        self.edits, self.balls = [], []
        while self.wl.count():
            w = self.wl.takeAt(0).widget()
            if w:
                w.deleteLater()

    def _who(self):
        """The players at the first serve, a name box at each one's place."""
        typed = self._typed()
        self._clear_who()
        self.seq += 1
        if any(str(v).strip() for v in self.i["names"].values()) or self.i["players"]:
            named = [str(v) for v in self.i["names"].values() if str(v).strip()]
            self.wl.addWidget(QLabel(th(("Named already: <b>" + esc(", ".join(named)) + "</b>.") if named else
                                        "The cut is done, so the Players window can show everyone.")))
            b = QPushButton("Players…")
            b.clicked.connect(self._players)
            self.wl.addWidget(b, 0, Qt.AlignLeft)
            self._fit()
            return
        if self.start is None or not self.i["look"]:
            self.wl.addWidget(QLabel("Show the first serve above, then name the players here." if self.i["look"] else
                                     "Bweh asks this after the cut, when it has followed the players."))
            self._fit()
            return
        self.wl.addWidget(QLabel("Looking for the players…"))

        def work(t=self.start, prev=self.i["answers"]):
            import first_serve
            import quick_look
            if prev.get("people") and prev.get("start") == t:
                p = {"t": prev["people_t"], "people": prev["people"]}
            else:
                p = quick_look.picture(self.mid, t)
            return (p, first_serve.frame(self.mid, p["t"])) if p else None

        def show(res, seq=self.seq):
            try:
                if seq == self.seq:
                    self._clear_who()
                    self._people(res, typed)
            except RuntimeError:
                pass
        run_bg(work, done=show, fail=lambda m: show(None))

    def _typed(self):
        return [e.text().strip() for e in self.edits]

    def done(self, r):
        """Not now keeps what was typed for the next time this window opens (until Bweh closes)."""
        drafts = self.win.__dict__.setdefault("_quick_drafts", {})
        if r == QDialog.Accepted:
            drafts.pop(self.mid, None)
        elif any(self._typed()):
            drafts[self.mid] = (self.start, self._typed(), [b.isChecked() for b in self.balls])
        super().done(r)

    def _people(self, res, typed=()):
        if not res or res[1] is None:
            self.wl.addWidget(QLabel("No clear picture of the players at that moment. Bweh asks again after the cut."))
            self._fit()
            return
        p, im = res
        d = getattr(self.win, "_quick_drafts", {}).get(self.mid)
        if d and not any(typed) and d[0] == self.start and len(d[1]) == len(p["people"]):
            typed, served = d[1], d[2]
        else:
            served = []
        # far end first, each end from left to right: the name boxes then never cross
        self.people = sorted((dict(x) for x in p["people"]), key=lambda x: (not x["far"], x["box"][0] + x["box"][2]))
        self.people_t = p["t"]
        n = QLabel(th("Name each player, and click the ball beside whoever is serving." if self.i["roster"] else
                      "Type a name or initials for each player, and click the ball beside whoever is serving."))
        n.setWordWrap(True)
        self.wl.addWidget(n)
        k = self.WHO / 1920.0
        y0 = int(max(0, min(x["box"][1] for x in self.people) - 200))
        import numpy as np
        im = np.ascontiguousarray(im[y0:])
        h, w = im.shape[:2]
        H = int(h * k)
        scene = QGraphicsScene(self)
        scene.addPixmap(QPixmap.fromImage(QImage(im.data, w, h, w * 3, QImage.Format_RGB888).copy())
                        .scaledToWidth(self.WHO, Qt.SmoothTransformation))
        scene.setSceneRect(0, 0, self.WHO, H)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        placed = []
        for j, x in enumerate(self.people):
            x1, y1, x2, y2 = (x["box"][0] * k, (x["box"][1] - y0) * k, x["box"][2] * k, (x["box"][3] - y0) * k)
            rc = QGraphicsRectItem(x1 - 2, y1 - 2, x2 - x1 + 4, y2 - y1 + 4)
            rc.setPen(QPen(QColor(TEAM_COL[1 if x["far"] else 0]), 2))
            scene.addItem(rc)
            row = QWidget()
            row.setAttribute(Qt.WA_TranslucentBackground)
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(2)
            cur = (typed[j] if j < len(typed) else "") or x.get("name") or ""
            if self.i["roster"]:
                e = NameBox(self.i["roster"], cur)
                e.setPlaceholderText("pick a name")
                e.setFixedWidth(140)
            else:
                e = QLineEdit(cur)
                e.setPlaceholderText("initials/name")
                e.setFixedWidth(120)
            rl.addWidget(e)
            self.edits.append(e)
            bt = QToolButton()
            bt.setIcon(ball_icon())
            bt.setIconSize(QSize(18, 18))
            bt.setCheckable(True)
            bt.setFixedSize(28, 28)
            bt.setStyleSheet("QToolButton{border:2px solid transparent; border-radius:13px; padding:2px;"
                             " background:rgba(255,255,255,150)}QToolButton:hover{border:2px solid #9aa3b2}"
                             "QToolButton:checked{border:3px solid #f0b400; background:#fff1b8}")
            bt.setToolTip("This player serves here")
            bt.setFocusPolicy(Qt.NoFocus)
            bt.setChecked(served[j] if any(served) else bool(x.get("server")))
            grp.addButton(bt)
            self.balls.append(bt)
            rl.addWidget(bt)
            row.setFixedWidth(e.width() + 2 + bt.width())       # its hint left out the ball: cut off at the edge
            px = scene.addWidget(row)
            pw, ph = row.width(), row.sizeHint().height()
            py = max(2, y1 - ph - 14) if x["far"] else min(H - ph - 2, y2 + 4)
            pxx = (x1 + x2) / 2 - pw / 2
            mates = [(y["box"][0] + y["box"][2]) / 2 * k for y in self.people if y["far"] == x["far"] and y is not x]
            for c in mates:                       # partners close together: one box to each side of the middle
                mid = ((x1 + x2) / 2 + c) / 2
                if abs((x1 + x2) / 2 - c) < pw + 8:
                    pxx = mid - pw - 4 if (x1 + x2) / 2 <= c else mid + 4
            pxx = max(2, min(self.WHO - pw - 2, pxx))
            if any(QRectF(pxx, py, pw, ph).intersects(r_) for r_ in placed):
                py = max(2, min(H - ph - 2, py - ph - 3 if x["far"] else py + ph + 3))
            placed.append(QRectF(pxx, py, pw, ph))
            px.setPos(pxx, py)
            px.setZValue(3)
            # whose box is it: a line from the name to the player
            ln = scene.addLine(pxx + pw / 2, py + (ph if x["far"] else 0), (x1 + x2) / 2, y1 if x["far"] else y2,
                               QPen(QColor(TEAM_COL[1 if x["far"] else 0]), 2))
            ln.setZValue(2)
        view = QGraphicsView(scene)
        view.setFixedSize(self.WHO + 4, H + 4)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.wl.addWidget(view)
        if len(self.people) < 4:
            m = QLabel(th("<span style='color:#5a6578'>Someone missing? Name the ones you see: Bweh asks about the rest "
                          "after the cut.</span>"))
            m.setWordWrap(True)
            self.wl.addWidget(m)
        QTimer.singleShot(50, self._fit)

    def _fit(self):
        """As tall as the questions need, up to what the screen has room for."""
        fit_window(self, self.area, shrink=True)

    def _players(self):
        self.reject()
        self.win.open_review(self.mid, players=True)

    # ---- save
    def answer(self):
        ppl = [dict(x, name=e.text().strip(), server=b.isChecked())
               for x, e, b in zip(self.people, self.edits, self.balls)]
        old = self.i["answers"]
        a = {"start": self.start, "end": self.end if self.i["end_on"] else None}
        if a["end"] is not None:                 # picked, or only Bweh's guess (quick.apply_end)
            a["end_picked"] = bool(self.new_end or self.i.get("has_end") or
                                   (old.get("end") is not None and old.get("end_picked", True)))
            if old.get("end_applied") and not self.new_end:
                a["end_applied"] = True
        if any(x["name"] for x in ppl):
            a.update(people=ppl, people_t=self.people_t)
        elif self.i["answers"].get("people") and self.start == self.i["answers"].get("start"):
            a.update({k: self.i["answers"][k] for k in ("people", "people_t")})
        return a

    def save(self):
        a = self.answer()
        if a["start"] is None:                   # "Looks right" to nothing would leave the warm-up in, marked done
            self.msg.setText(th("<span style='color:#b36b00'>Bweh couldn't find the first serve: show the moment, or "
                                "click There's no warm-up. (Not now leaves the question open.)</span>"))
            return
        if a["start"] is not None and a["end"] is not None and a["end"] <= a["start"]:
            self.msg.setText(th("<span style='color:#c4314b'>The last serve comes before the first one: please check "
                                "them.</span>"))
            return
        gone = sum(1 for s in self.i.get("clips") or [] if a["end"] is not None and s > a["end"] + 15.0)
        if self.new_end and gone > len(self.i["clips"]) / 3 and QMessageBox.question(
                self, APP_NAME, f"That leaves {gone} of {len(self.i['clips'])} clips out of the video, everything after "
                f"{hms(a['end'], True)}. Is that really the last serve of the match?") != QMessageBox.Yes:
            return
        app = self.win.app
        recut = app.quick_plan(self.mid, a["start"]) == "recut"
        if recut and self.win._review_open(self.mid):
            return
        if self.i["scored"] and recut and QMessageBox.question(
                self, APP_NAME, f"You have already scored {self.i['scored']} point(s). Changing the first serve cuts the "
                "match again, so the marks may no longer line up.\n\nCut it again?") != QMessageBox.Yes:
            return
        self.ok.setEnabled(False)
        log_event(f"quick questions: start {self.start0} -> {a['start']}, end {self.end0} -> {a['end']}, "
                  f"{sum(1 for x in a.get('people') or [] if x['name'])} names")

        def done(plan):
            plan, _, out = str(plan).partition(":")
            rw = self.win.reviews.get(self.mid)
            if rw is not None and self.new_end:      # open beside it: show the new end there too
                rw.scores = rw.m.scores()
                rw.draw()
            if out:
                self.win.status_msg(f"Thanks! {out} clip{'s' if out != '1' else ''} after the last serve "
                                    f"{'are' if out != '1' else 'is'} left out (Match setup → Change end… changes that).")
            else:
                self.win.status_msg({"recut": "Thanks! Cutting again from the first serve you picked.",
                                     "later": "Thanks! The cut uses your answers."}.get(plan, "Thanks! Saved."))
            self.win.lib.sig = None
            self.win.lib.refresh()
            self.accept()

        def fail(m):
            self.ok.setEnabled(True)
            self.msg.setText(th(f"<span style='color:#c4314b'>⚠ {esc(m)}</span>"))
        run_bg(app.quick_save, self.mid, a, self.new_end, done=done, fail=fail)


# ---------------------------------------------------------------- Match start check
class StartDialog(QDialog):
    """Match start as a window over the one it was opened from, like Match end. It was a tab of the main window: whoever
    came from Review and closed "it" with the X closed all of Bweh (the owner 2026-12-29)."""

    def __init__(self, win, mid, parent, pick=False, t=None):
        super().__init__(parent)
        self.chosen, self.t = None, None             # the start: (seconds,), (None,) = the app's guess. t: its serve
        self.pick = pick                             # from the Quick questions: only an answer, nothing is cut yet
        self.now = t                                 # the first serve as the questions show it now
        self.page = StartPage(win, mid, self)
        self.setWindowTitle(f"Match start – {self.page.d['title']}")
        fit_size(self, 1280, 860)
        lay = QVBoxLayout(self)
        lay.addWidget(self.page, 1)
        r = QHBoxLayout()
        r.addStretch(1)
        b = QPushButton("Cancel")
        b.setToolTip("Nothing changes")
        b.clicked.connect(self.reject)
        r.addWidget(b)
        lay.addLayout(r)
        no_enter(self)
        if self.page.vp:
            QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.page.vp.toggle)

    def done(self, r):
        self.page.close_page()
        super().done(r)


class StartPage(QWidget):
    def __init__(self, win, mid, dlg):
        super().__init__(dlg)
        self.win, self.mid, self.dlg = win, mid, dlg
        app = win.app
        d = app.start_check(mid)
        if dlg.pick and dlg.now:
            d["start"] = d["first_now"] = max(0.0, dlg.now - app.quick.LEAD)
        self.d = d
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel(th(f"<b style='font-size:14pt'>Match start: "
                                f"{esc(d['title'])}</b>")))
        top.addStretch(1)
        lay.addLayout(top)
        cands = d["candidates"]

        def near(t):
            return min(range(len(cands)), key=lambda i: abs(cands[i]["s"] - t)) if cands else -1
        gi = near(d["guess"]) if d.get("guess") and cands else -1
        fi = near(d["first_now"]) if d.get("first_now") is not None and cands else -1
        txt = ("The warm-up is often detected as points. Click a picture to watch that clip, then press <b>The match starts at the "
               "selected point</b> on the first real one (or double-click it). The clips before it are left out" +
               (" once you press <b>Looks right</b>." if dlg.pick else
                ", and the match is cut again from there (finished steps are reused)."))
        if gi >= 0:
            txt += " <span style='color:#b36b00'>Orange</span> = the app's own warm-up guess."
        if fi >= 0 and d.get("start"):
            txt += f" <span style='color:#1f8f5a'>Green</span> = the current start ({hms(d['start'], True)})."
        if d.get("start_unsure"):
            txt += ("<br><b>The app guessed this start</b> and carried on so you didn't have to wait. It wasn't sure, "
                    "so check the first point: if it's wrong, pick the right one here.")
        elif d.get("start_auto"):
            txt += ("<br><b>The app picked this start itself</b> (the end of the warm-up: four players at the "
                    "baselines, then a break, then the first doubles set-up). If it's wrong, pick the right point.")
        if d.get("scored") and not dlg.pick:         # the questions ask that themselves
            txt += (f"<br><span style='color:#c4314b'>⚠ You have already scored {d['scored']} point(s) of this match. "
                    "Changing the start changes the point list, so the marks may no longer line up.</span>")
        if not d.get("input"):
            txt += ("<br><span style='color:#c4314b'>⚠ The app cannot tell where this match came from, so it cannot "
                    "re-run it.</span>")
        n = QLabel(th(txt))
        n.setWordWrap(True)
        lay.addWidget(n)
        sp = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        proxy = app.WORK / mid / "raw_proxy.mp4"
        self.vp = None
        if d.get("proxy") and proxy.exists():
            self.vp = VideoPanel(self, time_fn=lambda s: "recording " + hms(s, True))
            self.vp.load(proxy)
            ll.addWidget(self.vp, 1)
        elif d.get("sheet"):
            im = QLabel()
            im.setPixmap(QPixmap(str(app.OUT / mid / "start_check.jpg")).scaledToWidth(640, Qt.SmoothTransformation))
            ll.addWidget(im, 1)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Or type the start time"))
        self.mst = QLineEdit()
        self.mst.setPlaceholderText("h:mm:ss")
        self.mst.setMaximumWidth(110)
        self.mst.returnPressed.connect(self.use_typed)
        r1.addWidget(self.mst)
        b = QPushButton("Use this time")
        b.clicked.connect(self.use_typed)
        r1.addWidget(b)
        if self.vp:
            b = QPushButton("← video position")
            b.clicked.connect(lambda: self.mst.setText(th(hms(self.vp.position(), True))))
            r1.addWidget(b)
        r1.addStretch(1)
        ll.addLayout(r1)
        r2 = QHBoxLayout()
        if d.get("start") and not dlg.pick:
            b = QPushButton(f"✂ Cut again from the current start ({hms(d['start'], True)})")
            b.setToolTip("The start is already right: cut the match again with the latest cutting rules. "
                         "The who-won guesses and camera checks are made again too.")
            b.clicked.connect(lambda: self.confirm(float(d["start"]), hms(d["start"], True)))
            r2.addWidget(b)
        b = QPushButton("Keep every point (no warm-up)")
        b.clicked.connect(lambda: self.confirm(0))
        r2.addWidget(b)
        if d.get("needs_start") and d.get("guess") and not dlg.pick:
            b = QPushButton(f"Use the app's guess ({hms(d['guess'], True)})")
            b.clicked.connect(lambda: self.confirm(None))
            r2.addWidget(b)
        r2.addStretch(1)
        ll.addLayout(r2)
        sp.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel(th(f"<span style='color:#5a6578'>{len(cands)} of {d['total']} detected points, "
                            f"in recording time</span>")))
        self.lst = QListWidget()
        ph = clip_pictures(self.lst)
        for i, c in enumerate(cands):
            tag = "  [guess]" if i == gi else "  [current]" if (i == fi and d.get("start")) else ""
            it = QListWidgetItem(ph, f"{hms(c['s'], True)}  #{i + 1} · {round(c['e'] - c['s'])} s{tag}")
            it.setData(Qt.UserRole, th(c["s"]))
            if i == gi:
                it.setBackground(QColor(th("#ffe2b0")))
            elif i == fi and d.get("start"):
                it.setBackground(QColor(th("#c8f0d8")))
            self.lst.addItem(it)
        self.lst.itemClicked.connect(lambda it: self.vp and self.vp.seek(it.data(Qt.UserRole), True))
        self.lst.itemDoubleClicked.connect(lambda it: self.pick(it))
        rl.addWidget(self.lst, 1)
        b = QPushButton("The match starts at the selected point")
        b.setStyleSheet(th("QPushButton{background:#fff1d6;border:1px solid #c47f00;font-weight:bold}"))
        b.clicked.connect(lambda: self.pick(self.lst.currentItem()) if self.lst.currentItem() else QMessageBox.information(
            self, APP_NAME, "Click the first real point in the list first."))
        rl.addWidget(b)
        sp.addWidget(right)
        sp.setSizes([620, 600])
        lay.addWidget(sp, 1)
        at = fi if fi >= 0 and d.get("start") else gi     # open on the current start, else on the guess
        if self.vp and cands:                     # show a frame of it right away
            t0 = cands[at if at >= 0 else 0]["s"] + 1.5
            self.vp.seek(t0, play=False)
            QTimer.singleShot(800, self, lambda: self.vp and self.vp.player.pause())       # self: not after it's closed
        load_pictures(self.lst, app, mid, [(i, c["s"]) for i, c in enumerate(cands)])
        if at >= 0:
            self.lst.setCurrentRow(at)
            QTimer.singleShot(0, self, lambda: self.lst.scrollToItem(self.lst.item(at), QAbstractItemView.PositionAtCenter))
        self.lst.setFocus()

    def pick(self, it):
        s = it.data(Qt.UserRole)
        self.confirm(max(0.0, s - 1.0), hms(s, True))

    def use_typed(self):
        try:
            p = [float(x) for x in self.mst.text().strip().split(":")]
            if len(p) > 3 or min(p) < 0 or any(x >= 60 for x in p[1:]):
                raise ValueError
            s = 0.0
            for x in p:
                s = s * 60 + x
        except ValueError:
            QMessageBox.information(self, APP_NAME, "Type a time like 0:23:30")
            return
        c = self.win.app.read_points(self.mid, "start_candidates.csv") or self.win.app.read_points(self.mid)
        if c and s >= c[-1]["e"]:
            QMessageBox.information(self, APP_NAME, f"That's after the last point Bweh found ({hms(c[-1]['s'], True)}).")
            return
        self.confirm(s, hms(s, True))

    def confirm(self, s, label=""):
        txt = ("Use the app's warm-up guess and make the points video?" if s is None else
               "Keep every detected point and make the points video?" if s == 0 else
               f"Match starts at {label}: drop everything before it and make the points video?")
        if self.dlg.pick:
            import quick
            self.dlg.t = s + quick.LEAD if s else 0.0
            self.dlg.accept()
            return
        rw = self.win.reviews.get(self.mid)
        if rw is not None and rw.isVisible():
            txt += "\n\nThe match is cut again, so its Review window closes."
        if QMessageBox.question(self, APP_NAME, txt) != QMessageBox.Yes:
            return
        self.dlg.chosen = (s,)
        self.dlg.accept()

    def close_page(self):
        if self.vp:
            self.vp.stop()


# ---------------------------------------------------------------- Match end check
class _EndInfo:
    """What Match end needs of a match, read from its files: the Quick questions only want an answer, no open match."""

    def __init__(self, app, mid, serve):
        self.mid, self.m = mid, self
        self.points = [(p["s"], p["e"]) for p in app.read_points(mid)]
        self.data = app.read_json(app.OUT / mid / "score.json", {}) or {}
        self.raw_file = app.WORK / mid / f"match_{mid}.mp4"
        k = max((i for i, p in enumerate(self.points) if serve is not None and p[0] <= serve + 3.0), default=None)
        if k is not None:                            # the end as the questions show it now
            self.data = dict(self.data, match_end={"t": self.points[k][1] + 0.5})

    def match_end_guess(self):
        import match_end
        return match_end.guess(self.points)


class MatchEndDialog(QDialog):
    """Match end (the owner 2026-12-22): people sometimes keep hitting after the match. A few seconds of a clip can't
    show where a match ended, so this shows the raw footage with the last stretch of the timeline (clips as blocks,
    the guessed extras darker) and the last clips with the breaks between them. Picking the last real point marks
    every clip after it "not a point" (left out of the video, still in the list; match_end.py, Match.set_match_end)."""

    SHOW = 16           # last clips listed

    def __init__(self, parent, info=None):
        """parent: the review window, or with info (_EndInfo) the Quick questions: then only self.t is set."""
        super().__init__(parent)
        rw = info or parent
        self.rw, self.info, self.t, m = rw, info, None, rw.m
        import app as appmod
        self.setWindowTitle(f"Match end – {appmod.match_title(m.mid)}")
        fit_size(self, 1180, 820)
        pts = [(p[0], p[1]) for p in m.points]
        self.pts = pts
        g = m.match_end_guess()
        cur = (m.data.get("match_end") or {}).get("t")
        import match_end as me
        if cur is not None:
            k = (me.after(pts, cur) or [len(pts)])[0]
        elif g:
            k = g[1]
        else:
            k = len(pts)
        self.k = k                                  # first clip after the end (len = nothing after)
        lay = QVBoxLayout(self)
        txt = ("Sometimes people keep hitting after the match. Watch around the end, then pick the <b>last real point</b>: "
               "the clips after it are marked <i>not a point</i> and left out of the video. Nothing is deleted: they stay "
               "in the list, and <b>Keep every clip</b> puts them back.")
        if g and cur is None:
            txt += (f"<br><span style='color:#b36b00'>The app's guess: the match ended after point {g[1]} "
                    f"(then a {round((pts[g[1]][0] - pts[g[1] - 1][1]) / 60)}-minute break and {len(pts) - g[1]} more "
                    "clip(s)).</span>")
        elif cur is not None:
            txt += f"<br>Current end: after point {k} ({hms(cur, True)})."
        n = QLabel(th(txt))
        n.setWordWrap(True)
        lay.addWidget(n)
        sp = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.vp = VideoPanel(self, time_fn=lambda s: "recording " + hms(s, True))
        small = appmod.WORK / m.mid / "raw_proxy.mp4"
        if rw.raw_file.exists() or small.exists():
            self.vp.load(rw.raw_file if rw.raw_file.exists() else small)
        else:
            nv = QLabel("The full recording isn't there any more, so there is no picture. Pick the last point by its time.")
            nv.setWordWrap(True)
            ll.addWidget(nv)
        ll.addWidget(self.vp, 1)
        self.tline = RawTimeline(self)
        dur = max(pts[-1][1] + 120.0, 1.0) if pts else 1.0
        self.tline.set_data(pts, set(), set(range(k, len(pts))), -1, dur)
        lo = pts[max(0, min(k, len(pts)) - 8)][0] - 60 if pts else 0.0
        hi = pts[-1][1] + 60 if pts else dur
        self.tline.view, self.tline.zoomed = (max(0.0, lo), hi), True
        self.tline.setToolTip("The last stretch of the match: clips are blocks, the ones after the end are darker. "
                              "Click to watch that moment; drag across the top strip to zoom.")
        self.tline.seekRequested.connect(lambda t: self.vp.seek(t, True))
        self.vp.positionChanged.connect(self.tline.set_pos)
        ll.addWidget(self.tline)
        sp.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel(th("<span style='color:#5a6578'>The last clips, in recording time (click to watch)</span>")))
        self.lst = QListWidget()
        ph, pics = clip_pictures(self.lst, w=144, rows=True), []
        self.lst.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        first = max(0, min(k, len(pts)) - self.SHOW)     # around the end, however many clips come after it
        for i in range(first, len(pts)):
            if i > first:
                gap = pts[i][0] - pts[i - 1][1]
                if gap >= 120:
                    it = QListWidgetItem(f"      — {round(gap / 60)}-minute break —")
                    it.setFlags(Qt.NoItemFlags)
                    self.lst.addItem(it)
            w = m.data.get("winners", {}).get(str(i))
            tag = "  (not a point)" if w == "x" else ""
            it = QListWidgetItem(ph, f"Point {i + 1} · {hms(pts[i][0], True)} · {round(pts[i][1] - pts[i][0])} s{tag}")
            it.setData(Qt.UserRole, i)
            pics.append((self.lst.count(), pts[i][0]))
            if i >= k:
                it.setForeground(QColor(th("#8a8f98")))
            self.lst.addItem(it)
            if i == k - 1:
                self.lst.setCurrentItem(it)
                QTimer.singleShot(0, lambda it=it: self.lst.scrollToItem(it, QAbstractItemView.PositionAtCenter))
        self.lst.itemClicked.connect(self._watch)
        load_pictures(self.lst, appmod, m.mid, pics)
        rl.addWidget(self.lst, 1)
        sp.addWidget(right)
        sp.setSizes([760, 380])
        lay.addWidget(sp, 1)
        bl = QHBoxLayout()
        b = QPushButton("The match ends after the selected point")
        b.setStyleSheet(th("QPushButton{background:#fff1d6;border:1px solid #c47f00;font-weight:bold}"))
        b.clicked.connect(self._use_selected)
        bl.addWidget(b)
        b = QPushButton("Keep every clip")
        b.setToolTip("Nothing came after the match: put back any clips the match end left out.")
        b.clicked.connect(self._keep_all)
        bl.addWidget(b)
        bl.addStretch(1)
        b = QPushButton("Cancel")
        b.clicked.connect(self.reject)
        bl.addWidget(b)
        lay.addLayout(bl)
        if pts:                                     # start a minute before the last real point
            QTimer.singleShot(0, lambda: self.vp.seek(max(0.0, pts[max(0, k - 1)][0] - 60.0), play=False))

    def _watch(self, it):
        i = it.data(Qt.UserRole)
        if i is not None:
            self.vp.seek(max(0.0, self.pts[i][0] - 3.0), True)

    def _use_selected(self):
        it = self.lst.currentItem()
        i = it.data(Qt.UserRole) if it else None
        if i is None:
            QMessageBox.information(self, APP_NAME, "Click the last real point in the list first.")
            return
        if self.info is not None:                    # the questions check and save it
            import quick
            self.t = self.pts[i][0] + quick.LEAD
            self.accept()
            return
        t, gone = (self.pts[i][1] + 0.5 if i < len(self.pts) - 1 else None), len(self.pts) - 1 - i
        if gone > len(self.pts) / 3 and QMessageBox.question(
                self, APP_NAME, f"That leaves {gone} of {len(self.pts)} clips out of the video. Is point {i + 1} really the "
                                "last point of the match?") != QMessageBox.Yes:
            return
        n = len(self.rw.m.scored_after(t)) if t is not None else 0
        scored = False
        if n:
            q = QMessageBox(self)
            q.setWindowTitle(APP_NAME)
            q.setText(f"You already scored {n} point{'s' if n != 1 else ''} after that. Leave {'them' if n != 1 else 'it'} out "
                      "of the score and the video too?")
            q.setInformativeText("Keep every clip brings them back with your marks.")
            a = q.addButton("Leave out", QMessageBox.AcceptRole)
            b = q.addButton("Keep those", QMessageBox.ActionRole)
            q.addButton("Cancel", QMessageBox.RejectRole)
            q.exec()
            if q.clickedButton() is not a and q.clickedButton() is not b:
                return
            scored = q.clickedButton() is a
        self._apply(t, scored)

    def _keep_all(self):
        if self.info is not None:
            import quick
            self.t = self.pts[-1][0] + quick.LEAD if self.pts else None
            self.accept()
            return
        self._apply(None)

    def _apply(self, t, scored=False):
        log_event(f"match end: {t}")
        n = self.rw.m.set_match_end(t, scored=scored)
        self.vp.stop()
        self.rw.scores = self.rw.m.scores()
        self.rw.draw()
        self.rw.status.setText(th(f"Match end set: {len(n)} clip{'s' if len(n) != 1 else ''} after it left out of the score and the video." if t is not None
                                  else "Every clip kept."))
        self.accept()

    def reject(self):
        self.vp.stop()
        super().reject()


# ---------------------------------------------------------------- Players dialog
class NameBox(QComboBox):
    """A player's name box in the Players window: pick one of the names typed when the match was added, or type
    another. Same calls as the plain text box it replaces (text, setText, textChanged, setPlaceholderText)."""
    textChanged = Signal(str)

    def __init__(self, names, cur=""):
        super().__init__()
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        self.addItems([""] + list(names))
        self.setEditText(cur)
        self.editTextChanged.connect(self.textChanged.emit)

    def text(self):
        return self.currentText()

    def setText(self, t):
        self.setEditText(t)

    def setPlaceholderText(self, t):
        self.lineEdit().setPlaceholderText(t)


class PlayersDialog(QDialog):
    """Name the players. With player identities for the match (work/<id>/player_ids.json) it shows the first serve and
    puts each name box at that player's feet (the user 2026-11-29), so near / far, Team 1 / Team 2 and who serves come
    from the picture: Team 1 = the near end at the first point, and the ball button marks the server. Without them it
    falls back to two lists of pictures with a Swap button."""
    PIC_W = 1120

    def __init__(self, rw):
        super().__init__(rw)
        self.rw = rw
        m = rw.m
        self.setWindowTitle(f"Players – {rw.titleed.text().strip() if hasattr(rw, 'titleed') else ''} ".strip(" –")
                            or f"Players – match {m.mid}")
        fit_size(self, 1180, 900)
        P = m.players
        self.order = list(m.data.get("team_order") or [0, 1])
        self.names = dict(m.data.get("player_names") or {})
        self.server = None
        self.pt_k = 0                                     # which point's serve is shown
        self.at = None
        # line-ups (the user 2026-12-06): one picture per line-up; names from the Who played rows
        self.lu, self.order0, self.servers = 0, None, {}
        self.vl = m.video_lineups() if (P.get("runs") or []) else [{"point": 0, "teams": None, "new": False}]
        self.nm_pair, self.nm_i = None, 0
        try:
            best, alt = m.names_from_lineups()
        except Exception as ex:  # noqa: BLE001
            best = alt = None
            log_event(f"names from line-ups failed: {ex}")
        self.by_score = False
        if best and alt:
            try:                                          # the typed scores can settle which way round
                k = m.names_by_score([best, alt])
            except Exception as ex:  # noqa: BLE001
                k = None
                log_event(f"names by score failed: {ex}")
            if k == 1:
                best, alt = alt, best
            self.by_score = k is not None
        if best and not any(str(v).strip() for v in self.names.values()):
            self.names.update(best)
            self.nm_pair = [best, alt] if alt else None
        try:
            import first_serve
            self.at = first_serve.at_start(m.mid)
        except Exception as ex:  # noqa: BLE001
            log_event(f"first serve players failed: {ex}")
        # the names given in the Quick questions, found again on the followed players
        self.quick_ok, qserver = False, None
        if not any(str(v).strip() for v in (m.data.get("player_names") or {}).values()):
            qn, qserver, all_ = rw.win.app.quick.names_for(m.mid)
            if qn:
                self.names.update({str(k): v for k, v in qn.items()})
                self.nm_pair, self.by_score = None, False
                self.quick_ok = bool(all_ and self.at)
            else:                       # not everybody was found again: keep to the ones that were, fill in the rest
                qn, qserver, _ = rw.win.app.quick.names_for(m.mid, sure_only=True)
                if qn:
                    b2, a2 = m.names_from_lineups(known=qn)
                    self.names.update(b2 or {k: "" for k in best or {}})
                    self.names.update({str(k): v for k, v in qn.items()})
                    self.nm_pair, self.by_score = ([b2, a2] if b2 and a2 else None), False
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel(th(f"Detected: <b>{esc(P.get('format'))}</b> (confidence "
                             f"{float(P.get('format_confidence') or 0):.2f}).  Format:")))
        self.fmt = QComboBox()
        self.fmt.addItems(["doubles", "singles"])
        self.fmt.setCurrentText(m.data.get("format") or P.get("format") or "doubles")
        top.addWidget(self.fmt)
        top.addStretch(1)
        lay.addLayout(top)
        self.flags = QLabel()
        self.flags.setWordWrap(True)
        self.flags.setStyleSheet(th("color:#c4314b"))
        lay.addWidget(self.flags)
        self.lu_btns = []
        if len(self.vl) > 1:
            lr = QHBoxLayout()
            lr.addWidget(QLabel(th("<b>Line-ups:</b>")))
            g = QButtonGroup(self)
            g.setExclusive(True)
            for j, v in enumerate(self.vl):
                t = ("1 · from the start" if j == 0 else
                     f"{j + 1} · from {hms(m.points[v['point']][0], True)} · {'new people' if v['new'] else 'new partners'}")
                b = QPushButton(t)
                b.setCheckable(True)
                b.setChecked(j == 0)
                b.setToolTip("Show this line-up's first serve: check the names and who serves")
                b.clicked.connect(lambda _=0, j=j: self.show_lineup(j))
                g.addButton(b)
                self.lu_btns.append(b)
                lr.addWidget(b)
            lr.addStretch(1)
            lay.addLayout(lr)
        self.area = QScrollArea()
        self.area.setFocusPolicy(Qt.NoFocus)
        self.area.setWidgetResizable(True)
        lay.addWidget(self.area, 1)
        foot = QHBoxLayout()
        # the serve as video, a few seconds on a loop (the user 2026-12-06: who serves is hard to tell from a still,
        # flipping between line-ups without the video around it)
        self.clip, self.clip_t, self.clip_item = None, None, None
        self.play_btn = QPushButton("❚❚ Still picture")
        self.play_btn.setCheckable(True)
        self.play_btn.setToolTip("The picture plays a few seconds around the serve, on a loop (no sound). "
                                 "Click to stop on the serve itself")
        self.play_btn.toggled.connect(self._toggle_clip)
        self.play_btn.setVisible(False)
        foot.addWidget(self.play_btn)
        self.loop_timer = QTimer(self)
        self.loop_timer.setInterval(100)
        self.loop_timer.timeout.connect(self._loop)
        if self.at:
            b = QPushButton("Show the next point")
            b.setToolTip("Someone hidden or blurry? Look at the serve of the next point instead")
            b.clicked.connect(self.next_point)
            foot.addWidget(b)
        b = QPushButton("Swap Team 1 / Team 2")
        b.setToolTip("Team 1 = the team at the near end (closest to the camera) on the first point. Only if the "
                     "pictures put a pair in the wrong team")
        b.clicked.connect(self.swap)
        # the user 2026-12-06: with the first-serve picture the ends come from the picture itself, so swapping means
        # nothing there (and puzzled a new user); only the picture lists (no first serve found) offer it
        b.setVisible(not self.at)
        foot.addWidget(b)
        if self.nm_pair:
            b = QPushButton("Names the other way around")
            b.setToolTip("The names come from Who played (Match setup). The video can't tell who is who by name: if "
                         "they're on the wrong people, this swaps them all")
            b.clicked.connect(self.flip_names)
            foot.addWidget(b)
        # guided: one line-up after the other (the user 2026-12-06: picking the ball "is tough when flipping between
        # partnerings"); Save stays available on every step
        self.next_btn = QPushButton("Next line-up →")
        self.next_btn.setToolTip("Check the names and who serves on the next line-up's first serve")
        self.next_btn.clicked.connect(lambda: self.show_lineup(min(self.lu + 1, len(self.vl) - 1)))
        self.next_btn.setVisible(len(self.vl) > 1)
        foot.addWidget(self.next_btn)
        b = QPushButton("Who played…")
        b.setToolTip("Change the line-ups or the scores you remember (Match setup). Names typed here are kept")
        b.clicked.connect(self.to_who_played)
        foot.addWidget(b)
        b = QPushButton("Save && use these names")
        b.setDefault(True)
        b.clicked.connect(self.save)
        foot.addWidget(b)
        b = QPushButton("Close")
        b.clicked.connect(self.reject)
        foot.addWidget(b)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(th("color:#5a6578"))
        foot.addWidget(self.hint, 1)
        lay.addLayout(foot)
        if self.at:
            self._order_from_picture()
            self.server = qserver if qserver is not None else self.at.get("server")
        self.build()
        self._names0 = self._typed()

    def _typed(self):
        return {k: str(v).strip() for k, v in {**self.names, **self.current_names()}.items() if str(v).strip()}

    def reject(self):
        """Esc, X or Close with names typed and not saved: ask, don't drop them (2026-12-29)."""
        if getattr(self, "_names0", None) is not None and self._typed() != self._names0 and QMessageBox.question(
                self, APP_NAME, "Save the names you typed?", QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
            self.save()
            return
        super().reject()

    def to_who_played(self):
        """Save what is typed here, then Match setup at its Who played rows (the user 2026-12-06: the Players window
        needs a way to the line-ups)."""
        rw = self.rw
        self.save()
        rw.open_setup(focus=rw.lued)

    def _saved_server(self, j):
        """The player already saved as serving first on line-up j's scoreboard (by name), or None."""
        m = self.rw.m
        v = self.vl[j]
        segs = m.segments()
        k = m.seg_for_change(v["point"])
        fs = (m.data.get("first_servers") or {}).get(str(k)) if k is not None else None
        if not fs or not v.get("teams"):
            return None
        label = segs[k].get("first_server")
        nm = fs.get(str(label)) if label is not None else None
        for pid in ([p_ for t in v["teams"] for p_ in t] if nm else []):
            if self.names.get(str(pid)) == nm:
                return pid
        return None

    def _toggle_clip(self, still):
        self.play_btn.setText("▶ Play the serve" if still else "❚❚ Still picture")
        if not self.clip:
            return
        if still:
            self.clip.pause()
            self.loop_timer.stop()
            if self.clip_item is not None:
                self.clip_item.setVisible(False)
        else:
            if self.clip_item is not None:
                self.clip_item.setVisible(True)
            self.clip.setPosition(int(max(0.0, self.clip_t - 2.0) * 1000))
            self.clip.play()
            self.loop_timer.start()

    def _loop(self):
        # re-checked every tick: a seek asked for before the video has loaded is ignored, and the clip
        # would then play from the start of the recording (people walking on) instead of the serve
        pos = self.clip.position() if self.clip else 0
        if self.clip and not ((self.clip_t - 2.5) * 1000 <= pos <= (self.clip_t + 2.0) * 1000):
            self.clip.setPosition(int(max(0.0, self.clip_t - 2.0) * 1000))

    def done(self, r):
        if self.clip:
            self.loop_timer.stop()
            self.clip.stop()
            self.clip.setSource(QUrl())      # stop() keeps the file open: Free up space and Delete then failed (2026-12-29)
            self.clip = None
        super().done(r)

    def who(self, p):
        return self.names.get(str(p)) or f"player {p}"

    def _teams(self):
        """The teams of the line-up shown: the first one's (Team 1 / 2 by team_order), a later one's as [near, far]
        at its first point (Team 1 = near, as its scoreboard)."""
        if self.lu and self.vl[self.lu].get("teams"):
            return self.vl[self.lu]["teams"]
        return self.rw.m.players.get("teams") or [[], []]

    def _at_first(self):
        return self.pt_k == self.vl[self.lu]["point"]

    def _earlier_people(self):
        """People of the line-up shown who were also on court in an earlier line-up (a later line-up only)."""
        if not self.lu:
            return set()
        k = self.vl[self.lu]["point"]
        t = self.rw.m.points[k][0] if k < len(self.rw.m.points) else 0
        lus = (self.rw.m.players or {}).get("lineups") or []
        return {int(p) for L in lus if float(L.get("from_s", 0)) < t - 1 for p in L.get("players") or []}

    def split_person(self, pid):
        """"Different person here" (the user 2026-12-14, hazy recording: the video joined a player
        in line-up 1 and the man who took his place in line-up 2 into one person, so naming one renamed the other)."""
        import person_split
        m = self.rw.m
        k = self.vl[self.lu]["point"]
        t = m.points[k][0] if k < len(m.points) else 0
        lus = (m.players or {}).get("lineups") or []
        later = [L for L in lus if float(L.get("from_s", 0)) >= t - 60] or lus[-1:]
        L = min(later, key=lambda L: abs(float(L.get("from_s", 0)) - t))
        old = self.who(pid)
        if QMessageBox.question(self, APP_NAME, f"Is this someone other than {old}?\n\nFrom line-up {self.lu + 1} on, "
                                "this player gets a name of their own; the earlier line-ups keep "
                                f"{old}.") != QMessageBox.Yes:
            return
        self.names.update(self.current_names())
        try:
            new = person_split.split(m.mid, pid, int(L["from_point"]))
        except Exception as ex:  # noqa: BLE001
            log_event(f"person split failed: {ex}")
            new = None
        if new is None:
            self.hint.setText("Couldn't split this player here.")
            return
        log_event(f"players: person {pid} split, new person {new} from point {L['from_point']}")
        m.load_players()
        self.vl = m.video_lineups() if (m.players.get("runs") or []) else self.vl
        self.names.pop(str(new), None)
        self.show_lineup(min(self.lu, len(self.vl) - 1))
        if str(new) in self.edits:
            self.edits[str(new)].setFocus()
            self.hint.setText(th("<b>Type the name of the new player.</b> The earlier line-ups keep "
                                 f"{esc(old)}."))

    def flip_names(self):
        self.nm_i = 1 - self.nm_i
        self.names.update(self.current_names())
        self.names.update(self.nm_pair[self.nm_i])
        self.build()

    def show_lineup(self, j):
        import first_serve
        self.names.update(self.current_names())
        if self.lu == 0:
            self.order0 = list(self.order)
        self.servers[self.lu] = self.server
        k = self.vl[j]["point"]
        pts = self.rw.m.points
        try:
            r = first_serve.at_start(self.rw.m.mid, pts[k], k) if k < len(pts) else None
        except Exception as ex:  # noqa: BLE001
            r = None
            log_event(f"first serve players failed: {ex}")
        self.lu, self.pt_k, self.at = j, k, r
        self.order = list(self.order0 or self.order) if j == 0 else [0, 1]
        sv = self._saved_server(j) if j else None
        # what was clicked here before, else what was saved, else the app's guess from the picture (gold ring)
        self.server = self.servers.get(j, sv if sv is not None else (r or {}).get("server"))
        for q, b in enumerate(self.lu_btns):
            b.setChecked(q == j)
        self.next_btn.setVisible(j < len(self.vl) - 1)
        self.build()

    def _team_of(self, pid):
        for t, tm in enumerate(self._teams()):
            if pid in tm:
                return t
        return None

    def _order_from_picture(self):
        """Team 1 = the team at the near end in the picture."""
        near = [p for p in self.at.get("near") or []]
        teams = [self._team_of(int(p)) for p in near]
        teams = [t for t in teams if t is not None]
        if teams:
            t1 = max(set(teams), key=teams.count)
            self.order = [t1, 1 - t1]

    def next_point(self):
        import first_serve
        self.names.update(self.current_names())
        pts = self.rw.m.points
        for k in range(self.pt_k + 1, min(len(pts), self.pt_k + 12)):
            r = first_serve.at_start(self.rw.m.mid, pts[k], k)
            if r:
                self.pt_k, self.at = k, r
                self.server = None                        # the first server is only known on the first point
                if self.lu == 0:
                    self._order_from_picture()
                self.build()
                return
        self.hint.setText("No clear picture of the players in the next points.")

    def _flags(self):
        fl = []
        for f in self.rw.m.players.get("flags") or []:
            note = f.get('note', '')
            if f.get("kind") == "new_lineup" and not f.get("new"):   # same 4 people (older players.json said "0 new")
                note = "the partners change here (same players, new pairs)"
            t = f"⚠ From {hms(f.get('from_s', 0), True)} in the recording: {note.rstrip('.')}."
            if f.get("teams"):
                t += " Now " + " vs ".join(" + ".join(self.who(p) for p in tm) for tm in f["teams"]) + "."
            fl.append(esc(t))
        self.flags.setText(th("<br>".join(fl)))
        self.flags.setVisible(bool(fl))

    def _roster(self):
        """The names typed when the match was added (New match), offered to pick from."""
        try:
            aj = json.loads((self.rw.m.out / "app_job.json").read_text(encoding="utf-8"))
            return [str(x) for x in aj.get("roster") or [] if str(x).strip()]
        except (OSError, ValueError, AttributeError):
            return []

    def _edit(self, pid):
        roster = self._roster()
        if roster:
            e = NameBox(roster, self.names.get(str(pid), ""))
            e.setToolTip("Pick who this is (the names typed when the match was added), or type another")
            e.setFixedWidth(150)
        else:
            e = QLineEdit(self.names.get(str(pid), ""))
            e.setToolTip("Initials (e.g. AB) keep players anonymous in a posted video; a first name works too")
            e.setFixedWidth(130)
        e.setPlaceholderText("initials/name" if not roster else "pick a name")
        e.textChanged.connect(self.preview)
        self.edits[str(pid)] = e
        return e

    def build(self):
        self._flags()
        self.edits, self.tn, self.balls = {}, [], {}
        if self.at:
            self._build_picture()
        else:
            self._build_lists()
        self.preview()

    # ---- the first serve, names at the players' feet
    def _build_picture(self):
        import first_serve
        m, P = self.rw.m, self.rw.m.players
        w = QWidget()
        v = QVBoxLayout(w)
        img = first_serve.frame(m.mid, self.at["t"])
        k = self.PIC_W / 1920.0
        scene = QGraphicsScene(self)
        boxes = {int(p): b for p, b in self.at["players"].items()}
        # crop the sky: from a little above the highest player down to the bottom of the picture
        import numpy as np
        y0 = int(max(0, min([b[1] for b in boxes.values()] or [0]) - 260))
        boxes = {p: [b[0], b[1] - y0, b[2], b[3] - y0] for p, b in boxes.items()}
        if img is not None:
            img = np.ascontiguousarray(img[y0:])
            h, wd = img.shape[:2]
            q = QImage(img.data, wd, h, wd * 3, QImage.Format_RGB888).copy()
            scene.addPixmap(QPixmap.fromImage(q).scaledToWidth(self.PIC_W, Qt.SmoothTransformation))
            src = first_serve.ROOT / "work" / m.mid / f"match_{m.mid}.mp4"
            if src.exists():
                if self.clip is None:
                    self.clip = QMediaPlayer(self)            # no audio output: silent
                    self.clip.setSource(QUrl.fromLocalFile(str(src)))
                self.clip_item = QGraphicsVideoItem()
                self.clip_item.setSize(QSizeF(self.PIC_W, 1080 * k))
                self.clip_item.setPos(0, -y0 * k)
                scene.addItem(self.clip_item)
                self.clip.setVideoOutput(self.clip_item)
                self.clip_t = float(self.at["t"])
                QTimer.singleShot(0, lambda: self._toggle_clip(self.play_btn.isChecked()))
        self.play_btn.setVisible(self.clip is not None)
        H = int((1080 - y0) * k)
        scene.setSceneRect(0, 0, self.PIC_W, H)
        # which end is which team, on the picture (Team 1 = the near end on the first point)
        far_top = min([b[1] for b in boxes.values()] or [0]) * k
        for txt, col, y in (("Team 1 · near end", TEAM_COL[0], H - 34),
                            ("Team 2 · far end", TEAM_COL[1], max(4, far_top - 34))):
            ti = QGraphicsTextItem()
            ti.setHtml(f"<span style='color:#ffffff; font-size:12pt; font-weight:bold'>{txt}</span>")
            br = ti.boundingRect()
            bg = QGraphicsRectItem(0, 0, br.width() + 8, br.height())
            bg.setBrush(QColor(col)); bg.setPen(QPen(Qt.NoPen)); bg.setOpacity(0.85)
            bg.setPos(10, y); ti.setPos(14, y)
            scene.addItem(bg); scene.addItem(ti)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        tab = []
        all_ids = [pid for t in self.order for pid in self._teams()[t]]
        missing, placed = [], []
        for pid in all_ids:
            b = boxes.get(pid)
            if b is None:
                missing.append(pid)
                continue
            x1, y1, x2, y2 = [c * k for c in b]
            r = QGraphicsRectItem(x1 - 2, y1 - 2, x2 - x1 + 4, y2 - y1 + 4)
            r.setPen(QPen(QColor(th(TEAM_COL[self.order.index(self._team_of(pid))])), 2))
            scene.addItem(r)
            row = QWidget()
            row.setAttribute(Qt.WA_TranslucentBackground)
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(2)
            e = self._edit(pid)
            rl.addWidget(e)
            bt = QToolButton()
            bt.setIcon(ball_icon())                      # a tennis ball = who serves (not the app's logo)
            bt.setIconSize(QSize(18, 18))
            bt.setCheckable(True)
            # the chosen server must show (the user 2026-12-06: a click changed nothing visible)
            bt.setStyleSheet("QToolButton{border:2px solid transparent; border-radius:13px; padding:2px;"
                             " background:transparent}"
                             "QToolButton:hover{border:2px solid #9aa3b2}"
                             "QToolButton:checked{border:3px solid #f0b400; background:#fff1b8}")
            bt.setCursor(Qt.PointingHandCursor)
            bt.setToolTip("Click the ball beside the player who serves this first point")
            bt.setFocusPolicy(Qt.NoFocus)
            bt.setChecked(pid == self.server)
            bt.toggled.connect(lambda on, pid=pid: on and self._set_server(pid))
            grp.addButton(bt)
            self.balls[pid] = bt
            bt.setVisible(self._at_first())
            rl.addWidget(bt)
            px = scene.addWidget(row)
            pw = row.sizeHint().width()
            far = pid in [int(x) for x in self.at.get("far") or []]
            # far end: the box above the head (in the background, clear of the net); near end: at the feet
            py = max(2, y1 - row.sizeHint().height() - 4) if far else min(H - 30, y2 + 4)
            ph = row.sizeHint().height()
            pxx = max(2, min(self.PIC_W - pw - 2, (x1 + x2) / 2 - pw / 2))
            for _ in range(6):                           # two players side by side: stack their boxes
                if not any(QRectF(pxx, py, pw, ph).intersects(r_) for r_ in placed):
                    break
                py = py - ph - 3 if far else py + ph + 3
            py = max(2, min(H - ph - 2, py))
            placed.append(QRectF(pxx, py, pw, ph))
            px.setPos(pxx, py)
            px.setZValue(3)
            tab.append(e)
        view = QGraphicsView(scene)
        view.setFixedSize(self.PIC_W + 4, H + 4)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        v.addWidget(view, 0, Qt.AlignHCenter)
        if missing:
            mr = QHBoxLayout()
            mr.addWidget(QLabel("The app didn't find in this picture:"))
            for pid in missing:
                mr.addWidget(QLabel(th(f"<span style='color:{TEAM_COL[self.order.index(self._team_of(pid))]}'>"
                                    f"Team {self.order.index(self._team_of(pid)) + 1}</span>")))
                e = self._edit(pid)
                mr.addWidget(e)
                tab.append(e)
            mr.addStretch(1)
            v.addLayout(mr)
        # close-ups (the old picture strips), named live
        cl = QHBoxLayout()
        for pid in all_ids:
            pl = next((x for x in P["players"] if x["id"] == pid), None)
            if not pl:
                continue
            gb = QGroupBox()
            gl = QVBoxLayout(gb)
            title = QLabel()
            self.tn.append((title, pid))
            gl.addWidget(title)
            il = QHBoxLayout()
            for u in (pl.get("crops") or [])[:2]:
                f = m.out / u
                if not f.exists():
                    continue
                lb = QLabel()
                pm = QPixmap(str(f))
                lb.setPixmap(pm.scaledToHeight(110, Qt.SmoothTransformation))
                lb.setCursor(Qt.PointingHandCursor)
                lb.mousePressEvent = lambda ev, pm=pm, pid=pid: self.big(pm, pid)
                il.addWidget(lb)
            gl.addLayout(il)
            if pid in self._earlier_people():
                sb = QPushButton("Different person here")
                sb.setToolTip("The app thinks this is someone who also played in an earlier line-up. If it is "
                              "someone else, click to give them their own name from this line-up on")
                sb.clicked.connect(lambda _=0, pid=pid: self.split_person(pid))
                gl.addWidget(sb)
            cl.addWidget(gb)
        cl.addStretch(1)
        v.addLayout(cl)
        v.addStretch(1)
        self.area.setWidget(w)
        fit_window(self, self.area)
        tab = [self.edits[str(p)] for p in all_ids if str(p) in self.edits]   # teammate after teammate
        for a_, b_ in zip(tab, tab[1:]):
            QWidget.setTabOrder(a_, b_)
        if tab:
            QTimer.singleShot(0, tab[0].setFocus)
        step = (f"<b>Line-up {self.lu + 1} of {len(self.vl)}.</b> " if len(self.vl) > 1 else "")
        self.hint.setText(th(step + ("<b>Names filled in from Who played; they fit the scores you typed.</b> " if self.by_score and self.nm_pair else "") +
                             ("Type a name under each player. Click the ball beside whoever serves first. " if self._at_first()
                           else f"Point {self.pt_k + 1}. ") +
                          "Team 1 = the near end at the first point. Click a close-up to enlarge it."))
        if self._at_first() and self.server is not None and self.server in self.balls:
            self._set_server(self.server)             # the app's guess of the server: say so (gold ring)

    def _set_server(self, pid):
        self.server = pid
        n = self.current_names().get(str(pid)) or f"player {pid}"
        step = (f"<b>Line-up {self.lu + 1} of {len(self.vl)}.</b> " if len(self.vl) > 1 else "")
        self.hint.setText(th(step + f"<b>Serves first:</b> {esc(n)} (gold ring: the app's guess until you click). "
                             "Click another ball to change it."))

    # ---- fallback: two lists of pictures
    def _build_lists(self):
        P, m = self.rw.m.players, self.rw.m
        w = QWidget()
        hl = QHBoxLayout(w)
        for k, t in enumerate(self.order):
            box = QGroupBox()
            bl = QVBoxLayout(box)
            title = QLabel()
            self.tn.append((title, ("team", k, t)))
            bl.addWidget(title)
            for pid in self._teams()[t]:
                pl = next((x for x in P["players"] if x["id"] == pid), None)
                if not pl:
                    continue
                row = QHBoxLayout()
                row.addWidget(self._edit(pid))
                imgs = QWidget()
                il = QHBoxLayout(imgs)
                il.setContentsMargins(0, 0, 0, 0)
                for u in pl.get("crops") or []:
                    f = m.out / u
                    if not f.exists():
                        continue
                    lb = QLabel()
                    pm = QPixmap(str(f))
                    lb.setPixmap(pm.scaledToHeight(130, Qt.SmoothTransformation))
                    lb.setCursor(Qt.PointingHandCursor)
                    lb.mousePressEvent = lambda ev, pm=pm, pid=pid: self.big(pm, pid)
                    il.addWidget(lb)
                il.addStretch(1)
                sc = QScrollArea()
                sc.setWidget(imgs)
                sc.setWidgetResizable(True)
                sc.setFixedHeight(160)
                sc.setFocusPolicy(Qt.NoFocus)          # Tab goes straight from one name box to the next
                row.addWidget(sc, 1)
                bl.addLayout(row)
            bl.addStretch(1)
            hl.addWidget(box, 1)
        self.area.setWidget(w)
        fit_window(self, self.area)
        self.hint.setText("Type initials or a name per player; the team names become e.g. AB/CD or Sam/Alex. "
                          "Click a picture to enlarge it.")

    def big(self, pm, pid):
        d = QDialog(self)
        d.setWindowTitle(self.who(pid))
        lb = QLabel()
        lb.setPixmap(pm.scaledToHeight(min(700, max(300, pm.height() * 2)), Qt.SmoothTransformation))
        QVBoxLayout(d).addWidget(lb)
        d.exec()

    def current_names(self):
        return {k: e.text().strip() for k, e in self.edits.items()}

    def preview(self):
        pn = self.current_names()
        P = self.rw.m.players
        if self.server is not None and self._at_first() and "Serves first" in self.hint.text():
            self._set_server(self.server)             # the server's name as it is typed
        for title, key in self.tn:
            if isinstance(key, tuple):                       # list view: a team heading
                _, k, t = key
                n = "/".join(x for x in (pn.get(str(p), "") for p in self._teams()[t]) if x)
                title.setText(th(f"<b>Team {k + 1}</b> <span style='color:#8a6d00'>{'— ' + esc(n) if n else ''}</span>"))
            else:                                            # picture view: a close-up's caption
                t = self._team_of(key)
                k = self.order.index(t) if t in self.order else 0
                title.setText(th(f"<b style='color:{TEAM_COL[k]}'>{esc(pn.get(str(key)) or '?')}</b> "
                              f"<span style='color:#5a6578'>Team {k + 1}</span>"))

    def swap(self):
        self.names.update(self.current_names())
        self.order = [self.order[1], self.order[0]]
        self.build()

    def save(self):
        with self.rw.m.undo_group("players"):
            self._save()

    def _save(self):
        m = self.rw.m
        names = {k: v for k, v in {**self.names, **self.current_names()}.items() if str(v).strip()}
        self.servers[self.lu] = self.server
        if self.lu:                                      # the first line-up's Team 1 / 2 and server are the match's
            self.lu, self.pt_k, self.order = 0, 0, list(self.order0 or [0, 1])
            self.server = self.servers.get(0)
        later = {j: pid for j, pid in self.servers.items() if j}
        m.set_players({"player_names": names, "team_order": self.order, "format": self.fmt.currentText()})
        if self.at and self.server is not None and self.pt_k == 0 and names.get(str(self.server)):
            # the ball in the picture settles who serves first: the team, and the player for the rotation
            t = self._team_of(self.server)
            label = self.order.index(t) if t in self.order else None
            if label is not None:
                self.rw.fs.setCurrentIndex(label)
                m.setup({"first_server": label})
                fs = dict((m.data.get("first_servers") or {}).get("0") or {})
                fs[str(label)] = names[str(self.server)]
                other = str(1 - label)
                pl_other = [names.get(str(p), "") for p in (m.players.get("teams") or [[], []])[self.order[1 - label]]]
                if fs.get(other) not in pl_other:
                    fs.pop(other, None)                      # an old name: the app's own guess takes over
                    try:
                        auto = m.auto_first_servers(0, getattr(m, "last_states", None) or m.resolve()[2])
                        if auto.get(other) in pl_other:
                            fs[other] = auto[other]
                    except Exception:  # noqa: BLE001
                        pass
                m.set_first_servers(0, fs)
        # later line-ups: the ball picked there settles who serves first on that scoreboard
        segs = m.segments()
        for j, pid in later.items():
            v = self.vl[j]
            k = m.seg_for_change(v["point"])         # the user's P scoreboard for this change counts too (3278)
            if pid is None or k is None or not v.get("teams") or not names.get(str(pid)):
                continue
            label = 0 if pid in v["teams"][0] else 1
            # which team is Team 1 on that scoreboard: by name when it was set by hand (its start can be at the other
            # end from where the video saw the change)
            own = [str(n).split("/") for n in segs[k].get("names") or []]
            hit = [q for q, t in enumerate(own) if names[str(pid)] in t]
            if len(hit) == 1:
                label = hit[0]
            for x in m.data.get("segments") or []:
                if int(x["from"]) == int(segs[k]["from"]):
                    x["first_server"] = label
            m.set_first_servers(k, {str(label): names[str(pid)]})
        m.save()
        self.rw.after_players()
        self.accept()


# ---------------------------------------------------------------- Review & score window
@functools.lru_cache(maxsize=64)
def score_box(st, names, history=(), style=None, tag=None):
    """Drawn at 2x the 1080p size; the video view shrinks it smoothly, so it stays sharp at any window size. history =
    ((names, sets, last set not finished), ...). Kept, because drawing one takes about half of a step to the next point."""
    from scoreboard_overlay import Sets, draw as _draw
    past = []
    for n, sets, is_open in history:
        s = Sets(sets)
        s.open = is_open
        past.append((n, s))
    return _draw(st, names, scale=1.0, out_scale=2.0, history=past, style=style, tag=tag)


TEAM_COL = ("#1f6fd1", "#d1561f")
# a colour pair per pairing of partners (the user 2026-12-04: "Sunday mixed" = a new partner each set; each pairing
# stands apart): blue / orange, then green / purple, then teal / magenta, then round again
PAIR_COLS = (TEAM_COL, ("#2e8540", "#8e44ad"), ("#00838f", "#c2185b"))


def pair_cols(m, i):
    """The two team colours at point i of match m (Team 1, Team 2 of that point's scoreboard)."""
    try:
        n, sw = m.pairing_of(i)
    except Exception:  # noqa: BLE001
        return TEAM_COL
    c = PAIR_COLS[n % len(PAIR_COLS)]
    return (c[1], c[0]) if sw else c
JUMP_S = 5.0                                # Ctrl+←/→ jump (the user 2026-12-04)
SCORING_LEAD, SCORING_TAIL = 0.5, 3.0      # scoring view: from 0.5 s before the cut to 3 s after it          # Team 1 blue, Team 2 red: names, marks and score numbers


def score_html(sc, big=False, cols=TEAM_COL):
    """Score before the point, SERVER FIRST (how it is called on court), sets | games | points, each number in its
    team's colour. sc = one entry of Match.scores()."""
    if not sc or sc.get("done") or "games" not in sc:
        return esc(sc["label"]) if sc else ""
    if sc.get("winner") == "x":
        return ("<span style='color:#7d8796'>(kept clip, not a point)</span>" if sc.get("keep_clip") else
                "<span style='color:#7d8796'>(not a point)</span>")
    if sc.get("unsure"):
        # not settled yet: the best guess with a small "?" tag; the other score it could be is in the tooltip (list)
        # or on a small line under it (the user 2026-12-02: "40-15 or 1-2 | 15-40 (not settled yet)" was hard to read)
        best = score_html(dict(sc, unsure=False), big, cols)
        tag = ("<span style='background:#fff1d6; color:#8a6d00; font-size:8pt; font-weight:600'>&nbsp;?&nbsp;</span>")
        if not big:
            return best + "&nbsp;&nbsp;" + tag
        b = _plain_score(sc["alt"]) if sc.get("alt") else "?"
        return (best + "&nbsp;" + tag + f"<br><span style='color:#8a93a3; font-size:9pt'>not settled: could be "
                f"{esc(b)}</span>")
    sv = sc["server"]
    rv = 1 - sv

    def pair(a, b, ta, tb):
        return (f"<span style='color:{cols[ta]}'>{a}</span><span style='color:#7d8796'>-</span>"
                f"<span style='color:{cols[tb]}'>{b}</span>")
    sep = "<span style='color:#b0b7c3'>&nbsp;|&nbsp;</span>"
    sets = " ".join(pair(x[sv], x[rv], sv, rv) for x in sc.get("sets") or [])
    games = pair(sc["games"][sv], sc["games"][rv], sv, rv)
    p = sc["points"]
    if sc.get("tb"):
        pts = "TB " + pair(p[sv], p[rv], sv, rv)
    else:
        a, b = p[sv], p[rv]
        if a >= 3 and b >= 3:
            pts = pair("40", "40", sv, rv) if a == b else (
                f"<span style='color:{cols[sv]}'>AD</span><span style='color:#7d8796'>-in</span>" if a > b else
                f"<span style='color:{cols[rv]}'>AD</span><span style='color:#7d8796'>-out</span>")
        else:
            P = ("0", "15", "30", "40")
            pts = pair(P[a], P[b], sv, rv)
    out = (sets + sep if sets else "") + games + sep + "<b>" + pts + "</b>"
    return f"<span style='font-size:16pt; font-weight:600'>{out}</span>" if big else out


def _plain_score(d):
    """Server-first 'games | points' text of a score dict (Match.scores entry or its "alt")."""
    if d.get("done"):
        return "match over"
    sv, rv = d["server"], 1 - d["server"]
    g = f"{d['games'][sv]}-{d['games'][rv]}"
    p = d["points"]
    if d.get("tb"):
        pts = f"TB {p[sv]}-{p[rv]}"
    else:
        a, b = p[sv], p[rv]
        P = ("0", "15", "30", "40")
        pts = ("40-40" if a == b else "AD-in" if a > b else "AD-out") if a >= 3 and b >= 3 else f"{P[a]}-{P[b]}"
    return f"{g} | {pts}"


class HtmlDelegate(QStyledItemDelegate):
    """Draws a column's Qt.UserRole + 1 text as rich text (coloured score numbers)."""
    def paint(self, painter, option, index):
        html = index.data(Qt.UserRole + 1)
        if not html:
            return super().paint(painter, option, index)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        opt.widget.style().drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        doc = QTextDocument()
        doc.setDefaultFont(opt.font)
        doc.setHtml(th(html))
        painter.save()
        painter.translate(opt.rect.left() + 3, opt.rect.top() + (opt.rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()


def show_quick_start(parent, topic=None):
    """The usage guide (QUICK_START.txt next to src/, written in Markdown) in a help window (the user 2026-12-04: the
    old one-page plain text was a mess): the topics on the left, a search box above them, the topic on the right with
    tables for the keys. topic = the start of a heading to open on (e.g. "3")."""
    f = ROOT / "QUICK_START.txt"
    try:
        txt = f.read_text(encoding="utf-8")
    except OSError:
        txt = f"# Help\n\nQuick start guide not found: {f}"
    parts = re.split(r"(?m)^## ", txt)
    intro = parts[0].strip()
    secs = []
    for p_ in parts[1:]:
        head, _, body = p_.partition("\n")
        secs.append((head.strip(), body.strip()))
    if not secs:
        secs = [("Help", intro)]
        intro = ""
    old = getattr(parent, "_quick_start", None)
    if old is not None:                              # one help window: F1 again brings it up fresh, not another on top
        try:
            old.close()
        except RuntimeError:
            pass
    d = QDialog(parent)
    d.setWindowTitle(f"Help – {APP_NAME}")
    fit_size(d, 1100, 760)
    lay = QHBoxLayout(d)
    left = QVBoxLayout()
    search = QLineEdit()
    search.setPlaceholderText("Search the help…")
    search.setClearButtonEnabled(True)
    left.addWidget(search)
    lst = QListWidget()
    lst.setMaximumWidth(260)
    left.addWidget(lst, 1)
    lay.addLayout(left)
    right = QVBoxLayout()
    view = QTextBrowser()
    view.setOpenExternalLinks(True)
    view.document().setDefaultStyleSheet(th(
        "table { border-collapse: collapse; margin: 4px 0 10px 0; }"
        "th { background: #e7ebf0; padding: 4px 10px; text-align: left; }"
        "td { padding: 4px 10px; border-bottom: 1px solid #dfe4ea; }"
        "h1, h2 { color: #1f6fd1; }"))
    right.addWidget(view, 1)
    b = QPushButton("Close")
    b.clicked.connect(d.close)
    right.addWidget(b, 0, Qt.AlignRight)
    lay.addLayout(right, 1)

    def show(k, needle=""):
        head, body = secs[k]
        md = (intro + "\n\n" if k == 0 and intro else "") + f"## {head}\n\n{body}\n"
        view.setMarkdown(md)
        view.document().setDefaultStyleSheet(view.document().defaultStyleSheet())
        if needle:
            view.find(needle)
        else:
            view.verticalScrollBar().setValue(0)

    def fill(needle=""):
        lst.blockSignals(True)
        lst.clear()
        n = needle.lower().strip()
        for k, (head, body) in enumerate(secs):
            if not n or n in head.lower() or n in body.lower():
                it = QListWidgetItem(head)
                it.setData(Qt.UserRole, k)
                lst.addItem(it)
        lst.blockSignals(False)
        if lst.count():
            lst.setCurrentRow(0)
            show(lst.item(0).data(Qt.UserRole), needle.strip())
        else:
            view.setMarkdown(f"Nothing in the help mentions “{needle}”.")

    lst.currentItemChanged.connect(lambda it, _p: it and show(it.data(Qt.UserRole), search.text().strip()))
    search.textChanged.connect(fill)
    fill()
    if topic:
        for r in range(lst.count()):
            if lst.item(r).text().startswith(str(topic)):
                lst.setCurrentRow(r)
                break
    d.show()
    parent._quick_start = d                    # keep a reference so it isn't garbage-collected
    return d


class Cam2Window(QWidget):
    """Camera B (the second camera) at the same moment as the review's main video: it follows the main player's
    position and play / pause. Muted; times map through work/<id>/camB.json (cam2.py sync)."""

    def __init__(self, rw, cfg):
        super().__init__(None, Qt.Window)
        self.rw, self.cfg = rw, cfg
        self.setWindowTitle(f"{APP_NAME} · camera 2 · {rw.m.mid}")
        self.resize(800, 470)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.view = QVideoWidget()
        lay.addWidget(self.view, 1)
        self.info = QLabel()
        self.info.setStyleSheet(th("color:#5a6578; padding:2px 6px"))
        lay.addWidget(self.info)
        self.player = QMediaPlayer(self)
        self.player.setVideoOutput(self.view)              # no audio output: muted
        self.player.setSource(QUrl.fromLocalFile(cfg["file"]))
        self.t = QTimer(self)
        self.t.timeout.connect(self.follow)
        self.t.start(200)

    def follow(self):
        import cam2
        rw = self.rw
        if not getattr(rw, "raw_mode", False):
            self.info.setText("Camera 2 needs the full recording, which isn't there any more (Library → More ▾ → "
                              "Get the full recording back).")
            self.player.pause()
            return
        tb = cam2.to_b(self.cfg, rw.vp.position())
        playing = rw.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if tb < 0 or (self.player.duration() > 0 and tb * 1000 > self.player.duration()):
            self.info.setText("Camera 2 wasn't recording at this moment.")
            self.player.pause()
            return
        self.info.setText(th(f"camera 2 at {hms(tb, True)} · synced by sound (offset {self.cfg['a']:+.1f} s)"))
        if abs(self.player.position() / 1000.0 - tb) > (0.35 if playing else 0.05):
            self.player.setPosition(int(tb * 1000))
        mine = self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if playing and not mine:
            self.player.play()
        elif not playing and mine:
            self.player.pause()

    def closeEvent(self, e):
        self.t.stop()
        self.player.stop()
        self.player.setSource(QUrl())
        super().closeEvent(e)


class FlowLayout(QLayout):
    """Lays widgets left to right and wraps onto more lines when the window is narrow (so a toolbar never forces a
    minimum window width). addWidget(w, glue=True) keeps w on the same line as the widget before it (label + box)."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items, self._glue = [], []
        self.setSpacing(spacing)
        self.setContentsMargins(4, 2, 4, 2)

    def addItem(self, item):
        self._items.append(item)
        if len(self._glue) < len(self._items):
            self._glue.append(False)

    def addWidget(self, w, stretch=0, glue=False):
        self._glue.append(bool(glue))
        super().addWidget(w)

    def addSpacing(self, n):
        self._glue.append(False)
        self.addItem(QSpacerItem(n, 1, QSizePolicy.Fixed, QSizePolicy.Minimum))

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        if 0 <= i < len(self._items):
            self._glue.pop(i)
            return self._items.pop(i)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._do(QRect(0, 0, w, 0), True)

    def setGeometry(self, r):
        super().setGeometry(r)
        self._do(r, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        sz = QSize()
        for g in self._groups():
            sz = sz.expandedTo(QSize(sum(i.sizeHint().width() for i in g) + self.spacing() * (len(g) - 1),
                                     max(i.sizeHint().height() for i in g)))
        m = self.contentsMargins()
        return sz + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _groups(self):
        out = []
        for it, g in zip(self._items, self._glue):
            if it.widget() is not None and not it.widget().isVisibleTo(it.widget().parentWidget() or it.widget()):
                continue
            if g and out:
                out[-1].append(it)
            else:
                out.append([it])
        return out

    def _do(self, rect, test):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h, sp = r.x(), r.y(), 0, self.spacing()
        line = []                                     # (item, x) on the current line: placed once its height is known

        def place():
            # every item centred on the line's middle (a short label used to sit high, like superscript)
            if not test:
                for it, ix in line:
                    hs = it.sizeHint()
                    it.setGeometry(QRect(QPoint(ix, y + (line_h - hs.height()) // 2), hs))
            line.clear()

        for g in self._groups():
            gw = sum(i.sizeHint().width() for i in g) + sp * (len(g) - 1)
            gh = max(i.sizeHint().height() for i in g)
            if x > r.x() and x + gw > r.right() + 1:
                place()
                x, y, line_h = r.x(), y + line_h + sp, 0
            for i in g:
                line.append((i, x))
                x += i.sizeHint().width() + sp
            line_h = max(line_h, gh)
        place()
        return y + line_h - rect.y() + m.bottom()


class _Done(QObject):
    done = Signal(str)


class _Got(QObject):
    """Something fetched in the background: (what, result or None, the error in words)."""
    got = Signal(object, object, str)


def pil_pixmap(im):
    im = im.convert("RGBA")
    return QPixmap.fromImage(QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4, QImage.Format_RGBA8888).copy())


def init_web():
    """Before the QApplication is made: get the web view of Windows ready (Edge WebView2; part of Windows 11 and most 10s)."""
    import winreg
    key = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for root, at in ((winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\"), (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\"),
                     (winreg.HKEY_CURRENT_USER, "Software\\")):
        try:
            with winreg.OpenKey(root, at + key) as k:
                if str(winreg.QueryValueEx(k, "pv")[0]) not in ("", "0.0.0.0"):
                    break
        except OSError:
            pass
    else:
        return
    try:
        os.environ["QT_WEBVIEW_PLUGIN"] = "webview2"
        from PySide6.QtWebView import QtWebView
        QtWebView.initialize()
        WebPick.READY = True
    except Exception as ex:  # noqa: BLE001
        log_event(f"no web view: {ex!r}")


class WebPick(QWidget):
    """A website's search page inside the window; a click on a picture gives its addresses instead of opening its page."""
    READY = False
    picked = Signal(object, str)
    failed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from PySide6.QtWebView import QWebView
        import pics
        self.pics, self.ok, self.asked = pics, False, ""
        self.v = QWebView()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QWidget.createWindowContainer(self.v, self), 1)
        self.v.loadingChanged.connect(self._loading)
        self._poll = QTimer(self, interval=120)
        self._poll.timeout.connect(self._look)
        self._late = QTimer(self, singleShot=True, interval=20000)
        self._late.timeout.connect(lambda: None if self.ok else self.failed.emit())

    def search(self, url):
        if url != self.asked:
            self.asked, self.ok = url, False
            self._late.start()
            self.v.setUrl(QUrl(url))
        self._poll.start()

    def _loading(self, info):
        from PySide6.QtWebView import QWebViewLoadingInfo
        st = info.status()
        if st == QWebViewLoadingInfo.LoadStatus.Succeeded:
            self.ok = True
        elif st == QWebViewLoadingInfo.LoadStatus.Failed and not self.ok:
            self._late.start(2500)                  # a search typed over another one also ends the first: wait for the next

    def _look(self):
        if self.isVisible():
            self.v.runJavaScript(self.pics.PICK_JS, self._found)

    def _found(self, r):
        if r == "+":                                # its pictures are there (the adverts may take long)
            self.ok = True
        if not r or r == "+":
            return
        try:
            d = json.loads(r)
            urls, name = self.pics.web_pick(d.get("src"), d.get("href"), d.get("name"))
        except (ValueError, TypeError, AttributeError):
            return
        if urls:
            self.ok = True
            self.picked.emit(urls, name)

    def back(self):
        if self.v.canGoBack():
            self.v.goBack()

    def stop(self):
        self._poll.stop()
        self._late.stop()
        self.v.stop()


class TextDialog(QDialog):
    """The words of a text box and how they look: font, colour, background, with a picture of the result. self.style holds what
    differs from the plain look (Match.text_png). The next new text starts with the last look used."""
    FONTS = (("clean", "Clean"), ("meme", "Meme"), ("marker", "Handwritten"), ("comic", "Comic"), ("board", "Scoreboard"))
    COLS = (("#ffffff", "White"), ("#111111", "Black"), ("#ffd60a", "Yellow"), ("#ff8a1f", "Orange"), ("#ff3b30", "Red"),
            ("#ff5fa2", "Pink"), ("#34d058", "Green"), ("#3fa9ff", "Blue"))
    BGS = (("none", "None (an outline round the letters instead)"), ("#141a24", "Dark")) + tuple(c for c in COLS if c[0] != "#111111")

    def __init__(self, parent, text="", style=None, new=True):
        super().__init__(parent)
        self.setWindowTitle("Text on the video" if new else "Change the text")
        style = style or {}
        self.font_, self.col, self.bg = style.get("font", "clean"), style.get("col", "#ffffff"), style.get("bg", "#141a24")
        lay = QVBoxLayout(self)
        lay.setSpacing(8)
        self.box = QPlainTextEdit(text)
        self.box.setPlaceholderText("Words to show over the video (Enter = new line)")
        self.box.setTabChangesFocus(True)
        self.box.setFixedHeight(76)
        self.box.textChanged.connect(self._draw)
        lay.addWidget(self.box)
        form = QFormLayout()
        lay.addLayout(form)
        self.btns = {"font": {}, "col": {}, "bg": {}}
        for what, label, items in (("font", "Font", self.FONTS), ("col", "Text", self.COLS), ("bg", "Background", self.BGS)):
            row = QHBoxLayout()
            row.setSpacing(6)
            for v, name in items:
                b = QPushButton(name if what == "font" else "None" if v == "none" else "")
                b.setToolTip(name)
                b.setAccessibleName(f"{label}: {name}")
                b.setAutoDefault(False)
                if what != "font" and v != "none":
                    b.setFixedSize(34, 28)
                b.clicked.connect(lambda _=False, what=what, v=v: self._pick(what, v))
                self.btns[what][v] = b
                row.addWidget(b)
            row.addStretch(1)
            form.addRow(label, row)
        self.view = QLabel()
        self.view.setFixedSize(560, 150)
        self.view.setToolTip("How it looks over a court")
        lay.addWidget(self.view, 0, Qt.AlignHCenter)
        row = QHBoxLayout()
        row.addStretch(1)
        no = QPushButton("Cancel")
        no.setAutoDefault(False)
        no.clicked.connect(self.reject)
        self.ok = QPushButton("Add to the video" if new else "Save")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        self.new = new
        row.addWidget(no)
        row.addWidget(self.ok)
        lay.addLayout(row)
        self._marks()
        self._draw()
        self.box.setFocus()
        self.box.selectAll()

    @property
    def style_(self):
        return {k: v for k, v, plain in (("font", self.font_, "clean"), ("col", self.col, "#ffffff"), ("bg", self.bg, "#141a24")) if v != plain}

    @staticmethod
    def _near(a, b):
        """Two colours too alike to read one on the other."""
        lum = [(0.3 * c.red() + 0.59 * c.green() + 0.11 * c.blue()) for c in (QColor(a), QColor(b))]
        return abs(lum[0] - lum[1]) < 45

    def _pick(self, what, v):
        setattr(self, "font_" if what == "font" else what, v)
        if self.bg != "none" and self._near(self.col, self.bg):          # never words nobody can read: the other one gives way
            if what == "bg":
                self.col = "#111111" if QColor(self.bg).lightness() > 90 else "#ffffff"
                if self._near(self.col, self.bg):
                    self.col = "#ffffff" if self.col == "#111111" else "#111111"
            else:
                self.bg = "none"
        self._marks()
        self._draw()

    def _marks(self):
        for what, now in (("font", self.font_), ("col", self.col), ("bg", self.bg)):
            for v, b in self.btns[what].items():
                on = v == now
                edge = "3px solid #f59e0b" if on else th("1px solid #8a93a3")
                fill = "" if what == "font" or v == "none" else f"background:{v};"
                b.setStyleSheet(f"QPushButton {{ {fill} border:{edge}; border-radius:6px; {'padding:3px 9px;' if not fill else ''} }}")
                b.setAccessibleDescription("chosen" if on else "")

    def _draw(self):
        import review
        from PIL import Image
        words = self.box.toPlainText().strip()
        self.ok.setEnabled(bool(words) or not self.new)
        w, h = self.view.width(), self.view.height()
        im = Image.new("RGBA", (w * 2, h * 2), "#3f6fa3")
        im.paste("#4f8a5b", (0, 0, w * 2, h // 2))                        # a court, light and dark
        im.paste("#f2f4f5", (0, h // 2, w * 2, h // 2 + 6))
        t = review.Match.text_png(words or "Your words", 1.0, self.style_)
        k = min(1.0, (w * 2 - 24) / t.width, (h * 2 - 24) / t.height)
        if k < 1:
            t = t.resize((max(1, round(t.width * k)), max(1, round(t.height * k))))
        im.alpha_composite(t, ((w * 2 - t.width) // 2, (h * 2 - t.height) // 2))
        q = QPixmap.fromImage(QImage(im.tobytes("raw", "RGBA"), im.width, im.height, im.width * 4, QImage.Format_RGBA8888).copy())
        q.setDevicePixelRatio(2.0)
        self.view.setPixmap(q)

    @staticmethod
    def ask(parent, text="", style=None, new=True):
        """(words, style), or None when cancelled."""
        d = TextDialog(parent, text, style, new)
        r = (d.box.toPlainText().strip(), d.style_) if d.exec() else None
        d.deleteLater()
        return r


class PictureDialog(QDialog):
    """A meme, GIF or picture to lay over the video: search the lists of pics.py, or open / paste / drop one. Accepted:
    self.entry holds "pic", "url", "name", "cap" and "w" (pics.py says what they are)."""
    LISTS = None                     # the templates, kept while Bweh runs
    THUMBS = {}
    TW, TH = 132, 100

    def __init__(self, parent, folder, entry=None):
        super().__init__(parent)
        import pics
        from concurrent.futures import ThreadPoolExecutor
        self.pics, self.folder, self.entry = pics, Path(folder), None
        self.made, self.asked, self.pick, self.fr = set(), set(), None, None
        self._before = {f.name for f in self.folder.glob("*")} if self.folder.is_dir() else set()
        self.editing = entry
        self.pool = ThreadPoolExecutor(6)
        self.sig = _Got(self)
        self.sig.got.connect(self._got)
        self._gen = 0
        self.setWindowTitle("Meme or GIF" if not entry else "Change the picture")
        self.setAcceptDrops(True)
        fit_size(self, 1240, 800)
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.web = [None, None]
        self.use_web = WebPick.READY
        self.box = QLineEdit()
        self.box.setPlaceholderText("Search: raised glass, fail, clap, shocked, nope…")
        self.box.setClearButtonEnabled(True)
        self.box.returnPressed.connect(self._first)
        left.addWidget(self.box)
        self.tabs = QTabWidget()
        self.grids = []
        for name in ("Memes", "GIFs"):
            g = QListWidget()
            g.setViewMode(QListWidget.IconMode)
            g.setResizeMode(QListWidget.Adjust)
            g.setMovement(QListWidget.Static)
            g.setUniformItemSizes(True)
            g.setWordWrap(True)
            g.setIconSize(QSize(self.TW, self.TH))
            g.setGridSize(QSize(self.TW + 16, self.TH + 46))
            g.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
            g.currentItemChanged.connect(lambda it, _=None: it is not None and self._choose(it.data(Qt.UserRole)))
            g.itemClicked.connect(lambda it: self._choose(it.data(Qt.UserRole)))
            g.verticalScrollBar().valueChanged.connect(lambda _: self._soon.start())
            st = QStackedWidget()
            st.addWidget(g)
            self.tabs.addTab(st, name)
            self.grids.append(g)
        left.addWidget(self.tabs, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.RichText)
        left.addWidget(self.note)
        row = QHBoxLayout()
        self.backbtn = QPushButton("← Back")
        self.backbtn.setToolTip("The page before this one")
        self.backbtn.clicked.connect(lambda: self.web[self.gif()] and self.web[self.gif()].back())
        row.addWidget(self.backbtn)
        self.webbtn = QPushButton()
        self.webbtn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(pics.web_search(self.box.text(), self.gif()))))
        row.addWidget(self.webbtn)
        b = QPushButton("Paste")
        b.setToolTip("A picture, or the address of one, that you copied (Ctrl+V)")
        b.clicked.connect(self.paste)
        row.addWidget(b)
        b = QPushButton("Open a file…")
        b.setToolTip("A picture, GIF or short video from your PC")
        b.clicked.connect(self._open)
        row.addWidget(b)
        row.addStretch(1)
        left.addLayout(row)
        lay.addLayout(left, 1)
        right = QVBoxLayout()
        self.view = QLabel()
        self.view.setFixedSize(340, 300)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setWordWrap(True)
        self.view.setStyleSheet("QLabel{background:palette(alternate-base);border-radius:6px;padding:8px}")
        right.addWidget(self.view)
        self.name = QLabel()
        self.name.setWordWrap(True)
        self.name.setFixedWidth(340)
        right.addWidget(self.name)
        cap = list((entry or {}).get("cap") or []) + ["", ""]
        self.caps = []
        for n, hint in enumerate(("Words at the top (or leave empty)", "Words at the bottom (or leave empty)")):
            e = QLineEdit(cap[n])
            e.setPlaceholderText(hint)
            e.setMaxLength(120)
            e.textChanged.connect(lambda _: self._words.start())
            right.addWidget(e)
            self.caps.append(e)
        right.addStretch(1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.ok = QPushButton("Add to the video" if not entry else "Save")
        self.ok.setEnabled(False)
        self.ok.clicked.connect(self._use)
        row.addWidget(self.ok)
        b = QPushButton("Cancel")
        b.clicked.connect(self.reject)
        row.addWidget(b)
        right.addLayout(row)
        lay.addLayout(right)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        for e in (self.box, *self.caps):
            e.installEventFilter(self)              # Ctrl+V of a picture works from the boxes too
        self._soon = QTimer(self, singleShot=True, interval=80)
        self._soon.timeout.connect(self._thumbs)
        self._words = QTimer(self, singleShot=True, interval=150)
        self._words.timeout.connect(self._draw)
        self._find = QTimer(self, singleShot=True, interval=700 if self.use_web else 150)
        self._find.timeout.connect(self._fill)
        self.box.textChanged.connect(lambda _: self._find.start())
        self.tabs.currentChanged.connect(lambda _: self._tab())
        self._play = QTimer(self, interval=40)
        self._play.timeout.connect(self._frame)
        self.t0 = time.time()
        self._tab()
        self._show_text("Click a picture on the left, or drop one here.")
        if not self.use_web:
            self._get_lists()
        if entry:
            self._bg(("pick", self._next(), dict(entry)), lambda: self._ready(pics.ensure(self.folder, entry).name))
        self.box.setFocus()

    # ---- background work
    def _bg(self, what, fn):
        sig = self.sig

        def work():
            try:
                r, err = fn(), ""
            except Exception as ex:  # noqa: BLE001
                r, err = None, str(ex) or type(ex).__name__
            try:
                sig.got.emit(what, r, err)
            except RuntimeError:                    # the window is closed
                pass
        self.pool.submit(work)

    def _next(self):
        self._gen += 1
        return self._gen

    def _ready(self, name):
        return name, self.pics.load(self.folder / name)

    def _got(self, what, r, err):
        if what == "lists":
            if err:
                self.note.setText(th("<span style='color:#c4314b'>The lists couldn't be loaded. Is this PC online?</span> You can still "
                                     "open, paste or drop a picture."))
                return
            PictureDialog.LISTS = r
            self._fill()
        elif what[0] == "thumb":
            if r is not None:
                self.THUMBS[what[1]] = r
            for g in self.grids:
                for n in range(g.count()):
                    if g.item(n).data(Qt.UserRole)["thumb"] == what[1]:
                        self._icon(g.item(n))
        elif what[0] == "pick":
            if r is not None:
                self.made.add(r[0])
            if what[1] != self._gen:                # another one was picked meanwhile
                return
            if err:
                self.pick = self.fr = None
                self.ok.setEnabled(False)
                self._show_text(err)
                return
            self.pick, self.raw = dict(what[2], pic=r[0]), r[1]
            self.name.setText(esc(self.pick.get("name") or ""))
            self._draw()
            self.ok.setEnabled(True)

    # ---- the websites' search pages
    def _search_web(self):
        n = int(self.gif())
        w = self.web[n]
        if w is None:
            w = self.web[n] = WebPick()
            w.picked.connect(self._web_picked)
            w.failed.connect(self._web_failed)
            st = self.tabs.widget(n)
            st.addWidget(w)
            st.setCurrentWidget(w)
        w.search(self.pics.web_search(self.box.text(), self.gif()))

    def _web_picked(self, urls, name):
        self._wait()
        info = {"name": name or ("GIF" if self.gif() else "Meme")}

        def work():
            data, info["url"] = self.pics.fetch_first(urls)
            return self._ready(self.pics.store(self.folder, data, True))
        self._bg(("pick", self._next(), info), work)

    def _web_failed(self):
        """The site can't be reached: the built-in lists instead (if they can)."""
        if not self.use_web:
            return
        self.use_web = False
        for n, w in enumerate(self.web):
            if w is not None:
                w.stop()
                self.tabs.widget(n).setCurrentIndex(0)
        self._find.setInterval(150)
        self._tab()
        self._get_lists()

    def _get_lists(self):
        if PictureDialog.LISTS is None:
            self.note.setText("Getting the lists…")
            self._bg("lists", self.pics.lists)
        else:
            self._fill()

    # ---- the lists
    def gif(self):
        return self.tabs.currentIndex() == 1

    def _tab(self):
        self.webbtn.setText("Search GIPHY in the browser" if self.gif() else "Search imgflip in the browser")
        self.webbtn.setToolTip("Opens the website with these words. Drag the picture you like from there into this window, or copy "
                               "it and press Paste.")
        self.webbtn.setVisible(not self.use_web)
        self.backbtn.setVisible(self.use_web)
        self._fill()

    def _fill(self):
        if self.use_web:
            self.note.setText(th(f"<span style='color:#5a6578'>From {'giphy.com' if self.gif() else 'imgflip.com'}: click a "
                                 "picture to use it.</span>"))
            self._search_web()
            return
        if PictureDialog.LISTS is None:
            return
        words, g = self.box.text(), self.grids[self.tabs.currentIndex()]
        found = self.pics.search(PictureDialog.LISTS, words, self.gif())
        g.blockSignals(True)
        g.clear()
        for x in found:
            it = QListWidgetItem(x["name"])
            it.setData(Qt.UserRole, x)
            it.setToolTip(x["name"])
            it.setTextAlignment(Qt.AlignHCenter | Qt.AlignTop)
            g.addItem(it)
            self._icon(it)
        g.blockSignals(False)
        g.scrollToTop()
        site = "GIPHY" if self.gif() else "imgflip"
        self.note.setText(th(("" if found else "<b>Nothing here for those words.</b> ") + f"<span style='color:#5a6578'>Want more? "
                             f"Search {site} in the browser and drag the picture into this window.</span>"))
        self._soon.start()

    def _icon(self, it):
        im = self.THUMBS.get(it.data(Qt.UserRole)["thumb"])
        pm = QPixmap(self.TW, self.TH)
        pm.fill(Qt.transparent)
        if im is not None:
            p = QPainter(pm)
            q = pil_pixmap(im)
            p.drawPixmap((self.TW - q.width()) // 2, (self.TH - q.height()) // 2, q)
            p.end()
        it.setIcon(QIcon(pm))

    def _thumbs(self):
        """Small pictures for what is in view (and a screenful below)."""
        g = self.grids[self.tabs.currentIndex()]
        area = g.viewport().rect().adjusted(0, -50, 0, g.viewport().height())
        for n in range(g.count()):
            u = g.item(n).data(Qt.UserRole)["thumb"]
            if u in self.THUMBS or u in self.asked or not g.visualItemRect(g.item(n)).intersects(area):
                continue
            self.asked.add(u)

            def get(u=u):
                im = self.pics.from_bytes(self.pics.fetch(u)[0])
                im.thumbnail((self.TW, self.TH))
                return im
            self._bg(("thumb", u), get)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._soon.start()

    def _first(self):
        self._find.stop()
        self._fill()
        g = self.grids[self.tabs.currentIndex()]
        if g.count():
            g.setCurrentRow(0)
            g.scrollToTop()

    # ---- one picture
    def _show_text(self, t):
        self._play.stop()
        self.fr = None
        self.view.setPixmap(QPixmap())
        self.view.setText(t)
        self.name.setText("")

    def _wait(self):
        self.pick = None
        self.ok.setEnabled(False)
        self._show_text("Getting the picture…")

    def _choose(self, x):
        if self.pick and self.pick.get("url") == x["url"]:
            return
        self._wait()
        self._bg(("pick", self._next(), {"url": x["url"], "name": x["name"]}),
                 lambda: self._ready(self.pics.store(self.folder, self.pics.fetch(x["url"])[0], True)))

    def _own(self, get, name):
        """A picture opened, pasted or dropped: get() -> (its bytes, the web address they came from or None)."""
        self._wait()
        info = {"name": name}

        def work():
            data, url = get()
            if url:
                info["url"] = url                   # downloaded: deleted after the finished video, like the search's
            return self._ready(self.pics.store(self.folder, data, bool(url)))
        self._bg(("pick", self._next(), info), work)

    def _draw(self):
        if self.pick is None:
            return
        cap = [e.text().strip() for e in self.caps]
        lay = self.pics.caption_layer(self.raw[0][0].size, cap)
        out = []
        for im, d in self.raw:
            if lay is not None:
                from PIL import Image
                im = Image.alpha_composite(im, lay)
            else:
                im = im.copy()
            im.thumbnail((324, 284))
            out.append((im, d))
        self.fr, self._shown = out, None
        self._frame()
        (self._play.start if len(out) > 1 else self._play.stop)()

    def _frame(self):
        if self.fr:
            n = self.pics.at(self.fr, time.time() - self.t0)
            if n != self._shown:
                self._shown = n
                self.view.setPixmap(pil_pixmap(self.fr[n][0]))

    def _use(self):
        if self.pick is None:
            return
        im = self.raw[0][0]
        self.entry = {"pic": self.pick["pic"], "name": self.pick.get("name") or "Picture", "cap": [e.text().strip() for e in self.caps],
                      "w": self.pics.first_width(im), **({"url": self.pick["url"]} if self.pick.get("url") else {})}
        self.accept()

    def done(self, r):
        self._play.stop()
        self._find.stop()
        for w in self.web:
            if w is not None:
                w.stop()
        self._gen = -1
        self.pool.shutdown(wait=False, cancel_futures=True)
        for n in self.made - self._before - {(self.entry or {}).get("pic")}:      # looked at, not used
            try:
                (self.folder / n).unlink(missing_ok=True)
            except OSError:
                pass
        super().done(r)

    # ---- open, paste, drop
    def _open(self):
        f, _ = QFileDialog.getOpenFileName(self, "A picture, GIF or short video", "",
                                           "Pictures, GIFs, short videos (" + " ".join("*" + k for k in self.pics.KINDS) + ")")
        if f:
            self._file(f)

    def _file(self, f):
        def get():
            if Path(f).stat().st_size > self.pics.MAX_BYTES:
                raise ValueError("That file is too big for a picture over the video.")
            return Path(f).read_bytes(), self.pics.came_from(f)
        self._own(get, Path(f).stem)

    @staticmethod
    def _wanted(md):
        """What a paste or a drop holds: ("file", path) / ("web", address, picture or None) / ("image", picture) / None."""
        urls = [u for u in md.urls()] if md.hasUrls() else []
        for u in urls:
            if u.isLocalFile() and Path(u.toLocalFile()).is_file():
                return "file", u.toLocalFile()
        img = md.imageData() if md.hasImage() else None
        img = img if isinstance(img, QImage) and not img.isNull() else None
        src = re.search(r"<img[^>]+src=[\"'](https://[^\"']+)", md.html() or "", re.I) if md.hasHtml() else None
        web = src.group(1).replace("&amp;", "&") if src else next((u.toString() for u in urls if u.scheme() == "https"), None)
        txt = (md.text() or "").strip()
        if web is None and img is None and re.fullmatch(r"https://\S+", txt):
            web = txt
        return ("web", web, img) if web else ("image", img) if img is not None else None

    def take(self, md):
        w = self._wanted(md)
        if w is None:
            return False
        if w[0] == "file":
            self._file(w[1])
            return True

        def png(q):
            from PySide6.QtCore import QBuffer, QByteArray
            ba = QByteArray()
            b = QBuffer(ba)
            b.open(QBuffer.WriteOnly)
            q.save(b, "PNG")
            return bytes(ba)
        img = w[-1]

        def get():
            if w[0] == "web":                       # the address first: a copied GIF comes along as one still picture
                try:
                    d = self.pics.fetch(w[1])[0]
                    if self.pics.kind_of(d):
                        return d, w[1]
                except Exception:  # noqa: BLE001
                    if img is None:
                        raise ValueError("That address couldn't be opened. Save the picture, then use Open a file…") from None
                if img is None:
                    raise ValueError("That's a page, not a picture. Drag the picture itself, or save it and use Open a file…")
            return png(img), None
        self._own(get, "Picture from the web" if w[0] == "web" else "Pasted picture")
        return True

    def paste(self):
        if not self.take(QApplication.clipboard().mimeData()):
            self._show_text("There is no picture to paste. Copy one first.")

    def dragEnterEvent(self, e):
        if self._wanted(e.mimeData()):
            e.setDropAction(Qt.CopyAction)
            e.accept()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        if self.take(e.mimeData()):
            e.setDropAction(Qt.CopyAction)
            e.accept()

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.Paste):
            self.paste()
            return
        super().keyPressEvent(e)

    def eventFilter(self, o, e):
        if e.type() == QEvent.KeyPress and e.matches(QKeySequence.Paste):
            w = self._wanted(QApplication.clipboard().mimeData())
            if w and not (w[0] == "web" and o is not self.box and w[2] is None):
                self.paste()
                return True
        return super().eventFilter(o, e)


class ReviewWindow(QMainWindow):
    def __init__(self, win, m, players=False):
        super().__init__()
        self.win, self.m = win, m
        m.fill = self._start_choices               # also after undoing back to before the first save (2026-12-30)
        self._start_choices()
        self.cur = 0
        self._build(win, m, players)

    def _start_choices(self):
        """What Settings gives a match that never chose. Shown and rendered, saved with the next change."""
        win, m = self.win, self.m
        if "watermark" not in m.data:              # a match that never chose: the last Match setup choice (not saved)
            try:
                m.data["watermark"] = win.app.load_settings().get("watermark_default", "off")
            except Exception:  # noqa: BLE001
                pass
        if "video_speed" not in m.data:            # the same for Final video speed
            try:
                m.data["video_speed"] = float(win.app.load_settings().get("video_speed_default", 1.0) or 1.0)
            except Exception:  # noqa: BLE001
                pass
        for k, sk in (("board_style", "board_style_default"), ("ending", "ending_default")):   # 2026-12-23
            if k not in m.data:
                try:
                    v = win.app.load_settings().get(sk)
                    if v:
                        m.data[k] = v
                except Exception:  # noqa: BLE001
                    pass
        if "rumble" not in m.data and not m.final_file().exists():      # new matches start with the Settings choice
            if win.app.load_settings().get("rumble_default") is True:
                m.data["rumble"] = True
        if "big_points" not in m.data:             # a match with marks from before the setting (2026-12-24) keeps the tab
            m.data["big_points"] = (bool(m.data.get("winners"))
                                    or win.app.load_settings().get("big_points_default", True) is not False)

    def _build(self, win, m, players):
        self.rp_start = None
        self.rp_k = None
        self.setWindowTitle(f"Review & score – match {m.mid} – {APP_NAME}")
        self.setWindowIcon(win.windowIcon())
        fit_size(self, 1500, 900)
        self.scores = m.scores()
        # header
        # three tidy rows (the user 2026-11-29): the match and its setup / the view toggles / the actions. Each row
        # still wraps on a narrow window.
        hdr = QWidget()
        hv = QVBoxLayout(hdr)
        hv.setContentsMargins(0, 0, 0, 0)
        hv.setSpacing(2)
        rows = []
        for _ in range(3):
            rw_ = QWidget()
            rows.append(FlowLayout(rw_))
            hv.addWidget(rw_)
        hl1, hl2, hl3 = rows
        # the top bar holds only what is used while cutting and scoring; what is set once per match (name, teams,
        # who serves, 3rd set, ending, scoreboard style, camera 2) is in Match setup (the user 2026-11-29)
        self.titlelbl = QLabel()
        hl1.addWidget(self.titlelbl)
        self.setupbtn = QPushButton("⚙ Match setup")
        self.setupbtn.setToolTip("Match name, teams and players, what was played, the final score, match start, camera 2. "
                                 "How the video looks is in Before rendering (Render scored video)")
        self.setupbtn.setFocusPolicy(Qt.NoFocus)
        self.setupbtn.clicked.connect(lambda: self.open_setup())
        hl1.addWidget(self.setupbtn)
        tip = ("Team 1 = the team at the NEAR end (closest to the camera) on the FIRST point of the match; Team 2 = the "
               "far end. They keep these numbers after changing ends. Key 1 = Team 1, key 2 = Team 2.")
        self.teamlbl = QLabel()
        self.teamlbl.setToolTip(th(tip))
        hl1.addWidget(self.teamlbl)
        self.nA = QLineEdit("" if m.data["names"][0] in ("Team 1", "TEAM A") else m.data["names"][0])
        self.nB = QLineEdit("" if m.data["names"][1] in ("Team 2", "TEAM B") else m.data["names"][1])
        for e in (self.nA, self.nB):
            e.setMinimumWidth(160)
        # names as "Player/Partner" (the serve marker splits on "/"); Tab goes Team 1 -> Team 2
        self.nA.setPlaceholderText("Name1/Name2")
        self.nB.setPlaceholderText("Name3/Name4")
        self.fs = QComboBox()
        self.fs.addItems(["Team 1", "Team 2"])
        self.fs.setCurrentIndex(int(m.data.get("first_server", 0)))
        self.fs.setFocusPolicy(Qt.ClickFocus)
        self.mtb = QCheckBox("3rd set = 10-pt tiebreak")
        self.mtb.setChecked(m.data.get("match_tb", True) is not False)
        self.mtb.setFocusPolicy(Qt.NoFocus)
        self.guesses = QCheckBox("Show the app's guesses")
        self.guesses.setToolTip("Off: you mark every point yourself with 1 / 2 (the score uses only your marks). "
                                "On: the Suggested column shows the app's guess, unmarked points count as the guess, "
                                "and Enter confirms one.")
        self.guesses.setChecked(bool(m.data.get("show_guesses", False)))
        self.boxchk = QCheckBox("Scoreboard on video")
        self.boxchk.setToolTip("Shows the score box the scored video will have, for the current point")
        self.boxchk.setChecked(True)
        self.boxchk.setFocusPolicy(Qt.NoFocus)
        self.boxchk.toggled.connect(lambda _: self.draw())
        self.rawchk = QCheckBox(f"Scoring view (+{SCORING_TAIL:.0f} s after each point)")
        self.rawchk.setToolTip("Plays each point from the full recording and keeps going 3 s past the cut, then pauses "
                               "until you mark it (Space keeps playing if the point isn't over). "
                               "Off: plays the points-only video, exactly as cut.")
        self.rawchk.setFocusPolicy(Qt.NoFocus)
        self.guesses.setFocusPolicy(Qt.NoFocus)
        hl2.addWidget(self.guesses)
        self.focuschk = QCheckBox("Only points to check")
        self.focuschk.setToolTip("Shows only the points worth a look (unmarked, flagged in the Check column, or where the "
                                 "score stops being settled), in match "
                                 "order. ← / → and marking move through just these. When you reach the end, → looks "
                                 "again in case your marks made other guesses uncertain. Untick to see every point.")
        self.focuschk.setFocusPolicy(Qt.NoFocus)
        self.focus = None                                  # snapshot of the points to check while the filter is on
        # the user 2026-12-04: "Scoring view" and "only maybe-long" go (the full recording is always used; the step
        # line replaces the maybe-long shortcut), "Scoreboard on video" became Match setup's Scoreboard: None.
        # The boxes stay as hidden objects so their settings still drive the code.
        self.boxchk.setVisible(False)
        self.rawchk.setVisible(False)
        self.focuschk.setVisible(False)                    # the step line's "Only these" button drives it
        self.prevchk = QCheckBox("Preview cuts")
        self.prevchk.setToolTip("Plays each point exactly as the rendered video will (no lead-in, no extra seconds after "
                                "the cut) and rolls straight into the next point, skipping 'not a point' clips. "
                                "[ start 1 s earlier, Shift+[ start 1 s later, ] end 1 s later, Shift+] end 1 s earlier; "
                                "each replays the change.")
        self.prevchk.setFocusPolicy(Qt.NoFocus)
        hl2.addWidget(self.prevchk)
        # how long clips play in Preview cuts (the user 2026-12-11, long rallies): whole, or just the start and the end
        # with the middle fast (4x, no sound) or skipped; clips of EDGE_MIN s or less always play whole
        self.edgebox = QComboBox()
        for k, v in (("whole", "Whole clips"), ("fast", "Start + end, fast middle"), ("edges", "Start + end only")):
            self.edgebox.addItem(v, k)
        self.edgebox.setCurrentIndex(max(0, self.edgebox.findData(
            win.app.load_settings().get("preview_edges", "whole"))))
        self.edgebox.setToolTip(f"For checking where clips start and end: long clips play their first and last "
                                f"{self.EDGE_S:g} s at normal speed, the middle at 4× (sound off) or not at all. Clips "
                                f"of {self.EDGE_MIN:g} s or less play whole.")
        self.edgebox.setFocusPolicy(Qt.NoFocus)
        self.edgebox.activated.connect(lambda _: win.app.save_settings({"preview_edges": self.edgebox.currentData()}))
        hl2.addWidget(self.edgebox)
        self._edge_fast = False
        self.longchk = QCheckBox("only maybe-long")
        self.longchk.setToolTip("Preview just the clips that may run on after the point is over (striped on the timeline: "
                                "the part after the last racket hit). A short list to check, not a verdict: about 1 in 3 "
                                "really is long, and it finds about half of the long ones.")
        self.longchk.setFocusPolicy(Qt.NoFocus)
        self.longchk.toggled.connect(self._long_only)
        self.longchk.setVisible(False)
        # the step line (the user 2026-12-04): step 1 score the points worth a check, step 2 watch the video as it will
        # be, then render; it says where you are and offers the next action
        self.stepbar = QFrame()
        self.stepbar.setObjectName("stepbar")
        sbl = QHBoxLayout(self.stepbar)
        sbl.setContentsMargins(10, 4, 6, 4)
        self.steplbl = QLabel()
        self.steplbl.setWordWrap(True)
        sbl.addWidget(self.steplbl, 1)
        self.stepchk = QCheckBox("Show only these")   # a tick box: clearly on / off (the user 2026-12-04)
        self.stepchk.setFocusPolicy(Qt.NoFocus)
        self.stepchk.setToolTip("Show only the points worth a check in the list; ← / → and marking move through just "
                                "these")
        self.stepchk.toggled.connect(self.focuschk.setChecked)
        sbl.addWidget(self.stepchk)
        self.stepfix = QPushButton()            # what clears the current point (the user 2026-12-04: K was a secret)
        self.stepfix.setFocusPolicy(Qt.NoFocus)
        self.stepfix.clicked.connect(self._step_fix)
        sbl.addWidget(self.stepfix)
        self.stepbtn = QPushButton()
        self.stepbtn.setFocusPolicy(Qt.NoFocus)
        self.stepbtn.clicked.connect(self._step_action)
        sbl.addWidget(self.stepbtn)
        hv.addWidget(self.stepbar)
        self.endbox = QComboBox()
        for key, label in type(m).ENDINGS.items():
            self.endbox.addItem(label, key)
        self.endbox.setCurrentIndex(max(0, self.endbox.findData(m.data.get("ending", "walkoff"))))
        self.endbox.setToolTip("How the scored video ends after the last point")
        self.endbox.setFocusPolicy(Qt.ClickFocus)
        self.endbox.activated.connect(lambda _: (self.m.setup({"ending": self.endbox.currentData()}),
                                                 self.tree.setFocus()))
        self.findbtn = QPushButton("Find missing point…")
        self.findbtn.setToolTip("Watch the raw footage between the previous point and this one, then add the point the cut missed: "
                                "Add point here, or A, at its serve (F).")
        self.findbtn.setFocusPolicy(Qt.NoFocus)
        self.findbtn.clicked.connect(lambda: self.find_missing() if self._finding is None else self.stop_finding())
        self.nextgapbtn = QPushButton("Next gap")      # these two only while finding (_find_ui)
        self.nextgapbtn.setToolTip("The point isn't here: try the next longest gap in this game (F)")
        self.nextgapbtn.clicked.connect(self.find_missing)
        self.addbtn = QPushButton("Add point here")
        self.addbtn.setToolTip("Just before the missed serve: the point is added from here (A)")
        self.addbtn.setStyleSheet("QPushButton { font-weight:600; border:2px solid #f59e0b; }")
        self.addbtn.clicked.connect(self.add_found)
        for b in (self.nextgapbtn, self.addbtn):
            b.setFocusPolicy(Qt.NoFocus)
            b.setVisible(False)
        self.xbtn = QPushButton("Not a point")
        self.xbtn.setToolTip("This clip isn't a point (warm-up, a let, a fault): out of the score and the video (X). "
                             "It stays in the list, crossed out, so you can put it back.")
        self.xbtn.setFocusPolicy(Qt.NoFocus)
        self.xbtn.setMinimumWidth(self.xbtn.sizeHint().width())
        self.xbtn.clicked.connect(self._x_button)
        hl3.addWidget(self.xbtn)
        hl3.addWidget(self.findbtn)
        hl3.addWidget(self.nextgapbtn)
        hl3.addWidget(self.addbtn)
        self.ptbtn = QPushButton("This point ▾")
        self.ptbtn.setToolTip("Everything else you can do with this point. Right-clicking a point in the list gives the same.")
        self.ptbtn.setFocusPolicy(Qt.NoFocus)
        self.ptbtn.clicked.connect(lambda: self.point_menu(self.ptbtn.mapToGlobal(QPoint(0, self.ptbtn.height() + 2))))
        hl3.addWidget(self.ptbtn)
        # what goes on the video: up here with the rest (the user 2026-12-30 couldn't find them beside the volume)
        for txt, tip, f in (("+ Text", "Words over the video from this moment", self.add_text),
                            ("+ Meme", "A meme, GIF or picture over the video from this moment", self.add_picture),
                            ("+ Slo-mo", self.SLOMO_TIP, self.slomo_key)):
            b = QPushButton(txt)
            b.setToolTip(tip)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, f=f: f())
            hl3.addWidget(b)
        self.slobtn = b
        self.cam2btn = QPushButton("Camera 2…")
        self.cam2btn.setToolTip("Show the second camera (other end of the court) at the same moment. "
                                "The first time, pick its footage; the app lines it up by sound.")
        self.cam2btn.setFocusPolicy(Qt.NoFocus)
        self.cam2btn.clicked.connect(self.toggle_cam2)
        self.srvbtn = QPushButton("Who serves…")
        self.srvbtn.setToolTip("Which player serves first for each team: the scoreboard then puts the ball beside "
                               "the server and follows the doubles rotation.")
        self.srvbtn.setFocusPolicy(Qt.NoFocus)
        self.srvbtn.clicked.connect(self.servers_dialog)
        self.rmbtn = QPushButton("Remove this added point")
        self.rmbtn.setToolTip("Undo a point you added with Find missing point (only shows on those points).")
        self.rmbtn.setFocusPolicy(Qt.NoFocus)
        self.rmbtn.clicked.connect(self.remove_added)
        self.rmbtn.setVisible(False)
        hl3.addWidget(self.rmbtn)
        self.pbtn = QPushButton("Players")
        self.pbtn.setVisible(bool(m.players))
        self.pbtn.setFocusPolicy(Qt.NoFocus)
        self.pbtn.clicked.connect(self.open_players)
        self.sbtn = QPushButton("Guess winners again")
        self.sbtn.setToolTip("The cut already guessed who won each point (the Suggested column). This works the guesses "
                             "out again from the ball, the serves and the score rules, e.g. after naming the players. "
                             "Your own marks are never changed; Enter accepts a guess.")
        self.sbtn.setFocusPolicy(Qt.NoFocus)
        self.sbtn.setVisible((SRC / "suggest_winners.py").exists())
        self.sbtn.clicked.connect(self.suggest)
        hb = QPushButton("?")
        hb.setToolTip("Quick start: keys, who Team 1 / Team 2 are, how to score (F1)")
        hb.setFixedWidth(30)
        hb.setFocusPolicy(Qt.NoFocus)
        hb.clicked.connect(lambda: show_quick_start(self, "3"))
        hl1.addWidget(hb)
        self.rbtn = QPushButton("Render scored video")
        self.rbtn.setFocusPolicy(Qt.NoFocus)
        self.rbtn.clicked.connect(self.render)
        hl3.addWidget(self.rbtn)
        self.undobtn = QPushButton("↶ Undo")
        self.undobtn.setFocusPolicy(Qt.NoFocus)
        self.undobtn.clicked.connect(lambda: self.undo())
        hl3.addWidget(self.undobtn)
        self.redobtn = QPushButton("↷ Redo")
        self.redobtn.setFocusPolicy(Qt.NoFocus)
        self.redobtn.clicked.connect(lambda: self.undo(redo=True))
        hl3.addWidget(self.redobtn)
        for ks, f in ((QKeySequence.Undo, lambda: self.undo()), (QKeySequence.Redo, lambda: self.undo(redo=True)),
                      (QKeySequence("Ctrl+Shift+Z"), lambda: self.undo(redo=True))):
            sc_ = QShortcut(ks, self)
            sc_.setContext(Qt.WindowShortcut)
            sc_.activated.connect(f)
        self.status = QLabel()          # until the video panel exists; then the banner over the video (below)
        self.playout = QPushButton("Play scored video")
        self.playout.setVisible(False)
        self.playout.setFocusPolicy(Qt.NoFocus)
        self.playout.clicked.connect(lambda: play_file(m.final_file()))
        hl3.addWidget(self.playout)
        if getattr(m, "end_note", None):          # the last serve from the Quick questions was just applied
            n_, m.end_note = m.end_note, None
            self.status.setText(th(f"{n_} clip{'s' if n_ != 1 else ''} after the last serve you picked "
                                   f"{'are' if n_ != 1 else 'is'} left out. ⚙ Match setup → <b>Change end…</b> changes that."))
        if getattr(m, "warning", ""):
            self.status.setText(th(f"<span style='color:#c4314b'>⚠ {esc(m.warning)}</span>"))
        self._build_setup()
        # left: video + replay panel + now bar
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.vp = VideoPanel(self, time_fn=self._time_text)
        self.vp.btn.clicked.disconnect()        # Preview cuts: the button does what Space does (2026-12-29)
        self.vp.btn.clicked.connect(lambda: self.space_key() if self.preview else self.vp.toggle())
        _st = self.status.text()
        self.status = StatusBanner(self.vp)      # messages float over the video: no strip above it (2026-12-09)
        if _st:
            self.status.setText(_st)
        self.raw_file = ROOT / "work" / m.mid / f"match_{m.mid}.mp4"   # the full recording (raw times)
        self._stop_at = None
        self.preview = False                 # "Preview cuts": play exactly the rendered clips, back to back
        self._finding = self._fcands = None
        self._hold = False                   # preview: after a [ / ] replay, stop at the clip end (don't roll on)
        self._held_end = False               # preview: paused at a clip end by _hold; Space then goes on
        self.raw_mode = self.raw_file.exists()            # the full recording whenever it is on this PC
        self.vp.load(self.raw_file if self.raw_mode else m.video)
        self._boost_audio()
        self.vp.positionChanged.connect(self._pos)
        self.rawchk.setChecked(self.raw_mode)
        self.rawchk.setEnabled(self.raw_file.exists())
        if not self.raw_file.exists():
            self.rawchk.setToolTip("Needs the full recording, which isn't there any more: Library → More ▾ → Get the full recording back.")
        self.rawchk.toggled.connect(self.set_raw_mode)
        self.prevchk.setEnabled(self.raw_file.exists())
        self.prevchk.toggled.connect(self.set_preview)
        self.vp.view.clicked.connect(self._vclick)
        self.vp.view.boxClicked.connect(lambda: self.status.setText(th("The scoreboard's style is in <b>Before rendering</b> (Render "
                                                                      "scored video). Drag it to move it, drag its corner to resize it.")))
        self.vp.view.overlayMoved.connect(self._overlay_moved)
        self.vp.view.overlayDouble.connect(self._overlay_double)
        self.vp.view.overlayPicked.connect(lambda name: self.pick_text(int(name.split(":")[1]) if name else None))
        self.vp.view.overlayMenu.connect(lambda name, at: self.text_menu(int(name.split(":")[1]), at))
        self._tilt_data = None
        ll.addWidget(self.vp, 1)
        self.tline = RawTimeline(self)                   # the whole raw recording, with the cut points as blocks
        self.tline.seekRequested.connect(self._tl_seek)
        self.tline.edgeDragged.connect(self._tl_edge)
        self.tline.edgeMoving.connect(self._tl_edge_moving)
        self.vp.on_error = lambda s: self.status.setText(th(
            f"<span style='color:#c4314b'><b>This video can't be played</b></span> ({esc(s)}). Is its drive connected?"))
        self.tline.edgeGrabbed.connect(lambda: self.vp.player.pause())
        self.tline.textChanged.connect(self._text_moved)
        self.tline.textEdit.connect(self.edit_text)
        self.tline.clipEdit.connect(self.clip_round_trip)
        self.tline.textPicked.connect(lambda n: self.pick_text(n if n >= 0 else None))
        self.tline.textMenu.connect(self.text_menu)
        self.peekw = FramePeek(self)
        self.tline.hovered.connect(lambda t, g: self.peekw.peek(self.raw_file if self.raw_mode else None, t, g))
        self.tline.setVisible(self.raw_mode)
        ll.addWidget(self.tline)
        self.rp = QGroupBox("Slo-mo replay")
        rl = QHBoxLayout(self.rp)
        rl.addWidget(QLabel("Caption"))
        self.rptext = QLineEdit()
        self.rptext.setPlaceholderText("optional text")
        self.rptext.setMinimumWidth(220)
        rl.addWidget(self.rptext, 1)
        rl.addWidget(QLabel("Speed"))
        self.rpspeed = QComboBox()
        for v in ("0.5", "0.35", "0.25", "0.2"):
            self.rpspeed.addItem(v + "×", float(v))
        rl.addWidget(self.rpspeed)
        rl.addWidget(QLabel("Zoom"))
        self.rpzoom = QComboBox()
        for t, v in (("none", 1.0), ("1.5×", 1.5), ("2×", 2.0), ("3×", 3.0)):
            self.rpzoom.addItem(t, v)
        rl.addWidget(self.rpzoom)
        rl.addWidget(QLabel("Sound"))
        self.rpaudio = QComboBox()
        self.rpaudio.addItem("court sound, slowed", "slow")
        self.rpaudio.addItem("silent", "mute")
        rl.addWidget(self.rpaudio)
        for t, f in (("Preview", self.rp_preview), ("Delete", self.rp_delete), ("Done", self.rp_close)):
            b = QPushButton(t)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(f)
            rl.addWidget(b)
        self.rpnote = QLabel("Shift+click the video to set the zoom centre.")
        self.rpnote.setStyleSheet(th("color:#5a6578"))
        self.rpnote.setWordWrap(True)
        self.rpnote.setMaximumWidth(200)
        rl.addWidget(self.rpnote)
        self.rp.setVisible(False)
        self.rptext.editingFinished.connect(self.rp_update)
        self.rptext.returnPressed.connect(lambda: self.tree.setFocus())       # done typing: the keys score again (2026-12-29)
        for c in (self.rpspeed, self.rpzoom, self.rpaudio):
            c.setFocusPolicy(Qt.ClickFocus)
            c.activated.connect(lambda _: self.rp_update())
        ll.addWidget(self.rp)
        now = QFrame()
        now.setFrameShape(QFrame.StyledPanel)
        nl = QHBoxLayout(now)
        # point, score and suggestion stacked in one narrow column, so the keys get the rest (the user 2026-12-02)
        col = QVBoxLayout()
        col.setSpacing(2)
        nl.addLayout(col)
        self.curN = QLabel()
        col.addWidget(self.curN)
        # who won, for the mouse: the "far / near" lines are the buttons, so the keys keep their room (the user 2026-12-30: a
        # column of its own pushed the fourth group of keys out of sight)
        self.wonlay = QGridLayout()
        self.wonlay.setSpacing(3)
        self.wonlay.setContentsMargins(0, 1, 0, 1)
        self.wonbtns, self._won_order = [], (0, 1)        # wonbtns[k] = team k, wherever it stands
        for w in (0, 1):
            b = QPushButton()
            b.setFocusPolicy(Qt.NoFocus)
            b.setFixedWidth(150 if low_screen(win) else 185)
            b.clicked.connect(lambda _=False, w=w: self.mark(w))
            self.wonlay.addWidget(b, w, 0)
            self.wonbtns.append(b)
        (nl if low_screen(win) else col).addLayout(self.wonlay)      # a low screen: beside it, there is no height left
        self.curScore = QLabel()
        self.curScore.setStyleSheet(th("font-size:16pt; font-weight:600"))
        col.addWidget(self.curScore)
        self.curSug = QLabel()
        # these lines wrap instead of widening the window: with full player names the suggestion line used to push the
        # window past the screen, and the top bar's boxes slid away from where they were drawn (the user 2026-11-29)
        for lb in (self.curN, self.curScore, self.curSug):
            lb.setWordWrap(True)
            lb.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
            lb.setFixedWidth(185)                        # wraps: leaves the room to the keys (2026-12-09: was 240)
        col.addWidget(self.curSug)
        col.addStretch(1)
        def cell(k, d):
            return (f"<td style='padding:1px 3px 1px 10px; color:#1d2633' align='right'><b>{k}</b></td>"
                    f"<td style='padding:1px 3px; color:#5a6578'>{d}</td>")
        # short wording so three groups fit beside the point info (the user 2026-12-02); the full table is the tooltip
        # one column per kind of key (the user 2026-12-04: keys were filled in row by row, so "find a missed point"
        # sat under Who won); the first three fit beside the point info, all four show on hover / a wide window
        cols = [
            [("↑ / ↓", "far / near won"),
             (f"<span style='color:{TEAM_COL[0]}'>1</span> / <span style='color:{TEAM_COL[1]}'>2</span>", "Team 1 / 2 won"),
             ("Enter", "accept the guess"), ("U", "don't know"), ("X", "not a point"), ("Backspace", "clear point")],
            [("← / →", "prev / next point"), ("Shift ← / →", "game start / next game"),
             ("Space", "play / pause"), ("R", "replay point"), ("Ctrl ← / →", "back / ahead 5 s"),
             ("Ctrl ↑ / ↓", "faster / slower")],
            [("[ / ]", "clip starts earlier / ends later"), ("Shift [ / ]", "starts later / ends earlier"),
             ("Drag ↔", "trim the orange clip"), ("B / D", "point starts / ends here"),
             ("F, A", "find, add a missed point"), ("Del", "remove clicked meme / text")],
            [("C / Shift C", "next / prev to check"), ("K", "clear the note"), ("N", "new game here")],
        ]
        rows = [[c[r] if r < len(c) else ("", "") for c in cols] for r in range(max(len(c) for c in cols))]
        heads = ("Who won → next point", "Move & play", "Cuts & on the video", "Check the score")

        def table(n):                                 # the first n column groups
            head = "".join(f"<th colspan='2' align='left' style='padding:0 3px 3px 10px; color:#8a93a3; "
                           f"font-weight:600'>{h}</th>" for h in heads[:n])
            body = "".join("<tr>" + "".join(cell(k, d) if k else "<td colspan='2'></td>" for k, d in r[:n]) + "</tr>"
                           for r in rows if any(k for k, _ in r[:n]))
            more = ("" if n == len(heads) else f"<tr><td colspan='{2 * n}' style='padding:3px 4px 0 14px; "
                    f"color:#8a93a3'>More keys: hover here · F1 = all the help</td></tr>")
            # (the narrowest variant offered is 3 groups when the window allows; 2 / 1 only on a narrow window)
            return th("<table cellspacing='0'><tr>" + head + "</tr>" + body + more + "</table>")
        tabs = [table(n) for n in range(len(heads), 0, -1)]
        low = low_screen(win)
        if low:                                      # one line, so the window fits and the video gets the room
            tabs = [tabs[0], th("<span style='color:#5a6578'><b>Keys:</b> hover here · F1 = all the help</span>")]
        keys = KeysHelp(tabs, short=low)
        nl.addWidget(keys, 3)
        ll.addWidget(now)
        # right: point list
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["#", "Video · recording", "Score (server first): sets | games | points", "Won by", "Suggested", "Check ▾"])
        self.tree.setItemDelegateForColumn(2, HtmlDelegate(self.tree))
        self.tree.setStyleSheet(th("QTreeWidget::item:selected { background: #fde8a6; color: #1d2633; }"
                                "QTreeWidget::item:selected:!active { background: #fde8a6; color: #1d2633; }"))
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(0)              # the "missing point" lines are children of the row above them, so row i
        self.tree.setItemsExpandable(False)      # of the list stays point i everywhere (2026-12-29)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setAlternatingRowColors(True)
        for c, w in enumerate((52, 48, 190, 72, 96)):
            self.tree.setColumnWidth(c, w)
        self.tree.itemClicked.connect(lambda it, c: it.data(0, Qt.UserRole) is not None and
                                      self.go(it.data(0, Qt.UserRole)))
        self.tree.currentItemChanged.connect(lambda *_: QTimer.singleShot(0, self, self._keep_row))
        self.tree.itemDoubleClicked.connect(self._dbl)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._list_menu)
        self.tree.headerItem().setText(3, "Won by ▾")
        self.tree.headerItem().setToolTip(3, "Click to show only the points one team won (or not decided / not a point)")
        self.tree.header().setSectionsClickable(True)
        self.tree.header().sectionClicked.connect(self._won_menu)
        self.countl = QLabel()
        self.countl.setWordWrap(True)             # a longer line pushed the divider, and an edge held then jumped by seconds (2026-12-29)
        self.countl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.countl.setStyleSheet(th("color:#5a6578; padding:3px 6px"))
        self._fill_rows()
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        # game chips: top right, beside the buttons, one row per set (the user 2026-12-04: the space was empty)
        self.chips = QWidget()
        chl = QVBoxLayout(self.chips)
        chl.setContentsMargins(0, 0, 4, 0)
        chl.setSpacing(3)
        self.chips.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Maximum)
        self._chip_key = None
        rl.addWidget(self.tree, 1)
        rl.addWidget(self.countl)
        sp.addWidget(right)
        sp.setSizes([1000, 500])
        self.split = sp
        central = QWidget()
        cl = QVBoxLayout(central)
        top = QWidget()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        lc = QWidget()
        lcl = QVBoxLayout(lc)
        lcl.setContentsMargins(0, 0, 0, 0)
        lcl.addWidget(hdr)
        tl.addWidget(lc, 1)
        tl.addWidget(self.chips, 0, Qt.AlignTop | Qt.AlignRight)
        cl.addWidget(top)
        if low:                                      # across the window: beside the game chips it wrapped to six lines
            cl.addWidget(hl3.parentWidget())
            cl.addWidget(self.stepbar)
            self.teamlbl.hide()                      # the who-won buttons name the teams
            self.vp.view.setMinimumHeight(140)
            cl.setContentsMargins(6, 3, 6, 3)
            cl.setSpacing(3)
            nl.setContentsMargins(9, 3, 9, 3)
            now.setMaximumHeight(104)
            self.tree.setColumnHidden(1, True)       # the times: who won matters more
        cl.addWidget(sp, 1)
        self.setCentralWidget(central)
        # setup fields
        for e in (self.nA, self.nB):
            e.editingFinished.connect(self.setup)
            e.returnPressed.connect(self.tree.setFocus)
            e.setFocusPolicy(Qt.ClickFocus)
        self.fs.activated.connect(lambda _: self.setup())
        self.mtb.toggled.connect(lambda _: self.setup())
        self.guesses.toggled.connect(lambda _: self.setup())
        self.focuschk.toggled.connect(self.set_focus)
        self.focuschk.toggled.connect(lambda on: (self.stepchk.blockSignals(True), self.stepchk.setChecked(on),
                                                  self.stepchk.blockSignals(False)))
        # keys: read straight from the keyboard (an application-wide event filter) whatever widget has the focus, so
        # the point list / slider / video can't swallow the arrows. A text box being edited keeps its own typing.
        K = Qt.Key
        self._keys = {
            (K.Key_1, False): lambda: self.mark(0), (K.Key_2, False): lambda: self.mark(1),
            (K.Key_Up, False): lambda: self.mark_end("far"), (K.Key_Down, False): lambda: self.mark_end("near"),
            (K.Key_X, False): self.x_key, (K.Key_U, False): lambda: self.mark("?"),
            (K.Key_Backspace, False): lambda: self.mark(None), (K.Key_Delete, False): self.delete_key,
            (K.Key_Return, False): self.accept_suggestion, (K.Key_Enter, False): self.accept_suggestion,
            (K.Key_N, False): self.toggle_game_start, (K.Key_K, False): self.clear_key,
            (K.Key_C, False): lambda: self.next_check(1), (K.Key_C, True): lambda: self.next_check(-1),
            (K.Key_Right, False): lambda: self.step(1), (K.Key_Left, False): lambda: self.step(-1),
            (K.Key_Left, True): lambda: self.go_game(-1), (K.Key_Right, True): lambda: self.go_game(1),
            (K.Key_Space, False): self.space_key, (K.Key_R, False): self.replay_key,
            (K.Key_F, False): self.find_missing, (K.Key_A, False): self.add_found,
            (K.Key_B, False): lambda: self.mark_here("start"), (K.Key_D, False): lambda: self.mark_here("end"),
            (K.Key_BracketLeft, False): lambda: self.adjust_clip(-1.0, 0.0),     # [ start 1 s earlier
            (K.Key_BraceLeft, True): lambda: self.adjust_clip(1.0, 0.0),         # Shift+[ start 1 s later
            (K.Key_BracketRight, False): lambda: self.adjust_clip(0.0, 1.0),     # ] end 1 s later
            (K.Key_BraceRight, True): lambda: self.adjust_clip(0.0, -1.0),       # Shift+] end 1 s earlier
            (K.Key_F1, False): lambda: show_quick_start(self, "3"),
        }
        # keys only for what is done all the time; the rest are buttons and the This point menu (the user 2026-12-30). A key
        # that went says where its job is now, instead of doing nothing
        tp = "<b>This point ▾</b> → "
        for ks, shift, name, now_ in (
                ((K.Key_E,), False, "E", "<b>←</b> goes back one point"),
                ((K.Key_PageUp, K.Key_PageDown), False, "Page Up / Down", "<b>Shift+← / →</b> goes from game to game"),
                ((K.Key_Greater, K.Key_Less, K.Key_Period, K.Key_Comma), True, "&lt; / &gt;", "<b>Ctrl+↑ / ↓</b> plays faster / slower"),
                ((K.Key_Question,), False, "?", "<b>F1</b> opens the help"), ((K.Key_Question,), True, "?", "<b>F1</b> opens the help"),
                ((K.Key_T,), False, "T", "<b>+ Text</b> above the video"), ((K.Key_G,), False, "G", "<b>+ Meme</b> above the video"),
                ((K.Key_S,), False, "S", "<b>+ Slo-mo</b> above the video"),
                ((K.Key_J,), False, "J", tp + "Join with the next point"), ((K.Key_P,), False, "P", tp + "New scoreboard here…"),
                ((K.Key_M,), False, "M", "<b>Find missing point…</b> adds a point, <b>X</b> takes one out"), ((K.Key_V,), False, "V", tp + "Camera 2…"),
                ((K.Key_X,), True, "Shift+X", tp + "Keep in the video, not a point"),
                ((K.Key_1, K.Key_2, K.Key_Exclam, K.Key_At), True, "Shift+1 / 2", tp + "Who won the missing point")):
            for k_ in ks:
                self._keys[(k_, shift)] = lambda name=name, now_=now_: self.status.setText(th(f"{name} isn't a key any more: {now_}."))
        QApplication.instance().installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(2000)
        self.draw()
        self.go(0, play=False)
        self.tree.setFocus()
        if m.data.get("refind"):
            QTimer.singleShot(1500, self._refind_again)
        elif m.players and (players or not (m.data.get("player_names") or m.data.get("players_asked"))):
            QTimer.singleShot(300, self.open_players if players else self._first_names)

    def _first_names(self):
        """An unnamed match opens: the names from the Quick questions are used when each one was found again on the
        followed players and nobody changed partners; else the Players window asks (with what was found filled in)."""
        try:
            ok = self.win.app.quick.names_for(self.m.mid)[2] and len(self.m.video_lineups()) == 1
            if ok:
                d = PlayersDialog(self)
                ok = d.quick_ok
                if ok:
                    d.save()
                    self.status.setText(th("Players named from your quick answers. Change them any time: "
                                           "⚙ Match setup → Players."))
                d.done(0)
                d.deleteLater()
        except Exception as ex:  # noqa: BLE001
            log_event(f"quick names not used: {ex}")
            ok = False
        if not ok:
            self.open_players()
            if not self.m.data.get("player_names") and not self.m.data.get("players_asked"):
                self.m.data["players_asked"] = True      # closed without names: not at every opening, Players is there
                self.m.save()

    # ---- Match setup (set once per match)
    def _build_setup(self):
        m = self.m
        d = self.setup_dlg = QDialog(self)
        d.setWindowTitle("Match setup")
        # the user 2026-12-21: it grew taller than his screen and couldn't be made shorter. The form scrolls; Done
        # stays at the bottom.
        outer = QVBoxLayout(d)
        outer.setContentsMargins(0, 0, 0, 8)
        scroll = self._setup_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = self._setup_inner = QWidget()
        form = QFormLayout(inner)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)
        try:
            import app as appmod
            kinds = appmod.past_kinds()
            self._date = appmod.match_date(m.mid)
            start_title = appmod.match_title(m.mid)
        except Exception:  # noqa: BLE001
            kinds, self._date, start_title = ["Doubles"], "", m.mid
        if re.fullmatch(r"GoPro recording \d+|\d+", start_title or ""):
            start_title = ""
        self.kindbox = QComboBox()
        self.kindbox.setEditable(True)
        self.kindbox.addItems(kinds)
        # the type is the part before " – " of an automatic name; a name without one (the user's own, e.g. "Mixed
        # Sunday Madness") is not a type (the user 2026-12-06: Match type showed the match's name)
        kind = m.data.get("kind") or (start_title.split(" – ")[0] if " – " in (start_title or "") else "")
        if kind and kind == (m.data.get("title") or start_title):
            kind = ""
        if kind:
            self.kindbox.setCurrentText(kind)
        self.kindbox.setToolTip("e.g. Mixed 8.5 Doubles. Types you used before are in the list.")
        form.addRow("Match type", self.kindbox)
        self.titleed = QLineEdit(m.data.get("title") or start_title)
        self.titleed.setMinimumWidth(380)
        self.titleed.setToolTip("Shown in the Library and used to name the scored video. Fills itself in from the type, "
                                "the teams and the day until you type your own.")
        form.addRow("Match name", self.titleed)
        try:
            fixed = bool((json.loads((m.out / "app_job.json").read_text(encoding="utf-8")) or {}).get("title_fixed"))
        except (OSError, ValueError, AttributeError):
            fixed = False
        self._title_auto = m.data.get("title_auto", not (m.data.get("title") or fixed))
        self.titleed.textEdited.connect(lambda _: setattr(self, "_title_auto", False))
        self.titleed.editingFinished.connect(self._save_title)
        self.kindbox.currentTextChanged.connect(lambda _: self._auto_title())
        self.nA.setPlaceholderText("Name1/Name2")
        self.nB.setPlaceholderText("Name3/Name4")
        # 2026-12-23: Match setup = the facts about the match. With players found, who is who comes from the court
        # picture (Players), so the team and serves-first rows give way to one "Who's who" row under From the video;
        # the look of the video (scoreboard, mark, ending, speed, straighten) is in Before rendering.
        single = lambda: m.data.get("format") == "singles" or (not m.data.get("format") and "singles" in self.kindbox.currentText().lower())
        self.lued = LineupsEditor(self._save_lineups, singles=single())
        self.lued.set_rows(m.lineups_told())
        self.kindbox.currentTextChanged.connect(lambda _: self.lued.set_singles(single()))
        form.addRow("Who played", self.lued)
        self.setsed = SetsEditor(self._save_sets)
        self.setsed.set_from(m.data)
        form.addRow("What was played", self.setsed)
        self._sets_label(form)
        # the final score as remembered (optional, the user 2026-12-02): a mismatch points at the games to look at
        self.memed = QLineEdit()
        self.memed.setPlaceholderText("optional, e.g. 7-5 6-2")
        mem = m.data.get("remembered") or []
        self.memed.setText(" ".join(f"{a}-{b}" for a, b in mem))
        self.memed.editingFinished.connect(self._save_remembered)
        self.memnote = QLabel()
        self.memnote.setWordWrap(True)
        mrow = QVBoxLayout()
        mrow.addWidget(self.memed)
        mrow.addWidget(self.memnote)
        form.addRow("Final score you remember", mrow)
        self._mem_note()
        if not m.players:                      # no court picture: the teams and the first server are typed here
            form.addRow("Team 1 – near end at the 1st point (key 1)", self.nA)
            form.addRow("Team 2 – far end at the 1st point (key 2)", self.nB)
            QWidget.setTabOrder(self.nA, self.nB)
            row = QHBoxLayout()
            row.addWidget(self.fs)
            row.addWidget(self.srvbtn)
            row.addStretch(1)
            form.addRow("Serves first", row)
        fh = QLabel(th("<b>From the video</b>"))
        fh.setStyleSheet(th("color:#5a6578; margin-top:10px"))
        form.addRow(fh)
        if m.players:
            for e in (self.nA, self.nB):
                e.setReadOnly(True)
                e.setToolTip("Made from the player names. To change or swap them, use Players.")
            self.pbtn.setText("Players…")
            self.whoslbl = QLabel()
            self.whoslbl.setWordWrap(True)
            wr = QHBoxLayout()
            wr.addWidget(self.whoslbl, 1)
            wr.addWidget(self.pbtn)
            form.addRow("Who's who", wr)
        self.startlbl = QLabel()
        self.startlbl.setWordWrap(True)
        stb = QPushButton("Change start…" if self._end_on() else "Change…")
        stb.setToolTip("Pick another first point. The match is cut again from there")
        stb.clicked.connect(self._open_start_picker)
        sr0 = QHBoxLayout()
        sr0.addWidget(self.startlbl, 1)
        sr0.addWidget(stb)
        if self._end_on():                     # was a button above the video (the user 2026-12-29: it belongs here)
            enb = QPushButton("Change end…")
            enb.setToolTip("Leave out clips played after the match was over (a set for fun, practice). Nothing is cut again")
            enb.clicked.connect(lambda: (self.setup_dlg.close(), MatchEndDialog(self).exec()))
            sr0.addWidget(enb)
        form.addRow("Match start and end" if self._end_on() else "Match start", sr0)
        c2 = QHBoxLayout()
        c2.addWidget(self.cam2btn)
        c2.addStretch(1)
        form.addRow("Camera 2", c2)
        self._setup_facts()
        # "Guess winners again" lives here (the user 2026-12-04: rarely needed, so out of the top bar, with the why)
        # the user 2026-12-21: the long why is a tooltip now, Match setup had grown taller than the screen
        why = ("<p>Rarely needed. The cut already guessed who won every point, and the guesses follow your marks as "
               "you score. Run it again when what the guesses are built on has changed:</p>"
               "<p>• you named the players or fixed Team 1 / Team 2 or who serves,<br>"
               "• you added or removed points, or moved clip ends a lot,<br>"
               "• the guesses look wrong in a whole stretch (e.g. the ends seem swapped).</p>"
               "<p>Takes about 5-10 seconds. Your own marks never change, but many guesses can (a third of them on "
               "one match), so the points to check may change too.</p>")
        self.sbtn.setToolTip(why)
        gw = QHBoxLayout()
        gw.addWidget(self.sbtn)
        gwn = QLabel(th("<span style='color:#5a6578'>Rarely needed (point at the button for when).</span>"))
        gwn.setToolTip(why)
        gw.addWidget(gwn)
        gw.addStretch(1)
        form.addRow("Guesses", gw)
        from scoreboard_overlay import STYLES, DEFAULT_STYLE
        self.stylebox = QComboBox()
        for k, v in STYLES.items():
            self.stylebox.addItem(v["label"], k)
        self.stylebox.addItem("None (no scoreboard)", "none")
        self.stylebox.setCurrentIndex(max(0, self.stylebox.findData(m.data.get("board_style") or DEFAULT_STYLE)))
        self.stylebox.setToolTip("The look of the score box in the scored video (it changes on the video here too)")
        self.stylebox.activated.connect(lambda _: self._set_style())
        self.stylepv = QLabel()
        sr = QVBoxLayout()
        sr.addWidget(self.stylebox)
        # break / set / match point tab under the scoreboard (the user 2026-12-11): on unless turned off here
        self.bigchk = QCheckBox(BIG_TAB)
        self.bigchk.setChecked(m.data.get("big_points", True) is not False)
        self.bigchk.setToolTip(BIG_TIP + " (on the video here and in the scored video)")
        self.bigchk.setFocusPolicy(Qt.ClickFocus)
        self.bigchk.toggled.connect(self._set_big_points)
        sr.addWidget(self.bigchk)
        sr.addWidget(self.stylepv)
        # the Bweh mark in the corner of the scored video (the user 2026-12-02); a new match starts with the last choice
        self.wmbox = QComboBox()
        for k, v in self.m.WATERMARKS.items():
            self.wmbox.addItem(v, k)
        cur = m.data.get("watermark") or self.win.app.load_settings().get("watermark_default", "off")
        self.wmbox.setCurrentIndex(max(0, self.wmbox.findData(cur)))
        self.wmbox.setToolTip("The bweh mark (heartbeat line + ball) in a corner of the scored video. Top right sits "
                              "level with the scoreboard, away from the play.")
        self.wmbox.activated.connect(lambda _: self._set_watermark())
        wmr = QHBoxLayout()
        wmr.addWidget(self.wmbox)
        wmp = QLabel()
        wmf = SRC / "brand" / "watermark.png"
        if wmf.exists():
            wmp.setPixmap(QPixmap(str(wmf)).scaledToHeight(30, Qt.SmoothTransformation))
        wmr.addWidget(wmp)
        wmr.addStretch(1)
        # Final video speed (the user 2026-12-21): a small table, the funny name, the speed, and plain fact
        spg = QGridLayout()
        spg.setHorizontalSpacing(18)
        spg.setVerticalSpacing(2)
        for c, t in enumerate(("", "Speed", "Shortens video by")):
            if t:
                hl_ = QLabel(th(f"<span style='color:#5a6578'>{t}</span>"))
                spg.addWidget(hl_, 0, c)
        self.spgroup = QButtonGroup(self)
        self.sprows = []
        for r, (v, name) in enumerate(self.m.SPEEDS, start=1):
            rb = QRadioButton(name)
            rb.setFocusPolicy(Qt.ClickFocus)
            self.spgroup.addButton(rb, r - 1)
            cut = QLabel()
            spg.addWidget(rb, r, 0)
            spg.addWidget(QLabel(_spd(v)), r, 1)
            spg.addWidget(cut, r, 2)
            self.sprows.append((v, rb, cut))
        spg.setColumnStretch(3, 1)
        self.spgroup.idClicked.connect(lambda i: self._set_video_speed(self.m.SPEEDS[i][0]))
        spw = QWidget()
        spw.setLayout(spg)
        spw.setToolTip("Plays the whole scored video a little faster, sound at its normal pitch. Listen to the "
                       "result and pick what looks right to you.")
        self._show_video_speed()
        # the user 2026-12-06: "what is Reset positions? I have no idea what that button is for"
        rpos = QPushButton("Move back to the usual places")
        rpos.setToolTip("Put the scoreboard and the Bweh mark back in their usual places (they can be dragged on the "
                        "video; new matches start where you last left them)")

        def _reset_pos():
            with self.m.undo_group("reset positions"):
                self.m.reset_layout()
            self._box_key = None
            self._mark_key = None
            self.draw()
            self.status.setText("Scoreboard and Bweh mark back in their usual places.")
        rpos.clicked.connect(_reset_pos)
        self._reset_pos = _reset_pos
        bb = QPushButton("Done")
        bb.clicked.connect(d.close)
        bbr = QHBoxLayout()
        bbr.setContentsMargins(12, 0, 12, 0)
        bbr.addWidget(bb)
        outer.addLayout(bbr)
        self._style_preview()
        self._show_title()

    def _sets_label(self, form=None):
        """Several line-ups (the user 2026-12-06: What was played seemed beside the point there): each line-up has a
        scoreboard of its own, scored this way, and its typed score decides how far it went."""
        form = form or getattr(self, "_setup_form", None)
        self._setup_form = form
        lb = form.labelForField(self.setsed) if form else None
        if lb is None:
            return
        many = len({json.dumps(sorted(sorted(str(x).strip().lower() for x in t) for t in r.get("teams") or []))
                    for r in self.lued.get()}) > 1
        lb.setText("How each line-up\nwas played" if many else "What was played")
        self.setsed.setToolTip("Several line-ups: each gets its own scoreboard, scored this way; the scores typed in "
                               "Who played say how far each one went" if many else "")

    def _end_on(self):
        try:
            return bool(self.win.app.match_end_on())
        except Exception:  # noqa: BLE001
            return False

    def _open_start_picker(self):
        """The start picker, a window over this one (it was a tab of the main window until 2026-12-29)."""
        self.setup_dlg.close()
        self.win.open_start(self.m.mid, over=self)

    def _setup_facts(self):
        """Match setup's From the video rows: who is who and the match start (and end), as they stand now."""
        nm = self.names()
        if hasattr(self, "whoslbl"):
            fs = self.m.data.get("first_server")
            done = bool(self.m.data.get("player_names"))
            srv = f" · {nm[fs]} served first" if fs in (0, 1) else ""
            self.whoslbl.setText(th((f"<span style='color:#2e7d32'>✓</span> Team 1 {esc(nm[0])} (near end at the 1st "
                                     f"point), Team 2 {esc(nm[1])}{esc(srv)}") if done else
                                    "<span style='color:#b36b00'>Not named yet</span>: Players shows who is who"))
        if hasattr(self, "startlbl"):
            pts = self.m.points
            t0 = hms(pts[0][0]) if pts else "–"
            me = (self.m.data.get("match_end") or {}) if self._end_on() else {}
            t1 = me.get("t") if isinstance(me, dict) else None
            end = (f" to {hms(t1)}" if t1 else " to the end of the recording") if self._end_on() else ""
            self.startlbl.setText(th(f"first point at {t0}{end}"))

    def open_setup(self, focus=None):
        if not getattr(self, "_setup_sized", False):
            # the user 2026-12-06: a little shorter and wider at first (wider = the notes wrap onto fewer lines)
            self._setup_sized = True
            hint = self._setup_inner.sizeHint()
            scr = self.setup_dlg.screen().availableGeometry() if self.setup_dlg.screen() else None
            w = max(hint.width() + 30, 1300)
            h, own = hint.height() + 40, False
            try:                       # the user 2026-12-12: still too tall and skinny: his own size wins from now on
                sw, sh = (int(x) for x in str(self.win.app.load_settings().get("setup_size") or "").split(","))
                if sw >= 600 and sh >= 400:
                    w, h, own = sw, sh, True
            except (ValueError, AttributeError):
                pass
            if not getattr(self, "_setup_saves", False):
                self._setup_saves = True
                self.setup_dlg.finished.connect(self._save_setup_size)
            if scr is not None:
                w, h = min(w, scr.width() - 40), min(h, scr.height() - 60)
            self.setup_dlg.resize(w, h)
            if not own:
                fit_window(self.setup_dlg, self._setup_scroll)
        self._setup_facts()
        no_enter(self.setup_dlg)                       # Enter in the match name added a line-up row
        self.setup_dlg.show()
        self.setup_dlg.raise_()
        self.setup_dlg.activateWindow()
        (focus or self.titleed).setFocus()

    def _save_setup_size(self, *_):
        try:
            g = self.setup_dlg.size()
            self.win.app.save_settings({"setup_size": f"{g.width()},{g.height()}"})
        except Exception as ex:  # noqa: BLE001
            log_event(f"setup size not saved: {ex}")

    def _style_preview(self):
        try:
            from scoreboard_overlay import draw
            from scoring import State
            nm = [n.replace("*", "") for n in self.names()]
            nm[1] = nm[1].split("/")[0] + "*" + ("/" + "/".join(nm[1].split("/")[1:]) if "/" in nm[1] else "")
            if self.stylebox.currentData() == "none":
                self.stylepv.clear()
                return
            big = getattr(self, "bigchk", None) is None or self.bigchk.isChecked()
            self.stylepv.setPixmap(scoreboard_pixmap(self.stylebox.currentData(), tuple(nm), big))
        except Exception as ex:  # noqa: BLE001
            log_event(f"style preview failed: {ex}")

    def _set_big_points(self, on):
        self.m.setup({"big_points": bool(on)})
        self._box_key = None
        self._style_preview()
        self.draw()

    def _set_style(self):
        self.m.setup({"board_style": self.stylebox.currentData()})
        self._style_preview()
        self.draw()

    def _auto_title(self):
        if self._title_auto:
            from review import suggest_title
            self.titleed.setText(th(suggest_title(self.kindbox.currentText(), self.names(), self._date)))
        self._save_title()

    def _save_title(self):
        t = self.titleed.text().strip()
        self.m.setup({"title": t, "kind": self.kindbox.currentText().strip(), "title_auto": bool(self._title_auto)})
        self._show_title()

    def _show_title(self):
        t = self.titleed.text().strip() if hasattr(self, "titleed") else ""
        self.titlelbl.setText(th(f"<b style='font-size:13pt'>{esc(t or 'Match ' + self.m.mid)}</b>"))
        self.setWindowTitle(f"Review & score – {t or 'match ' + self.m.mid} – {APP_NAME}")
        nm = self.names()
        self.fs.setItemText(0, f"Team 1 ({nm[0]})")
        self.fs.setItemText(1, f"Team 2 ({nm[1]})")
        self.teamlbl.setText(th(f"<span style='color:{TEAM_COL[0]}'><b>1</b> {esc(nm[0])}</span>"
                             f" <span style='color:#5a6578'>vs</span> "
                             f"<span style='color:{TEAM_COL[1]}'><b>2</b> {esc(nm[1])}</span>"))

    # ---- straightened picture (scoring view: the raw recording, shown level like the finished video)
    def _tilt_at(self, t):
        if self._tilt_data is None:
            f = ROOT / "work" / self.m.mid / "straighten.json"
            try:
                self._tilt_data = json.loads(f.read_text()) if f.exists() else []
            except Exception:  # noqa: BLE001
                self._tilt_data = []
        try:
            import straighten
            st = straighten.style(self.m.mid)
        except Exception:  # noqa: BLE001
            return 0.0, 1.0
        for x in self._tilt_data:
            if x["from"] <= t < x["to"] and x.get("roll") and st != "off":
                deg = float(x["roll"])
                return deg, (straighten.zoom_for(deg) if st == "zoom" else 1.0)
        return 0.0, 1.0

    # ---- drawing
    def names(self):
        return [self.nA.text() or "Team 1", self.nB.text() or "Team 2"]

    def _draw_final(self, nm):
        try:
            fin = self.m.final()
        except Exception:  # noqa: BLE001
            fin = None
        it = self.final_item
        if not fin:
            it.setData(2, th(Qt.UserRole + 1), "")
            it.setText(3, "")
            return
        fc = pair_cols(self.m, max(0, len(self.m.points) - 1))
        sets = " ".join(f"<span style='color:{fc[0]}'>{a}</span>-<span style='color:{fc[1]}'>{b}</span>"
                        for a, b in fin["sets"])
        from scoring import match_winner
        mw = match_winner([tuple(x) for x in fin["sets"]])
        won = [1, 0] if mw == 0 else [0, 1] if mw == 1 else [0, 0]
        it.setData(2, th(Qt.UserRole + 1), th(("<b>" + sets + "</b>" if fin["over"] else sets + " (not finished)") +
                   (" <span style='color:#8a93a3'>(not settled)</span>" if fin["unsure"] else "")))
        it.setText(3, th((nm[0] if won[0] > won[1] else nm[1]) + " won" if fin["over"] else ""))
        it.setForeground(3, QBrush(QColor(th(fc[0] if won[0] > won[1] else fc[1]))))

    def draw(self):
        self._refresh_undo()
        if getattr(self, "_rescoring", False):   # the new score is on its way: only move the selection for now
            self._select_row()
            if hasattr(self, "tline"):           # ... and the clip with the handles, or a drag would trim the next point
                w = self.m.data.get("winners") or {}
                d = self.vp.player.duration() / 1000.0 if self.raw_mode else None
                self.tline.set_data(self.m.points, self.m.added, {int(k) for k in w if str(k).isdigit()}, self.cur, d or None)
            return
        self._draw()

    # caches review.Match fills while scoring; a background copy computes them and hands them back
    _SCORE_CACHES = ("_afs", "_base", "_calls_c", "_cue_cache", "_pair_map", "_pair_o", "_pair_tried", "_pair_wait", "_pair_was", "_sug_cache", "_guess_key", "_guess_val", "_pcol", "_pn",
                     "_resolve_alt", "_resolve_alt_nears", "last_alt_nears", "_resolve_key", "_resolve_val", "_scol", "_sf", "last_alt", "last_states",
                     "last_unsure", "_stale")

    def _rescore_async(self):
        """Work the score out on a copy of the match on a worker thread, then adopt its results (only if nothing
        changed in the meantime; otherwise go again with the newest marks)."""
        if getattr(self, "_rescoring", False):
            self._rescore_again = True
            return
        import copy
        m = self.m
        clone = copy.copy(m)
        clone.data = copy.deepcopy(m.data)
        for k in ("_cue_cache", "_sug_cache"):
            if isinstance(getattr(m, k, None), dict):
                setattr(clone, k, dict(getattr(m, k)))
        def now():                                   # what the score is worked out from (not how far it was watched)
            return json.dumps([{k: v for k, v in m.data.items() if k not in ("watched", "watched_at")}, m.points],
                              sort_keys=True, default=str)
        snap = now()
        self._rescoring, self._rescore_again = True, False

        def work():
            sc = clone.scores()
            clone.guesses() if clone.data.get("show_guesses") else None
            clone.seg_results()
            return sc

        def done(sc):
            self._rescoring = False
            if self.m is m and now() == snap:
                for k in self._SCORE_CACHES:
                    if hasattr(clone, k):
                        setattr(m, k, getattr(clone, k))
                self.scores = sc
            else:
                self.scores = self.m.scores() if not self._rescore_again else self.scores
            if self._rescore_again:
                self._rescore_again = False
                self._rescore_async()
                return
            self.draw()

        def fail(msg):
            self._rescoring = False
            log_event(f"background scoring failed: {msg}")
            self.scores = self.m.scores()
            self.draw()
        run_bg(work, done=done, fail=fail)

    def _draw(self):
        self._won = {}
        self._row_times()
        if hasattr(self, "rmbtn"):
            self.rmbtn.setVisible(self.cur in self.m.added)
        self._refresh_tl()
        nm = self.names()
        self._draw_final(nm)
        show = bool(self.m.data.get("show_guesses", False))
        self.tree.setColumnHidden(4, not show)
        reps = {r.get("point") for r in self.m.data.get("replays", []) or []}
        try:
            txt_pts = {j for _, _, pcs in self._text_spans() for j, _, _ in pcs}    # points with a text box (💬)
        except Exception:  # noqa: BLE001
            txt_pts = set()
        for i in range(len(self.m.points)):
            nm = list(self.m.names_at(i)) if self.m.seg_of(i)[0] else self.names()
            it = self.tree.topLevelItem(i)
            sc = self.scores[i] if i < len(self.scores) else None
            w = self.m.data["winners"].get(str(i))
            lab = sc["label"] if sc else ""
            ng = bool(sc and sc.get("new_game") and w != "x" and lab and not sc.get("unsure"))
            tmark = (" 💬" if i in txt_pts else "") + (" 🎞" if self.m.is_keep_clip(i) else "")
            if sc is not None and w == "x":
                sc["keep_clip"] = self.m.is_keep_clip(i)
            it.setText(0, th(("▶ " if ng else "") + f"{i + 1}" + (" 🎬" if i in reps else "") + tmark))
            it.setToolTip(0, th((f"first point of a game: {nm[sc['server']]} serve" +
                              (" (you marked it with N)" if sc.get("game_start_mark") else "")) if ng else ""))
            if sc and sc.get("seg_start"):
                k, sg_ = self.m.seg_of(i)
                it.setText(0, th("◆ " + it.text(0)))
                it.setToolTip(0, th(f"new scoreboard from here: {self.m.SEG_KINDS.get(sg_['kind'], sg_['kind'])}, "
                                 f"{sg_['names'][0]} (near) vs {sg_['names'][1]} (This point ▾ → New scoreboard here… changes it)"))
            if sc and sc.get("game_start_mark"):
                it.setText(0, th("N▶ " + f"{i + 1}" + (" 🎬" if i in reps else "") + tmark))
            it.setText(2, "")
            pc = pair_cols(self.m, i)
            it.setData(2, th(Qt.UserRole + 1), th(score_html(sc, cols=pc) if sc else ""))
            it.setToolTip(2, (th(f"{nm[sc['server']]} serving (server's score first)" if sc and "games" in sc else "")
                              + (f"\n? = not settled yet (an earlier point is unsure); it could also be "
                                 f"{_plain_score(sc['alt'])}" if sc and sc.get("unsure") and sc.get("alt") else "")))
            gw = w if w is not None else (sc["winner"] if sc and sc.get("suggested") else None)
            inf_ = sc.get("inferred") if (sc and w == "?") else None
            self._won[i] = ("x" if w == "x" else w if w in (0, 1) else inf_ if inf_ in (0, 1) else
                            "?" if w == "?" else gw if gw in (0, 1) else None, w is None)
            if w == "?":
                inf = sc.get("inferred") if sc else None
                it.setText(3, th(f"? → {nm[inf]}" if inf in (0, 1) else "? (not yet)"))
                it.setToolTip(3, th("you didn't see who won; the points after it decide it" if inf is None else
                              "you didn't see who won; the rest of the game says it must have been this team"))
            elif w is not None:
                it.setText(3, th(nm[0] if w == 0 else nm[1] if w == 1 else
                                 "kept clip" if self.m.is_keep_clip(i) else ""))
            else:
                it.setText(3, th(f"({nm[gw]}?)" if gw in (0, 1) else ""))
            if w != "?":
                it.setToolTip(3, th("the app's guess, used in the score until you press 1 / 2 / Enter" if w is None and gw in (0, 1) else ""))
            col3 = pc[w] if w in (0, 1) else pc[sc["inferred"]] if (w == "?" and sc and sc.get("inferred") in (0, 1)) else "#7d8796"
            it.setForeground(3, QBrush(QColor(th(col3))))
            gb = QBrush(QColor(th("#e8f0fb"))) if ng else QBrush()
            for c in (0, 1, 2):
                it.setBackground(c, gb)
            sg = self.m.suggestion(i)
            it.setText(4, th(f"{nm[sg[0]]} {round(sg[1] * 100)} %" if sg else ""))
            it.setForeground(4, QBrush(QColor(th("#7d8796" if not sg or sg[1] >= LOW_CONF else "#8a4b00"))))
            it.setBackground(4, QBrush(QColor(th("#ffe2b0"))) if sg and sg[1] < LOW_CONF else QBrush())
            it.setToolTip(4, th("low confidence: check this one" if sg and sg[1] < LOW_CONF else ""))
            flag = sc.get("flag") if sc else ""
            clr = note_text(sc.get("cleared")) if sc else ""
            why = (getattr(self.m, "check_why", None) or {}).get(i) if not flag and not clr else None
            pair = (getattr(self.m, "check_pair", None) or {}).get(i) if not flag and not clr and why is None else None
            it.setText(5, th(("⚠ " + short_note(flag)) if flag else ("✓ " + clr) if clr else
                             f"↳ check guess ({why + 1})" if why is not None else
                             f"↔ check pair ({pair + 1})" if pair is not None else ""))
            it.setToolTip(5, note_text(flag) or (f"You cleared this (K): {clr}. K again brings it back." if clr else
                                      f"Point {why + 1} has a point assumed missing before it, to make the score fit. "
                                      "If nothing is missing there, one of the guesses just before it is wrong: "
                                      "watch this one and mark who won (Enter if the guess is right)."
                                      if why is not None else
                                      f"This guess and point {pair + 1}'s are the least sure for each team in this "
                                      "game. A wrong guess is most often one point given to the wrong team, which "
                                      "the score can't catch: watch this one and mark who won (Enter if it's right)."
                                      if pair is not None else ""))
            it.setForeground(5, QBrush(QColor(th("#c4314b" if flag else "#8a4b00" if why is not None or pair is not None
                                                 else "#7d8796"))))
            f = it.font(0)
            f.setBold(i == self.cur)
            out_ = w == "x" and not self.m.is_keep_clip(i)      # out of the score and the video: grey and crossed out
            f.setStrikeOut(out_)
            for c in range(6):
                it.setFont(c, f)
            for c in (0, 1):
                it.setForeground(c, QBrush(QColor(th("#8a93a3"))) if out_ else QBrush())
            if out_ != (i in self._back_rows):
                if out_:
                    self._back_rows.add(i)
                    b = QPushButton("Put back")
                    b.setFocusPolicy(Qt.NoFocus)
                    b.setCursor(Qt.PointingHandCursor)
                    b.setToolTip("Not a point: out of the score and the video. Click to put it back.")
                    b.setStyleSheet(th("QPushButton { border:none; background:transparent; padding:0 4px; text-align:left; "
                                       f"text-decoration:underline; color:{TEAM_COL[0]}; }}"))
                    b.clicked.connect(lambda _=False, i=i: QTimer.singleShot(0, lambda: self._put_back(i)))
                    self.tree.setItemWidget(it, 3, b)
                else:
                    self._back_rows.discard(i)
                    self.tree.removeItemWidget(it, 3)
        if self.focus is not None:     # Show only these: points that became worth a check since it was ticked join the
            try:                       # list (the user 2026-12-11: a new missing point's "check guess" points didn't
                new = [k for k in self.to_check() if k not in set(self.focus)]      # show until re-ticked); fixed ones
                if new:                                                             # stay, so nothing vanishes mid-work
                    self.focus = sorted(set(self.focus) | set(new))
            except Exception as ex:  # noqa: BLE001
                log_event(f"focus refresh failed: {ex}")
        self._apply_focus()
        self._draw_chips()
        self._draw_steps()
        if not getattr(self, "_cols_fitted", False):
            self._fit_cols()
        sc = self.scores[self.cur] if self.cur < len(self.scores) else None
        self._update_box(sc)
        self.xbtn.setText("Put back" if self.cur in self._back_rows else "Not a point")
        self._draw_won(sc)
        self.curN.setText(th(f"Point <b>{self.cur + 1} / {len(self.m.points)}</b>"
                             "<span style='color:#5a6578'> · who won?</span>"))
        self.curScore.setText(th(score_html(sc, cols=pair_cols(self.m, self.cur)) if sc else "mark the earlier points first"))
        nm = list(self.m.names_at(self.cur)) if self.m.seg_of(self.cur)[0] else self.names()
        # the teams at the top follow the line-up of the point you're on (the user 2026-12-09: they always showed the
        # first line-up, so "1" / "2" were a guess in the later ones)
        try:
            tc = pair_cols(self.m, self.cur)
            self.teamlbl.setText(th(f"<span style='color:{tc[0]}'><b>1</b> {esc(nm[0])}</span>"
                                    f" <span style='color:#5a6578'>vs</span> "
                                    f"<span style='color:{tc[1]}'><b>2</b> {esc(nm[1])}</span>"))
        except Exception:  # noqa: BLE001
            pass
        sg = self.m.suggestion(self.cur) if show else None
        self.curSug.setText(th((f"<span style='color:{'#b36b00' if sg[1] < LOW_CONF else '#5a6578'}'>suggested: "
                             f"{esc(nm[sg[0]])} ({round(sg[1] * 100)} %){' – low confidence' if sg[1] < LOW_CONF else ''}"
                             f" · Enter accepts</span>") if sg else ""))
        if sc and sc.get("missing_before") and sc.get("missing_winner") not in (0, 1):
            # say what to do about it right here (the user 2026-12-02: Shift+1 / 2 wasn't written anywhere)
            n = sc["missing_before"]
            self.curSug.setText(th(self.curSug.text() + ("<br>" if self.curSug.text() else "") +
                                   f"<span style='color:#b36b00'>⚠ {n} point{'s' if n > 1 else ''} missing just "
                                   f"before this one? See the line above it in the list, or <b>F</b> = find it · "
                                   f"<b>K</b> = nothing missing</span>"))
        try:
            why = self.m.why(self.cur, nm)
        except Exception:  # noqa: BLE001
            why = []
        tip = th("<b>Why this guess</b><br>" + "<br>".join(esc(x) for x in why)) if why else ""
        self.curSug.setToolTip(tip)
        it_cur = self.tree.topLevelItem(self.cur) if self.cur < self.tree.topLevelItemCount() else None
        if it_cur is not None and tip:
            it_cur.setToolTip(4, tip)
        if show:
            left = len(self.to_check())
            self.curSug.setText(th(self.curSug.text() + (f"<br><span style='color:#5a6578'>{left} point{'s' if left != 1 else ''} "
                                f"left to check · C = next</span>" if left else
                                "<br><span style='color:#2e7d32'>nothing left to check</span>")))

    def _box_of(self, i, sc):
        """What the score box at point i shows: (state or None, names, earlier scoreboards)."""
        st = None
        sts = getattr(self.m, "last_states", None) or []
        if (self.m.data.get("board_style") != "none" and sc and i < len(sts) and not sc.get("unsure")
                and (sc.get("winner") != "x" or self.m.is_keep_clip(i))):
            st = sts[i]
        names = tuple(self.m.names_at(i) if self.m.seg_of(i)[0] else self.names())
        if st is None:
            return None, names, ()
        return st, tuple(self.m.serve_names(i, names, sts)), tuple(
            (tuple(n), tuple(tuple(v) for v in x), bool(getattr(x, "open", False))) for n, x in self.m.history_at(i))

    def _box_ahead(self):
        """Draw the next point's box in the background, so going there doesn't wait for it."""
        i = self.cur + 1
        if i < len(self.scores or []):
            st, names, hist = self._box_of(i, self.scores[i])
            if st is not None:
                run_bg(score_box, st, names, hist, self.m.data.get("board_style"), self.m.big_point(i, st))

    def _update_box(self, sc):
        st, cur_names, hist = self._box_of(self.cur, sc)
        style = self.m.data.get("board_style")
        fw, fh = self.vp.view.frame_size()
        key = (st, cur_names, hist, style, json.dumps(self.m.layout("board"), sort_keys=True), fw, fh,
               self.m.data.get("big_points", True))
        if key == getattr(self, "_box_key", None):
            return
        self._box_key = key
        try:
            if st is None:
                self.vp.view.set_box(None)
            else:
                img = score_box(st, cur_names, hist, style, self.m.big_point(self.cur, st))      # drawn at 2x
                self.vp.view.set_box(img, self.m.board_rect(fw, fh, img.width / 2, img.height / 2))
        except Exception as ex:  # noqa: BLE001  (a missing font must never break scoring)
            log_event(f"score box failed: {ex}")
            self.vp.view.set_box(None)
        self._update_mark()
        QTimer.singleShot(60, self, self._box_ahead)

    # ---- the Bweh mark and text boxes on the video (the user 2026-12-04)
    def _update_mark(self):
        fw, fh = self.vp.view.frame_size()
        key = (self.m.data.get("watermark"), json.dumps(self.m.layout("mark"), sort_keys=True), fw, fh)
        if key == getattr(self, "_mark_key", None):
            return
        self._mark_key = key
        try:
            from PIL import Image
            if getattr(self, "_wm_img", None) is None:
                self._wm_img = Image.open(SRC / "brand" / "watermark.png").convert("RGBA")
            im = self._wm_img
            r = self.m.mark_rect(fw, fh, im.width, im.height)
            self.vp.view.set_overlay("mark", im if r else None, r, z=3)
        except Exception as ex:  # noqa: BLE001
            log_event(f"mark overlay failed: {ex}")
            self.vp.view.set_overlay("mark", None)

    def _text_spans(self):
        """[(n, text box, [(point, raw a, raw b)])] (cached until the texts or the points change)."""
        key = (json.dumps(self.m.texts(), sort_keys=True), tuple(map(tuple, self.m.points)),
               tuple(self.m.kept_points()))
        if getattr(self, "_tspan_key", None) != key:
            self._tspan_key = key
            self._tspans = [(n, tx, self.m.text_pieces(tx)) for n, tx in enumerate(self.m.texts())]
        return self._tspans

    def _text_img(self, tx):
        """The text box picture at 2x (sharp when the window is big), cached by words and size."""
        c = getattr(self, "_timg", None)
        if c is None:
            c = self._timg = {}
        if len(c) > 60:
            c.clear()
        st = self.m.text_style(tx)
        k = (tx.get("text", ""), float(tx.get("s", 1.0)), tuple(sorted(st.items())))
        if k not in c:
            c[k] = self.m.text_png(k[0], 2.0 * k[1], st)
        return c[k]

    def _pic_frames(self, tx):
        """The frames of a meme or GIF, read (or fetched again) in the background; None until they are there."""
        c = getattr(self, "_pfr", None)
        if c is None:
            c = self._pfr = {}
            self._pic_sig = _Got(self)
            self._pic_sig.got.connect(self._pic_got)
        k = (tx["pic"], tuple(tx.get("cap") or ()))
        if k not in c:
            while len(c) > 8:                          # a moving one is some 50 MB
                c.pop(next(iter(c)))
            c[k] = None
            sig, folder, tx = self._pic_sig, self.m.pic_dir, dict(tx)

            def work():
                import pics
                try:
                    r, err = pics.show(folder, tx), ""
                except Exception as ex:  # noqa: BLE001
                    r, err = [], str(ex)
                try:
                    sig.got.emit((k, tx.get("name") or ""), r, err)
                except RuntimeError:                   # the window is closed
                    pass
            threading.Thread(target=work, daemon=True).start()
        return c[k]

    def _pic_got(self, what, fr, err):
        self._pfr[what[0]] = fr
        if err:
            log_event(f"picture not shown: {err}")
            self.status.setText(th(f"<span style='color:#c4314b'>The picture “{esc(what[1])}” can't be shown</span>: {esc(err)}."))
        self._update_texts()

    def _pic_tick(self):
        """A GIF moves smoother than the player reports its position."""
        if self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState and self.isVisible():
            self._update_texts()
        else:
            self._pic_timer.stop()

    def _update_texts(self, t=None):
        """Show the text boxes whose stretch holds the raw moment t (scoring view / Preview cuts only)."""
        t = self.vp.position() if t is None else t
        fw, fh = self.vp.view.frame_size()
        shown = set()
        if self.raw_mode:
            for n, tx, pieces in self._text_spans():
                # its start is kept to 0.01 s and the player stops on whole ms: just before the start counts as on it, or a new
                # one was not there where the video stood (2026-12-30)
                tt = next((max(a, t) for _, a, b in pieces if a - 0.02 <= t <= b), None)
                if tt is not None:
                    if tx.get("pic"):
                        if self._show_picture(n, tx, pieces, tt, fw, fh):
                            shown.add(f"text:{n}")
                        continue
                    img = self._text_img(tx)
                    self.vp.view.set_overlay(f"text:{n}", img, (float(tx.get("x", 0.3)) * fw, float(tx.get("y", 0.75)) * fh,
                                                               img.width / 2 * fh / 1080, img.height / 2 * fh / 1080), z=5)
                    shown.add(f"text:{n}")
        for name in list(self.vp.view.ovl):
            if name.startswith("text:") and name not in shown:
                self.vp.view.set_overlay(name, None)

    def _show_picture(self, n, tx, pieces, t, fw, fh):
        import pics
        fr = self._pic_frames(tx)
        if not fr:
            return False
        name, gone = f"text:{n}", 0.0
        for _, a, b in pieces:
            if a <= t <= b:
                gone += t - a
                break
            gone += b - a
        d = self.vp.view._odrag
        if d is not None and d["name"] == name:        # being dragged: it stays under the mouse
            return True
        im = fr[pics.at(fr, gone)][0]
        it = self.vp.view.ovl.get(name)
        same = it is not None and it.isVisible() and getattr(self, "_pic_on", {}).get(name) is im
        w, h = pics.size_in(tx, im, fw, fh)
        self.vp.view.set_overlay(name, "keep" if same else im, (float(tx.get("x", 0.3)) * fw, float(tx.get("y", 0.1)) * fh, w, h), z=5)
        self.vp.view.ovl[name].setToolTip("Drag to move it, drag its corner to resize it, double-click to change it, Delete or right-click to "
                                             "remove it")
        self.__dict__.setdefault("_pic_on", {})[name] = im
        if len(fr) > 1:
            if not hasattr(self, "_pic_timer"):
                self._pic_timer = QTimer(self, interval=40)
                self._pic_timer.timeout.connect(self._pic_tick)
            if not self._pic_timer.isActive():
                self._pic_timer.start()
        return True

    def _overlay_moved(self, name, x, y, ratio):
        if name in ("board", "mark"):
            with self.m.undo_group("scoreboard place" if name == "board" else "Bweh mark place"):
                L = self.m.layout(name)
                self.m.set_layout(name, x, y, float(L.get("s", 1.0)) * ratio)
            self._box_key = None
            self._mark_key = None
            self._update_box(self.scores[self.cur] if self.cur < len(self.scores or []) else None)
            self._update_mark()
            self.status.setText(th(("Scoreboard" if name == "board" else "Bweh mark") + " moved: the scored video puts "
                                   "it there too (and new matches start with it there). Render scored video → Move back to the usual places "
                                   "puts it back."))
        elif name.startswith("text:"):
            n = int(name.split(":")[1])
            txs = self.m.texts()
            if n < len(txs):
                txs[n].update(x=round(x, 5), y=round(y, 5), s=round(float(txs[n].get("s", 1.0)) * ratio, 4))
                with self.m.undo_group("text box"):
                    self.m.set_texts(txs)
                self._update_texts()
                self._refresh_tl()

    def _overlay_double(self, name):
        if name.startswith("text:"):
            self.edit_text(int(name.split(":")[1]))

    def _text_spot(self, what, dur):
        """(point, raw second, note) of a new text box or picture: exactly where the video is. Between two clips there is nothing
        of it in the finished video, so the video goes to the nearest clip first, before anything is asked, and the note says so
        (the user 2026-12-30: it has to go where the video is). None: said why not."""
        if not self.raw_mode:
            self.status.setText(f"{what} need the full recording" + (": switch it on first." if self.raw_file.exists() else
                                ", which isn't there any more: Library → More ▾ → Get the full recording back."))
            return None
        t, P = self.vp.position(), self.m.points
        kept = self.m.kept_points()
        if not kept:
            self.status.setText(f"{what} go on a point, and there is none in the video.")
            return None
        note = ""
        j = next((k for k in kept if P[k][0] - 0.01 <= t <= P[k][1]), None)
        if j is None:
            j = min(kept, key=lambda k: P[k][0] - t if t < P[k][0] else t - P[k][1])
            before = t < P[j][0]
            t = P[j][0] if before else max(P[j][0], P[j][1] - dur)
            note = (f"That moment isn't in the finished video, so this goes on the nearest clip: the "
                    f"{'start' if before else 'end'} of point {j + 1}. ")
        t = max(P[j][0], min(t, P[j][1] - 1.0))           # at least a second of it before the clip ends
        self.vp.seek(t, False)
        if note:
            self.status.setText(th(note))
        return j, t, note

    def _share(self, tx):
        """(x, y, w, h) of a text box or picture, as shares of the frame."""
        x, y = float(tx.get("x", 0.3)), float(tx.get("y", 0.5))
        if not tx.get("pic"):
            im = self._text_img(tx)
            return x, y, im.width / 2 / 1920, im.height / 2 / 1080
        w = float(tx.get("w", 0.25)) * float(tx.get("s", 1.0))
        try:
            from PIL import Image
            with Image.open(self.m.pic_dir / tx["pic"]) as im:
                return x, y, w, w * 1920 / 1080 * im.height / im.width
        except Exception:  # noqa: BLE001 (a film clip, or not fetched yet)
            return x, y, w, w * 1920 / 1080

    def _free_spot(self, txs, new, spots):
        """Puts the new text or picture at the first of the spots [(x, y)] where it covers nothing shown at the same time: two on
        top of each other looked like one (the user 2026-12-30). No free spot: the first."""
        busy = [self._share(tx) for tx in txs if float(tx.get("at", 0)) < new["at"] + new["dur"]
                and new["at"] < float(tx.get("at", 0)) + float(tx.get("dur", 0))]
        _, _, w, h = self._share(new)
        for x, y in spots:
            if x + w <= 1 and y + h <= 1 and all(x + w <= a or a + c <= x or y + h <= b or b + d <= y for a, b, c, d in busy):
                new.update(x=round(x, 5), y=round(y, 5))
                return

    SLOMO_TIP = "A slow-motion replay from this moment: click here where it starts, then again where it ends"
    PIC_S = 2.0                          # how long a new picture shows: a glance, not a stop

    def add_picture(self):
        """G (the owner 2026-12-30): a meme, GIF or picture over the video from this moment, 2 s by default, never past the
        end of its clip (into the next point) unless it is dragged longer."""
        was, at = self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState, self.vp.position()
        self.vp.player.pause()
        spot = self._text_spot("Memes and GIFs", self.PIC_S)
        if spot is None:
            return
        j, t, note = spot
        d = PictureDialog(self, self.m.pic_dir)
        ok = d.exec() and d.entry
        d.deleteLater()
        if not ok:
            self.vp.seek(at, was)
            self.status.setText("Nothing added.")
            return
        e = self.m.points[j][1]
        txs = self.m.texts()
        txs.append({"point": j, "at": round(t, 2), "dur": round(min(self.PIC_S, e - t), 2), "text": "",
                    "x": round(0.5 - d.entry["w"] / 2, 5), "y": 0.1, "s": 1.0, **d.entry})
        w = d.entry["w"]
        self._free_spot(txs[:-1], txs[-1], [(x, y) for y in (0.1, 0.45) for x in (0.5 - w / 2, 0.96 - w, 0.04)])
        with self.m.undo_group("picture"):
            self.m.set_texts(txs)
        log_event(f"picture at point {j + 1}")
        self.vp.seek(t, False)
        self._update_texts(t)
        self.draw()
        self.pick_text(len(txs) - 1)
        self.status.setText(th(f"{note}Added at point {j + 1}, for {txs[-1]['dur']:g} s. Drag it to place it, its corner to resize it. "
                               "Its bar under the timeline: drag the end for longer. <b>Delete</b> removes it."))

    def _edit_picture(self, n, txs):
        self.vp.player.pause()
        d = PictureDialog(self, self.m.pic_dir, txs[n])
        if d.exec() and d.entry:
            old = txs[n]
            new = {k: v for k, v in old.items() if k not in ("pic", "url", "name", "cap", "w")} | d.entry
            if d.entry["pic"] == old["pic"]:
                new["w"] = old.get("w", new["w"])
            else:
                new["s"] = 1.0
            txs[n] = new
            with self.m.undo_group("picture"):
                self.m.set_texts(txs)
            self._update_texts()
            self.draw()
        d.deleteLater()

    def add_text(self):
        """T (the user 2026-12-04): a text box over the video from this moment, 3 s of the video by default (drag
        its end on the text track for longer, across clips too). Drag it on the video to place it."""
        was, at = self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState, self.vp.position()
        self.vp.player.pause()
        spot = self._text_spot("Text boxes", 3.0)
        if spot is None:
            return
        j, t, note = spot
        try:
            st = {k: str(v) for k, v in json.loads(self.win.app.load_settings().get("text_style") or "{}").items()}
        except (ValueError, AttributeError):
            st = {}
        got = TextDialog.ask(self, "", st)
        if not got or not got[0]:
            self.vp.seek(at, was)
            self.status.setText("Nothing added.")
            return
        txt, st = got
        self.win.app.save_settings({"text_style": json.dumps(st)})
        img = self.m.text_png(txt, 1.0, st)
        fw = 1920
        x = max(0.0, 0.5 - img.width / fw / 2)
        txs = self.m.texts()
        txs.append({"point": j, "at": round(t, 2), "dur": round(min(3.0, self.m.points[j][1] - t), 2), "text": txt, "x": round(x, 5), "y": 0.72,
                    "s": 1.0, **st})
        self._free_spot(txs[:-1], txs[-1], [(x, y) for y in (0.72, 0.6, 0.48, 0.84, 0.36, 0.24)])
        with self.m.undo_group("text box"):
            self.m.set_texts(txs)
        log_event(f"text box at point {j + 1}")
        self.vp.seek(t, False)
        self._update_texts(t)
        self.draw()
        self.pick_text(len(txs) - 1)
        self.status.setText(th(f"{note}Text box added at point {j + 1}, for {txs[-1]['dur']:g} s. Drag it on the video to place it; on the text "
                               "track under the timeline, drag its end to show it longer, double-click to change it. "
                               "<b>Delete</b> removes it."))

    def edit_text(self, n):
        txs = self.m.texts()
        if not 0 <= n < len(txs):
            return
        if txs[n].get("pic"):
            return self._edit_picture(n, txs)
        got = TextDialog.ask(self, txs[n].get("text", ""), self.m.text_style(txs[n]), new=False)
        if got is None:
            return
        txt, st = got
        if not txt:
            return self.delete_text(n)
        txs[n] = {k: v for k, v in txs[n].items() if k not in ("font", "col", "bg")} | st | {"text": txt}
        self.win.app.save_settings({"text_style": json.dumps(st)})
        with self.m.undo_group("text box"):
            self.m.set_texts(txs)
        self._update_texts()
        self.draw()

    def pick_text(self, n):
        """Text box or picture n was clicked, on the video or its bar: framed in both places, and Delete removes it (the user
        2026-12-30: Delete left the picture and took the point out). None = none: Delete only says so, X is "not a point"."""
        if n is not None and not 0 <= n < len(self.m.texts()):
            n = None
        if n == getattr(self, "_tpick", None):
            return
        self._tpick = n
        self.vp.view.set_sel(None if n is None else f"text:{n}")
        self.tline.pick(n)

    def delete_key(self):
        n = getattr(self, "_tpick", None)
        if n is None:
            self.status.setText(th("<b>Delete</b> removes a text box or meme: click it first. To take this point out, press <b>X</b>."))
            return
        self.delete_text(n)

    def _list_menu(self, pos):
        """Right-click on a point in the list: it becomes the current point, and the This point menu opens there."""
        it = self.tree.itemAt(pos)
        i = it.data(0, Qt.UserRole) if it is not None else None
        if i is None:
            return
        if i != self.cur:
            self.go(i, play=False)
        self.point_menu(self.tree.viewport().mapToGlobal(pos))

    def point_menu(self, at):
        """What is done to a point now and then, in one place instead of a key each (the user 2026-12-30)."""
        if not self.m.points:
            return
        i, m = self.cur, self.m
        sc = self.scores[i] if i < len(self.scores or []) else None
        mn = QMenu(self)
        mn.setToolTipsVisible(True)
        playing = self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        self.vp.player.pause()                       # the video waits: it ran on into the next clip, which then got the X

        def run(f):
            if self.cur != i:
                self.go(i, play=False)
            f()

        def add(text, f, tip="", on=None, to=mn):
            a = to.addAction(text)
            a.setToolTip(tip)
            if on is not None:
                a.setCheckable(True)
                a.setChecked(bool(on))
            a.triggered.connect(lambda _=False: QTimer.singleShot(0, self, lambda: run(f)))     # the menu is gone before a question opens
            return a
        kept = m.is_keep_clip(i)
        add(("Put back as a point" if i in self._back_rows else "Not a point") + "\tX", self._x_button if i in self._back_rows else self.x_key,
            "A warm-up, a let, a fault: out of the score and the video")
        add("Keep in the video, not a point", self.keep_key, "A funny moment or a chat: it stays in the video, the score skips it", kept)
        add("Don't know who won\tU", lambda: self.mark("?"), "The rest of the game settles it", m.data["winners"].get(str(i)) == "?")
        add("Clear who won\tBackspace", lambda: self.mark(None))
        mn.addSeparator()
        add("Join with the next point", self.join_next, "The cut split one rally in two").setEnabled(i < len(m.points) - 1)
        if i in m.added:
            add("Remove this added point", self.remove_added)
        mn.addSeparator()
        add("New game starts here\tN", self.toggle_game_start, "You can see the other team serving", i in set(m.data.get("game_starts") or []))
        add("New scoreboard here…", self.segment_dialog, "Partners changed, or a tiebreak to wrap up: a fresh scoreboard from this point. "
            "The earlier result shrinks under the live box")
        if sc and sc.get("missing_before"):
            nm = list(m.names_at(i)) if m.seg_of(i)[0] else self.names()
            sb = mn.addMenu("Who won the missing point")
            sb.setToolTipsVisible(True)
            for w in (0, 1):
                add(str(nm[w]).replace("&", "&&"), lambda w=w: self.missing_key(w),
                    "A point just before this one was played while the camera was off", sc.get("missing_winner") == w, sb)
        mn.addSeparator()
        add("Camera 2…", self.toggle_cam2, "The other end of the court at the same moment")
        mn.exec(at)
        if playing:
            self.vp.player.play()
        mn.deleteLater()

    def text_menu(self, n, at):
        """Right-click on a text box or picture, on the video or its bar."""
        if not 0 <= n < len(self.m.texts()):
            return
        self.pick_text(n)
        mn = QMenu(self)
        mn.addAction("Change…", lambda: self.edit_text(n))
        mn.addAction("Delete\tDel", lambda: self.delete_text(n))
        mn.exec(at)
        mn.deleteLater()

    def delete_text(self, n):
        txs = self.m.texts()
        if not 0 <= n < len(txs):
            return
        self.pick_text(None)
        gone = txs.pop(n)
        with self.m.undo_group("delete text box"):
            self.m.set_texts(txs)
        self._update_texts()
        self.draw()
        what = f"Picture “{gone.get('name', '')[:40]}”" if gone.get("pic") else f"Text box “{gone.get('text', '')[:40]}”"
        self.status.setText(th(f"{esc(what)} deleted (Ctrl+Z brings it back)."))

    def _text_moved(self, n, raw_t, dur):
        """Dragged on the text track: a new start (raw second) and / or length (seconds of the video)."""
        txs = self.m.texts()
        if not 0 <= n < len(txs):
            return
        kept = self.m.kept_points()
        j = next((k for k in kept if self.m.points[k][0] - 0.01 <= raw_t <= self.m.points[k][1] + 0.01), None)
        if j is None:
            j = next((k for k in kept if self.m.points[k][0] >= raw_t), kept[-1] if kept else 0)
            raw_t = self.m.points[j][0]
        txs[n].update(point=j, at=round(raw_t, 2), dur=round(dur, 1))
        with self.m.undo_group("text box"):
            self.m.set_texts(txs)
        self._update_texts()
        self.draw()

    def _select_row(self, scroll=True):
        it = self.tree.topLevelItem(self.cur)
        old = getattr(self, "_guest", None)
        if old is not None and old != self.cur:
            self._guest = None
            self._apply_focus()
        if it and it.isHidden():               # a jump to a clip the list leaves out just now (Show only these, a
            self._guest = self.cur             # filter): its row shows while you're on it, or nothing was yellow (2026-12-30)
            self._apply_focus()
        if it:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(it)
            self.tree.blockSignals(False)
            if scroll:
                self.tree.scrollToItem(it, QAbstractItemView.PositionAtCenter)

    def _keep_row(self):
        """The yellow row is the point the keys mark, always: a right click, Home / End or a digit moved only the yellow
        (2026-12-29)."""
        if QApplication.mouseButtons() != Qt.NoButton:      # a click under way: it picks its row when it's let go
            QTimer.singleShot(60, self, self._keep_row)
            return
        it = self.tree.topLevelItem(self.cur)
        if it is not None and not it.isHidden() and self.tree.currentItem() is not it:
            self._select_row(scroll=False)

    # ---- navigation / marking
    @staticmethod
    def _people_groups(rows):
        out = []
        for r in rows or []:
            ppl = frozenset(" ".join(str(x).lower().split()) for t in r.get("teams") or [] for x in t if str(x).strip())
            if ppl and (not out or out[-1] != ppl):
                out.append(ppl)
        return out

    def _save_lineups(self, rows):
        """Match setup's Who played changed: save it (one undo step), its scores become the final score you remember,
        and when the number of line-ups with different people no longer fits the players found, find them again."""
        old = self.m.lineups_told()
        self._sets_label()
        if rows == old:
            return
        with self.m.undo_group("who played"):
            self.m.data["lineups"] = rows
            mem = [list(x) for r in rows for x in r.get("sets") or []]
            if mem:
                self.m.data["remembered"] = mem
                self.memed.setText(" ".join(f"{a}-{b}" for a, b in mem))
            self.m.save()
        self.scores = self.m.scores()
        self.draw()
        self._mem_note()
        have = len((self.m.players or {}).get("lineups") or []) or 1
        want = len(self._people_groups(rows)) or 1
        if want != have:
            self._refind_players()

    def _refind_again(self):
        """Bweh was closed while it looked for the players: once more, unless it's still at it for a closed window."""
        if self.isVisible() and self.m.mid not in _REFINDING and self.m.data.get("refind"):
            self._refind_players()

    def _refind_players(self):
        """Players found again for the line-ups (players.py, a few minutes in the background). The old player numbers
        no longer hold, so their names, Team 1 / 2 and the scoreboards made from them are cleared; the names come back
        from the Who played rows in the Players window."""
        if getattr(self, "_refinding", False) or os.environ.get("BWEH_NO_REFIND") == "1":
            return
        self._refinding = True
        _REFINDING.add(self.m.mid)
        if not self.m.data.get("refind"):            # until it's done: closing Bweh meanwhile starts it again next time
            self.m.data["refind"] = True
            self.m.save()
        self.status.setText(th("Finding who is who again for these line-ups (a few minutes; keep working)…"))
        self._refind_sig = _Done(self)
        self._refind_sig.done.connect(self._refind_done)
        mid, sig = self.m.mid, self._refind_sig

        def work():
            env = dict(os.environ, PLAYERS_OVERWRITE="1", PYTHONIOENCODING="utf-8")
            try:
                p = self.win.app.tied(subprocess.Popen([console_python(), str(Path(__file__).resolve().parent / "players.py"), mid],   # not pythonw: its ffmpeg calls would each open a console window (2026-12-09)
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
                                          encoding="utf-8", errors="replace", env=env, cwd=str(Path(__file__).resolve().parent),
                                          creationflags=0x08000000 if sys.platform == "win32" else 0))
                err = p.communicate()[1]                # tied: ends with Bweh, else it changed the player numbers unseen
                msg = "" if p.returncode == 0 else (err or "failed")[-300:]
            except Exception as ex:  # noqa: BLE001
                msg = str(ex) or "failed"
            try:
                sig.done.emit(msg)
            except RuntimeError:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _refind_done(self, err):
        """The window may have been closed, or closed and opened again, meanwhile: its copy of the match is old then, and
        saving it wrote old marks over newer ones (2026-12-29). The window that is open now takes the result."""
        self._refinding = False
        mid = self.m.mid
        _REFINDING.discard(mid)
        live = self.win.reviews.get(mid)
        if live is not None and live is not self:
            live._refind_done(err)
            return
        if live is None:
            if err:
                log_event(f"players again failed: {err}")
                m = self.win.app.get_match(mid)
                m.data.pop("refind", None)
                m.save()
                return
            self._clear_found(self.win.app.get_match(mid))
            self.win.status_msg(f"{self.win.app.match_title(mid)}: players found again. Name them when you open it.")
            return
        if err:
            log_event(f"players again failed: {err}")
            self.m.data.pop("refind", None)
            self.m.save()
            self.status.setText(th("Couldn't find the players again. If it keeps happening, use Help → Report a problem."))
            return
        self._clear_found(self.m)
        self.scores = self.m.scores()
        self.draw()
        n = len((self.m.players or {}).get("lineups") or []) or 1
        self.status.setText(th(f"Players found again: {n} line-up{'s' if n > 1 else ''}. Name them in Players."))
        QTimer.singleShot(300, self.open_players)

    @staticmethod
    def _clear_found(m):
        """The names, Team 1 / 2 and scoreboards that hung on the old player numbers."""
        with m.undo_group("players found again"):
            for k in ("player_names", "team_order", "auto_segments_made", "refind"):
                m.data.pop(k, None)
            m.data["segments"] = [x for x in m.data.get("segments") or [] if not x.get("auto")]
            m.load_players()
            m.save()

    def _boost_audio(self):
        """A very quiet recording (audio_boost.py): play its sound levelled louder. Measured once per recording in the
        background (~2 min the first time); the window works as usual meanwhile."""
        if not self.raw_mode or os.environ.get("BWEH_AUDIO_BOOST") == "0":
            return
        import audio_boost
        p = audio_boost.ready(self.raw_file)
        if p:
            self.vp.use_audio(p)
            return
        if audio_boost.decided(self.raw_file) or getattr(self, "_boosting", False):
            return
        self._boosting = True
        self._boost_sig = _Done(self)
        self._boost_sig.done.connect(self._boost_done)
        raw, sig = self.raw_file, self._boost_sig

        def work():
            try:
                r = audio_boost.ensure(raw)
            except Exception:  # noqa: BLE001
                r = None
            try:
                sig.done.emit(str(r or ""))
            except RuntimeError:                       # the window was closed meanwhile
                pass
        threading.Thread(target=work, daemon=True).start()

    def _boost_done(self, p):
        self._boosting = False
        if p and self.raw_mode:
            self.vp.use_audio(p)
            self.status.setText(th("This recording's sound is very quiet: it now plays levelled louder."))

    def set_raw_mode(self, on):
        if not on and getattr(self, "preview", False):
            self.prevchk.blockSignals(True)
            self.prevchk.setChecked(False)
            self.prevchk.blockSignals(False)
            self.preview = False
        self.raw_mode = bool(on) and self.raw_file.exists()
        self.m.data["scoring_view"] = bool(on)
        self.m.save()
        cur = self.cur
        self.vp.load(self.raw_file if self.raw_mode else self.m.video)
        self._boost_audio()
        self.cur = cur
        if hasattr(self, "tline"):
            self.tline.setVisible(self.raw_mode)
        s, e = self.m.points[cur]
        t = max(0.0, s - self._lead()) if self.raw_mode else self.m.offsets[cur] + 0.05
        self._stop_at = e + self._tail() if self.raw_mode else None
        self.vp._pending = (int(t * 1000), False)       # applied once the new file has loaded
        self.draw()

    def _time_text(self, t):
        if not getattr(self, "raw_mode", False):
            return hms(t)
        where, k = self._where(t)
        if where == "in":
            return f"point {k + 1}: {t - self.m.points[k][0]:+.1f} s · {hms(t, True)}"
        if k == 0:
            return f"before point 1 · {hms(t, True)}"
        if k >= len(self.m.points):
            return f"after the last point · {hms(t, True)}"
        return f"between points {k} and {k + 1} · {hms(t, True)}"

    def space_key(self):
        """Space: pause / play. In the scoring view, playing on after the automatic pause keeps going (the point
        wasn't over when the cut ended). While previewing cuts the clip end still applies."""
        if self.preview and self._held_end:          # paused at a nudged clip's end: carry on to the next point
            self._held_end = False
            self._preview_next()
            return
        if not self.preview:
            self._stop_at = None
        elif getattr(self, "_finding", None) is not None:
            end = self.m.gap(self._finding)[1]
            if self.vp.position() >= end:                # the search has played to the gap's end: on with the points
                self.go(self.cur)
                return
            self._stop_at = end + 1.0
        elif self._stop_at is None and 0 <= self.vp.position() - self.m.points[self.cur][1] < 1.0 and \
                self.vp.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState and \
                not any(self.m.in_video(k) for k in range(self.cur + 1, len(self.m.points))):
            self.status.setText("That was the last clip.")
            return
        self.vp.toggle()

    def _lead(self):
        return 0.0 if self.preview else SCORING_LEAD

    def _tail(self):
        return 0.0 if self.preview else SCORING_TAIL

    def set_preview(self, on):
        """Preview cuts: the raw footage played clip by clip exactly as the render will cut it."""
        self.preview = bool(on)
        if on:
            self._pv_back = False
        log_event(f"preview cuts {'on' if on else 'off'}")
        self.m.edit_context = "watching" if self.preview else "scoring"     # for the cut edits log
        if self.preview and not self.raw_mode:
            self.rawchk.setChecked(True)          # previewing needs the full recording (set_raw_mode reloads it)
        if self.preview and not self.m.in_video(self.cur):
            kept = [k for k in range(len(self.m.points)) if self.m.in_video(k)]     # start from the next kept clip (or the last)
            self.go(next((k for k in kept if k > self.cur), kept[-1] if kept else self.cur), play=True)
            return
        self.go(self.cur, play=self.preview)

    def clip_round_trip(self):
        """For mouse users (the user 2026-12-11): in Preview cuts, a double-click on the timeline opens the current clip
        in the raw view, where its edges can be dragged (with the footage around it); a double-click again or Esc goes
        back to Preview cuts, which replays the clip. ([ / ] do the same from the keyboard without leaving.)"""
        if self.preview:
            self._pv_back = True
            self.prevchk.setChecked(False)
            self.go(self.cur, play=False)
            self.status.setText(th(f"Point {self.cur + 1} in the full recording: drag the clip's edges, then "
                                   "double-click the timeline or press Esc to go back to Preview cuts."))
        elif getattr(self, "_pv_back", False):
            self._pv_back = False
            self.prevchk.setChecked(True)              # Preview cuts plays from the current (just fixed) clip

    def _long_ok(self, j):
        return not (getattr(self, "longchk", None) and self.longchk.isChecked()) or j in self.m.maybe_long()

    def _long_only(self, on):
        if on:
            n = len(self.m.maybe_long())
            if not n:
                self.status.setText("No clip looks long: nothing to preview.")
                self.longchk.blockSignals(True)
                self.longchk.setChecked(False)
                self.longchk.blockSignals(False)
                return
            self.status.setText(th(f"Previewing the {n} clips that may run long. Shift+] ends one 1 s earlier; → goes on."))
            if not self.prevchk.isChecked():
                self.prevchk.setChecked(True)
            if not self._long_ok(self.cur):
                self._preview_next()

    EDGE_S, EDGE_MIN = 4.0, 8.0

    def _edges(self, t):
        """Preview cuts with "Start + end": the middle of a long clip at 4x (sound off) or skipped."""
        mode = self.edgebox.currentData() if hasattr(self, "edgebox") else "whole"
        mid = None
        if mode != "whole" and 0 <= self.cur < len(self.m.points) and not self._hold:
            s, e = self.m.points[self.cur]
            if e - s > self.EDGE_MIN:
                mid = (s + self.EDGE_S, e - self.EDGE_S)
        inside = mid is not None and mid[0] <= t < mid[1]
        if inside and mode == "edges":
            key = (self.cur, self.m.points[self.cur][0])
            if getattr(self, "_edge_skipped", None) != key:     # once per clip: a seek back into the middle stays
                self._edge_skipped = key
                self.vp.seek(mid[1], True)
            return
        if inside != self._edge_fast:
            self._edge_fast = inside
            self.vp.fast(inside)

    def _preview_next(self):
        """End of a clip while previewing: on to the next clip the render keeps (skips 'not a point')."""
        if 0 <= self.cur < len(self.m.points) and self.vp.position() >= self.m.points[self.cur][1] - 0.8:
            self._note_watched(self.cur)          # played to its end (not a jump past a 'not a point' clip)
        w = self.m.data.get("winners", {})
        j = self.cur + 1
        while j < len(self.m.points) and (not self.m.in_video(j) or not self._long_ok(j)):
            j += 1
        if j >= len(self.m.points):
            self.vp.player.pause()
            return
        self.go(j, play=True)

    def _note_watched(self, i):
        """Step 2: how far the video has been watched in Preview cuts (the last clip played to its end)."""
        if self.m.note_watched(i):
            self.m.save()
            self._draw_steps()

    def _draw_steps(self):
        """The step line: 1 score the points worth a check, 2 watch the video as it will be, then render."""
        if not hasattr(self, "stepbar"):
            return
        n = len(self.to_check()) if self.scores else 0
        kept = self.m.kept_points()
        last = kept[-1] if kept else -1
        watched = self.m.watched_to()
        left_s = sum(self.m.points[k][1] - self.m.points[k][0] for k in kept if k > watched)      # what is left
        mins = max(1, round(left_s / 60))
        vid = self.m.final_file()
        import review
        rendered = review.final_fresh(self.m.mid, self.m.out)
        fix = ""
        if n:
            self._step = "check"
            chk = self.to_check()
            sc = self.scores[self.cur] if self.cur < len(self.scores or []) else {}
            here = ""
            if self.cur in chk:
                why = (getattr(self.m, "check_why", None) or {}).get(self.cur)
                if sc.get("missing_before") and sc.get("missing_winner") not in (0, 1) and sc.get("flag"):
                    here = (" <b>This point:</b> the serves only fit the score if a point was played just before it that "
                            "isn't in the list. Look for it (<b>F</b>), or say there's nothing there.")
                    fix = "Nothing missing (K)"
                elif sc.get("flag"):
                    here = (f" <b>This point:</b> {esc(note_text(sc['flag']))}. Fix what it points at, or if you've looked and "
                            "it's wrong, clear it.")
                    fix = "The note is wrong (K)"
                elif why is not None:
                    here = (f" <b>This point:</b> point {why + 1} needs a point assumed missing before it. If nothing "
                            "is missing there, one of the guesses just before it is wrong: mark who won here, or keep "
                            "the guess if it's right.")
                    fix = "Keep the guess (Enter)" if self.m.suggestion(self.cur) else ""
                elif (getattr(self.m, "check_pair", None) or {}).get(self.cur) is not None:
                    pr = self.m.check_pair[self.cur]
                    here = (f" <b>This point:</b> it and point {pr + 1} are the least sure guesses for each team in "
                            "this game, and a wrong guess is most often one point given to the wrong team. Mark who "
                            "won here, or keep the guess if it's right.")
                    fix = "Keep the guess (Enter)" if self.m.suggestion(self.cur) else ""
                elif self.m.data.get("winners", {}).get(str(self.cur)) is None:
                    here = " <b>This point:</b> the guess is unsure. Mark who won (1 / 2, ↑ / ↓), or keep the guess."
                    fix = "Keep the guess (Enter)" if self.m.suggestion(self.cur) else ""
                else:
                    here = (" <b>This point:</b> the score stops adding up here: an earlier mark or a missing point "
                            "is likely wrong (the Check column and the ? say more).")
            else:
                here = " <b>This point</b> isn't on the list: Next to check goes to the next one that is."
            txt = (f"<b>Step 1 of 2 · Score:</b> {n} point{'s' if n != 1 else ''} worth a check. A point leaves the "
                   f"list when you mark who won, keep the guess, or clear a Check note that's wrong.{here}")
            btn = "Next to check"
        elif watched < last:
            self._step = "watch"
            nxt = next((k for k in kept if k > watched), last)
            where = f", from point {nxt + 1}, the first one you haven't watched" if watched >= 0 or self.m.data.get("watched_at") else ""
            txt = (f"<b>Step 2 of 2 · Watch it:</b> the score is settled. Play the video as it will be (about {mins} "
                   f"min{where}) and fix what you see: Shift+] or drag an edge for a clip that runs on, 1 / 2 for a "
                   f"wrong winner.")
            btn = "Carry on watching" if where else "Start watching"
        elif self.m.render_status.startswith("rendering"):
            self._step = "making"
            pt = re.search(r"(\d+)/(\d+)", self.m.render_status)
            txt = ("<b>Making the video</b>" + (f": point {pt[1]} of {pt[2]}" if pt else "") + ". You can close this "
                   "window; keep Bweh open until it's done.")
            btn = ""
        elif not rendered:
            self._step = "render"
            txt = "<b>Ready:</b> scored and watched. Make the finished video."
            btn = "Render scored video"
        else:
            self._step = "done"
            txt = "<b>Done:</b> the video with the score is made."
            btn = "Upload…"
        dark = _THEME["dark"]               # its own colours per theme (the user 2026-12-04: light box in dark mode)
        self.stepbar.setStyleSheet("#stepbar { background: %s; border: 1px solid %s; border-radius: 6px; }"
                                   % (("#1c2b40", "#34507a") if dark else ("#e3eefc", "#b9d0ee")))
        self.steplbl.setStyleSheet("color: %s;" % ("#dce6f5" if dark else "#1d2633"))
        self.steplbl.setText(th(txt))
        self.stepbtn.setText(btn)
        self.stepbtn.setVisible(bool(btn))
        self.stepchk.setVisible(self._step == "check")
        self.stepfix.setText(fix)
        self.stepfix.setVisible(bool(fix))

    def _step_fix(self):
        t = self.stepfix.text()
        if t.startswith(("The note is wrong", "Nothing missing")):
            self.clear_key()
        elif t.startswith("Keep the guess"):
            self.accept_suggestion()

    def _step_action(self):
        st = getattr(self, "_step", "")
        if st == "check":
            self.next_check(1)
        elif st == "watch":
            kept = self.m.kept_points()
            w = self.m.watched_to()
            j = next((k for k in kept if k > w), kept[0] if kept else 0)
            if self.focuschk.isChecked():
                self.focuschk.setChecked(False)
            if not self.prevchk.isChecked():
                self.cur = j
                self.prevchk.setChecked(True)          # Preview cuts starts playing from the current point
            else:
                self.go(j, play=True)
        elif st == "render":
            self.render()
        elif st == "done":
            UploadDialog(self.win, self.m.mid).exec()

    def go(self, i, play=True):
        self._hold = self._held_end = False
        self.pick_text(None)
        n = len(self.m.points)
        if not n:
            return
        self._end_finding()
        self.cur = max(0, min(n - 1, i))
        log_event(f"go to point {self.cur + 1} (play={play})")
        if self.raw_mode:
            s, e = self.m.points[self.cur]
            self._stop_at = e + self._tail()
            self.vp.seek(max(0.0, s - self._lead()), play)
        else:
            self.vp.seek(self.m.offsets[self.cur] + 0.05, play)
        self.draw()
        self._select_row()

    def replay_key(self):
        """R = replay this point; R twice within 1 s = go back to the previous point."""
        now = time.monotonic()
        if now - getattr(self, "_last_r", 0) < 1.0:
            self._last_r = 0
            self.go(self.cur - 1)
        else:
            self._last_r = now
            self.go(self.cur)

    def go_game(self, d):
        """Jump to the first point of the current game (or the previous one if already there), or the next game."""
        starts = [k for k, sc in enumerate(self.scores) if sc.get("new_game") and sc.get("winner") != "x"]
        if not starts:
            return
        if d < 0:
            back = [k for k in starts if k < self.cur]
            here = [k for k in starts if k <= self.cur]
            # inside a game -> its first point; already on a game's first point -> the previous game's first point
            tgt = (here[-1] if here and here[-1] != self.cur else (back[-1] if back else 0))
        else:
            nxt = [k for k in starts if k > self.cur]
            tgt = nxt[0] if nxt else self.cur
        self.go(tgt)

    def _refresh_tl(self):
        if not hasattr(self, "tline"):
            return
        w = self.m.data.get("winners") or {}
        d = self.vp.player.duration() / 1000.0 if self.raw_mode else None
        self.tline.loose = {k for k in range(len(self.m.points)) if self.m.loose(k)}
        self.tline.set_data(self.m.points, self.m.added, {int(k) for k in w if str(k).isdigit()}, self.cur, d or None)
        if self.preview:              # Preview cuts: the timeline is the video as rendered, clips end to end
            reps = {}
            for rp in self.m.data.get("replays") or []:
                k = int(rp.get("point", -1))
                reps[k] = reps.get(k, 0.0) + (float(rp["t1"]) - float(rp["t0"])) / max(0.05, float(rp.get("speed", 0.35)))
            self.tline.set_cut({"pieces": [(k, *self.m.points[k]) for k in self.m.kept_points()], "reps": reps})
        else:
            self.tline.set_cut(None)
        try:
            self.tline.set_texts([([(a, b) for _, a, b in pieces], "🖼 " + tx.get("name", "") if tx.get("pic") else tx.get("text", "").replace("\n", " "))
                                  for _, tx, pieces in self._text_spans()])
        except Exception as ex:  # noqa: BLE001
            log_event(f"text track failed: {ex}")
        try:
            chk = set(self.to_check())
            tr = {i: ("flag" if (sc or {}).get("flag") else "check")
                  for i, sc in enumerate(self.scores or []) if i in chk or (sc or {}).get("flag")}
            self.tline.set_marks(tr, self.m.maybe_long())
        except Exception:  # noqa: BLE001
            pass

    def _row_times(self):
        """The recording times in the list after a clip's start was moved."""
        for i, ((s, _), off) in enumerate(zip(self.m.points, self.m.offsets)):
            it = self.tree.topLevelItem(i)
            tx = f"{hms(off)} · {hms(s, True)}"
            if it is not None and it.text(1) != tx:
                it.setText(1, tx)

    def _fill_rows(self):
        """One row per point, then the final score."""
        m = self.m
        self._miss_key = None
        self._back_rows = set()
        self.tree.clear()
        for i, ((s, e), off) in enumerate(zip(m.points, m.offsets)):
            it = QTreeWidgetItem([str(i + 1), f"{hms(off)} · {hms(s, True)}", "", "", "", ""])
            gap = s - m.points[i - 1][1] if i else None
            it.setToolTip(1, th(f"{hms(off)} into the points video · {hms(s, True)} into the full recording"
                             + (f"\n{gap:.0f} s of recording between the previous point and this one"
                                if gap is not None else "")))
            it.setData(0, Qt.UserRole, th(i))
            self.tree.addTopLevelItem(it)
        self.final_item = QTreeWidgetItem(["Final", "", "", "", "", ""])
        self.final_item.setData(0, Qt.UserRole, None)
        self.final_item.setFlags(Qt.ItemIsEnabled)
        self.tree.addTopLevelItem(self.final_item)

    def _no_recording(self):
        """Without the full recording the review plays the points video, which can't be made again: a changed point list
        would play later points at the wrong place, so clips stay as they are (2026-12-28)."""
        if self.raw_file.exists():
            return False
        QMessageBox.information(self, APP_NAME, "Changing points or clips needs the full recording, which isn't there any "
                                                "more. Get it back first: Library → More ▾ → Get the full recording back. "
                                                "Your marks can still be changed.")
        return True

    def _points_locked(self):
        """Points can't be added or joined now: the finished video is being made from this list, or the full recording
        is gone."""
        if self._no_recording():
            return True
        return self._render_busy()

    def _render_busy(self):
        if not self.m.render_status.startswith("rendering"):
            return False
        QMessageBox.information(self, APP_NAME, "The finished video is being made from these points right now. Add, join, "
                                                "remove or undo when it's done.")
        return True

    def _points_changed(self, i, msg):
        """Points were added, split, joined, removed or re-marked: show them at once, on point i. The points video
        follows when this window closes, once for everything (the user 2026-12-27)."""
        self._clips_changed = True
        if hasattr(self, "toast"):
            self.toast.hide()                       # its point number may be another point now
        self._finding = self._fcands = None
        self._find_ui(False)
        self._edge_skipped = None
        self._drop_replay_panel()
        self.m.reload_points()
        self.cur = max(0, min(i, len(self.m.points) - 1))
        self._fill_rows()
        self._reload_ui()
        if self.focus is not None:
            self.focus = self.to_check()
            if not self.focus:                      # nothing left to check: the whole list again, not an empty one
                self.focuschk.setChecked(False)
            self.draw()
        self.go(self.cur, play=False)
        self.status.setText(th(msg))

    def _tl_seek(self, t):
        """Click / drag on the timeline: go to that moment of the raw recording (switching to the scoring view).
        In Preview cuts the timeline is the cut: the clip there becomes the current point and playing rolls on."""
        if self.rptext.hasFocus():
            self.tree.setFocus()
        if not self.raw_mode:
            self.rawchk.setChecked(True)
        playing = self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if self._finding is not None:               # inside the gap being searched: the search goes on from there
            g0, g1 = self.m.gap(self._finding)
            if g0 < t < g1:
                self._stop_at = g1 + 1.0
                self.vp.seek(t, playing)
                self.tline.set_pos(t)
                return
        if self.preview:
            j = next((k for k in self.m.kept_points() if self.m.points[k][0] - 0.01 <= t <= self.m.points[k][1] + 0.01),
                     None)
            if j is not None:
                self._end_finding()
                if j != self.cur:
                    self.go(j, play=playing)
                self.vp.seek(t, playing)
                self._stop_at = self.m.points[j][1]
                self.tline.set_pos(t)
                return
        self._stop_at = None
        self._end_finding()
        # a click on a clip makes it the current point, with its handles (the user 2026-12-09: while finding, a clip
        # he had added was right there but had no handles to trim it)
        if getattr(self.tline, "clicked_clip", False):
            j = next((k for k, (a, b) in enumerate(self.m.points) if a - 0.01 <= t <= b + 0.01), None)
            if j is not None and j != self.cur:
                self.go(j, play=False)
        self.vp.seek(t, playing)
        self.tline.set_pos(t)

    def _tl_edge_moving(self, t):
        """Dragging a clip handle: show that frame (paused), so the new start / end can be seen."""
        if not self.raw_mode:
            self.rawchk.setChecked(True)
        self._stop_at = None
        self._end_finding()
        self.vp.seek(t, False)

    def _tl_edge(self, which, d):
        """A clip handle was dropped: the same change as pressing [ / ] (Shift+[ / ]) d seconds' worth."""
        if which == "start":
            self.adjust_clip(d, 0.0)
        else:
            self.adjust_clip(0.0, d)
        self._refresh_tl()
        self.tline.focus = True             # adjust_clip's replay seek may land just outside the old clip view
        self.tline.update()

    def _where(self, t):
        """("in", k) inside point k's clip, or ("gap", k) between point k-1 and point k (k = len: after the last)."""
        for k, (s, e) in enumerate(self.m.points):
            if t < s:
                return "gap", k
            if t <= e:
                return "in", k
        return "gap", len(self.m.points)

    def mark_here(self, what):
        """B = a point starts here, D = the point ends here, at the playhead of the raw recording. In a gap B adds a
        point (or, just before a clip, moves that clip's start back); inside a clip it moves the clip's start (more than
        3 s in it asks first: that, or two points in one clip). D moves the end of the clip it is in, or of the clip just before it."""
        if self.raw_mode and self._no_recording():           # its drive went away while the window was open
            return
        if not self.raw_mode:
            self.status.setText("B / D need the full recording, which isn't there any more: Library → More ▾ → Get the "
                                "full recording back.")
            return
        t = self.vp.position()
        where, k = self._where(t)
        pts = self.m.points
        if not self.preview:                    # Preview cuts: the clip keeps its stop, whatever this key does or says (2026-12-29)
            self._stop_at = None
        try:
            if what == "end":
                i = k if where == "in" else k - 1
                if i < 0:
                    self.status.setText("There is no point before the playhead to end here.")
                    return
                s0, e0 = pts[i]
                if (self.preview or i != self.cur) and where == "in" and t - s0 < 1.5:     # the clip before had just ended: a late D
                    if self.preview:
                        self._stop_at = e0
                    self.status.setText(th(f"<b>Point {i + 1}</b> has only just started, so nothing was changed. To end the "
                                           "point before it sooner, press <b>←</b> and then D at the right moment."))
                    return
                s, e = self.m.adjust_point(i, e=t)
                self._clips_changed = True
                log_event(f"timeline: point {i + 1} ends at {e:.1f} (was {e0:.1f})")
                self.cur = i
                self._rescore_async()
                self._mark_go_on(i, e, ended=True)
                self.status.setText(th(f"<b>Point {i + 1}</b> now ends at {hms(e, True)} ({e - e0:+.1f} s). The points "
                                    "video is made again when you close this window."))
                self.draw()
                return
            st = max(0.0, t - 0.5)
            deep = None
            if where == "in" and t - pts[k][0] > 3.0:
                self.vp.player.pause()
                deep = self._ask_start_or_split(k, st)
                if deep is None:
                    return
            if (where == "gap" and k < len(pts) and pts[k][0] - t < 4.0) or (where == "in" and deep != "split"):
                s0 = pts[k][0]
                self.m.adjust_point(k, s=st)
                self._clips_changed = True
                log_event(f"timeline: point {k + 1} starts at {st:.1f} (was {s0:.1f})")
                self.cur = k
                self._rescore_async()
                self._mark_go_on(k, self.m.points[k][1])
                self.status.setText(th(f"<b>Point {k + 1}</b> now starts at {hms(st, True)} ({st - s0:+.1f} s). The "
                                    "points video is made again when you close this window."))
                self.draw()
                return
            if self._points_locked():
                return
            if where == "in":                       # split clip k: a new point from here to its end
                i, e_new = k + 1, pts[k][1]
            else:                                   # a new point in the gap before point k
                i, e_new = k, self.m.suggest_end(k, t)
                self.vp.player.pause()
                if QMessageBox.question(self, APP_NAME, f"Add a point from {hms(st, True)} to {hms(e_new, True)} as the new "
                                        f"point {k + 1}?\n\nYour marks on later points move along with them.") != QMessageBox.Yes:
                    return
            self.m.insert_point(i, st, e_new)
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        log_event(f"timeline: added point {i + 1}: {st:.1f}-{e_new:.1f}")
        self._points_changed(i, f"Added <b>point {i + 1}</b>, {hms(st, True)} to {hms(e_new, True)}. Who won it?")

    def _ask_start_or_split(self, k, st):
        """B well inside a clip: a late start (a missed first serve and the waiting before it, a friend 2026-12-30) or the
        second of two points in one clip? -> "start", "split" or None (nothing changes)."""
        s, e = self.m.points[k]
        q = QMessageBox(self)
        q.setWindowTitle(APP_NAME)
        q.setText(f"Does point {k + 1} start here, or are these two points?")
        q.setInformativeText(f"Starts here: the {st - s:.0f} seconds before this moment are left out.\n"
                             f"Two points: point {k + 1} ends here and a new point {k + 2} runs to {hms(e, True)}. Your marks on "
                             "later points move along with them.")
        a = q.addButton(f"Point {k + 1} starts here", QMessageBox.AcceptRole)
        b = q.addButton("Two points", QMessageBox.ActionRole)
        c = q.addButton("Cancel", QMessageBox.RejectRole)
        q.setDefaultButton(a)
        q.setEscapeButton(c)
        q.exec()
        return "start" if q.clickedButton() is a else "split" if q.clickedButton() is b else None

    def _mark_go_on(self, i, e, ended=False):
        """After B / D in Preview cuts: the clip still stops at its end and the next one follows, like without the key.
        The recording used to play on into the time between the points instead (a friend, 2026-12-29). In the full
        recording it plays on, on purpose: one point after another can be marked with B, D, B, D."""
        if not self.preview:
            return
        self._hold = self._held_end = False
        self._end_finding()
        self._stop_at = e
        if not ended:
            return
        if self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._preview_next()
        else:
            self._held_end = True                   # paused there: Space goes on with the next clip

    def _pos(self, t):
        if self.raw_mode and hasattr(self, "tline"):
            self.tline.set_pos(t)
        if self.m.data.get("texts") or any(k.startswith("text:") for k in self.vp.view.ovl):
            self._update_texts(t)
        # the points-only video is already straightened when it is made; the raw recording is turned here
        self.vp.view.set_tilt(*(self._tilt_at(t) if self.raw_mode else (0.0, 1.0)))
        if self.raw_mode:                      # the list follows the keys, not the playhead; pause after the tail
            if self.preview or self._edge_fast:
                self._edges(t) if self.preview else (setattr(self, "_edge_fast", False), self.vp.fast(False))
            if self._stop_at is not None and t >= self._stop_at:
                self._stop_at = None
                if getattr(self, "_finding", None) is not None:      # looking for a missing point: stay here for A / F
                    self.vp.player.pause()
                elif self.preview and self._hold:      # replay after [ / ]: stay on this point for more nudges
                    self._hold = False
                    self._held_end = True
                    self.vp.player.pause()
                elif self.preview:
                    self._preview_next()
                else:
                    self.vp.player.pause()
            return
        if self.vp._pending:                    # a seek is waiting for the file to load: ignore the old position
            return
        offs = self.m.offsets
        i = len(offs) - 1
        while i > 0 and offs[i] > t + 0.01:
            i -= 1
        done_ = self.cur if i == self.cur + 1 else i if i == len(offs) - 1 and t >= offs[i] + self.m.points[i][1] - self.m.points[i][0] - 0.8 else None
        if done_ is not None and self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._note_watched(done_)               # no full recording here: the points video is watched instead
        if i != self.cur:
            self.cur = i
            self.draw()
            self._select_row(scroll=False)
            it = self.tree.topLevelItem(i)
            if it:
                self.tree.scrollToItem(it)

    def mark(self, w):
        i = self.cur
        log_event(f"mark point {i + 1}: {w}")
        if w is not None:                       # when the user knew the point was over: raw-video time of the playhead
            try:
                playing = self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
                t = self.vp.position()
                if not self.raw_mode and i < len(self.m.offsets):
                    t = self.m.points[i][0] + (t - self.m.offsets[i])
                self.m.note_mark_time(i, t, playing)
            except Exception:
                pass
        if w is not None and "is back in the score" in self.status.text():
            self.status.setText("")                 # answered
        was = self._last_step()
        try:
            self.m.set_winner(i, w)
        except OSError as ex:                   # a full disk, or a file held by another program: said, not only logged (2026-12-29)
            log_event(f"mark not saved: {ex}")
            self.status.setText(th(f"<span style='color:#c4314b'><b>Not saved.</b></span> {esc(plain(ex))}"))
            return
        self._toast_mark(i, w, was)
        if w is not None:
            self._rescore_async()                # the score is worked out in the background (0.5-1 s with guesses on)
            self.step(1)                         # while the video already moves on (the user 2026-12-02: lag)
        else:
            self.scores = self.m.scores()
            self.draw()

    def _draw_won(self, sc=None):
        """The two "who won" buttons: the teams of this point's line-up in their colours, the marked winner filled in. The far team
        is the upper one, as in the picture and on the arrow keys; Team 1 is when it isn't known who is where."""
        near = sc["near"] if sc and sc.get("near") in (0, 1) and not sc.get("unsure") else None
        order = (0, 1) if near is None else (1 - near, near)
        if order != self._won_order:
            self._won_order = order
            for b in self.wonbtns:
                self.wonlay.removeWidget(b)
            for n, k in enumerate(order):
                self.wonlay.addWidget(self.wonbtns[k], n, 0)
        nm = list(self.m.names_at(self.cur)) if self.m.seg_of(self.cur)[0] else self.names()
        cols, w = pair_cols(self.m, self.cur), self.m.data.get("winners", {}).get(str(self.cur))
        for k, b in enumerate(self.wonbtns):
            on = w == k
            side = "" if near is None else ("near ↓ " if k == near else "far ↑ ")
            fm = b.fontMetrics()
            b.setText(side + fm.elidedText(str(nm[k]), Qt.ElideRight, b.width() - 20 - fm.horizontalAdvance(side)).replace("&", "&&"))
            b.setToolTip(f"<qt>{esc(nm[k])} won this point (key {k + 1}), then on to the next one</qt>")
            b.setAccessibleName(f"{nm[k]} won this point")
            b.setStyleSheet(th(f"QPushButton{{border:1px solid {cols[k]}; border-radius:4px; padding:1px 6px; text-align:left; color:"
                               + (f"{'#10151d' if _THEME['dark'] else '#fefefe'}; background:{cols[k]}; font-weight:600}}" if on else f"{cols[k]}}}QPushButton:hover{{border-width:2px; "
                                  "padding:0 5px}")))

    def _put_back(self, i):
        """A clip marked "not a point" is a point again (nobody has won it yet)."""
        if not (0 <= i < len(self.m.points)) or self.m.data["winners"].get(str(i)) != "x":
            return
        self.go(i, play=False)
        self.mark(None)
        self.status.setText(th(f"Point {i + 1} is back in the score and the video. Who won it?"))

    def _x_button(self):
        if self.cur in self._back_rows:
            self._put_back(self.cur)
        else:
            self.x_key()

    def x_key(self):
        """X: not a point. The marks go to the point picked in the list; when the video stands inside another clip
        (played or dragged on into it), ask which one is meant (the user 2026-12-27: 146 got the X meant for 147)."""
        i = self.cur
        if self.raw_mode and not self.preview:
            t = self.vp.position()
            where, k = self._where(t)
            lead = k == i - 1 and t >= self.m.points[i][0] - 1.0      # the run-up to the picked point (after a split)
            if where == "in" and k != i and not lead:
                self.vp.player.pause()
                q = QMessageBox(self)
                q.setWindowTitle(APP_NAME)
                q.setText(f"Which one isn't a point?")
                q.setInformativeText(f"Point {i + 1} is picked in the list, but the video is in point {k + 1}.")
                a = q.addButton(f"Point {k + 1}", QMessageBox.AcceptRole)
                b = q.addButton(f"Point {i + 1}", QMessageBox.ActionRole)
                q.addButton("Cancel", QMessageBox.RejectRole)
                q.setDefaultButton(a)
                q.exec()
                if q.clickedButton() is a:
                    self.go(k, play=False)
                elif q.clickedButton() is not b:
                    return
        if self.m.is_keep_clip(self.cur):          # kept in the video (Shift+X): X takes it out there too
            self.keep_key()
            return
        self.mark("x")

    def _show_done(self):
        """The Done box's link: the finished video in its folder."""
        p = next((f for f in (getattr(self, "_done_file", None), self.m.final_file()) if f and Path(f).exists()), None)
        if p is None:
            QMessageBox.information(self, APP_NAME, "The finished video isn't there any more: it was moved, renamed or deleted.")
            return
        open_path(p)

    def _toast_mark(self, i, w, was=None):
        if not hasattr(self, "toast"):
            self.toast = UndoToast(self.vp, self._toast_undo)
        names = list(self.m.names_at(i)) if self.m.seg_of(i)[0] else (self.m.data.get("names") or ["Team 1", "Team 2"])
        pc = pair_cols(self.m, i)
        what = ("cleared" if w is None else "not a point: out of the score and the video" if w == "x" else "don't know" if w == "?" else
                f"<b style='color:{DARK.get(pc[w], pc[w])}'>{esc(names[w])}</b> won"
                if w in (0, 1) else str(w))
        self._toast_point, self._toast_step = i, self._last_step()
        self.toast.btn.setVisible(self._toast_step != was)       # the same mark again changed nothing: Undo would take back something older
        self.toast.pop(f"Point {i + 1}: {what}")

    def _last_step(self):
        """The newest undo step (its file name), to know whether something was changed since."""
        try:
            return max((f.name for f in self.m._hist_dir().glob("*.json")), default=None)
        except OSError:
            return None

    def _toast_undo(self):
        i = self._toast_point
        if self._last_step() != self._toast_step:      # joined, trimmed, ... in the meantime: that would be undone instead
            self.status.setText(f"Something else was changed after that mark. Go to point {i + 1} to mark it again, or "
                                "undo step by step with Ctrl+Z.")
            return
        self.undo()
        if hasattr(self, "go") and 0 <= i < len(self.m.points):
            self.go(i, play=False)

    def missing_key(self, w):
        """Shift+1 / Shift+2: the point missing from the video just before this one was won by Team 1 / Team 2.
        Pressing the same again clears it."""
        i = self.cur
        sc = self.scores[i] if i < len(self.scores) else None
        if not sc or not sc.get("missing_before"):
            self.status.setText(th("<span style='color:#c4314b'>That is for a point the app thinks is missing "
                                "from the video just before this one (Check column); there's none here.</span>"))
            return
        cur = sc.get("missing_winner")
        log_event(f"missing point before {i + 1}: {None if cur == w else w}")
        self.m.set_missing_winner(i, None if cur == w else w)
        self.status.setText("")
        self.scores = self.m.scores()
        self.draw()

    def keep_key(self):
        """Shift+X (the user 2026-12-05): "keep, not a point": a clip that isn't a point (a funny moment, a chat at the
        net) stays in the video; the score skips it. Shift+X again: back to a plain 'not a point'."""
        i = self.cur
        on = self.m.toggle_keep(i)
        log_event(f"keep clip {i + 1}: {on}")
        self.status.setText(th(f"Point {i + 1}: " + ("kept in the video, not a point (🎞). Choose it again to leave it out."
                                                    if on else "not a point, left out of the video.")))
        self._rescore_async()
        self.scores = self.m.scores()
        self.draw()

    def clear_key(self):
        """K (the user 2026-12-04): "I've looked, the Check note is wrong here": hides it (and takes the point off the
        to-check list) while the app's note stays the same. K again brings it back. Marks and score are untouched, except on
        a "point missing" note: there K says nothing is missing, and the score stops counting that point (2026-12-29)."""
        sc = self.scores[self.cur] if self.cur < len(self.scores or []) else None
        if not sc:
            return
        if sc.get("missing_before") and (sc.get("flag") or sc.get("missing_winner") not in (0, 1)):
            self._nothing_missing(self.cur)
        elif not sc.get("flag") and self.cur in self.m.no_missing_at() and \
                sc.get("cleared") in (None, "", "nothing missing here"):        # a note cleared after that comes back first
            log_event(f"a point may be missing before point {self.cur + 1}")
            self.m.set_no_missing(self.cur, False)
            self.status.setText(th(f"Point {self.cur + 1}: Bweh may count a missing point here again."))
        elif sc.get("flag"):
            log_event(f"clear check note at point {self.cur + 1}")
            self.m.toggle_cleared(self.cur, sc["flag"])
            self.status.setText(th(f"Point {self.cur + 1}: Check note cleared. K again brings it back."))
        elif sc.get("cleared"):
            log_event(f"bring back check note at point {self.cur + 1}")
            with self.m.undo_group("Check note back"):
                self.m.toggle_cleared(self.cur, "")
                if self.cur in self.m.no_missing_at():       # both were cleared here: both come back (2026-12-29)
                    self.m.set_no_missing(self.cur, False)
            self.status.setText(th(f"Point {self.cur + 1}: Check note back."))
        else:
            self.status.setText("Nothing in the Check column to clear on this point.")
            return
        self.scores = self.m.scores()
        self.draw()

    def toggle_game_start(self):
        """N: "a new game starts at this point" (e.g. you can see the other team serving). The score is forced to
        0-0 here; any points the video is missing before it are assumed and shown in the Check column."""
        log_event(f"toggle game start at point {self.cur + 1}")
        self.m.toggle_game_start(self.cur)
        self.scores = self.m.scores()
        self.draw()

    def mark_end(self, end):
        """Up = the far team won the point, Down = the near team. Which team is near comes from the score so far
        (ends change after odd games), so it needs the earlier points marked."""
        sc = self.scores[self.cur] if self.cur < len(self.scores) else None
        if not sc or sc.get("near") is None:
            self.status.setText(th("<span style='color:#c4314b'>Up / Down need the earlier points marked "
                                "(the app works out who is at which end from the score).</span>"))
            return
        near = sc["near"]
        if sc.get("unsure") and not sc.get("near_sure"):
            # the score here depends on a "?" point that isn't settled; ask the video who is standing at the near end
            vn = self.m.video_near(self.cur) if self.m.video_near_trusted() else None
            if vn is None:
                self.status.setText(th("<span style='color:#c4314b'>Not sure who is at which end here (an earlier ? "
                                    "point isn't settled, and the video can't tell). Use 1 / 2.</span>"))
                return
            near = vn
        self.status.setText("")
        self.mark(near if end == "near" else 1 - near)

    def to_check(self):
        """The points worth the user's eyes (review.Match.to_check; the Library card counts the same list)."""
        return self.m.to_check(self.scores or [], LOW_CONF)

    def set_focus(self, on):
        """'Only points to check': snapshot the list (so rows don't vanish while you mark them) and hide the rest."""
        self.focus = self.to_check() if on else None
        if on and not self.focus:
            self.status.setText("Nothing to check: every point is marked, nothing is flagged and the score is settled.")
            self.focuschk.blockSignals(True); self.focuschk.setChecked(False); self.focuschk.blockSignals(False)
            self.focus = None
        elif on:
            self.status.setText(th(f"{len(self.focus)} point{'s' if len(self.focus) != 1 else ''} to check: unmarked with "
                                "the app's guess under 55 % sure, flagged in the Check column (e.g. a missing point), "
                                "or where the score stops being settled."))
        self._apply_focus()
        if self.focus:
            self.go(next((k for k in self.focus if k >= self.cur), self.focus[0]))
        elif not on:                   # all points back: keep the current one in view, about a third of the way down
            QTimer.singleShot(0, self._cur_third)     # (the user 2026-12-11: it jumped back to point 1 at the top)

    def _cur_third(self):
        if not (0 <= self.cur < self.tree.topLevelItemCount()):
            return
        it = self.tree.topLevelItem(self.cur)
        self.tree.scrollToItem(it, QAbstractItemView.PositionAtTop)
        rh = max(1, self.tree.visualItemRect(it).height())
        rows = self.tree.viewport().height() // rh
        sb = self.tree.verticalScrollBar()
        step = rows // 3 if self.tree.verticalScrollMode() == QAbstractItemView.ScrollPerItem else rows // 3 * rh
        sb.setValue(max(0, sb.value() - step))

    def _apply_focus(self):
        keep = set(self.focus) if self.focus is not None else None
        wf = getattr(self, "won_filter", None)
        cf = getattr(self, "check_filter", None)
        cids = self._check_ids(cf) if cf else None
        won = getattr(self, "_won", {})
        shown = []
        for i in range(len(self.m.points)):             # the final-score row below stays visible
            v, _guess = won.get(i, (None, True))
            hide = ((keep is not None and i not in keep) or (wf is not None and v != wf)
                    or (cids is not None and i not in cids))
            it = self.tree.topLevelItem(i)
            guest = hide and i == getattr(self, "_guest", None) and i == self.cur
            hide = hide and not guest
            it.setHidden(hide)
            if i in getattr(self, "_back_rows", ()):    # its Put back link stayed on screen where the row had been
                b = self.tree.itemWidget(it, 3)
                if b is not None:
                    b.setVisible(not hide)
            if not hide and not guest:
                shown.append(i)
        self._count_line(shown)
        self._missing_rows(shown)

    # ---- a point the score assumes is missing gets a line of its own, where it is counted (a friend 2026-12-29: the
    # score went from 15-0 to 15-30 and nothing in the list said why)
    def _missing_rows(self, shown):
        want = []
        for i, sc in enumerate(self.scores or []):
            if i >= len(self.m.points) or not sc or not sc.get("missing_before") or sc.get("winner") == "x" or i not in shown:
                continue
            before = [k for k in shown if k < i]
            nm = list(self.m.names_at(i)) if self.m.seg_of(i)[0] else self.names()
            want.append((i, before[-1] if before else i, tuple(sc.get("missing_teams") or ()), sc.get("missing_winner"),
                         tuple(nm), tuple(pair_cols(self.m, i))))
        key = (_THEME["dark"], tuple(want))
        if key == getattr(self, "_miss_key", None):
            return
        self._miss_key = key
        for k in range(len(self.m.points)):
            it = self.tree.topLevelItem(k)
            if it is not None and it.childCount():
                it.takeChildren()
        for w in want:
            row = QTreeWidgetItem()
            row.setFlags(Qt.ItemIsEnabled)
            row.setSizeHint(0, QSize(100, 28))
            par = self.tree.topLevelItem(w[1])
            par.addChild(row)
            row.setFirstColumnSpanned(True)
            par.setExpanded(True)
            self.tree.setItemWidget(row, 0, self._missing_line(*w))

    def _missing_line(self, i, above, teams, said, nm, cols):
        """+ Missing point? Counts for Ann/Bob  [Find it] [Nothing missing]". Who won a point
        that was never filmed (the camera was off) is only in the This point menu: too rare for a button here (the user 2026-12-29)."""
        box = QWidget()
        box.setObjectName("miss")
        box.setStyleSheet(th("QWidget#miss { background:#fff8e6; } QPushButton { padding:1px 7px; }"))
        h = QHBoxLayout(box)
        h.setContentsMargins(6, 1, 6, 1)
        h.setSpacing(4)
        short = lambda s: s if len(s) <= 18 else s[:17] + "…"
        who = " + ".join(f"<span style='color:{cols[t]}'><b>{esc(short(nm[t]))}</b></span>" for t in teams)
        n = len(teams)
        lb = QLabel(th(f"<span style='color:#8a4b00'><b>+</b> {'Missing point' if n < 2 else f'{n} missing points'}"
                       + ("" if above == i - 1 else f" before {i + 1}")                 # a filtered list: not beside its point
                       + (": " if said in (0, 1) else "? Counts for ") + "</span>" + who
                       + ("<span style='color:#8a4b00'> won</span>" if said in (0, 1) and n < 2 else "")))
        lb.setToolTip(f"The score only fits if {'a point was' if n < 2 else f'{n} points were'} played just before point "
                      f"{i + 1} that {'is' if n < 2 else 'are'}n't in the video. If that's wrong, click Nothing missing.")
        h.addWidget(lb)

        def add(text, tip, f):
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.setToolTip(tip)
            b.setFixedHeight(23)
            # after the click is over: the line, with this button on it, may go away
            b.clicked.connect(lambda _=False: QTimer.singleShot(0, f))
            h.addWidget(b)
        add("Find it", "Watch the recording between the clips and add the point (F, then A or Add point here)", lambda: self._missing_act(i, "find"))
        add("Nothing missing", f"There was no point here: none is counted (K on point {i + 1})",
            lambda: self._missing_act(i, "none"))
        h.addStretch(1)
        return box

    def _missing_act(self, i, what):
        if not (0 <= i < len(self.scores or [])) or not self.scores[i].get("missing_before"):
            return
        if what == "find":
            if getattr(self, "_finding", None) is not None:
                self.stop_finding()
            self.go(i, play=False)
            self.find_missing()
        elif what == "none":
            self._nothing_missing(i)
            self.scores = self.m.scores()
            self.draw()

    def _nothing_missing(self, i):
        log_event(f"nothing missing before point {i + 1}")
        def assumed(scores):
            return {k: s["missing_before"] for k, s in enumerate(scores or []) if s.get("missing_before")
                    and s.get("missing_winner") not in (0, 1)}
        was = assumed(self.scores)
        self.m.set_no_missing(i)
        now = assumed(self.m.scores())
        moved = [k for k, n in now.items() if n > was.get(k, 0)]
        if moved:       # the marks still don't add up, so the extra point only went elsewhere: say so (2026-12-29)
            k = min(moved, key=lambda k: abs(k - i))
            self.status.setText(th(
                f"Point {i + 1}: nothing missing there. But <b>the score still doesn't add up</b>: now it would need a point "
                f"before point {k + 1}. If nothing is missing there either, a point near here went to the wrong team, or one "
                "of the clips isn't a point (<b>X</b>). Ctrl+Z takes this back."))
        else:
            self.status.setText(th(f"Point {i + 1}: nothing is missing before it, so the score no longer counts an extra "
                                   "point. Ctrl+Z takes this back."))

    # ---- column widths (the user 2026-12-02: resizing them every time to read everything was annoying)
    COL_MAX = (70, 150, 330, 190, 170, 600)

    def _fit_cols(self):
        """Your own widths if you have dragged a column before; otherwise fit each column to what's in it, capped so
        a long name can't push the rest away (longer text ends in "…"; hovering shows it all)."""
        self._cols_fitted = True
        hdr = self.tree.header()
        saved = [int(x) for x in str(self.win.app.load_settings().get("review_cols") or "").split(",") if x.isdigit()]
        self._fitting = True
        try:
            if len(saved) >= 5:
                for c, w in enumerate(saved[:6]):
                    self.tree.setColumnWidth(c, w)
            else:
                doc = QTextDocument()
                doc.setDefaultFont(self.tree.font())
                for c in range(5):
                    if c == 2:                     # rich text: measure the widest score
                        w = 0
                        for i in range(0, len(self.m.points), max(1, len(self.m.points) // 60)):
                            doc.setHtml(self.tree.topLevelItem(i).data(2, Qt.UserRole + 1) or "")
                            w = max(w, int(doc.idealWidth()) + 12)
                        w = max(w, hdr.sectionSizeHint(2))
                    else:
                        self.tree.resizeColumnToContents(c)
                        w = self.tree.columnWidth(c) + 8
                    self.tree.setColumnWidth(c, min(max(w, 40), self.COL_MAX[c]))
        finally:
            self._fitting = False
        if not getattr(self, "_cols_hooked", False):
            self._cols_hooked = True
            self._cols_timer = QTimer(self)
            self._cols_timer.setSingleShot(True)
            self._cols_timer.timeout.connect(self._save_cols)
            hdr.sectionResized.connect(lambda *_: None if self._fitting else self._cols_timer.start(800))

    def _save_cols(self):
        try:
            self.win.app.save_settings({"review_cols": ",".join(str(self.tree.columnWidth(c) or 90) for c in range(6))})
        except Exception:
            pass

    # ---- "Won by" filter (the user 2026-12-02: like an Excel column filter, with the count at the bottom)
    WON_OPTS = ((None, "All points"), (0, None), (1, None), ("?", "Don't know (not decided yet)"), ("x", "Not a point"))

    CHECK_OPTS = ((None, "All points"), ("check", "Worth a check"), ("flag", "With a note"), ("cleared", "Cleared (K)"))

    def _check_ids(self, v):
        sc = self.scores or []
        if v == "check":
            return set(self.to_check())
        key = "flag" if v == "flag" else "cleared"
        return {i for i, e in enumerate(sc) if e and e.get(key)}

    def _check_menu(self):
        """Check column filter (the user 2026-12-04), like Won by's."""
        menu = QMenu(self)
        for v, label in self.CHECK_OPTS:
            n = len(self.m.points) if v is None else len(self._check_ids(v))
            act = menu.addAction(f"{label}  ({n})")
            act.setCheckable(True)
            act.setChecked(getattr(self, "check_filter", None) == v)
            act.triggered.connect(lambda _=False, v=v: self._set_check_filter(v))
        hdr = self.tree.header()
        menu.exec(hdr.mapToGlobal(QPoint(hdr.sectionViewportPosition(5), hdr.height())))

    def _set_check_filter(self, v):
        self.check_filter = v
        self.tree.headerItem().setText(5, "Check ▾" if v is None else f"Check: {dict(self.CHECK_OPTS)[v].lower()} ▾")
        self._apply_focus()
        ids = self._check_ids(v) if v else set()
        if v and ids and self.cur not in ids:
            self.go(min(ids, key=lambda k: (k < self.cur, k)), play=False)

    def _won_menu(self, col):
        if col == 5:
            return self._check_menu()
        if col != 3:
            return
        nm = self.names()
        menu = QMenu(self)
        for v, label in self.WON_OPTS:
            n = sum(1 for i in range(len(self.m.points)) if v is None or getattr(self, "_won", {}).get(i, (None,))[0] == v)
            act = menu.addAction(f"{label or nm[v] + ' won'}  ({n})")
            act.setCheckable(True)
            act.setChecked(getattr(self, "won_filter", None) == v)
            act.triggered.connect(lambda _=False, v=v: self._set_won_filter(v))
        hdr = self.tree.header()
        menu.exec(hdr.mapToGlobal(QPoint(hdr.sectionViewportPosition(3), hdr.height())))

    def _set_won_filter(self, v):
        self.won_filter = v
        nm = self.names()
        self.tree.headerItem().setText(3, "Won by ▾" if v is None else
                                       f"Won by: {nm[v] if v in (0, 1) else {'?': 'don’t know', 'x': 'not a pt'}[v]} ▾")
        self._apply_focus()
        shown = [k for k in range(len(self.m.points)) if not self.tree.topLevelItem(k).isHidden()]
        if v is not None and shown and self.cur not in shown:
            self.go(min(shown, key=lambda k: abs(k - self.cur)), play=False)      # 1 / 2 marked a point that wasn't in the list

    def _count_line(self, shown):
        if not hasattr(self, "countl"):
            return
        won = getattr(self, "_won", {})
        nm = self.names()
        t = [sum(1 for i in shown if won.get(i, (None,))[0] == k) for k in (0, 1)]
        g = [sum(1 for i in shown if won.get(i, (None,))[0] == k and won[i][1]) for k in (0, 1)]
        n = len(self.m.points)
        head = f"<b>{len(shown)}</b> of {n} points shown" if len(shown) != n else f"<b>{n}</b> points"
        segs = self.m.segments()
        if len(segs) > 1:          # partners changed: "Team 1" is other people in each pairing, so count per scoreboard
            groups = {}
            for i in shown:
                groups.setdefault(self.m.seg_of(i)[0], []).append(i)
            parts = []
            for k, ids in sorted(groups.items()):
                snm = list(self.m.names_at(ids[0])) if k else nm
                pc = pair_cols(self.m, ids[0])
                c = [sum(1 for i in ids if won.get(i, (None,))[0] == j) for j in (0, 1)]
                parts.append(" ".join(f"<span style='color:{pc[j]}'><b>{esc(snm[j])}</b> {c[j]}</span>" for j in (0, 1)))
            self.countl.setText(th(head + " &nbsp;·&nbsp; won: " + " &nbsp;|&nbsp; ".join(parts)))
            return
        parts = [f"<span style='color:{TEAM_COL[k]}'><b>{esc(nm[k])}</b> {t[k]}</span>"
                 + (f" <span style='color:#7d8796'>({g[k]} guessed)</span>" if g[k] else "") for k in (0, 1)]
        self.countl.setText(th(head + " &nbsp;·&nbsp; won: " + " &nbsp; ".join(parts)))

    def step(self, d):
        """← / → and 'mark, then next': the neighbouring point, or with the filter on, the neighbouring point to check.
        Past the end of the filtered list, look again (marks change the other guesses)."""
        if self.preview and d > 0 and 0 <= self.cur < len(self.m.points):     # marked or stepped on while its clip played:
            s_, e_ = self.m.points[self.cur]                                    # watched, though not to its end
            if s_ + 1.0 <= self.vp.position() <= e_ + 1.0:
                self._note_watched(self.cur)
        if not self.focus:
            j = self.cur + d
            if self.preview:                         # Preview cuts: "not a point" clips aren't in the video
                w = self.m.data.get("winners", {})
                while 0 <= j < len(self.m.points) and (not self.m.in_video(j) or not self._long_ok(j)):
                    j += d
                if not 0 <= j < len(self.m.points):
                    return
            elif getattr(self, "check_filter", None) or getattr(self, "won_filter", None) is not None:
                while 0 <= j < len(self.m.points) and self.tree.topLevelItem(j).isHidden():   # a column filter: its rows
                    j += d
                if not 0 <= j < len(self.m.points):
                    self.status.setText("No more points in this filter that way.")
                    return
            self.go(j)
            return
        nxt = [k for k in self.focus if k > self.cur] if d > 0 else [k for k in self.focus if k < self.cur][::-1]
        if nxt:
            self.go(nxt[0])
            return
        if d > 0:
            again = [k for k in self.to_check() if k not in self.focus or k == self.cur]
            again = [k for k in again if self.m.data["winners"].get(str(k)) is None]
            if again:
                self.focus = sorted(set(self.focus) | set(again))
                self._apply_focus()
                self.status.setText(th(f"{len(again)} more point{'s' if len(again) != 1 else ''} became uncertain after "
                                    f"your marks: added to the list."))
                self.go(again[0])
            else:
                self.status.setText("All points to check are done. Untick \"Show only these\" to see every "
                                    "point, or watch through for anything that looks wrong.")

    def _rate(self, d):
        r = self.vp.step_rate(d)
        self.status.setText(th(f"Playback speed {r:g}×" + ("" if r == 1.0 else " · Ctrl+↓ = slower")))

    def _jump(self, d):
        """Ctrl+←/→: back / ahead a few seconds, playing on. Jumping past the clip's end in scoring keeps playing
        (the user wants to see what came after); Preview cuts still rolls into the next clip there."""
        t = max(0.0, self.vp.position() + d)
        if d > 0 and not self.preview and self._stop_at is not None and t >= self._stop_at:
            self._stop_at = None
        self.vp.seek(t, True)
        self.status.setText(th(f"{'Back' if d < 0 else 'Ahead'} {abs(d):g} s · Ctrl+←/→ again to go further"))

    def toggle_cam2(self):
        """V: open / close the camera 2 window; the first time, pick camera B's footage and sync it by sound."""
        import cam2
        w = getattr(self, "_cam2", None)
        if w is not None and w.isVisible():
            w.close()
            self._cam2 = None
            return
        if getattr(self, "_cam2_sync", False):
            self.status.setText("Camera 2 is still being lined up; its window opens by itself.")
            return
        cfg = cam2.load(self.m.mid)
        if cfg is None or not Path(cfg["file"]).exists():
            if not self.raw_file.exists():
                self._no_recording()
                return
            box = QMessageBox(self)
            box.setWindowTitle(APP_NAME)
            box.setText("Add a second camera to this match: pick its footage (a folder of its video files, or one "
                        "file). The app lines it up with your camera by the sound of the ball, so the camera's "
                        "date and time don't matter. Takes a minute or two.")
            bf = box.addButton("Choose folder…", QMessageBox.AcceptRole)
            bv = box.addButton("Choose one video…", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            start = str(Path.home() / "Desktop")
            if box.clickedButton() is bf:
                src = QFileDialog.getExistingDirectory(self, "Camera 2 footage folder", start)
            elif box.clickedButton() is bv:
                src, _ = QFileDialog.getOpenFileName(self, "Camera 2 video", start,
                                                     "Videos (*.mp4 *.mov *.m4v *.mkv *.avi *.mts);;All files (*.*)")
            else:
                return
            if not src:
                return
            from PySide6.QtWidgets import QProgressDialog
            dlg = QProgressDialog("Lining up camera 2 by sound (joining its files first if there are several)…",
                                  None, 0, 0, self)
            dlg.setWindowTitle(APP_NAME)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)
            dlg.show()
            lines = []

            self._cam2_sync = True                       # Esc only hides the progress window: no second one on top

            def done(cfg):
                self._cam2_sync = False
                dlg.close()
                log_event(f"camera 2 synced: {cfg}")
                warn = "" if cfg.get("quality", 0) >= 1.3 else ("\n\nThe sound match is weak: check it is the "
                                                                 "same match.")
                more = "\n\nBweh now also looks at camera 2 in the background: see the Jobs tab."
                try:
                    self.win.app.cam2_job(self.m.mid)
                except Exception as ex:  # noqa: BLE001
                    log_event(f"camera 2 analysis not queued: {ex}")
                    more = ""
                QMessageBox.information(self, APP_NAME, f"Camera 2 is lined up: it runs {cfg['a']:+.1f} s from "
                                        f"your camera, checked at {cfg['windows']} places in the match." + warn + more)
                self._open_cam2(cfg)

            def fail(m):
                self._cam2_sync = False
                dlg.close()
                QMessageBox.warning(self, APP_NAME, f"Couldn't line up camera 2: {m}")
            run_bg(lambda: cam2.setup(self.m.mid, src, log=lines.append), done=done, fail=fail)
            return
        self._open_cam2(cfg)

    def _open_cam2(self, cfg):
        if not self.raw_mode:
            self.rawchk.setChecked(True)
        self._cam2 = Cam2Window(self, cfg)
        self._cam2.show()

    def servers_dialog(self):
        """Which player serves first for each team on this point's scoreboard."""
        k, seg = self.m.seg_of(self.cur)
        teams = self.m.team_players(self.cur)
        if any(len(p) != 2 for p in teams):
            QMessageBox.information(self, APP_NAME, "The team names need both players, like AB/CD (Players).")
            return
        cur = (self.m.data.get("first_servers") or {}).get(str(k)) or {}
        sts = getattr(self.m, "last_states", None) or self.m.resolve()[2]
        auto = self.m.auto_first_servers(k, sts)
        dlg = QDialog(self)
        dlg.setWindowTitle("Who serves first")
        form = QFormLayout(dlg)
        if len(self.m.segments()) > 1:          # the user 2026-12-12: it follows the point you're on, so say which
            form.addRow(QLabel(th(f"<b>Scoreboard {k + 1} of {len(self.m.segments())}</b>, from point {int(seg['from']) + 1}: "
                                  f"the one for the point you're on. For another line-up, go to one of its points first.")))
        boxes = []
        for t, pl in enumerate(teams):
            cb = QComboBox()
            cb.addItem("not set", "")
            for p in pl:
                cb.addItem(p + ("  (detected from shirt colour)" if auto.get(str(t)) == p else ""), p)
            cb.setCurrentIndex(max(0, cb.findData(cur.get(str(t)) or auto.get(str(t), ""))))
            form.addRow(f"First server for {'/'.join(pl)}", cb)
            boxes.append(cb)
        form.addRow(QLabel(th("<span style='color:#5a6578'>Partners take turns on their team's service games, so "
                           "this sets every game of this scoreboard" + (" (from the partner change on)" if k else "")
                           + ". The scoreboard shows a ball beside the server.</span>")))
        row = QHBoxLayout()
        ok = QPushButton("Save")
        ok.setDefault(True)
        ok.clicked.connect(dlg.accept)
        c = QPushButton("Cancel")
        c.clicked.connect(dlg.reject)
        row.addWidget(ok)
        row.addWidget(c)
        form.addRow(row)
        if dlg.exec() != QDialog.Accepted:
            return
        self.m.set_first_servers(k, {str(t): cb.currentData() for t, cb in enumerate(boxes)})
        self._box_key = None
        self.draw()

    def join_next(self):
        """J: this point and the next are one rally the cut split in two: join them (the user 2026-12-09). Logged as a
        merge, so the cutter learns "one point, split", not "not a point"."""
        i = self.cur
        if not (0 <= i < len(self.m.points) - 1):
            self.status.setText("There is no next point to join this one with.")
            return
        if self._points_locked():
            return
        (s, _), (_, e) = self.m.points[i], self.m.points[i + 1]
        self.vp.player.pause()
        if QMessageBox.question(self, APP_NAME, f"Join points {i + 1} and {i + 2} into one point ({hms(s, True)} to "
                                f"{hms(e, True)})? Use this when the cut split one rally in two.\n\nWho won comes "
                                f"from point {i + 2} (the end of the rally), else point {i + 1}. Your marks on later "
                                "points move back with them.") != QMessageBox.Yes:
            return
        try:
            self.m.merge_next(i)
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        log_event(f"joined points {i + 1} and {i + 2}: {s:.1f}-{e:.1f}")
        self._points_changed(i, f"Points {i + 1} and {i + 2} are now one: <b>point {i + 1}</b>, {hms(s, True)} to "
                                f"{hms(e, True)}.")

    def remove_added(self):
        i = self.cur
        if i not in self.m.added or self._points_locked():
            return
        s, e = self.m.points[i]
        if QMessageBox.question(self, APP_NAME, f"Remove point {i + 1} ({hms(s, True)} to {hms(e, True)}), which you "
                                "added? Marks on later points move back with them.") != QMessageBox.Yes:
            return
        try:
            self.m.remove_added_point(i)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        log_event(f"removed added point {i + 1}: {s:.1f}-{e:.1f}")
        self._points_changed(max(0, i - 1), f"Removed the point you added at {hms(s, True)}.")

    def _find_ui(self, on):
        """The buttons of the search: Stop, Add point here and (more gaps to try) Next gap show only while finding."""
        self.findbtn.setText("Stop finding (Esc)" if on else "Find missing point…")
        self.addbtn.setVisible(on)
        self.nextgapbtn.setVisible(bool(on and self._fcands and self._fci + 1 < len(self._fcands)))

    def _end_finding(self):
        """Something else was picked: the search is over, and its button and text say so (2026-12-29)."""
        if getattr(self, "_finding", None) is None:
            return
        self._finding = self._fcands = None
        self._find_ui(False)
        if "Finding" in self.status.text():
            self.status.setText("Stopped finding.")

    def stop_finding(self, msg="Stopped finding."):
        self._finding = None
        self._fcands = None
        self._find_ui(False)
        self.status.setText(th(msg))
        self.go(self.cur, play=False)

    def find_missing(self):
        """F: play the raw footage between the previous point and this one; A at the serve adds the point. On a point
        with a missing-point note (or a "check guess" pointing at one), F goes to the gap in that game where racket
        sounds were heard, best first, and F again tries the next one (the user 2026-12-09)."""
        self._hold = self._held_end = False     # else Space went on with the next clip instead of pausing the search
        cands = getattr(self, "_fcands", None)
        if getattr(self, "_finding", None) is not None:
            if cands and self._fci + 1 < len(cands):
                self._fci += 1
                self._find_candidate()
                return
            self._fcands = None
            self.stop_finding()
            return
        if not self.raw_file.exists():
            self._no_recording()
            return
        if not self.raw_mode:
            self.rawchk.setChecked(True)
        i = self.cur
        sc = self.scores[i] if i < len(self.scores or []) else {}
        j = i if (sc or {}).get("missing_before") and (sc or {}).get("missing_winner") not in (0, 1) else \
            (getattr(self.m, "check_why", None) or {}).get(i)
        self._fcands = None
        if j is not None:
            try:
                cands = self.m.gap_candidates(j, self.scores)
            except Exception as ex:  # noqa: BLE001
                cands = []
                log_event(f"gap candidates failed: {ex}")
            if cands:
                self._fcands, self._fci, self._fj = cands, 0, j
                self._find_candidate()
                return
        g0, g1 = self.m.gap(i)
        if g1 - g0 < 4:
            self.status.setText(th(f"There's no footage between point {i} and point {i + 1} (they follow straight on)."))
            return
        rallies = self.m.gap_rallies(i)
        self._finding = i
        t0 = max(self.m.points[i - 1][0] if i else 0.0, g0 - 8.0)
        self._stop_at = g1 + 1.0
        self.vp.seek(t0, True)
        heard = ", ".join(hms(a - g0) for a, _ in rallies[:6])
        self._find_ui(True)
        self.status.setText(
            th(f"<b>Finding a missed point before point {i + 1}</b>: {hms(g1 - g0)} between the clips, playing from 8 s "
            f"before the gap. " + (f"Rallies heard {heard} into the gap. " if rallies else "No rally heard. ") +
            "<b>← / →</b> jump 5 s, <b>Space</b> pause, <b>A</b> (Add point here) just before the serve adds the point (it may start "
            "inside the previous clip), <b>Esc</b> stops."))
        log_event(f"find missing before point {i + 1}: gap {g0:.1f}-{g1:.1f}, rallies {rallies}")

    def _find_candidate(self):
        """Play the gap of the current candidate from a few seconds before the first strike heard in it."""
        k, t1, n, rallies = self._fcands[self._fci]
        g0, g1 = self.m.gap(k)
        self._finding = k
        self._stop_at = g1 + 1.0
        self.vp.seek(max(0.0, g0 - 2.0), True)
        left = len(self._fcands) - self._fci - 1
        what = f"the {'longest' if self._fci == 0 else 'next longest'} gap in that game ({hms(n)})"
        self._find_ui(True)
        self.status.setText(th(
            f"<b>Finding the point missing before point {self._fj + 1}</b>: {what}, between point {k} and point "
            f"{k + 1} (gap {self._fci + 1} of {len(self._fcands)}). <b>← / →</b> jump 5 s. <b>A</b> (Add point here) just "
            "before the serve adds the point; " + (f"<b>F</b> (Next gap) tries the next one ({left} more); " if left else "") +
            "<b>Esc</b> stops."))
        log_event(f"find missing before point {self._fj + 1}: candidate gap before {k + 1}, first strike {t1:.1f}, "
                  f"{n} s")

    def adjust_clip(self, ds, de):
        """[ / ] (Shift = the other way): this point's clip starts / ends a second earlier or later, from the raw
        footage. Marks stay put; the points video is remade when this window closes."""
        i = self.cur
        if self._no_recording():
            return
        s0, e0 = self.m.points[i]
        try:
            s, e = self.m.adjust_point(i, s0 + ds, e0 + de)
        except Exception as ex:  # noqa: BLE001
            self.status.setText(th(f"Could not change the clip: {esc(str(ex))}"))
            return
        self._clips_changed = True
        self._row_times()
        log_event(f"adjust point {i + 1}: {s0:.1f}-{e0:.1f} -> {s:.1f}-{e:.1f}")
        hit = (ds and abs((s - s0) - ds) > 0.01) or (de and abs((e - e0) - de) > 0.01)
        self.status.setText(
            th(f"<b>Point {i + 1}</b>: clip now {hms(s, True)} – {hms(e, True)} (start {s - s0:+.1f} s, end {e - e0:+.1f} s)"
            + (" — <span style='color:#c4314b'>stopped at the neighbouring point</span>" if hit else "")
            + ". <b>[</b> / <b>]</b> start earlier / end later, with Shift the other way. The points video is made "
              "again when you close this window."))
        if not self.raw_mode:
            self.rawchk.setChecked(True)          # the cut video is out of date now: watch the raw footage
        elif self.preview and de and not ds:      # end moved: replay just the last 3 s of the new cut
            self.cur = i
            self._stop_at = e
            self._hold, self._held_end = True, False
            self.vp.seek(max(s, e - 3.0), True)
            self._refresh_tl()                    # redraw the block with the new end (keys path too, not just handles)
        else:
            self.go(i, play=True)
            if self.preview:
                self._hold, self._held_end = True, False
        self._rescore_async()                     # the clip's times are part of what the guesses go by

    def add_found(self):
        i = getattr(self, "_finding", None)
        if i is None:
            self.status.setText("A adds a point while finding one: press F on the point after the gap first.")
            return
        t = self.vp.position()
        g0, g1 = self.m.gap(i)
        lo = self.m.points[i - 1][0] + 1.0 if i else 0.0
        if g1 < t <= g1 + 1.5 and i < len(self.m.points):       # paused at the search's end, just inside the next clip (2026-12-29)
            self.status.setText(th(f"<b>Finding</b>: the gap ends here, this is already point {i + 1}. Press <b>←</b> to go back to the missed "
                                   "serve, then <b>A</b>."))
            return
        if not (lo <= t <= g1):
            # backed up (or played on) past a neighbouring point: the serve belongs to that other gap (the user 3274: F on
            # 59, then ← past 58 and 57). Use the gap the video is actually in.
            j = next((k for k, pt in enumerate(self.m.points) if pt[0] > t), len(self.m.points))
            lo_j = self.m.points[j - 1][0] + 1.0 if j else 0.0
            last = j == len(self.m.points)
            if t < lo_j:
                self.status.setText("The video is inside a point's serve, not in a gap. ← / → move 5 s.")
                return
            if QMessageBox.question(
                    self, APP_NAME, "The video is now after the last point. Add the missing point there?" if last else
                    f"The video is now before point {j + 1}, not point {i + 1} (you went past "
                    f"point{'s' if abs(j - i) > 1 else ''} {', '.join(str(k + 1) for k in range(min(i, j), max(i, j)))}"
                    f"). Add the missing point before point {j + 1}?") != QMessageBox.Yes:
                return
            i = j
            g0, g1 = self.m.gap(i)
            lo = lo_j
        s = max(lo, t - 0.5)
        e = self.m.suggest_end(i, t)
        self.vp.player.pause()
        if g1 - t < 4.0 and i < len(self.m.points):
            # the next clip starts right after this serve: it is this point, started late (3274 points 57/58). Move
            # its start back instead of adding a 1-second point.
            if QMessageBox.question(
                    self, APP_NAME, f"Point {i + 1} starts only {g1 - t:.1f} s after this serve, so it is probably this "
                    f"same point, started late." + "\n\n" + f"Start point {i + 1} here ({hms(s, True)}) instead of adding a new "
                    "point? (Your marks stay where they are.)") == QMessageBox.Yes:
                self._finding = None
                self._find_ui(False)
                self.m.adjust_point(i, s=s)
                self._clips_changed = True
                log_event(f"start of point {i + 1} moved to {s:.1f} (A at {t:.1f})")
                self.go(i, play=True)
                self._rescore_async()
                self.status.setText(th(f"<b>Point {i + 1}</b> now starts at {hms(s, True)}. The points video is made "
                                    "again when you close this window."))
                return
        if self._points_locked():
            return
        if QMessageBox.question(
                self, APP_NAME,
                f"Add a point from {hms(s, True)} to {hms(e, True)} (recording time) as the new point {i + 1}?"
                + (f"\n\nPoint {i} ran on into this serve, so it will end just before it." if s < g0 else "")
                + "\n\n"
                "Your marks on later points move along with them.") != QMessageBox.Yes:
            return
        self._finding = None
        self._find_ui(False)
        try:
            self.m.insert_point(i, s, e)
        except Exception as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        log_event(f"added point {i + 1}: {s:.1f}-{e:.1f}")
        self._points_changed(i, f"Added <b>point {i + 1}</b>, {hms(s, True)} to {hms(e, True)}. Who won it?")

    def _pairings(self):
        """The line-ups typed in Who played, then every way to split the 4 named players into two teams, as (near team
        name, far team name) both ways round, so nobody has to be identified again when partners change."""
        pn = self.m.data.get("player_names") or {}
        ids = [k for k in sorted(pn, key=lambda x: int(x) if str(x).isdigit() else 0) if str(pn[k]).strip()]
        vt = self.m.video_teams(self.cur)              # line-ups: the 4 the video sees on court at this point
        if vt and len(ids) > 4 and all(str(p) in ids for t in vt for p in t):
            ids = [str(p) for t in vt for p in t]
        out = []
        # the user 2026-12-12 (3278): a new group came on and the list only offered the first 4 players. The line-ups
        # typed in Who played come first, both ways round (near / far end)
        try:
            for r in self.m.lineups_told():
                t = [("/".join(n for n in team if str(n).strip())) for team in (r.get("teams") or [])[:2]]
                if len(t) == 2 and all(t):
                    for pr in ((t[0], t[1]), (t[1], t[0])):
                        if pr not in out:
                            out.append(pr)
        except Exception:  # noqa: BLE001
            pass
        if len(ids) != 4:
            return out
        a, b, c, d = ids
        for t1, t2 in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
            n1 = "/".join(str(pn[x]).strip() for x in t1)
            n2 = "/".join(str(pn[x]).strip() for x in t2)
            for pr in ((n1, n2), (n2, n1)):
                if pr not in out:
                    out.append(pr)
        return out

    def segment_dialog(self):
        """P: a fresh scoreboard from the current point (new pairing, or a tiebreak to wrap up), or remove one."""
        i = self.cur
        if i == 0:
            self.status.setText("The first scoreboard is set in Match setup → Players. New scoreboard here… is for a later "
                                "point where partners change or a tiebreak starts.")
            return
        cur = next((x for x in self.m.data.get("segments") or [] if int(x.get("from", -1)) == i), None)
        prev = self.m.seg_of(i - 1)[1]
        dlg = QDialog(self)
        dlg.setWindowTitle(f"New scoreboard from point {i + 1}")
        form = QFormLayout(dlg)
        kind = QComboBox()
        for k, v in self.m.SEG_KINDS.items():
            kind.addItem(v, k)
        kind.setCurrentIndex(max(0, kind.findData((cur or {}).get("kind", "sets"))))
        form.addRow("What starts here", kind)
        opts = self._pairings()
        pair = QComboBox()
        pair.setEditable(False)
        for n1, n2 in opts:
            pair.addItem(f"{n1}  (near end)   vs   {n2}  (far end)", (n1, n2))
        if opts:
            # the user 2026-12-12: people the app hasn't found go through Who played (it then finds them, and the
            # serve dot and the serve checks know who they are), never typed straight into a scoreboard
            pair.addItem("New people on court…  (add their line-up in Who played)", "new")
        nA, nB = QLineEdit(), QLineEdit()
        start_names = (cur or {}).get("names") or (prev["names"] if cur is None and not opts else None)
        if opts:
            form.addRow("Teams", pair)
            if start_names:
                # findData never finds a pair of names: the box stayed on the first choice and Save wrote that (2026-12-29)
                j = next((k for k, o in enumerate(opts) if list(o) == list(start_names)), -1)
                if j < 0:
                    pair.insertItem(0, f"{start_names[0]}  (near end)   vs   {start_names[1]}  (far end)", tuple(start_names))
                    j = 0
                pair.setCurrentIndex(j)
            else:                                      # suggest the first pairing that differs from the last one
                for j, (n1, n2) in enumerate(opts):
                    if {n1, n2} != set(prev["names"]):
                        pair.setCurrentIndex(j)
                        break
        else:
            nA.setText(th((start_names or ["", ""])[0])); nB.setText(th((start_names or ["", ""])[1]))
            form.addRow("Team 1 (near end now) = key 1", nA)
            form.addRow("Team 2 (far end now) = key 2", nB)
            form.addRow(QLabel(th("<span style='color:#5a6578'>Tip: name the 4 players once (Players) and this becomes a "
                               "pick list.</span>")))
        fs = QComboBox()
        fs.addItems(["Team 1 (near end)", "Team 2 (far end)"])
        fs.setCurrentIndex(int((cur or {}).get("first_server", 0)))
        form.addRow("Serves first", fs)
        row = QHBoxLayout()
        ok = QPushButton("Save")
        ok.setDefault(True)
        row.addWidget(ok)
        rm = QPushButton("Remove this scoreboard")
        rm.setVisible(cur is not None)
        row.addWidget(rm)
        cancel = QPushButton("Cancel")
        row.addWidget(cancel)
        form.addRow(row)
        res = {}
        ok.clicked.connect(lambda: (res.update(act="save"), dlg.accept()))
        rm.clicked.connect(lambda: (res.update(act="remove"), dlg.accept()))
        cancel.clicked.connect(dlg.reject)
        if dlg.exec() != QDialog.Accepted:
            return
        if res.get("act") == "remove":
            self.m.set_segment(i, None)
            log_event(f"scoreboard at point {i + 1} removed")
        elif opts and pair.currentData() == "new":
            self.status.setText(th(f"Add the new line-up in Who played: the app finds the players again, then name them "
                                   f"in Players. If the new scoreboard doesn't start at point {i + 1}, choose New scoreboard here… again there."))
            self.open_setup(focus=self.lued)
            return
        else:
            names = list(pair.currentData()) if opts else [nA.text().strip() or "Team 1", nB.text().strip() or "Team 2"]
            self.m.set_segment(i, {"kind": kind.currentData(), "names": names, "first_server": fs.currentIndex()})
            log_event(f"scoreboard at point {i + 1}: {kind.currentData()} {names}")
        self.scores = self.m.scores()
        self.draw()
        self.tree.setFocus()

    def next_check(self, d):
        """C / Shift+C: jump to the next / previous point to check (wraps around)."""
        if not self.m.data.get("show_guesses", False):
            self.guesses.setChecked(True)          # the check list is made of the guesses: show them
            if not self.m.data.get("show_guesses", False):
                self.setup()
        todo = self.to_check()
        if not todo:
            self.status.setText("Nothing left to check: every point is marked or confidently guessed.")
            return
        nxt = [k for k in todo if k > self.cur] if d > 0 else [k for k in todo if k < self.cur][::-1]
        self.go(nxt[0] if nxt else (todo[0] if d > 0 else todo[-1]))

    def accept_suggestion(self):
        if not self.m.data.get("show_guesses", False):
            self.status.setText(th("Enter keeps the app's guess, but the guesses are off. Press <b>1</b> or <b>2</b>, or tick <b>Show the "
                                   "app's guesses</b>."))
            return
        sg = self.m.suggestion(self.cur)
        if sg:
            self.mark(sg[0])

    def setup(self):
        with self.m.undo_group(None):
            self.m.setup({"names": self.names(), "first_server": self.fs.currentIndex(),
                          "match_tb": self.mtb.isChecked(), "show_guesses": self.guesses.isChecked()})
            self.scores = self.m.scores()
            if hasattr(self, "titleed"):
                self._auto_title()             # the teams go into the match name (until the user types their own)
                self._style_preview()
        self.draw()

    def _speed_cuts(self):
        """{speed: "m:ss" shorter} for this match's scored video."""
        L = self.m.scored_length()
        return {v: ("—" if v == 1.0 else _mmss(L - L / v)) for v, _ in self.m.SPEEDS}

    def _show_video_speed(self):
        if not hasattr(self, "sprows"):
            return
        cur, cuts = self.m.video_speed(), self._speed_cuts()
        try:
            for v, rb, cut in self.sprows:
                rb.setChecked(v == cur)
                cut.setText(cuts[v])
        except RuntimeError:                         # the table went with its window (2026-12-27: the error kept Before
            self.sprows = []                         # rendering from showing the change and "Make this my default")

    def _set_video_speed(self, v):
        v = float(v)
        if v != self.m.video_speed() or "video_speed" not in self.m.data:
            with self.m.undo_group("final video speed"):
                self.m.data["video_speed"] = v
                self.m.save()
        self._show_video_speed()
        name = dict(self.m.SPEEDS)[self.m.video_speed()]
        self.status.setText(th(f"Final video speed: {name} ({_spd(v)})."))

    def _set_watermark(self):
        v = self.wmbox.currentData()
        if v == self.m.data.get("watermark"):
            return
        with self.m.undo_group("Bweh mark"):
            self.m.data["watermark"] = v
            lay = dict(self.m.data.get("layout") or {})
            if lay.pop("mark", None) is not None:        # picked a corner: that corner, not where it was dragged
                self.m.data["layout"] = lay
            self.m.save()
        try:
            d = dict(self.win.app.load_settings().get("layout_default") or {})
            if d.pop("mark", None) is not None:
                self.win.app.save_settings({"layout_default": d})
        except Exception:  # noqa: BLE001
            pass
        self._mark_key = None
        self._update_mark()
        self.status.setText(th(f"Bweh mark: {self.wmbox.currentText().lower()}."))

    def _save_remembered(self):
        text = self.memed.text().strip()
        sets = self.m.parse_sets(text) if text else None
        if text and not sets:
            self.memnote.setText(th("<span style='color:#c4314b'>Couldn't read that: type each set as games, "
                                    "e.g. 7-5 6-2</span>"))
            return
        if (sets or None) == (self.m.data.get("remembered") or None):
            return
        with self.m.undo_group("final score you remember"):
            if sets:
                self.m.data["remembered"] = sets
            else:
                self.m.data.pop("remembered", None)
            self.m.save()
        self.scores = self.m.scores()
        self.draw()
        self._mem_note()

    def _mem_note(self):
        if not hasattr(self, "memnote"):
            return
        nm = self.names()
        mem = self.m.data.get("remembered")
        try:
            al = self.m.app_sets()
        except Exception:  # noqa: BLE001
            al = []
        app_s = " ".join(f"{x[2][0]}-{x[2][1]}" for x in al) if al else "nothing yet"
        if len(self.m.segments()) > 1:
            t = (f"<span style='color:#5a6578'>Every set in the order played, across partner changes; either team's "
                 f"games first. The app's score (each set's Team 1 first): <b>{app_s}</b>.")
        else:
            t = (f"<span style='color:#5a6578'>Either team's games first. The app's score ({esc(nm[0])} first): "
                 f"<b>{app_s}</b>.")
        if mem and al:
            appl = [x[2] for x in al]
            same = appl[:len(mem)] == self.m.remembered_fit(mem, appl)
            t += (" <span style='color:#2e7d32'>Matches.</span>" if same else
                  " <span style='color:#b36b00'>Different: the games to look at are in the Check column "
                  "(and in Show only these).</span>")
        else:
            t += " If you type what you remember, a difference points at the games where the score went wrong."
        self.memnote.setText(th(t + "</span>"))

    def _save_sets(self, plan, match_tb, extra=None):
        """Match setup's What was played changed: one undo step."""
        was = bool(self.m.data.get("camera_follows"))
        with self.m.undo_group("what was played"):
            for k, v in (extra or {}).items():               # games per set (Fast4), camera stays behind one player
                if v in (6, False):
                    self.m.data.pop(k, None)
                else:
                    self.m.data[k] = v
            self.mtb.blockSignals(True)
            self.mtb.setChecked(match_tb)
            self.mtb.blockSignals(False)
            if plan:
                self.m.data["sets_plan"] = plan
            else:
                self.m.data.pop("sets_plan", None)
            self.setup()
        if extra is not None and bool(extra.get("camera_follows")) != was and getattr(self.m, "points", None):
            self.m.save()
            self._refind_players()                         # who is near changes on the video too: find the ends again

    # ---- undo / redo (review.Match keeps the history on disk: it survives closing the window)
    def _refresh_undo(self):
        if not hasattr(self, "undobtn"):
            return
        u, r = self.m.undo_label(), self.m.redo_label()
        self.undobtn.setEnabled(bool(u))
        self.undobtn.setToolTip(th(f"Undo: {u} (Ctrl+Z)" if u else "Nothing to undo"))
        self.redobtn.setEnabled(bool(r))
        self.redobtn.setToolTip(th(f"Redo: {r} (Ctrl+Y)" if r else "Nothing to redo"))

    def undo(self, redo=False):
        if self._render_busy():
            return
        self.pick_text(None)
        was = len(self.m.points), set(self.m.added)
        try:
            res = self.m.redo() if redo else self.m.undo()
        except OSError as ex:
            log_event(f"undo not possible: {ex}")
            self.status.setText(th(f"<span style='color:#c4314b'><b>Nothing changed.</b></span> {esc(plain(ex))}"))
            return
        if not res:
            self.status.setText(th("Nothing to redo." if redo else "Nothing to undo."))
            return
        label, pts_changed = res
        if pts_changed and not self.raw_file.exists():      # a step that changed clips: put it back as it was
            self.m.undo() if redo else self.m.redo()
            self._no_recording()
            return
        word = "Redid" if redo else "Undid"
        log_event(f"{word.lower()}: {label}")
        if pts_changed and was == (len(self.m.points), set(self.m.added)):
            # only a clip's start or end moved back ([ / ] or a dragged edge): as light as the edit itself. The window
            # stays open, and the points video is made again when it closes (2026-12-24)
            self._clips_changed = True
            self._reload_ui()
            if not self.raw_mode:
                self.rawchk.setChecked(True)
            self.go(self.cur, play=False)
            self.status.setText(th(f"↶ {word}: {label}." + ("" if redo else " Ctrl+Y puts it back.")))
            return
        if pts_changed:                           # points came or went
            self._points_changed(self.cur, f"↶ {word}: {label}." + ("" if redo else " Ctrl+Y puts it back."))
            return
        self._reload_ui()
        self.status.setText(th(f"↶ {word}: {label}." + ("" if redo else " Ctrl+Y puts it back.")))

    def _reload_ui(self):
        """Show the match as it is now in self.m.data (after undo / redo) without saving anything."""
        self._drop_replay_panel()
        d = self.m.data
        ws = (self.nA, self.nB, self.fs, self.mtb, self.guesses, self.endbox)
        for w_ in ws:
            w_.blockSignals(True)
        try:
            nm = d.get("names") or ["Team 1", "Team 2"]
            self.nA.setText(th("" if nm[0] in ("Team 1", "TEAM A") else nm[0]))
            self.nB.setText(th("" if nm[1] in ("Team 2", "TEAM B") else nm[1]))
            self.fs.setCurrentIndex(int(d.get("first_server", 0)))
            self.mtb.setChecked(d.get("match_tb", True) is not False)
            self.guesses.setChecked(bool(d.get("show_guesses", False)))
            self.endbox.setCurrentIndex(max(0, self.endbox.findData(d.get("ending", "walkoff"))))
            if hasattr(self, "setsed"):
                self.setsed.set_from(d)
            if hasattr(self, "lued"):                # the undone names stayed there too, and were saved again (2026-12-30)
                self.lued.set_rows(self.m.lineups_told())
            if hasattr(self, "memed"):               # the undone text stayed, and leaving the box saved it again (2026-12-29)
                self.memed.setText(" ".join(f"{a}-{b}" for a, b in d.get("remembered") or []))
                self._mem_note()
            if hasattr(self, "wmbox"):
                v = d.get("watermark") or self.win.app.load_settings().get("watermark_default", "off")
                self.wmbox.setCurrentIndex(max(0, self.wmbox.findData(v)))
        finally:
            for w_ in ws:
                w_.blockSignals(False)
        if hasattr(self, "titleed"):
            for w_ in (self.titleed, self.kindbox, self.stylebox):
                w_.blockSignals(True)
            self.titleed.setText(d.get("title") or self.titleed.text())
            if d.get("kind") and d["kind"] != d.get("title"):
                self.kindbox.setCurrentText(d["kind"])
            from scoreboard_overlay import DEFAULT_STYLE
            self.stylebox.setCurrentIndex(max(0, self.stylebox.findData(d.get("board_style") or DEFAULT_STYLE)))
            if hasattr(self, "bigchk"):
                self.bigchk.blockSignals(True)
                self.bigchk.setChecked(d.get("big_points", True) is not False)
                self.bigchk.blockSignals(False)
            self._title_auto = d.get("title_auto", not d.get("title"))
            for w_ in (self.titleed, self.kindbox, self.stylebox):
                w_.blockSignals(False)
            self._show_title()
            self._style_preview()
        self.scores = self.m.scores()
        self._box_key = None
        self.draw()
        self._select_row(scroll=False)

    def suggest(self):
        self.sbtn.setEnabled(False)
        self.sbtn.setText("Suggesting…")
        was = list(self.m.points)

        def work():
            r = subprocess.run([console_python(), "suggest_winners.py", self.m.mid, "--write"], cwd=SRC,
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                raise RuntimeError((r.stdout + r.stderr).strip()[-1200:] or f"exit code {r.returncode}")
            return r.stdout.strip().splitlines()[-1:] or [""]

        def done(last):
            self.sbtn.setEnabled(True)
            self.sbtn.setText("Guess winners again")
            if self.win.reviews.get(self.m.mid) is not self:
                return                                 # closed meanwhile: the guesses are in the match's folder
            if list(self.m.points) != was:             # points came, went or moved: these guesses are for the old numbers
                self.suggest()
                return
            self.m.reload_foreign()
            self.draw()
            n = sum(1 for i in range(len(self.m.points)) if self.m.suggestion(i))
            fs = self.m.data.get("suggested_first_server")
            if fs in (0, 1) and not self.m.data["winners"] and fs != self.fs.currentIndex():
                self.fs.setCurrentIndex(fs)            # nothing marked yet: take the suggested first server too
                self.setup()
            self.status.setText(th(f"{n} suggested winners. Enter accepts the one for the current point; "
                                f"orange = low confidence."
                                + (f" Suggested first server: Team {fs + 1}." if fs in (0, 1) else "")))

        def fail(msg):
            self.sbtn.setEnabled(True)
            self.sbtn.setText("Guess winners again")
            QMessageBox.warning(self, APP_NAME, "Suggesting winners failed:\n\n" + msg)
        run_bg(work, done=done, fail=fail)

    def _tick(self):
        sf = self.m.out / "suggested_winners.json"
        sft = sf.stat().st_mtime if sf.exists() else 0
        if self.m.reload_foreign() or sft != getattr(self, "_sft", 0):   # new suggestions written by another tool
            self._sft = sft
            self.draw()
        st = self.m.render_status
        if st.startswith("rendering") != getattr(self, "_was_rendering", False) or st.startswith("rendering"):
            self._was_rendering = st.startswith("rendering")
            self._draw_steps()                    # the step line says it's being made, then what comes next
        if st:
            col = "#c4314b" if "failed" in st else "#1f8f5a" if st.startswith("done") else "#8a6d00"
            if st.startswith("done:"):
                # just the file name (the full path ran off the screen); full path on hover, folder one click away
                p, note = Path(st[5:].strip()), getattr(self.m, "render_note", "")     # named after the match
                self._done_file = p
                if st == getattr(self, "_done_shown", None):         # said once: closing it is for good
                    self.playout.setVisible(p.exists())
                    self.rbtn.setEnabled(True)
                    return
                self._done_shown = st
                self.status.setText(th(f"<span style='color:{col}'>Done: <b>{esc(p.name)}</b>.</span> "
                                    f"<a href='folder'>Show in folder</a>" + (f"<br>{esc(note)}" if note else "")))
                self.status.setToolTip(th(str(p)))
                self.status.setTextInteractionFlags(Qt.TextBrowserInteraction)
                if not getattr(self, "_folder_link", False):
                    self.status.linkActivated.connect(lambda _: self._show_done())
                    self._folder_link = True
            else:
                last, self._done_shown = getattr(self, "_done_shown", None), st
                if "failed" in st:
                    if st != last:                       # once: it came back every 2 s over everything else (2026-12-29)
                        log_event(st)
                        self.status.setText(th(f"<span style='color:{col}'>The video couldn't be made.</span> Try again. If it "
                                               "fails again: Help → Report a problem."))
                        self.status.setToolTip(th(st))
                elif last is None or not str(last).startswith("rendering") or self.status.text() == getattr(self, "_prog", ""):
                    self.status.setText(th(f"<span style='color:{col}'>{esc(st)}</span>"))   # never over another message
                    self.status.setToolTip(th(st if len(st) > 60 else ""))
                    self._prog = self.status.text()
            self.playout.setVisible(st.startswith("done") and self.m.final_file().exists())
            self.rbtn.setEnabled(not st.startswith("rendering"))

    def render(self):
        if self.win._needs_recording(self.m.mid):
            return
        ws = self.m.data.get("winners", {})
        play = sum(e - s for i, (s, e) in enumerate(self.m.points) if ws.get(str(i)) != "x") / 60
        info = (f"It will be about {play:.0f} min long. Making it takes roughly "
                f"{max(1, round(play * 0.35)):.0f}-{max(2, round(play * 0.6)):.0f} min on this PC (longer while "
                "another job is running).")
        if not self._render_check(info):
            return
        self.m.start_render()
        self._tick()

    def _look_now(self, mkey, skey, s):
        """This match's value for a look option (its own choice, else the Settings default)."""
        if mkey == "video_speed":
            return self.m.video_speed()
        if mkey == "straighten":
            return self.m.data.get("straighten") or s.get("straighten", "zoom")
        return self.m.data.get(mkey) or look_default(s, skey)

    def _set_look(self, mkey, v):
        """Change one look option for this match, through the same paths Match setup used."""
        if mkey == "video_speed":
            self._set_video_speed(v)
        elif mkey == "board_style":
            self.stylebox.setCurrentIndex(max(0, self.stylebox.findData(v)))
            self._set_style()
        elif mkey == "watermark":
            self.wmbox.setCurrentIndex(max(0, self.wmbox.findData(v)))
            self._set_watermark()
        elif mkey == "ending":
            self.endbox.setCurrentIndex(max(0, self.endbox.findData(v)))
            self.m.setup({"ending": v})
        elif mkey == "straighten":
            self.m.setup({"straighten": v})

    def _save_default(self, d):
        """Make this my default: also in the Settings page if it is open, or its Save would put the old choice back."""
        self.win.app.save_settings(d)
        pg = getattr(self.win, "setp", None)
        if pg is not None and getattr(pg, "_was", None) is not None:
            pg.look.set({**self.win.app.load_settings(), **pg.look.get(), **d})        # its other unsaved changes stay
            pg._was.update(d)

    def _look_group(self):
        """Before rendering → This video (2026-12-23): the look options, starting from the Settings defaults. A row
        changed for this match is outlined and offers Make this my default (writes Settings)."""
        g = QGroupBox("This video (starts from your Settings)")
        f = QFormLayout(g)
        s = self.win.app.load_settings()
        cuts = self._speed_cuts()
        for skey, mkey, label, opts in look_options():
            b = QComboBox()
            b.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            for v, t in opts:
                if mkey == "video_speed" and v != 1.0:
                    t += f" · {cuts[v]} shorter"
                b.addItem(t, v)
            b.setCurrentIndex(max(0, b.findData(self._look_now(mkey, skey, s))))
            mk = QLabel(th("<a href='#'>Make this my default</a>"))
            mk.setToolTip("New matches start with this (changes it in Settings → How your videos look)")
            row = QHBoxLayout()
            row.addWidget(b)
            row.addWidget(mk)
            row.addStretch(1)
            if mkey == "board_style":
                col = QVBoxLayout()
                col.addLayout(row)
                bd = QLabel(th("<a href='#'>Make this my default</a>"))
                bd.setToolTip("New matches start with this (changes it in Settings → How your videos look)")

                def big_diff(_=None, bd=bd):
                    bd.setVisible(self.bigchk.isChecked()
                                  != (self.win.app.load_settings().get("big_points_default", True) is not False))

                def big_default(_, bd=bd):
                    self._save_default({"big_points_default": self.bigchk.isChecked()})
                    self.status.setText(f"{BIG_TAB}: new matches now start with it {'on' if self.bigchk.isChecked() else 'off'}.")
                    bd.hide()
                bd.linkActivated.connect(big_default)
                self._big_diff = big_diff            # unhooked when the window closes: the checkbox outlives it
                self.bigchk.toggled.connect(big_diff)
                br = QHBoxLayout()
                br.addWidget(self.bigchk)
                br.addWidget(bd)
                br.addStretch(1)
                col.addLayout(br)
                col.addWidget(self.stylepv)
                big_diff()
                self._style_preview()
                self.bigchk.show()                   # hidden again after the last Before rendering
                self.stylepv.setVisible(not low_screen(self))      # no room for the sample on a low screen
                f.addRow(label, col)
            else:
                f.addRow(label, row)

            def show(b=b, mk=mk, skey=skey):
                diff = b.currentData() != look_default(self.win.app.load_settings(), skey)
                mk.setVisible(diff)
                b.setStyleSheet(th("QComboBox{border:1px solid #2f6fd6; border-radius:3px; padding:2px 24px 2px 6px}") if diff else "")

            def changed(_, b=b, mkey=mkey, show=show):
                self._set_look(mkey, b.currentData())
                show()

            def make_default(_, b=b, skey=skey, show=show, label=label):
                self._save_default({skey: b.currentData()})
                self.status.setText(th(f"{esc(label)}: new matches now start with {esc(b.currentText())}."))
                show()
            b.activated.connect(changed)
            mk.linkActivated.connect(make_default)
            show()
        rb = QCheckBox(RUMBLE)
        rb.setToolTip(RUMBLE_TIP)
        rb.setChecked(self.m.rumble())
        ls = QPushButton("Listen")
        ls.setAutoDefault(False)
        ls.setToolTip("Plays this match's noisiest point twice: as recorded, then with less rumble")
        ls.clicked.connect(lambda: self.rumble_preview(ls))
        mk = QLabel(th("<a href='#'>Make this my default</a>"))
        mk.setToolTip("New matches start with this (changes it in Settings → How your videos look)")

        def rshow():
            mk.setVisible(rb.isChecked() != (self.win.app.load_settings().get("rumble_default") is True))

        def rset(on):
            self.m.setup({"rumble": bool(on)})
            rshow()

        def rdef(_):
            self._save_default({"rumble_default": rb.isChecked()})
            self.status.setText(f"{RUMBLE}: new matches now start with it {'on' if rb.isChecked() else 'off'}.")
            rshow()
        rb.clicked.connect(rset)
        mk.linkActivated.connect(rdef)
        rs = QHBoxLayout()
        for x in (rb, ls, mk):
            rs.addWidget(x)
        rs.addStretch(1)
        rshow()
        f.addRow("Sound", rs)
        rp = QPushButton("Move back to the usual places")
        rp.setToolTip("Put the scoreboard and the Bweh mark back in their usual places")
        rp.clicked.connect(lambda: self._reset_pos())
        rr = QHBoxLayout()
        rr.addWidget(rp)
        rh = QLabel("The scoreboard and the Bweh mark can also be dragged on the video.")
        rh.setStyleSheet(th("color:#5a6578"))
        rr.addWidget(rh, 1)
        f.addRow("", rr)
        return g

    def _render_check(self, info):
        """Before rendering (the user 2026-12-04): one list of what's still shaky, each line jumps to its point, so a
        wrong set is caught before the video is made and uploaded. True = render."""
        self.scores = self.m.scores()
        sc = self.scores
        w = self.m.data.get("winners", {})
        try:
            g = self.m.guesses()
        except Exception:  # noqa: BLE001
            g = {}
        nm = self.names()
        items = []
        for i in self.to_check():
            e = sc[i] if i < len(sc) else {}
            if e.get("flag"):
                why = "⚠ " + note_text(e["flag"])
            elif w.get(str(i)) is None and g.get(i):
                why = f"not marked, guess only {round(g[i][1] * 100)} % ({nm[g[i][0]]})"
            elif w.get(str(i)) is None:
                why = "not marked, no guess"
            else:
                why = "the score isn't settled from here"
            items.append((i, f"Point {i + 1} · {e.get('label', '')} · {why}"))
        fin = self.m.final()
        d = QDialog(self)
        d.setWindowTitle("Before rendering")
        d.resize(720, min(640, (d.screen() or QApplication.primaryScreen()).availableGeometry().height() - 40))
        lay = QVBoxLayout(d)
        res = ""
        segr = []
        try:
            if len(self.m.segments()) > 1:        # partners changed: a result per line-up, not one mixed-up score
                from scoreboard_overlay import result_text
                segr = [result_text([str(x) for x in n], st_) for n, st_ in self.m.seg_results() if st_]
        except Exception:  # noqa: BLE001
            segr = []
        if segr:
            res = ("Final scores:<br>" + "".join(f"&nbsp;&nbsp;<b>{esc(t)}</b><br>" for t in segr)
                   + ("(not settled)<br>" if fin and fin.get("unsure") else ""))
        elif fin and fin.get("sets"):
            try:
                from scoreboard_overlay import result_text
                rt = result_text([str(x) for x in (fin.get("names") or nm)], [tuple(x) for x in fin["sets"]])
            except Exception:  # noqa: BLE001
                rt = "  ".join(f"{a}-{b}" for a, b in fin["sets"])
            res = "Final score: <b>" + esc(rt) + "</b>" + (" (not settled)" if fin.get("unsure") else "") + "<br>"
        if items:
            head = (f"{res}<b>{len(items)} thing{'s' if len(items) != 1 else ''} still worth a look.</b> Click one to go "
                    f"there, or render anyway.")
        else:
            head = f"{res}<b>All clear:</b> every point is marked or confidently guessed and the score is settled."
        lb = QLabel(th(head + f"<br><span style='color:#5a6578'>{info}</span>"))
        lb.setWordWrap(True)
        lay.addWidget(lb)
        lst = QListWidget()
        lst.setWordWrap(True)
        for i, t in items:
            it = QListWidgetItem(t)
            it.setData(Qt.UserRole, i)
            lst.addItem(it)
        lst.setVisible(bool(items))
        lay.addWidget(lst, 1)
        long_n = len(self.m.maybe_long())
        if long_n:                       # ("only maybe-long" is gone, the user 2026-12-11: point at the stripes instead)
            ln = QLabel(th(f"<span style='color:#5a6578'>{long_n} clips may run long: they're striped on the "
                           "timeline.</span>"))
            ln.setWordWrap(True)
            lay.addWidget(ln)
        if not items:
            lay.addStretch(1)
        lay.addWidget(self._look_group())
        bb = QHBoxLayout()
        bb.addStretch(1)
        fix = QPushButton("Go back")
        go = QPushButton("Render now" if not items else "Render anyway")
        go.setDefault(not items)
        fix.setDefault(bool(items))
        bb.addWidget(fix)
        bb.addWidget(go)
        lay.addLayout(bb)
        fix.clicked.connect(d.reject)
        go.clicked.connect(d.accept)
        if items:
            fit_window(d, lst)

        def jump(it):
            d.reject()
            self.go(int(it.data(Qt.UserRole)), play=False)
        lst.itemClicked.connect(jump)
        self._render_dlg = d
        log_event(f"render check: {len(items)} items")
        ok = d.exec() == QDialog.Accepted
        self.bigchk.toggled.disconnect(self._big_diff)
        for w_ in (self.bigchk, self.stylepv):    # shared with Match setup's hidden widgets: they outlive this window
            w_.setParent(self)
            w_.hide()
        d.deleteLater()
        return ok

    def _draw_chips(self):
        """Game chips at the top right, a row per set (the user 2026-12-04): each set's games in order, filled in the winner's
        colour, bold when the receivers broke serve, hollow (dashed) when a point in it is flagged or worth a check.
        Click = go to the game's first point."""
        sc = self.scores or []
        chk = set(self.to_check()) if sc else set()
        games, cur = [], None
        seg_prev, off, top = 0, 0, 0       # partner changes: each scoreboard counts its sets from 1; number them on
        for i, e in enumerate(sc):
            if not e or e.get("done") or e.get("winner") == "x":   # "not a point" clips make no game (was a grey chip)
                continue
            sg = self.m.seg_of(i)[0]
            if sg != seg_prev:
                seg_prev, off = sg, top
            if cur is None or e.get("new_game") or sg != cur["seg"]:
                cur = {"i0": i, "set": off + len(e.get("sets") or []) + 1, "seg": sg, "server": e.get("server"),
                       "games": list(e.get("games") or [0, 0]), "tb": bool(e.get("tb")), "bad": False}
                top = max(top, cur["set"])
                games.append(cur)
            cur["i1"] = i
            cur["w"] = e.get("winner")
            cur["bad"] = cur["bad"] or i in chk or bool(e.get("flag"))
        key = tuple((x["i0"], x["i1"], x["set"], x.get("w"), x["bad"], x["i0"] <= self.cur <= x["i1"])
                    for x in games) + (tuple(self.names()),)
        if key == self._chip_key:
            return
        self._chip_key = key
        outer = self.chips.layout()
        while outer.count():
            it = outer.takeAt(0)
            if it.widget():
                it.widget().hide()               # gone at once (deleteLater runs only when the event loop gets to it)
                it.widget().deleteLater()
        multi = len(self.m.segments()) > 1
        last_set, last_seg, lay = None, None, None
        for x in games:
            nm = list(self.m.names_at(x["i0"])) if x["seg"] else self.names()
            pc = pair_cols(self.m, x["i0"])
            if x["set"] != last_set or lay is None:   # one row per set
                last_set = x["set"]
                row = QWidget()
                lay = QHBoxLayout(row)
                lay.setContentsMargins(0, 0, 0, 0)
                lay.setSpacing(3)
                outer.addWidget(row, 0, Qt.AlignLeft)
                lb = QLabel(th(f"<b>Set {x['set']}</b>"))
                lb.setStyleSheet(th("color:#5a6578; padding: 0 4px 0 0"))
                lb.setFixedWidth(lb.sizeHint().width() + 4)
                lay.addWidget(lb)
                if multi and x["seg"] != last_seg:      # a new pairing: its names, in its colours
                    pl = QLabel(th(f"<span style='color:{pc[0]}'>{esc(nm[0])}</span> <span style='color:#7d8796'>v"
                                   f"</span> <span style='color:{pc[1]}'>{esc(nm[1])}</span>"))
                    pl.setStyleSheet("font-size: 8pt; padding-right: 4px;")
                    lay.addWidget(pl)
                last_seg = x["seg"]
            wnr = x.get("w")
            g = list(x["games"])
            if wnr in (0, 1):
                g[wnr] += 1
            b = QPushButton("TB" if x["tb"] else f"{g[0]}-{g[1]}")
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)   # a short set's chips don't stretch to the longest
            brk = wnr in (0, 1) and x["server"] in (0, 1) and wnr != x["server"]
            here = x["i0"] <= self.cur <= x["i1"]
            fill = pc[wnr] if wnr in (0, 1) else "#9aa3b2"
            if x["bad"]:      # hollow = worth a check (the user 2026-12-04: a red border vanished on the red team)
                css = (f"background:transparent; color:{fill}; "
                       f"border:2px {'solid' if here else 'dashed'} {fill};")
            else:
                css = f"background:{fill}; color:white; border:2px solid {'#1d2633' if here else fill};"
            b.setStyleSheet(th(f"QPushButton {{ {css} border-radius:4px; padding:1px 5px; min-width:0; "
                               f"font-size:8pt; font-weight:{'bold' if brk else 'normal'}; }}"))
            b.setToolTip(th(f"Set {x['set']}, {'tiebreak' if x['tb'] else 'game'} from point {x['i0'] + 1}: "
                            f"{esc(nm[wnr]) + ' won' if wnr in (0, 1) else 'undecided'}"
                            f"{' (break of serve)' if brk else ''}"
                            f"{'<br>⚠ a point in it is worth a check' if x['bad'] else ''}"))
            b.clicked.connect(lambda _=False, i=x["i0"]: self.go(i, play=False))
            lay.addWidget(b)
        if lay is not None:
            lay.addStretch(1)
        outer.invalidate()
        self.chips.updateGeometry()

    def open_players(self):
        if self.m.players:
            PlayersDialog(self).exec()

    def after_players(self):
        self.nA.setText(th(self.m.data["names"][0]))
        self.nB.setText(th(self.m.data["names"][1]))
        self.scores = self.m.scores()
        self._auto_title()
        self._style_preview()
        self.draw()

    # ---- slow-motion replays
    def raw_at(self, vt):
        if self.raw_mode:
            return vt
        s, e = self.m.points[self.cur]
        return s + (vt - self.m.offsets[self.cur])

    def _slomo_ui(self):
        on = self.rp_start is not None
        self.slobtn.setText("End slo-mo here" if on else "+ Slo-mo")
        self.slobtn.setToolTip("The slow-motion replay ends at this moment (Esc = no replay)" if on else self.SLOMO_TIP)
        self.slobtn.setStyleSheet("QPushButton { font-weight:600; border:2px solid #f59e0b; }" if on else "")

    def slomo_key(self):
        if self.rp_start is None:
            self.rp_start = self.raw_at(self.vp.position())
            self.status.setText(th(f"slo-mo starts at {hms(self.vp.position())}: click <b>End slo-mo here</b> where it should end (<b>Esc</b> = no replay)"))
            self._slomo_ui()
            return
        t0, t1 = self.rp_start, self.raw_at(self.vp.position())
        if abs(t1 - t0) > 60:                            # a forgotten S made a replay of 50 minutes (2026-12-29)
            self.rp_start = t1
            self.status.setText(th(f"The start was {hms(abs(t1 - t0))} away, too long for a replay, so slo-mo now starts "
                                   "here: click <b>End slo-mo here</b> where it should end"))
            return
        self.rp_start = None
        self._slomo_ui()
        if t1 < t0:
            t0, t1 = t1, t0
        if t1 - t0 < 0.4:
            t1 = t0 + 2.0
        reps = list(self.m.data.get("replays", []) or [])
        reps.append({"point": self.cur, "t0": round(t0, 3), "t1": round(t1, 3), "speed": 0.35, "zoom": None,
                     "text": "", "audio": "slow"})
        self.m.set_replays(reps)
        self.status.setText("")
        self.open_replay(len(reps) - 1)
        self.draw()

    def open_replay(self, k):
        self.rp_k = k
        r = self.m.data["replays"][k]
        self.rp.setTitle(f"Slo-mo after point {r['point'] + 1} ({r['t1'] - r['t0']:.1f} s)")
        self.rptext.setText(r.get("text") or "")
        self.rpspeed.setCurrentIndex(max(0, self.rpspeed.findData(float(r.get("speed", 0.35)))))
        z = round(1920 / r["zoom"][2], 1) if r.get("zoom") else 1.0
        self.rpzoom.setCurrentIndex(max(0, self.rpzoom.findData(z)))
        self.rpaudio.setCurrentIndex(max(0, self.rpaudio.findData(r.get("audio") or "slow")))
        self.rp.setVisible(True)
        self.rpnote.setText("Shift+click the video to set the zoom centre.")
        self._marker()

    def rp_update(self):
        reps = self.m.data.get("replays") or []
        if self.rp_k is None or self.rp_k >= len(reps):
            return
        r = reps[self.rp_k]
        r["text"] = self.rptext.text()
        r["speed"] = float(self.rpspeed.currentData())
        r["audio"] = self.rpaudio.currentData()
        z = float(self.rpzoom.currentData())
        r["zoom"] = [r["zoom"][0] if r.get("zoom") else 960, r["zoom"][1] if r.get("zoom") else 600,
                     round(1920 / z)] if z > 1 else None
        self.m.set_replays(reps)
        self._marker()

    def _marker(self):
        reps = self.m.data.get("replays") or []
        r = reps[self.rp_k] if self.rp_k is not None and self.rp_k < len(reps) else None
        if not r or not r.get("zoom") or not self.rp.isVisible():
            self.vp.view.set_marker(None)
        else:
            self.vp.view.set_marker(r["zoom"][0] / 1920, r["zoom"][1] / 1080)

    def _vclick(self, xf, yf, mods):
        if self.rptext.hasFocus():
            self.tree.setFocus()
        if not (mods & Qt.ShiftModifier) or self.rp_k is None or not self.rp.isVisible():
            return
        if self.rpzoom.currentData() == 1.0:
            self.rpzoom.setCurrentIndex(self.rpzoom.findData(2.0))
        z = float(self.rpzoom.currentData())
        r = self.m.data["replays"][self.rp_k]
        r["zoom"] = [round(xf * 1920), round(yf * 1080), round(1920 / z)]
        self.rp_update()

    def rp_close(self):
        self.rp_update()
        self.rp.setVisible(False)
        self._marker()
        self.draw()

    def _drop_replay_panel(self):
        """Replays moved, went or changed by undo: the open panel may show another one's values, so it closes unsaved."""
        if self.rp_k is not None:
            self.rp_k = None
            self.rp.setVisible(False)
            self._marker()

    def rp_delete(self):
        reps = list(self.m.data.get("replays") or [])
        if self.rp_k is not None and self.rp_k < len(reps):
            reps.pop(self.rp_k)
        self.rp_k = None
        self.m.set_replays(reps)
        self.rp.setVisible(False)
        self._marker()
        self.draw()

    def rp_preview(self):
        self.rp_update()
        k = self.rp_k
        if k is None:
            return
        self.rpnote.setText("rendering preview…")
        self.vp.player.pause()

        i = self.m.data['replays'][k]['point']
        dlg = PlayerDialog(None, f"Replay preview – end of point {i + 1}, the replay, start of the next point "
                                 f"(no scoreboard until the real render)", self)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.show()                          # at once, with the busy sign; the video follows when it's made
        alive = [True]
        dlg.destroyed.connect(lambda *_: alive.__setitem__(0, False))

        def done(f):
            self.rpnote.setText("preview ready")
            if alive[0] and dlg.isVisible():
                dlg.set_path(f)

        def fail(msg):
            self.rpnote.setText(th("preview failed: " + msg))
            if alive[0] and dlg.isVisible():
                dlg.set_failed(msg)
        run_bg(self.m.preview_replay_context, k, done=done, fail=fail)

    def rumble_preview(self, btn):
        """Before rendering → Listen: the noisiest point before and after, so nobody has to render to find out."""
        dlg = PlayerDialog(None, f"{RUMBLE}: this match's noisiest point, before and after", btn.window())
        btn.setEnabled(False)                        # one at a time

        def ready():
            try:
                btn.setEnabled(True)
            except RuntimeError:                     # Before rendering was closed meanwhile
                pass
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        btn.window().finished.connect(dlg.close)     # not on its own after Before rendering
        dlg.show()
        alive = [True]
        dlg.destroyed.connect(lambda *_: alive.__setitem__(0, False))

        def done(r):
            ready()
            f, i, db = r
            if not alive[0] or not dlg.isVisible():
                return
            if f is None:
                dlg.say("This match has next to no rumble: Bweh would leave its sound as it is.")
            else:
                dlg.setWindowTitle(f"{RUMBLE}: point {i + 1} as recorded, then with less rumble "
                                   + (f"(low noise {db:.0f} dB down)" if db else "(the lamps' hum taken out)"))
                dlg.set_path(f)

        def fail(msg):
            ready()
            if alive[0] and dlg.isVisible():
                dlg.set_failed(msg)
        run_bg(self.m.preview_rumble, done=done, fail=fail)

    def _dbl(self, it, col):
        i = it.data(0, Qt.UserRole)
        k = next((n for n, r in enumerate(self.m.data.get("replays") or []) if r.get("point") == i), -1)
        if k >= 0:
            self.open_replay(k)

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t not in (QEvent.KeyPress, QEvent.ShortcutOverride) or not self.isActiveWindow():
            return False
        if QApplication.activePopupWidget() is not None:    # an open menu or list: the arrows and Enter pick in it
            return False
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QPlainTextEdit)) or (isinstance(fw, QComboBox) and fw.isEditable()):
            return False
        mods = ev.modifiers() & ~Qt.KeypadModifier
        if mods == Qt.ControlModifier and ev.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            if t == QEvent.KeyPress:                        # Ctrl+arrows (the user 2026-12-04): seconds and speed
                k = ev.key()
                if k in (Qt.Key_Up, Qt.Key_Down):
                    if not ev.isAutoRepeat():
                        self._rate(1 if k == Qt.Key_Up else -1)
                else:
                    self._jump(-JUMP_S if k == Qt.Key_Left else JUMP_S)
            ev.accept()
            return True
        if mods & ~Qt.ShiftModifier:
            return False                                    # other Ctrl / Alt combinations are not ours
        if self.rp_start is not None and ev.key() == Qt.Key_Escape:
            if t == QEvent.KeyPress:                        # a slo-mo that was started: never mind
                self.rp_start = None
                self._slomo_ui()
                self.status.setText("No slo-mo replay added.")
            ev.accept()
            return True
        if getattr(self, "_pv_back", False) and ev.key() == Qt.Key_Escape and not self.preview:
            if t == QEvent.KeyPress:
                self.clip_round_trip()
            ev.accept()
            return True
        if getattr(self, "_finding", None) is not None and ev.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Escape):
            if t == QEvent.KeyPress:
                if ev.key() == Qt.Key_Escape:
                    self.stop_finding()
                else:
                    self._stop_at = self.m.gap(self._finding)[1] + 1.0 if self.preview else None
                    d = -5.0 if ev.key() == Qt.Key_Left else 5.0
                    self.vp.seek(max(0.0, self.vp.position() + d),
                                 self.vp.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState)
            ev.accept()
            return True
        f = self._keys.get((ev.key(), bool(mods & Qt.ShiftModifier)))
        if f is None:
            return False
        if t == QEvent.ShortcutOverride:
            ev.accept()                                     # stop other widgets claiming the key
            return True
        if not ev.isAutoRepeat() or ev.key() in (Qt.Key_Left, Qt.Key_Right):
            log_event(f"key {QKeySequence(ev.keyCombination()).toString() or ev.key()}")
            if ev.key() != Qt.Key_Delete:
                self.pick_text(None)                        # going on with something else: Delete means the point again
            f()
        return True

    def save_layout(self):
        """Window size (or maximized) and the divider between the video and the score list, for next time (the user
        2026-12-11: maximizing and dragging the divider every time)."""
        try:
            g = self.normalGeometry() if self.isMaximized() else self.geometry()
            win = "max" if self.isMaximized() else f"{g.x()},{g.y()},{g.width()},{g.height()}"
            self.win.app.save_settings({"review_layout": win + ";" + ",".join(str(x) for x in self.split.sizes())})
        except Exception as ex:  # noqa: BLE001
            log_event(f"review layout not saved: {ex}")

    def restore_layout(self):
        """-> True when the window was shown (maximized or at its saved place); the divider follows once it's sized."""
        lay = str(self.win.app.load_settings().get("review_layout") or "")
        if not lay:
            return False
        win, _, spl = lay.partition(";")
        try:
            if win == "max":
                self.showMaximized()
            else:
                x, y, w, h = (int(v) for v in win.split(","))
                scr = QApplication.screenAt(QPoint(x + w // 2, y + 20))
                if scr is None:                              # that screen is gone: keep the size only
                    self.resize(w, h)
                else:
                    self.setGeometry(x, y, w, h)
                self.show()
            sizes = [int(v) for v in spl.split(",") if v.strip()]
            if len(sizes) == 2 and min(sizes) > 0:
                QTimer.singleShot(0, lambda: self.split.setSizes(sizes))
            return True
        except Exception as ex:  # noqa: BLE001
            log_event(f"review layout not restored: {ex}")
            return False

    def closeEvent(self, e):
        if getattr(self, "_cam2", None) is not None:
            self._cam2.close()
            self._cam2 = None
        if self.m.render_status.startswith("rendering") and not getattr(self, "_quitting", False):
            if QMessageBox.question(self, APP_NAME, "The scored video is still rendering. It keeps going in the "
                                    "background while the app is open. Close this window?") != QMessageBox.Yes:
                e.ignore()
                return
        if getattr(self, "setup_dlg", None) is not None:
            self.setup_dlg.close()                  # left open it kept this window's copy of the match: old marks over newer ones
        QApplication.instance().removeEventFilter(self)
        self.save_layout()
        self.timer.stop()
        self.vp.stop()
        self.win.reviews.pop(self.m.mid, None)
        self.win.app.OPEN_REVIEWS.discard(self.m.mid)
        super().closeEvent(e)
        if getattr(self, "_clips_changed", False) and not getattr(self, "_quitting", False):       # [ / ] changed clip starts / ends: remake the points video
            win, mid = self.win, self.m.mid
            remake_video(win, mid, done=lambda _: win.status_msg(f"{mid}: points video updated."),
                         fail=lambda msg: QMessageBox.warning(win, APP_NAME, f"The points video could not be made "
                                                                             f"again: {msg}"))


# ---------------------------------------------------------------- Settings
class SettingsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        app = win.app
        outer = QVBoxLayout(self)
        area = QScrollArea()
        area.setWidgetResizable(True)
        outer.addWidget(area)
        w = QWidget()
        area.setWidget(w)
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel("<b style='font-size:14pt'>Settings</b>"))
        s = app.load_settings()
        g = QGroupBox("How it cuts (every new match)")
        QVBoxLayout(g).addWidget(self._form(s))
        lay.addWidget(g)
        g = QGroupBox("How your videos look (new matches start with these)")
        gl = QVBoxLayout(g)
        self.look = LookForm(s, "Change any of them for one match in the Before rendering window; its Make this my "
                                "default link changes them here. The picture is a sketch, not to scale.")
        gl.addWidget(self.look)
        lay.addWidget(g)
        f = QGroupBox("Files")
        fl = QVBoxLayout(f)
        n = QLabel("Inbox folder (optional): drop raw footage here and the Library lists it to cut. Once a match is uploaded, "
                   "its card offers to clean the footage up.")
        n.setToolTip("GoPro chapters or any video. Clean up raw files, on the match's card and in More ▾, sends its "
                     "footage in this folder to the Recycle Bin.")
        n.setWordWrap(True)
        fl.addWidget(n)
        r = QHBoxLayout()
        self.inb = QLineEdit(s.get("inbox_dir") or "")
        r.addWidget(self.inb, 1)
        b = QPushButton("📁 Choose…")
        b.clicked.connect(lambda: self._pick_to(self.inb, "Inbox folder"))
        r.addWidget(b)
        fl.addLayout(r)
        fl.addWidget(self.form.file_checks(s))
        n = QLabel("Folder for finished videos (optional): the video with the score goes here, named after the match, e.g. the "
                   "folder you upload from.")
        n.setToolTip("Empty: finished videos stay with the match's other files in the app's own folder. The points-only video and "
                     "the working files always stay there. Videos you already have aren't moved.")
        n.setWordWrap(True)
        fl.addWidget(n)
        r = QHBoxLayout()
        self.exp = QLineEdit(s.get("export_dir") or "")
        r.addWidget(self.exp, 1)
        b = QPushButton("📁 Choose…")
        b.clicked.connect(self.pick)
        r.addWidget(b)
        b = QPushButton("Open")
        b.clicked.connect(lambda: self.exp.text().strip() and open_path(self.exp.text().strip()))
        r.addWidget(b)
        fl.addLayout(r)
        r = QHBoxLayout()
        b = QPushButton("Open the matches folder (output)")
        b.clicked.connect(lambda: open_path(app.OUT))
        r.addWidget(b)
        r.addStretch(1)
        fl.addLayout(r)
        lay.addWidget(f)
        a = QGroupBox("About")
        al = QVBoxLayout(a)
        from PySide6 import __version__ as pyside_v
        info = QLabel(th(f"{APP_NAME} desktop app version {esc(app_version())} · "
                      f"{'portable build' if PORTABLE else 'development copy'} at {esc(ROOT)}<br>"
                      f"Python {sys.version.split()[0]} · Qt for Python (PySide6) {pyside_v}, LGPL-3.0 · "
                      f"licences: docs\\third_party.md"))
        info.setWordWrap(True)

        def _hw_line():
            try:
                import gpu
                return gpu.describe()
            except Exception as ex:  # noqa: BLE001
                return f"graphics: unknown ({ex})"
        run_bg(_hw_line, done=lambda t: info.setText(th(info.text() + "<br>" + esc(t))))
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        al.addWidget(info)
        sp = QPushButton("Graphics-card speed-up…")
        sp.setToolTip("Download (or switch off) the graphics-card version of the AI models for this PC")
        sp.clicked.connect(lambda: self.win.speed_check(force=True))
        spr = QHBoxLayout()
        spr.addWidget(sp)
        sb = QPushButton("Explore speed boosts…")
        sb.setToolTip("Optional downloads that make cutting faster on this PC (each one checked by Bweh first)")
        sb.clicked.connect(lambda: BoostsDialog(self.win).exec())
        spr.addWidget(sb)
        spr.addStretch(1)
        al.addLayout(spr)
        lay.addWidget(a)
        r = QHBoxLayout()
        b = QPushButton("Save settings")
        b.setDefault(True)
        b.clicked.connect(self.save)
        r.addWidget(b)
        r.addWidget(QLabel(th(f"<span style='color:#5a6578'>Saved in {esc(app.SETTINGS_F)}</span>")))
        r.addStretch(1)
        lay.addLayout(r)
        lay.addStretch(1)

    def _form(self, s):
        self.form = CutForm(s)
        return self.form

    def showEvent(self, e):
        super().showEvent(e)
        if self.changed():                               # not saved yet: kept (they vanished without a word, 2026-12-29)
            return
        s = self.win.app.load_settings()
        self.form.set(s)
        self.look.set(s)
        self.exp.setText(s.get("export_dir") or "")
        self.inb.setText(s.get("inbox_dir") or "")
        self._was = self._now()

    def _now(self):
        o = self.form.get()
        o.update(self.look.get())
        o["export_dir"], o["inbox_dir"] = (x.text().strip().strip('"').strip() for x in (self.exp, self.inb))
        return o

    def changed(self):
        return getattr(self, "_was", None) is not None and self._now() != self._was

    def leave(self):
        """Another tab, or closing Bweh, with changes not saved: ask."""
        if self.changed():
            if QMessageBox.question(self, APP_NAME, "Save the changes you made in Settings?", QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.Yes) == QMessageBox.Yes:
                self.save()
            self._was = None                             # said no, or they couldn't be saved: read again next time

    def _pick_to(self, edit, title):
        d = QFileDialog.getExistingDirectory(self, title, edit.text() or str(Path.home()))
        if d:
            edit.setText(th(str(Path(d))))

    def pick(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for finished videos", self.exp.text() or str(Path.home()))
        if d:
            self.exp.setText(th(str(Path(d))))

    def save(self):
        o = self._now()
        self.exp.setText(o["export_dir"])
        self.inb.setText(o["inbox_dir"])
        bad = next((n for n, k in (("Inbox folder", "inbox_dir"), ("Folder for finished videos", "export_dir"))
                    if o[k] and o[k] != (self.win.app.load_settings().get(k) or "") and not Path(o[k]).is_dir()), None)
        if bad:
            QMessageBox.warning(self, APP_NAME, f"{bad}: this folder can't be found. Pick it with Choose…, or leave the box empty.\n\n"
                                                "Nothing was saved yet.")
            return
        if o["inbox_dir"] and o["export_dir"] and Path(o["inbox_dir"]).resolve() == Path(o["export_dir"]).resolve():
            QMessageBox.warning(self, APP_NAME, "The inbox and the folder for finished videos can't be the same: Bweh would cut your "
                                                "finished videos again. Pick two folders.\n\nNothing was saved yet.")
            return
        if o["inbox_dir"] and self.win.app._protected(o["inbox_dir"]):
            QMessageBox.warning(self, APP_NAME, "That folder holds the project's training footage, which must never be "
                                "cleaned up. Pick another folder for the inbox.")
            return
        try:
            self.win.app.save_settings(o)
        except OSError as ex:
            QMessageBox.warning(self, APP_NAME, f"The settings couldn't be saved: {ex}")
            return
        self._was = o
        self.win.lib.sig = None
        self.win.lib.refresh()
        self.win.status_msg("Settings saved")


# ---------------------------------------------------------------- main window
class TaskbarProgress:
    """The green fill on the app's taskbar button while a job runs (Windows ITaskbarList3 through plain ctypes COM).
    Does nothing anywhere it isn't available."""
    NOPROGRESS, NORMAL, ERROR = 0, 2, 4

    def __init__(self, hwnd):
        self.hwnd, self.obj, self.last = int(hwnd), None, None
        try:
            import ctypes
            from ctypes import wintypes
            ole = ctypes.OleDLL("ole32")
            ole.CoInitialize(None)

            def guid(t):
                b = (ctypes.c_byte * 16)()
                ole.CLSIDFromString(ctypes.c_wchar_p(t), b)
                return b
            obj = ctypes.c_void_p()
            ole.CoCreateInstance(guid("{56FDF344-FD6D-11d0-958A-006097C9A090}"), None, 1,      # CLSID_TaskbarList
                                 guid("{EA1AFB91-9E28-4B86-90E9-9E9F8A5EEFAF}"), ctypes.byref(obj))  # ITaskbarList3
            vt = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            F = ctypes.WINFUNCTYPE
            self._init = F(ctypes.HRESULT, ctypes.c_void_p)(vt[3])
            self._value = F(ctypes.HRESULT, ctypes.c_void_p, wintypes.HWND, ctypes.c_ulonglong, ctypes.c_ulonglong)(vt[9])
            self._state = F(ctypes.HRESULT, ctypes.c_void_p, wintypes.HWND, ctypes.c_int)(vt[10])
            self._init(obj)
            self.obj = obj
        except Exception:
            self.obj = None

    def show(self, frac=None, error=False):
        """frac 0..1 = fill; None = no fill."""
        key = (None if frac is None else round(frac, 3), error)
        if self.obj is None or key == self.last:
            return
        self.last = key
        try:
            if frac is None:
                self._state(self.obj, self.hwnd, self.NOPROGRESS)
            else:
                self._state(self.obj, self.hwnd, self.ERROR if error else self.NORMAL)
                self._value(self.obj, self.hwnd, int(frac * 1000), 1000)
        except Exception:
            self.obj = None


class MainWindow(QMainWindow):
    THEMES = ("system", "light", "dark")
    THEME_TXT = {"system": ("◐", "Colours: follow Windows"), "light": ("☀", "Colours: light"),
                 "dark": ("☾", "Colours: dark")}

    def _theme(self):
        t = self.app.load_settings().get("theme", "system")
        return t if t in self.THEMES else "system"

    def _show_theme(self):
        t = self._theme()
        icon, txt = self.THEME_TXT[t]
        nxt = self.THEMES[(self.THEMES.index(t) + 1) % 3]
        self.themebtn.setText(icon)
        self.themebtn.setToolTip(f"{txt}. Click for: {self.THEME_TXT[nxt][1].split(': ')[1]}.")

    def _next_theme(self):
        t = self.THEMES[(self.THEMES.index(self._theme()) + 1) % 3]
        self.app.save_settings({"theme": t})
        self._restyle(t)

    def _system_theme_changed(self):
        if self._theme() == "system" and (QApplication.instance().styleHints().colorScheme() == Qt.ColorScheme.Dark)                 != _THEME["dark"]:
            self._restyle("system")

    def _restyle(self, t):
        apply_theme(t)
        self._show_theme()
        self.lib.recolour()
        self.jobsp.refresh()
        for rw in list(self.reviews.values()):           # open review windows: their lists and score box redraw
            try:
                rw._box_key = None
                rw.draw()
            except Exception:
                pass
        self.status_msg("Colours changed. Restart Bweh to change the last few texts too.")

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.reviews = {}
        self.setWindowTitle(f"{APP_NAME} {app_version()}")
        self.setWindowIcon(tennis_icon())
        fit_size(self, 1400, 900)
        self.tabs = QTabWidget()
        self.lib = LibraryPage(self)
        self.jobsp = JobsPage(self)
        self.setp = SettingsPage(self)
        for w, t in ((self.lib, "Library"), (self.jobsp, "Jobs"), (self.setp, "Settings")):
            self.tabs.addTab(w, t)
        self.tabs.currentChanged.connect(lambda _: self._tab_shown())
        self.setCentralWidget(self.tabs)
        self.themebtn = QToolButton()
        self.themebtn.setAutoRaise(True)
        self.themebtn.setStyleSheet("QToolButton{font-size:13pt; padding:0 8px}")
        self.themebtn.clicked.connect(self._next_theme)
        self.feedbtn = QPushButton("\U0001F3BE Feed the Bweh a match")     # 2026-12-12: the share window, easy to find
        self.feedbtn.setToolTip("Share a match you checked (no video, no names) so Bweh learns your courts. "
                                "Free, always.")
        self.feedbtn.setCursor(Qt.PointingHandCursor)
        self.feedbtn.setStyleSheet("QPushButton{background:#d4e94a; color:#1f2a10; border:1px solid #9fb52a;"
                                   " border-radius:11px; padding:3px 12px; font-weight:600}"
                                   "QPushButton:hover{background:#e2f26a}")
        self.feedbtn.clicked.connect(lambda: self.problem_report(share=True))
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 2, 4, 2)
        cl.setSpacing(6)
        cl.addWidget(self.feedbtn)
        cl.addWidget(self.themebtn)
        self.tabs.setCornerWidget(corner, Qt.TopRightCorner)
        self._show_theme()
        QApplication.instance().styleHints().colorSchemeChanged.connect(lambda _: self._system_theme_changed())
        self.jobl = QLabel()
        self.statusBar().addPermanentWidget(self.jobl, 1)
        m = self.menuBar().addMenu("&File")
        a = QAction("Open the matches folder", self)
        a.triggered.connect(lambda: open_path(app.OUT))
        m.addAction(a)
        if not app.SHARED:                        # not in a friend's copy: it would copy their own setup
            a = QAction("Make a &copy to share…", self)
            a.triggered.connect(self.share_copy)
            m.addAction(a)
            a = QAction("Check &shared matches (Feed the Bweh)…", self)
            a.triggered.connect(self.shared_in)
            m.addAction(a)
        a = QAction("E&xit", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        m = self.menuBar().addMenu("&Help")
        a = QAction("&Quick start (keys, teams, scoring)", self)
        a.setShortcut(QKeySequence("F1"))
        a.triggered.connect(lambda: show_quick_start(self))
        m.addAction(a)
        a = QAction("Check for &updates…", self)
        a.triggered.connect(lambda: self.update_check(force=True))
        m.addAction(a)
        a = QAction(f"&About {APP_NAME}", self)
        a.triggered.connect(self.about)
        m.addAction(a)
        a = QAction("Licences (docs\\third_party.md)", self)
        a.triggered.connect(lambda: open_path(ROOT / "docs" / "third_party.md"))
        m.addAction(a)
        a = QAction("Report a &problem…", self)
        a.triggered.connect(lambda: self.problem_report())
        m.addAction(a)
        a = QAction("&Share a match to help Bweh learn…", self)
        a.triggered.connect(lambda: self.problem_report(share=True))
        m.addAction(a)
        a = QAction("Suggest a &feature…", self)
        a.triggered.connect(lambda: self.problem_report(tab="idea"))
        m.addAction(a)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        QTimer.singleShot(4000, self._carry_on)
        self.timer.start(2000)
        self._n = 0
        self.lib.refresh()
        self._tick()

    def cleanup_inbox(self, mid, files):
        gb = sum(Path(f).stat().st_size for f in files if Path(f).exists()) / 1e9
        names = "\n".join("• " + Path(f).name for f in files[:12]) + ("\n…" if len(files) > 12 else "")
        if QMessageBox.question(self, APP_NAME, f"Send the raw footage of match {mid} to the Recycle Bin?\n\n{names}\n\n"
                                f"{len(files)} file(s), {gb:.1f} GB. The cut videos in the match folder stay. "
                                + ("" if (self.app.WORK / mid / f"match_{mid}.mp4").exists() else
                                   "Bweh's own copy of the recording is gone already, so this is the last one: clips can't be "
                                   "changed and the video can't be made again after this. ") +
                                f"You can restore the files from the Recycle Bin until it's emptied.") \
                != QMessageBox.Yes:
            return
        try:
            n = self.app.recycle(files)
            self.status_msg(f"{n} file(s) moved to the Recycle Bin")
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self.lib.sig = None
        self.lib.refresh()

    def status_msg(self, t):
        self.statusBar().showMessage(t, 6000)

    def _tab_shown(self):
        w = self.tabs.currentWidget()
        if w is not self.setp and getattr(self, "_tab_was", None) is self.setp:
            QTimer.singleShot(0, self.setp.leave)
        self._tab_was = w
        if w is self.lib:
            self.lib.refresh()
        elif w is self.jobsp:
            self.jobsp.refresh()

    def _tick(self):
        self._n += 1
        jobs = self.app.JOBS.snapshot()
        run = next((j for j in jobs if j["status"] == "running"), None)
        q = sum(j["status"] == "queued" for j in jobs)
        ns = sum(j["status"] == "needs_start" for j in jobs)
        if run:
            jv = job_view(self.app, run) if "players" in (run.get("step") or "") else run
            who = run.get("mid") or {"share": "copy to share", "speedpack": "speed-up", "boost": "speed boost"}.get(run.get("task"), "new match")
            pg = self.app.job_progress(jv, jobs)
            t = (f"⏳ <b>{esc(who)}</b>: " + (f"{esc(pg['text'])} · " if pg else "") + f"{esc(run.get('step'))}"
                 + (f" · {esc(jv.get('detail'))}" if jv.get("detail") else "") + (f" · {q} queued" if q else ""))
            self.jobl.setToolTip(th(self.app.progress_tip(pg)))
        else:
            t = f"{q} job(s) queued" if q else f"<b>{ns} match{"es" if ns != 1 else ""} waiting for your quick answers</b>" if ns else ""
            pg = None
        self.jobl.setText(th(t))
        self._taskbar(run, pg)
        self._notify_finished(jobs)
        self._notify_quick(jobs)
        if self._n % 20 == 0:
            run_bg(self.app.inbox_scan, done=self._auto_inbox, fail=lambda m: None)
        w = self.tabs.currentWidget()
        if w is self.jobsp:
            self.jobsp.refresh()
        elif w is self.lib and (self._n % 3 == 0) and (run or q):
            self.lib.refresh()
        if self._n % 15 == 0 and w is self.lib:
            self.lib.refresh()

    def _taskbar(self, run, pg):
        """Fill the taskbar button with the running job's progress (the user 2026-12-02)."""
        if not hasattr(self, "_tb"):
            self._tb = TaskbarProgress(self.winId()) if sys.platform == "win32" else None
        if self._tb:
            self._tb.show((pg or {}).get("frac", 0.0) if run else None)

    def _notify_finished(self, jobs):
        """A Windows notification when a match's jobs are finished, fail, or need the start picked, so you can walk
        away while it cuts (the user 2026-12-02). Not for the first look at the list (jobs that ended before)."""
        now = {j["id"]: j["status"] for j in jobs}
        was = getattr(self, "_job_status", None)
        self._job_status = now
        if was is None:
            return
        for j in jobs:
            if was.get(j["id"]) not in ("running", "queued") or j["status"] in ("running", "queued"):
                continue
            mid = j.get("mid") or ""
            if j["status"] in ("done", "cancelled") and mid and any(o.get("mid") == mid and o["status"] in ("running", "queued")
                                             for o in jobs if o["id"] != j["id"]):
                continue        # the next part of the same match carries on (or it is cut again from the picked start)
            name = self.app.match_title(mid) if mid else {"speedpack": "Speed-up", "boost": "Speed-up",
                                                          "share": "Copy to share"}.get(j.get("task"), "Bweh")
            msg = {"needs_start": "The quick questions are ready: the cut waits for them.", "failed": f"Failed: {j.get('error') or j.get('step')}",
                   "cancelled": "Cancelled."}.get(j["status"], (j.get("step") or "Done") +
                                                  (" · ready to check and watch" if j.get("task") is None and mid else ""))
            self.notify(name, msg, j["status"] == "failed")
            if j["status"] == "failed" and self.app.SHARED:      # a friend's copy: offer to send a report back
                QTimer.singleShot(300, lambda j=dict(j): self._offer_report(j))

    def _notify_quick(self, jobs):
        """Once per match, while it cuts: the quick look is done, the questions can be answered."""
        seen = self.__dict__.setdefault("_quick_told", set())
        for j in jobs:
            mid = j.get("mid")
            if j["status"] != "running" or j.get("task") or j.get("render") or not mid or mid in seen:
                continue
            if self.app.quick.look(mid) is None:
                self.__dict__.setdefault("_quick_wait", set()).add(mid)
                continue
            seen.add(mid)
            if mid in self.__dict__.get("_quick_wait", ()) and not self.app.quick.answers(mid):
                self.notify(self.app.match_title(mid), "Quick questions are ready (about a minute). The cut goes on "
                                                       "meanwhile.")
                self.lib.refresh()

    AUTO_STABLE_S = 90.0

    def _carry_on(self):
        """A cut that was stopped by closing Bweh, or by a crash, goes on when it opens again."""
        mids = self.app.JOBS.carry_on()
        if mids:
            log_event(f"carrying on: {mids}")
            self.status_msg("Carrying on with the cut that was interrupted: "
                            + ", ".join(self.app.match_title(m) if m else "a new match" for m in mids))
            self.lib.refresh()

    def _auto_inbox(self, items):
        """New footage in the inbox starts cutting by itself once the copy has finished: its size has not changed for
        AUTO_STABLE_S seconds, no program holds it any more and its length can be read (the user 2026-12-02: start while I'm still putting the camera away). Settings can turn
        it off; the Library's Cut it button stays."""
        if not self.app.load_settings().get("auto_cut_inbox", True):
            return
        seen = getattr(self, "_inbox_seen", {})
        now = time.time()
        for it in items or []:
            # still being copied / stopped before / a short clip or an unreadable file: Cut it only
            if it.get("state") != "new" or it.get("short") or it.get("min") is None:
                seen.pop(it["mid"], None)
                continue
            try:
                size = sum(Path(f).stat().st_size for f in it["files"])
            except OSError:
                continue
            old = seen.get(it["mid"])
            if old is None or old[0] != size:
                seen[it["mid"]] = (size, now)
            elif now - old[1] >= self.AUTO_STABLE_S:
                seen.pop(it["mid"], None)
                if self.app.JOBS.interrupted(it["mid"]):    # started before: carry_on or Carry on takes it further
                    continue
                try:
                    self.app.inbox_add(it)
                except Exception as ex:  # noqa: BLE001
                    self.status_msg(f"Could not start {it['mid']}: {ex}")
                    continue
                log_event(f"auto-cut inbox {it['mid']}")
                self.notify(self.app.match_title(it["mid"]), f"New footage ({it['gb']} GB) finished copying: cutting started.")
                self.status_msg(f"{it['mid']}: new footage in the inbox, cutting started.")
                self.lib.refresh()
        self._inbox_seen = seen

    def notify(self, title, text, error=False):
        if not hasattr(self, "_tray"):
            self._tray = QSystemTrayIcon(self.windowIcon(), self)
            self._tray.setToolTip(APP_NAME)
            self._tray.messageClicked.connect(self._bring_up)
            self._tray.activated.connect(lambda *_: self._bring_up())
        if not QSystemTrayIcon.supportsMessages():
            return
        self._tray.show()
        self._tray.showMessage(title, text, QSystemTrayIcon.Warning if error else QSystemTrayIcon.Information, 15000)

    def _bring_up(self):
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
        self.tabs.setCurrentWidget(self.lib)

    def open_start(self, mid, over=None):
        """Match start, over the window it was asked for in (over: the review window). Cancel, Esc and X go back there."""
        rw = over if over is not None and over.isVisible() else None
        if rw is not None:
            rw.vp.player.pause()
        try:
            d = StartDialog(self, mid, rw or self)
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(rw or self, APP_NAME, f"Cannot open the match-start check for {mid}:\n{ex}")
            return
        d.exec()
        if d.chosen:
            self._use_start(mid, d.chosen[0])
        d.deleteLater()

    def _use_start(self, mid, s):
        """A new first point was picked: cut again from there."""
        app = self.app
        if app.rendering(mid) is not None or mid in _REMAKE:
            QMessageBox.information(self, APP_NAME, "This match's video is being made right now. Try again when it's done.")
            return
        rw, changed = self.reviews.get(mid), False
        if rw is not None and rw.isVisible():        # it would go on with the old list of points
            changed = getattr(rw, "_clips_changed", False)
            rw._clips_changed = False                # the cut makes the points video anyway
            rw.close()
            if rw.isVisible():                       # "Close without saving them?" No
                rw._clips_changed = changed
                return
        self._bring_up()
        a = app.quick.answers(mid)
        if s is not None and a:                      # the Quick questions showed the old answer as "your pick", and Looks
            app.quick.save(mid, dict(a, start=s + app.quick.LEAD if s else 0.0))      # right went back to it (2026-12-29)
        live = [x for x in app.JOBS.snapshot() if x.get("mid") == mid and not x.get("task")
                and x["status"] in ("queued", "running")]
        if any(not x.get("render") for x in live) and s is not None:
            app.quick.save(mid, dict(app.quick.answers(mid), start=s + app.quick.LEAD if s else 0.0))
            self.status_msg("Thanks! The cut that is running uses this start.")
            return
        for x in live:                               # being cut from another start: stop that one, finished steps are kept
            if x.get("render"):
                app.JOBS.cancel(x["id"])
        try:
            j = app.confirm_start(mid, s)
        except ValueError as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            if changed:
                remake_video(self, mid, done=lambda _: self.status_msg(f"{mid}: points video updated."),
                             fail=lambda msg: QMessageBox.warning(self, APP_NAME, f"The points video could not be made again: {msg}"))
            return
        self.status_msg("Queued. Watch it on the Jobs tab.")
        self.tabs.setCurrentWidget(self.jobsp)
        self.jobsp.select(j["id"])

    def archive_match(self, mid, on=True):
        self.app.set_archived(mid, on)
        self.status_msg("Archived: it's in the Library's Archived view" if on else "Moved back to the Library")
        self.lib.sig = None
        self.lib.refresh()

    def _review_open(self, mid):
        """Cutting again makes a new point list; an open review would go on with the old one and mark the wrong points."""
        rw = self.reviews.get(mid)
        if rw is None or not rw.isVisible():
            return False
        QMessageBox.information(self, APP_NAME, "Close this match's review window first: cutting again makes a new list of "
                                                "points.")
        return True

    def _match_busy(self, mid):
        if mid in self.reviews and self.reviews[mid].isVisible():
            QMessageBox.information(self, APP_NAME, "Close this match's review window first.")
            return True
        if self.app.rendering(mid) is not None or mid in _REMAKE:
            QMessageBox.information(self, APP_NAME, "This match's video is being made right now. Try again when it's done.")
            return True
        return False

    def free_match_space(self, mid):
        if self._match_busy(mid):
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            sp = self.app.match_space(mid)
        finally:
            QApplication.restoreOverrideCursor()
        gb = sp["full"] / 1e9
        if gb < 0.05:
            QMessageBox.information(self, APP_NAME, "This match has no full recording left to remove.")
            return
        later = ("needs the full recording: More ▾ → Get the full recording back makes it again from "
                 f"{self.app.original(mid)}, as long as that is still there." if self.app.original(mid) else
                 "won't be possible: the original video isn't on this PC any more.")
        train = ("\n\nThis PC keeps matches for training the cutter: the full recording is part of that."
                 if self.app.load_settings().get("show_training", True) else "")
        if QMessageBox.question(self, APP_NAME, f"Free up {gb:.1f} GB by removing this match's full recording?\n\n"
                                "The finished videos, your marks and fixes, and everything the app worked out stay: you "
                                "can still watch it, change marks and upload it. Changing points or clips, cutting it "
                                "again or making the scored video "
                                f"again {later}\n\nIt goes to the Recycle Bin (Windows asks first if it's too "
                                f"big for it). Your own footage folders are not touched.{train}") != QMessageBox.Yes:
            return
        try:
            n = self.app.free_space(mid)
            self.status_msg(f"Freed {n / 1e9:.1f} GB")
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self.lib.sig = None
        self.lib.refresh()

    def get_recording(self, mid, why=""):
        """The full recording is gone (Free up space, or the old delete-after-cutting setting): make it again."""
        src = self.app.original(mid)
        if not src:
            QMessageBox.information(self, APP_NAME, f"{why}The original video of this match isn't where it was any more"
                                    + (f":\n{self.app.guess_input(mid)}" if self.app.guess_input(mid) else "")
                                    + "\n\nPut it back in that place, then try again.")
            return
        if QMessageBox.question(self, APP_NAME, f"{why}Get the full recording back?\n\nBweh makes its own copy again "
                                f"from:\n{src}\n\nIt takes a few minutes, as a job. Your marks and the cut stay as "
                                "they are.") != QMessageBox.Yes:
            return
        try:
            self.app.recording_job(mid)
            self.status_msg("Queued: the full recording is being made again")
        except ValueError as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self.lib.sig = None
        self.lib.refresh()

    def _needs_recording(self, mid):
        """The final video is made from the full recording: when it's gone, offer to get it back. True = stop here."""
        if (self.app.WORK / mid / f"match_{mid}.mp4").exists():
            return False
        self.get_recording(mid, "The video with the score is made from the full recording, and this match's isn't there "
                                "any more.\n\n")
        return True

    def delete_match(self, mid, title):
        if self._match_busy(mid):
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            sp = self.app.match_space(mid)
        finally:
            QApplication.restoreOverrideCursor()
        marks = ("\n\nYou have marked or fixed points in this match: that work goes too"
                 + (", and the cutter can't learn from it any more." if self.app.load_settings().get("show_training", True)
                    else ".")) if sp["marks"] else ""
        if QMessageBox.warning(self, APP_NAME, f"Delete “{title}” and everything the app keeps for it "
                               f"({sp['total'] / 1e9:.1f} GB): the videos, the full recording, your marks and the app's "
                               f"work on it?{marks}\n\nIt goes to the Recycle Bin (Windows asks first if it's too big "
                               "for it). Your own footage folders (the inbox, the original files) are not touched.",
                               QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
            return
        try:
            n = self.app.delete_match(mid)
            self.reviews.pop(mid, None)
            self.status_msg(f"Deleted, {n / 1e9:.1f} GB freed")
        except Exception as e:
            QMessageBox.warning(self, APP_NAME, str(e))
        self.lib.sig = None
        self.lib.refresh()

    def rename_match(self, mid, cur):
        """✎ rename on a match card."""
        d = QInputDialog(self)
        d.setWindowTitle("Rename the match")
        d.setLabelText("Match name (it also names the scored video):")
        d.setTextValue(cur)
        d.resize(560, d.sizeHint().height())
        ok = d.exec() == QDialog.Accepted
        t = d.textValue().strip()
        if not ok or not t or t == cur:
            return
        rw = self.reviews.get(mid)
        if rw is not None and hasattr(rw, "titleed"):          # open in Review: Match setup saves it
            rw.titleed.setText(t)
            rw._title_auto = False
            rw._save_title()
        self.app.set_title(mid, t)
        self.lib.sig = None
        self.lib.refresh()

    def open_review(self, mid, players=False, end=False):
        rw = self.reviews.get(mid)
        if rw:
            rw.showNormal()
            rw.raise_()
            rw.activateWindow()
            if players:
                rw.open_players()
            if end:
                MatchEndDialog(rw).exec()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            m = self.app.get_match(mid)
        except Exception as ex:  # noqa: BLE001  (a damaged score.json: the click did nothing at all, 2026-12-29)
            log_event(f"review {mid} not opened: {ex!r}")
            QApplication.restoreOverrideCursor()
            if isinstance(ex, OSError):              # only held by another program: nothing is damaged
                QMessageBox.warning(self, APP_NAME, "This match's files can't be read right now. Another program (a backup or a sync "
                                                    "program?) may be using them. Wait a moment, then open the match again.")
                return
            self._cant_open(mid)
            return
        QApplication.restoreOverrideCursor()
        if m is None:
            if QMessageBox.question(self, APP_NAME, f"Match {mid} has no points video yet, so there is nothing to "
                                    "review. Open the match-start check to pick the start and render it?") == QMessageBox.Yes:
                self.open_start(mid)
            return
        rw = ReviewWindow(self, m, players=players)
        self.reviews[mid] = rw
        self.app.OPEN_REVIEWS.add(mid)
        if not rw.restore_layout():
            rw.show()
        if end:
            QTimer.singleShot(300, lambda: MatchEndDialog(rw).exec())

    def _cant_open(self, mid):
        """The match's marks can't be read. The history (one copy before every change) usually has them."""
        import review
        good = review.last_good_score(self.app.OUT / mid)
        if good is None:
            QMessageBox.warning(self, APP_NAME, "This match can't be opened: the file with its marks or its points is damaged, and there is no "
                                                "earlier copy. Please use Help → Report a problem.")
            return
        f, n = good
        if QMessageBox.question(self, APP_NAME, "The file with this match's marks or its points is damaged (a power cut or a full disk can do "
                                f"that).\n\nGo back to the last good copy, with {n} marked point(s)? The damaged file is kept beside "
                                "it.") != QMessageBox.Yes:
            return
        try:
            review.restore_score(self.app.OUT / mid, f)
        except OSError as ex:
            QMessageBox.warning(self, APP_NAME, f"That didn't work: {ex}")
            return
        self.lib.sig = None
        self.lib.refresh()
        self.open_review(mid)

    def _offer_report(self, j):
        if getattr(self, "_reporting", False):       # one question at a time, not one box per failed cut on top of the last
            return
        self._reporting = True
        try:
            self._offer_report_now(j)
        finally:
            self._reporting = False

    def _offer_report_now(self, j):
        what = j.get("title") or (f"Match {j['mid']}" if j.get("mid") else "A job")
        if QMessageBox.question(self, APP_NAME, f"{what} stopped with a problem:\n\n{(j.get('error') or j.get('step') or '')[:400]}"
                                "\n\nSend a problem report so it can be fixed? (You'll see what's in it first.)",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
            self.problem_report(j)

    def shared_in(self):
        """File > Check shared matches (the development copy only): unpack the matches testers fed in from the report
        folder and show what each can teach (shared_in.py). Trains nothing."""
        import shared_in

        def show(r):
            text, _, new = r
            d = QDialog(self)
            d.setWindowTitle("Shared matches")
            lay = QVBoxLayout(d)
            tb = QPlainTextEdit(text)
            tb.setReadOnly(True)
            tb.setFont(QFont("Consolas", 10))
            lay.addWidget(tb)
            br = QHBoxLayout()
            br.addStretch(1)
            b = QPushButton("Open the folder")
            b.clicked.connect(lambda: open_path(shared_in.SHARED))
            br.addWidget(b)
            c = QPushButton("Close")
            c.clicked.connect(d.accept)
            br.addWidget(c)
            lay.addLayout(br)
            d.resize(760, 460)
            d.exec()
        self.status_msg("Checking the report folder for shared matches…")
        run_bg(shared_in.run, done=show, fail=lambda m: QMessageBox.warning(self, APP_NAME, f"Couldn't check: {m}"))

    def about(self):
        """Help > About: the version, and where to see the newest one."""
        box = QMessageBox(self)
        box.setWindowTitle(f"About {APP_NAME}")
        box.setTextFormat(Qt.RichText)
        box.setText(th(f"<b>{APP_NAME} {esc(app_version())}</b><br><br>Cuts a recorded tennis match down to the points, "
                       f"helps you score it and adds a scoreboard.<br><br>"
                       f"The newest version is always at<br><a href='{RELEASES}'>{RELEASES}</a><br>"
                       f"(its name is the date it came out: compare it with the one above)."))
        box.setTextInteractionFlags(Qt.TextBrowserInteraction)
        box.exec()

    # ------------------------------------------------------------ updates (updater.py)
    def update_check(self, force=False):
        """At start in a friend's copy (quiet: no message unless there's a newer version), and Help > Check for
        updates. The owner's development copy is updated with git, never by this."""
        import updater
        note = updater.failed_note()
        if note:
            QMessageBox.warning(self, APP_NAME, f"The last update didn't finish: {note}\n\nDownload the full zip from "
                                f"{RELEASES} and unzip it over this folder (your matches and settings are kept).")
        if not self.app.SHARED:
            if force:
                QMessageBox.information(self, APP_NAME, "This is the development copy: it's updated with git, not "
                                        "here. Friends' copies get the Update button.")
            return
        cur = app_version()

        def got(rel):
            if not rel:
                if force:
                    QMessageBox.information(self, APP_NAME, f"{APP_NAME} {cur} is the newest version.")
                return
            if not force and self.app.load_settings().get("update_skip") == rel["version"]:
                return
            if not force and QApplication.activeModalWidget() is not None:    # not on top of another question
                QTimer.singleShot(5000, lambda: got(rel))
                return
            self._update_offer(rel, cur)
        run_bg(updater.check, cur, done=got, fail=lambda m: force and QMessageBox.warning(
            self, APP_NAME, f"Couldn't check for updates (no internet?): {m}"))

    def _update_offer(self, rel, cur):
        import updater
        p = rel.get("plan")
        notes = (rel.get("notes") or "").strip()
        box = QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} update")
        if p is None:
            box.setText(f"{APP_NAME} {rel['version']} is out (you have {cur}).\n\nThis one can't update in place: "
                        f"download the full zip and unzip it over this folder (matches and settings are kept).")
            go = box.addButton("Open the download page", QMessageBox.AcceptRole)
        else:
            big = any(x != "app" for x in p["parts"])
            what = ("the app" if not big else
                    "the app plus " + ", ".join({"models": "the AI models", "runtime": "Python and its packages",
                                                 "ffmpeg": "the video tools"}[x] for x in p["parts"] if x != "app"))
            box.setText(f"{APP_NAME} {rel['version']} is out (you have {cur}).\n\nUpdate downloads "
                        f"{updater.nice_size(p['bytes'])} ({what}), then {APP_NAME} closes and opens again by "
                        f"itself. Your matches and settings are kept.")
            go = box.addButton("Update now", QMessageBox.AcceptRole)
        if notes:
            box.setDetailedText(notes)
        later = box.addButton("Later", QMessageBox.RejectRole)
        skip = box.addButton("Skip this version", QMessageBox.DestructiveRole)
        box.setDefaultButton(go)
        box.exec()
        c = box.clickedButton()
        if c is skip:
            self.app.save_settings({"update_skip": rel["version"]})
            return
        if c is not go:
            return
        if p is None:
            QDesktopServices.openUrl(QUrl(rel.get("html_url") or RELEASES))
            return
        jobs = [j for j in self.app.JOBS.snapshot() if j["status"] == "running"]
        if jobs:
            QMessageBox.information(self, APP_NAME, "A job is running (Jobs tab). Update when it has finished, or cancel "
                                    "it there: the update has to close Bweh.")
            return
        self._update_run(rel)

    def _update_run(self, rel):
        import updater
        from PySide6.QtWidgets import QProgressDialog
        st = {"done": 0, "total": max(rel["plan"]["bytes"], 1), "text": "Downloading", "cancel": False}
        dlg = QProgressDialog("Downloading the update…", "Cancel", 0, 1000, self)
        dlg.setWindowTitle(f"{APP_NAME} update")
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.canceled.connect(lambda: st.update(cancel=True))
        t = QTimer(dlg)

        def show():
            dlg.setValue(int(1000 * st["done"] / st["total"]))
            dlg.setLabelText(f"{st['text']}: {updater.nice_size(st['done'])} of {updater.nice_size(st['total'])}")
        t.timeout.connect(show)
        t.start(250)
        dlg.show()

        def prog(d, tot, text):
            st.update(done=d, total=max(tot, 1), text=text)

        def ok(script):
            t.stop()
            dlg.close()
            QMessageBox.information(self, APP_NAME, f"The update is ready. {APP_NAME} closes now and opens again by "
                                    "itself: usually in a few seconds, a few minutes for a big update. Please don't open "
                                    "it yourself meanwhile.")
            if not self.close():                         # a cut started meanwhile and "Close Bweh?" was answered No
                self.status_msg("Not updated. Bweh offers the update again the next time it starts.")
                return
            updater.launch_swap(script)
            QApplication.instance().quit()

        def bad(m):
            t.stop()
            dlg.close()
            if "cancelled" not in m:
                QMessageBox.warning(self, APP_NAME, f"The update didn't work: {m}\n\nNothing was changed. You can "
                                    f"also download the full zip from {RELEASES}.")
        run_bg(updater.prepare, rel, prog, lambda: st["cancel"], done=ok, fail=bad)

    def problem_report(self, job=None, share=False, tab=None):
        """Help > Report a problem / Share a match / Suggest a feature: one window, three tabs (report.py; 2026-12-18
        a friend's idea: a place to ask for features). tab = "report", "share" or "idea" (share=True = "share").
        Report = a small zip of logs + this PC's setup + what went wrong; Share = one match's measurements + the user's
        own marks and cut edits, names taken out, so the cutter and who-won models can learn from it; Idea = a short
        text file. Then the upload page (a Dropbox file request link carried in the shared copy) and the file shown in
        Explorer to drag in. The person's name (shared_copy.json "report_name") says who it reaches."""
        import report
        tab = tab or ("share" if share else "report")
        who = report.name()
        d = QDialog(self)
        d.setWindowTitle(f"Send to {who}" if who else "Send a report, a match or an idea")
        lay = QVBoxLayout(d)
        head = QLabel(f"Everything you send here reaches {who} directly." if who else
                      "Everything you send here goes to whoever shared Bweh with you.")
        head.setWordWrap(True)
        lay.addWidget(head)
        tabs = QTabWidget()
        lay.addWidget(tabs)

        def bold(w):
            f = w.font()
            f.setBold(True)
            w.setFont(f)
            return w

        def note_box(lay_, label, ph, h):
            lay_.addWidget(bold(QLabel(label)))
            t = QPlainTextEdit()
            t.setPlaceholderText(ph)
            t.setFixedHeight(h)
            lay_.addWidget(t)
            return t

        # 1. Report a problem
        p = QWidget()
        pl = QVBoxLayout(p)
        bug_note = note_box(pl, "What went wrong?", "e.g. I added three videos, it ran for an hour, and the points "
                            "video was only 30 seconds long", 110)
        pl.addWidget(QLabel("Bweh adds these so it can be tracked down:"))
        bt = QLabel("\n".join("  •  " + x for x in report.contents()) +
                    "\n  Logs can show folder names on this PC (for example where your videos are).")
        bt.setWordWrap(True)
        pl.addWidget(bt)
        pl.addStretch(1)
        tabs.addTab(p, "Report a problem")

        # 2. Share a match
        s = QWidget()
        sl = QVBoxLayout(s)
        why = QLabel("Bweh learns where points start and end, and who won them, from matches someone has checked. "
                     "Your won-by marks and the cuts you fixed teach it most, so pick a match you went through.")
        why.setWordWrap(True)
        sl.addWidget(why)
        pick = QComboBox()
        rows = report.shareable()
        for mid, lab in rows:
            pick.addItem(lab, mid)
        if not rows:
            pick.addItem("(no match with your won-by marks or cut edits yet)", None)
        sl.addWidget(pick)
        pic = QCheckBox("Also send one still picture of the court (helps it find court lines; people may be in it)")
        sl.addWidget(pic)
        st = QLabel()
        st.setMinimumHeight(st.fontMetrics().lineSpacing() * 6)
        sl.addWidget(st)
        share_note = note_box(sl, "A note (optional)", "e.g. windy day, I fixed all the cuts", 70)
        sl.addStretch(1)
        tabs.addTab(s, "Share a match")

        # 3. Suggest a feature
        f = QWidget()
        fl = QVBoxLayout(f)
        idea = note_box(fl, "What would make Bweh better for you?",
                        "Tell me what you'd like and how you'd use it. A real example from your matches helps a lot."
                        "\n\ne.g. Most nights I record two matches back to back. It would be great if Bweh could "
                        "split them into two matches by itself, so I don't have to trim the video first.", 170)
        tip = QLabel((f"Your request reaches {who} directly." if who else
                      "Your request goes to whoever shared Bweh with you.") + " Popular ones get built first.")
        tip.setWordWrap(True)
        tip.setEnabled(False)                       # the theme's grey, readable in light and dark
        fl.addWidget(tip)
        fl.addStretch(1)
        tabs.addTab(f, "Suggest a feature")
        tabs.setCurrentIndex({"report": 0, "share": 1, "idea": 2}.get(tab, 0))

        u = report.url()
        br = QHBoxLayout()
        br.addStretch(1)
        ok = QPushButton()
        no = QPushButton("Cancel")
        ok.setDefault(True)
        ok.clicked.connect(d.accept)
        no.clicked.connect(d.reject)
        br.addWidget(ok)
        br.addWidget(no)
        lay.addLayout(br)

        def upd(*_):
            i = tabs.currentIndex()
            m = pick.currentData()
            if m:
                mb = report.match_size(m, pic.isChecked()) / 1e6
                st.setText("It holds:\n" + "\n".join("  •  " + x for x in report.share_contents(pic.isChecked()) +
                                                       [f"about {max(1, round(mb * 0.6))} MB to upload"]))
            else:
                st.setText("")
            if i == 2:
                ok.setText("Send the idea")
                ok.setEnabled(bool(idea.toPlainText().strip()))
            else:
                ok.setText("Make the zip and open the upload page" if u else "Make the zip")
                ok.setEnabled(i == 0 or m is not None)
        tabs.currentChanged.connect(upd)
        pic.toggled.connect(upd)
        pick.currentIndexChanged.connect(upd)
        idea.textChanged.connect(upd)
        upd()
        d.resize(680, 520)
        if d.exec() != QDialog.Accepted:
            return
        i = tabs.currentIndex()

        def made(z):
            what = "file" if i == 2 else "zip"
            try:
                subprocess.Popen(["explorer", "/select,", str(z)])
            except OSError:
                open_path(Path(z).parent)
            if u:
                QDesktopServices.openUrl(QUrl(u))
                QMessageBox.information(self, APP_NAME,
                                        f"The {what} is ready: {Path(z).name}\n\nAn upload page has opened in your "
                                        f"browser and the {what}'s folder in Explorer. Drag the file onto the upload "
                                        "page, type your name so it's clear who sent it, and click Upload. No account "
                                        "needed.")
            else:
                QMessageBox.information(self, APP_NAME, f"The {what} is ready: {z}\n\nThe folder is open in "
                                        "Explorer: send the file to whoever shared Bweh with you.")
        if i == 2:
            try:
                made(report.make_idea(idea.toPlainText().strip()))
            except OSError as e:
                QMessageBox.warning(self, APP_NAME, f"Couldn't save the idea: {e}")
            return
        self.status_msg("Making the zip…")
        if i == 0:
            args = (bug_note.toPlainText().strip(), job, True, None, False)
        else:
            args = (share_note.toPlainText().strip(), job, False, pick.currentData(), pic.isChecked())
        run_bg(report.make_share, *args, done=made,
               fail=lambda m: QMessageBox.warning(self, APP_NAME, f"Couldn't make the zip: {m}"))

    def speed_check(self, force=False):
        """At start (and Settings > Graphics-card speed-up): find the graphics card and offer the matching speed-up
        download (speed_pack.py) when the AI models would otherwise run on the processor."""
        def look():
            import speed_pack
            import gpu
            speed_pack.ensure_hook()
            d = speed_pack.detect()
            d["using"] = gpu.torch_gpu() or gpu.dml()
            self.app.ON_CPU = not d["using"]              # which starting times "time left" goes by
            d["card_now"] = gpu.card_name() or (d.get("card") if gpu.dml() else "")
            import boosts
            d["blamed"] = boosts.repair()
            d["boost"] = boosts.default_boost() if d["using"] else ""
            st = boosts.state().get(d.get("suggest") or "", {})
            d["failed"] = (st.get("status") == "off" and not boosts.NOT_ITS_FAULT.search(st.get("note", ""))
                           and not speed_pack.old_result(d.get("suggest"), st))
            return d
        run_bg(look, done=lambda d: self._speed_offer(d, force), fail=lambda m: force and QMessageBox.warning(
            self, APP_NAME, f"Couldn't check the graphics card: {m}"))

    def _speed_offer(self, d, force):
        import speed_pack
        s = self.app.load_settings()
        kind, card = d.get("suggest"), d.get("card") or "graphics card"
        slow = "a 2-hour recording takes roughly 20 hours to cut on the processor alone"
        if d.get("blamed"):
            QMessageBox.information(self, APP_NAME, "During a cut Bweh stopped using your graphics card, because the cut "
                                    "stopped with an error twice. Cuts take many hours without it. To try the card again: "
                                    "Settings → Graphics-card speed-up.")
        if d.get("active") and not d.get("using"):      # on, but PyTorch sees no card: a driver, or another card
            if force or s.get("speed_dead_note") != time.strftime("%Y-%m-%d"):
                self.app.save_settings({"speed_dead_note": time.strftime("%Y-%m-%d")})
                b = QMessageBox(self)
                b.setWindowTitle(APP_NAME)
                b.setIcon(QMessageBox.Warning)
                b.setText("The graphics-card speed-up is on, but Bweh can't use your card right now.")
                b.setInformativeText("So cuts run on the processor, which takes many hours. Restart the PC first; if that "
                                     "doesn't help, update the graphics driver. If you changed the card, switch the "
                                     "speed-up off, restart Bweh and it offers the right one.")
                sw = b.addButton("Switch it off", QMessageBox.ActionRole)
                b.setDefaultButton(b.addButton(QMessageBox.Ok))
                b.exec()
                if b.clickedButton() is sw:
                    speed_pack.off()
                    QMessageBox.information(self, APP_NAME, "Switched off. Restart Bweh.")
            return
        if d.get("active") and force:                   # a speed-up is on: offer to switch it off
            b = QMessageBox.question(self, APP_NAME,
                                     f"The speed-up for your {d.get('card_now') or card} is switched on.\n\n"
                                     "Switch it off and use the processor instead (slower; the download stays on the "
                                     "disk, so you can switch it back on here)?", QMessageBox.Yes | QMessageBox.No,
                                     QMessageBox.No)
            if b == QMessageBox.Yes:
                speed_pack.off()
                QMessageBox.information(self, APP_NAME, "Switched off. Restart Bweh to use the processor.")
            return
        if d.get("using"):
            if d.get("boost") and (force or s.get("boost_skip") != d["boost"]):
                self._boost_offer(d["boost"], d.get("card_now") or card)
            elif force:
                QMessageBox.information(self, APP_NAME, f"The AI models already run on your {d.get('card_now') or card}. "
                                        "Nothing to download.")
            return
        if not kind:
            if force or not s.get("speed_note_seen"):
                QMessageBox.information(self, APP_NAME, (d.get("note") or "") + f"\n\nIt still works, only slower: {slow}.")
                self.app.save_settings({"speed_note_seen": True})
            return
        if kind in d.get("installed", []):              # downloaded before, switched off: switch it back on
            if force and QMessageBox.question(self, APP_NAME, f"Switch the speed-up for your {card} back on?",
                                              QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
                speed_pack.on(kind)
                QMessageBox.information(self, APP_NAME, "Switched on. Restart Bweh to use it.")
            return
        if (s.get("speed_pack_skip") == kind or d.get("failed")) and not force:   # failed here before: don't nag at each start
            return
        rtx = (" Your RTX card then also gets NVIDIA's TensorRT for RTX (0.1 GB from pypi.org, about a minute), checked "
               "the same way." if kind == "nvidia" and "rtx" in card.lower() else "")
        m = QMessageBox(self)
        m.setWindowTitle("Speed up Bweh")
        m.setIcon(QMessageBox.Question)
        m.setText(f"Bweh found your <b>{esc(card)}</b>.")
        m.setInformativeText(
            f"Right now the AI models run on the processor: {slow}. With the speed-up for your card, "
            f"{speed_pack.PACK[kind].get('promise', 'a match takes about as long to cut as it took to play')}."
            f"\n\nWhat gets downloaded: the graphics-card version of the AI "
            f"engine Bweh uses ({speed_pack.PACK[kind]['maker']}), about {d.get('gb', 0):.1f} GB from {d.get('host')}, "
            f"once. It runs as a job (Jobs tab); then a check makes sure your card gives the same answers as the "
            f"processor before Bweh uses it.{rtx}\n\nBefore you download: {speed_pack.PACK[kind]['help'][0].lower() + speed_pack.PACK[kind]['help'][1:]}")
        dl = m.addButton("Download it", QMessageBox.AcceptRole)
        m.addButton("Not now", QMessageBox.RejectRole)
        never = m.addButton("Don't ask again", QMessageBox.DestructiveRole)
        m.setDefaultButton(dl)
        m.exec()
        if m.clickedButton() is never:
            self.app.save_settings({"speed_pack_skip": kind})
            self.status_msg("You can download the speed-up later in Settings > About > Graphics-card speed-up")
            return
        if m.clickedButton() is not dl:
            return
        try:
            j = self.app.speedpack_job(kind)
        except ValueError as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        self.status_msg("Downloading the speed-up: progress on the Jobs tab")
        self.tabs.setCurrentWidget(self.jobsp)
        self.jobsp.select(j["id"])

    def _boost_offer(self, bid, card):
        """A PC that already runs on its RTX card: offer the engine that is the standard for it now, once."""
        import boosts
        b = boosts.BY_ID[bid]
        m = QMessageBox(self)
        m.setWindowTitle("Speed up Bweh")
        m.setIcon(QMessageBox.Question)
        m.setText(f"Cut matches in about a quarter less time on your <b>{esc(card)}</b>?")
        m.setInformativeText(
            f"Bweh now uses NVIDIA's own engine for RTX cards (TensorRT for RTX). It is about 100 MB from {b['host']} "
            "and takes about a minute, once, as a job on the Jobs tab.\n\nBweh first checks that it finds the same "
            "players and is faster on your card. If not, it stays off and nothing changes.")
        yes = m.addButton("Set it up", QMessageBox.AcceptRole)
        m.addButton("Not now", QMessageBox.RejectRole)
        never = m.addButton("Don't ask again", QMessageBox.DestructiveRole)
        m.setDefaultButton(yes)
        m.exec()
        if m.clickedButton() is never:
            self.app.save_settings({"boost_skip": bid})
            self.status_msg("You can set it up later: Jobs tab > Explore speed boosts")
        elif m.clickedButton() is yes:
            try:
                self.app.boost_job(bid)
            except ValueError as ex:
                QMessageBox.warning(self, APP_NAME, str(ex))
                return
            self.status_msg("Setting up the speed-up: progress on the Jobs tab")

    def share_copy(self):
        """File > Make a copy to share: pick a folder, then a job copies the app there as Bweh\\ (+ Bweh-<version>.zip)."""
        d = QDialog(self)
        d.setWindowTitle("Make a copy to share")
        lay = QVBoxLayout(d)
        t = QLabel("Makes the version of Bweh you give to a friend: the app and everything it needs, but none of your "
                   "matches, videos, settings or personal details. It comes with the processor version of the AI "
                   "models; on the friend's PC it offers the download for their graphics card (NVIDIA, or AMD's newest "
                   "cards).\n\nHow it works:\n"
                   "  1.  Bweh builds the copy in a work folder on this PC (about 3.6 GB). Keep it: the next copy only "
                   "updates what changed, so it's quicker.\n"
                   "  2.  It packs that folder into one file, Bweh-<version>.zip (about 1.6 GB): the file your friend "
                   "downloads, unzips and starts with Bweh.exe.\n"
                   "  3.  It can copy that zip into the folder you share by link.\n\n"
                   "A newer zip can be unzipped over an older one: the friend's matches and settings stay.")
        t.setWordWrap(True)
        t.setMinimumWidth(640)
        t.setMinimumHeight(t.heightForWidth(640) + 8)       # all of the text, not cut off by the dialog's first size
        lay.addWidget(t)
        lay.addWidget(QLabel("Work folder for the build (not a Dropbox / OneDrive folder: it would sync 3.6 GB):"))
        row = QHBoxLayout()
        ed = QLineEdit(str(Path.home() / "Desktop" / "Bweh to share"))
        b = QPushButton("Choose…")
        b.clicked.connect(lambda: (lambda f: f and ed.setText(th(f)))(
            QFileDialog.getExistingDirectory(d, "Work folder for the build", ed.text())))
        row.addWidget(ed, 1)
        row.addWidget(b)
        lay.addLayout(row)
        cz = QCheckBox("Make the zip (the one file you send; needs about 1.6 GB more space)")
        cz.setChecked(True)
        lay.addWidget(cz)
        import share_build
        rf = share_build.release_folder()
        cr = QCheckBox(f"Put a copy of the zip in the folder you share by link: {rf}")
        cr.setChecked(bool(rf))
        cr.setVisible(bool(rf))
        cz.toggled.connect(cr.setEnabled)
        lay.addWidget(cr)
        zname = f"Bweh-{share_build.version()}.zip"
        where = QLabel()
        where.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(where)

        def show_where(*_):                       # the exact places, updated as the folder is typed or the boxes change
            f = Path(ed.text().strip() or ".")
            lines = [f"The copy:  {f / 'Bweh'}"]
            if cz.isChecked():
                lines.append(f"The zip:  {f / zname}")
                if rf and cr.isChecked():
                    lines.append(f"And:  {Path(rf) / zname}")
            where.setText(th("<span style='color:#5a6578'>" + "<br>".join(esc(x) for x in lines) + "</span>"))
        ed.textChanged.connect(show_where)
        cz.toggled.connect(show_where)
        cr.toggled.connect(show_where)
        show_where()
        br = QHBoxLayout()
        br.addStretch(1)
        ok, no = QPushButton("Make the copy"), QPushButton("Cancel")
        ok.setDefault(True)
        ok.clicked.connect(d.accept)
        no.clicked.connect(d.reject)
        br.addWidget(ok)
        br.addWidget(no)
        lay.addLayout(br)
        d.resize(620, 10)
        if d.exec() != QDialog.Accepted or not ed.text().strip():
            return
        if re.search(r"dropbox|onedrive|google ?drive", ed.text(), re.I) and QMessageBox.question(
                self, APP_NAME, "That work folder looks like a synced cloud folder: it would upload about 3.6 GB of "
                "small files. Use it anyway? (Usually: No, pick a folder on this PC; the zip still goes to your shared "
                "folder with the second tick box.)", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            j = self.app.share_job(ed.text().strip(), cz.isChecked(), cz.isChecked() and cr.isChecked() and bool(rf))
        except ValueError as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        self.status_msg("Making the copy to share: progress on the Jobs tab (it waits for a running job first)")
        self.tabs.setCurrentWidget(self.jobsp)
        self.jobsp.select(j["id"])

    # ---- the steps of a match (its card, menus, the Details view and the Jobs tab all come here)
    def open_quick(self, mid):
        try:
            d = QuickDialog(self, mid)
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, f"Cannot open the quick questions for {mid}:\n{ex}")
            return
        d.exec()

    def render_match(self, mid):
        """Before rendering, straight from the card: it lives in the review window, so that opens behind it."""
        if self._needs_recording(mid):
            return
        self.open_review(mid)
        rw = self.reviews.get(mid)
        if rw:
            QTimer.singleShot(400, rw.render)

    def finish_match(self, mid):
        """Step 4. The scored video is up to date: upload. Checked and watched: make it. Before that: ask which."""
        r = next((x for x in self.app.library() if x["mid"] == mid), None)
        if r is None:
            return
        f = self.app.quick.flow(r)
        if (r.get("upload") or {}).get("url") or r.get("scored_fresh") or f["texts"][4] == "upload it":
            UploadDialog(self, mid).exec()
        elif f["states"][3] == "done":
            self.render_match(mid)
        else:
            q = QMessageBox(self)
            q.setWindowTitle(APP_NAME)
            q.setText("What would you like to finish?")
            n = r.get("to_check")
            q.setInformativeText((f"{n} point{'s are' if n != 1 else ' is'} still worth a check before a video with the "
                                  "score." if isinstance(n, int) and n else "")
                                 + (f"\n\nJust the points has every clip, also the {r['left_out']} you left out (not a point, "
                                    "after the match)." if r.get("left_out") else ""))
            a = q.addButton("Video with the score…", QMessageBox.AcceptRole)
            b = q.addButton("Upload just the points…", QMessageBox.ActionRole)
            q.addButton("Cancel", QMessageBox.RejectRole)
            q.exec()
            if q.clickedButton() is a:
                self.render_match(mid)
            elif q.clickedButton() is b:
                UploadDialog(self, mid).exec()

    def stop_cut(self, jid, title):
        if QMessageBox.question(self, APP_NAME, f"Stop cutting {title}?\n\nFinished steps are kept: Try again on its "
                                "card carries on from there.") == QMessageBox.Yes:
            self.app.JOBS.cancel(jid)
            self.lib.sig = None
            self.lib.refresh()

    def retry_job(self, jid):
        self.app.JOBS.requeue(jid)
        self.status_msg("Carrying on: finished steps are kept.")
        self.lib.sig = None
        self.lib.refresh()

    def recut_match(self, mid):
        """Cut again with the latest rules, from the start it has."""
        if self._review_open(mid):
            return
        aj = self.app.read_json(self.app.OUT / mid / "app_job.json", {}) or {}
        n = len((self.app.read_json(self.app.OUT / mid / "score.json", {}) or {}).get("winners") or {})
        if QMessageBox.question(self, APP_NAME, "Cut this match again with the latest cutting rules, from the same start?\n\n"
                                "The who-won guesses are made again too." + (f"\n\nYou marked {n} points: the marks stay "
                                "in place only if the points don't change." if n else "")) != QMessageBox.Yes:
            return
        try:
            self.app.confirm_start(mid, aj.get("start") or 0.0)
        except ValueError as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        self.status_msg("Queued: progress shows on the match's card")
        self.lib.sig = None
        self.lib.refresh()

    def rerender(self, mid):
        aj = self.app.read_json(self.app.OUT / mid / "app_job.json", {}) or {}
        if (self.app.OUT / mid / "points.csv").exists() and not aj.get("needs_start"):
            # always from the point list as it is: cutting again would undo joins and trims, and marks (kept by point
            # number) would land on other points. "Cut again" is there for that (2026-12-28)
            self.status_msg(f"{mid}: making the points video again from the current point list…")
            remake_video(self, mid, done=lambda _: self.status_msg(f"{mid}: points video updated."),
                         fail=lambda m: QMessageBox.warning(self, APP_NAME, f"Could not make the video again: {m}"))
            return
        try:
            j = self.app.confirm_start(mid, aj.get("start"), render=True)
        except ValueError as ex:
            QMessageBox.warning(self, APP_NAME, str(ex))
            return
        self.status_msg("Queued: the points video is being made again")
        self.tabs.setCurrentWidget(self.jobsp)
        self.jobsp.select(j["id"])

    def closeEvent(self, e):
        self.setp.leave()
        jobs = self.app.JOBS.snapshot()
        run = [j for j in jobs if j["status"] == "running"]
        rend = [self.app.match_title(m) for m in self.app.rendering()]     # also with its review window closed
        upd = [self.app.match_title(m) for m in _REMAKE]
        if run or rend or upd:
            what = []
            if upd:
                what.append(f"the points video is being updated ({', '.join(upd)}); your marks and points are saved, and "
                            "the match's card will offer to make it again")
            if run:
                what.append(f"a job is running ({run[0].get('mid') or 'new match'}: {run[0].get('step')}); it stops "
                            "here, and next time it carries on from the last finished step")
            if rend:
                what.append(f"the video with the score is being made ({', '.join(rend)}); it stops, and "
                            "you'd have to make it again")
            if QMessageBox.question(self, APP_NAME, "Close Bweh?\n\n" + "\n".join("• " + w for w in what)) \
                    != QMessageBox.Yes:
                e.ignore()
                return
        if run or rend or upd or any(j["status"] == "queued" for j in jobs):
            self.app.JOBS.kill()
        for rw in list(self.reviews.values()):
            rw.timer.stop()
            rw.vp.stop()
            rw._quitting = True                          # asked above already
            rw.close()
        e.accept()


def own_backup(win=None):
    """The owner's checkout only: tools/backup_data.py keeps the small files (marks, clips, players) in the private repo.
    Runs on its own, unseen; a week of failed tries shows in the status bar."""
    f = ROOT / "tools" / "backup_data.py"
    if not f.exists() or not (ROOT / ".git").exists():
        return
    try:
        if win is not None:
            st = ROOT / "output" / "_app" / "backup_state.json"
            st = json.loads(st.read_text()) if st.exists() else {}
            if st.get("since") and time.time() - st["since"] > 7 * 86400:
                win.statusBar().showMessage(f"Your marks haven't been backed up for a week ({st.get('note', '')[:120]})")
        subprocess.Popen([console_python(), str(f)], cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:  # noqa: BLE001
        print(f"backup: {e}", file=sys.stderr)


def web_app_running(port):
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=0.6).read()
        return json.loads(r).get("app") == "tennis-editor"
    except Exception:
        return False


def main():
    setup_env()
    import app as backend
    init_web()
    qa = QApplication(sys.argv)
    qa.setApplicationName(APP_NAME)
    apply_theme(backend.load_settings().get("theme", "system"))
    qa.setWindowIcon(tennis_icon())
    backend.APPDIR.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(backend.APPDIR / "desktop_app.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(100):
        QMessageBox.information(None, APP_NAME, "Bweh is already open (look for its window on the "
                                "taskbar).")
        return 0
    port = int(backend.load_settings().get("port") or 8765)
    if web_app_running(port):
        if QMessageBox.question(None, APP_NAME, "The browser version of Bweh is running (its PowerShell "
                                "window). Both would run the same job list, so close that window first.\n\n"
                                "Open the desktop app anyway?", QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return 0

    class GuiJobs(backend.Jobs):
        def _cmd(self, j):
            c = super()._cmd(j)
            c[0] = console_python()               # never pythonw: autocut's children must have a console stdout
            return c

    # Python's cycle collector may run in whatever thread happens to allocate (e.g. the Library refresh worker) and
    # then destroys dead Qt objects (old match cards...) off the GUI thread: heap corruption, 0xc0000374 crash
    # (2026-11-14). Collect only here, on the GUI thread.
    # Even on the GUI thread, a collection still crashed (access violation while reviewing, 2026-11-14): some Qt
    # object owned by C++ was also in a Python cycle. So the cycle collector stays OFF for the whole session; plain
    # reference counting still frees almost everything, and the few leaked cycles are tiny next to the video.
    import gc
    gc.disable()
    gc.freeze()
    backend.JOBS = GuiJobs()
    threading.Thread(target=backend.JOBS.run_forever, daemon=True).start()
    w = MainWindow(backend)
    w.show()
    QTimer.singleShot(2500, w.speed_check)          # graphics card: offer the matching speed-up download once
    if backend.SHARED:                              # a friend's copy: quietly look for a newer release (updater.py)
        QTimer.singleShot(6000, w.update_check)
    else:
        QTimer.singleShot(60000, lambda: own_backup(w))
    # command-line shortcuts (e.g. tennis.ps1 could call: gui.py --review 3268)
    if "--review" in sys.argv:
        i = sys.argv.index("--review")
        if i + 1 < len(sys.argv):
            QTimer.singleShot(200, lambda: w.open_review(sys.argv[i + 1]))
    rc = qa.exec()
    if not backend.SHARED:
        own_backup()
    lock.unlock()
    if POOL.activeThreadCount():
        # a points video being updated kept a closed Bweh running unseen, with a second one able to open on the same
        # files (2026-12-29). What was asked is what happens: it stops, and the match's card offers to make it again
        log_event("closed with work in the background: stopped")
        import ctypes
        k = ctypes.windll.kernel32                     # not os._exit: unloading Qt with its threads alive crashed (off-screen)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.TerminateProcess(ctypes.c_void_p(k.GetCurrentProcess()), rc)
    return rc


def run():
    """Entry point. Under pythonw.exe there is no console: stdout/stderr go to output/_app/gui.log and a crash is shown
    in a message box (and written there), instead of the program silently not opening."""
    logf = ROOT / "output" / "_app" / "gui.log"
    if sys.stdout is None or sys.stderr is None:
        try:
            logf.parent.mkdir(parents=True, exist_ok=True)
            fh = open(logf, "a", encoding="utf-8", buffering=1)
            fh.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} start ({sys.executable})\n")
            fh.flush()
            # C-level output too (Qt / FFmpeg warnings, a fatal error message just before an abort): point the
            # process's own stdout/stderr handles at the log, and dump the Python stack on a hard crash.
            try:
                os.dup2(fh.fileno(), 1)
                os.dup2(fh.fileno(), 2)
            except OSError:
                pass
            sys.stdout = sys.stdout or fh
            sys.stderr = sys.stderr or fh
            import faulthandler
            faulthandler.enable(file=fh, all_threads=True)
        except OSError:
            pass
    try:
        from PySide6.QtCore import qInstallMessageHandler

        def _qt_msg(mode, ctx, msg):
            try:
                print(f"[qt {str(mode).rsplit('.', 1)[-1]}] {msg}", file=sys.stderr, flush=True)
            except Exception:  # noqa: BLE001
                pass
        qInstallMessageHandler(_qt_msg)
    except Exception:  # noqa: BLE001
        pass
    sys.excepthook = say_unsaved
    try:
        return main()
    except Exception:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc()
        try:
            print(tb, file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"Bweh stopped with an error:\n\n{tb[-1500:]}\n\n"
                                         f"(also written to {logf})", APP_NAME, 0x10)
        return 1


if __name__ == "__main__":
    sys.exit(run())
