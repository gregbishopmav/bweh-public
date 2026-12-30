"""Update a shared copy of Bweh in place (Help > Check for updates, and a quiet check when the app starts).

Each public release carries, besides the full Bweh-<version>.zip for new users:
    Bweh-<version>-parts.json   what is in the copy, in four parts: app (code, docs, Bweh.exe), models, runtime
                                (Python + packages), ffmpeg. Per part: a digest, and the zip that holds it (its URL,
                                size, sha256) and every file in it [size, sha256].
    Bweh-<version>-<part>.zip   one zip per part that changed since the release before. A part that didn't change
                                points at the older release's zip, so older releases with such zips are never deleted.
The copy itself holds the parts.json of its own version beside Bweh.exe. An update downloads only the parts whose
digest differs (usually just "app": a few MB; Python or a model changing means a bigger one, said up front), checks
each zip's sha256, unpacks into output\\_app\\update\\stage, and writes output\\_app\\update_swap.cmd. The app then quits;
the script waits for it to close (Windows won't replace files of a running program), moves the new files in with
robocopy, deletes files the new version no longer ships (only ones the old parts.json listed, never the user's own),
and starts Bweh again. Matches, settings, speed packs (runtime\\packs) are never touched: they aren't in any part.

    python updater.py --check            print what an update would download (no download)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = "parts.json"
PARTS = ("app", "models", "runtime", "ffmpeg")
API = "https://api.github.com/repos/gregbishopmav/bweh-public/releases/latest"
UPDATE_DIR = ROOT / "output" / "_app" / "update"
SWAP = ROOT / "output" / "_app" / "update_swap.cmd"
SWAP_LOG = ROOT / "output" / "_app" / "update.log"
FAILED = ROOT / "output" / "_app" / "update_failed.txt"
UA = {"User-Agent": "Bweh-updater", "Accept": "application/vnd.github+json"}


class UpdateError(Exception):
    pass


# ---------------------------------------------------------------- parts (used by share_build too)
def part_of(rel):
    """Which part a shipped file (path relative to the copy, posix) belongs to."""
    top = rel.split("/", 1)[0]
    if top in ("runtime", "ffmpeg"):
        return top
    if top == "work" or rel.endswith((".pt", ".pth", ".onnx")):
        return "models"
    return "app"


def sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def digest(files):
    """One hash for a part: its sorted (path, size, sha256) list."""
    h = hashlib.sha256()
    for rel in sorted(files):
        s, d = files[rel]
        h.update(f"{rel}\0{s}\0{d}\n".encode("utf-8"))
    return h.hexdigest()


def newer(a, b):
    """Is version a ("2026.12.18") newer than b? Anything unparsable counts as older."""
    def key(v):
        try:
            return tuple(int(x) for x in str(v).split(" ")[0].split("."))
        except ValueError:
            return (0,)
    return key(a) > key(b)


# ---------------------------------------------------------------- check
def _get(url, timeout=20):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def local_manifest(root=ROOT):
    try:
        return json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def latest(api=None):
    """The newest public release: {"version", "notes", "manifest_url", "zip_url"}. BWEH_UPDATE_MANIFEST (a parts.json
    URL or file path) stands in for GitHub, for testing."""
    fake = os.environ.get("BWEH_UPDATE_MANIFEST")
    if fake:
        url = fake if "://" in fake else Path(fake).resolve().as_uri()
        m = json.loads(_get(url))
        return {"version": m["version"], "notes": m.get("notes", ""), "manifest_url": url, "zip_url": ""}
    rel = json.loads(_get(api or API))
    ver = str(rel.get("tag_name", "")).lstrip("v")
    assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
    return {"version": ver, "notes": rel.get("body") or "", "html_url": rel.get("html_url", ""),
            "manifest_url": next((u for n, u in assets.items() if n.endswith("-parts.json")), ""),
            "zip_url": next((u for n, u in assets.items() if n == f"Bweh-{ver}.zip"), "")}


def plan(remote, local):
    """What an update needs: {"parts": [names], "bytes": download size, "delete": [rel paths]}."""
    need, size, delete = [], 0, []
    lp = (local or {}).get("parts", {})
    for name, p in remote["parts"].items():
        if lp.get(name, {}).get("digest") == p["digest"]:
            continue
        need.append(name)
        size += int(p["size"])
        old = lp.get(name, {}).get("files", {})
        delete += sorted(set(old) - set(p["files"]))
    return {"parts": need, "bytes": size, "delete": delete}


def check(cur_version):
    """None when up to date, else latest() + "plan" + "manifest". Raises on network trouble."""
    rel = latest()
    if not newer(rel["version"], cur_version):
        return None
    if not rel["manifest_url"]:            # a release from before the updater: full download only
        rel["plan"], rel["manifest"] = None, None
        return rel
    m = json.loads(_get(rel["manifest_url"]))
    rel["manifest"] = m
    rel["plan"] = plan(m, local_manifest())
    return rel


# ---------------------------------------------------------------- download + unpack
def _download(url, dest, size, progress, cancel):
    tmp = dest.with_suffix(dest.suffix + ".part")
    src = url if "://" in url else Path(url).resolve().as_uri()
    with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": UA["User-Agent"]}),
                                timeout=60) as r, open(tmp, "wb") as f:
        while True:
            if cancel():
                raise UpdateError("cancelled")
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            progress(len(b))
    tmp.replace(dest)


def _safe_extract(zpath, stage):
    base = stage.resolve()
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            t = (stage / n).resolve()
            if not str(t).startswith(str(base) + os.sep) and t != base:
                raise UpdateError(f"bad path in {zpath.name}: {n}")
        z.extractall(stage)


def prepare(rel, progress=lambda done, total, text: None, cancel=lambda: False):
    """Download, check and unpack the parts rel["plan"] needs into UPDATE_DIR\\stage, and write the swap script.
    Returns the script's path."""
    m, p = rel["manifest"], rel["plan"]
    if UPDATE_DIR.exists():
        shutil.rmtree(UPDATE_DIR, ignore_errors=True)
    stage = UPDATE_DIR / "stage"
    stage.mkdir(parents=True)
    free = shutil.disk_usage(ROOT).free
    if free < p["bytes"] * 3.2:
        raise UpdateError(f"Not enough free disk space: the update needs about {p['bytes'] * 3.2 / 1e9:.1f} GB "
                          f"while it unpacks, {free / 1e9:.1f} GB is free.")
    done = [0]
    base = rel.get("manifest_url", "")

    def step(n):
        done[0] += n
        progress(done[0], p["bytes"], "Downloading")
    for name in p["parts"]:
        part = m["parts"][name]
        url = urllib.parse.urljoin(base, part["url"])            # a bare name: beside the manifest (tests)
        zp = UPDATE_DIR / f"{name}.zip"
        _download(url, zp, part["size"], step, cancel)
        progress(done[0], p["bytes"], f"Checking the {name} download")
        if zp.stat().st_size != int(part["size"]) or sha256(zp) != part["sha256"]:
            raise UpdateError(f"The {name} download is damaged (its checksum doesn't match). Try again later.")
        progress(done[0], p["bytes"], f"Unpacking {name}")
        _safe_extract(zp, stage)
        zp.unlink()
    (stage / MANIFEST).write_text(json.dumps(m, indent=0), encoding="utf-8")
    (UPDATE_DIR / "delete.txt").write_text("\n".join(r.replace("/", "\\") for r in p["delete"]) + "\n",
                                           encoding="utf-8")
    return write_swap(os.getpid())


def write_swap(pid, root=ROOT):
    """The script that runs after the app has closed. Batch + robocopy: no Python needed (runtime\\ may be replaced)."""
    r, u = str(root), str(UPDATE_DIR)

    def q(p):                                   # % means something in a batch file, also inside quotes (2026-12-29)
        return str(p).replace("%", "%%")
    # The two files that say which version this is go last (2026-12-29): after a swap cut short, the old version is still
    # shown and the update is offered again. With full paths: another "find" earlier on the PATH made it not wait.
    txt = f"""@echo off
chcp 65001 >nul
set "APP={q(r)}"
set "UPD={q(u)}"
set "LOG={q(SWAP_LOG)}"
set "S=%SystemRoot%\\System32"
echo %date% %time% update: waiting for Bweh (pid {pid}) to close > "%LOG%"
:wait
"%S%\\tasklist.exe" /FI "PID eq {pid}" /NH 2>nul | "%S%\\find.exe" "{pid}" >nul
if not errorlevel 1 (
  "%S%\\ping.exe" -n 2 127.0.0.1 >nul
  goto wait
)
"%S%\\ping.exe" -n 3 127.0.0.1 >nul
"%S%\\robocopy.exe" "%UPD%\\stage" "%APP%" /E /MOVE /R:30 /W:1 /NP /NFL /NDL /XF shared_copy.json {MANIFEST} >> "%LOG%"
if errorlevel 8 goto bad
"%S%\\robocopy.exe" "%UPD%\\stage" "%APP%" /E /MOVE /R:30 /W:1 /NP /NFL /NDL >> "%LOG%"
if errorlevel 8 goto bad
for /f "usebackq delims=" %%f in ("%UPD%\\delete.txt") do if not "%%f"=="" del /f /q "%APP%\\%%f" >nul 2>&1
rmdir /s /q "%UPD%"
echo %date% %time% update: done >> "%LOG%"
goto start
:bad
echo robocopy failed >> "%LOG%"
echo The update couldn't replace every file, because another program was using one. Restart the PC and update again. > "{q(FAILED)}"
:start
start "" "%APP%\\Bweh.exe"
"""
    SWAP.parent.mkdir(parents=True, exist_ok=True)
    SWAP.write_text(txt, encoding="utf-8")
    return SWAP


def launch_swap(script=SWAP):
    """Start the swap script detached (no window); the caller then quits the app."""
    # .\\name, not the full path: cmd took a folder called "Smith & Co" for two commands, and nothing happened (2026-12-29)
    # a hidden console (CREATE_NO_WINDOW | NEW_PROCESS_GROUP), not DETACHED_PROCESS: with no console at all the script's
    # tasklist | find pipe hangs (tested 2026-12-18). It outlives the app: no job object ties it to pythonw.
    flags = 0x08000000 | 0x00000200
    subprocess.Popen(["cmd.exe", "/c", ".\\" + script.name], creationflags=flags, close_fds=True,
                     cwd=str(script.parent), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)


def failed_note():
    """The text of a failed swap from the last update (and forget it), else ""."""
    try:
        t = FAILED.read_text(encoding="utf-8").strip()
        FAILED.unlink()
        return t
    except OSError:
        return ""


def nice_size(n):
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(n / 1e6, 0.1):.1f} MB"


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.path.insert(0, str(Path(__file__).parent))
        import app
        cur = app.SHARED.get("version") or "0"
        r = check(cur)
        if not r:
            print(f"up to date ({cur})")
        elif not r["plan"]:
            print(f"{r['version']} is out; only the full zip: {r['zip_url']}")
        else:
            print(f"{r['version']} is out: parts {r['plan']['parts']}, {nice_size(r['plan']['bytes'])}, "
                  f"{len(r['plan']['delete'])} files to delete")
