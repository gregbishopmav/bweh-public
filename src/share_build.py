"""Make a copy of the app to give to someone else (File menu: "Make a copy to share...", or build_gui.ps1 -Dest).

    python share_build.py DEST [--zip] [--release] -> DEST\\Bweh\\ (+ DEST\\Bweh-<version>.zip with --zip; --release
                                                  also copies the zip to local.json "release_folder")
    python share_build.py --list                -> print what would be shipped (modules, models), copy nothing
    python share_build.py --scan FOLDER         -> only the personal-info check of an existing copy
    python share_build.py --publish [--push]    -> the public source snapshot: refresh the `public` branch (worktree
                                                  work\\public_repo), check it, commit "Bweh <version>", push
                                                  (--push) to the public GitHub repo's main

The copy holds this app's own runtime\\ (Python + every package, without __pycache__ and without the pip launchers
in Scripts\\, which hold this PC's path) but with PyTorch for the processor only (work\\packs\\cpu_torch, fetched from
download.pytorch.org the first time): the friend's copy offers the graphics-card speed-up for their own card when it
starts (speed_pack.py, docs/speed_packs.md). No runtime\\packs. ffmpeg\\ (without ffplay, never used), Bweh.exe, tennis.ico, the user docs, the src modules the app
actually runs (import closure of gui / app / review and every script they start, research scripts left out), the
model files a new match needs (fast cut, Thorough cutting, Deep analysis), and empty output\\ work\\ results\\.

Personal-info check (always, before the zip): every copied text file outside runtime\\ and ffmpeg\\ is searched for
this PC's private terms, and binary files (models, exe) for its paths. Terms come from this PC at build time:
the Windows profile path and user name, local.json "footage_root" and "private_terms", git user.name / user.email.
Any hit fails the build with a file:line list.

Progress lines for the job card: "STEP: ...", "PROGRESS: done/total text"; a failure prints "ERROR: ...".
A copy that is already there is updated (unchanged files are skipped), extra files in it are removed.
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent

# The app's entry points: the window (gui), the job queue (app) and the review code (review). Every module they import
# and every "<name>.py" they start or "import <name>" they run with python -c (a string in the code, not a docstring)
# is followed, recursively.
ROOTS = ["gui", "app", "review"]
# Reached only through research / training code paths (A/B tables, scoreboard-upload labels):
# never run by the app, so not shipped. The research patterns below are never shipped either.
DEV_ONLY = {"ab_cut", "score_labels", "yt_points", "shadow", "court_rallyclip"}   # court_rallyclip: not shipped (classic is enough)   # shadow: Deep analysis skips it when absent
RESEARCH = re.compile(r"^(sv_|ab_|cam2_decode|winner_exp|rr_(sim|build|eval|events)|diag|exp_|holdout|sweep|"
                      r"compare_|whowon|yt_|catalog_|extract_|annotate_|mm_test|ocr_test)|_eval$")
SRC_EXTRA = ["tick.png", "tick@2x.png", "fonts", "brand", "app.html", "review.html", "yolov8m.pt"]     # read by shipped code (font, browser pages, YOLO)
DOCS = ["README.md", "QUICK_START.txt", "CHANGELOG.md", "docs/third_party.md"]     # user docs only, no developer notes
APP_FILES = ["Bweh.exe", "tennis.ico"]
# PyTorch for the processor, same version as the main PC's CUDA build (speed_pack.PACK["nvidia"]), shipped in its place
CPU_TORCH = ROOT / "work" / "packs" / "cpu_torch"
CPU_TORCH_PIP = ["torch==2.6.0+cpu", "torchvision==0.21.0+cpu", "--index-url", "https://download.pytorch.org/whl/cpu"]
TORCH_DIRS = ("torch", "torchvision", "torchgen", "functorch")
SKIP_FILES = {"ffplay.exe"}

# Model / weights files a NEW match needs. (path, what reads it). Directories are copied whole (minus SKIP_DIRS).
MODELS = [
    ("work/model_v3_all.pkl", "point detector (detect_v3) + match start"),
    ("work/ball/end_model_wasb640.pkl", "point ends from the ball, WASB 640 tracks (ball_cut, ballstack)"),
    ("work/vcut/inplay_gru.pt", "points from the players' movement when the sound is no help (vcut)"),
    ("work/vcut/orphan_gbm.pkl", "short points from their serve (vcut)"),
    ("work/vcut/inplay_gru_singles.pt", "the same for singles (vcut)"),
    ("work/vcut/orphan_gbm_singles.pkl", "short singles points from their serve (vcut)"),
    ("work/vcut/end_snap.pkl", "clip ends from the last strike heard on our court (vcut)"),
    ("work/ball/thirdparty/WASB-SBDT/src", "WASB ball network code + config (ballnet, rally reader)"),
    ("work/ball/thirdparty/WASB-SBDT/LICENSE.md", "WASB licence"),
    ("work/ball/thirdparty/wasb_w/wasb_tennis.pth.tar", "WASB weights (ballnet default)"),
    ("work/ball/ft_models/ftH1.pt", "fine-tuned WASB the rally reader tracks with (ext_ball)"),
    ("work/rr/final_s0.pt", "rally reader ensemble"),
    ("work/rr/final_s1.pt", "rally reader ensemble"),
    ("work/rr/final_s2.pt", "rally reader ensemble"),
    ("work/rr/final_s3.pt", "rally reader ensemble"),
    ("work/rr/final_s4.pt", "rally reader ensemble"),
    ("work/rr/final_s5.pt", "rally reader ensemble"),
    ("work/rr/final_combine_wasb640.json", "reader + GBM combination, WASB 640 (suggest_winners)"),
    ("work/winner_shot_final_wasb640.pkl", "who-won GBM on WASB 640 tracks (suggest_winners)"),
    ("work/vis_end/model_full.pkl", "visual end of a point (vis_end, Thorough / Deep)"),
    ("work/thirdparty/artifacts/pose/yolo11m-pose.pt", "serve detection by pose (serve_pose)"),
    ("work/models/yolo11x-pose.pt", "full-res player tracking (track_full, Thorough / Deep)"),
    ("work/models/models--Systran--faster-whisper-small.en", "speech model for score calls (score_calls)"),
]
# Never shipped, whatever MODELS says (no licence, or trained from an unlicensed teacher): the copy runs the WASB
# ball stack (ballstack.py picks it because student.pt is absent) and the court chooser without RallyClip.
DENY = re.compile(r"^work/(ball/thirdparty/(tracknet_yastrebksv\.pt|TrackNet/)|thirdparty/artifacts/rallyclip|"
                  r"ball/student/student\.pt|ball/end_model\.pkl|winner_shot_final\.pkl|rr/final_combine(_vis)?\.json)",
                  re.I)
# Not shipped: DINOv2 (player_ids with PID_FEAT=dino only; the default "hist" needs no model), training data, labels,
# caches and per-match work.
SKIP_DIRS = {"__pycache__", ".git", "pics"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".html", ".csv", ".yaml", ".yml", ".cfg", ".ini", ".ps1", ".sh", ".toml",
            ".bat", ".cmd", ".js", ".css", ".xml", ".rst", ""}


def say(kind, text):
    print(f"{kind}: {text}", flush=True)


class BuildError(Exception):
    pass


# ---------------------------------------------------------------- which src modules
def _deps(name, mods):
    tree = ast.parse((SRC / f"{name}.py").read_text(encoding="utf-8"))
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            docs.add(id(n.body[0].value))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module.split(".")[0])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            out |= set(re.findall(r"\b(\w+)\.py\b", n.value))
            out |= set(re.findall(r"(?:^|;)\s*(?:import|from)\s+(\w+)", n.value))     # python -c "import x; ..."
    return {m for m in out if m in mods and m != name}


def modules():
    """(shipped, left out) src module names: the import / launch closure of ROOTS minus research code."""
    mods = {p.stem for p in SRC.glob("*.py")}
    keep, todo = set(), list(ROOTS)
    while todo:
        m = todo.pop()
        if m in keep or m in DEV_ONLY or RESEARCH.search(m):
            continue
        keep.add(m)
        todo += sorted(_deps(m, mods) - keep)
    return sorted(keep), sorted(mods - keep)


# ---------------------------------------------------------------- what to copy
def _walk(src, rel, skip_ext=()):
    if src.is_file():
        yield src, rel
        return
    for dp, dns, fns in os.walk(src):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for f in fns:
            if not f.endswith(skip_ext):
                p = Path(dp) / f
                yield p, rel / p.relative_to(src)


def plan(log=print, fetch=True):
    """[(source file, path in the copy)]. fetch=False: no download (the safety net)."""
    items = []
    rt = ROOT / "runtime"
    if not (rt / "python.exe").exists():
        raise BuildError("This app folder has no runtime\\ (run build_gui.ps1 once first).")
    if fetch:
        _cpu_torch(log)
    sp = rt / "Lib" / "site-packages"
    for d in sorted(rt.iterdir()):
        if d.name in ("Scripts", "packs"):  # pip launchers hold this PC's path; packs = this PC's graphics-card speed-up
            continue
        if d.name != "Lib":
            items += _walk(d, Path("runtime") / d.name, skip_ext=(".pyc",))
            continue
        for e in sorted(d.iterdir()):
            if e.name != "site-packages":
                items += _walk(e, Path("runtime") / "Lib" / e.name, skip_ext=(".pyc",))
        for e in sorted(sp.iterdir()):     # every package, but PyTorch comes from the processor-only build
            if e.name in TORCH_DIRS or re.match(r"(torch|torchvision)-[\d.]+\+\w+\.dist-info$", e.name):
                continue
            items += _walk(e, Path("runtime") / "Lib" / "site-packages" / e.name, skip_ext=(".pyc",))
    for e in sorted(CPU_TORCH.iterdir()) if CPU_TORCH.is_dir() else []:
        if e.name in TORCH_DIRS or e.name.endswith(".dist-info"):
            items += _walk(e, Path("runtime") / "Lib" / "site-packages" / e.name, skip_ext=(".pyc",))
    if not (ROOT / "ffmpeg" / "bin" / "ffmpeg.exe").exists():
        raise BuildError("This app folder has no ffmpeg\\ (run build_gui.ps1 once first).")
    items += [(f, r) for f, r in _walk(ROOT / "ffmpeg", Path("ffmpeg")) if f.name not in SKIP_FILES]
    for f in APP_FILES:
        if not (ROOT / f).exists():
            raise BuildError(f"{f} is missing (run build_gui.ps1 once first).")
        items.append((ROOT / f, Path(f)))
    for f in DOCS:
        items.append((public_doc(f), Path(f)))
    keep, _ = modules()
    items += [(SRC / f"{m}.py", Path("src") / f"{m}.py") for m in keep]
    for f in SRC_EXTRA:
        if (SRC / f).exists():
            items += _walk(SRC / f, Path("src") / f)
        else:
            log(f"  (not found, skipped: src/{f})")
    for m, _why in MODELS:
        if (ROOT / m).exists():
            items += _walk(ROOT / m, Path(m))
        else:
            log(f"  (not found, skipped: {m})")
    bad = [r.as_posix() for _, r in items if DENY.search(r.as_posix())]
    if bad:
        raise BuildError("These files must never be shared: " + ", ".join(bad[:10]))
    return items


def _cpu_torch(log=print):
    """work\\packs\\cpu_torch: PyTorch for the processor, downloaded once from download.pytorch.org."""
    if (CPU_TORCH / "torch" / "__init__.py").exists():
        return
    say("STEP", "Downloading PyTorch for the processor (once, about 0.3 GB)")
    tmp = CPU_TORCH.with_name("cpu_torch.new")
    shutil.rmtree(tmp, ignore_errors=True)
    r = subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", "install", "--no-deps",
                        "--no-compile", "--target", str(tmp)] + CPU_TORCH_PIP, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, env=dict(os.environ, BWEH_PACK="none"))
    if r.returncode != 0 or not (tmp / "torch" / "__init__.py").exists():
        raise BuildError("Couldn't download PyTorch for the processor: " + (r.stderr or r.stdout).strip()[-400:])
    shutil.rmtree(CPU_TORCH, ignore_errors=True)
    tmp.rename(CPU_TORCH)


def _local():
    try:
        return json.loads((ROOT / "local.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def release_folder():
    """local.json "release_folder" if it exists on this PC, else ""."""
    rf = str(_local().get("release_folder") or "")
    return rf if rf and Path(rf).is_dir() else ""


# Owner-only lines (2026-12-15): a line in CHANGELOG.md or QUICK_START.txt that ends in "(owner)" is about
# something only the owner's build has, so every copy made here (zip, public repo, release folder, website help)
# leaves it out. The public change log starts at the first public release: its entry is
# docs/changelog_first_public.md, and only later versions come from CHANGELOG.md.
OWNER_RE = re.compile(r"\(owner\)\**\s*$")
FIRST_PUBLIC = "2026.12.15"
PUBLIC_DOCS = ROOT / "work" / "public_docs"
PUBLIC_LOG_HEAD = "# Bweh change log\n\nWhat changed in Bweh, newest first. Versions are named by date (year.month.day).\n"


def _public_changelog(lines):
    """Versions after FIRST_PUBLIC (owner lines already gone; a version left with no entries is dropped),
    then the first public release's own entry."""
    secs, cur = [], None
    for ln in lines:
        m = re.match(r"^## (\d{4}\.\d{2}\.\d{2}(?:\.\d+)?)", ln)
        if m:
            cur = [m.group(1), [ln]]
            secs.append(cur)
        elif cur:
            cur[1].append(ln)
    out = [PUBLIC_LOG_HEAD]
    for ver, body in secs:
        if ver > FIRST_PUBLIC and any(b.lstrip().startswith(("- ", "* ")) for b in body):
            out.append("---\n\n" + "\n".join(body).strip() + "\n")
    first = (ROOT / "docs" / "changelog_first_public.md").read_text(encoding="utf-8")
    out.append("---\n\n" + first.strip() + "\n")
    return "\n".join(out)


def public_doc(name):
    """The copy of a doc that leaves this PC: owner lines left out (and, for the change log, the public history).
    Written to work\\public_docs and returned as its path; other docs are returned as they are."""
    src = ROOT / name
    if name not in ("CHANGELOG.md", "QUICK_START.txt"):
        return src
    lines = [ln for ln in src.read_text(encoding="utf-8").split("\n") if not OWNER_RE.search(ln)]
    text = _public_changelog(lines) if name == "CHANGELOG.md" else "\n".join(lines)
    out = PUBLIC_DOCS / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.read_text(encoding="utf-8") != text:
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return out


def version():
    """The app's version: the newest date heading in CHANGELOG.md (## 2026.12.09 ...)."""
    try:
        m = re.search(r"^## (\d{4}\.\d{2}\.\d{2}(?:\.\d+)?)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        return m.group(1) if m else "dev"
    except OSError:
        return "dev"


# ---------------------------------------------------------------- copy
def copy_all(items, app_dir):
    want = {rel.as_posix().lower() for _, rel in items}
    if app_dir.exists():                       # remove what an older copy had and this one doesn't
        for dp, dns, fns in os.walk(app_dir, topdown=False):
            for f in fns:
                p = Path(dp) / f
                if p.relative_to(app_dir).as_posix().lower() not in want:
                    p.unlink()
            for d in dns:
                q = Path(dp) / d
                if q.is_dir() and not any(q.iterdir()):
                    q.rmdir()
    total = sum(s.stat().st_size for s, _ in items) or 1
    done, last, copied = 0, 0.0, 0
    for s, rel in items:
        d = app_dir / rel
        st = s.stat()
        if not (d.exists() and d.stat().st_size == st.st_size and int(d.stat().st_mtime) == int(st.st_mtime)):
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            copied += 1
        done += st.st_size
        if time.time() - last > 1.5:
            last = time.time()
            say("PROGRESS", f"{done / 2**30:.1f}/{total / 2**30:.1f} GB copied")
    for d in ("output", "work", "results"):
        (app_dir / d).mkdir(parents=True, exist_ok=True)
    say("PROGRESS", f"{total / 2**30:.1f}/{total / 2**30:.1f} GB copied")
    return copied, total


# ---------------------------------------------------------------- personal-info check
def _git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def private_terms():
    """[(label, kind, text)] from THIS PC: kind "path" (also matched in binary files) or "word"."""
    import local_config
    cfg = local_config.load()
    t = []
    home = os.environ.get("USERPROFILE") or str(Path.home())
    user = os.environ.get("USERNAME") or Path(home).name
    t.append(("Windows profile path", "path", home))
    t.append(("Windows user name", "word", user))
    if cfg.get("footage_root"):
        t.append(("local.json footage_root", "path", str(cfg["footage_root"])))
    name, email = _git("config", "user.name"), _git("config", "user.email")
    if name:
        t.append(("git user.name", "word", name))
        t += [("git user.name", "word", w) for w in name.split() if len(w) >= 3]
    if email:
        t.append(("git user.email", "path", email))
        t.append(("git user.email", "word", email.split("@")[0]))
    t += [("local.json private_terms", "word", str(x)) for x in cfg.get("private_terms") or [] if str(x).strip()]
    seen, out = set(), []
    for x in t:
        if x[2].lower() not in seen:
            seen.add(x[2].lower())
            out.append(x)
    return out


def _initials(term):
    return re.fullmatch(r"[A-Z]{1,3}", term) is not None


def _word_re(term):
    if _initials(term):
        # initials: exact case, a whole word, and not a unit after a number ("6 GB", "{gb:.1f} GB", JS "+ ' GB'")
        return re.compile(r"(?<![\w}])(?<![\d}'\")] )" + term + r"(?!\w)")
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I)


def _path_re(term):
    sep = r"[\\/]+"
    parts = [re.escape(p) for p in re.split(sep, term.strip("\\/")) if p]
    body = sep.join(parts)
    if re.fullmatch(r"[A-Za-z]:", parts[0]):                       # C:\Users\x also as /c/Users/x
        body = "(?:" + body + "|" + sep + parts[0][0] + sep + sep.join(parts[1:]) + ")"
    return re.compile(body, re.I)


def _py_text_only(src):
    """The source with code blanked out: only comments and string literals left (same line / column layout). Initials
    are searched there only, so a constant named like someone's initials (e.g. a drag coefficient) is no hit."""
    import io
    import tokenize
    lines = src.splitlines(keepends=True)
    mask = [[c if c in "\r\n" else "}" for c in x] for x in lines]      # code -> "}" (so "{gb:.1f} GB" is a unit)
    keep = {tokenize.COMMENT, tokenize.STRING} | {getattr(tokenize, n) for n in ("FSTRING_MIDDLE",) if hasattr(tokenize, n)}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type not in keep:
                continue
            (r0, c0), (r1, c1) = tok.start, tok.end
            for r in range(r0, r1 + 1):
                a = c0 if r == r0 else 0
                b = c1 if r == r1 else len(lines[r - 1])
                mask[r - 1][a:b] = lines[r - 1][a:b]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src.splitlines()
    return ["".join(m).rstrip("\r\n") for m in mask]


# third-party code and model folders: their texts (vocabularies, upstream docs) hold ordinary words like any name,
# so only this PC's paths are searched there
THIRD_PARTY = ("work/models/", "work/ball/thirdparty/")


PUBLIC_ADDR = re.compile(r"(?:github\.com|api\.github\.com/repos)/[\w.-]+/bweh-public\b")


def public_ok():
    """local.json "public_ok": exact texts the owner chose to show on the website (the donation link's handle)."""
    import local_config
    return [str(x) for x in local_config.load().get("public_ok") or [] if len(str(x)) >= 8]


def scan(app_dir, terms=None):
    """Personal-info hits in a copy: ["file:line: term (label)"]. runtime\\ and ffmpeg\\ are third-party and skipped."""
    terms = terms if terms is not None else private_terms()
    ok_texts = public_ok()
    text_res = [(lab, k, t, _path_re(t) if k == "path" else _word_re(t)) for lab, k, t in terms]
    bin_res = []
    for lab, k, t in terms:
        if k == "path":
            bin_res.append((lab, t, re.compile(_path_re(t).pattern.encode("utf-8"), re.I)))
            bin_res.append((lab, t, re.compile(b"\\x00?".join(re.escape(c.encode()) for c in t), re.I)))   # UTF-16
    hits = []
    for dp, dns, fns in os.walk(app_dir):
        rel_d = Path(dp).relative_to(app_dir)
        if rel_d.parts[:1] in (("runtime",), ("ffmpeg",), (".git",)):
            dns[:] = []
            continue
        for f in fns:
            if f == ".git":                       # a git worktree's pointer file (holds this PC's path, never pushed)
                continue
            p = Path(dp) / f
            rel = p.relative_to(app_dir).as_posix()
            raw = p.read_bytes() if p.stat().st_size < 2**31 else b""
            is_text = p.suffix.lower() in TEXT_EXT and b"\x00" not in raw[:8192]
            third = rel.startswith(THIRD_PARTY)
            if is_text:
                txt = raw.decode("utf-8", "replace")
                lines = txt.splitlines()
                textonly = _py_text_only(txt) if p.suffix.lower() == ".py" else lines
                for i, line in enumerate(lines, 1):
                    line = PUBLIC_ADDR.sub("", line)     # the public repo's own address is public (release links)
                    if rel.startswith("website/"):
                        for x in ok_texts:
                            line = line.replace(x, "")
                    for lab, k, t, r in text_res:
                        if third and k != "path":
                            continue
                        hay = textonly[i - 1] if _initials(t) and i - 1 < len(textonly) else line
                        if r.search(hay):
                            hits.append(f"{rel}:{i}: {t} ({lab})")
            else:
                for lab, t, r in bin_res:
                    m = r.search(raw)
                    if m:
                        hits.append(f"{rel} (binary, byte {m.start()}): {t} ({lab})")
                        break
    return hits


# ---------------------------------------------------------------- zip
def make_zip(app_dir, zpath):
    files = [p for p in app_dir.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files) or 1
    tmp = zpath.with_suffix(".zip.part")
    done, last = 0, 0.0
    stored = {".pt", ".pth", ".tar", ".zip", ".gz", ".mp4", ".png", ".jpg", ".whl", ".npz"}   # already compressed
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=1) as z:
        for d in ("output", "work", "results"):          # keep the empty data folders in the zip
            z.writestr(f"{app_dir.name}/{d}/", "")
        for p in files:
            arc = f"{app_dir.name}/{p.relative_to(app_dir).as_posix()}"
            z.write(p, arc, compress_type=zipfile.ZIP_STORED if p.suffix.lower() in stored else zipfile.ZIP_DEFLATED)
            done += p.stat().st_size
            if time.time() - last > 1.5:
                last = time.time()
                say("PROGRESS", f"{done / 2**30:.1f}/{total / 2**30:.1f} GB zipped")
    tmp.replace(zpath)
    return zpath.stat().st_size


# ---------------------------------------------------------------- update parts (updater.py)
RELEASES_DIR = ROOT / "work" / "releases"        # this PC: the parts.json of every release built, to reuse old zips


def _public_web():
    u = str((_local().get("public_repo") or {}).get("url") or "https://github.com/gregbishopmav/bweh-public")
    u = re.sub(r"^https://[^@/]+@", "https://", u)
    return re.sub(r"\.git$", "", u)


def _self_managed(rel):
    """Files a changed part can ignore: sitecustomize.py (speed_pack.ensure_hook rewrites it at every start) and
    pip's bookkeeping in *.dist-info (RECORD, INSTALLER, REQUESTED: never read when the app runs)."""
    r = rel.replace("\\", "/")
    return r.endswith("site-packages/sitecustomize.py") or bool(
        re.search(r"\.dist-info/(RECORD|INSTALLER|REQUESTED)$", r))


def make_parts(app_dir, items, ver, dest):
    """Write app_dir\\parts.json and, in dest, Bweh-<ver>-parts.json + one Bweh-<ver>-<part>.zip per part that
    changed since the newest release built before (a part that didn't change keeps pointing at that release's zip).
    Prints the files to attach to the GitHub release."""
    import updater
    rels = sorted({r.as_posix() for _, r in items} | {"shared_copy.json"})
    files = {p: {} for p in updater.PARTS}
    for i, rel in enumerate(rels):
        f = app_dir / rel
        files[updater.part_of(rel)][rel] = [f.stat().st_size, updater.sha256(f)]
        if i % 500 == 0:
            say("PROGRESS", f"{i}/{len(rels)} files hashed")
    prev = {}
    olds = list(RELEASES_DIR.glob("parts-*.json")) if RELEASES_DIR.is_dir() else []
    olds = [o for o in olds if updater.newer(ver, o.stem[6:])]
    # by version, not by name: "parts-2026.12.18.json" sorts after "parts-2026.12.18.3.json" as text
    olds.sort(key=lambda o: [int(x) if x.isdigit() else 0 for x in o.stem[6:].split(".")])
    if olds:
        prev = json.loads(olds[-1].read_text(encoding="utf-8")).get("parts", {})
        print(f"update parts: compared with {olds[-1].name}", flush=True)
    web = _public_web()
    man = {"version": ver, "parts": {}}
    attach = []
    for name in updater.PARTS:
        fl = files[name]
        dg = updater.digest(fl)
        if prev.get(name, {}).get("digest") == dg:
            man["parts"][name] = dict(prev[name], files=fl)
            print(f"  {name}: unchanged, reuses {prev[name]['url']}", flush=True)
            continue
        pf = prev.get(name, {}).get("files", {})
        diff = {k for k in set(fl) | set(pf) if fl.get(k) != pf.get(k)}
        if pf and diff and all(_self_managed(k) for k in diff):
            # only files the app rewrites itself (sitecustomize) or pip's install bookkeeping differ: a friend's
            # copy doesn't need a 1.4 GB download for them
            man["parts"][name] = dict(prev[name])
            print(f"  {name}: unchanged apart from {len(diff)} self-managed file(s), reuses {prev[name]['url']}",
                  flush=True)
            continue
        zname = f"Bweh-{ver}-{name}.zip"
        zp = dest / zname
        stored = {".pt", ".pth", ".zip", ".gz", ".png", ".jpg", ".whl", ".npz", ".dll", ".pyd", ".exe"}
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=6) as z:
            for rel in sorted(fl):
                z.write(app_dir / rel, rel, compress_type=zipfile.ZIP_STORED
                        if Path(rel).suffix.lower() in stored and name != "app" else zipfile.ZIP_DEFLATED)
        man["parts"][name] = {"digest": dg, "url": f"{web}/releases/download/v{ver}/{zname}",
                              "size": zp.stat().st_size, "sha256": updater.sha256(zp), "files": fl}
        attach.append(zp)
        print(f"  {name}: changed, {zname} {zp.stat().st_size / 1e6:.1f} MB", flush=True)
    txt = json.dumps(man, indent=0)
    (app_dir / updater.MANIFEST).write_text(txt, encoding="utf-8")
    mp = dest / f"Bweh-{ver}-parts.json"
    mp.write_text(txt, encoding="utf-8")
    RELEASES_DIR.mkdir(parents=True, exist_ok=True)
    (RELEASES_DIR / f"parts-{ver}.json").write_text(txt, encoding="utf-8")
    print("release assets: " + " | ".join(str(x) for x in [mp] + attach), flush=True)
    return man


# ---------------------------------------------------------------- build
def _inside(a, b):
    try:
        a.relative_to(b)
        return True
    except ValueError:
        return False


def build(dest, make_zip_file=False, release=False):
    dest = Path(dest).resolve()
    app_dir = dest / "Bweh"
    if _inside(app_dir, ROOT) or _inside(ROOT, app_dir):
        raise BuildError("Pick a folder outside the app folder.")
    out = app_dir / "output"
    if out.exists() and any(p.name != "_app" for p in out.iterdir()):
        raise BuildError(f"{app_dir} already has matches in it (its output folder is not empty). Pick another folder.")
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say("STEP", "Listing what to copy")
    items = plan(log=lambda t: print(t, flush=True))
    keep, left = modules()
    print(f"src modules: {len(keep)} shipped of {len(keep) + len(left)}", flush=True)
    print("  shipped: " + " ".join(keep), flush=True)
    need = sum(s.stat().st_size for s, _ in items) * (2.05 if make_zip_file else 1.05)
    free = shutil.disk_usage(dest).free
    if free < need - (sum(p.stat().st_size for p in app_dir.rglob("*") if p.is_file()) if app_dir.exists() else 0):
        raise BuildError(f"Not enough free space on that drive: about {need / 1e9:.0f} GB needed, "
                         f"{free / 1e9:.0f} GB free.")
    say("STEP", "Copying the app")
    copied, total = copy_all(items, app_dir)
    # A friend's copy: marked by shared_copy.json beside Bweh.exe (version + its own setting defaults: no "for
    # training" buttons). Not output\\_app\\settings.json, so unzipping a newer copy over an older one keeps the
    # friend's settings and matches.
    ver = version()
    sc = {"version": ver, "defaults": {"show_training": False}}
    loc = _local()
    if str(loc.get("report_url", "")).startswith("https://"):    # where Help > Send a problem report uploads to
        sc["report_url"] = loc["report_url"]
    (app_dir / "shared_copy.json").write_text(json.dumps(sc, indent=1), encoding="utf-8")
    old = app_dir / "output" / "_app" / "settings.json"          # copies made before 2026.12.09 wrote this
    if old.exists() and json.loads(old.read_text(encoding="utf-8") or "{}") == {"show_training": False}:
        old.unlink()
    print(f"copied {copied} new or changed files of {len(items)} ({total / 2**30:.2f} GB) in {time.time() - t0:.0f} s",
          flush=True)
    say("STEP", "Checking the copy for personal information")
    terms = private_terms()
    print(f"personal-info check: {len(terms)} terms from this PC", flush=True)
    hits = scan(app_dir, terms)
    if hits:
        for h in hits[:200]:
            print("  " + h, flush=True)
        raise BuildError(f"The copy contains personal information ({len(hits)} places), so it was not finished. "
                         "Fix these lines and make the copy again:\n" + "\n".join(hits[:40])
                         + ("\n..." if len(hits) > 40 else ""))
    print("personal-info check: clean", flush=True)
    rn = str(loc.get("report_name") or "").strip()     # who reports reach ("reaches <name> directly"): added after
    if rn:                                              # the check on purpose: the owner's own chosen display name
        sc["report_name"] = rn[:40]
        (app_dir / "shared_copy.json").write_text(json.dumps(sc, indent=1), encoding="utf-8")
    zp = dest / f"Bweh-{ver}.zip"
    if make_zip_file:
        say("STEP", "Making the update parts")
        make_parts(app_dir, items, ver, dest)
        say("STEP", f"Making {zp.name}")
        t1 = time.time()
        zs = make_zip(app_dir, zp)
        print(f"zip: {zp} {zs / 2**30:.2f} GB in {time.time() - t1:.0f} s", flush=True)
    if make_zip_file and release:                      # local.json "release_folder" (e.g. a shared Dropbox folder)
        rf = Path(loc.get("release_folder") or "")
        if not str(rf) or not rf.is_dir():
            raise BuildError("No release folder: set \"release_folder\" in local.json to an existing folder.")
        say("STEP", f"Copying {zp.name} to the release folder")
        shutil.copy2(zp, rf / zp.name)
        print(f"release: {rf / zp.name}", flush=True)
        # the user 2026-12-12: the version history beside the zip, so friends can read what changed before unzipping
        shutil.copy2(public_doc("CHANGELOG.md"), rf / "CHANGELOG.md")
        print(f"release: {rf / 'CHANGELOG.md'}", flush=True)
    print(f"DONE {app_dir}" + (f" | {zp}" if make_zip_file else ""), flush=True)
    return app_dir


# ---------------------------------------------------------------- public source snapshot
# The private repo's history holds names and match notes, so it is never made public. Instead each release copies
# only the shareable source onto the `public` branch (a git worktree in work\public_repo), one commit per release,
# pushed to the public GitHub repo's main. No models, no runtime: those ship in the release zip.
PUBLIC_REMOTE = "public"
PUBLIC_BRANCH = "public"
PUBLIC_DIR = ROOT / "work" / "public_repo"
PUBLIC_FILES = ["README.md", "QUICK_START.txt", "CHANGELOG.md", "LICENSE", "docs/third_party.md", "build",
                "build_gui.ps1", "website"]
# local.json "public_repo" (this PC only): {"url": the public GitHub repo, "name" + "email": the author written on
# public commits, e.g. the GitHub account and its noreply address, so they never carry this PC's git e-mail address}


def source_plan():
    """[(source file, path in the public repo)]: the shipped src closure + user docs + build files + website."""
    keep, _ = modules()
    items = [(SRC / f"{m}.py", Path("src") / f"{m}.py") for m in keep]
    for f in SRC_EXTRA:
        if not f.endswith(".pt") and (SRC / f).exists():          # model weights ship in the zip, not the repo
            items += _walk(SRC / f, Path("src") / f)
    for f in PUBLIC_FILES:
        if not (ROOT / f).exists():
            raise BuildError(f"{f} is missing.")
        items += [(public_doc(r.as_posix()) if s.parent == ROOT else s, r) for s, r in _walk(ROOT / f, Path(f))
                  if r.as_posix() not in ("website/quick_start.txt", "website/pages.yml")]
    items.append((public_doc("QUICK_START.txt"), Path("website") / "quick_start.txt"))   # the site's help page reads it
    # The GitHub Pages workflow lives in website/ here (inert) and runs only in the public repo.
    items.append((ROOT / "website" / "pages.yml", Path(".github") / "workflows" / "pages.yml"))
    return items


def source(dest):
    """Make DEST hold exactly the public source tree (DEST\\.git is left alone), then run the personal-info check.
    Returns the hits (empty = clean)."""
    dest = Path(dest).resolve()
    items = source_plan()
    want = {r.as_posix() for _, r in items}
    for p in sorted(dest.rglob("*"), reverse=True):
        rel = p.relative_to(dest)
        if rel.parts[0] == ".git":
            continue
        if p.is_file() and rel.as_posix() not in want:
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    for s, r in items:
        d = dest / r
        if not d.exists() or d.read_bytes() != s.read_bytes():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
    return scan(dest)


def _pgit(*args, cwd=PUBLIC_DIR, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=600,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if check and r.returncode:
        raise BuildError(f"git {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()


def publish(message, push=False):
    """Refresh the `public` worktree, check it, commit it (if anything changed) and optionally push it."""
    say("STEP", "Before a release: were the app's texts read (tests/ui_texts.py, CLAUDE.md)?")
    pub = _local().get("public_repo") or {}
    if not all(pub.get(k) for k in ("url", "name", "email")):
        raise BuildError('Set "public_repo": {"url", "name", "email"} in local.json first.')
    if not (PUBLIC_DIR / ".git").exists():
        if _pgit("branch", "--list", PUBLIC_BRANCH, cwd=ROOT):
            _pgit("worktree", "add", str(PUBLIC_DIR), PUBLIC_BRANCH, cwd=ROOT)
        else:
            _pgit("worktree", "add", "--orphan", "-b", PUBLIC_BRANCH, str(PUBLIC_DIR), cwd=ROOT)
    say("STEP", "Copying the public source")
    hits = source(PUBLIC_DIR)
    if hits:
        raise BuildError(f"The public source contains personal information ({len(hits)} places), so nothing was "
                         "committed:\n" + "\n".join(hits[:40]))
    print("personal-info check: clean", flush=True)
    _pgit("add", "-A")
    if _pgit("status", "--porcelain"):
        _pgit("-c", f"user.name={pub['name']}", "-c", f"user.email={pub['email']}", "commit", "-q", "-m", message)
        print(f"committed: {message}", flush=True)
    else:
        print("no changes since the last public commit", flush=True)
    if push:
        if PUBLIC_REMOTE not in _pgit("remote", cwd=ROOT).split():
            _pgit("remote", "add", PUBLIC_REMOTE, pub["url"], cwd=ROOT)
        _pgit("push", PUBLIC_REMOTE, f"{PUBLIC_BRANCH}:main")
        print(f"pushed to {pub['url']}", flush=True)


def main(argv):
    if "--publish" in argv:
        try:
            publish(f"Bweh {version()}", push="--push" in argv)
        except BuildError as ex:
            say("ERROR", str(ex).replace("\n", " | "))
            return 1
        return 0
    if "--list" in argv:
        keep, left = modules()
        print(f"shipped src modules ({len(keep)} of {len(keep) + len(left)}):\n  " + " ".join(keep))
        print(f"left out ({len(left)}):\n  " + " ".join(left))
        for m, why in MODELS:
            print(("  ok   " if (ROOT / m).exists() else "  MISSING ") + f"{m}  ({why})")
        return 0
    if "--scan" in argv:
        hits = scan(Path(argv[argv.index("--scan") + 1]))
        print("\n".join(hits) or "clean")
        return 1 if hits else 0
    args = [a for a in argv if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    try:
        build(args[0], "--zip" in argv, "--release" in argv)
    except BuildError as ex:
        say("ERROR", str(ex).replace("\n", " | "))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
