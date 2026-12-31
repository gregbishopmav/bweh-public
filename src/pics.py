"""Memes, GIFs and pictures over the video (the owner 2026-12-30): search, download, captions, frames.

A picture is an entry of score.json "texts" like a text box (same place, length, undo, timeline bar), with
    "pic": its file in output/<id>/pictures/, "w": width as a share of the frame at size 1, "cap": [top, bottom] words,
    "url": where it was downloaded from (not for the user's own files), "name": what the lists call it.
Pictures from the search or dragged in from a website (files web_...) are deleted once the finished video is made and fetched
again from "url" when needed; the user's own (opened, pasted, dropped files) are copied into the folder and stay.

Search: the window shows the websites' own search pages (imgflip.com for memes, giphy.com for GIFs) in the web view that is part
of Windows; a click on a picture takes it (PICK_JS, web_pick). No key, no fee, their whole libraries (the owner 2026-12-30: free,
as easy as possible, deleted after the render). Without that web view or offline from those sites: the lists of memegen.link and
imgflip's popular templates, fetched whole and searched here."""
import hashlib
import io
import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Bweh"}
MAX_BYTES = 30_000_000
MAX_SIDE = 960               # pixels: a picture covers part of a 1080p frame
MOVING_SIDE = 480            # and a moving one: every frame of it is kept in memory
MAX_S = 12.0                 # a moving picture longer than this is cut there, then starts over
FPS = 25
KINDS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".mp4", ".webm", ".mov")
MEMEGEN = "https://api.memegen.link/templates"
IMGFLIP = "https://api.imgflip.com/get_memes"
# not offered in the search (the lists are made by the public)
NOT_SHOWN = re.compile(r"hitler|nazi|9/11|second plane|cocaine|rape|porn|nsfw|\bkkk\b|suicide|fuck|bitch|gangsta|black (guy|man)", re.I)
# what people type for a moment -> parts of the lists' own names
MOODS = {
    "cheers toast celebrate celebration congrats raise raised glass": "cheers;soccer celebration;success kid;socially awesome penguin;crab rave;coffin dance;dancin;dancing;andy dwyer",
    "win winner won victory great shot winning champion yes": "success kid;leonardo dicaprio cheers;leo strutting;first try;perfection;absolute cinema;stonks;soccer celebration;crab rave;andy dwyer;epic handshake;giga chad;feels good;leonidas;this is sparta",
    "fail miss missed error unforced oops mistake bad shot loser lost lose": "bad luck brian;facepalm;disaster girl;bike fall;minor mistake;crying on floor;immediately regret;you should feel bad;milk was a bad choice;at least you tried;train hitting;car drives off;fridge disappointment;days without;0 days;clown;what did it cost;drowning;yeet",
    "clap applause bravo well done nice perfect ace winner": "absolute cinema;perfection;salt bae;seal of approval;oprah;leonardo dicaprio cheers;success kid;first try;i guarantee it;andy dwyer;something of a scientist",
    "shock shocked surprised wow what omg no way unbelievable": "surprised pikachu;surprised announcer;monkey puppet;vince mcmahon reaction;kombucha;what the hell;is this a pigeon;scroll of truth;whisper and goosebumps;pablo;dafoe looking up;absolute cinema",
    "sad cry crying tears upset": "crying;sad;feels bad man;forever alone;squidward;waiting skeleton;disappointed;butthurt;pablo;worst day",
    "angry rage mad furious yell yelling scream": "rage table;woman yelling;yelling beaver;scream;bee movie;american chopper;y u no;karate kyle;no soup;crashing out;grinds my gears;batman slapping;grumpy",
    "dance dancing party happy": "dance;dancin;dancing;crab rave;bongo cat;spongebob rainbow;happening;soccer celebration;andy dwyer;hotline",
    "nope no never wrong denied out": "no god no;no soup;nothing to do here;we don't do that;drake;stop it;homer disappears;nononowait;disappearing;shaggy;y u no;no - yes",
    "confused lost huh think thinking which score math": "confused;math lady;futurama fry;travolta;philosoraptor;what year is it;gandalf;roll safe;charlie conspiracy;zoning out;no idea what;pigeon;too confusing",
    "fire hot on fire heat": "this is fine;elmo;disaster girl;burning;so hot right now;gunna",
    "run running fast sprint chase speed": "running away balloon;shrek running;grinch running;nothing to do here;left exit;fast flash;speedrunner;bateman walking;the rock driving",
    "tired exhausted old sleep sleeping hot long rally": "sleeping shaq;waiting skeleton;sweat;pepperidge;crying on floor;types of headache;daily struggle;hide the pain;monkey waiting",
    "nervous sweat sweating pressure tense match point": "daily struggle;two buttons;sweat;panik;monkey puppet;hide the pain;typing;interstellar;hypnosis;draw 25",
    "close call line call in out argue argument umpire replay": "spider;american chopper;woman yelling;change my mind;same picture;security check;futurama fry;suspicious;skeptical;look at me;captain now",
    "smash overhead power hit hard kill destroy": "will smith slapping;batman slapping;this is sparta;rage table;flex tape;thanos;train hitting;undertaker;elevator fight;kicks down;explosion;hammering",
    "lob high up sky look up": "looking up;ancient aliens;yeet;drowning high five;you're scaring;light touches",
    "partner team friends doubles teamwork high five": "epic handshake;drowning high five;two friends;friendship ended;spider;not the same;distracted;all my homies;we are not",
    "comeback again back": "it's happening;here it comes;insanity wolf;bernie;once again;always has been;another;palpatine;undertaker",
    "wait waiting slow late": "waiting;running late;nononowait;distracted;are ya gonna do;spongebob searching;worst day",
    "lucky luck net cord let": "bad luck;so i got that goin;first try;success kid;would be so happy;i should not have;finds a way",
    "laugh laughing funny lol": "laughing;tony stark;leo;insane peter;evil kermit;condescending;joker",
    "cat cats kitty": "cat;kitty;cheezburger;boat",
    "dog dogs doge puppy": "doge;cheems;dog;only throw;this is fine",
    "money expensive pay": "money;rent is too damn;wallet;getting paid;best i can do;stonks",
}


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", "", str(s).lower().replace("-", " ")).strip()


def fetch(url, limit=MAX_BYTES, timeout=7):
    """(bytes, content type) of an https address; ValueError in plain words otherwise."""
    if not str(url).lower().startswith("https://"):
        raise ValueError("Only https:// addresses can be used.")
    for left in (2, 1, 0):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)
            break
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError) as e:      # a name lookup or a connection that hangs once often works the
            if not left or not isinstance(getattr(e, "reason", e), (socket.gaierror, TimeoutError)):    # next moment
                raise
            time.sleep(0.3)
    with r:
        if not r.geturl().lower().startswith("https://"):
            raise ValueError("Only https:// addresses can be used.")
        data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError("That file is too big for a picture over the video.")
        return data, (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()


def parse_lists(memegen, stills, moving):
    """The three lists as [{"name", "url", "thumb", "words", "gif"}], without doubles and what isn't shown."""
    out, seen = [], set()

    def add(name, url, thumb, extra, gif):
        k = (norm(name).replace(" ", ""), gif)
        if not name or not str(url).startswith("https://") or NOT_SHOWN.search(name + " " + extra) or k in seen:
            return
        seen.add(k)
        low = norm(name)
        moods = " ".join(m for m, parts in MOODS.items() if any(p and norm(p) in low for p in parts.split(";")))
        out.append({"name": name.strip(" ,"), "url": url, "thumb": thumb, "gif": gif, "title": low,
                    "words": norm(extra), "moods": moods})
    plain = {norm(t.get("name")).replace(" ", ""): str(t.get("url") or "")          # on both lists: imgflip's picture,
             for t in ((stills or {}).get("data") or {}).get("memes") or []}         # memegen.link puts its name in a corner
    for t in memegen or []:
        u = str(t.get("blank") or "")
        same = plain.get(norm(t.get("name")).replace(" ", ""))
        if same:
            add(str(t.get("name") or ""), same, same, " ".join(map(str, t.get("keywords") or [])), False)
            continue
        add(str(t.get("name") or ""), u, u + "?width=240", " ".join(map(str, t.get("keywords") or [])), False)
    for lst, gif in ((stills, False), (moving, True)):
        for t in ((lst or {}).get("data") or {}).get("memes") or []:
            add(str(t.get("name") or ""), str(t.get("url") or ""), str(t.get("url") or ""), "", gif)
    return out


def lists():
    """All templates of both services. One service down: the other's. Both down: the error."""
    from concurrent.futures import ThreadPoolExecutor
    got, err = [], None
    with ThreadPoolExecutor(3) as ex:
        for f in [ex.submit(fetch, u) for u in (MEMEGEN, IMGFLIP, IMGFLIP + "?type=gif")]:
            try:
                got.append(json.loads(f.result()[0]))
            except Exception as e:  # noqa: BLE001
                got.append(None)
                err = e
    out = parse_lists(*got)
    if not out:
        raise err or ValueError("no pictures came back")
    return out


def search(items, words, gif):
    """The templates for the typed words, best first: in the name, then the service's own keywords, then the mood words."""
    ws = norm(words).split()
    if not ws:
        return [x for x in items if x["gif"] == gif]
    out = []
    for n, x in enumerate(items):
        if x["gif"] != gif:
            continue
        score = 0
        for w in ws:
            stem = w[:-1] if len(w) > 3 and w.endswith("s") else w
            starts = lambda s: any(p.startswith(stem) for p in s.split())    # noqa: E731
            hit = 9 if starts(x["title"]) else 6 if starts(x["words"]) else 3 if starts(x["moods"]) else 0
            score += hit
        if score:
            out.append((-score, n, x))
    return [x for _, _, x in sorted(out, key=lambda r: r[:2])]


# Runs in the search page shown in the window (gui.WebPick): a click on a picture is kept for us instead of opening its page.
PICK_JS = r"""(function(){
var w=window;
if(!w.__bweh){w.__bweh={p:null};
 var ok=function(s){return /^https:\/\/([a-z0-9]+\.)?giphy\.com\/(media\/)?|^https:\/\/i\.imgflip\.com\//.test(s||'')&&!/\/static\/|\/avatars\/|\/headers\/|\/channel_assets\//.test(s)};
 var src=function(m){return m.currentSrc||m.src||(m.querySelector&&m.querySelector('source')||{}).src||''};
 document.addEventListener('click',function(e){
  if(!e.isTrusted||e.button)return;
  var t=e.target,a=t.closest&&t.closest('a'),h=a?a.href:'',m=null;
  if(t.closest&&t.closest('button'))return;
  var gif=/giphy\.com\/(gifs|stickers|clips)\/[^\/?#]+$/.test(h),gen=/imgflip\.com\/(memegenerator|meme|memetemplate|gif-maker)\/./.test(h);
  document.elementsFromPoint(e.clientX,e.clientY).forEach(function(x){if(!m&&/^(IMG|VIDEO)$/.test(x.tagName)&&x.clientWidth>60&&(gif||ok(src(x))))m=x});
  if(!m&&gen){for(var b=a,n=0;b&&n<4&&!m;b=b.parentElement,n++){var c=b.querySelectorAll('img,video');if(c.length==1&&ok(src(c[0])))m=c[0]}}
  if(!m)return;
  e.preventDefault();e.stopImmediatePropagation();
  w.__bweh.p={src:src(m),href:h,name:m.alt||(a&&(a.title||a.textContent))||document.title||''};
  if(w.__bweh.m)w.__bweh.m.style.outline='';w.__bweh.m=m;m.style.outline='4px solid #f59e0b';m.style.outlineOffset='-4px';
 },true)}
if(/giphy/.test(location.host)&&document.documentElement){
 var z=w.innerWidth<1080&&w.innerWidth>300?Math.floor(w.innerWidth/10.8)/100:1;      // giphy.com is wider than the window
 if(w.__bweh.z!==z){w.__bweh.z=z;document.documentElement.style.zoom=z}}
var p=w.__bweh.p;w.__bweh.p=null;
return p?JSON.stringify(p):/(^|\.)(giphy|imgflip)\.com$/.test(location.host)&&document.images.length>3?'+':''})()"""


def web_pick(src, href, name):
    """What a click in the search page picked: (addresses to try, best first; its name). No addresses: not a picture."""
    src, href, name = str(src or ""), str(href or ""), " ".join(str(name or "").split())
    s, h = urllib.parse.urlsplit(src), urllib.parse.urlsplit(href)
    name = re.sub(r"\s*((Meme|GIF|Blank) Template|- Imgflip|- Find & Share on GIPHY).*$", "", name, flags=re.I)[:60].strip()
    if (s.hostname or "").endswith(".imgflip.com") and s.scheme == "https":
        small = re.match(r"/\d/([a-z0-9]+)(\.\w+)$", s.path)           # /4/x.jpg is the small copy of /x.jpg, or of a moving one
        return ([f"https://i.imgflip.com/{small.group(1)}{k}" for k in (small.group(2), ".png", ".gif", ".mp4")] if small else []) + [src], name
    code = re.search(r"/(?:gifs|stickers|clips)/(?:[^/]*-)?([A-Za-z0-9]{8,})$", h.path) if (h.hostname or "").endswith("giphy.com") else None
    code = code or (re.search(r"/media/(?:v1\.[^/]+/)?([A-Za-z0-9]{8,})/", s.path) if (s.hostname or "").endswith(".giphy.com") else None)
    if code:
        return [f"https://i.giphy.com/media/{code.group(1)}/giphy.{k}" for k in ("gif", "mp4")], name     # .mp4: when the GIF is huge
    return [], name


def fetch_first(urls):
    """(bytes, address) of the first of these addresses that gives a picture."""
    err = None
    for u in urls:
        try:
            d = fetch(u)[0]
            if kind_of(d):
                return d, u
        except Exception as e:  # noqa: BLE001
            err = err or e
    raise ValueError(f"That picture couldn't be downloaded{f' ({err})' if err else ''}. Try another one.")


def web_search(words, gif):
    """The website's own search page: shown in the window, or in the browser when Windows has no web view."""
    q = urllib.parse.quote(words.strip())
    if gif:
        return f"https://giphy.com/search/{q.replace('%20', '-')}" if q else "https://giphy.com/"
    return "https://imgflip.com/memesearch?q=" + q.replace("%20", "+") if q else "https://imgflip.com/memetemplates"


def kind_of(data):
    """The file ending these bytes should have, by what they are (not what they say), or None."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    if data[4:8] == b"ftyp":
        return ".mp4"
    if data[:4] == b"\x1aE\xdf\xa3":
        return ".webm"
    return None


def store(folder, data, web=False):
    """Keep these bytes as a picture of the match; returns the file name. ValueError when it isn't a picture.
    web = downloaded, by the search or dropped from a website: the name says so and clear() deletes it."""
    kind = kind_of(data)
    if not kind:
        raise ValueError("That isn't a picture, a GIF or a short video.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / ("web_" * web + hashlib.sha1(data).hexdigest()[:16] + kind)
    if not f.exists() or f.stat().st_size != len(data):
        part = f.with_suffix(".part")
        part.write_bytes(data)
        part.replace(f)
    try:
        if not load(f):
            raise ValueError
    except Exception:  # noqa: BLE001
        f.unlink(missing_ok=True)
        raise ValueError("That picture can't be opened.") from None
    return f.name


def _small(im, side=MAX_SIDE):
    im = im.convert("RGBA")
    k = side / max(im.size)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS) if k < 1 else im


def load(f, first=False):
    """[(RGBA picture, seconds it shows)]: one for a still picture. first = only the first frame (thumbnails)."""
    f = Path(f)
    if f.suffix.lower() in (".mp4", ".webm", ".mov"):
        import cv2
        cap, out = cv2.VideoCapture(str(f)), []
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 240 else 25.0
        try:
            while len(out) < MAX_S * fps:
                ok, fr = cap.read()
                if not ok:
                    break
                out.append((_small(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), MOVING_SIDE), 1 / fps))
                if first:
                    break
        finally:
            cap.release()
        step = max(1, round(fps / FPS))
        return [(im, d * step) for im, d in out[::step]]
    out, total = [], 0.0
    with Image.open(f) as im:
        side = MOVING_SIDE if getattr(im, "n_frames", 1) > 1 else MAX_SIDE
        for fr in ImageSequence.Iterator(im):
            d = float(fr.info.get("duration") or 100) / 1000
            d = 0.1 if d < 0.015 else d                 # browsers do the same with a GIF that says 0
            out.append((_small(fr, side), d))
            total += d
            if first or total >= MAX_S or len(out) >= 400:
                break
    return out


def _font(px):
    for f in (r"C:\Windows\Fonts\impact.ttf", None):
        try:
            if f:
                return ImageFont.truetype(f, px)
        except OSError:
            pass
    from scoreboard_overlay import FONT_B
    return ImageFont.truetype(FONT_B, px)


def caption_layer(size, cap):
    """The words of a meme (white, black edge, capitals, top and bottom) as a clear picture of this size, or None."""
    from scoreboard_overlay import font_runs, wrap_text
    top, bottom = (list(cap or []) + ["", ""])[:2]
    if not (str(top).strip() or str(bottom).strip()):
        return None
    w, h = size
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for text, low in ((top, False), (bottom, True)):
        text = " ".join(str(text).split()).upper()
        if not text:
            continue
        px = max(10, round(min(h * 0.17, w * 0.13)))
        while True:                                     # as big as fits: a third of the height at most
            f = _font(px)
            lines = [x for x in wrap_text(text, f, w * 0.94) if x]
            if px <= 10 or (len(lines) * px * 1.12 <= h * 0.36 and max(f.getlength(x) for x in lines) <= w * 0.96):
                break
            px -= 2
        lh, edge = px * 1.12, max(1, round(px / 14))
        y = h - len(lines) * lh - h * 0.02 if low else h * 0.02
        for ln in lines:
            runs = font_runs(ln, f, px)
            x = (w - sum(g.getlength(t) for t, g in runs)) / 2
            for t, g in runs:
                d.text((x, y + px * 0.92), t, font=g, fill="white", anchor="ls", embedded_color=g is not f,
                       **({"stroke_width": edge, "stroke_fill": "black"} if g is f else {}))
                x += g.getlength(t)
            y += lh
    return im


def frames(f, cap=None):
    """load() with the words on every frame."""
    out = load(f)
    lay = caption_layer(out[0][0].size, cap) if out else None
    return [(Image.alpha_composite(im, lay), d) for im, d in out] if lay else out


def at(fr, t):
    """Number of the frame that shows t seconds after the picture came up (it starts over at the end)."""
    if len(fr) < 2:
        return 0
    t %= sum(d for _, d in fr)
    for n, (_, d) in enumerate(fr):
        t -= d
        if t < 0:
            return n
    return len(fr) - 1


def size_in(tx, im, vw, vh):
    """(w, h) in pixels of picture im of entry tx on a vw x vh frame."""
    w = float(tx.get("w", 0.25)) * float(tx.get("s", 1.0)) * vw
    return max(2, round(w)), max(2, round(w * im.height / im.width))


def first_width(im, vw=1920, vh=1080):
    """The width (share of the frame) a new picture gets: a quarter of the frame, less when it is tall."""
    return round(min(0.25, 0.36 * vh * im.width / im.height / vw), 4)


def movie(fr, size, phase, seconds, out):
    """A moving picture with its see-through parts, `seconds` long from `phase` seconds into it, as a .mov for the render."""
    small = {}
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{size[0]}x{size[1]}",
           "-r", str(FPS), "-i", "-", "-c:v", "qtrle", "-fflags", "+bitexact", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for k in range(max(1, int(seconds * FPS + 0.999))):
            n = at(fr, phase + k / FPS)
            if n not in small:
                small[n] = fr[n][0].resize(size, Image.LANCZOS).tobytes()
            p.stdin.write(small[n])
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError("the moving picture could not be prepared")
    return out


def ensure(folder, tx):
    """The picture file of entry tx, fetched again if it was cleared after a render. ValueError in plain words if it can't."""
    name = str(tx.get("pic") or "")
    if not name or Path(name).name != name:
        raise ValueError("it has no picture")
    f = Path(folder) / name
    if f.exists() and f.stat().st_size:
        return f
    if not tx.get("url"):
        raise ValueError("its file is gone from the match's folder")
    try:
        data = fetch(tx["url"])[0]
        got = store(folder, data, True)
    except Exception as ex:  # noqa: BLE001
        raise ValueError(f"it couldn't be downloaded again ({ex})") from ex
    if got != name:                       # the service re-saved it: same picture, other bytes
        (Path(folder) / got).replace(f)
    return f


def show(folder, tx):
    """frames() of entry tx for looking at. One that was cleared after a render is fetched for that only: no file stays."""
    import tempfile
    f = Path(folder) / Path(str(tx.get("pic") or "x")).name
    if f.exists() or not tx.get("url"):
        return frames(ensure(folder, tx), tx.get("cap"))
    with tempfile.TemporaryDirectory(prefix="bweh_pic_") as d:
        return frames(ensure(d, tx), tx.get("cap"))


def came_from(f):
    """The address on GIPHY or imgflip a saved file was downloaded from (Windows notes it beside the file), or None."""
    try:
        with open(f"{f}:Zone.Identifier", encoding="utf-8", errors="replace") as h:
            u = re.search(r"^HostUrl=(https://\S+)", h.read(4000), re.M)
    except OSError:
        return None
    host = (urllib.parse.urlsplit(u.group(1)).hostname or "").lower() if u else ""
    return u.group(1) if re.search(r"(^|\.)(giphy|imgflip)\.com$", host) else None


def clear(folder, texts):
    """After the finished video is made: delete what was downloaded, used or not (it can be fetched again), keep the user's own."""
    own = {t.get("pic") for t in texts if t.get("pic") and not t.get("url")}
    for f in Path(folder).glob("web_*"):
        f.unlink(missing_ok=True)
    for t in texts:
        n = str(t.get("pic") or "")
        if t.get("url") and n and Path(n).name == n and n not in own:
            (Path(folder) / n).unlink(missing_ok=True)


def from_bytes(data):
    """First frame of a downloaded picture, for a thumbnail."""
    k = kind_of(data)
    if k in (".mp4", ".webm"):
        import os
        import tempfile
        fd, p = tempfile.mkstemp(k)
        try:
            os.write(fd, data)
            os.close(fd)
            return load(p, first=True)[0][0]
        finally:
            Path(p).unlink(missing_ok=True)
    return _small(Image.open(io.BytesIO(data)))
