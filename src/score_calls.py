"""Listen for spoken score calls before each serve ("forty fifteen", "three two", "deuce", "ad in") with Whisper.

    python score_calls.py MATCH [--eval]      # -> work/<id>/score_calls.json; --eval compares with the user's marks

Local speech recognition (faster-whisper, model small.en in work/models; MIT licence). Nothing leaves the PC and the
audio is only read, never put in a video. Per point: the main camera's audio from 7 s before the serve (pose's first
serve time when known, else the clip start + 1.4 s) to 0.3 s after it -> text -> parsed call:
  {"kind": "points", "a": server's points 0..3 or "ad", "b": receiver's, "all": bool, "deuce": bool}
  {"kind": "games", "a": int, "b": int}   ("three two", "5-4", "four all")
Servers call their own score first, so "a" is the server's (unknown for game calls: compared both ways).
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
VAD = __import__("os").environ.get("SC_VAD", "1") == "1"   # with VAD: fewer texts but no invented counting
PROMPT = None          # a list of score words as a prompt made Whisper "hear" counting in ball bounces: none
COUNT_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}
NUM = {"love": 0, "zero": 0, "oh": 0, "fifteen": 1, "15": 1, "thirty": 2, "30": 2, "forty": 3, "40": 3, "four-o": 3}
GAMES = {"zero": 0, "love": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7}

_model = None


def model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        import gpu
        dev = "cuda" if gpu.has_cuda() and gpu.dev() == "cuda" else "cpu"     # its engine runs on NVIDIA only
        _model = WhisperModel("small.en", device=dev, compute_type="float16" if dev == "cuda" else "int8",
                              download_root=str(ROOT / "work" / "models"))
    return _model


def counting(text):
    """Whisper's hallucination over bouncing balls: "one, two, three, four, ..." (4+ count words in a row)."""
    w = re.findall(r"[a-z]+", text.lower())
    run = best = 0
    for x in w:
        run = run + 1 if x in COUNT_WORDS else 0
        best = max(best, run)
    return best >= 4


_PT = {"0": 0, "00": 0, "15": 1, "5": 1, "30": 2, "40": 3}


def _digits(tok):
    """Whisper writes calls as numbers: "40-30" -> "40 30", "540" -> fifteen forty, "3015", "1540", "035"."""
    for i in range(1, len(tok)):
        a, b = tok[:i], tok[i:]
        if a in _PT and b in _PT and not (a == "5" and b == "5"):
            return _PT[a], _PT[b]
    return None


FIVE = {"five", "5"}     # The user's group says "five" for fifteen ("five all" = 15-all, "forty five" = 40-15)


def parse(text):
    """The last score call in the text, or None. A call that can be read two ways (the user's "five" = fifteen: "five all"
    is 15-all or five games all) comes back as {"kind": "alts", "alts": [call, call]}; review.Match keeps whichever
    fits the score. "first serve" / "second serve" alone -> {"kind": "serve", "n": 1 | 2} (not a score)."""
    c = _parse(text)
    if c is None and not counting(text):
        low = re.sub(r"[,.!?]", " ", text.lower())
        m = re.search(r"\b(first|1st|second|2nd)\s+serve\b", low)
        if m:
            return {"kind": "serve", "n": 1 if m.group(1) in ("first", "1st") else 2}
    return c


def _five(w, k):
    """'five' as fifteen in a points call -> (a, b) points, or None: "forty five", "thirty five", "love five",
    "five love", "five thirty", "five forty", "five all", "fifteen five"."""
    x = w[k]
    nxt = w[k + 1] if k + 1 < len(w) else ""
    if x not in FIVE and nxt not in FIVE:
        return None
    pt = lambda t: 1 if t in FIVE else NUM.get(t)
    if pt(x) is not None and (nxt == "all" or pt(nxt) is not None):
        return (1, 1) if nxt == "all" else (pt(x), pt(nxt))
    return None


def _parse(text):
    if counting(text):
        return None
    if re.search(r"\bthree\W+two\W+one\b", text.lower()):        # a countdown, not "three two" games (3274 camera B)
        return None
    low = text.lower()
    for word, rep in (("fun", "fifteen"), ("fif", "fifteen"), ("fifty", "fifteen"), ("thirteen", "thirty"),
                      ("fourteen", "forty"), ("for tea", "forty"), ("lover", "love"), ("loves", "love")):
        low = re.sub(r"\b" + word + r"\b", rep, low)
    t = re.sub(r"[,.!?]", " ", low)
    # a whole call written as one number: "540" (fifteen forty), "3015", "1540"
    for tok in re.findall(r"\b\d{3,4}\b", t):
        d = _digits(tok)
        if d:
            return {"kind": "points", "a": d[0], "b": d[1]}
    w = t.replace("-", " ").split()
    found = None
    for k in range(len(w)):
        x = w[k]
        nxt = w[k + 1] if k + 1 < len(w) else ""
        f5 = _five(w, k)
        if f5 is not None:
            pc = dict({"kind": "points", "a": f5[0], "b": f5[1]}, **({"all": True} if nxt == "all" else {}))
            if x in GAMES and (nxt in GAMES or nxt == "all"):         # "five all", "five love": games too
                gc = {"kind": "games", "a": GAMES[x], "b": GAMES[x] if nxt == "all" else GAMES[nxt]}
                found = {"kind": "alts", "alts": [pc, gc]}
            else:
                found = pc
            continue
        if x == "deuce":
            found = {"kind": "points", "deuce": True}
        elif x in ("ad", "advantage", "add") and nxt in ("in", "out", "server", "receiver", "me", "you", "us", "them"):
            found = {"kind": "points", "a": "ad" if nxt in ("in", "server", "me", "us") else 3,
                     "b": 3 if nxt in ("in", "server", "me", "us") else "ad"}
        elif x in NUM and (nxt in NUM or nxt == "all") and not (x in GAMES and nxt in GAMES and x not in ("love",)
                                                               and not (x in ("15", "30", "40") or nxt in ("15", "30", "40"))):
            # point calls: words (love fifteen) or the digits 15 / 30 / 40 ("love 40", "40 30", "15 all")
            if nxt == "all":
                if x not in ("forty", "40"):
                    found = {"kind": "points", "a": NUM[x], "b": NUM[x], "all": True}
            elif not (x in ("oh", "zero") and nxt in ("oh", "zero")):
                found = {"kind": "points", "a": NUM[x], "b": NUM[nxt]}
        elif x in GAMES and (nxt in GAMES or nxt == "all") and x not in ("love", "zero", "oh", "0"):
            b = GAMES[x] if nxt == "all" else GAMES[nxt]
            found = {"kind": "games", "a": GAMES[x], "b": b}
    return found


def windows(mid, pts):
    srv = []
    try:
        srv = [(float(r["t0"]), float(r["first_t"])) for r in csv.DictReader(open(ROOT / "work" / mid / "serves.csv"))
               if r.get("first_t")]
    except Exception:
        pass
    out = []
    for s, e in pts:
        t = s + 1.4
        if srv:
            t0, ft = min(srv, key=lambda r: abs(r[0] - s))
            if abs(t0 - s) < 3.0 and s - 1.0 <= ft <= s + 6.0:
                t = ft
        out.append((max(0.0, t - 7.0), t + 0.3))
    return out


def run(mid, log=print):
    from scipy.io import wavfile
    import review
    sr, x = wavfile.read(str(ROOT / "work" / mid / "raw_16k.wav"))
    x = x.astype(np.float32) / 32768.0
    pts = [(float(r["start_s"]), float(r["end_s"])) for r in csv.DictReader(open(ROOT / "output" / mid / "points.csv"))]
    m = model()
    res = []
    for i, (a, b) in enumerate(windows(mid, pts)):
        seg = x[int(a * SR): int(b * SR)]
        segs, _ = m.transcribe(seg, language="en", beam_size=5, initial_prompt=PROMPT, vad_filter=VAD,
                               vad_parameters={"min_silence_duration_ms": 300},
                               condition_on_previous_text=False, temperature=0.0)
        text = " ".join(s.text.strip() for s in segs if s.no_speech_prob < 0.6 and s.compression_ratio < 2.2)
        res.append({"i": i, "t0": round(a, 2), "t1": round(b, 2), "text": text, "call": parse(text)})
    (ROOT / "work" / mid / "score_calls.json").write_text(json.dumps(res, indent=1))
    log(f"{mid}: {len(res)} points, a call heard on {sum(r['call'] is not None for r in res)}")
    return res


def truth_points(st):
    """(server's, receiver's) points before this point, 0..3 / "ad", or "deuce", from a scoring.State."""
    if st.tb:
        return None
    p = st.points[st.server], st.points[1 - st.server]
    if p[0] >= 3 and p[1] >= 3:
        return "deuce" if p[0] == p[1] else (("ad", 3) if p[0] > p[1] else (3, "ad"))
    return p


def evaluate(mid):
    import review
    review.Match.save = lambda self: None
    m = review.Match(mid, review.newest_video(mid))
    ws, best, states, _ = m.resolve()
    calls = json.loads((ROOT / "work" / mid / "score_calls.json").read_text())
    n_pts = n_ok = n_g = n_gok = n_gok_srv = 0
    wrong = []
    for r in calls:
        i, c = r["i"], r["call"]
        if c is None or i >= len(states) or ws[i] not in (0, 1, "?", "g"):
            continue
        st = states[i]
        if c["kind"] == "points":
            tp = truth_points(st)
            if tp is None:
                continue
            n_pts += 1
            ok = (tp == "deuce" and c.get("deuce")) or (tp != "deuce" and not c.get("deuce")
                                                       and (c.get("a"), c.get("b")) == tp)
            n_ok += ok
            if not ok:
                wrong.append((i + 1, r["text"][-60:], tp))
        else:
            g = st.games[st.server], st.games[1 - st.server]
            n_g += 1
            n_gok += (c["a"], c["b"]) in (g, g[::-1])
            n_gok_srv += (c["a"], c["b"]) == g
    n = len(calls)
    print(f"{mid}: {n} points; point-score calls heard {n_pts} ({n_pts / n:.0%}), right {n_ok} "
          f"({n_ok / max(n_pts, 1):.0%}); game calls {n_g}, right either order {n_gok}, server first {n_gok_srv}")
    for w in wrong[:8]:
        print("   wrong:", w)


if __name__ == "__main__":
    mid = sys.argv[1]
    if "--eval" not in sys.argv or not (ROOT / "work" / mid / "score_calls.json").exists():
        run(mid)
    if "--eval" in sys.argv:
        evaluate(mid)
