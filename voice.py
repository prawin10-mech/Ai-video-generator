"""Natural speech with Kokoro, an open voice model (Apache 2.0). Runs on this computer.

The model is downloaded once from its official GitHub release and kept in ~/.cache/still_here.
A word the dictionary does not know stops the program: add its sounds to voice/names.json.
"""
import gzip
import hashlib
import json
import re
import urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent / "voice"
CACHE = Path.home() / ".cache" / "still_here"
URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {"kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
         "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"}
RATE = 24000
WORDS = json.load(gzip.open(HERE / "words.json.gz", "rt"))
NAMES = json.loads((HERE / "names.json").read_text())
VOCAB = json.loads((HERE / "vocab.json").read_text())
VOWELS = set("AIOQWYaeiouæɑɐɒɔəɚɛɜɪʊʌᵊᵻ")
WEAK = dict(a="ɐ", an="ɐn", i="ˌI", am="æm", at="æt", but="bʌt", can="kæn", that="ðæt", them="ðəm", some="sʌm", his="hɪz", my="mI", me="mi", we="wi", he="hi", she="ʃi", it="ɪt", they="ðA", you="ju", so="sˌO")
_s = None


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        f = CACHE / name
        if not f.exists():
            print("downloading", name, flush=True)
            tmp = f.with_suffix(".part")
            with urllib.request.urlopen(URL + name, timeout=300) as r, open(tmp, "wb") as o:
                while b := r.read(1 << 20):
                    o.write(b)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                tmp.unlink()
                raise SystemExit(f"{name} did not download correctly")
            tmp.rename(f)


def _look(w, verb=False):
    for k in (w, w.lower(), w.capitalize()):
        v = NAMES.get(k) or WORDS.get(k)
        if isinstance(v, dict):
            v = v.get("VERB") if verb and v.get("VERB") else v["DEFAULT"]
        if v:
            return v
    return None


def sounds(word, after_vowel=None):
    """Spelling to sounds for one word."""
    w = word.replace("’", "'")
    lo = w.lower()
    if lo == "the":
        return "ði" if after_vowel else "ðə"
    if lo == "to":
        return "tʊ" if after_vowel else "tə"
    if lo in WEAK:
        return WEAK[lo]
    v = _look(w)
    if v:
        return v
    for end, base in (("'s", w[:-2]), ("s", w[:-1]), ("es", w[:-2])):
        if lo.endswith(end) and _look(base):
            b = _look(base)
            return b + ("ᵻz" if b[-1] in "szʃʒʧʤ" else "s" if b[-1] in "ptkfθ" else "z")
    for end, add in (("ed", None), ("ing", "ɪŋ"), ("'ll", "ᵊl"), ("'ve", "əv"), ("'d", "d"), ("'re", "əɹ"), ("ly", "li")):
        if lo.endswith(end):
            st = w[:-len(end)]
            for base in (st, st + "e", st[:-1] if len(st) > 2 and st[-1] == st[-2:-1] else st):
                b = _look(base)
                if b:
                    return b + (add or ("ᵻd" if b[-1] in "td" else "t" if b[-1] in "pkfθsʃʧ" else "d"))
    if "-" in w:
        return " ".join(sounds(q) for q in w.split("-") if q)
    raise SystemExit(f'The voice does not know "{word}". Add its sounds to voice/names.json (see GUIDE.md).')


def parse(text):
    """Split a line into words. *stars* mark amber words, {word|sounds} gives sounds by hand."""
    out, hot = [], False
    for tok in re.findall(r"\{[^}]+\}[^\s]*|\S+", text):
        if tok.startswith("*"):
            hot, tok = True, tok[1:]
        end = "*" in tok
        tok = tok.replace("*", "")
        m = re.match(r"\{([^|]+)\|([^}]+)\}(.*)", tok)
        if m:
            show, ph, tail = m[1] + m[3], m[2], m[3]
        else:
            m = re.match(r"^([\"“(]*)(.*?)([.,!?…;:—\"”)]*)$", tok)
            show, ph, tail = tok, None, m[3]
            tok = m[2]
        out.append(dict(show=show, word=tok, ph=ph, tail=re.sub(r'["”()]', "", tail).replace("...", "…"), hot=hot))
        if end:
            hot = False
    nxt = None
    for w in reversed(out):
        w["ph"] = w["ph"] or (sounds(w["word"], nxt) if w["word"] else "")
        q = w["ph"].lstrip("ˈˌ")
        nxt = bool(q) and q[0] in VOWELS and not w["tail"]
    return out


def speak(text, who="af_heart", speed=1.):
    """Returns (sound at 24 kHz, words with start and end times)."""
    global _s
    if _s is None:
        import onnxruntime as ort
        fetch()
        o = ort.SessionOptions()
        o.log_severity_level = 3
        _s = ort.InferenceSession(str(CACHE / "kokoro-v1.0.onnx"), o, providers=["CPUExecutionProvider"]), np.load(CACHE / "voices-v1.0.bin", allow_pickle=False)
    words = parse(text)
    ph = " ".join(w["ph"] + w["tail"] for w in words)
    ids = [VOCAB[c] for c in ph if c in VOCAB]
    lost = {c for c in ph if c not in VOCAB}
    if lost or len(ids) > 500:
        raise SystemExit(f"cannot say this line: {text!r} {lost}")
    mix = who if isinstance(who, dict) else {who: 1.}
    style = sum(_s[1][k][len(ids)] * v for k, v in mix.items()) / sum(mix.values())
    y = _s[0].run(None, dict(tokens=np.array([[0, *ids, 0]], np.int64), style=style.astype(np.float32), speed=np.array([speed], np.float32)))[0].ravel().astype(float)
    # trim silence at both ends
    e = np.sqrt(np.convolve(y ** 2, np.ones(480) / 480, "same"))
    on = np.nonzero(e > e.max() * .02)[0]
    a, b = max(on[0] - 600, 0), min(on[-1] + 1400, len(y))
    y, e = y[a:b], e[a:b]
    y *= np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / 200)
    # word times: share out by sounds, then snap to the real pauses
    wt = lambda s: sum(1.5 if c in VOWELS else .4 if c in "ˈˌː" else .9 for c in s) + .5
    cuts = [i for i, w in enumerate(words[:-1]) if w["tail"]]
    q, gaps, st = e < e.max() * .035, [], None
    for i, v in enumerate(np.r_[q, False]):
        if v and st is None:
            st = i
        if not v and st is not None:
            if i - st > .07 * RATE and st > .1 * RATE and i < len(y) - .1 * RATE:
                gaps.append((st, i))
            st = None
    want = np.cumsum([wt(w["ph"]) for w in words])
    want = want / want[-1] * len(y)
    used, pos = [], 0
    full = [c for c in cuts if words[c]["tail"][-1] in ".?!…"]
    if full and len(gaps) >= len(full):  # the longest pauses are the ends of sentences
        best = sorted(sorted(gaps, key=lambda g: g[0] - g[1])[:len(full)])
        if all(abs(sum(g) / 2 - want[c]) < 1.1 * RATE for c, g in zip(full, best)):
            used = list(zip(full, best))
            cuts = []
    for c in cuts:                       # otherwise the nearest unused pause, in order
        best = min((g for g in gaps if g[0] >= pos), key=lambda g: abs(sum(g) / 2 - want[c]), default=None)
        if best and abs(sum(best) / 2 - want[c]) < 1.0 * RATE:
            used.append((c, best))
            pos = best[1]
    edges = [(-1, (0, 0))] + used + [(len(words) - 1, (len(y), len(y)))]
    for (c0, g0), (c1, g1) in zip(edges, edges[1:]):
        seg = words[c0 + 1:c1 + 1]
        k = np.r_[0, np.cumsum([wt(w["ph"]) for w in seg])]
        k = g0[1] + k / k[-1] * (g1[0] - g0[1])
        for w, s0, s1 in zip(seg, k, k[1:]):
            w["t0"], w["t1"] = s0 / RATE, s1 / RATE
    # leave a little more air between sentences, the way people tell a story
    add, parts, last = 0, [], 0
    for c, g in used:
        if words[c]["tail"][-1] in ".?!…":
            m, n = sum(g) // 2, int((.42 if "…" in words[c]["tail"] else .20) * RATE)
            parts += [y[last:m], np.zeros(n)]
            last = m
            for w in words[c + 1:]:
                w["t0"] += n / RATE
                w["t1"] += n / RATE
    return np.concatenate(parts + [y[last:]]), words


def chunks(words, most=5):
    """Group words into short captions that change with the voice."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        size = sum(len(q["show"]) + 1 for q in cur)
        if w["tail"][-1:] in tuple(".?!…") and w["tail"] or len(cur) >= most or size > 24 or (w["tail"] and len(cur) >= 3):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [(c[0]["t0"], c[-1]["t1"], c) for c in out]
