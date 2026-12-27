"""Telugu speech with AI4Bharat Indic-TTS (IIT Madras, MIT licence), run with numpy only.

The model is downloaded once from its official GitHub release and kept in ~/.cache/bonda.
Write lines in Telugu script. English words must be written in Telugu letters too.
"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from scipy.signal import butter, resample, sosfilt
import pth

CACHE = Path.home() / ".cache" / "bonda"
URL = "https://github.com/AI4Bharat/Indic-TTS/releases/download/v1-checkpoints-release/te.zip"
SHA = "c568b55c5e3317c18fc942f46703ff0664beef75c23fcfa059a8396574b0cf23"
RATE = 22050
PUNCT = "!¡'(),-.:;¿? "
CHARS = " !',.:;?oంఃఅఆఇఈఉఊఋఎఏఐఒఓఔకఖగఘఙచఛజఝఞటఠడఢణతథదధనపఫబభమయరఱలళవశషసహాిీుూృెేైొోౌ్”\ufeff"
VOCAB = ["<PAD>"] + list(PUNCT) + list(CHARS) + ["<BLNK>"]
ID = {c: i for i, c in enumerate(VOCAB)}
# who: (0 woman / 1 man, speed, how much higher the voice is made, how lively the melody is)
CAST = dict(amma=(0, 1.02, 1.04, 1.7), bujji=(1, 1.05, 1.42, 1.6), nanna=(1, 1.06, 1.0, 1.5), bonda=(1, .90, .84, 1.5), ammamma=(0, .86, .88, 1.6), uncle=(1, .98, .90, 1.4))
M = None


def model():
    global M
    if M:
        return M
    f = CACHE / "telugu.npz"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        z = CACHE / "te.zip"
        if not z.exists():
            print("downloading the Telugu voice, 1.5 GB, once", flush=True)
            h = hashlib.sha256()
            with urllib.request.urlopen(URL, timeout=300) as r, open(z.with_suffix(".part"), "wb") as o:
                while b := r.read(1 << 20):
                    o.write(b)
                    h.update(b)
            if h.hexdigest() != SHA:
                raise SystemExit("the Telugu voice did not download correctly")
            z.with_suffix(".part").rename(z)
        zipfile.ZipFile(z).extractall(CACHE / "raw")
        F = {"f." + k: v for k, v in pth.arrays(CACHE / "raw/te/fastpitch/best_model.pth").items() if not k.startswith("aligner")}
        H = pth.arrays(CACHE / "raw/te/hifigan/best_model.pth", "model_g.")
        for k, v in H.items():
            if k.endswith("weight_v"):
                F["h." + k[:-9] + ".w"] = H[k[:-1] + "g"] * v / np.sqrt((v ** 2).sum((1, 2), keepdims=True))
            elif k.endswith("bias"):
                F["h." + k[:-5] + ".b"] = v
        np.savez(f, **{k: np.asarray(v, np.float16 if v.size > 5000 and "pe" not in k else np.float32) for k, v in F.items()})
    M = {k: v.astype(np.float32) for k, v in np.load(f).items()}
    return M


def conv(x, w, b, d=1):
    k = w.shape[2]
    p, T = (k - 1) * d // 2, x.shape[1]
    X, o = np.pad(x, ((0, 0), (p, p))), np.zeros((w.shape[0], T), np.float32)
    for i in range(k):
        o += w[:, :, i] @ X[:, i * d:i * d + T]
    return o + b[:, None]


def widen(x, w, b, u):
    k, T = w.shape[2], x.shape[1]
    o = np.zeros((w.shape[1], (T - 1) * u + k), np.float32)
    for i in range(k):
        o[:, i:i + T * u:u][:, :T] += w[:, :, i].T @ x
    p = (k - u) // 2
    return o[:, p:p + T * u] + b[:, None]


def norm(x, g, b, e=1e-5):
    m = x.mean(0, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(0, keepdims=True) + e) * g.reshape(-1, 1) + b.reshape(-1, 1)


def layers(x, pre):
    for i in range(6):
        g = lambda n: M[f"f.{pre}.fft_layers.{i}.{n}"]
        q, k, v = np.split(g("self_attn.in_proj_weight") @ x + g("self_attn.in_proj_bias")[:, None], 3)
        a = q.T @ k / np.sqrt(512)
        a = np.exp(a - a.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        x = norm(x + 2 * (g("self_attn.out_proj.weight") @ (v @ a.T) + g("self_attn.out_proj.bias")[:, None]), g("norm1.weight"), g("norm1.bias"))
        y = conv(np.maximum(conv(x, g("conv1.weight"), g("conv1.bias")), 0), g("conv2.weight"), g("conv2.bias"))
        x = norm(x + y, g("norm2.weight"), g("norm2.bias"))
    return x


def guess(x, n):
    for i in "12":
        x = norm(np.maximum(conv(x, M[f"f.{n}.conv_{i}.weight"], M[f"f.{n}.conv_{i}.bias"]), 0), M[f"f.{n}.norm_{i}.gamma"], M[f"f.{n}.norm_{i}.beta"], 1e-4)
    return conv(x, M[f"f.{n}.proj.weight"], M[f"f.{n}.proj.bias"])[0]


OPEN = {**dict.fromkeys("అఆా", (1., .95)), **dict.fromkeys("ఇఈిీ", (.34, 1.2)), **dict.fromkeys("ఉఊుూ", (.32, .55)), **dict.fromkeys("ఎఏఐెేై", (.55, 1.12)), **dict.fromkeys("ఒఓఔొోౌ", (.68, .66))}
SHUT = "మపబభఫ"


def natural(y, seed=1):
    """Take the buzz out: breath noise in the high end, and the small wobble every real voice has."""
    r, n = np.random.default_rng(seed), len(y)
    t, a, b = np.arange(n), np.arange(0, n, 400), np.arange(0, n, 300)
    y = np.interp(np.interp(t, a, a + np.cumsum(r.normal(0, 1.1, len(a)))), t, y)
    f = butter(4, 3800, "high", fs=RATE, output="sos")
    hi = sosfilt(f, y)
    y = y - hi * .55 + sosfilt(f, r.normal(size=n)) * np.convolve(np.abs(hi), np.ones(60) / 60, "same") * .55
    return y * (1 + .05 * np.interp(t, b, r.normal(size=len(b))))


def speak(text, who, speed=1.):
    """Returns (sound, words with times, mouth shapes over time)."""
    model()
    text = text.replace("…", "...").replace("‌", "").replace("’", "'")
    bad = {c for c in text if c not in ID and c != "*"}
    if bad:
        raise SystemExit(f"write this line in Telugu letters only, remove {bad}: {text}")
    plain = text.replace("*", "")
    sp, base, high, lively = CAST[who]
    ids = [ID[c] for c in plain]
    x = layers(M["f.emb.weight"][ids].T, "encoder.encoder") + M["f.emb_g.weight"][sp][:, None]
    d = np.round(np.maximum((np.exp(guess(x, "duration_predictor")) - 1) / (speed * base / high), 1)).astype(int)
    first = next(i for i, c in enumerate(plain) if c not in PUNCT)
    d[first] = min(d[first], 12)                              # the model sometimes waits too long before it starts
    d = np.where([c in PUNCT for c in plain], np.minimum(d, 26), d)
    x = x + conv((guess(x, "pitch_predictor") * lively)[None], M["f.pitch_emb.weight"], M["f.pitch_emb.bias"])
    y = np.repeat(x, d, 1)
    y = y * np.sqrt(512) + M["f.pos_encoder.pe"][0, :, :y.shape[1]]
    o = conv(layers(y, "decoder.decoder.transformer_block"), M["f.decoder.decoder.postnet.weight"], M["f.decoder.decoder.postnet.bias"])
    lr = lambda q, s=.1: np.where(q > 0, q, q * s)
    o = conv(o, M["h.conv_pre.w"], M["h.conv_pre.b"])
    for i, u in enumerate((8, 8, 2, 2)):
        o, z = widen(lr(o), M[f"h.ups.{i}.w"], M[f"h.ups.{i}.b"], u), 0
        for j in range(3):
            r = o
            for k, dl in enumerate((1, 3, 5)):
                n = f"h.resblocks.{i * 3 + j}.convs"
                r = r + conv(lr(conv(lr(r), M[f"{n}1.{k}.w"], M[f"{n}1.{k}.b"], dl)), M[f"{n}2.{k}.w"], M[f"{n}2.{k}.b"])
            z = z + r
        o = z / 3
    y = np.tanh(conv(lr(o, .01), M["h.conv_post.w"], M["h.conv_post.b"]))[0].astype(float)
    y = natural(resample(y, int(len(y) / high)))
    # times of every letter
    e = np.r_[0, np.cumsum(d)] * 256 / RATE / high
    env = np.convolve(np.abs(y), np.ones(500) / 500, "same")
    on = np.nonzero(env > env.max() * .05)[0]
    a, b = max(on[0] - 500, 0), min(on[-1] + 1800, len(y))
    y = y[a:b] * np.minimum(1, np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 250)
    e = np.clip(e - a / RATE, 0, len(y) / RATE)
    words, i, hot = [], 0, False
    for w in text.split(" "):
        n = len(w.replace("*", ""))
        hot = hot or w.startswith("*")
        if n:
            words.append(dict(show=w.replace("*", ""), t0=float(e[i]), t1=float(e[i + n]), hot=hot))
        if w.rstrip(".,!?").endswith("*") and not (w == "*") and (len(w) > 1 and "*" in w[1:]):
            hot = False
        i += n + 1
    mouth = []
    for j, c in enumerate(plain):
        nxt = plain[j + 1] if j + 1 < len(plain) else " "
        if c in OPEN:
            s = OPEN[c]
        elif c in PUNCT:
            s = (0., 1.) if d[j] > 5 else (.15, 1.)
        elif c in SHUT:
            s = (0., .9)
        elif "క" <= c <= "హ":
            s = (.6, .95) if nxt not in OPEN and nxt != "్" else (.28, 1.)
        else:
            s = (.18, 1.)
        mouth.append((float(e[j]), float(e[j + 1]), *s))
    return y, words, mouth
