"""Comedy music and effects, all made from sine waves and noise. No sound files."""
import wave
import numpy as np
from scipy.signal import resample_poly

RATE = 44100
rng = np.random.default_rng(7)


def ax(sec):
    return np.arange(int(sec * RATE)) / RATE


def band(x, lo, hi):
    m = 1 << int(np.ceil(np.log2(x.shape[-1] + 1)))
    f = np.fft.rfftfreq(m, 1 / RATE)
    g = 1 / np.sqrt(1 + (f / hi) ** 6) / np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(np.fft.rfft(x, m) * g, m)[..., :x.shape[-1]]


def hiss(sec):
    return rng.normal(size=int(sec * RATE))


def sweep(f):
    return np.sin(2 * np.pi * np.cumsum(f) / RATE)


# ---------------------------------------------------------------- instruments
def hz(n):
    return 440 * 2 ** ((n - 69) / 12)


def pluck(n, sec=.5, bright=1.):
    """Veena-like plucked string."""
    t, f = ax(sec), hz(n)
    f = f * (1 + .012 * np.exp(-t * 30))
    p = 2 * np.pi * np.cumsum(f) / RATE
    y = sum(np.sin(p * h) * np.exp(-t * (3.2 + 1.9 * h)) / h ** (1.25 / bright) for h in range(1, 9))
    return y * np.minimum(t / .003, 1) * np.minimum((sec - t) / .02, 1) * .5


def pizz(n, sec=.22):
    t, f = ax(sec), hz(n)
    return (np.sin(2 * np.pi * f * t) + .45 * np.sin(4 * np.pi * f * t) + .2 * np.sin(6 * np.pi * f * t)) * np.exp(-t * 19) * np.minimum(t / .002, 1)


def drum(kind):
    t = ax(.24)
    if kind == "ta":
        return sweep(330 + 60 * np.exp(-t * 50)) * np.exp(-t * 30) * .6 + band(hiss(.24), 1500, 6000) * np.exp(-t * 90) * .5
    if kind == "dhi":
        return sweep(92 + 46 * np.sin(np.clip(t / .16, 0, 1) * np.pi)) * np.exp(-t * 13)
    return band(hiss(.24), 5000, 12000) * np.exp(-t * 60) * .5


# ---------------------------------------------------------------- effects
def boing(k=1.):
    t = ax(.75)
    f = (190 + 190 * np.abs(np.sin(2 * np.pi * (7.5 - 3 * t) * t)) * np.exp(-t * 1.6)) * k
    return (sweep(f) + .4 * sweep(f * 2)) * np.exp(-t * 5) * np.minimum(t / .004, 1)


def whoosh(sec=.34):
    t = ax(sec)
    x = t / sec
    n = hiss(sec)
    return (band(n, 300, 1200) * (1 - x) + band(n, 1200, 5000) * x) * np.sin(np.pi * x ** 1.6) ** 2 * 1.3


def pop():
    t = ax(.12)
    return sweep(300 + 900 * t / .12) * np.exp(-t * 34)


def ding():
    t = ax(1.1)
    return sum(np.sin(2 * np.pi * f * t) * a * np.exp(-t * d) for f, a, d in ((1568, .7, 5), (3136, .3, 8), (4703, .15, 12)))


def scratch():
    t = ax(.55)
    f = 700 + 1500 * np.abs(np.sin(2 * np.pi * 3.2 * t ** .8))
    return band(hiss(.55), 500, 5200) * (.3 + np.abs(np.sin(2 * np.pi * 5.3 * t))) * np.exp(-t * 3.5) + sweep(f) * .28 * np.exp(-t * 6)


def sting():
    """Dun dun DUNN."""
    out = np.zeros(int(1.9 * RATE))
    for at, ns, g, d in ((0, (45, 57, 60), .8, 9), (.22, (45, 57, 60), .8, 9), (.46, (41, 53, 56, 59), 1.2, 2.3)):
        t = ax(1.9 - at)
        s = sum(np.tanh(1.7 * np.sin(2 * np.pi * hz(n) * t + .3 * np.sin(2 * np.pi * 5 * t))) for n in ns) * np.exp(-t * d) * np.minimum(t / .006, 1)
        out[int(at * RATE):][:len(s)] += band(s, 60, 2600) * g * .4
    return out * np.minimum((1.9 - ax(1.9)) / .1, 1)


def badum():
    out = np.zeros(int(1.5 * RATE))
    for at, k in ((0, "d"), (.13, "d"), (.30, "c")):
        t = ax(1.5 - at)
        s = sweep(150 + 90 * np.exp(-t * 40)) * np.exp(-t * 20) + band(hiss(1.5 - at), 900, 5000) * np.exp(-t * 32) * .5 if k == "d" else band(hiss(1.5 - at), 4200, 13000) * np.exp(-t * 4.2) * .75
        out[int(at * RATE):][:len(s)] += s
    return out


def burp():
    t = ax(.85)
    f = np.interp(t, [0, .10, .5, .85], [70, 98, 86, 58]) * (1 + .10 * np.sin(2 * np.pi * 27 * t) + .05 * np.interp(t, np.linspace(0, .85, 40), rng.normal(size=40)))
    p = 2 * np.pi * np.cumsum(f) / RATE
    s = np.tanh(2.2 * sum(np.sin(p * h) / h ** .7 for h in range(1, 14)))
    return (band(s, 260, 720) * 1.3 + band(s, 900, 1500) * .5) * np.minimum(t / .03, 1) * np.minimum((.85 - t) / .12, 1)


def gurgle():
    out = np.zeros(int(1.5 * RATE))
    at = 0.
    while at < 1.25:
        d = rng.uniform(.05, .12)
        t = ax(d)
        f0 = rng.uniform(85, 190)
        out[int(at * RATE):][:len(t)] += sweep(f0 * (1 + 1.4 * t / d)) * np.sin(np.pi * t / d) ** 1.4 * rng.uniform(.5, 1)
        at += d * rng.uniform(.45, .9)
    return band(out, 70, 900) * np.sin(np.pi * ax(1.5) / 1.5) ** .5 * 1.3


def thud():
    t = ax(.45)
    return sweep(52 + 90 * np.exp(-t * 30)) * np.exp(-t * 11) + band(hiss(.45), 200, 1500) * np.exp(-t * 38) * .5


def slam():
    t = ax(.6)
    return thud_pad(.6) + band(hiss(.6), 300, 3500) * np.exp(-t * 26) * .9


def thud_pad(sec):
    y = np.zeros(int(sec * RATE))
    s = thud()
    y[:min(len(s), len(y))] = s[:len(y)]
    return y


def knock():
    y = np.zeros(int(.75 * RATE))
    for a in (0, .17, .34):
        t = ax(.2)
        y[int(a * RATE):][:len(t)] += (sweep(180 + 80 * np.exp(-t * 60)) * np.exp(-t * 34) + band(hiss(.2), 500, 2500) * np.exp(-t * 70) * .6)
    return y


def run(sec=1.):
    y = np.zeros(int((sec + .2) * RATE))
    for i, a in enumerate(np.arange(0, sec, .105)):
        t = ax(.09)
        y[int(a * RATE):][:len(t)] += (sweep(260 + 60 * (i % 2) + 200 * np.exp(-t * 60)) * np.exp(-t * 55) + band(hiss(.09), 900, 5000) * np.exp(-t * 80) * .5) * .8
    return y


def crickets():
    t = ax(1.5)
    return np.sin(2 * np.pi * 4300 * t) * (np.sin(2 * np.pi * 27 * t) > .1) * (np.sin(2 * np.pi * 1.9 * t) > 0) * .22


def wah():
    """Sad trombone."""
    y = np.zeros(int(1.9 * RATE))
    for i, (n, d) in enumerate(((58, .30), (57, .30), (56, .30), (55, .95))):
        t = ax(d)
        f = hz(n) * (1 + (.018 * np.sin(2 * np.pi * 6 * t) * np.clip(t * 4, 0, 1) if i == 3 else 0) - .02 * np.exp(-t * 25))
        p = 2 * np.pi * np.cumsum(f) / RATE
        s = sum(np.sin(p * h) / h ** .8 for h in range(1, 12))
        y[int(i * .31 * RATE):][:len(t)] += band(s, 250, 1700) * np.minimum(t / .03, 1) * np.minimum((d - t) / .05, 1) * .55
    return y


def meow():
    t = ax(.7)
    f = np.interp(t, [0, .15, .4, .7], [520, 830, 760, 430]) * (1 + .012 * np.sin(2 * np.pi * 11 * t))
    p = 2 * np.pi * np.cumsum(f) / RATE
    return sum(np.sin(p * h) * a for h, a in ((1, .6), (2, 1.), (3, .55), (4, .22))) * np.sin(np.pi * (t / .7) ** .7) ** 1.2 * .5


def slap():
    t = ax(.2)
    return band(hiss(.2), 700, 6000) * np.exp(-t * 48) * 1.6 + sweep(210 + 150 * np.exp(-t * 60)) * np.exp(-t * 40) * .5


def phone():
    t = ax(1.2)
    n = np.array([76, 79, 84, 79, 76, 79, 84, 88])[np.minimum((t / .15).astype(int), 7)]
    return sweep(hz(n)) * np.exp(-(t % .15) * 12) * .6


def tada():
    t = ax(1.3)
    y = sum(np.tanh(1.5 * np.sin(2 * np.pi * hz(n) * t)) for n in (60, 64, 67, 72)) * .22
    g = np.where(t < .14, np.exp(-t * 6), 0) + np.where(t > .18, np.exp(-(t - .18) * 2.6), 0)
    return band(y, 200, 4200) * g * 1.4


def flush():
    t = ax(2.2)
    return band(hiss(2.2), 250, 2600) * np.interp(t, [0, .15, 1.2, 2.2], [0, 1, .8, 0]) * (1 + .4 * np.sin(2 * np.pi * (5 + 3 * t) * t)) * .8


def blip():
    t = ax(.10)
    return sweep(np.full(len(t), 880.)) * np.exp(-t * 40)


SFX = dict(boing=boing, whoosh=whoosh, pop=pop, ding=ding, scratch=scratch, sting=sting, badum=badum, burp=burp, gurgle=gurgle, thud=thud, slam=slam, knock=knock, run=run, crickets=crickets, wah=wah,
           meow=meow, slap=slap, phone=phone, tada=tada, flush=flush, blip=blip)
LEVEL = dict(burp=.85, gurgle=.8, sting=.75, ding=.38, crickets=.8, whoosh=.45, boing=.5, meow=.5, phone=.4, flush=.5, tada=.7, wah=.75, pop=.5)

# ---------------------------------------------------------------- music. Mohanam scale: sa ri ga pa da
SCALE = np.array([0, 2, 4, 7, 9])


def deg(i, root=60):
    return root + 12 * (i // 5) + SCALE[i % 5]


def music(kind, sec, seed):
    """A loose loop of the wanted length."""
    r = np.random.default_rng(seed)
    y = np.zeros(int((sec + 1.) * RATE))

    def put(s, at, v):
        i = int(at * RATE)
        s = s[:max(len(y) - i, 0)]
        y[i:i + len(s)] += s * v
    if kind == "none":
        return y[:int(sec * RATE)]
    if kind == "tense":
        t = ax(sec + 1.)[:len(y)]
        y += band(np.tanh(2 * np.sin(2 * np.pi * 55 * t)) + np.tanh(2 * np.sin(2 * np.pi * 58.3 * t)), 50, 700) * (.6 + .4 * np.sin(2 * np.pi * 7 * t)) * .16
        for b in np.arange(0, sec, .5):
            put(drum("dhi"), b, .5)
        return y[:int(sec * RATE)]
    beat = 60 / dict(fun=116, sneaky=100, sweet=84)[kind]
    phrase = [r.integers(4, 11) for _ in range(16)]
    for i in range(1, 16):                                   # small steps sound like a tune, big jumps don't
        phrase[i] = int(np.clip(phrase[i - 1] + r.integers(-2, 3), 3, 11))
    phrase[8:12] = phrase[0:4]
    rests = r.random(16) < (.18 if kind == "fun" else .35)
    for b in range(int(sec / (beat / 2)) + 1):
        at, k = b * beat / 2 + (.02 if b % 2 else 0), b % 16
        if kind == "fun":
            if not rests[k]:
                put(pluck(deg(phrase[k]), .42), at, .30)
            if k % 2 == 0:
                put(pluck([36, 43, 36, 43, 41, 36, 43, 36][k // 2] + 12, .35, .8), at, .42)
            put(drum(["dhi", "ti", "ta", "ti", "dhi", "dhi", "ta", "ti"][k % 8]), at, .30 if k % 2 == 0 else .15)
        elif kind == "sneaky":
            if k % 2 == 0:
                put(pizz([48, 51, 54, 51, 47, 50, 53, 50][k // 2]), at, .50)
            if k in (6, 7, 14):
                put(pizz(72 + int(r.integers(0, 4))), at, .22)
            if k % 4 == 2:
                put(drum("ti"), at, .25)
        else:
            if not rests[k]:
                put(pluck(deg(phrase[k]), .95, .8), at, .28)
            if k % 4 == 0:
                put(pluck(48 if k < 8 else 53, 1.1, .7), at, .34)
    return y[:int(sec * RATE)]


def make(ep, starts, total, out):
    n = int(total * RATE)
    voice, fx, bed = np.zeros(n), np.zeros(n), np.zeros(n)

    def add(bus, s, at, v=1.):
        i = int(at * RATE)
        s = s[max(-i, 0):]
        i = max(i, 0)
        s = s[:max(n - i, 0)]
        bus[i:i + len(s)] += s * v
    kind, runs = "fun", []
    for s, a in zip(ep["shots"], starts):
        for q in s["said"]:
            y = resample_poly(q["y"], 2, 1)
            y = y / (np.sqrt(np.mean(y[np.abs(y) > .02] ** 2)) + 1e-9) * .16
            if q["off"] == "tel":                           # from a phone
                y = np.tanh(band(y, 380, 3200) * 3) * .42
            elif q["off"]:                                  # behind a door
                y = band(y, 150, 900) * 1.7
                y = y + np.r_[np.zeros(1900), y[:-1900]] * .3
            add(voice, y, a + q["at"], q["loud"])
        for t, name, *v in s["sfx"]:
            if name not in SFX:
                raise SystemExit(f"unknown sound {name!r}. Use one of: {', '.join(SFX)}")
            y = SFX[name]()
            add(fx, y / np.abs(y).max() * .42, a + t, LEVEL.get(name, .7) * (v[0] if v else 1.))
        kind = s.get("music", kind)
        if runs and runs[-1][0] == kind and kind != "none":
            runs[-1][2] = a + s["len"]
        else:
            runs.append([kind, a, a + s["len"]])
    for i, (k, a, b) in enumerate(runs):
        b = min(b, total)
        y = music(k, b - a, ep["number"] * 31 + dict(fun=1, sneaky=2, sweet=3, tense=4, none=5)[k])
        m = min(len(y), int(.05 * RATE))
        if m:
            y[-m:] *= np.linspace(1, 0, m)
        add(bed, y, a, .30)
    env = np.sqrt(np.convolve(voice ** 2, np.ones(4096) / 4096, "same"))
    duck = 1 - .62 * np.clip(np.convolve(np.clip(env / .05, 0, 1), np.ones(6000) / 6000, "same"), 0, 1)
    d = int(.021 * RATE)
    wide = np.stack([bed, np.r_[np.zeros(d), bed[:-d]]]) * .5 + np.stack([bed, bed]) * .6
    room = sum(np.r_[np.zeros(int(x * RATE)), voice[:-int(x * RATE)]] * g for x, g in ((.013, .10), (.024, .07), (.041, .045)))
    y = wide * duck + np.stack([fx, fx]) + np.stack([voice + room, voice + np.roll(room, 90)])
    y *= np.minimum(1, (total - np.arange(n) / RATE) / .15)
    y = np.tanh(y * 1.15) / 1.15
    with wave.open(str(out), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(RATE)
        f.writeframes((np.clip(y, -1, 1) * 32000).astype("<i2").T.tobytes())
