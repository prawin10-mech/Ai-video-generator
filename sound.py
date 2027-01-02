"""All sound is made from noise and sine waves. No sound files.

Most sounds are placed automatically from the beats. Extra ones go in a scene's
"sfx" list as (second, name) or (second, name, volume). Names: see NAMES at the bottom.
"""
import wave
import numpy as np
from beats import STEP

RATE = 44100


class Track:
    def __init__(self, seconds, seed=1):
        self.n, self.len = int(seconds * RATE), seconds
        self.t = np.arange(self.n) / RATE
        self.rng = np.random.default_rng(seed)
        self.dry, self.far, self.music = (np.zeros((2, self.n)) for _ in range(3))

    def put(self, bus, s, at, vol=1., pan=0.):
        i = int(at * RATE)
        if i < 0:
            s, i = s[-i:], 0
        n = min(len(s), self.n - i)
        if n > 0:
            a = (np.clip(pan, -1, 1) + 1) * np.pi / 4
            bus[0, i:i + n] += s[:n] * vol * np.cos(a)
            bus[1, i:i + n] += s[:n] * vol * np.sin(a)

    def noise(self, sec):
        return self.rng.normal(size=int(sec * RATE))

    def drift(self, period, lo=0., hi=1., n=None):
        n = n or self.n
        k = self.rng.random(int(n / RATE / period) + 3)
        x = np.arange(n) / RATE / period
        i = x.astype(int)
        s = x - i
        s = s * s * (3 - 2 * s)
        return lo + (hi - lo) * (k[i] * (1 - s) + k[i + 1] * s)


def band(x, lo, hi):
    m = 1 << int(np.ceil(np.log2(x.shape[-1] + 1)))
    f = np.fft.rfftfreq(m, 1 / RATE)
    g = 1 / np.sqrt(1 + (f / hi) ** 6) / np.sqrt(1 + (lo / np.maximum(f, 1e-3)) ** 4)
    return np.fft.irfft(np.fft.rfft(x, m) * g, m)[..., :x.shape[-1]]


def unit(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def ax(sec):
    return np.arange(int(sec * RATE)) / RATE


def step(k, surface="snow", hard=1.):
    r = k.rng
    t = ax(.26)
    f = 58 + 60 * np.exp(-t * 40)
    thump = np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-t * 26) * np.minimum(t / .004, 1)
    if surface == "snow":            # squeaky crunch: many tiny grains
        g = np.zeros(len(t))
        for _ in range(26):
            i, m = r.integers(0, int(.17 * RATE)), r.integers(120, 600)
            m = min(m, len(t) - i)
            g[i:i + m] += r.normal(size=m) * np.exp(-np.linspace(0, 5, m)) * r.uniform(.3, 1)
        c = band(g, 900, 5200) * 1.1 + band(k.noise(.26), 300, 1300) * np.exp(-t * 17) * .55
    else:
        c = band(k.noise(.26), 1600, 6000) * np.exp(-t * 30) * .5 + band(k.noise(.26), 220, 1100) * np.exp(-t * 40) * .6
    return (thump * .8 + c) * hard * r.uniform(.8, 1.1)


def strike(k):
    t = ax(.40)
    x = t / .16
    scrape = band(k.noise(.40), 2600, 9500) * np.where(x < 1, x ** .6, np.exp(-(x - 1) * 5)) * (1 + .5 * np.sin(2 * np.pi * 210 * t))
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((3150, .3), (4720, .2), (6890, .12))) * np.exp(-np.clip(t - .10, 0, 9) * 22) * (t > .10)
    return scrape * 1.1 + ring * .6


def ignite(k):
    t = ax(1.4)
    return unit(band(k.noise(1.4), 90, 1400)) * np.clip(t / .25, 0, 1) ** 2 * np.exp(-np.clip(t - .3, 0, 9) * 3.2)


def howl(k, base=390., sec=3.4):
    t = ax(sec)
    x = t / sec
    f = base * np.interp(x, [0, .13, .30, .65, .85, 1], [.62, 1.0, 1.26, 1.22, 1.05, .70]) * (1 + .010 * np.sin(2 * np.pi * 5.2 * t) * np.clip(x * 3, 0, 1))
    p = 2 * np.pi * np.cumsum(f) / RATE
    s = sum(a * np.sin(p * h) for h, a in ((1, 1.), (2, .38), (3, .16), (4, .07)))
    return (s + band(k.noise(sec), 500, 1500) * .10) * np.sin(np.pi * x ** .75) ** 1.2


def growl(k, sec=2.2):
    t = ax(sec)
    f = 62 + 9 * np.sin(2 * np.pi * .7 * t)
    p = 2 * np.pi * np.cumsum(f) / RATE
    s = np.tanh(sum(np.sin(p * h + 1.5 * np.sin(2 * np.pi * 23 * t)) / h ** .6 for h in range(1, 9)) * .8)
    return band(s + k.noise(sec) * .25, 70, 900) * np.sin(np.pi * t / sec) ** .7


def twig(k):
    t = ax(.16)
    s = np.zeros(len(t))
    for at, a in ((0, 1), (.022, .5), (.051, .35)):
        i = int(at * RATE)
        s[i:] += k.rng.normal(size=len(t) - i) * np.exp(-t[:len(t) - i] * 260) * a
    return band(s, 700, 6500) * 2.2


def heart(k):
    t = ax(.62)
    b = lambda d, a: a * np.sin(2 * np.pi * np.cumsum(46 + 30 * np.exp(-np.clip(t - d, 0, 9) * 30)) / RATE) * np.exp(-np.clip(t - d, 0, 9) * 17) * (t >= d)
    return b(0, 1.) + b(.17, .7)


def breath(k, sec=1.1, out=True):
    t = ax(sec)
    return unit(band(k.noise(sec), 420 if out else 900, 1700 if out else 3600)) * np.sin(np.pi * (t / sec) ** (.6 if out else 1.2)) ** 1.6


def inhale(rng, sec=.42, hard=1.):
    """A quick breath in through the mouth, just before a line."""
    n = int(sec * RATE)
    x = np.linspace(0, 1, n)
    y = rng.normal(size=n)
    y = band(y, 500, 1500) * .9 + band(y, 1700, 2700) * .8 + band(y, 3300, 6800) * .45 * x
    return y / np.abs(y).max() * np.sin(np.pi * x ** 1.5) ** 1.3 * hard * (1 + .12 * np.sin(2 * np.pi * 7 * x * sec))


def shot(k, sec=3.2):
    """One rifle shot far off, and its echo from the hills."""
    t, out = ax(sec), np.zeros(int(sec * RATE))
    for at, a, hi, d in ((0, 1., 5000, 38), (.018, .8, 900, 14), (.42, .30, 1100, 9), (.95, .17, 700, 6), (1.6, .09, 500, 4)):
        q = np.clip(t - at, 0, 9)
        out += unit(band(k.noise(sec), 70, hi)) * np.exp(-q * d) * np.minimum(q / .002, 1) * a
    return out


def static(k, sec=1.6):
    t = ax(sec)
    return band(k.noise(sec), 700, 3200) * (.35 + .65 * (k.drift(.06, 0, 1, len(t)) > .45)) * np.clip(t / .03, 0, 1) * np.clip((sec - t) / .05, 0, 1)


def owl(k):
    out = []
    for f, s, g in ((410, .22, .16), (400, .20, .34), (430, .55, .1)):
        t = ax(s)
        out += [np.sin(2 * np.pi * f * (1 - .06 * t / s) * t) * np.sin(np.pi * t / s) ** .8, np.zeros(int(g * RATE))]
    return np.concatenate(out)


def boom(k):
    t = ax(2.6)
    return np.sin(2 * np.pi * np.cumsum(34 + 50 * np.exp(-t * 7)) / RATE) * np.exp(-t * 1.9) + band(k.noise(2.6), 40, 200) * np.exp(-t * 3.5) * .4


def riser(k, sec=2.2):
    t = ax(sec)
    return unit(band(k.noise(sec), 500, 4200)) * (t / sec) ** 3 * .6 + np.sin(2 * np.pi * np.cumsum(90 + 240 * (t / sec) ** 2) / RATE) * (t / sec) ** 2.4 * .4


def splash(k):
    t = ax(.7)
    return band(k.noise(.7), 500, 5000) * np.exp(-t * 7) * (1 + .5 * k.drift(.03, -1, 1, len(t)))


def engine(k, sec=7.):
    """A motor a long way off, coming closer."""
    t = ax(sec)
    p = 2 * np.pi * np.cumsum(66 + 7 * t / sec + 2.5 * np.sin(t * 1.9) + 1.2 * np.sin(t * 5.3)) / RATE
    s = np.tanh(sum(np.sin(p * h + h * h) / h ** .7 for h in range(1, 12)) * .7) * (1 + .3 * np.sin(p / 2))
    return unit(band(s + k.noise(sec) * .2, 90, 800)) * (t / sec) ** 1.3 * np.clip((sec - t) / .8, 0, 1)


def motor(k, sec=6.):
    """The same motor close by, running and then switched off."""
    t = ax(sec)
    off = np.clip((sec - t) / 1.1, 0, 1)
    p = 2 * np.pi * np.cumsum((58 + 5 * np.sin(t * 2.3) + 2 * np.sin(t * 7.1)) * (.35 + .65 * off)) / RATE
    s = np.tanh(sum(np.sin(p * h + h * h) / h ** .7 for h in range(1, 14)) * .8) * (1 + .4 * np.sin(p / 2))
    return unit(band(s + k.noise(sec) * .25, 70, 1300)) * off ** .6


def leaves(k, sec=7.):
    """The motor driving away."""
    return engine(k, sec)[::-1]


def bubbles(k, sec=9.):
    """Water boiling hard in a small cup."""
    y = np.zeros(len(ax(sec)))
    for at in np.cumsum(k.rng.exponential(.028, int(sec / .028))):
        q = ax(k.rng.uniform(.02, .05))
        i, f = int(at * RATE), k.rng.uniform(260, 900)
        if i + len(q) < len(y):
            y[i:i + len(q)] += np.sin(2 * np.pi * f * (q + 9 * q * q)) * np.sin(np.pi * q / q[-1]) * k.rng.uniform(.1, 1)
    return y * np.clip(ax(sec) / .5, 0, 1) * np.clip((sec - ax(sec)) / .5, 0, 1)


NAMES = dict(shot=(shot, .80, "far"), motor=(motor, .26, "far"), leaves=(leaves, .26, "far"), bubbles=(bubbles, .055, "dry"), engine=(engine, .30, "far"), howl=(howl, .22, "far"), growl=(growl, .42, "dry"), twig=(twig, .55, "dry"), heart=(heart, .46, "dry"), breath=(breath, .10, "dry"), static=(static, .085, "dry"),
             owl=(owl, .16, "far"), boom=(boom, .85, "dry"), riser=(riser, .28, "dry"), splash=(splash, .40, "dry"), strike=(strike, .34, "dry"), ignite=(ignite, .30, "dry"))


def room(bus, sec, bright, rng):
    n = int(sec * RATE * 1.5)
    t = np.arange(n) / RATE
    m = 1 << int(np.ceil(np.log2(bus.shape[1] + n)))
    out = []
    for ch in bus:
        ir = band(rng.normal(size=n), 150, bright) * np.exp(-t * 6.9 / sec)
        out.append(np.fft.irfft(np.fft.rfft(ch, m) * np.fft.rfft(ir / np.sqrt(np.sum(ir ** 2)), m), m)[:bus.shape[1]])
    return np.array(out)


CHORDS = dict(lonely=[(38, 50, 57, 65), (34, 50, 58, 62), (41, 48, 57, 64), (36, 48, 55, 64)], tense=[(38, 50, 51, 57), (37, 49, 56, 57), (38, 50, 56, 62), (36, 48, 54, 55)],
              hope=[(38, 50, 57, 66), (43, 50, 59, 62), (47, 54, 57, 62), (45, 52, 57, 64)])


def smooth_curve(k, spans, sec=.5):
    """Volume over time from (start, end, value) spans, with soft joins."""
    v = np.zeros(k.n)
    for a, b, x in spans:
        v[int(a * RATE):int(b * RATE)] = x
    w = np.hanning(int(sec * RATE))
    m = 1 << int(np.ceil(np.log2(k.n + len(w))))
    return np.fft.irfft(np.fft.rfft(v, m) * np.fft.rfft(w / w.sum(), m), m)[len(w) // 2:][:k.n].clip(0)


def radio(y):
    """Make a voice sound like it comes through a small, broken radio."""
    r = np.random.default_rng(4)
    y = band(y / (np.abs(y).max() + 1e-9), 420, 2600)
    y = np.tanh(y / np.abs(y).max() * 3.2) * .55
    drop = np.interp(np.arange(len(y)), np.linspace(0, len(y), 60), r.choice([1, 1, 1, .55, .15], 60))
    return y * drop + band(r.normal(size=len(y)), 700, 3000) * .045


def make(ep, starts, total, path, lines=()):
    """lines: (film second, sound at 24 kHz, 'near', 'close' (a man beside her), 'away' or 'radio')"""
    k = Track(total, ep["day"])
    scenes = ep["scenes"]
    snow = ep["world"].get("snow", 0) > .3
    spans, fire, moods = [], [], []
    for s, a in zip(scenes, starts):
        L, b, w = s["len"], s["beat"], s.get("weather")
        spans.append((a, a + L, {"blizzard": 1.9, "snow": .55, "rain": .5}.get(w, .42) * (.6 if b == "shelter" else .30 if b == "den" else 1)))
        moods.append((a, a + L, s.get("mood", "tense" if b == "watch" else "hope" if b in ("campfire", "shelter") else "lonely")))
        if b in ("campfire", "shelter", "boil") or (b == "watch" and s.get("fire", True)) or (b == "sky" and s.get("fire")):
            fire.append((a, a + L, .8 if b == "campfire" else .30 if b == "boil" else .45))
        if b == "walk":
            m = s.get("mode", "walk")
            n, t = 0, 0.
            while t < L - .05:
                k.put(k.dry, step(k, "snow" if snow else "leaves", {"walk": .30, "run": .46, "creep": .17}[m]), a + t, 1., .25 * (-1) ** n)
                n += 1
                t = n * STEP[m]
            for i in range(int(L / (1.3 if m == "run" else 2.6))):
                k.put(k.dry, breath(k, .55 if m == "run" else 1.), a + .4 + i * (1.3 if m == "run" else 2.6), .10 if m == "run" else .05)
        if b == "dig":
            e = s.get("every", 1.15)
            for i in range(int(L / e)):                      # scoop and throw
                k.put(k.dry, step(k), a + (i + .30) * e, .40, .1)
                k.put(k.dry, step(k), a + (i + .66) * e, .16, .4)
        if b == "log":
            for i in range(int(L / 1.35)):                   # hands, then the body slides
                k.put(k.dry, step(k), a + (i + .30) * 1.35, .14, .15)
                k.put(k.dry, step(k), a + (i + .62) * 1.35, .34, -.05)
        if b == "den" and s.get("poke"):
            for q, v in ((-1.0, .30), (0., .75), (.28, .30)):
                k.put(k.dry, step(k), a + s["poke"] + q, v, .05)
        if b == "strike":
            hits = s.get("hits", (1.0, 2.2, 3.5))
            for h in hits:
                k.put(k.dry, strike(k), a + h - .14, .34, .1)
            if s.get("catches", True):
                k.put(k.dry, ignite(k), a + hits[-1] + .15, .34)
                fire.append((a + hits[-1] + .5, a + L, .5))
        if b == "wake":
            k.put(k.dry, boom(k), a + .05, .8)
            k.put(k.dry, breath(k, 1.3, False), a + .3, .10)
            k.put(k.dry, breath(k, 1.3), a + 2.1, .09)
        if b == "watch":
            t = .4
            while t < L - .3:
                k.put(k.dry, heart(k), a + t, .34 + .2 * t / L)
                t += .95 - .30 * t / L
        for c in s.get("sfx", []):
            fn, vol, bus = NAMES[c[1]]
            k.put(getattr(k, bus), fn(k), a + c[0], vol * (c[2] if len(c) > 2 else 1), k.rng.uniform(-.5, .5) if bus == "far" else 0)
        if w == "rain":
            m = smooth_curve(k, [(a, a + L, 1.)], .4)
            for ch in range(2):
                k.dry[ch] += band(k.noise(total)[:k.n], 900, 7500) * m * .055
        if b == "stream" or s.get("water"):
            m = smooth_curve(k, [(a, a + L, 1. if b == "stream" else s["water"])], .4)
            for ch in range(2):
                k.dry[ch] += (unit(band(k.noise(total)[:k.n], 350, 2600)) * k.drift(.09, .4, 1) + unit(band(k.noise(total)[:k.n], 120, 500)) * .5) * m * .035
    # wind
    lvl = smooth_curve(k, spans)
    body, air = k.drift(2.6, .22, 1) ** 1.5, k.drift(1.7) ** 2
    for ch in range(2):
        k.dry[ch] += (unit(band(k.noise(total)[:k.n], 80, 420)) * body * .062 + unit(band(k.noise(total)[:k.n], 460, 1500)) * air * .038) * lvl
    # fire: low rumble plus random pops
    f = smooth_curve(k, fire, .4)
    if f.max() > 0:
        for ch in range(2):
            k.dry[ch] += unit(band(k.noise(total)[:k.n], 60, 480)) * k.drift(.12, .5, 1) * f * .040
        t = 0.
        while t < total - .1:
            v = f[min(int(t * RATE), k.n - 1)]
            if v > .02:
                q = ax(k.rng.uniform(.006, .03))
                k.put(k.dry, band(np.r_[k.rng.normal(size=len(q)) * np.exp(-q * 300), np.zeros(200)], 700, 8000), t, v * k.rng.uniform(.10, .9) ** 2 * .9, k.rng.uniform(-.5, .5))
            t += k.rng.exponential(.055)
    # music: slow chords under everything
    t = 0.
    i = 0
    while t < total:
        m = next((m for a, b, m in moods if a <= t < b), moods[-1][2])
        env = np.clip((k.t - t + .9) / 1.8, 0, 1) * np.clip((t + 5. - k.t) / 1.8, 0, 1)
        on = env > 0
        tt = k.t[on]
        for j, note in enumerate(CHORDS[m][i % 4]):
            for ch in range(2):
                for cents in (-6, 5):
                    p = 2 * np.pi * 440 * 2 ** ((note - 69 + (cents + 2 * ch) / 100) / 12) * tt + k.rng.uniform(0, 6.28)
                    k.music[ch, on] += (np.sin(p) + .40 * np.sin(2 * p) + .18 * np.sin(3 * p) + .07 * np.sin(4 * p)) * np.sin(env[on] * np.pi / 2) * (1 - .12 * j) * (1 + .18 * np.sin(2 * np.pi * .21 * tt + j))
        t += 4.1
        i += 1
    music = k.music + room(k.music, 2.6, 1400, k.rng) * .5
    fx = k.dry + room(k.dry, .7, 3200, k.rng) * .10 + k.far * .55 + room(k.far, 2.8, 3500, k.rng) * .75
    music *= .040 / np.sqrt(np.mean(music ** 2))
    # the voice sits in front; everything else steps back while someone speaks
    v, busy = np.zeros((2, k.n)), []
    for at, y, how in lines:
        n = int(len(y) / 24000 * RATE)
        y = np.interp(np.arange(n) * 24000 / RATE, np.arange(len(y)), y)
        if how == "radio":
            y = radio(y)
        elif how == "away":                                                  # a stranger, some way off between the trees
            y = band(y, 200, 3600)
            y = y + room(np.stack([y, y]), 1.1, 2600, k.rng)[0] * .55
        else:
            y = band(y, 85, 11000) + band(y, 110, 260) * .22                 # close to the microphone
            e = np.sqrt(np.convolve(y ** 2, np.ones(1200) / 1200, "same")) + 1e-5
            y = y * (e / np.percentile(e, 90)).clip(.05) ** -.32               # even out loud and quiet words
        y = y / np.sqrt(np.mean(y[np.abs(y) > np.abs(y).max() * .05] ** 2)) * (.105 if how == "away" else .16)
        if how not in ("radio", "away", "close"):                       # she is freezing: a faint shiver, and air before each line
            tt = np.arange(len(y)) / RATE
            y = y * (1 + .035 * np.sin(2 * np.pi * 8.3 * tt + np.sin(tt * 3) * 2))
            b = inhale(k.rng, .30 + .22 * k.rng.random(), .030)
            k.put(v, b, at - len(b) / RATE - .03, 1.414)
            if len(y) > 2.2 * RATE:
                k.put(v, inhale(k.rng, .55, .013)[::-1], at + len(y) / RATE + .05, 1.414)
        k.put(v, y, at, 1.414)
        busy.append((at - .12, at + n / RATE + .12, 1.))
    if busy:
        fx = fx * .62 / max(np.percentile(np.abs(fx), 99.5), .2)
        duck = 1 - .58 * smooth_curve(k, [(max(a, 0), b, x) for a, b, x in busy], .35).clip(0, 1)
        air = np.stack([band(k.noise(total)[:k.n], 200, 5000)] * 2) * .0012
        mix = (fx + music * 1.15) * duck + v + room(v, .35, 3800, k.rng) * .035 + air
    else:
        mix = fx + music
    x = lambda a: np.sin(np.clip(a, 0, 1) * np.pi / 2) ** 2
    mix *= x(k.t / .25) * x((total - k.t) / .9)
    mix *= .95 / np.percentile(np.abs(mix), 99.9)
    mix = np.where(np.abs(mix) > .6, np.sign(mix) * (.6 + .29 * np.tanh((np.abs(mix) - .6) / .29)), mix)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((mix.T * 32767).astype("<i2").tobytes())
