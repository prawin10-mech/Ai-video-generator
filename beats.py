"""The action library. An episode is a list of these beats.

Every beat is a function (stage info, t, length, options) that returns
  cam   where the eyes are
  held  meshes in camera space (hands, tools)
  world extra meshes in the world (wolves, thrown things)
  parts particles
  look  light and lens changes
  post  eyelids, red edges, fades
"""
import numpy as np
import engine as E
import geo as G
from geo import CAMP

LIGHTS = dict(day=E.day, dusk=E.dusk, night=E.night, storm=E.storm)
STEP = dict(walk=.56, run=.31, creep=.80)          # seconds per footstep


def ease(t, a, b):
    s = np.clip((t - a) / (b - a + 1e-9), 0, 1)
    return float(s * s * (3 - 2 * s))


def bump(t, a, b):
    """0 to 1 and back to 0 between a and b."""
    s = np.clip((t - a) / (b - a), 0, 1)
    return float(np.sin(np.pi * s) ** 2)


def sway(t, amt=1., k=0):
    """Breathing and small head movement: (yaw, pitch, roll, up)."""
    f = lambda a, b: np.sin(t * a + b + k) * .5 + np.sin(t * a * 1.9 + b * 2 + k) * .3 + np.sin(t * a * 4.7 + b * 3 + k) * .13 + np.sin(t * a * 9.1 + b * 5) * .05
    return np.array([f(.9, 0) * .9, f(1.7, 1) * .7, f(.7, 2) * .7, f(1.7, 1.5) * .008]) * amt


def firelight(t, size=1., heat=1.):
    fl = 1 + .13 * np.sin(t * 11.3) + .09 * np.sin(t * 17.9 + 1) + .08 * np.sin(t * 29.1 + 2)
    p = CAMP + [0, .50, 0]
    j = np.array([np.sin(t * 13), np.sin(t * 9 + 1), np.sin(t * 15 + 2)]) * .02
    return dict(lpos=p + j, lfix=p, lcol=np.array([1., .45, .15]) * 1.05 * fl * size * heat, lrad=18., fire=CAMP + [0, .04, 0], firesize=.70 * size ** .5, melt=1.0)


# ---------------------------------------------------------------- weather
def snowfall(pos, t, n=1500, wind=.35, speed=.9, seed=5, bright=.8):
    rng = np.random.default_rng(seed)
    box = np.array([12., 8, 12])
    p = rng.random((n, 3)) * box
    ph = rng.uniform(0, 6.28, n)
    v = np.stack([wind * (1 + .3 * np.sin(ph)), -speed * rng.uniform(.7, 1.3, n), wind * .4 * np.cos(ph)], 1)
    p = p + v * t + np.stack([np.sin(t * 1.4 + ph), 0 * ph, np.cos(t * 1.1 + ph)], 1) * .10
    p = (p - pos + box / 2) % box - box / 2 + pos
    r = rng.uniform(.004, .010, n)
    tail = p - v * .010
    return np.column_stack([p, tail, r, np.full((n, 3), bright) * [.92, .96, 1.], np.full(n, .85), np.ones(n)])


def rainfall(pos, t, n=1600, bright=.5):
    rng = np.random.default_rng(9)
    box = np.array([9., 8, 9])
    v = np.array([.6, -9.5, .3])
    p = (rng.random((n, 3)) * box + v * t * rng.uniform(.9, 1.1, (n, 1)) - pos + box / 2) % box - box / 2 + pos
    return np.column_stack([p, p + v * .028, np.full(n, .0016), np.full((n, 3), bright) * [.85, .93, 1.], np.full(n, .35), np.zeros(n)])


def embers(t, n=70, size=1.):
    rng = np.random.default_rng(3)
    life = rng.uniform(1.2, 2.8, n)
    u = ((t + rng.uniform(0, 9, n)) % life) / life
    a = rng.uniform(0, 6.28, n)
    p = CAMP + np.stack([np.cos(a) * .10 + .30 * u * np.sin(t * 1.3 + a) + .15 * u, .25 + u * 2.1 * size, np.sin(a) * .10 + .28 * u * np.cos(t * 1.7 + a * 2)], 1)
    k = (1 - u) ** 1.2 * 3
    return np.column_stack([p, p - [0, .012, 0], rng.uniform(.0014, .0035, n), k * .8, k * .30, k * .05, np.full(n, 1.5), np.zeros(n)])


def smoke(pos, t, n=46, dark=.5, rise=1.5, spread=.55, light=(.5, .48, .5), thick=1., drift=1.4):
    rng = np.random.default_rng(8)
    u = ((t * .16 + rng.random(n)) % 1)
    p = np.asarray(pos) + np.stack([u * drift + (rng.random(n) - .5) * spread * (.4 + u), u * 5 * rise, (rng.random(n) - .5) * spread * (.4 + u)], 1)
    r = .16 + u * .75
    al = np.sin(np.pi * np.clip(u * 1.05, 0, 1)) ** .8 * .16 * thick
    return np.column_stack([p, p, r, np.tile(np.array(light) * dark, (n, 1)), al, np.zeros(n)])


def sparks(origin, t0, t, n=46, seed=0, power=1.):
    dt = t - t0
    if dt < 0 or dt > .55:
        return None
    rng = np.random.default_rng(seed)
    v = np.stack([rng.normal(0, .55, n), rng.normal(.10, .5, n), rng.normal(.35, .5, n)], 1) * power
    f = lambda s: np.asarray(origin) + v * s + np.array([0, -2.6, 0]) * s * s
    life = rng.uniform(.15, .55, n)
    k = np.clip(1 - dt / life, 0, 1) * 6
    return np.column_stack([f(dt), f(max(dt - .018, 0)), np.full(n, .0013), k * 1.5, k * .85, k * .35, np.full(n, 2.), np.zeros(n)])[k > 0]


def breath(st, t, cold=1.):
    """White breath in front of the face."""
    out, rng = [], np.random.default_rng(int(t / 3.3) + 40)
    u = (t % 3.3) / 1.5
    if u > 1 or cold <= 0:
        return None
    n = 22
    a = rng.normal(0, 1, (n, 3))
    q = np.stack([a[:, 0] * (.012 + .05 * u), -.105 + .05 * u + a[:, 1] * (.010 + .035 * u), .26 + .34 * u ** .6 + a[:, 2] * .04], 1)
    p = q @ G.rot(*st["ypr"]).T + st["pos"]
    c = np.asarray(st["ambup"], float) * 1.3 + np.asarray(st["suncol"], float) * .10 + np.asarray(st.get("lcol", [0, 0, 0]), float) * .12
    al = .026 * np.sin(np.pi * min(u, 1)) ** .7 * cold
    return np.column_stack([p, p, .030 + .10 * u * rng.uniform(.6, 1.3, n), np.tile(c, (n, 1)), np.full(n, al), np.zeros(n)])


def puff(q, to, t, k=1.):
    """Somebody else's breath, leaving a mouth at q towards to. t: seconds since it started."""
    if not 0 < t < 1.6:
        return None
    u, n, d = t / 1.6, 40, G.unit(np.asarray(to, float) * [1, .1, 1])
    rng = np.random.default_rng(8)
    p = q + d * (.14 + .55 * u ** .6) + [0, .10 * u, 0] + rng.normal(0, 1, (n, 3)) * (.02 + .10 * u)
    return np.column_stack([p, p, np.full(n, .05 + .12 * u), np.tile([.10, .075, .055], (n, 1)) * k, np.full(n, .011 * np.sin(np.pi * u) ** .7), np.zeros(n)])


def spindrift(W, pos, t, amb, n=420, wind=1.):
    """Loose snow sliding over the ground in the wind."""
    rng = np.random.default_rng(21)
    box = np.array([11., 1, 11])
    q = rng.random((n, 3))
    v = np.stack([2.1 * wind * rng.uniform(.7, 1.3, n), 0 * q[:, 0], .7 * wind * rng.uniform(.5, 1.5, n)], 1)
    p = (q * box + v * t - pos + box / 2) % box - box / 2 + pos
    gust = np.clip(np.sin(t * .8 + p[:, 0] * .35 + p[:, 2] * .2) + .35, 0, 1)
    p[:, 1] = W.y(p[:, 0], p[:, 2]) + .015 + q[:, 1] ** 2.2 * .30 + .02 * np.sin(t * 6 + q[:, 0] * 40)
    return np.column_stack([p, p - v * .030, rng.uniform(.0025, .0055, n), np.tile(amb, (n, 1)), .55 * gust, np.zeros(n)])


def mist(W, pos, t, amb, n=26, strength=1.):
    """Thin sheets of cold mist that drift between the trees."""
    rng = np.random.default_rng(22)
    box = np.array([26., 1, 26])
    q = rng.random((n, 3))
    p = (q * box + np.array([.35, 0, .12]) * t - pos + box / 2) % box - box / 2 + pos
    p[:, 1] = W.y(p[:, 0], p[:, 2]) + .25 + q[:, 1] * 1.1
    far = np.clip((np.hypot(p[:, 0] - pos[0], p[:, 2] - pos[2]) - 3.0) / 3, 0, 1)
    side = np.stack([np.ones(n), 0 * far, .3 * np.ones(n)], 1) * rng.uniform(.6, 1.6, (n, 1))
    return np.column_stack([p - side, p + side, rng.uniform(.5, 1.1, n), np.tile(amb, (n, 1)), .075 * strength * far, np.zeros(n)])


def branch_snow(W, pos, t, amb, every=5.5):
    """Now and then a bough lets go of its snow."""
    out, near = [], [a for a in W.trunks if 2.5 < np.hypot(a[0] - pos[0], a[1] - pos[2]) < 13]
    if not near:
        return None
    for k in range(int(t / every) - 1, int(t / every) + 1):
        rng = np.random.default_rng(900 + k)
        dt = t - (k + rng.uniform(.1, .6)) * every
        if k < 0 or not 0 < dt < 2.6:
            continue
        a = near[rng.integers(len(near))]
        n, th = 150, rng.uniform(0, 6.28)
        o = np.array([a[0] + np.cos(th) * 1.0, float(W.y(a[0], a[1])) + rng.uniform(3, 4.6), a[1] + np.sin(th) * 1.0])
        v = rng.normal(0, 1, (n, 3)) * [.28, .25, .28]
        sp = rng.uniform(.35, 1., n)[:, None]                      # powder falls slower than lumps
        f = lambda s: o + v * s + np.array([.25, 0, .05]) * s * (1.2 - sp) + np.array([0, -1, 0]) * sp * 3.4 * s * s / (1 + .7 * s)
        out.append(np.column_stack([f(dt), f(max(dt - .02, 0)), .006 + .05 * (1 - sp[:, 0]) * min(dt, 1.5), np.tile(amb, (n, 1)), (.12 + .6 * (sp[:, 0] > .7)) * np.clip(2.6 - dt, 0, 1), np.zeros(n)]))
    return np.concatenate(out) if out else None


def ash(t, amb, n=60):
    """Grey flakes and thin smoke rising from the fire."""
    rng = np.random.default_rng(31)
    life = rng.uniform(2.5, 5, n)
    u = ((t + rng.uniform(0, 9, n)) % life) / life
    a = rng.uniform(0, 6.28, n)
    p = CAMP + np.stack([.12 * np.cos(a) + .7 * u * np.sin(t * .7 + a) + .5 * u, .4 + 3.0 * u, .12 * np.sin(a) + .6 * u * np.cos(t * .9 + a * 2)], 1)
    fl = np.column_stack([p, p, rng.uniform(.002, .0045, n), np.tile(np.asarray(amb) * .8 + [.05, .03, .015], (n, 1)), .6 * np.sin(np.pi * u), np.zeros(n)])
    m = 16
    w = ((t * .28 + rng.random(m)) % 1)
    q = CAMP + np.stack([.5 * w * np.sin(t * .5 + w * 5) + .35 * w, .7 + 3.6 * w, .3 * w * np.cos(t * .4 + w * 6)], 1)
    sm = np.column_stack([q, q, .10 + .42 * w, np.tile(np.asarray(amb) * .9 + [.03, .02, .012], (m, 1)), .085 * np.sin(np.pi * w), np.zeros(m)])
    return np.concatenate([fl, sm])


def kicked(W, pos, t, mode, amb):
    """Powder thrown up by each step."""
    st = STEP[mode]
    out = []
    for k in range(max(int(t / st) - 1, 0), int(t / st) + 1):
        dt = t - k * st
        if dt > .5:
            continue
        rng = np.random.default_rng(k + 60)
        n = 34 if mode == "run" else 14
        o = np.array([pos[0] + (.13 if k % 2 else -.13), 0, pos[2] + .75])
        o[1] = float(W.y(o[0], o[2])) + .02
        v = np.stack([rng.normal(0, .45, n), rng.uniform(.3, 1.3, n), rng.normal(.7, .5, n)], 1) * (1. if mode == "run" else .6)
        f = lambda s: o + v * s + np.array([0, -3.2, 0]) * s * s
        out.append(np.column_stack([f(dt), f(max(dt - .015, 0)), rng.uniform(.003, .010, n), np.tile(amb, (n, 1)), np.full(n, .7 * (1 - dt / .5)), np.zeros(n)]))
    return np.concatenate(out) if out else None


def weather(kind, pos, t, night=0.):
    b = .75 - .55 * night
    if kind == "snow":
        return [snowfall(pos, t, bright=b)]
    if kind == "blizzard":
        return [snowfall(pos, t, 3800, 5.5, 1.6, bright=b), snowfall(pos, t, 1500, 7.5, 1.0, 6, bright=b)]
    if kind == "rain":
        return [rainfall(pos, t, bright=.55 - .35 * night)]
    return []


# ---------------------------------------------------------------- moving on foot
def gait(W, z, t, mode, side=0., height=1.62, amp=1.):
    """Eye position while moving, tied to the footsteps you hear."""
    ph = np.pi * t / STEP[mode]
    b = dict(walk=.028, run=.060, creep=.014)[mode] * amp
    p = W.at(side, z)
    ahead = W.at(side, z + 2.5)
    p = p + [b * .8 * np.sin(ph), height + b * abs(np.sin(ph)) - b * .5, 0]
    yaw = np.degrees(np.arctan2(ahead[0] - p[0], 2.5)) * .8
    k = dict(walk=1., run=2.3, creep=.5)[mode] * amp
    return p, np.array([yaw + .7 * k * np.sin(ph), .8 * k * np.cos(2 * ph), .8 * k * np.sin(ph)]), ph


def swing_hands(ph, mode, cold=0.):
    s = np.sin(ph)
    a = dict(walk=.05, run=.12, creep=.03)[mode]
    y = -.30 if mode != "run" else -.235
    c = .55 if mode != "run" else .85
    out = []
    for sd in (-1, 1):
        k = s * sd
        out.append(G.hand(sd, [sd * .17, y + a * .8 * k, .40 + a * k], [-sd * .25, .30 + .5 * k * a * 8, 1], up=(sd * .6, .8, -.1), curl=c, thumb=.6))
    return out


def held_item(name, t, ph=0.):
    s = np.sin(ph) * .008
    if name == "radio":
        q = [.02, -.10 + s, .40]
        return [G.radio(np.sin(t * 9) > .3).moved(G.rot(6, -8, 5), q), G.hand(1, [.085, -.165 + s, .405], [-.55, .62, .35], up=(.8, .5, -.5), curl=.62, thumb=.55)]
    if name == "drawing":
        tr = np.sin(t * 7.3) * .0012 + np.sin(t * 11.9) * .0008                 # cold hands never hold still
        q = np.array([0, -.075 + s + tr, .335])
        return [G.drawing().moved(G.rot(0, -17, 1.5), q), G.hand(-1, q + [-.066, -.150, .034], [.10, 1, .02], up=(-.35, .05, -1), curl=.10, thumb=.1), G.hand(1, q + [.066, -.150, .034], [-.10, 1, .02], up=(.35, .05, -1), curl=.10, thumb=.1)]
    if name == "recorder":
        q = np.array([.035, -.105 + s, .33])
        return [G.recorder().moved(G.rot(5, -12, 6), q), G.hand(1, q + [.066, -.060, .006], [-.55, .62, .35], up=(.8, .5, -.5), curl=.66, thumb=.55)]
    if name == "mug":
        q = np.array([.02, -.17 + s, .40])
        return [G.mug().moved(G.rot(-20, 3, 2), q), G.hand(1, q + [.085, .002, -.015], [-.75, .45, .35], up=(.7, .5, -.5), curl=.72, thumb=.55), G.hand(-1, q + [-.085, -.010, .0], [.72, .45, .30], up=(-.7, .5, -.5), curl=.55, thumb=.4)]
    if name == "chocolate":
        q = np.array([.015, -.085 + s, .33])
        return [G.chocolate().moved(G.rot(6, -14, 5), q), G.hand(1, q + [.080, -.085, .012], [-.55, .62, .35], up=(.8, .5, -.5), curl=.66, thumb=.55)]
    if name == "arms":                                       # both arms up, to look big
        out = []
        for sd in (-1, 1):
            w = .006 * np.sin(t * 2.3 + sd) + .0015 * np.sin(t * 23 + sd)
            out.append(G.hand(sd, [sd * (.172 + w), .030 + w + s, .50], [sd * .22, 1, .10], up=(0, .1, -1), curl=.12, thumb=.1, elbow=[sd * .285, -.42, .40]))
        return out
    if name in ("case", "tag"):
        q, r = np.array([.0, -.055 + s, .43]), 1 - ease(t, 3.4, 4.9) if name == "case" else 0.         # she turns it round, and there is the tag ("tag": it faces her from the start)
        w = .095 * np.sin(np.pi * r)
        return [G.case().moved(G.rot(-4 + 180 * r, -7, 2), q + [0, 0, .10 * np.sin(np.pi * r)]), G.hand(-1, q + [-.200 + w, -.085, -.030], [.42, .55, .55], up=(-.80, .35, -.45), curl=.50, thumb=.5), G.hand(1, q + [.200 - w, -.085, -.030], [-.42, .55, .55], up=(.80, .35, -.45), curl=.50, thumb=.5)]
    if name == "paper":                                      # stuff crumpled pages inside the coat, one after another
        n, u = int(t / 2.3), (t / 2.3) % 1
        go, up = ease(u, .38, .72), ease(u, .0, .28) * (1 - ease(u, .82, 1.))
        q = np.array([.115 - .105 * go, -.30 + .17 * up - .13 * go, .42 - .05 * go]) + [0, 0, 0]
        chest = lambda a, b: G.tube(np.linspace(a, b, 8), np.full(8, .105) * [.6, .92, 1, 1, 1, 1, 1, 1], G.WOOL * .8, G.CLOTH, 40, .03, 2, uv=(70, 105))
        flap = [chest([-.055, -.268, .335], [-.45, -.30, .24]), chest([.095, -.280, .335], [.50, -.31, .24]), G.ball([.020, -.30, .31], [.09, .09, .05], G.DARK * .4, G.CLOTH, 14)]
        return flap + [G.crumple(n % 5).moved(G.rot(n * 70, n * 40), q, .80)] + [G.hand(1, q + [.075, -.055, -.055], [-.62, .45, .55], up=(.6, .65, -.4), curl=.55, thumb=.6),
                G.hand(-1, [-.135, -.265 + .01 * np.sin(t * 2), .40], [.80, .15, .35], up=(-.2, .9, -.35), curl=.80, thumb=.8)]
    if name == "wood":
        return [G.bundle().moved(G.rot(4, 0, 3), [0, -.215 + s, .40]), G.hand(-1, [-.20, -.27 + s, .36], [.75, .10, .75], up=(-.2, -.9, .3), curl=.55), G.hand(1, [.20, -.27 + s, .36], [-.75, .10, .75], up=(.2, -.9, .3), curl=.55)]
    if name == "boughs":
        return [G.boughs().moved(G.rot(4, -14, 3), [0, -.275 + s, .50]), G.hand(-1, [-.20, -.29 + s, .36], [.75, .10, .75], up=(-.2, -.9, .3), curl=.55), G.hand(1, [.20, -.29 + s, .36], [-.75, .10, .75], up=(.2, -.9, .3), curl=.55)]
    if name == "spear":
        pole = G.capped([[.19, -.55, .10], [.12, -.16, .50], [.02, .20, 1.15]], [.015, .0145, .012], np.ones(3) * .9, G.BARK, 10)
        return [pole, G.knife().moved(G.axes([-.10, .36, .65]), [.02, .21, 1.16]), G.hand(1, [.175, -.20 + s, .44], [-.75, .35, .30], up=(.35, .65, -.7), curl=.9, thumb=.9)]
    if name == "torch":
        return [G.capped([[.20, -.38, .32], [.17, -.18, .44]], [.017, .021], G.hexc("#2A2C30"), G.METAL, 16), G.hand(1, [.225, -.255, .36], [-.7, .5, .35], up=(.5, .5, -.7), curl=.92, thumb=.9)]
    return []


# ---------------------------------------------------------------- the beats
def stand(W, t, L, pos=(0., 10.), yaw=(0, 0), pitch=(0, 0), height=(1.6, 1.6), item=None, when=(.1, .9), item_in=.0, fov=(72, 72), glim=None, **o):
    """Stand or kneel in one place and look around. glim=(side, z, up, off) is a far lamp that goes out."""
    s, k = sway(t, 1., 4), ease(t, L * when[0], L * when[1])
    mix = lambda a: a[0] + (a[1] - a[0]) * k
    p = W.at(pos[0], pos[1], mix(height) + s[3])
    held = []
    if item:
        up = ease(t, item_in, item_in + .9)
        held = [m.moved(t=[0, -.50 * (1 - up), 0]) for m in held_item(item, t)]
    world, parts = [], []
    if glim:
        lamp(world, parts, W.at(*glim[:3]), p, (1 - ease(t, glim[3], glim[3] + .12)) * (1 - .5 * bump(t, glim[3] - .5, glim[3] - .3)), .17)
    return dict(pos=p, ypr=(mix(yaw) + s[0], mix(pitch) + s[1], s[2]), fov=mix(fov)), held, world, parts, {}, {}


def lamp(world, parts, q, eye, k, r=.03, col=(1., .62, .26)):
    """A small light far away, with a soft glow in the cold air. k: 0 off, 1 on."""
    if k < .02:
        return
    c = np.asarray(col)
    world.append(G.ball(q, r, c * 9 * k, G.GLOW, 8))
    q = q + G.unit(np.asarray(eye, float) - q) * .25
    for m, a in ((2.5, .30), (6, .10), (13, .035)):
        parts.append(np.r_[q, q, r * m, c * 2.2 * k, a * k, 0][None])


def hide(W, t, L, pos=(0., 51.), height=(.95, .70), yaw=(180, 180), pitch=(0, 0), men=((-1.7, 39.4), (1.6, 40.6)), turn=None, fov=(58, 58), cover=True, at=None, **o):
    """Crouch behind cut branches (cover=False: no branches) and watch two men with head lamps. at=(x, z): what they look at, else the camp. turn: second when one looks your way."""
    s, k = sway(t, 1.3, 3), ease(t, 0, L * .35)
    mix = lambda a, q=ease(t, 0, L): a[0] + (a[1] - a[0]) * q
    p = W.at(pos[0], pos[1], height[0] + (height[1] - height[0]) * k + s[3])
    cam = dict(pos=p, ypr=(mix(yaw) + s[0], mix(pitch) + s[1], s[2]), fov=mix(fov))
    world, parts = [], []
    for i, (x, z) in enumerate(men):
        q = np.array([G.CAMP[0] + x + (-.35 if i else .45) * ease(t, .5, L * .7), 0, z])
        q[1] = float(W.y(q[0], q[2])) - .06 + .02 * abs(np.sin(t * 3 + i)) * bump(t, .5, L * .7)
        away = np.degrees(np.arctan2(*(p - q)[[0, 2]]))
        mid = G.CAMP if at is None else np.array([at[0], 0, at[1]])
        face = np.degrees(np.arctan2(*(mid - q)[[0, 2]])) + 14 * np.sin(t * .8 + i * 2)
        if turn and i == 0:
            d = (away - face + 180) % 360 - 180
            face += d * ease(t, turn, turn + 1.1)
        R = G.rot(face)
        m = G.figure()
        world.append(G.Mesh(m.V, m.N, m.K * (np.array([1.6, 2.2, 3.6]) if i else np.array([5.5, 3.0, 1.3])), m.M, m.U).moved(R, q, 1.02 - .05 * i))
        front = float(np.clip(np.cos(np.radians(face - away)), 0, 1))
        lamp(world, parts, q + R @ [0, 1.80, .16], p, .25 + .75 * front ** 3, .022 + .012 * front ** 3, (.85, .93, 1.))
    b = .008 * np.sin(t * 1.7)
    held = [G.boughs(80, .95, .20, .20, 5).moved(G.rot(0, -20, 0), [0, -.40 + b, .55]),
            G.hand(1, [.17, -.245 + b, .44], [-.55, .35, .75], up=(.3, .9, -.3), curl=.6), G.hand(-1, [-.19, -.265 + b, .42], [.55, .30, .75], up=(-.3, .9, -.3), curl=.65)]
    if not cover:
        held = held[1:2]
    return cam, held, world, parts, {}, dict(red=.10 * ease(t, L * .5, L))


def boil(W, t, L, pos=(0., 66.), size=.42, item=None, dist=.95, height=.78, pitch=-34, lift=(0., 0.), cup=(.05, .06, -.25), **o):
    """A small fire away from camp with a cup of water boiling beside it. Put G.firepit() there with extra."""
    s, c = sway(t, .8, 1), W.at(pos[0], pos[1])
    k = ease(t, L * .3, L * .8)
    cam = dict(pos=c + [0, height + s[3], -dist], ypr=(s[0], pitch + s[1] + lift[0] + (lift[1] - lift[0]) * k, s[2]), fov=66)
    q, off = c + np.array(cup), c - CAMP
    world, parts = [G.mug().moved(G.rot(35), q)], [embers(t, 26, .5) + np.r_[off, off, np.zeros(6)]]
    rng = np.random.default_rng(3)
    for i in range(26):                                      # big rolling bubbles
        life = rng.uniform(.22, .5)
        n = (t + rng.uniform(0, 1)) / life
        r2 = np.random.default_rng(i * 977 + int(n))
        a, r, u = r2.uniform(0, 6.28), .036 * r2.random() ** .6, n % 1
        if u < .8:
            world.append(G.ball(q + [r * np.cos(a), .0745, r * np.sin(a)], r2.uniform(.004, .010) * (.3 + u), np.array([.55, .62, .64]), G.SMOOTH, 6))
    parts.append(smoke(q + [0, .09, 0], t * 2.2, 26, .9, .075, .05, (.42, .44, .47), .6, .04) * np.r_[np.ones(6), .085, np.ones(5)])
    look = firelight(t, size)
    look.update(lpos=look["lpos"] + off, lfix=look["lfix"] + off, fire=c + [0, .04, 0])
    held = held_item(item, t) if item else []
    return cam, held, world, parts, look, {}


def den(W, t, L, pos=(0., 60.), eye=(.42, -.25), yaw=(0, 0), pitch=(18, 30), when=(.1, .8), item=None, item_in=0., poke=None, shut=False, wake=False, star=False, fov=(74, 74), **o):
    """Inside a room dug in a snowdrift. star=True: one star shows in the hole. poke: the second a stick breaks through the roof and makes the air hole. shut=True: no hole yet, or snowed over."""
    s, c = sway(t, .7, 6), W.at(*pos)
    k = ease(t, L * when[0], L * when[1])
    mix = lambda a: a[0] + (a[1] - a[0]) * k
    p = c + [0, eye[0] + s[3], eye[1]]
    ypr = (mix(yaw) + s[0], mix(pitch) + s[1], s[2] + (7 * (1 - ease(t, .6, 2.2)) if wake else 0))
    R, e = G.rot(*ypr), np.radians(60.)
    d = np.array([0, np.sin(e), np.cos(e)])
    hole = c + d * 1.075
    world, parts = [G.den().moved(t=c), G.boughs(150, 1.5, 1.3, .07, 5).moved(t=c + [0, -.02, .15])], []
    closed = poke is not None and t < poke or shut and poke is None
    if closed:
        world.append(G.ball(hole + d * .150, [.15, .12, .15], np.array([.60, .65, .74]), G.SNOWM, 24, .8, 3))
    held = []
    if poke is not None:                                     # push, push harder, through
        up = ease(t, poke - 2.4, poke - 1.5) * (1 - ease(t, poke + .9, poke + 1.9))
        go = -.30 + .22 * up + .05 * bump(t, poke - 1.3, poke - .6) + .40 * ease(t, poke - .12, poke + .10) * (1 - ease(t, poke + .4, poke + 1.6))
        tip, grip = (hole + d * go - p) @ R, np.array([.13, -.20 - .25 * (1 - up), .40])
        f = G.unit(tip - grip)
        if up > .01:
            held += [G.capped([grip - f * .30, grip + f * .2, tip], [.015, .014, .010], np.ones(3) * .9, G.BARK, 10), G.hand(1, grip + [.035, -.045, -.02], [-.62, .40, .45], up=(.45, .65, -.6), curl=.9, thumb=.9)]
        for i, (t0, n) in enumerate(((poke - 1.0, 60), (poke, 420))):
            u = t - t0
            if 0 < u < 1.6:                                  # loose snow drops in
                rng = np.random.default_rng(70 + i)
                v = rng.normal(0, 1, (n, 3)) * [.20, .25, .20] - d * rng.uniform(0, .7, (n, 1))
                q0 = hole - d * .04 + rng.normal(0, .035, (n, 3))
                g = lambda w: q0 + v * w + np.array([0, -3.6, 0]) * w * w
                parts.append(np.column_stack([g(u), g(max(u - .015, 0)), rng.uniform(.002, .009, n), np.tile([.5, .55, .65], (n, 1)) * o.get("dust", 1.), np.full(n, .7) * np.clip(1.6 - u, 0, 1), np.zeros(n)]))
    if not closed:                                           # a few flakes find the way in, and glitter in the light
        rng = np.random.default_rng(12)
        n = 70
        u = (t * .22 + rng.random(n)) % 1
        q = hole - d * 1.25 * u[:, None] + np.stack([.10 * np.sin(t * .8 + rng.uniform(0, 6, n)), 0 * u, .10 * np.cos(t * .7 + rng.uniform(0, 6, n))], 1) * (.4 + u[:, None])
        parts.append(np.column_stack([q, q, rng.uniform(.0010, .0024, n), np.tile([.55, .65, .85], (n, 1)) * o.get("dust", 1.), .8 * np.sin(np.pi * u), np.zeros(n)]))
    if star and not closed:                                  # one star, right in the middle of the hole
        q = p + G.unit(hole - p) * 3.6
        lamp(world, parts, q, p, ease(t, poke or 0, (poke or 0) + 1.) * (.88 + .12 * np.sin(t * 5.1)), .012, (.80, .90, 1.))
    if item:
        w = ease(t, item_in, item_in + .9)
        held += [m.moved(t=[0, -.50 * (1 - w), 0]) for m in held_item(item, t)]
    lids = max(1 - ease(t, .05, .6), bump(t, .9, 1.3) ** .5) if wake else 0
    return dict(pos=p, ypr=ypr, fov=mix(fov)), held, world, parts, dict(snow=0), dict(lids=float(lids if lids > .02 else 0))


def dig(W, t, L, pos=(0., 60.), depth=(.15, .75), every=1.15, pitch=(-17, -13), **o):
    """Kneel in front of a snowdrift and dig into it with the blue cup."""
    s, k = sway(t, 1.3, 2), t / L
    c = W.at(*pos)
    u = (t / every) % 1
    go = ease(u, .05, .42) - ease(u, .55, .95)               # reach in, scoop, throw
    p = c + [0, .86 + s[3], -1.62 + .10 * go]
    cam = dict(pos=p, ypr=(s[0] * 1.4, pitch[0] + (pitch[1] - pitch[0]) * k + s[1] - 2 * go, s[2] + 1.5 * go), fov=70)
    side = ease(u, .50, .72) * (1 - ease(u, .82, 1.))
    q = np.array([.06 + .15 * side, -.25 + .07 * go + .05 * side, .46 + .20 * go])
    cup = G.rot(-25 - 40 * side, 38 * go - 8, 14 - 80 * side)
    held = [G.mug().moved(cup, q), G.hand(1, q + [.085, -.02, -.05], [-.70, .35, .55], up=(.7, .5, -.5), curl=.78, thumb=.6),
            G.hand(-1, [-.17, -.27 + .02 * go, .47 + .12 * go], [.35, .15, 1], up=(-.35, .9, -.1), curl=.42, thumb=.4)]
    full = u > .36 and side < .8
    held.append(G.ball(q + cup @ [0, .088 if full else .074, 0], [.047, .026, .047] if full else [.044, .008, .044], np.array([.80, .84, .92]), G.SNOWM, 12, .7, int(t / every)))
    parts = []
    for n0 in range(max(int(t / every) - 1, 0), int(t / every) + 1):
        dt = t - (n0 + .66) * every
        if 0 < dt < .8:
            rng = np.random.default_rng(500 + n0)
            n = 130
            v = np.stack([rng.uniform(.7, 2.0, n), rng.uniform(.1, 1.2, n), rng.normal(.1, .35, n)], 1)
            q0 = p + G.rot(*cam["ypr"]) @ np.array([.20, -.20, .50])
            f = lambda w: q0 + v * w + np.array([.8, -3.4, 0]) * w * w
            parts.append(np.column_stack([f(dt), f(max(dt - .015, 0)), rng.uniform(.002, .010, n), np.tile([.42, .46, .54], (n, 1)), np.full(n, .7 * (1 - dt / .8)), np.zeros(n)]))
    return cam, held, [G.drift(round(depth[0] + (depth[1] - depth[0]) * k, 2)).moved(t=c)], parts, {}, {}


def wake(W, t, L, z=5., yaw=(-18, 0), pitch=(-38, 4), blink=(1.1, 1.6), wreck=False, **o):
    """Eyes open on the ground, then the head lifts."""
    k = ease(t, .9, L * .66)
    s = sway(t, .8)
    p = W.at(0, z, .28 + .62 * ease(t, 1.6, L * .85)) + [0, s[3], 0]
    lids = max(1 - ease(t, .05, .75), bump(t, *blink) ** .5)
    lids = 0 if lids < .02 else lids
    y = lambda q: q[0] + (q[1] - q[0]) * k
    cam = dict(pos=p, ypr=(y(yaw) + s[0], y(pitch) + s[1], 9 * (1 - k) + s[2]))
    r = ease(t, 1.7, 2.7)
    held = [G.hand(1, [.15, -.36 + .15 * r, .40], [-.35, .30, 1], up=(.2, 1, -.2), curl=.25 + .3 * bump(t, 2.8, 4.4))] if r > 0 else []
    return cam, held, [], [], {}, dict(lids=float(lids), blurmore=.012 * (1 - ease(t, .8, 2.6)))


def walk(W, t, L, z=(6., 11.), mode="walk", item=None, yaw=(0, 0), pitch=(-4, -4), side=(0, 0), height=1.62, **o):
    """Walk, run or creep down the trail, holding something or not."""
    k = t / L
    zz = z[0] + (z[1] - z[0]) * k
    p, a, ph = gait(W, zz, t, mode, side[0] + (side[1] - side[0]) * k, height)
    e = ease(t, 0, L)
    cam = dict(pos=p, ypr=(a[0] + yaw[0] + (yaw[1] - yaw[0]) * e, a[1] + pitch[0] + (pitch[1] - pitch[0]) * e, a[2]), fov=74 if mode != "run" else 80)
    held = held_item(item, t, ph) if item else swing_hands(ph, mode)
    return cam, held, [], [], {}, {}


def strike(W, t, L, hits=(1.0, 2.2, 3.5), catches=True, **o):
    """Kneel at the fire pit and strike sparks until the tinder catches."""
    s = sway(t, 1., 2)
    lit = ease(t, hits[-1] + .1, L) if catches else 0.
    back = ease(t, hits[-1] + .5, hits[-1] + 1.5) * lit ** .3 if catches else 0
    cam = dict(pos=CAMP + [0, .74 + s[3] + .20 * back, -.74 - .28 * back], ypr=(s[0], -39 + s[1] + 13 * back, s[2]), fov=66)
    pull, parts = 0., []
    tip = CAMP + np.array([.0, .12, -.20])
    for i, h in enumerate(hits):
        pull += bump(t, h - .22, h + .30) * (1 if t > h - .22 else 0) - .6 * bump(t, h - .75, h - .10)
        q = sparks(tip, h, t, seed=i, power=.7 + .2 * i, n=40 + 34 * i)
        if q is not None:
            parts.append(q)
    away = np.array([0, -.20, -.10]) * back
    j = .11 * pull
    hold = lambda sd: np.array([sd * .004 * np.sin(t * 40), .003 * np.sin(t * 31), 0]) * .5     # shivering
    f, kn = np.array([-.075, -.105, .50]) + away + hold(1), np.array([.030 + j * .7, -.085 + j * .3, .52 - j * .3]) + away - hold(1)
    held = [G.ferro().moved(G.axes([.80, -.10, .45]), f), G.hand(-1, f + [-.055, -.055, -.055], [.72, .30, .55], up=(-.4, .9, -.3), curl=.88, thumb=.85),
            G.knife().moved(G.axes([-.86, .02, .35], [0, .25, -1]), kn), G.hand(1, kn + [.100, -.045, -.070], [-.80, .22, .50], up=(.4, .9, -.3), curl=.88, thumb=.85)]
    look = {}
    flash = sum(np.exp(-max(t - h, 0) * 9) * (t >= h) for h in hits) * .5
    if lit > 0:
        look = firelight(t, .10 + .75 * lit)
        parts.append(embers(t, int(50 * lit), .6))
    elif flash > .02:
        look = dict(lpos=tip + [0, .05, 0], lfix=CAMP + [0, .50, 0], lcol=np.array([1., .72, .42]) * flash * .5, lrad=8.)
    look["melt"] = 1.0
    look["fire"] = CAMP + [0, .04, 0]
    return cam, held, [G.tinder().moved(t=CAMP + [0, .03, -.17])] if lit < .5 else [], parts, look, {}


def campfire(W, t, L, item=None, warm=True, size=1., dist=1.55, yaw=0., lift=(0., 0.), **o):
    """Sit by the fire and warm the hands. size=(from, to) makes the fire grow or die down."""
    if isinstance(size, tuple):
        size = size[0] + (size[1] - size[0]) * ease(t, L * .25, L * .9)
    s = sway(t, .9, 1)
    p = CAMP + np.array([-np.sin(np.radians(yaw)) * dist, .98 + s[3], -np.cos(np.radians(yaw)) * dist])
    k = ease(t, L * .35, L * .85)
    cam = dict(pos=p, ypr=(yaw + s[0], -13 + s[1] + lift[0] + (lift[1] - lift[0]) * k, s[2]), fov=74)
    held = held_item(item, t) if item else []
    if warm and not item:
        r = ease(t, .1, 1.1) * (1 - ease(t, L * .62, L * .62 + .8) * (1 if lift[1] > 10 else 0))
        w = .018 * np.sin(t * 2.6)
        for sd in (-1, 1):
            held.append(G.hand(sd, [sd * (.115 + w * .5), -.44 + .255 * r + w * sd * .4, .43], [-sd * .10, .80, .62], up=(-sd * .15, .62, -.9), curl=.08 + .10 * bump(t, 1.5, 3.2), thumb=.2))
    return cam, held, [], [embers(t, int(80 * min(size, 1)), size)], firelight(t, size), {}


def watch(W, t, L, who="eyes", n=3, near=(9., 6.), pos=None, yaw=(0, 0), fire=True, item=None, item_in=None, height=1.15, leave=None, back=False, lamp_on=None, **o):
    """Something is out there. who: 'eyes' appear in the dark, 'wolf' walks in, 'figure'. leave: the second they turn and go. back=True: look down the trail the other way. lamp_on: the second the figure's lantern lights up."""
    s = sway(t, 1.5, 3)
    p = (CAMP + np.array([0, height, -1.75])) if pos is None else W.at(pos[0], pos[1], height)
    k = ease(t, 0, L)
    base = 180 if fire and pos is None or back else 0      # turn away from the fire, towards the dark
    parts, glow = [], {}
    cam = dict(pos=p + [0, s[3], 0], ypr=(base + yaw[0] + (yaw[1] - yaw[0]) * k + s[0] * 1.4, 0 + s[1], s[2]), fov=70)
    out = []
    d = np.array([np.sin(np.radians(base)), 0, np.cos(np.radians(base))])
    r = np.array([d[2], 0, -d[0]])
    for i in range(n):
        t0 = .5 + i * min(.85, (L - 1.5) / max(n, 1)) if not o.get("there") else -2.      # there=True: they stand there from the start
        if t < t0:
            continue
        spread = [.25, -1.15, 1.35, -.5, 1.0, -1.6, .6][i % 7] if who != "figure" else o.get("side", .1)
        a = near[0] + (near[1] - near[0]) * ease(t, t0, L) + [0, 1.1, .6, 2, 1.6, 3, 2.6][i % 7]
        q = W.at(spread * (d[2] or 1), (p + d * a)[2], 0 if who == "wolf" else -.12)
        gone = max(t - leave, 0) if leave and who == "figure" else 0      # turns round and walks off
        if gone:
            q = W.at(spread * (d[2] or 1), (p + d * (a + 1.25 * max(gone - .5, 0)))[2], -.12) + [.03 * np.sin(gone * 5.6), .035 * abs(np.sin(gone * 5.6)), 0]
        face = np.degrees(np.arctan2(*(p - q)[[0, 2]])) + 180 * ease(gone, 0, 1.)
        turn, flee = (24 if i % 2 else -24) if who != "eyes" else 0, 0.
        if who == "wolf" and leave:                          # whip round and run for the trees
            flee = max(t - leave - .06 * i, 0)
            m = max(flee - .25, 0)
            turn += (150 if i % 2 else -150) * ease(flee, 0, .45)
            b = W.at(spread * (d[2] or 1) + (-1 if i % 2 else 1) * d[2] * .8 * m, (p + d * (a + 6.5 * m))[2])
            q = b + [0, .16 * abs(np.sin(flee * 9 + i)) * (m > 0), 0]
        R = G.rot(face + turn)
        blink = 0 if bump(t, t0 + 1.1 + i * .4, t0 + 1.28 + i * .4) > .3 else 1
        out.append(G.eyes(1.7 * blink * round(ease(t, t0, t0 + .25), 1) + .002, gap=.066 if who == "wolf" else .056, size=.019 if who == "wolf" else .024).moved(R, q + (R @ [0, .015, .025] if who == "wolf" else 0)))
        if who == "wolf":
            out.append(G.wolf(int(t * (11 if flee else 2.4) + i) % 3).moved(R, q))
        if who == "figure":
            out[-1] = (G.tomas() if o.get("tomas") else G.figure()).moved(R @ G.rot(0, 0, 2.2 * np.sin(gone * 5.6)), q + [0, .12, 0])
            if lamp_on is not None:                          # a lantern in his hand lights the snow and his coat
                on = ease(t, lamp_on, lamp_on + .5) * (1 + .05 * np.sin(t * 13) + .04 * np.sin(t * 21))
                c = q + ([0, .12, 0] + G.rot(face) @ G.LANTERN if o.get("tomas") else G.rot(face) @ [-.34, .72, .22])
                lamp(out, parts, c, p, on, .026 if o.get("tomas") else .045)
                glow = dict(lpos=c, lfix=c, lcol=np.array([1., .55, .22]) * .55 * on, lrad=9.)
    if who == "figure" and out:                              # puff=(seconds): his breath shows each time
        parts += [b for b in (puff(q + [0, 1.72, 0], p - q, t - a, 5.) for a in o.get("puff", ())) if b is not None]
    look = firelight(t, .8) if fire else glow
    up = 1. if item_in is None else ease(t, item_in, item_in + .9)
    held = [m.moved(t=[0, -.50 * (1 - up), 0]) for m in held_item(item, t)] if item else []
    return cam, held, out, parts + ([embers(t, 40)] if fire else []), look, dict(red=.16 * ease(t, L * .5, L))


def sky(W, t, L, z=40., pitch=(6, 38), yaw=(0, 0), fire=False, **o):
    """Look up at the sky."""
    s, k = sway(t, .8, 5), ease(t, 0, L * .8)
    p = CAMP + [0, 1.1, -1.9] if fire else W.at(0, z, 1.6)
    return dict(pos=p + [0, s[3], 0], ypr=(yaw[0] + (yaw[1] - yaw[0]) * k + s[0], pitch[0] + (pitch[1] - pitch[0]) * k + s[1], s[2])), [], [], [embers(t)] if fire else [], firelight(t) if fire else {}, {}


def shelter(W, t, L, fire=True, close=False, **o):
    """Lie inside the lean-to and look out at the fire. Needs props: leanto."""
    s, k = sway(t, .6, 6), ease(t, 0, L)
    p = CAMP + np.array([.10, .52 + s[3], 2.75 - .12 * k])
    lids = ease(t, L - 1.3, L - .2) if close else 0
    held = [G.hand(1, [.13, -.27, .42], [-.65, .25, .8], up=(.2, 1, -.2), curl=.35)]
    return dict(pos=p, ypr=(180 + s[0] * .6, -1 + 5 * k + s[1], 3 + s[2])), held, [], [embers(t)] if fire else [], firelight(t, .8) if fire else {}, dict(lids=lids)


def stream(W, t, L, drink=True, item=None, **o):
    """Kneel at the water. The world needs stream=<z position>."""
    s, k = sway(t, .9, 7), ease(t, .2, 1.8)
    z = W.stream - 2.35
    p = W.at(0, z, 1.45 - .72 * k + s[3])
    up = ease(t, L * .55, L * .8)
    held = held_item(item, t) if item else []
    if drink and not item:
        for sd in (-1, 1):
            held.append(G.hand(sd, [sd * .062, -.40 + .10 * ease(t, 1, 2) + .16 * up, .47 - .08 * up], [-sd * .30, .18 + .3 * up, .9], up=(-sd * .55, -.8, .25), curl=.42, thumb=.1))
    return dict(pos=p, ypr=(s[0], -14 - 22 * k + 14 * up + s[1], s[2]), fov=74), held, [], [], {}, {}


SCOOT = 1.35                                       # seconds per push along the log


def log(W, t, L, bridge=None, span=(.2, .8), pitch=(-30, -20), yaw=(0, 0), height=.74, item="case", **o):
    """Sit astride the log of bridge=((side, z), (side, z)) and scoot over the water, pushing the case ahead. span: from where to where on the log, 0 to 1."""
    a, b = bridge_ends(W, bridge)
    f = G.unit(b - a)
    way = lambda q: (min(int(q / SCOOT), n) + ease(q % SCOOT, *(.50 * SCOOT, .95 * SCOOT))) / n if q < n * SCOOT else 1.
    n = max(int(L / SCOOT), 1)
    mix = lambda q, k: q[0] + (q[1] - q[0]) * k
    u = (t / SCOOT) % 1 if t < n * SCOOT else 0.
    reach = ease(u, .02, .32) * (1 - ease(u, .50, .95))     # the hands go first, then the body
    s, full = sway(t, 1.2, 9), np.linalg.norm(b - a) * (span[1] - span[0]) / n
    c = a + (b - a) * mix(span, way(t))
    p = c + [s[0] * .012, height + .03 * bump(u, .45, 1.) + s[3], 0]
    base = np.degrees(np.arctan2(f[0], f[2]))
    ypr = (base + mix(yaw, ease(t, 0, L)) + s[0], mix(pitch, ease(t, 0, L)) + s[1] - 2.5 * bump(u, .45, 1.), s[2] * 1.6)
    R, top = G.rot(*ypr), .215
    F, held, lead = G.axes(f), [], .42 + reach * full
    for sd in (-1, 1):
        q = (c + F @ [sd * .100, top + .062, lead] - p) @ R
        held.append(G.hand(sd, q, (F @ [-sd * .22, -.10, 1]) @ R, up=(F @ [sd * .45, .9, 0]) @ R, curl=.30, thumb=.5, elbow=[sd * .30, q[1] - .10, .12]))
    world = [G.case(tag=False).moved(F @ G.rot(5, 0, 1.5 * np.sin(t * 1.9)), c + F @ [.01, top + .135, lead + .24])] if item == "case" else []
    return dict(pos=p, ypr=ypr, fov=74), held, world, [], {}, {}


def bridge_ends(W, br):
    return [W.at(*q, .10) for q in br]


def bridge_mesh(W, br, t, drop=None):
    """The log over the stream. drop: the second it is pushed off the bank and falls in."""
    a, b = bridge_ends(W, br)
    f = b - a
    if drop is None or t < drop - 1.2:
        return G.trunk(float(np.linalg.norm(f))).moved(G.axes(f), a), None
    swing, fall = ease(t, drop - 1.2, drop + .9), ease(t, drop - .15, drop + .30)          # the far end swings off the bank, then drops
    n, e = np.linalg.norm(f), np.arctan2(f[0], f[2])
    e = e - .62 * swing
    b = a + [n * np.sin(e), f[1] - (f[1] + a[1] + .22) * fall, n * np.cos(e)]
    a = a - [0, .25 * fall, 0]
    u, drops = t - drop, None
    if 0 < u < 1.3:
        rng = np.random.default_rng(77)
        m = 700
        k = rng.random(m)
        v = np.stack([rng.normal(0, .8, m), rng.uniform(.8, 4.2, m), rng.normal(0, .8, m)], 1)
        q = a + (b - a) * (.45 + .5 * k[:, None])
        q[:, 1] = -.30
        g = lambda w: q + v * w + np.array([0, -4.9, 0]) * w * w
        drops = np.column_stack([g(u), g(max(u - .03, 0)), rng.uniform(.004, .016, m), np.tile([.26, .22, .18], (m, 1)), np.full(m, .7) * np.clip(1.3 - u, 0, 1), np.zeros(m)])
    return G.trunk(float(np.linalg.norm(f))).moved(G.axes(b - a), a), drops


def lantern_man(W, t, L, eye, path, off=None, face=None, lit=1.):
    """Tomas with his lantern, in any beat. path=((side, z), (side, z)): walks from one to the other. off: the second he puts the lamp out. face: degrees, None looks at her (or where he walks)."""
    (a, c), (b, d) = path
    k = t / L
    q, moving = W.at(a + (b - a) * k, c + (d - c) * k), np.hypot(b - a, d - c) > .3
    to = W.at(b, d) - W.at(a, c) if moving else np.asarray(eye, float) - q
    yaw = np.degrees(np.arctan2(to[0], to[2])) if face is None else face
    st = np.sin(t * 5.6) if moving else .25 * np.sin(t * .9)
    R = G.rot(yaw, 0, 2.4 * st)
    q = q + [0, (.03 * abs(st) if moving else 0) - .02, 0]
    world, parts = [G.tomas().moved(R, q)], []
    on = lit * (1 + .05 * np.sin(t * 13) + .04 * np.sin(t * 21)) * (1 if off is None else 1 - ease(t, off, off + .15))
    h = q + R @ G.LANTERN
    lamp(world, parts, h, eye, on, .026)
    return world, parts, dict(lpos=h, lfix=h, lcol=np.array([1., .55, .22]) * .55 * on, lrad=9.)


BEATS = dict(log=log, stand=stand, wake=wake, walk=walk, strike=strike, campfire=campfire, watch=watch, sky=sky, shelter=shelter, stream=stream, hide=hide, boil=boil, den=den, dig=dig)


def frame(W, scene, t, film_t):
    """Run one beat and add light, weather and the moving air around it."""
    o = {k: v for k, v in scene.items() if k not in ("beat", "len", "caps", "light", "weather", "add", "clock", "temp", "sfx", "smoke", "look", "vo", "said", "late_title", "mood", "scarf", "water", "found", "man", "drop")}
    cam, held, world, parts, look, post = BEATS[scene["beat"]](W, t, scene["len"], **o)
    if scene.get("scarf"):                                    # ((x, z, up), (x, z, up)): Eli's scarf tied between two points, in any beat
        world = world + [G.scarf(*[W.at(a - float(G.path_x(b)), b, c) for a, b, c in scene["scarf"]], t=film_t)]
    if scene.get("found"):                                    # (side, z, yaw): the case, half buried in snow, in any beat
        x, z, a = scene["found"]
        c, R = W.at(x, z), G.rot(a)
        v, u = np.meshgrid(np.linspace(-.75, .75, 110), np.linspace(-.75, .75, 110), indexing="ij")          # a low heap, scooped out by the wind where the case is
        e = np.hypot(u * .85, v) / .75
        h = (.17 + .16 * (G.noise(u * 5 + 3, v * 5 + 8) - .5)) * np.clip(1 - e, 0, 1) ** .8 * 1.5 - .07 * np.exp(-((u - .02) / .17) ** 2 - ((v + .17) / .13) ** 2) - .04
        X, Z = c[0] + R[0, 0] * u + R[0, 2] * v, c[2] + R[2, 0] * u + R[2, 2] * v
        snow = [G._rough(np.stack([X, W.y(X, Z) + h, Z], -1), (.80, .84, .92), 3)]
        world = world + snow + [G.case(tag=False).moved(R @ G.rot(0, 24, 17), c + [0, .11, 0])]
    if scene.get("bridge"):                                   # ((side, z), (side, z)): a log over the stream, in any beat; drop: the second it falls in
        m, q = bridge_mesh(W, scene["bridge"], t, scene.get("drop"))
        world, parts = world + [m], list(parts) + ([q] if q is not None else [])
    if scene.get("man"):                                      # Tomas and his lantern, in any beat
        m, q, g = lantern_man(W, t, scene["len"], cam["pos"], **scene["man"])
        world, parts, look = world + m, list(parts) + q, {**g, **look}
    li = scene.get("light", "day")
    if isinstance(li, str):
        base, dark = LIGHTS[li](), 1. if li == "night" else .3 if li == "dusk" else 0.
    else:
        k = li[2] + (li[3] - li[2]) * t / scene["len"]
        base = E.blend(LIGHTS[li[0]](), LIGHTS[li[1]](), k)
        dark = k if li[1] == "night" else 0.
    st = {**base, **scene.get("look", {}), **look, **cam, "time": film_t}
    st.setdefault("snow", W.snow)
    if scene.get("torch"):
        st["torch"] = 15. * scene["torch"]
    parts = list(parts) + weather(scene.get("weather"), np.asarray(cam["pos"]), film_t, dark)
    if scene.get("smoke") is not None:
        sm = scene["smoke"] if isinstance(scene["smoke"], dict) else dict(pos=scene["smoke"])      # dict(pos=, n=, thick=, rise=, dark=) for a big column
        parts.append(smoke(**sm, t=film_t, light=np.asarray(st["ambup"]) * 1.1 + np.asarray(st["suncol"]) * .08))
    here = np.asarray(st["pos"], float)
    amb = np.asarray(st["ambup"], float) * 1.7 + np.asarray(st["suncol"], float) * .22
    if W.snow > .3 and scene["beat"] != "den":
        gale = 2.4 if scene.get("weather") == "blizzard" else 1.
        q = [spindrift(W, here, film_t, amb, 900 if gale > 1 else 420, gale), mist(W, here, film_t, amb * .8, strength=.7 if dark > .5 else 1.), branch_snow(W, here, film_t, amb)]
        if scene["beat"] == "walk":
            q.append(kicked(W, here, t, scene.get("mode", "walk"), amb))
        parts += [a for a in q if a is not None]
    if st.get("firesize", 0) > .25:
        parts.append(ash(film_t, amb))
    if W.snow > .3 and scene["beat"] != "strike":
        q = breath(st, film_t)
        if q is not None:
            parts.append(q)
    R = G.rot(*cam["ypr"])
    mesh = G.join([m.moved(R, cam["pos"]) for m in held] + world) if held or world else None
    if post.pop("blurmore", 0):
        pass
    return st, mesh, np.concatenate(parts) if parts else None, post
