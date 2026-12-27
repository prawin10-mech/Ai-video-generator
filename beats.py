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
    f = lambda a, b: np.sin(t * a + b + k) * .6 + np.sin(t * a * 1.9 + b * 2 + k) * .4
    return np.array([f(.9, 0) * .9, f(1.7, 1) * .7, f(.7, 2) * .7, f(1.7, 1.5) * .008]) * amt


def firelight(t, size=1., heat=1.):
    fl = 1 + .13 * np.sin(t * 11.3) + .09 * np.sin(t * 17.9 + 1) + .08 * np.sin(t * 29.1 + 2)
    p = CAMP + [0, .50, 0]
    j = np.array([np.sin(t * 13), np.sin(t * 9 + 1), np.sin(t * 15 + 2)]) * .02
    return dict(lpos=p + j, lfix=p, lcol=np.array([1., .43, .13]) * 1.25 * fl * size * heat, lrad=18., fire=CAMP + [0, .04, 0], firesize=.70 * size ** .5, melt=1.0)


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
    return np.column_stack([p, p - [0, .006, 0], rng.uniform(.0015, .0035, n), k * .8, k * .30, k * .05, np.full(n, 1.5), np.zeros(n)])


def smoke(pos, t, n=46, dark=.5, rise=1.5, spread=.55, light=(.5, .48, .5)):
    rng = np.random.default_rng(8)
    u = ((t * .16 + rng.random(n)) % 1)
    p = np.asarray(pos) + np.stack([u * 1.4 + (rng.random(n) - .5) * spread * (.4 + u), u * 5 * rise, (rng.random(n) - .5) * spread * (.4 + u)], 1)
    r = .16 + u * .75
    al = np.sin(np.pi * np.clip(u * 1.05, 0, 1)) ** .8 * .16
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
    if name == "wood":
        return [G.bundle().moved(G.rot(4, 0, 3), [0, -.215 + s, .40]), G.hand(-1, [-.20, -.27 + s, .36], [.75, .10, .75], up=(-.2, -.9, .3), curl=.55), G.hand(1, [.20, -.27 + s, .36], [-.75, .10, .75], up=(.2, -.9, .3), curl=.55)]
    if name == "spear":
        pole = G.capped([[.19, -.55, .10], [.12, -.16, .50], [.02, .20, 1.15]], [.015, .0145, .012], np.ones(3) * .9, G.BARK, 10)
        return [pole, G.knife().moved(G.axes([-.10, .36, .65]), [.02, .21, 1.16]), G.hand(1, [.175, -.20 + s, .44], [-.75, .35, .30], up=(.35, .65, -.7), curl=.9, thumb=.9)]
    if name == "torch":
        return [G.capped([[.20, -.38, .32], [.17, -.18, .44]], [.017, .021], G.hexc("#2A2C30"), G.METAL, 16), G.hand(1, [.225, -.255, .36], [-.7, .5, .35], up=(.5, .5, -.7), curl=.92, thumb=.9)]
    return []


# ---------------------------------------------------------------- the beats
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


def campfire(W, t, L, look_to=None, warm=True, size=1., dist=1.55, yaw=0., lift=(0., 0.), **o):
    """Sit by the fire and warm the hands."""
    s = sway(t, .9, 1)
    p = CAMP + np.array([-np.sin(np.radians(yaw)) * dist, .98 + s[3], -np.cos(np.radians(yaw)) * dist])
    k = ease(t, L * .35, L * .85)
    cam = dict(pos=p, ypr=(yaw + s[0], -13 + s[1] + lift[0] + (lift[1] - lift[0]) * k, s[2]), fov=74)
    held = []
    if warm:
        r = ease(t, .1, 1.1) * (1 - ease(t, L * .62, L * .62 + .8) * (1 if lift[1] > 10 else 0))
        w = .018 * np.sin(t * 2.6)
        for sd in (-1, 1):
            held.append(G.hand(sd, [sd * (.115 + w * .5), -.44 + .255 * r + w * sd * .4, .43], [-sd * .10, .80, .62], up=(-sd * .15, .62, -.9), curl=.08 + .10 * bump(t, 1.5, 3.2), thumb=.2))
    return cam, held, [], [embers(t, 80, size)], firelight(t, size), {}


def watch(W, t, L, who="eyes", n=3, near=(9., 6.), pos=None, yaw=(0, 0), fire=True, item=None, height=1.15, **o):
    """Something is out there. who: 'eyes' appear in the dark, 'wolf' walks in."""
    s = sway(t, 1.5, 3)
    p = (CAMP + np.array([0, height, -1.75])) if pos is None else W.at(pos[0], pos[1], height)
    k = ease(t, 0, L)
    base = 180 if fire and pos is None else 0      # turn away from the fire, towards the dark
    cam = dict(pos=p + [0, s[3], 0], ypr=(base + yaw[0] + (yaw[1] - yaw[0]) * k + s[0] * 1.4, 0 + s[1], s[2]), fov=70)
    out = []
    d = np.array([np.sin(np.radians(base)), 0, np.cos(np.radians(base))])
    r = np.array([d[2], 0, -d[0]])
    for i in range(n):
        t0 = .5 + i * min(.85, (L - 1.5) / max(n, 1))
        if t < t0:
            continue
        spread = [.25, -1.15, 1.35, -.5, 1.0, -1.6, .6][i % 7]
        a = near[0] + (near[1] - near[0]) * ease(t, t0, L) + [0, 1.1, .6, 2, 1.6, 3, 2.6][i % 7]
        q = W.at(spread * (d[2] or 1), (p + d * a)[2], 0 if who == "wolf" else -.12)
        face = np.degrees(np.arctan2(*(p - q)[[0, 2]]))
        R = G.rot(face + (0 if who == "eyes" else (34 if i % 2 else -34)))
        blink = 0 if bump(t, t0 + 1.1 + i * .4, t0 + 1.28 + i * .4) > .3 else 1
        out.append(G.eyes(1.7 * blink * round(ease(t, t0, t0 + .25), 1) + .002, size=.016 if who == "wolf" else .024).moved(R, q))
        if who == "wolf":
            out.append(G.wolf(int(t * 2.4 + i) % 3).moved(R, q))
    look = firelight(t, .8) if fire else {}
    held = held_item(item, t) if item else []
    return cam, held, out, [embers(t, 40)] if fire else [], look, dict(red=.16 * ease(t, L * .5, L))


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


def stream(W, t, L, drink=True, **o):
    """Kneel at the water. The world needs stream=<z position>."""
    s, k = sway(t, .9, 7), ease(t, .2, 1.8)
    z = W.stream - 2.35
    p = W.at(0, z, 1.45 - .72 * k + s[3])
    up = ease(t, L * .55, L * .8)
    held = []
    if drink:
        for sd in (-1, 1):
            held.append(G.hand(sd, [sd * .062, -.40 + .10 * ease(t, 1, 2) + .16 * up, .47 - .08 * up], [-sd * .30, .18 + .3 * up, .9], up=(-sd * .55, -.8, .25), curl=.42, thumb=.1))
    return dict(pos=p, ypr=(s[0], -14 - 22 * k + 14 * up + s[1], s[2]), fov=74), held, [], [], {}, {}


BEATS = dict(wake=wake, walk=walk, strike=strike, campfire=campfire, watch=watch, sky=sky, shelter=shelter, stream=stream)


def frame(W, scene, t, film_t):
    """Run one beat and add light, weather and the moving air around it."""
    o = {k: v for k, v in scene.items() if k not in ("beat", "len", "caps", "light", "weather", "add", "clock", "temp", "sfx", "smoke", "look")}
    cam, held, world, parts, look, post = BEATS[scene["beat"]](W, t, scene["len"], **o)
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
        parts.append(smoke(scene["smoke"], film_t, light=np.asarray(st["ambup"]) * 1.1 + np.asarray(st["suncol"]) * .08))
    R = G.rot(*cam["ypr"])
    mesh = G.join([m.moved(R, cam["pos"]) for m in held] + world) if held or world else None
    if post.pop("blurmore", 0):
        pass
    return st, mesh, np.concatenate(parts) if parts else None, post
