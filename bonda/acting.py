"""Turns one shot of the script into camera, people and things for any moment."""
import re
import numpy as np
import chars as C
import house as H
from shapes import join, rot

HEAD = dict(nanna=1.475, bujji=.80, amma=1.425, bonda=.50)
SMOOTH_MOOD = .13


def ease(t, a, b):
    x = np.clip((t - a) / max(b - a, 1e-6), 0, 1)
    return x * x * (3 - 2 * x)


def when(s, v):
    """1.2 = seconds into the shot. "L0" = when line 0 starts, "E0" = when it ends, "L1+.4", "E0-.2"."""
    if not isinstance(v, str):
        return float(v)
    m = re.fullmatch(r"([LE])(\d+)([+-][\d.]+)?", v.replace(" ", ""))
    if not m:
        raise SystemExit(f"bad time {v!r}: use seconds, 'L0+.3' or 'E0'")
    q = s["said"][int(m[2])]
    return (q["at"] if m[1] == "L" else q["at"] + len(q["y"]) / 22050) + float(m[3] or 0)


def is_line(v):
    """A list of (time, value) pairs."""
    return isinstance(v, list)


def prepare(ep):
    """Carry everybody's state from shot to shot, and turn all times into seconds."""
    state, things, room, light = {}, {}, "kitchen", "morning"
    for s in ep["shots"]:
        room, light = s.setdefault("room", room), s.setdefault("light", light)
        things = {k: v for k, v in {**things, **s.get("things", {})}.items() if v}
        s["put"] = dict(things)
        if s.get("clear"):
            state = {}
        for n, new in s.get("people", {}).items():
            if new is None:
                state.pop(n, None)
                continue
            if n not in C.SPEC:
                raise SystemExit(f"unknown person {n!r}")
            state[n] = {**dict(pos=(0, 0, 0), yaw=0, mood="neutral", arms="down", hold=None, hold2=None, look=None, shake=0, hop=[]), **state.get(n, {}), **new}
        s["who"] = {}
        for n, a in state.items():
            s["who"][n] = {k: [(when(s, t), x) for t, x in v] if is_line(v) and k != "hop" else [when(s, t) for t in v] if k == "hop" else v for k, v in a.items()}
        for n, a in list(state.items()):                    # what the next shot starts with
            state[n] = {**{k: v[-1][1] if is_line(v) and k != "hop" else v for k, v in a.items()}, "hop": [], "shake": 0}
        for k in ("sfx", "emote", "punch"):
            s[k] = [((when(s, q[0]),) + tuple(q[1:])) if isinstance(q, tuple) else when(s, q) for q in s.get(k, [])]
    return ep


def value(v, t):
    if not is_line(v):
        return v
    out = v[0][1]
    for a, x in v:
        if t >= a:
            out = x
    return out


def blend(v, t):
    """(old, new, mix) for poses."""
    if not is_line(v):
        return v, v, 0.
    old = new = v[0][1]
    k = 1.
    for a, x in v[1:]:
        if t >= a:
            old, new, k = new, x, ease(t, a, a + SMOOTH_MOOD * 1.4)
    return old, new, k


def place(a, t):
    """Position, walking phase and direction."""
    v = a["pos"]
    if not is_line(v):
        return np.array(v, float), 0., None
    ts, ps = np.array([q[0] for q in v]), np.array([q[1] for q in v], float)
    p = np.array([np.interp(t, ts, ps[:, i]) for i in range(3)])
    q = np.array([np.interp(t + .03, ts, ps[:, i]) for i in range(3)])
    d = q - p
    if np.hypot(d[0], d[2]) < 1e-4:
        return p, 0., None
    gone = sum(np.linalg.norm(np.array([np.interp(b, ts, ps[:, i]) - np.interp(c, ts, ps[:, i]) for i in (0, 2)])) for b, c in zip(np.linspace(0, t, 40)[1:], np.linspace(0, t, 40)[:-1]))
    return p, .2 + gone * 11, np.degrees(np.arctan2(-d[0], -d[2]))


def mouth_at(s, n, t):
    """Mouth opening and width, and how strongly this person is talking."""
    for q in s["said"]:
        if q["who"] == n and not q["off"]:
            x = t - q["at"]
            m = q["mouth"]
            if m[0][0] - .05 <= x <= m[-1][1] + .12:
                c = [(a + b) / 2 for a, b, *_ in m]
                k = [np.interp([x - .02, x, x + .02], c, [z[i] for z in m], left=0 if i == 2 else 1, right=0 if i == 2 else 1).mean() for i in (2, 3)]
                return (float(k[0]), float(k[1])), float(np.clip(min(x + .05, m[-1][1] + .12 - x) * 6, 0, 1))
    return (0., 1.), 0.


def talker(s, t):
    for q in s["said"]:
        if q["at"] - .15 <= t <= q["at"] + len(q["y"]) / 22050:
            return q["who"]


def camera(s, t):
    kind, *more = s["cam"] if isinstance(s["cam"], tuple) else (s["cam"],)
    L = s["len"]
    near = 1 - .05 * t / max(L, .1)
    if kind == "wide":
        pos, aim, fov = np.array([.12, 1.16, -2.25]), np.array([.10, .90, .8]), 51
    elif kind == "at":                                       # ("at", (x, y, z), distance)
        aim = np.array(more[0], float)
        pos, fov = aim + np.array([.05, .35, -1.]) * (more[1] if len(more) > 1 else 1.), 40
    elif kind == "free":                                     # ("free", camera position, look at, fov)
        pos, aim, fov = np.array(more[0], float), np.array(more[1], float), more[2]
    else:
        ps, faces = [], []
        for n in more:
            if n not in s["who"]:
                raise SystemExit(f"the camera wants {n}, who is not in this shot")
            a = s["who"][n]
            p, _, w = place(a, t)
            ps.append(p + [0, HEAD[n], 0])
            y = value(a["yaw"], t)
            faces.append(y if w is None or kind != "follow" else w)
        ps = np.array(ps)
        if kind in ("close", "big", "low", "body", "follow"):
            y = np.radians(faces[0] * .6)
            d, fov = dict(close=(1.55, 35), big=(1.05, 33), low=(1.45, 38), body=(2.1, 46), follow=(2.3, 44))[kind]
            k = dict(nanna=1.05, bujji=.95, amma=1., bonda=.98)[more[0]]
            aim = ps[0] - [0, dict(close=.11, big=.06, low=.06, body=.42, follow=.40)[kind] * (1 if more[0] in ("nanna", "amma") else .8), 0]
            pos = aim + np.array([-np.sin(y), dict(close=.05, big=.02, low=-.30, body=.12, follow=.1)[kind], -np.cos(y)]) * d * k
        elif kind == "two":
            aim = ps.mean(0)
            aim[1] = ps[:, 1].mean() - .10
            sep = np.ptp(ps[:, 0]) + .62
            hi = np.ptp(ps[:, 1]) + .75
            d = 2.15
            pos = aim + [0, .10, -d + (ps[:, 2].min() - aim[2])]
            fov = 2 * np.degrees(np.arctan(max(sep / .5625, hi) / 2 / d))
        else:
            raise SystemExit(f"unknown camera {kind!r}")
    pos = aim + (pos - aim) * near
    pos[2] = max(pos[2], -3.05)
    for p in s["punch"]:                                     # snap zoom
        fov = fov * (1 - .22 * ease(t, p, p + .10) * (1 if s.get("hold_zoom", True) else 1 - ease(t, p + .5, p + .8)))
    sh = np.array([np.sin(t * 1.1 + L), np.sin(t * .83 + 2 * L), 0]) * .006
    for a, *q in s["sfx"]:
        if q[0] in ("thud", "slam", "boom"):
            sh += np.array([np.sin(t * 70), np.cos(t * 83), 0]) * .022 * np.exp(-max(t - a, 0) * 9) * (t >= a)
    d = aim - pos
    return dict(pos=pos + sh, ypr=(np.degrees(np.arctan2(d[0], d[2])), np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2]))), 0), fov=fov), aim


def moment(s, t, clock):
    """Everything that moves, at time t of this shot. clock = time in the whole film."""
    cam, aim = camera(s, t)
    fwd = rot(*cam["ypr"])[:, 2]
    far = (aim - cam["pos"]) @ fwd
    solo = isinstance(s["cam"], tuple) and s["cam"][0] in ("close", "big", "low")
    now, ms = talker(s, t), []
    for n, a in s["who"].items():
        p, walk, way = place(a, t)
        ahead = (p + [0, HEAD[n], 0] - cam["pos"]) @ fwd
        if ahead < .35 or (solo and n != s["cam"][1] and ahead < far - .12):
            continue                                         # would block the view
        yaw = value(a["yaw"], t) if way is None else way
        o, m, k = blend(a["mood"], t)
        oa, na, ka = blend(a["arms"], t)
        mouth, talk = mouth_at(s, n, t)
        gape = dict(shock=.55, scared=.12, pain=.10)
        idle = (gape.get(o, 0) * (1 - k) + gape.get(m, 0) * k) * (1 - talk)
        mouth = (max(mouth[0], idle), mouth[1] if talk > .3 else .8 if idle > .3 else 1.05)
        look = value(a["look"], t)
        if look is None:                                     # look at whoever talks, or at the last person who did
            look = now if now and now != n else "cam"
        if isinstance(look, str):
            if look == "cam":
                e = cam["pos"]
            elif look in s["who"]:
                e = place(s["who"][look], t)[0] + [0, HEAD[look], 0]
            else:
                e = p + [0, HEAD[n], -1]
            d = (e - p - [0, HEAD[n], 0]) @ rot(yaw)
            tx, ty = np.degrees(np.arctan2(d[0], -d[2])), np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2])))
        else:
            tx, ty = look[0] * 45, look[1] * 30
        tx, ty = np.clip(tx, -75, 75), np.clip(ty, -38, 38)
        head = (-tx * .42, ty * .40, 0)
        eyes = (np.clip(tx * .58 / 30, -1, 1), np.clip(ty * .6 / 20, -1, 1))
        y, sq = 0., 0.
        jumps = list(a["hop"]) + ([q[0] for q in a["mood"] if q[1] == "shock"][:3] if is_line(a["mood"]) else [])
        for h in jumps:
            u = (t - h) / .36
            if 0 <= u <= 1:
                y += .10 * 4 * u * (1 - u) * (1.0 if n != "bonda" else .7)
            sq += .8 * np.exp(-((t - h - .42) / .07) ** 2) - .5 * np.exp(-((t - h - .14) / .09) ** 2)
        ms.append(C.person(n, clock, p + [0, y, 0], yaw, C.mix_mood(o, m, k) if is_line(a["mood"]) else m, mouth, eyes, head, oa, na, ka, walk, sq,
                           talk=talk, shake=value(a["shake"], t), rice=bool(value(a.get("rice", False), t)), hold=H.thing(value(a["hold"], t)) if value(a["hold"], t) else None, hold2=H.thing(value(a["hold2"], t)) if value(a["hold2"], t) else None))
    for k, (name, pos, *yaw) in s["put"].items():
        if solo and (np.array(pos) - cam["pos"]) @ fwd < far - .05 and not s.get("end"):
            continue                                         # would hide the face
        ms.append(H.thing(name).moved(rot(yaw[0] if yaw else 0), pos))
    cam["focus"], cam["focusfull"] = far, far + (2.6 if solo else 9)
    cam["blur"] = .0055 if solo else .002
    return cam, join(ms) if ms else None
