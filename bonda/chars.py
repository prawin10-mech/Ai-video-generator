"""The family. Each person is built from smooth shapes and posed fresh for every frame.

They stand at the origin and face -z, towards the camera.
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from shapes import (COTTON, FURM, GLASSY, GLOW, METAL, SKIN, SMOOTH, Mesh, _cap, _smin, ball, box, grid, hexc, join, rot, solid, tube, unit)

SKIN_D, SKIN_A, SKIN_B = hexc("#AB7650"), hexc("#C08D68"), hexc("#C08A63")
HAIR, WHITE, LIP = hexc("#17120F"), hexc("#F6F2EA"), hexc("#A8483E")
FURC, BELLY, PATCH = hexc("#EADBC2"), hexc("#FBF5EA"), hexc("#6B4A36")


def ell(P, c, r):
    """Distance to an egg shape."""
    q = (P - np.asarray(c)) / np.asarray(r)
    k = np.linalg.norm(q, axis=-1)
    return (k - 1) * np.min(r) * .5 + (k - 1) * np.linalg.norm(P - np.asarray(c), axis=-1) / np.maximum(k, 1e-6) * .5


def paint_fine(m, paint, levels=3):
    """Colour every triangle; where two colours meet, split triangles so the edge is clean."""
    V, N = m.V.astype(float), m.N.astype(float)
    done = []
    for lv in range(levels + 1):
        c = np.stack([paint(V[:, i] * .98 + V.mean(1) * .02)[0] for i in range(3)], 1)
        edge = (np.abs(c - c[:, :1]).max((1, 2)) > .004) if lv < levels else np.zeros(len(V), bool)
        done.append((V[~edge], N[~edge]))
        if not edge.any():
            break
        a, b = V[edge], N[edge]
        ma, mb = (a + a[:, [1, 2, 0]]) / 2, unit(b + b[:, [1, 2, 0]])
        V = np.concatenate([np.stack([a[:, 0], ma[:, 0], ma[:, 2]], 1), np.stack([ma[:, 0], a[:, 1], ma[:, 1]], 1), np.stack([ma[:, 2], ma[:, 1], a[:, 2]], 1), ma])
        N = np.concatenate([np.stack([b[:, 0], mb[:, 0], mb[:, 2]], 1), np.stack([mb[:, 0], b[:, 1], mb[:, 1]], 1), np.stack([mb[:, 2], mb[:, 1], b[:, 2]], 1), mb])
    V, N = np.concatenate([d[0] for d in done]), np.concatenate([d[1] for d in done])
    K, M = paint(V.mean(1))
    return Mesh(V, N, K, M)


def sculpt(parts, lo, hi, step=.012, k=.03, over=None):
    """parts: (distance function, colour, material). Blends them into one skin and colours each area.

    over(P, K, M) can repaint places, for stripes and collars.
    """
    def f(P):
        d = parts[0][0](P)
        for p in parts[1:]:
            d = _smin(d, p[0](P), p[3] if len(p) > 3 else k)
        return d
    cols, mats = np.array([p[1] for p in parts], float), np.array([p[2] for p in parts])

    def paint(P):
        i = np.stack([p[0](P) for p in parts], -1).argmin(1)
        K, M = cols[i], mats[i].copy()
        return over(P, K, M) if over else (K, M)
    m = paint_fine(solid(f, lo, hi, step, (1, 1, 1), SKIN), paint)
    m.f = f
    return m


def where(c, a, b):
    return np.where(c[:, None], a, b)


class Face:
    """The front of a head. Flat features are laid onto its real surface."""

    def __init__(self, c, r, f=None):
        self.c, self.r = np.array(c, float), np.array(r, float)
        self.h = None
        if f is not None:                       # walk from the camera side until the skin is reached
            self.g = np.linspace(-.24, .24, 121)
            X, Y = np.meshgrid(self.g, self.g, indexing="ij")
            z = np.full(X.shape, -.30)
            for _ in range(60):
                z = np.minimum(z + np.clip(f(np.stack([X, Y, z], -1)), -.01, .05) * .8, .05)
            self.h = z

    def z(self, x, y, up=.004):
        q = 1 - ((x - self.c[0]) / self.r[0]) ** 2 - ((y - self.c[1]) / self.r[1]) ** 2
        z = self.c[2] - self.r[2] * np.sqrt(np.clip(q, .02, 1))
        if self.h is not None:
            sh = np.shape(x)
            z = map_coordinates(self.h, [(np.atleast_1d(x) + .24) / .48 * 120, (np.atleast_1d(y) + .24) / .48 * 120], order=1, mode="nearest").reshape(sh)
        return z - up

    def patch(self, x, y, col, mat=SMOOTH, up=.004, bulge=0.):
        """Fill a closed outline (arrays x, y) on the face."""
        cx, cy = x.mean(), y.mean()
        s = np.linspace(0, 1, 7)[:, None]
        X, Y = cx + (x - cx) * s, cy + (y - cy) * s
        V = np.stack([X, Y, self.z(X, Y, up) - bulge * (1 - s ** 2)], -1)
        n = unit((V - self.c) / self.r ** 2)
        return grid(V, n, col, mat)

    def line(self, pts, w, col, mat=SMOOTH, up=.002):
        p = np.asarray(pts, float)
        return tube(np.column_stack([p, self.z(p[:, 0], p[:, 1], up)]), np.asarray(w) * np.sin(np.linspace(.35, np.pi - .35, len(p))) ** .5, col, mat, 8)


MOODS = dict(  # brow lift, brow tilt (inner end down), smile, eye open, mouth width
    neutral=(0, 0, .25, 1., 1.), happy=(.35, -.1, 1., .92, 1.15), angry=(-.35, .9, -.8, .9, 1.05), shock=(1.1, -.2, -.2, 1.28, .75), sad=(.25, -.9, -.9, .82, .9),
    smug=(.15, .25, .75, .55, 1.), scared=(.9, -.9, -.6, 1.25, 1.1), lazy=(-.1, 0, .2, .48, 1.), pain=(-.1, -.8, -1., .30, 1.2), sly=(.1, .55, .8, .62, 1.1))


def mix_mood(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(MOODS[a], MOODS[b]))


def features(F, S, mood, mouth, look, blink, skin, brow_w, eye=(.062, .02, .040, .050), my=-.075, brow_y=.085, iris="#3A2113", lip=LIP, lash=False, brow_col=HAIR, mw=.052):
    """Eyes, brows and mouth. mouth = (open, width), look = (x, y)."""
    lift, tilt, smile, wide, mwide = mood
    ex, ey, rx, ry = eye
    out = []
    ry2 = ry * min(wide, 1.3)
    for s in (-1, 1):
        cx, cy = s * ex, F.c[1] + ey
        z = F.z(cx, cy, -.018)
        c = np.array([cx, cy, z])
        r = np.array([rx, ry2 if wide > 1 else ry, .030])
        out.append(ball(c, r, WHITE * .95, GLASSY, 16))
        gx, gy = np.clip(look[0], -1, 1) * .42, np.clip(look[1], -1, 1) * .36
        for rad, col, mt, d in ((.60, hexc(iris), SMOOTH, .90), (.34, hexc("#070505"), SMOOTH, .985)):
            t = np.linspace(0, 2 * np.pi, 25)
            k = np.linspace(0, 1, 5)[:, None]
            u, v = (gx + rad * k * np.cos(t)), (gy + rad * k * np.sin(t) * rx / r[1])
            q = np.sqrt(np.clip(1 - u ** 2 - v ** 2, .01, 1))
            V = c + np.stack([u * r[0], v * r[1], -q * r[2] - .0008 - (1 - d) * .0 - (.0008 if rad < .5 else 0)], -1)
            out.append(grid(V, np.tile([0., 0, -1], V.shape[:2] + (1,)), col, mt))
        shut = np.clip(1 - min(wide, 1.) * (1 - blink), 0, 1)
        if shut < .62:
            out.append(ball(c + [gx * r[0] - .24 * r[0], gy * r[1] + .30 * r[1], -r[2] * .93], [rx * .13, rx * .13, .003], np.array([1.6, 1.6, 1.6]), GLOW, 6))
        # upper lid slides down over the eye
        if shut > .10:
            a, b = np.meshgrid(np.linspace(0, np.pi * (.06 + .74 * shut), 10), np.linspace(-np.pi, 0, 22), indexing="ij")
            n = np.stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)], -1)
            tl = rot(0, 0, 0)
            out.append(grid(c + n * r * [1.05, 1.05, 1.10], unit(n / r) , skin * .93, SKIN))
            e = n[-1] * r * [1.06, 1.06, 1.13]
            out.append(tube(c + e, np.full(len(e), .0042 if not lash else .0056), HAIR, SMOOTH, 6))
        elif lash:
            b = np.linspace(-np.pi + .1, -.1, 16)
            e = np.stack([np.cos(b) * .98, np.sin(-b) * .72 + .06, np.sin(b) * .75], 1) * r
            out.append(tube(c + e, np.full(16, .0045), HAIR, SMOOTH, 6))
        bx = np.linspace(-.9, .9, 9) * rx * 1.05
        by = brow_y + lift * .022 - tilt * .020 * (-s * np.linspace(-1, 1, 9)) * -1 * -1 + (1 - np.linspace(-1, 1, 9) ** 2) * .008
        out.append(F.line(np.stack([cx + bx, F.c[1] + by], 1), np.full(9, brow_w), brow_col, FURM, .004))
    # mouth
    op, wi = mouth
    w = mw * mwide * (1 + (wi - 1) * min(op * 2.2, 1) * .75) * (1 + .12 * max(smile, 0))
    y0 = F.c[1] + my
    t = np.linspace(-1, 1, 15)
    curve = smile * .020 * (t ** 2 - .45)
    if op < .07:
        out.append(F.line(np.stack([t * w, y0 + curve], 1), np.full(15, .0062), lip * .75, SKIN, .003))
    else:
        h = .010 + .050 * op
        up, dn = y0 + curve + h * .30 * np.sqrt(np.clip(1 - t ** 2, 0, 1)), y0 + curve - h * np.sqrt(np.clip(1 - t ** 2, 0, 1))
        X, Y = np.r_[t * w, t[::-1] * w], np.r_[up, dn[::-1]]
        out.append(F.patch(X * 1.13, (Y - Y.mean()) * 1.16 + Y.mean(), lip, SKIN, .003))
        out.append(F.patch(X, Y, hexc("#3A0D10"), SMOOTH, .0065))
        th = min(h * .42, .013)
        tx = t * w * .80
        out.append(F.patch(np.r_[tx, tx[::-1]], np.r_[np.interp(tx, t * w, up) - .001, np.interp(tx, t * w, up)[::-1] - th * np.sqrt(np.clip(1 - t[::-1] ** 4, .02, 1))], WHITE * .95, SMOOTH, .0085))
        if op > .3:
            a = np.linspace(0, 6.283, 20)
            out.append(F.patch(np.cos(a) * w * .52, dn.min() + h * .24 + np.sin(a) * h * .26, hexc("#D8606A"), SKIN, .0088))
    return out


def arm(sh, hand, side, r, skin, sleeve=None, bend=.10, open_=1., point=False, bangles=0, reach=.46, mat=SKIN, hold=None):
    """Shoulder to hand, with an elbow, a round hand and stubby fingers."""
    sh, h = np.asarray(sh, float), np.asarray(hand, float)
    d = h - sh
    L = np.linalg.norm(d)
    if L > reach:
        h = sh + d / L * reach
        L = reach
    out_ = np.array([side * 1., -.55, .35])
    out_ = out_ - unit(d) * (out_ @ unit(d))
    el = (sh + h) / 2 + unit(out_) * np.sqrt(max((reach / 2) ** 2 - (L / 2) ** 2, 0) + bend ** 2 * .05)
    s = np.linspace(0, 1, 13)[:, None]
    c = (1 - s) ** 2 * sh + 2 * s * (1 - s) * (el * 1.55 - (sh + h) * .275) + s * s * h
    rad = np.interp(s[:, 0], [0, .5, 1], [r * 1.10, r, r * .80])
    out = [tube(c, rad, skin, mat, 14), ball(c[0], r * 1.10, skin, mat, 14)]
    if sleeve is not None:
        n = sleeve[1]
        out.append(tube(c[:n], np.interp(np.arange(n), [0, n - 1], [r * 1.42, r * 1.62]), sleeve[0], COTTON, 16))
        out.append(ball(c[0], r * 1.42, sleeve[0], COTTON, 10))
    f = unit(c[-1] - c[-2])
    out.append(ball(c[-1] + f * r * .6, [r * 1.12, r * 1.12, r * 1.12], skin, mat, 12))
    R = np.stack([unit(np.cross([0, 0, -1.], f) + 1e-6), f, np.cross(unit(np.cross([0, 0, -1.], f) + 1e-6), f)], 1)
    for i, a in enumerate((-.55, -.18, .18, .55)):
        k = (.35 if point and i != 1 else 1.) * open_ + .15
        b = c[-1] + f * r * .9 + R @ np.array([np.sin(a) * r * 1.1, 0, 0])
        e = b + R @ np.array([np.sin(a) * r * .9, r * 1.35, 0]) * k * (1.25 if point and i == 1 else 1)
        out.append(tube([b, (b + e) / 2, e], [r * .36, r * .36, r * .28], skin, mat, 8))
        out.append(ball(e, r * .29, skin, mat, 6))
    th = c[-1] + R @ np.array([-side * r * .9, r * .45, 0])
    te = th + R @ np.array([-side * r * .75, r * .75, 0]) * (.5 + .5 * open_)
    out += [tube([c[-1], th, te], [r * .4, r * .4, r * .3], skin, mat, 8), ball(te, r * .30, skin, mat, 6)]
    for i in range(bangles):
        q = c[-3] * (1 - i * .25) + c[-4] * i * .25
        g = tube([q - f * .003, q + f * .003], [r * 1.12, r * 1.12], hexc(["#E8B23A", "#C2263B", "#2C8A4E"][i % 3]), METAL if i % 3 == 0 else SMOOTH, 18)
        out.append(g)
    if hold is not None:
        B = np.stack([np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.])], 1)
        out.append(hold.moved(B, c[-1] + f * r * 1.6 + np.array([0, 0, -r * 1.1])))
    return out


def leg(hip, foot, r, skin, side):
    m = (np.asarray(hip) + foot) / 2 + [0, 0, -.02]
    out = [tube([hip, m, foot], [r * 1.1, r, r * .8], skin, SKIN, 12), ball(np.asarray(foot) + [0, .012, -.035], [r * .9, .028, r * 1.65], skin, SKIN, 10)]
    out.append(tube([np.asarray(foot) + [-.02, .03, -.06], np.asarray(foot) + [0, .042, -.035], np.asarray(foot) + [.02, .03, -.06]], [.007, .007, .007], hexc("#2B4F8C"), SMOOTH, 6))
    out.append(box([r * 1.9, .012, r * 3.4], hexc("#2B4F8C"), SMOOTH, .4).moved(t=np.asarray(foot) + [0, -.012, -.035]))
    return out


# ---------------------------------------------------------------- bodies that never change (built once)
@lru_cache(8)
def nanna_parts():
    head = sculpt([(lambda P: ell(P, (0, 0, 0), (.150, .178, .150)), SKIN_D, SKIN), (lambda P: ell(P, (0, -.095, -.025), (.112, .080, .105)), SKIN_D, SKIN, .05),
                   (lambda P: ell(P, (0, -.018, -.158), (.030, .034, .036)), SKIN_D * .97, SKIN, .02), (lambda P: ell(P, (-.155, -.01, .01), (.022, .040, .026)), SKIN_D, SKIN, .012), (lambda P: ell(P, (.155, -.01, .01), (.022, .040, .026)), SKIN_D, SKIN, .012),
                   (lambda P: _cap(P, (0, -.14, .02), (0, -.24, .03), .062, .070), SKIN_D, SKIN, .03)], (-.20, -.26, -.21), (.20, .20, .19), .0085)
    F = Face((0, 0, 0), (.150, .178, .150), head.f)
    h = lambda P: np.maximum(np.minimum(ell(P, (0, .035, .022), (.166, .170, .158)), 9), -(np.minimum(P[..., 1] - .040 - .33 * np.maximum(-P[..., 2] - .02, 0) * 2.15 - .02 * np.cos(P[..., 0] * 22), .3)))
    hair = solid(lambda P: h(P) + .0035 * np.sin(P[..., 0] * 150 + P[..., 1] * 40), (-.19, -.02, -.19), (.19, .23, .20), .0075, HAIR, FURM)
    must = solid(lambda P: _smin(ell(P, (-.030, -.058, -.158), (.042, .017, .020)), ell(P, (.030, -.058, -.158), (.042, .017, .020)), .008) + 0 * P[..., 0], (-.10, -.10, -.20), (.10, -.02, -.12), .0045, HAIR, FURM)
    tips = join([tube([[s * .058, -.056, -.150], [s * .078, -.052, -.140], [s * .092, -.036, -.132]], [.012, .009, .002], HAIR, FURM, 8) for s in (-1, 1)])
    shirt = hexc("#F1EEE6")

    def vest(c, K, M):
        neck = (np.hypot(c[:, 0] / .085, (c[:, 1] - 1.27) / .13) < 1) & (c[:, 2] < .02) | (np.abs(c[:, 0]) > .118 + .25 * np.clip(1.16 - c[:, 1], 0, 1)) & (c[:, 1] > 1.10)
        return where(neck, SKIN_D, K), np.where(neck, SKIN, M)
    body = sculpt([(lambda P: ell(P, (0, .95, -.035), (.200, .185, .180)), shirt, COTTON), (lambda P: ell(P, (0, 1.13, 0), (.175, .150, .120)), shirt, COTTON, .06), (lambda P: _cap(P, (-.165, 1.215, 0), (.165, 1.215, 0), .058), SKIN_D, SKIN, .03)],
                  (-.27, .74, -.26), (.27, 1.33, .20), .012, over=vest)
    a, y = np.meshgrid(np.linspace(0, 2 * np.pi, 73), np.linspace(.10, .90, 40), indexing="ij")
    r = np.interp(y, [.10, .5, .80, .90], [.205, .185, .198, .200]) * (1 + .035 * np.sin(a * 7 + y * 5) * np.interp(y, [.1, .9], [1, .2]))
    V = np.stack([r * np.cos(a), y, r * .86 * np.sin(a) - .015], -1)
    lungi = grid(V, unit(np.stack([np.cos(a), 0 * a, np.sin(a)], -1)), (1, 1, 1), COTTON)
    base, st, wh = hexc("#2F5FA8"), hexc("#17305E"), hexc("#E7E2D2")

    def checks(c):
        u, v = np.arctan2(c[:, 2] + .015, c[:, 0]) * 9 / np.pi, c[:, 1] * 15
        fu, fv = np.abs(u - np.round(u)), np.abs(v - np.round(v))
        k = where((np.floor(u + .5) + 99) % 2 == 0, base, base * .72 + st * .3)
        k = where((fu < .10) | (fv < .10), wh, k)
        return where(c[:, 1] < .145, hexc("#8E2F2A"), k), np.full(len(c), COTTON)
    lungi = paint_fine(lungi, checks, 2)
    knot = join([ball([.02, .885, -.185], [.045, .028, .025], base * .8, COTTON, 10), tube([[.02, .88, -.195], [.03, .80, -.215], [.035, .72, -.205]], [.02, .024, .010], base * .85, COTTON, 10)])
    return F, join([head, hair, must, tips]), join([body, lungi, knot])


@lru_cache(8)
def bujji_parts():
    head = sculpt([(lambda P: ell(P, (0, 0, 0), (.165, .160, .150)), SKIN_B, SKIN), (lambda P: ell(P, (-.085, -.055, -.080), (.070, .060, .062)), SKIN_B, SKIN, .05), (lambda P: ell(P, (.085, -.055, -.080), (.070, .060, .062)), SKIN_B, SKIN, .05),
                   (lambda P: ell(P, (0, -.020, -.152), (.020, .018, .018)), SKIN_B * .97, SKIN, .015), (lambda P: ell(P, (-.168, -.01, .01), (.022, .036, .026)), SKIN_B, SKIN, .012), (lambda P: ell(P, (.168, -.01, .01), (.022, .036, .026)), SKIN_B, SKIN, .012),
                   (lambda P: _cap(P, (0, -.12, .02), (0, -.20, .02), .045), SKIN_B, SKIN, .03)], (-.22, -.24, -.20), (.22, .18, .19), .0085)
    F = Face((0, 0, 0), (.165, .160, .150), head.f)
    c = head.V.mean(1)
    blush = np.exp(-(((np.abs(c[:, 0]) - .098) / .038) ** 2 + ((c[:, 1] + .058) / .028) ** 2)) * (c[:, 2] < -.04)
    head.K = (head.K * (1 - .35 * blush[:, None]) + hexc("#E0604A") * .35 * blush[:, None]).astype(np.float32)
    h = lambda P: np.maximum(ell(P, (0, .030, .018), (.182, .172, .166)), -(P[..., 1] - .050 - .42 * np.maximum(-P[..., 2] - .02, 0) - .018 * np.sin(P[..., 0] * 48)))
    hair = [solid(lambda P: h(P) + .004 * np.sin(P[..., 0] * 120 + P[..., 2] * 60), (-.21, -.01, -.20), (.21, .23, .21), .0075, HAIR, FURM)]
    for x, z, lx, ly, lz in ((0, -.03, .025, .085, -.05), (-.05, .0, -.055, .075, -.02), (.05, .0, .06, .07, -.01), (.02, .05, .02, .08, .05), (-.02, -.06, -.03, .06, -.085)):
        b = np.array([x, .185, z])
        hair.append(tube([b, b + np.array([lx, ly, lz]) * .55, b + [lx, ly, lz]], [.032, .021, .002], HAIR, FURM, 9))
    ty, tr = hexc("#F2C12E"), hexc("#D2402F")
    body = sculpt([(lambda P: ell(P, (0, .50, -.008), (.122, .150, .100)), ty, COTTON), (lambda P: _cap(P, (-.075, .595, 0), (.075, .595, 0), .050), ty, COTTON, .04)], (-.16, .33, -.15), (.16, .68, .13), .0085,
                  over=lambda c, K, M: (where((np.abs(((c[:, 1] - .40) / .07) % 1 - .5) < .22) & (c[:, 1] < .60), tr, K), M))
    sh = hexc("#2D6B8E")
    shorts = sculpt([(lambda P: ell(P, (0, .365, 0), (.124, .062, .104)), sh, COTTON), (lambda P: _cap(P, (-.055, .36, 0), (-.062, .245, 0), .060, .066), sh, COTTON, .02), (lambda P: _cap(P, (.055, .36, 0), (.062, .245, 0), .060, .066), sh, COTTON, .02)], (-.16, .16, -.14), (.16, .45, .13), .0085)
    return F, join([head] + hair), join([body, shorts])


@lru_cache(8)
def amma_parts():
    head = sculpt([(lambda P: ell(P, (0, 0, 0), (.142, .168, .142)), SKIN_A, SKIN), (lambda P: ell(P, (0, -.090, -.030), (.092, .070, .092)), SKIN_A, SKIN, .05), (lambda P: ell(P, (0, -.020, -.146), (.017, .022, .022)), SKIN_A * .98, SKIN, .015),
                   (lambda P: ell(P, (-.146, -.015, .01), (.018, .034, .022)), SKIN_A, SKIN, .012), (lambda P: ell(P, (.146, -.015, .01), (.018, .034, .022)), SKIN_A, SKIN, .012), (lambda P: _cap(P, (0, -.13, .02), (0, -.24, .025), .046, .050), SKIN_A, SKIN, .03)],
                  (-.18, -.26, -.19), (.18, .19, .18), .0085)
    F = Face((0, 0, 0), (.142, .168, .142), head.f)
    part = lambda P: -(P[..., 1] - .070 - .55 * np.maximum(-P[..., 2] - .04, 0) + .42 * np.abs(P[..., 0]) - .02)
    hair = solid(lambda P: _smin(np.maximum(ell(P, (0, .022, .020), (.160, .168, .156)), part(P)), ell(P, (0, -.045, .165), (.078, .078, .062)), .02) + .0028 * np.sin(P[..., 0] * 130), (-.19, -.15, -.18), (.19, .22, .25), .0078, HAIR, FURM)
    rng = np.random.default_rng(2)
    flowers = [ball([np.cos(a) * .082, -.030 + np.sin(a) * .078, .150 + .03 * np.sin(a * 2)], .015, WHITE, SKIN, 6) for a in np.linspace(.2, 2.95, 13)] + [ball([np.cos(a) * .095, -.030 + np.sin(a) * .092, .128], .014, WHITE * .95, SKIN, 6) for a in np.linspace(.1, 3.05, 14)]
    ears = [ball([s * .152, -.058, -.005], [.013, .013, .008], hexc("#E8B23A"), METAL, 10) for s in (-1, 1)] + [ball([s * .152, -.080, -.005], [.009, .013, .009], hexc("#C2263B"), GLASSY, 8) for s in (-1, 1)]
    t = np.linspace(0, 6.283, 20)
    bindi = F.patch(np.cos(t) * .0105, .062 + np.sin(t) * .0105, hexc("#C21A2C"), SMOOTH, .005)
    sar, bor, blo = hexc("#1F8A70"), hexc("#E0A52E"), hexc("#B3243C")
    body = sculpt([(lambda P: ell(P, (0, 1.06, 0), (.142, .150, .112)), blo, COTTON), (lambda P: _cap(P, (-.118, 1.165, 0), (.118, 1.165, 0), .052), blo, COTTON, .04), (lambda P: ell(P, (0, .84, 0), (.150, .13, .125)), sar, COTTON, .05), (lambda P: _cap(P, (0, 1.20, .01), (0, 1.27, .015), .048), SKIN_A, SKIN, .02)],
                  (-.20, .68, -.16), (.20, 1.31, .16), .0105)
    a, y = np.meshgrid(np.linspace(0, 2 * np.pi, 90), np.linspace(.035, .88, 44), indexing="ij")
    pl = np.interp(y, [.03, .85], [1, .15]) * np.exp(-((a - 4.71) / .75) ** 2)
    r = np.interp(y, [.035, .35, .70, .88], [.225, .195, .178, .152]) * (1 + .055 * np.sin(a * 26) * pl + .015 * np.sin(a * 5 + y * 6))
    skirt = grid(np.stack([r * np.cos(a), y, r * .88 * np.sin(a)], -1), unit(np.stack([np.cos(a), 0 * a, np.sin(a)], -1)), sar, COTTON)

    def dots(c):
        d = np.hypot(((np.arctan2(c[:, 2], c[:, 0]) * 7) % 1) - .5, ((c[:, 1] * 11) % 1) - .5) < .17
        return where((c[:, 1] < .10) & (c[:, 1] > .045), bor, where(d, bor, sar)), np.full(len(c), COTTON)
    skirt = paint_fine(skirt, dots, 2)
    s, w = np.meshgrid(np.linspace(0, 1, 40), np.linspace(-1, 1, 14), indexing="ij")     # the pallu goes over the left shoulder
    path = np.array([[.13, .84, -.10], [.02, .97, -.165], [-.085, 1.13, -.130], [-.125, 1.235, -.01], [-.125, 1.13, .125], [-.12, .85, .175], [-.12, .55, .19]])
    q = np.linspace(0, 1, 7)
    P = np.stack([np.interp(s, q, path[:, j]) for j in range(3)], -1)
    for _ in range(3):
        P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
    side = np.stack([np.full(s.shape, .72), np.interp(s, [0, .3, .5, .7, 1], [.65, .55, .1, -.1, 0]), 0 * s], -1)
    P = P + side * (w * np.interp(s, [0, .5, 1], [.085, .055, .10]))[..., None] + np.stack([0 * s, 0 * s, .008 * np.sin(w * 9) * np.sign(s - .5)], -1)
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    pallu = grid(P, unit(n), sar, COTTON)
    wc = grid(np.stack([w, w, w], -1), n, 0, 0).V.mean((1, 2))
    pallu.K = np.where((np.abs(wc) > .74)[:, None], bor, sar * 1.08).astype(np.float32)
    chain = tube([[-.055, 1.225, -.045], [-.035, 1.13, -.135], [0, 1.085, -.155], [.035, 1.13, -.135], [.055, 1.225, -.045]], np.full(5, .0045), bor, METAL, 8)
    return F, join([head, hair, bindi] + flowers + ears), join([body, skirt, pallu, chain])


@lru_cache(8)
def bonda_parts():
    f_head = lambda P: ell(P, (0, 0, 0), (.172, .140, .140))

    def coat(c, K, M):
        w = .012 * np.sin(c[:, 0] * 60 + c[:, 1] * 45) + .010 * np.sin(c[:, 1] * 90)
        eye = np.hypot((c[:, 0] - .085) / .080, (c[:, 1] - .055) / .085) < 1 + w * 5
        ear = (c[:, 0] < -.055) & (c[:, 1] > .075 + w)
        return where((eye | ear) & (c[:, 2] < .10), PATCH, K), M

    def back(c, K, M):
        w = .02 * np.sin(c[:, 1] * 40 + c[:, 0] * 25)
        a = np.hypot((c[:, 0] + .150) / .075, (c[:, 1] - .270) / .090) < 1 + w * 4
        b = (np.hypot((c[:, 0] - .155) / .060, (c[:, 1] - .150) / .070) < 1 + w * 4) | (c[:, 2] > .09 + w)
        return where((a | b) & (K[:, 2] < .85), PATCH, K), M
    head = sculpt([(f_head, FURC, FURM), (lambda P: ell(P, (-.040, -.048, -.112), (.054, .042, .044)), BELLY, FURM, .025), (lambda P: ell(P, (.040, -.048, -.112), (.054, .042, .044)), BELLY, FURM, .025), (lambda P: ell(P, (0, -.095, -.075), (.060, .036, .056)), BELLY, FURM, .03)]
                  + [(lambda P, s=s: _cap(P, (s * .102, .085, .01), (s * .138, .205, .015), .056, .010), FURC, FURM, .02) for s in (-1, 1)], (-.22, -.17, -.20), (.22, .24, .17), .0080, over=coat)
    F = Face((0, 0, 0), (.172, .140, .140), head.f)
    ears = [tube([[s * .108, .108, -.030], [s * .133, .185, -.016]], [.026, .004], hexc("#F0A79A"), SKIN, 8) for s in (-1, 1)]
    nose = [ball([0, -.026, -.158], [.017, .012, .012], hexc("#D8586A"), SMOOTH, 10)]
    wh = [tube([[s * .062, -.046 + dy, -.148], [s * .140, -.040 + dy * 2.2, -.150], [s * .215, -.046 + dy * 3.4, -.128]], [.0022, .0018, .0006], WHITE, SMOOTH, 5) for s in (-1, 1) for dy in (-.013, 0, .013)]
    body = sculpt([(lambda P: ell(P, (0, .225, 0), (.188, .205, .170)), FURC, FURM), (lambda P: ell(P, (0, .200, -.062), (.142, .160, .122)), BELLY, FURM, .03)] + [(lambda P, s=s: ell(P, (s * .100, .045, -.105), (.056, .044, .092)), FURC, FURM, .025) for s in (-1, 1)],
                  (-.24, -.01, -.24), (.24, .46, .22), .0095, over=back)
    toes = [ball([s * .100 + dx, .040, -.188], [.013, .015, .008], hexc("#E99AA0"), SKIN, 6) for s in (-1, 1) for dx in (-.024, 0, .024)]
    a = np.linspace(0, 2 * np.pi, 40)
    collar = tube(np.stack([np.cos(a) * .108, .388 + .010 * np.sin(a), np.sin(a) * .108 - .010], 1), np.full(40, .013), hexc("#D0342C"), COTTON, 10)
    bell = [ball([0, .362, -.138], [.024, .024, .024], hexc("#F0C23C"), METAL, 14), box([.030, .004, .004], hexc("#5A3A10"), SMOOTH).moved(t=[0, .356, -.161])]
    return F, _fur(join([head]), ears + nose + wh, 7000, .014, 1), _fur(join([body]), toes + [collar] + bell, 9000, .017, 2)


def _fur(m, more, n, L, seed):
    """Short soft hairs over a shape."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(m.V), n)
    w = rng.dirichlet([1, 1, 1], n)[..., None]
    p, nn = (m.V[i] * w).sum(1), unit((m.N[i] * w).sum(1))
    d = unit(nn * .75 + np.array([0, -.6, .15]) + rng.normal(0, .22, (n, 3)))
    side = unit(np.cross(d, nn)) * .0026
    hair = Mesh(np.stack([p - side, p + side, p + d * L * rng.uniform(.6, 1.3, (n, 1))], 1), np.repeat(nn[:, None], 3, 1), m.K[i] * rng.uniform(.82, 1.14, (n, 1)), FURM)
    return join([m, hair] + more)


# ---------------------------------------------------------------- posing
ARMS = dict(  # hand places for (left of screen, right of screen), measured from the shoulder in arm lengths
    down=((-.18, -.92, -.12), (.18, -.92, -.12)), hips=((-.42, -.52, -.10), (.42, -.52, -.10)), shrug=((-.75, -.12, -.35), (.75, -.12, -.35)), point=((-.18, -.92, -.12), (.30, .10, -.88)), pointl=((-.45, .05, -.80), (.18, -.92, -.12)),
    up=((-.42, .80, -.22), (.42, .80, -.22)), belly=((.24, -.62, -.52), (-.24, -.62, -.52)), head=((-.05, .52, -.22), (.05, .52, -.22)), fold=((.42, -.42, -.46), (-.42, -.42, -.46)), chin=((-.18, -.92, -.12), (-.30, .16, -.48)),
    pot=((-.10, -.42, -.70), (.10, -.42, -.70)), wave=((-.18, -.92, -.12), (.55, .62, -.25)), namaste=((.36, -.20, -.52), (-.36, -.20, -.52)), run=((-.20, -.45, -.62), (.20, -.45, .45)), scold=((-.42, -.52, -.10), (.35, .42, -.62)), ear=((-.18, -.92, -.12), (.06, .42, -.26)))
SPEC = dict(nanna=dict(sh=(.205, 1.205, 0), r=.040, reach=.50, skin=SKIN_D, head=1.475, sleeve=None), bujji=dict(sh=(.108, .600, 0), r=.028, reach=.29, skin=SKIN_B, head=.800, sleeve=(hexc("#F2C12E"), 5)),
            amma=dict(sh=(.155, 1.155, 0), r=.031, reach=.46, skin=SKIN_A, head=1.425, sleeve=(hexc("#B3243C"), 6)), bonda=dict(sh=(.140, .335, -.05), r=.036, reach=.20, skin=FURC, head=.500, sleeve=None))


def person(name, t, pos=(0, 0, 0), yaw=0., mood="neutral", mouth=(0., 1.), look=(0., 0.), head=(0., 0., 0.), arms="down", arms2=None, mixa=0., walk=0., squash=0., blink=0., talk=0., shake=0., size=1., hold=None, hold2=None, rice=False):
    """One posed character. head = (turn, nod, tilt) in degrees. walk = step phase, 0 for standing."""
    F, hm, bm = dict(nanna=nanna_parts, bujji=bujji_parts, amma=amma_parts, bonda=bonda_parts)[name]()
    s = SPEC[name]
    md = MOODS[mood] if isinstance(mood, str) else mood
    seed = dict(nanna=0, bujji=1.7, amma=3.1, bonda=4.4)[name]
    br = np.sin(t * 1.9 + seed) * .006
    blink = max(blink, np.exp(-(((t + seed * 1.3) % (3.1 + seed * .3)) - .12) ** 2 / .0022))
    ft = [features(F, 1, md, mouth, look, blink, s["skin"], **dict(
        nanna=dict(brow_w=.013, eye=(.058, .020, .036, .042), my=-.094, brow_y=.084, mw=.046), bujji=dict(brow_w=.008, eye=(.066, .018, .044, .054), my=-.078, brow_y=.092, mw=.044, iris="#4A2A16"),
        amma=dict(brow_w=.0065, eye=(.056, .022, .037, .043), my=-.080, brow_y=.088, lash=True, mw=.042, lip=hexc("#B5303A")), bonda=dict(brow_w=.007, eye=(.070, .030, .047, .050), my=-.066, brow_y=.100, iris="#3E7FA8", brow_col=hexc('#4A3022'), mw=.040, lip=hexc("#8C3A2E")))[name])][0]
    if rice:                       # crumbs left at the corner of the mouth
        for x, y, a in ((.066, -.056, 35), (.080, -.074, -50), (.060, -.100, 80)):
            ft.append(ball([0, 0, 0], [.0105, .0042, .0042], hexc("#FFF3C4") * 1.15, SMOOTH, 10).moved(rot(0, 0, a), [x, y, float(F.z(x, y, .003))]))
    lag = np.sin(t * 2.3 + seed) * 1.2
    R = rot(head[0], head[1] + talk * 2.2 * np.sin(t * 9 + seed), head[2] + lag)
    k = 1 - squash * .16
    hy = s["head"] * k + br
    out = [join([hm] + ft).moved(R, [0, hy, -.012])]
    B = np.diag([1 + squash * .10, k, 1 + squash * .10])
    sway = rot(0, 0, 1.2 * np.sin(t * 1.3 + seed))
    out.append(bm.moved(sway @ B))
    A, A2 = ARMS[arms], ARMS[arms2 or arms]
    for i, sd in enumerate((-1, 1)):
        sh = np.array([sd * s["sh"][0], s["sh"][1] * k + br, s["sh"][2]])
        h = np.array(A[i]) * (1 - mixa) + np.array(A2[i]) * mixa
        beat = talk * np.array([.05 * np.sin(t * 6.1 + i), .09 * np.sin(t * 7.7 + i * 2 + seed), -.05 * np.cos(t * 5.3)])
        if walk:
            h = np.array([sd * .20, -.72, -.55 * np.sin(walk) * sd])
        nm = arms2 if mixa > .5 and arms2 else arms
        out += arm(sh, sh + (h + beat) * s["reach"], sd, s["r"], s["skin"], s["sleeve"], point=(nm in ("point", "scold") and sd > 0) or (nm == "pointl" and sd < 0), open_=.45 if nm in ("hips", "fold", "down", "chin") else 1., bangles=3 if name == "amma" else 0, reach=s["reach"], mat=FURM if name == "bonda" else SKIN, hold=hold if sd > 0 else hold2)
        if name in ("nanna", "bujji", "amma"):
            f = np.array([sd * (.085 if name != "bujji" else .062), .030, -.02 + (.16 if name != "bujji" else .10) * np.sin(walk) * sd])
            f[1] += max(0, np.cos(walk) * sd) * .06 if walk else 0
            hip = np.array([sd * .07, .30 if name != "bujji" else .26, 0])
            if name != "amma":
                out += leg(hip, f, .040 if name == "nanna" else .032, s["skin"], sd)
            else:
                out.append(ball(f + [0, -.005, -.13], [.045, .025, .07], s["skin"], SKIN, 8))
    if name == "bonda":
        q = np.linspace(0, 1, 12)
        tl = np.stack([.10 + .20 * q + .06 * np.sin(q * 4 + t * 1.7), .09 + .33 * q ** 1.6 + .02 * np.sin(t * 2.1), .12 + .05 * np.sin(q * 3 + t * 1.2)], 1)
        m = tube(tl, np.interp(q, [0, .85, 1], [.036, .036, .020]), FURC, FURM, 12)
        c = np.tile(np.linspace(0, 1, 11).repeat(12), 2)[:len(m.K)]
        m.K = np.where((c > .62)[:, None], PATCH, FURC).astype(np.float32)
        out += [m, ball(tl[-1], .022, PATCH, FURM, 8)]
    m = join(out)
    j = shake * np.array([np.sin(t * 61), 0, np.sin(t * 53)]) * .008
    return m.moved(rot(yaw), np.asarray(pos, float) + j, size)
