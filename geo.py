"""Everything in the world, built from triangles. No downloaded models."""
from functools import lru_cache
import numpy as np
from skimage.measure import marching_cubes

GROUND, BARK, LEAF, CLOTH, SMOOTH, STONE, PELT, LITTER, TREE, NEEDLE, WATER, GLOW, LEATHER, METAL, SNOWM, PAINT = range(16)


def hexc(h):
    return (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.) ** 2.2


DARK, BROWN, RUST, GOLD, CREAM, MOSS, PINE = map(hexc, ("#2B1B17", "#6B3E26", "#C8501E", "#F2A033", "#FBE3B0", "#5C6B3C", "#2F4A34"))
WOOL, GLOVE = hexc("#A63A26"), hexc("#5A3A22")
CAMP = np.array([0., 0., 40.])            # a clearing for the camp


class Mesh:
    def __init__(self, V, N, K, M, U=None):
        n = len(V)
        self.V = np.asarray(V, np.float32).reshape(n, 3, 3)
        self.N = np.asarray(N, np.float32).reshape(n, 3, 3)
        self.K = np.broadcast_to(np.asarray(K, np.float32), (n, 3))
        self.M = np.broadcast_to(np.asarray(M, np.uint8), (n,))
        self.U = np.zeros((n, 3, 2), np.float32) if U is None else np.asarray(U, np.float32)

    def moved(self, R=None, t=(0, 0, 0), s=1.):
        R = np.eye(3) if R is None else np.asarray(R)
        return Mesh(self.V * s @ R.T.astype(np.float32) + np.asarray(t, np.float32), self.N @ R.T.astype(np.float32), self.K, self.M, self.U)


def join(ms):
    ms = [m for m in ms if m is not None and len(m.V)]
    if not ms:
        z = np.zeros((1, 3, 3))
        return Mesh(z, z, (0, 0, 0), 0)
    return Mesh(*[np.concatenate([getattr(m, a) for m in ms]) for a in "VNKMU"])


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def rot(yaw=0, pitch=0, roll=0):
    y, p, r = np.radians([yaw, pitch, roll])
    a = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    b = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    c = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return a @ b @ c


def axes(fwd, up=(0, 1, 0)):
    """Rotation whose z axis is fwd and whose y axis is close to up."""
    f = unit(fwd)
    r = unit(np.cross(up, f))
    return np.stack([r, np.cross(f, r), f], 1)


_tab = np.random.default_rng(7).random((256, 256))


def noise(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b, c, d = xi & 255, yi & 255, (xi + 1) & 255, (yi + 1) & 255
    return (_tab[a, b] * (1 - fx) + _tab[c, b] * fx) * (1 - fy) + (_tab[a, d] * (1 - fx) + _tab[c, d] * fx) * fy


def pin(m, axis="z"):
    """Remember where each point sits on the object, so its texture moves with it."""
    x, y, z = np.moveaxis(m.V, -1, 0)
    U = np.stack([x + .6 * y, z], -1) if axis == "z" else np.stack([x + .6 * z, y], -1)
    keep = (m.M == CLOTH)[:, None, None]
    return Mesh(m.V, m.N, m.K, m.M, np.where(keep, m.U, U + 3.))


# ---------------------------------------------------------------- shapes
def grid(V, N, col, mat, U=None):
    a, b, c, d = np.s_[:-1, :-1], np.s_[1:, :-1], np.s_[1:, 1:], np.s_[:-1, 1:]
    f = lambda A: np.concatenate([np.stack([A[a], A[b], A[c]], 2).reshape(-1, 3, A.shape[-1]),
                                  np.stack([A[a], A[c], A[d]], 2).reshape(-1, 3, A.shape[-1])])
    return Mesh(f(V), f(N), col, mat, None if U is None else f(U))


def tube(points, radii, col, mat, sides=10, lump=0, seed=0, uv=None):
    p, r = np.asarray(points, float), np.asarray(radii, float)
    tan = unit(np.gradient(p, axis=0))
    ref = np.array([0., 0, 1]) if abs(tan[0, 2]) < .8 else np.array([0., 1, 0])
    u = unit(np.cross(tan, ref))
    v = np.cross(tan, u)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    a[-1] = 0
    n = u[:, None] * np.cos(a)[None, :, None] + v[:, None] * np.sin(a)[None, :, None]
    rr = r[:, None] * (1 + lump * np.sin(a * 3 + seed)[None] + lump * .6 * np.sin(a * 5 + seed * 2)[None])
    U = None
    if uv:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] * uv[1]
        U = np.stack(np.broadcast_arrays(np.linspace(0, uv[0], sides + 1)[None], s[:, None]), -1)
    return grid(p[:, None] + n * rr[..., None], n, col, mat, U)


def capped(points, radii, col, mat, sides=10, lump=0, seed=0):
    """A tube with closed ends, like a cut log."""
    p, r = np.asarray(points, float), np.asarray(radii, float)
    body = tube(p, r, col, mat, sides, lump, seed)
    caps = []
    for q, d, k in ((p[0], p[0] - p[1], 0), (p[-1], p[-1] - p[-2], -1)):
        caps.append(tube([q - unit(d) * 1e-4, q + unit(d) * 1e-3], [r[k], 1e-4], np.array(CREAM) * .55, STONE, sides))
        caps[-1].N[:] = unit(d)
    return join([body] + caps)


def ball(c, rad, col, mat, n=12, lump=0, seed=0):
    t, a = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n * 2 + 1), indexing="ij")
    d = np.stack([np.sin(t) * np.cos(a), np.cos(t), np.sin(t) * np.sin(a)], -1)
    k = 1 + lump * (noise(d[..., 0] * 1.7 + seed, d[..., 1] * 1.7 + d[..., 2] * 1.3 + seed * 3) - .5)
    rad = np.broadcast_to(np.asarray(rad, float), 3)
    return grid(np.asarray(c) + d * rad * k[..., None], unit(d / rad), col, mat)


def lathe(prof, col, mat, sides=26):
    prof = np.asarray(prof, float)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    t = np.gradient(prof, axis=0)
    V = np.stack([prof[:, :1] * np.cos(a), np.repeat(prof[:, 1:], sides + 1, 1), prof[:, :1] * np.sin(a)], -1)
    N = np.stack([t[:, 1:] * np.cos(a), -np.repeat(t[:, :1], sides + 1, 1), t[:, 1:] * np.sin(a)], -1)
    return grid(V, unit(N), col, mat)


def box(size, col, mat, bevel=.12):
    """A box with soft edges, centred on the origin."""
    s = np.asarray(size, float) / 2
    b = min(s) * bevel * 2
    t = np.array([-1, -1 + b / min(s), 1 - b / min(s), 1])
    out = []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 6), indexing="ij")
            u, v = [np.sign(q) * np.abs(q) ** .35 for q in (u, v)]
            P = np.zeros(u.shape + (3,))
            P[..., ax], P[..., (ax + 1) % 3], P[..., (ax + 2) % 3] = sg * s[ax], u * s[(ax + 1) % 3], v * s[(ax + 2) % 3]
            inner = np.clip(P, -(s - b), s - b)
            n = unit(P - inner + 1e-9 * P)
            out.append(grid(inner + n * b, n, col, mat))
    return join(out)


def solid(field, lo, hi, step, col, mat):
    """Turn a distance function into a smooth skin (used for hands and animals)."""
    ax = [np.arange(a, b + step, step) for a, b in zip(lo, hi)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    v, f, n, _ = marching_cubes(field(P).astype(np.float32), 0, spacing=(step,) * 3)
    v = v + np.asarray(lo)
    return Mesh(v[f], unit(n)[f], col, mat)


def _cap(P, a, b, ra, rb=None):
    rb = ra if rb is None else rb
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d + 1e-12), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def _smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


# ---------------------------------------------------------------- hands
@lru_cache(64)
def _glove(curl, thumb, point):
    """Right hand: wrist at 0, fingers along +z, palm down, thumb towards -x. Values are 0 to 10."""
    c, th, pt = curl / 10, thumb / 10, point / 10
    segs = []
    for i, (x, L) in enumerate(((-.036, .92), (-.0122, 1.03), (.0118, .97), (.034, .78))):
        k = c * (1 - pt) if i == 0 else c
        p, a = np.array([x, .002 - abs(x) * .10, .093 - abs(x + .008) * .22]), 0.
        for ln, bend, r in ((.044, 78, .0106), (.029, 96, .0100), (.024, 58, .0092)):
            a += np.radians(6 + bend * k)
            q = p + np.array([x * (.22 - .3 * k), -np.sin(a), np.cos(a)]) * ln * L
            segs.append((p, q, r, r * .95))
            p = q
    p = np.array([-.030, -.006, .022])
    for d, ln, r in (((-.78 + .25 * th, -.18 - .55 * th, .62), .046, .0150), ((-.42 + .85 * th, -.18 - .55 * th, .88), .034, .0128), ((-.18 + .95 * th, -.10 - .4 * th, .95), .027, .0115)):
        q = p + unit(d) * ln
        segs.append((p, q, r, r * .92))
        p = q

    def f(P):
        q = np.abs(P - [0, 0, .050]) - [.034, .004, .040]
        d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - .0135
        d = _smin(d, _cap(P, (0, 0, -.03), (0, 0, .02), .027, .031), .02)
        hand = d
        for a, b, r0, r1 in segs:
            hand = _smin(hand, _cap(P, a, b, r0, r1), .0035)
        return hand + .0006 * np.sin(P[..., 2] * 420) * np.sin(P[..., 0] * 390)
    m = solid(f, (-.10, -.125, -.035), (.066, .035, .205), .0030, GLOVE, LEATHER)
    c, n = m.V.mean(1), m.N.mean(1)
    palm = np.clip(n[:, 1] * 2.2 + .15, 0, 1)[:, None]                 # tan leather palm, dark woven back
    seam = (np.abs(n[:, 1]) < .12)[:, None] * .45
    knuckle = np.exp(-((c[:, 2] - .088) / .011) ** 2)[:, None] * (1 - palm) * .55
    k = hexc("#26292D") * (1 - palm) + hexc("#8A5E35") * palm
    m = pin(m)
    m.K = ((k * (1 - knuckle) + hexc("#4A4E54") * knuckle) * (1 - seam)).astype(np.float32)
    return m


def hand(side, pos, fwd, up=(0, 1, 0), curl=.2, thumb=.3, point=0., elbow=None, sleeve=WOOL):
    """A gloved hand with its woollen sleeve, in camera space. side: -1 left, 1 right."""
    g = _glove(int(round(np.clip(curl, 0, 1) * 10)), int(round(np.clip(thumb, 0, 1) * 10)), int(round(np.clip(point, 0, 1) * 10)))
    flip = np.array([1. if side > 0 else -1., 1, 1], np.float32)
    g = Mesh(g.V * flip, g.N * flip, g.K, g.M)
    R, pos = axes(fwd, up), np.asarray(pos, float)
    out = [g.moved(R, pos)]
    f = R[:, 2]
    e = np.asarray(elbow if elbow is not None else [side * .27, pos[1] - .26, pos[2] - .34], float)
    w = pos + f * .004
    s = np.linspace(0, 1, 15)[:, None]
    mid = w - f * .12
    c = (1 - s) ** 2 * w + 2 * s * (1 - s) * mid + s * s * e
    rad = np.interp(s[:, 0], [0, .06, .10, .3, 1], [.036, .039, .036, .043, .062]) * (1 + .05 * np.sin(s[:, 0] * 46 + side))
    out.append(tube(c, rad, sleeve, CLOTH, 30, .02, side, uv=(30, 105)))
    cuff = np.stack([c[0] * (1 - q) + c[1] * q for q in (-.25, .2, .8, 1.5)])     # ribbed glove cuff
    out.append(tube(cuff, [.0385, .0425, .0425, .038], hexc("#1D1F22"), CLOTH, 40, .0, 0, uv=(40, 20)))
    return join(out)


# ---------------------------------------------------------------- trail and trees
def path_x(z):
    z = np.asarray(z, float)
    return 1.5 * np.sin(z * .13) + .7 * np.sin(z * .31) - CAMP_X


CAMP_X = 0.
CAMP_X = float(path_x(CAMP[2]))


class World:
    """One forest. trees: 'pine', 'autumn', 'bare' or 'mixed'."""

    def __init__(self, seed=1, trees="pine", snow=0., stream=None, leaves=4000, bushes=30):
        self.seed, self.kind, self.stream = seed, trees, stream
        rng = np.random.default_rng(seed)
        self.solid, self.trunks = [], []
        self._ground(snow)
        self._forest(rng, leaves, bushes, snow)
        self.mesh = join(self.solid)

    def y(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        d = np.abs(x - path_x(z))
        g = (noise(x * .16 + 9 + self.seed, z * .16) - .5) * 1.9 * np.clip((d - 1) / 5, 0, 1) + (noise(x * .8, z * .8) - .5) * .14 + (noise(x * 2.1 + 5, z * 1.9) - .5) * .075 * np.clip(np.hypot(x - CAMP[0], z - CAMP[2]) / 2 - .4, 0, 1) + .20 * np.clip((d - .7) / 1.2, 0, 1)
        c = np.hypot(x - CAMP[0], z - CAMP[2])
        g = g * np.clip((c - 1.2) / 3, 0, 1)
        if self.stream is not None:
            w = z - self.stream - .8 * np.sin(x * .35)
            g = g - .62 * np.exp(-(w / 1.9) ** 4)
        return g

    def at(self, x, z, up=0.):
        """A point above the ground; x is measured from the trail."""
        X = float(path_x(z)) + x
        return np.array([X, float(self.y(X, z)) + up, z])

    def _ground(self, snow):
        for a, b, step in ((-14, 14, .22), ):
            pass
        xs = np.unique(np.concatenate([np.arange(-45, -9, 1.), np.arange(-9, 9, .25), np.arange(9, 45.1, 1.)]))
        zs = np.arange(-36, 118.1, .25)
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        Y = self.y(X, Z)
        N = unit(np.stack([-np.gradient(Y, xs, axis=0), np.ones_like(Y), -np.gradient(Y, zs, axis=1)], -1))
        k = np.clip((np.abs(X - path_x(Z)) - .5) / 1.3, 0, 1)[..., None]
        soil = hexc("#5a4632") * .55 + BROWN * .5
        g = grid(np.stack([X, Y, Z], -1), N, soil, GROUND)
        c = grid(np.repeat(k, 3, -1), N, 0, 0).V.mean(1)
        g.K = (soil * (1 - c) + (soil * .72 + MOSS * .16) * c).astype(np.float32)
        self.solid.append(g)
        if self.stream is not None:
            x, z = np.meshgrid(np.linspace(-45, 45, 60), np.linspace(self.stream - 5, self.stream + 5, 12), indexing="ij")
            up = np.zeros(x.shape + (3,)); up[..., 1] = 1
            self.solid.append(grid(np.stack([x, 0 * x - .34, z], -1), up, hexc("#20343A") * .6, WATER))

    def _deadfall(self, rng):
        """Fallen trunks, broken branches, pine cones, young trees and drifts."""
        for _ in range(26):
            z, sd = rng.uniform(-6, 92), rng.choice([-1, 1])
            p = self.at(sd * rng.uniform(2.6, 9), z)
            if np.hypot(p[0] - CAMP[0], p[2] - CAMP[2]) < 4.5:
                continue
            a, L, r = rng.uniform(0, np.pi), rng.uniform(1.6, 5), rng.uniform(.07, .2)
            d = np.array([np.cos(a), 0, np.sin(a)])
            q = [p + d * L * k for k in np.linspace(-.5, .5, 7)]
            q = np.array([[v[0], float(self.y(v[0], v[2])) + r * .75, v[2]] for v in q])
            if (np.abs(q[:, 0] - path_x(q[:, 2])) < 1.2).any():
                continue
            self.solid.append(capped(q, r * np.linspace(1.1, .75, 7), np.ones(3) * .85, TREE, 14, .08, a))
            for k in range(4):
                b = q[rng.integers(1, 6)]
                e = unit(np.array([rng.normal(), rng.uniform(.3, 1), rng.normal()]))
                self.solid.append(tube([b, b + e * .25, b + e * rng.uniform(.35, .8)], [r * .22, r * .15, .006], np.ones(3) * .8, TREE, 5))
        for _ in range(90):
            z = rng.uniform(-8, 92)
            p = self.at(rng.normal(0, 3.2), z, .02)
            s = rng.uniform(.016, .030)
            self.solid.append(ball(p, [s, s, s * 1.6], BROWN * rng.uniform(.35, .8), STONE, 7, 1.2, rng.uniform(0, 99)).moved())
        for _ in range(46):
            z = rng.uniform(-6, 92)
            p = self.at(rng.choice([-1, 1]) * rng.uniform(1.7, 8), z)
            if np.hypot(p[0] - CAMP[0], p[2] - CAMP[2]) > 3.6 and self.kind in ("pine", "mixed"):
                self.solid.append(pine(rng, .03, 99., rng.uniform(.7, 2.4)).moved(t=p))

    def _forest(self, rng, n_leaves, bushes, snow):
        L = 24.
        spots, kinds = [], []
        while len(spots) < 46:
            z, r = rng.uniform(.5, L - .5), rng.uniform(.16, .46)
            x = rng.choice([-1, 1]) * (2.0 + r + 17 * rng.random() ** 1.35)
            if all((x - a) ** 2 + (z - b) ** 2 > (1.15 + r + c) ** 2 for a, b, c in spots):
                spots.append((x, z, r))
                kinds.append(self.kind if self.kind != "mixed" else rng.choice(["pine", "pine", "autumn", "bare"]))
        trees = [pine(rng, r, abs(x)) if k == "pine" else broadleaf(rng, r, 0 if k == "bare" else 5) for (x, z, r), k in zip(spots, kinds)]
        ferns = [(rng.choice([-1, 1]) * (1.1 + rng.exponential(2.)), rng.uniform(0, L), fern(rng, rng.uniform(.4, .85), snow)) for _ in range(int(bushes * (1 - .75 * snow)))]
        shrubs = [(rng.choice([-1, 1]) * (1.5 + rng.exponential(3.)), rng.uniform(0, L), shrub(rng)) for _ in range(16)]
        for i, z0 in enumerate(np.arange(-30, 100, L)):
            s = 1 if i % 2 else -1
            f = np.array([s, 1, 1], np.float32)
            for (x, z, r), t in zip(spots, trees):
                p = self.at(s * x, z0 + z)
                near = np.hypot(p[0] - CAMP[0], p[2] - CAMP[2])
                if near < 4.2 + r or (self.stream is not None and abs(p[2] - self.stream) < 2.6):
                    continue
                self.trunks.append((p[0], p[2], r))
                self.solid.append(Mesh(t.V * f + p.astype(np.float32), t.N * f, t.K, t.M, t.U))
            for x, z, m in ferns + shrubs:
                p = self.at(s * x, z0 + z)
                if np.hypot(p[0] - CAMP[0], p[2] - CAMP[2]) > 3 and not (self.stream is not None and abs(p[2] - self.stream) < 2.2):
                    self.solid.append(Mesh(m.V * f + p.astype(np.float32), m.N * f, m.K, m.M, m.U))
        # fallen leaves, twigs, stones
        n = int(n_leaves * 5 * (1 - .75 * snow))
        z = rng.uniform(-14, 100, n)
        x = path_x(z) + rng.normal(0, 1, n) * np.where(rng.random(n) < .85, 1.8, 6)
        keep = np.ones(n, bool) if self.stream is None else np.abs(z - self.stream) > 2.2
        x, z, n = x[keep], z[keep], keep.sum()
        a, b = random_axes(rng, n, .05, .115, .32)
        col = leaf_colors(rng, n) * (.9 if self.kind in ("autumn", "mixed") else .5)
        if self.kind == "pine":
            n = 0
        if n:
            self.solid.append(leaf_mesh(np.stack([x, self.y(x, z) + rng.uniform(.004, .05, n), z], 1), a, b, col, LITTER, rng.random(n) < .4))
        self._deadfall(rng)
        for _ in range(330):
            z = rng.uniform(-8, 90)
            p = self.at(rng.normal(0, 2.4), z, .015)
            d = unit(np.array([rng.normal(), rng.normal(0, .06), rng.normal()]))
            ln, r = rng.uniform(.12, .55), rng.uniform(.004, .014)
            self.solid.append(tube([p, p + d * ln * .5 + rng.normal(0, .02, 3) * [1, .3, 1], p + d * ln], [r, r * .9, r * .5], np.ones(3) * .9, BARK, 5))
        for _ in range(170):
            z = rng.uniform(-8, 90)
            s = rng.uniform(.03, .24) ** 1.2 * 1.4
            p = self.at(rng.choice([-1, 1]) * rng.uniform(.5, 3.6), z)
            self.solid.append(ball(p, [s * 1.3, s * .75, s], hexc("#7d776c") * rng.uniform(.5, 1.), STONE, 9, .9, rng.uniform(0, 99)))
        if self.stream is not None:
            for _ in range(130):
                s = rng.uniform(.08, .42)
                x = rng.uniform(-14, 14)
                z = self.stream + .8 * np.sin(x * .35) + rng.choice([-1, 1]) * rng.normal(2.0, .35)
                self.solid.append(ball([x, float(self.y(x, z)), z], [s * 1.3, s * .7, s], hexc("#77756d") * rng.uniform(.5, 1), STONE, 9, .9, rng.uniform(0, 99)))


def random_axes(rng, n, lo, hi, flat=0.):
    a, b = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    if flat:
        a[:, 1] *= flat
        b[:, 1] *= flat
    a = unit(a)
    b = unit(b - np.sum(a * b, 1, keepdims=True) * a)
    s = rng.uniform(lo, hi, (n, 1))
    return a * s, b * s * .92


def leaf_colors(rng, n):
    pal = np.array([RUST, GOLD, RUST * .6 + GOLD * .4, BROWN * 1.3])
    return pal[rng.choice(4, n, p=[.32, .16, .25, .27])] * rng.uniform(.65, 1.2, (n, 1))


def leaf_mesh(P, A, B, K, mat, oval=None):
    n = unit(np.cross(A, B))
    A, B = A * 1.45, B * 1.45
    lift = n * np.linalg.norm(B, axis=1, keepdims=True) * .32
    a, b, c, d = P - A + lift * .3, P + B + lift, P + A + lift * .6, P - B + lift
    V = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    N = np.repeat(unit(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]))[:, None], 3, 1)
    U = np.repeat(np.array([[[0, -1.45], [1.45, 0], [0, 1.45]], [[0, -1.45], [0, 1.45], [-1.45, 0]]]), len(P), 0)
    if oval is not None:
        U[..., 0] += np.tile(oval, 2)[:, None] * 10.
    return Mesh(V, N, np.concatenate([K, K * .88]), mat, U)


def branch(rng, p, d, length, radius, depth, out, tips):
    mid = p + d * length * .5 + rng.normal(0, .05, 3) * length
    end = p + d * length + np.array([0, .06 * length, 0])
    out.append(tube([p, mid, end], [radius, radius * .84, radius * .64], np.ones(3), TREE, max(3, 3 + depth)))
    if depth <= 1:
        tips += [end, mid]
    if depth == 0:
        return
    side = unit(np.cross(d, rng.normal(size=3)))
    kids = 3 if rng.random() < .45 else 2
    for k in range(kids):
        a = 2 * np.pi * k / kids + rng.normal(0, .35)
        o = side * np.cos(a) + np.cross(d, side) * np.sin(a)
        s = rng.uniform(.38, .75)
        branch(rng, end, unit(d * np.cos(s) + o * np.sin(s) + [0, .10, 0]), length * rng.uniform(.62, .80), radius * .60, depth - 1, out, tips)


def _trunk(rng, r, H, taper=.66):
    t = np.array([-.03, 0, .015, .035, .06, .1, .18, .3, .45, .62, .8, 1])
    lean, bend = rng.normal(0, .5, 2), rng.uniform(0, 6)
    pts = np.stack([lean[0] * t + .2 * np.sin(t * 6 + bend) * t, H * t, lean[1] * t + .2 * np.cos(t * 5 + bend) * t], 1)
    rad = r * (1 - taper * np.clip(t, 0, 1)) + r * .8 * np.exp(-np.clip(t, 0, 1) * H * 3)
    return t, pts, tube(pts, rad, np.ones(3), TREE, 16, .07, bend)


def broadleaf(rng, r, per_tip=5):
    H = rng.uniform(9, 14)
    t, pts, trunk = _trunk(rng, r, H)
    out, tips = [trunk], []
    at = lambda h: np.array([np.interp(h, t, pts[:, j]) for j in range(3)])
    for k in range(rng.integers(5, 8)):
        h, a = rng.uniform(.34, .93), k * 2.4 + rng.normal(0, .4)
        branch(rng, at(h), unit(np.array([np.cos(a), rng.uniform(.25, .8), np.sin(a)])), rng.uniform(1.0, 1.7) * (1.25 - .5 * h), r * .34 * (1.2 - .6 * h), 3, out, tips)
    branch(rng, at(1), np.array([0, 1., 0]), 1.3, r * .34, 3, out, tips)
    if per_tip:
        P = np.repeat(np.array(tips), per_tip, 0)
        P = P + rng.normal(0, .24, P.shape)
        out.append(leaf_mesh(P, *random_axes(rng, len(P), .10, .17), leaf_colors(rng, len(P)), LEAF, rng.random(len(P)) < .35))
    return join(out)


def pine(rng, r, clear=99., young=0.):
    """Spruce: rings of drooping boughs, each bough a few cards that the engine cuts into needles."""
    H = young or rng.uniform(9, 17)
    t, pts, trunk = _trunk(rng, r * .85, H, .93)
    if young:
        pts[:, [0, 2]] *= .15
        trunk = tube(pts, r * (1.05 - np.clip(t, 0, 1)), np.ones(3), TREE, 6)
    out, V, U, K = [trunk], [], [], []
    h, spread = rng.uniform(.9, 2.6), rng.uniform(1.5, 2.2) * (.7 + r)
    if clear < 4.4:                          # trees beside the trail keep their low boughs off it
        h, spread = rng.uniform(2.3, 3.2), min(spread, clear - .9)
    tone = PINE * rng.uniform(.7, 1.25)
    if young:
        h, spread = .08 * H, .42 * H ** .7
    for d in range(0 if young else 5):                       # dead lower sticks
        a, hh = rng.uniform(0, 6.28), rng.uniform(.5, h + .8)
        p = np.array([np.interp(hh / H, t, pts[:, j]) for j in range(3)])
        o = np.array([np.cos(a), rng.uniform(-.25, .1), np.sin(a)])
        out.append(tube([p, p + o * .45, p + o * rng.uniform(.7, 1.2) + [0, -.08, 0]], [.02, .013, .004], np.ones(3) * .8, TREE, 4))
    while h < H * .985:
        L = spread * (1 - h / H) ** .8 + .16
        c = np.array([np.interp(h / H, t, pts[:, j]) for j in range(3)])
        n = 5 + int(L * 2.2)
        off = rng.uniform(0, 6.28)
        for k in range(n):
            a = off + 2 * np.pi * k / n + rng.normal(0, .2)
            o, w = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
            l, sl = L * rng.uniform(.75, 1.15), rng.uniform(.05, .28)
            q = np.linspace(0, 1, 4)[:, None]
            line = c + o * l * q + np.array([0, 1., 0]) * (sl * l * q - .62 * l * q * q)
            wd = l * .36 * np.array([.55, 1., .85, .30]) + .05
            for tilt in (.35, -.35):
                side = w + np.array([0, tilt, 0])
                for i in range(3):
                    A, B = line[i], line[i + 1]
                    c4 = [A - side * wd[i], A + side * wd[i], B + side * wd[i + 1], B - side * wd[i + 1]]
                    v0, v1 = -1 + 2 * i / 3, -1 + 2 * (i + 1) / 3
                    u4 = [(19.05, v0), (20.95, v0), (20.95, v1), (19.05, v1)]
                    for tri in ((0, 1, 2), (0, 2, 3)):
                        V.append([c4[j] for j in tri]); U.append([u4[j] for j in tri]); K.append(tone * rng.uniform(.75, 1.25))
        h += rng.uniform(.26, .42) * (1.15 - .4 * h / H) * (.38 if young else 1)
    V = np.array(V)
    N = unit(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]))
    N *= np.where(N[:, 1:2] < 0, -1, 1)
    out.append(Mesh(V, np.repeat(N[:, None], 3, 1), np.array(K), NEEDLE, np.array(U)))
    return join(out)


def shrub(rng):
    out, tips = [], []
    for _ in range(rng.integers(3, 6)):
        d = unit(np.array([rng.normal(0, .5), 1, rng.normal(0, .5)]))
        branch(rng, np.zeros(3), d, rng.uniform(.2, .42), .012, 3, out, tips)
    return join(out)


def fern(rng, size, snow=0.):
    P, Q, R = [], [], []
    for k in range(rng.integers(7, 11)):
        a = k * 2.4 + rng.normal(0, .25)
        o = np.array([np.cos(a), 0, np.sin(a)])
        L = size * rng.uniform(.75, 1.1)
        p1, p2 = o * L * .35 + [0, L * .85, 0], o * L * 1.05 + [0, L * rng.uniform(.10, .4), 0]
        s = np.linspace(0, 1, 20)[:, None]
        c = 2 * s * (1 - s) * p1 + s * s * p2
        f = unit(np.gradient(c, axis=0))
        w = unit(np.cross(f, [0., 1, 0]))
        P.append(c[:-1] - w[:-1] * .004); Q.append(c[:-1] + w[:-1] * .004); R.append(c[1:])
        for sx in (-1, 1):
            q = s[3:]
            ln = L * .30 * np.sin(np.pi * np.clip(q * .93 + .05, 0, 1)) ** .8 * (1.15 - .5 * q)
            tip = c[3:] + (w[3:] * sx + f[3:] * .45) * ln - np.array([0, .22, 0]) * ln
            mid, half = (c[3:] + tip) / 2, f[3:] * L * .021
            P += [c[3:], c[3:]]; Q += [mid - half, tip]; R += [tip, mid + half]
    V = np.stack([np.concatenate(v) for v in (P, Q, R)], 1)
    N = np.repeat(unit(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]))[:, None], 3, 1)
    dry = np.clip(rng.normal(.3 + snow * .5, .2), 0, .9)
    return Mesh(V, N, (MOSS * (1 - dry) + (GOLD * .35 + BROWN * .4) * dry) * rng.uniform(.75, 1.15, (len(V), 1)), LEAF)


# ---------------------------------------------------------------- props
def stick(rng, length=.6, r=.012):
    s = np.linspace(-.5, .5, 5)
    p = np.stack([s * 0, s * 0, s * length], 1) + rng.normal(0, .012, (5, 3)) * [1, 1, 0]
    return pin(capped(p, r * rng.uniform(.75, 1.1, 5), np.ones(3) * rng.uniform(.7, 1.1), BARK, 8, .06, rng.uniform(0, 6)))


@lru_cache(32)
def bundle(n=11, length=.62, seed=3):
    """An armful of firewood, lying along x."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a, d = i * 2.4, .014 * np.sqrt(i)
        out.append(stick(rng, length * rng.uniform(.8, 1.2), rng.uniform(.008, .017)).moved(rot(90 + rng.normal(0, 7), rng.normal(0, 5)), [rng.normal(0, .03), d * np.sin(a), d * np.cos(a)]))
    return join(out)


@lru_cache(32)
def boughs(n=46, wide=.62, deep=.22, high=.13, seed=12):
    """Cut spruce branches in a heap, lying along x. Held in the arms, or spread out as a bed."""
    rng = np.random.default_rng(seed)
    out, V, U, K = [], [], [], []
    for i in range(n):
        a = rng.normal(0, 34) + (180 if i % 2 else 0)
        R = rot(90 + a, rng.normal(4, 10), rng.normal(0, 38))
        c = np.array([rng.uniform(-.5, .5) * wide, rng.uniform(0, 1) * high, rng.uniform(-.5, .5) * deep])
        l, w = rng.uniform(.17, .30), rng.uniform(.055, .085)
        out.append(tube([c - R @ [0, 0, l], c, c + R @ [0, 0, l * .8]], [.006, .005, .002], np.ones(3) * .8, BARK, 5))
        tone = (PINE * .55 + PINE.mean() * .25) * rng.uniform(.5, 1.5)
        for tilt in (.3, -.3):
            q = [c + R @ np.array([sx * w, sx * tilt * w, sz * l]) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            u = [(19.05, -1), (20.95, -1), (20.95, 1.), (19.05, 1.)]
            for t in ((0, 1, 2), (0, 2, 3)):
                V.append([q[j] for j in t]); U.append([u[j] for j in t]); K.append(tone)
    V = np.array(V)
    N = unit(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]))
    N *= np.where(N[:, 1:2] < 0, -1, 1)
    out.append(Mesh(V, np.repeat(N[:, None], 3, 1), np.array(K), NEEDLE, np.array(U)))
    return join(out)


@lru_cache(32)
def firepit(seed=2, lit=True):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(12):
        a = i / 12 * 6.283 + rng.normal(0, .06)
        s = rng.uniform(.06, .105)
        out.append(ball([np.cos(a) * .40, s * .40, np.sin(a) * .40], [s * rng.uniform(1, 1.4), s * rng.uniform(.7, 1), s * rng.uniform(.9, 1.2)], hexc("#66615A") * rng.uniform(.35, .75), STONE, 16, 1.15, rng.uniform(0, 99)))
    out.append(ball([0, -.02, 0], [.33, .05, .33], DARK * .5, GROUND, 12, .3))
    for i in range(9):
        a = i * 2.4 + rng.normal(0, .2)
        b = np.array([np.cos(a) * rng.uniform(.17, .24), .02, np.sin(a) * rng.uniform(.17, .24)])
        t = np.array([-b[0] * .22, rng.uniform(.24, .34), -b[2] * .22])
        r = rng.uniform(.013, .026)
        out.append(capped([b, (b + t) / 2 + rng.normal(0, .006, 3), t], [r, r * .95, r * .8], np.ones(3) * rng.uniform(.5, .9), BARK, 9, .06, i))
    return join(out)


@lru_cache(32)
def tinder(seed=4):
    """A nest of dry grass."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(170):
        a, r = rng.uniform(0, 6.28), rng.uniform(.02, .10)
        q = np.linspace(0, rng.uniform(1.2, 3), 6) + a
        p = np.stack([np.cos(q) * r, .02 + rng.uniform(0, .05) + .012 * np.sin(q * 3 + a), np.sin(q) * r], 1)
        out.append(tube(p, np.full(6, .0011), (GOLD * .45 + CREAM * .22) * rng.uniform(.5, 1.1), LEAF, 3))
    return join(out)


@lru_cache(32)
def knife():
    """Points along +z, edge down."""
    z = np.linspace(0, .115, 9)
    h = np.interp(z, [0, .07, .115], [.011, .011, .0005])
    top = np.interp(z, [0, .07, .115], [.011, .010, .001])
    V = np.stack([np.stack([0 * z, top, z], 1), np.stack([0 * z + .0016, top * .4, z], 1), np.stack([0 * z, -h, z], 1), np.stack([0 * z - .0016, top * .4, z], 1), np.stack([0 * z, top, z], 1)], 1)
    N = np.stack([np.tile([.6, .6, 0], (9, 1)), np.tile([1., .1, 0], (9, 1)), np.tile([.9, -.4, 0], (9, 1)), np.tile([-1., .1, 0], (9, 1)), np.tile([-.6, .6, 0], (9, 1))], 1)
    return pin(join([grid(V, N, hexc("#C9CCD0"), METAL), capped([[0, 0, -.105], [0, .001, -.05], [0, 0, 0]], [.0125, .0115, .0125], np.array([1.2, .8, .6]), BARK, 12)]))


@lru_cache(32)
def ferro():
    return pin(join([capped([[0, 0, 0], [0, 0, .075]], [.0045, .0045], hexc("#4A4C50"), METAL, 12), capped([[0, 0, -.045], [0, 0, .002]], [.010, .009], hexc("#D96A1E"), SMOOTH, 14)]))


@lru_cache(32)
def radio(on=False):
    """Handheld radio, standing along +y, front facing -z."""
    k = hexc("#26282B")
    out = [box([.062, .125, .032], k, LEATHER), capped([[.020, .06, 0], [.020, .20, 0]], [.0055, .004], k * .8, SMOOTH, 10),
           capped([[-.012, .062, 0], [-.012, .078, 0]], [.008, .008], k * 1.6, SMOOTH, 14), box([.044, .026, .004], hexc("#7FA08A") * (.9 if on else .22), GLOW if on else SMOOTH).moved(t=[0, .034, -.0165])]
    for i in range(6):
        out.append(box([.040, .0022, .003], k * .35, SMOOTH).moved(t=[0, -.045 + i * .0085, -.0165]))
    out.append(ball([-.022, .054, -.0165], .0028, np.array([3., .12, .05]) * (1 if on else .05), GLOW, 7))
    return pin(join(out), "y")


@lru_cache(32)
def plane():
    """The wreck: a small plane, nose down, tail in the air. Tail points +z."""
    white, red = hexc("#C9C5BA"), hexc("#A32A1E")
    z = np.linspace(0, 5.4, 110)
    r = np.interp(z, [0, .3, 1.4, 2.4, 5.4], [.42, .58, .66, .58, .14])
    rng = np.random.default_rng(5)
    body = tube(np.stack([0 * z, .12 * z ** 1.1 * .4, z], 1), r * (1 + .035 * np.interp(z, np.linspace(0, 5.4, 26), rng.normal(size=26)) * (z < 1.6)), white, SMOOTH, 72)
    c = body.V.mean(1)
    c = np.tile((c[:len(c) // 2] + c[len(c) // 2:]) / 2, (2, 1))
    ang = np.arctan2(c[:, 1] - .048 * c[:, 2] ** 1.1, np.abs(c[:, 0]))
    stripe = np.abs(ang - .04) < .19
    body.K = np.where(stripe[:, None], red, body.K).astype(np.float32)
    x, y, z = np.moveaxis(body.V, -1, 0)
    aa = np.arctan2(np.abs(x), y - .048 * np.clip(z, 0, 9) ** 1.1)
    body = Mesh(body.V, body.N, body.K, PAINT, np.stack([aa * .6 + .1, z + .07], -1))
    skin = lambda m: Mesh(m.V, m.N, m.K, PAINT, np.stack([m.V[..., 0] + m.V[..., 1] * .5 + 5.1, m.V[..., 2] + 3.13], -1))
    fin = lambda pts, col: Mesh(np.array([[pts[0], pts[1], pts[2]], [pts[0], pts[2], pts[3]]]), np.tile([1., .2, 0], (2, 3, 1)), col, SMOOTH)
    parts, flat = [body], []
    for dx in (-.02, .02):
        flat.append(fin([[dx, .5, 4.3], [dx, 1.65, 5.1], [dx, 1.65, 5.6], [dx, .4, 5.45]], red))
    for s in (-1, 1):
        q = Mesh(np.array([[[0, .42, 4.6], [s * 1.35, .46, 5.0], [s * 1.35, .46, 5.4]], [[0, .42, 4.6], [s * 1.35, .46, 5.4], [0, .42, 5.4]]]), np.tile([0, 1., 0], (2, 3, 1)), white, SMOOTH)
        flat.append(q)
        for wz in (1.0, 1.55, 2.1):
            parts.append(box([.03, .26, .34], hexc("#0C1014"), SMOOTH, .3).moved(rot(0, 0, s * 18), [s * np.interp(wz, [0, .3, 1.4, 2.4], [.42, .58, .66, .58]) * .905, .33, wz]))
    wing = np.array([[.3, .55, .9], [3.1, .62, 1.2], [3.3, .60, 1.7], [2.7, .58, 2.0], [.3, .55, 2.1]])
    for k in range(1, 4):
        for dy in (0, -.09):
            flat.append(Mesh((np.array([[wing[0], wing[k], wing[k + 1]]]) + [0, dy, 0]), np.tile([0, 1. if dy == 0 else -1, 0], (1, 3, 1)), white * .95, SMOOTH))
    parts += [skin(m) for m in flat]
    lead = tube([[.3, .505, .9], [1.7, .54, 1.04], [3.1, .575, 1.2]], [.055, .05, .04], white * .95, SMOOTH, 14)     # rounded wing edges
    trail = tube([[.3, .505, 2.1], [2.7, .535, 2.0], [3.3, .555, 1.7]], [.045, .045, .045], white * .9, SMOOTH, 12)
    parts += [skin(lead), skin(trail)]
    parts.append(ball([0, 0, .10], [.41, .41, .03], hexc("#0B0C0E"), LEATHER, 12))
    for i in range(34):                   # torn metal
        a = i / 34 * 6.28 + rng.normal(0, .05)
        p = np.array([np.cos(a) * .45, np.sin(a) * .45, 0])
        q = p * rng.uniform(.75, 1.25) + [0, 0, -rng.uniform(.02, .22) * (1 + 2 * (rng.random() < .12))]
        w = np.array([-np.sin(a), np.cos(a), 0]) * .045
        parts.append(Mesh([[p - w, p + w, q]], [[unit(p)] * 3], white * .5, METAL))
    return join(parts)


def leanto(world, seed=8):
    """A survival shelter at the edge of the camp, open towards the fire."""
    rng = np.random.default_rng(seed)
    out = [capped([[-1.35, 0, 0], [-1.3, 1.35, .02]], [.045, .035], np.ones(3), BARK, 9), capped([[1.35, 0, 0], [1.3, 1.38, -.02]], [.045, .035], np.ones(3), BARK, 9),
           capped([[-1.6, 1.30, 0], [0, 1.34, .02], [1.6, 1.33, 0]], [.04, .045, .035], np.ones(3), BARK, 9)]
    P, A, B = [], [], []
    for x in np.linspace(-1.4, 1.4, 15):
        a, b = np.array([x + rng.normal(0, .03), 1.42, -.06]), np.array([x + rng.normal(0, .08), 0, 1.9 + rng.normal(0, .1)])
        out.append(capped([a, (a + b) / 2 + rng.normal(0, .02, 3), b], [.018, .022, .026], np.ones(3) * rng.uniform(.7, 1), BARK, 7))
    V, U, K = [], [], []
    for _ in range(300):
        s, x = rng.uniform(0, 1), rng.uniform(-1.5, 1.5)
        c = np.array([x, 1.46 * (1 - s) + .04, 1.95 * s]) + np.array([0, .5, .36]) * rng.uniform(0, .10)
        d = unit(np.array([rng.normal(0, .35), -.6, .8]))
        w = unit(np.cross(d, [0, .8, .6])) * rng.uniform(.12, .19)
        d = d * rng.uniform(.2, .34)
        q = [c - w - d, c + w - d, c + w + d, c - w + d]
        u = [(19.05, -1), (20.95, -1), (20.95, 1.2), (19.05, 1.2)]
        for t in ((0, 1, 2), (0, 2, 3)):
            V.append([q[i] for i in t]); U.append([u[i] for i in t]); K.append(PINE * rng.uniform(.7, 1.3))
    V = np.array(V)
    N = np.tile(unit([0, .8, .6]), (len(V), 3, 1))
    out.append(Mesh(V, N, K, NEEDLE, U))
    return join(out)


@lru_cache(4)
def wolf(step=0):
    """Side view along +z, standing at the origin."""
    w = [0, .07, -.07][step]

    def f(P):
        d = _cap(P, (0, .62, -.32), (0, .66, .26), .150, .185)
        d = _smin(d, _cap(P, (0, .70, .28), (0, .87, .50), .172, .120), .10)
        d = _smin(d, _cap(P, (0, .90, .52), (0, .87, .64), .108, .076), .06)
        d = _smin(d, _cap(P, (0, .855, .66), (0, .825, .82), .054, .036), .04)
        d = _smin(d, _cap(P, (0, .64, -.40), (0, .34, -.66), .062, .070), .06)
        for s in (-1, 1):
            d = _smin(d, _cap(P, (s * .055, .96, .50), (s * .070, 1.075, .47), .036, .008), .025)
            d = _smin(d, _cap(P, (s * .085, .58, .24), (s * .085, .30, .24 + s * w), .086, .048), .05)
            d = _smin(d, _cap(P, (s * .085, .30, .24 + s * w), (s * .085, .02, .26 + s * w * 1.8), .045, .042), .03)
            d = _smin(d, _cap(P, (s * .085, .56, -.32), (s * .085, .32, -.40 - s * w), .105, .052), .05)
            d = _smin(d, _cap(P, (s * .085, .32, -.40 - s * w), (s * .085, .02, -.34 - s * w * 1.8), .045, .042), .03)
        return d + .012 * np.sin(P[..., 1] * 61) * np.sin(P[..., 2] * 53) * np.sin(P[..., 0] * 47)
    body = solid(f, (-.30, -.04, -.82), (.30, 1.14, .88), .018, hexc("#5B554D") * .95, PELT)
    rng = np.random.default_rng(step)               # shaggy winter coat
    i = rng.integers(0, len(body.V), 9000)
    p, n = body.V[i, 0], body.N[i, 0]
    thick = np.clip((p[:, 1] - .30) / .3, .12, 1) * np.where(p[:, 2] > .58, .22, 1)
    d = unit(n * .55 + np.array([0, -.35, -.9]) + rng.normal(0, .18, (len(i), 3)))
    tip = p + d * (rng.uniform(.03, .085, len(i)) * thick)[:, None]
    w = unit(np.cross(d, n)) * .0045
    return pin(join([body, Mesh(np.stack([p - w, p + w, tip], 1), np.repeat(n[:, None], 3, 1), hexc("#6A635A") * rng.uniform(.45, 1.35, (len(i), 1)), PELT)]))


@lru_cache(32)
def eyes(bright=1., gap=.056, size=.0145):
    c = np.array([1.9, 1.25, .30]) * bright
    return join([ball([s * gap, .925, .618], size, c, GLOW, 8) for s in (-1, 1)])


# ---------------------------------------------------------------- story props
def tracks(W, z0, z1, side=0., drift=0., gap=.68, seed=3):
    """Boot prints in the snow, from z0 to z1. drift moves them sideways as they go."""
    rng = np.random.default_rng(seed)
    out, z, i, d = [], z0, 0, np.sign(z1 - z0)
    prof = np.array([[.001, .003], [.55, .004], [.82, .010], [.95, .030], [1.10, .036], [1.32, .020], [1.55, -.004]])
    while (z1 - z) * d > 0:
        x = side + drift * (z - z0) / (z1 - z0)
        yaw = np.degrees(np.arctan2(float(path_x(z + d * .4)) - float(path_x(z)) + drift * .4 / abs(z1 - z0), .4 * d)) + (6 if i % 2 else -6) + rng.normal(0, 3)
        for part, (oz, sx, sz) in enumerate(((.055, .048, .085), (-.085, .038, .048))):
            m = lathe(prof * [1, 1], (.5, .5, .5), SNOWM, 18)
            q = np.hypot(m.V[..., 0], m.V[..., 2]).mean(1)
            m.K = (np.array([.27, .31, .40]) + np.array([.50, .50, .48]) * np.clip((q - .75) / .35, 0, 1)[:, None]).astype(np.float32)
            m.V = m.V * np.array([sx, 1, sz], np.float32)
            m.N = unit(m.N * np.array([.6, 1, .6])).astype(np.float32)
            m.N *= np.sign(m.N[..., 1:2] + 1e-9)
            p = W.at(x + (.10 if i % 2 else -.10), z)
            R = rot(yaw)
            out.append(m.moved(R, p + R @ [0, 0, oz] + [0, .012, 0]))
        z += d * gap * rng.uniform(.92, 1.08)
        i += 1
    return join(out)


@lru_cache(4)
def mug():
    """A blue enamel cup full of water, standing on y=0. Its handle points along +x."""
    blue, rim = hexc("#2E5E8C"), hexc("#D8D6CC")
    out = [lathe([[.001, .002], [.040, .002], [.047, .010], [.048, .086], [.051, .092]], blue, SMOOTH, 36), lathe([[.051, .092], [.0535, .0945], [.051, .0965], [.046, .093]], rim * .8, SMOOTH, 36),
           lathe([[.046, .094], [.0455, .070], [.045, .060]], rim * .55, SMOOTH, 36), lathe([[.0455, .074], [.02, .0742], [.0005, .0742]], hexc("#33474C") * .8, SMOOTH, 30)]
    a = np.linspace(-1.35, 1.35, 12)
    out.append(tube(np.stack([.046 + .034 * np.cos(a), .050 + .030 * np.sin(a), 0 * a], 1), np.full(12, .0048), blue, SMOOTH, 10))
    return join(out)


def sapling(seed=6, height=2.5, twigs=5):
    """A thin bare tree, to tie things to."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 9)
    p = np.stack([.05 * np.sin(s * 5), s * height - .1, .04 * np.sin(s * 4 + 1)], 1)
    out = [tube(p, .026 * (1 - .75 * s), np.ones(3) * .9, BARK, 10)]
    for k in range(twigs):
        b, a = p[rng.integers(6, 9)], rng.uniform(0, 6.28)
        d, ln = np.array([np.cos(a), rng.uniform(.4, 1.1), np.sin(a)]), rng.uniform(.2, .45)
        out.append(tube([b, b + d * ln * .5 + rng.normal(0, .02, 3), b + d * ln], [.009, .006, .002], np.ones(3) * .85, BARK, 6))
    return join(out)


@lru_cache(4)
def trunk(length=8.6, r=.20, seed=5):
    """A fallen pine lying along +z from the origin, snow along its top, short broken branches at its sides."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 40)
    p = np.stack([.05 * np.sin(s * 5), .03 * np.sin(s * 7), s * length], 1)
    rad = r * (1.12 - .25 * s)
    out = [capped(p, rad, np.ones(3) * .85, TREE, 26, .05, 1)]
    a, u = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(.01, .99, 400), indexing="ij")          # a worn strip of snow
    wide = .95 * (.75 + .5 * noise(u * 30, a * 0 + 3))
    R = np.interp(u, s, rad) * 1.03 + .032 * np.clip(1 - a * a, 0, 1) ** .7 * (.5 + noise(u * 70, a * 3 + 9))
    c = np.stack([np.interp(u, s, p[:, k]) for k in range(3)], -1)
    out.append(_rough(c + np.stack([np.sin(a * wide) * R, np.cos(a * wide) * R, 0 * a], -1), (.80, .84, .92), 2))
    for _ in range(13):
        k, sd = rng.integers(3, 38), rng.choice([-1, 1])
        d = unit([sd, rng.uniform(-.5, .25), rng.normal(0, .5)])
        ln = rng.uniform(.25, .7)
        out.append(tube([p[k], p[k] + d * ln * .6, p[k] + d * ln + [0, -.04, 0]], [.030, .020, .007], np.ones(3) * .8, TREE, 7))
    m = join(out)
    return m


def scarf(a, b, t=0.):
    """A yellow scarf knotted round a thin tree at a and pulled tight to another one at b. The loose end moves in the wind."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    yel, pale = hexc("#E8AC22"), hexc("#EFE6CF")

    def strip(c, wide, wv, ruck=.012, ends=False):
        n, q = len(c), np.linspace(-.5, .5, 11)
        wide, wv = np.broadcast_to(wide, n), np.broadcast_to(np.asarray(wv, float), (n, 3))
        nn = unit(np.cross(np.gradient(c, axis=0), wv))
        V = c[:, None] + wv[:, None] * (q[None] * wide[:, None])[..., None] + nn[:, None] * (ruck * np.sin(q[None] * 21 + np.arange(n)[:, None] * .22))[..., None]
        N = unit(np.cross(np.gradient(V, axis=0), np.gradient(V, axis=1)))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        U = np.stack(np.broadcast_arrays(q[None] * 24, s[:, None] * 105), -1)
        m = grid(V, N, yel, CLOTH, U)
        sm = np.tile(np.broadcast_to(s[:-1, None], (n - 1, 10)).reshape(-1), 2)
        far = s[-1] - sm
        band = ends & (((far > .07) & (far < .10)) | ((far > .13) & (far < .16)))      # two pale stripes near the end
        m.K = np.where(band[:, None], pale, yel).astype(np.float32)
        back = Mesh(m.V[:, ::-1] - m.N[:, ::-1] * .004, -m.N[:, ::-1], m.K, m.M, m.U[:, ::-1])
        return join([m, back])
    out, up = [], np.array([0, 1., 0])
    s = np.linspace(0, 1, 40)[:, None]
    out.append(strip(a + (b - a) * s - up * .035 * np.sin(np.pi * s), .07 + .10 * np.sin(np.pi * s[:, 0]) ** .6, up))      # the tight part
    side = unit(np.cross(up, b - a))
    for e, k in ((a, 1.), (b, .8)):                          # loops and knots
        w = np.linspace(0, 6.3, 26)
        for dy in (-.022, .022):
            out.append(tube(e + np.stack([.034 * np.cos(w), dy + .010 * np.sin(w * 2), .034 * np.sin(w)], 1), np.full(26, .019 * k), yel, CLOTH, 12, .10, 1, uv=(12, 105)))
        out.append(ball(e - side * .045, [.036 * k, .040 * k, .034 * k], yel * .92, CLOTH, 14, .5, 4))
    q = np.linspace(0, 1, 60)
    blow = .10 * np.sin(t * 2.1 - q * 4) * q + .05 * np.sin(t * 5.3 - q * 9) * q + .12 * q
    c = a - side * (.06 + .03 * q)[:, None] - up * (.52 * q)[:, None] + unit(b - a) * blow[:, None]
    out.append(strip(c, .07 + .11 * q ** .5, unit(b - a), .009, True))
    return join(out)


def _line(pts, w, col, y=.0009):
    p = np.asarray(pts, float)
    d = unit(np.gradient(p, axis=0))
    n = np.stack([-d[:, 1], d[:, 0]], 1) * w / 2
    a, b = p - n, p + n
    f = lambda q: np.stack([q[:, 0], q[:, 1], np.full(len(q), -y)], 1)
    a, b = f(a), f(b)
    V = np.concatenate([np.stack([a[:-1], b[:-1], b[1:]], 1), np.stack([a[:-1], b[1:], a[1:]], 1)])
    return Mesh(V, np.tile([0., 0, -1], (len(V), 3, 1)), col, LEATHER)


@lru_cache(4)
def drawing(age=7):
    """A child's crayon drawing on folded paper, facing -z: a house, the sun, two people holding hands."""
    rng = np.random.default_rng(12)
    x, y = np.meshgrid(np.linspace(-.075, .075, 13), np.linspace(-.10, .10, 17), indexing="ij")
    z = .0035 * np.abs(np.sin(y * 15.7)) + .002 * np.sin(x * 30 + y * 12)
    paper = grid(np.stack([x, y, z], -1), np.tile([0., 0, -1], x.shape + (1,)), hexc("#E9E2D0") * .82, LEATHER)
    red, blue, yel, grn, blk, brn = map(hexc, ("#C2342B", "#2C5FA8", "#E8A91C", "#3E8A45", "#2B2B30", "#7A4A28"))
    out = [paper]

    def scrib(pts, col, w=.0021, wob=.0010, n=26):
        p = np.asarray(pts, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], n)
        q = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)
        out.append(_line(q + np.cumsum(rng.normal(0, wob * .35, q.shape), 0) * .5 + rng.normal(0, wob * .3, q.shape), w, col * rng.uniform(.85, 1.1), .0025))
    circ = lambda cx, cy, r, a=0, b=6.6: [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(a, b, 22)]
    scrib(circ(.048, .070, .013), yel, .003); scrib(circ(.048, .070, .007), yel, .004)
    for a in np.linspace(0, 6.28, 10)[:-1]:
        scrib([(.048 + .018 * np.cos(a), .070 + .018 * np.sin(a)), (.048 + .027 * np.cos(a), .070 + .027 * np.sin(a))], yel, n=6)
    scrib([(-.062, -.030), (-.062, .018), (-.012, .018), (-.012, -.030), (-.062, -.030)], red); scrib([(-.069, .017), (-.037, .050), (-.004, .017)], brn, .003)
    scrib([(-.043, -.030), (-.043, -.006), (-.031, -.006), (-.031, -.030)], blue)
    for i in range(9):
        scrib([(-.070 + i * .0165, -.034 + rng.normal(0, .002)), (-.062 + i * .0165, -.030), (-.055 + i * .0165, -.036)], grn, .0026, n=8)
    for cx, h, c in ((.018, .046, blue), (.046, .030, red)):          # big one and small one
        b = -.030
        scrib(circ(cx, b + h, h * .16), blk); scrib([(cx, b + h * .83), (cx, b + h * .36)], c, .0035, n=10)
        scrib([(cx - h * .16, b), (cx, b + h * .36), (cx + h * .16, b)], blk, n=12); scrib([(cx - h * .24, b + h * .52), (cx, b + h * .70), (cx + h * .24, b + h * .52)], blk, n=12)
        for sx in (-1, 1):
            scrib([(cx + sx * h * .055, b + h * 1.02), (cx + sx * h * .055, b + h * 1.05)], blk, .0022, n=4)
        scrib([(cx - h * .07, b + h * .95), (cx, b + h * .92), (cx + h * .07, b + h * .95)], blk, .0016, n=6)
    G5 = dict(C=[[(1, .85), (.5, 1), (0, .5), (.5, 0), (1, .15)]], O=[[(.5, 1), (0, .5), (.5, 0), (1, .5), (.5, 1)]], M=[[(0, 0), (.1, 1), (.5, .35), (.9, 1), (1, 0)]], E=[[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .5), (.8, .5)]],
              H=[[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, .5), (1, .5)]])
    for word, x0, y0, c in (("COME", -.060, -.066, blue), ("HOME", -.052, -.091, red), ("MOM", .018, -.080, grn)):
        for i, ch in enumerate(word):
            for st in G5[ch]:
                scrib([(x0 + i * .0165 + q[0] * .0115 + .001 * rng.normal(), y0 + q[1] * .018 + .001 * i % .003) for q in st], c, .0026, n=16)
    return pin(join(out), "y")


@lru_cache(8)
def recorder(on=True):
    """A small voice recorder, standing along +y, front facing -z."""
    k = hexc("#8C9096")
    out = [box([.036, .100, .015], k * .55, METAL, .25), box([.026, .026, .003], hexc("#0B1512"), SMOOTH).moved(t=[0, .026, -.0075]), box([.020, .0035, .003], hexc("#7FD6A0") * (.8 if on else .05), GLOW).moved(t=[-.001, .030, -.0092]),
           ball([0, -.010, -.0075], [.0085, .0085, .003], hexc("#C2281E"), SMOOTH, 12), ball([.011, .043, -.0078], .0022, np.array([4., .15, .06]) * (1 if on else .03), GLOW, 7)]
    for i in range(5):
        out.append(box([.018, .0014, .002], k * .2, SMOOTH).moved(t=[0, -.028 - i * .0042, -.0076]))
    return pin(join(out), "y")


@lru_cache(4)
def figure(raised=False):
    """Someone in a hooded coat, standing still, arms down (raised=True: one hand holds something up in front). Faces +z."""
    def f(P):
        d = _cap(P, (0, 1.02, 0), (0, 1.42, 0), .205, .185)
        d = _smin(d, _cap(P, (0, .72, 0), (0, 1.05, 0), .235, .205), .06)
        d = _smin(d, _cap(P, (0, 1.62, .01), (0, 1.70, .015), .118, .112), .05)
        for s in (-1, 1):
            if raised and s < 0:
                d = _smin(d, _cap(P, (-.20, 1.42, 0), (-.30, 1.15, .08), .082, .068), .05)
                d = _smin(d, _cap(P, (-.30, 1.15, .08), (-.33, 1.25, .36), .066, .052), .03)
                d = _smin(d, _cap(P, (-.33, 1.26, .39), (-.335, 1.27, .46), .046, .040), .02)
            else:
                d = _smin(d, _cap(P, (s * .20, 1.42, 0), (s * .285, 1.06, .02), .082, .068), .05)
                d = _smin(d, _cap(P, (s * .285, 1.06, .02), (s * .27, .76, .07), .066, .052), .03)
                d = _smin(d, _cap(P, (s * .27, .74, .07), (s * .265, .64, .08), .045, .035), .02)
            d = _smin(d, _cap(P, (s * .105, .78, 0), (s * .12, .10, 0), .098, .070), .04)
            d = _smin(d, _cap(P, (s * .12, .06, -.03), (s * .13, .05, .13), .062, .052), .03)
        face = np.linalg.norm((P - [0, 1.655, .125]) / [.075, .10, .07], axis=-1) - 1
        return np.maximum(d, -face * .07) + .006 * np.sin(P[..., 1] * 34 + P[..., 0] * 11) * np.sin(P[..., 0] * 27 + P[..., 2] * 19)
    m = solid(f, (-.45, -.03, -.35), (.45, 1.90, .56 if raised else .35), .017, hexc("#30363A") * .75, CLOTH)
    m.U = np.stack([m.V[..., 0] * 40 + m.V[..., 2] * 40, m.V[..., 1] * 55], -1)
    return m


LANTERN = np.array([-.335, 1.085, .47])


@lru_cache(2)
def tomas():
    """The same coat with the man inside it: an old face and a grey beard, deep in the hood, a lantern in his right hand (its flame is at LANTERN)."""
    f = figure(True)
    K = np.array(f.K) * np.array([1.9, 1.7, 1.5])
    rng = np.random.default_rng(3)
    skin, grey = hexc("#9A6B50"), hexc("#A8A39A")
    out = [Mesh(f.V, f.N, K, f.M, f.U), ball([0, 1.665, .060], [.070, .098, .070], skin, SMOOTH, 22), ball([0, 1.660, .134], [.013, .024, .018], skin * .95, SMOOTH, 10)]
    for s in (-1, 1):
        out += [ball([s * .027, 1.683, .1215], [.0135, .0075, .006], hexc("#1B1512"), SMOOTH, 8), ball([s * .029, 1.701, .122], [.021, .0060, .010], grey * .6, SNOWM, 8, .5, s),
                ball([s * .036, 1.655, .105], [.022, .020, .020], skin * 1.05, SMOOTH, 10)]
    x, y, z = LANTERN
    iron = hexc("#3A3D40")
    for h, r in ((-.095, .052), (.085, .046)):
        out.append(lathe([[.001, h - .010], [r, h - .010], [r + .004, h], [r, h + .010], [.001, h + .014]], iron, SMOOTH, 20).moved(t=LANTERN))
    for a in np.arange(4) * np.pi / 2 + .5:
        out.append(tube([[x + .046 * np.cos(a), y - .09, z + .046 * np.sin(a)], [x + .046 * np.cos(a), y + .08, z + .046 * np.sin(a)]], [.0035, .0035], iron, SMOOTH, 6))
    a = np.linspace(0, np.pi, 12)
    out.append(tube(np.stack([x + .045 * np.cos(a), y + .09 + .075 * np.sin(a), 0 * a + z], 1), np.full(12, .003), iron, SMOOTH, 6))
    for _ in range(420):                                     # the beard, lock by lock
        a, h = rng.uniform(-1.25, 1.25), rng.uniform(0, 1)
        b = np.array([.064 * np.sin(a), 1.632 - .050 * h + .018 * abs(a), .060 + .066 * np.cos(a)])
        d = np.array([.25 * np.sin(a) + rng.normal(0, .15), -1, .45 * np.cos(a)])
        ln = rng.uniform(.030, .060)
        out.append(tube([b, b + d * ln * .5, b + d * ln + [0, 0, -.006]], [.0052, .0045, .0012], grey * rng.uniform(.55, 1.), CLOTH, 5))
    return join(out)


def _rough(V, col, seed=0):
    """Hand-cut snow: soft normals and a little colour change from a grid of points."""
    N = unit(np.cross(np.gradient(V, axis=0), np.gradient(V, axis=1)))
    m = grid(V, N, col, SNOWM)
    c = m.V.mean(1)
    k = noise(c[:, 0] * 5 + c[:, 1] * 4 + seed, c[:, 2] * 5 + 9) * .5 + noise(c[:, 0] * 19 + c[:, 1] * 15, c[:, 2] * 19 + seed) * .5
    m.K = (np.asarray(col) * (.72 + .36 * k)[:, None]).astype(np.float32)
    return m


@lru_cache(4)
def den(elev=60., rh=.085, wide=1.15, high=1.05):
    """A small room dug in a snowdrift, seen from inside, floor at y=0. An air hole goes through the roof, towards +z at this angle."""
    e = np.radians(elev)
    d = np.array([0, np.sin(e), np.cos(e)])
    A = axes(d, (0, 0, -1))
    th = np.r_[np.linspace(rh, .35, 14), np.linspace(.38, 2.75, 100)]
    a = np.linspace(0, 2 * np.pi, 201)
    T, P = np.meshgrid(th, a, indexing="ij")
    q = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1) @ A.T
    r = 1 / np.sqrt((q[..., 0] / wide) ** 2 + (q[..., 1] / high) ** 2 + (q[..., 2] / wide) ** 2)
    u, v = q[..., 0] * 3 + q[..., 1] * 2.1 + 20, q[..., 2] * 3 - q[..., 1] * 2.3 + 20
    dent = (noise(u, v) - .5) * .16 + np.abs(noise(u * 2.6, v * 2.6) - .5) * .13 + (noise(u * 9, v * 9) - .5) * .018          # scoop marks
    V = q * (r + dent * np.clip((T - rh) / .25, 0, 1))[..., None]
    wall = np.stack([V[0] + d * s for s in (.17, .11, .05)])
    return _rough(np.concatenate([wall, V]), (.80, .85, .93))


def drift(depth=.2, wide=1.5, high=1.25, open_=.40):
    """A snowdrift with a hollow dug into its -z side. depth: how far in she has got, in metres."""
    x, y = np.meshgrid(np.linspace(-1, 1, 260), np.linspace(0, 1, 190), indexing="ij")
    X, Y = x * wide * 1.6, y * 1.72                          # a face that leans back, then rounds over the top
    top = high * np.exp(-(X / (wide * 1.15)) ** 4)
    f = np.clip(Y / 1.72, 0, 1)
    H, Z = top * np.sin(f * np.pi / 2) ** .9, -.50 + 1.5 * f ** 2 + .16 * X ** 2
    Z = Z + (noise(X * 1.6 + 4, Y * 2 + 3) - .5) * .22 + (noise(X * 6, H * 7) - .5) * .035
    rr = np.hypot(X / open_, (H - .42) / (open_ * .95)) * (1 + .20 * (noise(X * 5 + 9, H * 5) - .5))
    hole = 1 / (1 + np.exp((rr - 1) * 7))
    Z = Z + hole * depth + (np.abs(noise(X * 9, H * 9 + 5) - .5) * .11 - .02) * hole
    m = _rough(np.stack([X, H - .03, Z], -1), (.80, .84, .92), 3)
    q = m.V.mean(1)
    inside = 1 / (1 + np.exp((np.hypot(q[:, 0] / open_, (q[:, 1] - .39) / (open_ * .95)) - .92) * 6))
    m.K = (m.K * (1 - np.outer(inside, [.80, .72, .58]) * min(depth / .5, 1))).astype(np.float32)          # daylight fades to blue inside
    return m


@lru_cache(4)
def chocolate(rows=3):
    """The rest of a chocolate bar in plain silver foil, standing along +y, facing -z."""
    br = hexc("#5A2E18")
    out = [box([.062, .062, .011], hexc("#8E939C"), SNOWM, .3).moved(t=[0, -.030, .002])]
    for i in range(3):
        for j in range(rows):
            out.append(box([.0185, .0185, .010], br * (1 + .12 * ((i + j) % 2)), SNOWM, .35).moved(t=[(i - 1) * .0190, .012 + j * .0190, 0]))
    out.append(box([.054, .026, .002], hexc("#7A2E3A"), SNOWM, .3).moved(t=[0, -.036, -.0045]))        # a plain paper band
    rng = np.random.default_rng(4)
    for i in range(9):                                       # torn foil
        out.append(ball([-.029 + i * .0072, .004 + rng.uniform(-.004, .004), -.006], [.006, .007, .002], hexc("#A4A9B2"), SNOWM, 7, .9, i))
    return pin(join(out), "y")


STROKES = dict(M=[[(0, 0), (.1, 1), (.5, .35), (.9, 1), (1, 0)]], A=[[(0, 0), (.5, 1), (1, 0)], [(.2, .38), (.8, .38)]], R=[[(0, 0), (0, 1), (.8, .95), (.85, .6), (0, .5), (1, 0)]], P=[[(0, 0), (0, 1), (.85, .9), (.85, .55), (0, .45)]],
               C=[[(1, .85), (.5, 1), (0, .5), (.5, 0), (1, .15)]], K=[[(0, 0), (0, 1)], [(.9, 1), (0, .45), (1, 0)]], E=[[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, .5), (.8, .5)]], D=[[(0, 0), (0, 1), (.7, .85), (1, .5), (.7, .15), (0, 0)]],
               B=[[(0, 0), (0, 1), (.8, .9), (.75, .58), (0, .52), (.95, .4), (.9, .08), (0, 0)]], Y=[[(0, 1), (.5, .5), (1, 1)], [(.5, .5), (.5, 0)]])


@lru_cache(4)
def case(word="MARA", tag=True):
    """A small dented metal case, standing upright, facing -z, with a paper tag. The tag says who packed it."""
    k, dark = hexc("#5E7068"), hexc("#23282A")
    out = [box([.34, .23, .10], k, SMOOTH, .22), box([.346, .010, .106], dark, SMOOTH, .3).moved(t=[0, .045, 0])]
    for s in (-1, 1):
        out.append(box([.034, .050, .012], hexc("#A9ABA6"), METAL, .25).moved(t=[s * .118, .045, -.054]))
        for y in (-.105, .105):                              # worn corners
            out.append(ball([s * .155, y * .97, -.036], [.014, .013, .014], hexc("#8C8F8A"), SMOOTH, 10))
    a = np.linspace(0, np.pi, 14)
    out.append(tube(np.stack([.062 * np.cos(a), .112 + .036 * np.sin(a) ** .6, 0 * a], 1), np.full(14, .0085), dark, SMOOTH, 10))
    rng = np.random.default_rng(6)
    for _ in range(9):                                       # scratches
        p, d = rng.uniform([-.14, -.10], [.14, .02]), rng.normal(0, .03, 2) * [1, .5]
        out.append(_line([p, p + d * .5 + rng.normal(0, .002, 2), p + d], .0014, k * 1.7, .0508))
    if tag:
        x, y = np.meshgrid(np.linspace(-.092, .092, 9), np.linspace(-.047, .047, 7), indexing="ij")
        out.append(grid(np.stack([x, y - .040, -.0530 - .003 * np.sin(x * 30) ** 2], -1), np.tile([0., 0, -1], x.shape + (1,)), hexc("#E8DFC6") * .80, LEATHER))
        out.append(tube([[-.082, .002, -.058], [-.060, .040, -.066], [-.035, .108, -.050], [-.03, .13, -.012]], np.full(4, .0016), hexc("#B99B66"), CLOTH, 6))

        def write(tx, x0, y0, w, h, gap, th, col, wob):
            for i, ch in enumerate(tx):
                for st in STROKES.get(ch, []):
                    p = np.array(st, float) * [w, h] + [x0 + i * gap, y0]
                    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                    t = np.linspace(0, s[-1], 18)
                    q = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)
                    out.append(_line(q + rng.normal(0, wob, 2) + np.cumsum(rng.normal(0, wob * .3, q.shape), 0) * .5, th, col, .0572))
        write("PACKED BY", -.082, -.013, .0062, .0095, .0092, .0014, hexc("#4A4640"), .0001)
        write(word, -.074, -.074, .028, .044, .040, .0048, hexc("#1B2A5C"), .0007)
        out.append(_line([(-.082, -.080), (.082, -.080)], .0010, hexc("#4A4640"), .0570))
    return pin(join(out), "y")


def mail(W, spots, n=90, seed=4):
    """Cut mail sacks and the letters that fell out. spots: (side, z, size) for each sack."""
    rng = np.random.default_rng(seed)
    out, canvas = [], hexc("#8A7A58")
    tones = [hexc(c) for c in ("#E9E2D0", "#D9C7A0", "#C9D6DE", "#E7B9B0", "#F0EBDD", "#B98F5C", "#F1D684")]
    for i, (x, z, s) in enumerate(spots):
        c, a = W.at(x, z), rng.uniform(-40, 40)
        t = np.linspace(0, 1, 14)
        p = np.stack([.05 * np.sin(t * 5 + i), .17 * s * (1 - .45 * t), (t - .5) * .95 * s], 1)
        r = s * np.interp(t, [0, .06, .3, .7, .92, 1], [.02, .16, .24, .21, .15, .19])
        sack = tube(p, r, canvas * rng.uniform(.75, 1.1), CLOTH, 40, .10, i, uv=(60, 110))
        sack.V[..., 1] = np.maximum(sack.V[..., 1] * .82, -.02)
        inner = ball([p[-1, 0], p[-1, 1] * .8, p[-1, 2] - .03], [.155 * s, .13 * s, .04], DARK * .4, LEATHER, 12)
        out += [m.moved(rot(a), c) for m in (sack, inner)]
        d = rot(a) @ [0, 0, 1.]
        for _ in range(n // len(spots)):
            q = c + d * (.45 * s + abs(rng.normal(0, .55))) + np.array([rng.normal(0, .38), 0, rng.normal(0, .30)])
            q[1] = float(W.y(q[0], q[2])) + rng.uniform(.008, .045)
            wd = rng.uniform(.15, .24)
            col = tones[rng.integers(len(tones))] * rng.uniform(.75, 1.)
            letter = [box([wd, .005, wd * .66], col, LEATHER, .2)]
            letter.append(box([.024, .002, .028], hexc(["#A32A1E", "#2C5FA8", "#3E8A45"][rng.integers(3)]), LEATHER).moved(t=[wd * .5 - .022, .0032, wd * .33 - .024]))
            for k in range(3):
                letter.append(box([wd * .34, .001, .0035], hexc("#3A3A44"), LEATHER).moved(t=[-.01, .0032, .012 - k * .014]))
            out.append(join(letter).moved(rot(rng.uniform(0, 360), rng.normal(0, 13), rng.normal(0, 13)), q))
    return join(out)


@lru_cache(8)
def crumple(seed=0):
    """A crumpled catalog page, about as big as a fist."""
    rng = np.random.default_rng(seed)
    t, a = np.meshgrid(np.linspace(0, np.pi, 26), np.linspace(0, 2 * np.pi, 51), indexing="ij")
    d = np.stack([np.sin(t) * np.cos(a), np.cos(t), np.sin(t) * np.sin(a)], -1)
    f = np.full(t.shape, 1.)
    for _ in range(26):                                      # flat faces and sharp folds
        f = np.minimum(f, rng.uniform(.62, .95) / np.maximum(d @ unit(rng.normal(size=3)), .12))
    V = d * (f * .062)[..., None]
    g = grid(V, d, hexc("#E6DFCF"), LEATHER)
    n = unit(np.cross(g.V[:, 1] - g.V[:, 0], g.V[:, 2] - g.V[:, 0]))
    c = g.V.mean(1)
    n *= np.sign((n * c).sum(1, keepdims=True) + 1e-9)
    ink = noise(c[:, 0] * 90 + seed * 7 + 40, c[:, 1] * 260 + c[:, 2] * 90 + 40)
    k = np.where((ink > .74)[:, None], hexc("#6F9A6A"), np.where((ink < .24)[:, None], hexc("#55565E"), hexc("#E6DFCF")))
    return Mesh(g.V, np.repeat(n[:, None], 3, 1), k * .85, LEATHER, g.U)
