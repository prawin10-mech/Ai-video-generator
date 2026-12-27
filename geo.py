"""Everything in the world, built from triangles. No downloaded models."""
from functools import lru_cache
import numpy as np
from skimage.measure import marching_cubes

GROUND, BARK, LEAF, CLOTH, SMOOTH, STONE, PELT, LITTER, TREE, NEEDLE, WATER, GLOW, LEATHER, METAL, SNOWM = range(15)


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
    return solid(f, (-.10, -.125, -.035), (.066, .035, .205), .0032, GLOVE, LEATHER)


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
    out.append(tube(c, rad, sleeve, CLOTH, 26, .02, side, uv=(26, 95)))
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
        g = (noise(x * .16 + 9 + self.seed, z * .16) - .5) * 1.9 * np.clip((d - 1) / 5, 0, 1) + (noise(x * .8, z * .8) - .5) * .14 + .20 * np.clip((d - .7) / 1.2, 0, 1)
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
        ferns = [(rng.choice([-1, 1]) * (1.1 + rng.exponential(2.)), rng.uniform(0, L), fern(rng, rng.uniform(.4, .85), snow)) for _ in range(bushes)]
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
        self.solid.append(leaf_mesh(np.stack([x, self.y(x, z) + rng.uniform(.004, .05, n), z], 1), a, b, col, LITTER, rng.random(n) < .4))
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


def pine(rng, r, clear=99.):
    """Spruce: rings of drooping boughs, each bough a few cards that the engine cuts into needles."""
    H = rng.uniform(9, 17)
    t, pts, trunk = _trunk(rng, r * .85, H, .93)
    out, V, U, K = [trunk], [], [], []
    h, spread = rng.uniform(.9, 2.6), rng.uniform(1.5, 2.2) * (.7 + r)
    if clear < 4.4:                          # trees beside the trail keep their low boughs off it
        h, spread = rng.uniform(2.3, 3.2), min(spread, clear - .9)
    tone = PINE * rng.uniform(.7, 1.25)
    for d in range(5):                       # dead lower sticks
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
        h += rng.uniform(.26, .42) * (1.15 - .4 * h / H)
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
    return capped(p, r * rng.uniform(.75, 1.1, 5), np.ones(3) * rng.uniform(.7, 1.1), BARK, 8, .06, rng.uniform(0, 6))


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
def firepit(seed=2, lit=True):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(12):
        a = i / 12 * 6.283 + rng.normal(0, .06)
        s = rng.uniform(.065, .10)
        out.append(ball([np.cos(a) * .40, s * .45, np.sin(a) * .40], [s * 1.2, s * .85, s], hexc("#777066") * rng.uniform(.5, .9), STONE, 12, .8, rng.uniform(0, 99)))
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
    return join([grid(V, N, hexc("#C9CCD0"), METAL), capped([[0, 0, -.105], [0, .001, -.05], [0, 0, 0]], [.0125, .0115, .0125], np.array([1.2, .8, .6]), BARK, 12)])


@lru_cache(32)
def ferro():
    return join([capped([[0, 0, 0], [0, 0, .075]], [.0045, .0045], hexc("#4A4C50"), METAL, 12), capped([[0, 0, -.045], [0, 0, .002]], [.010, .009], hexc("#D96A1E"), SMOOTH, 14)])


@lru_cache(32)
def radio(on=False):
    """Handheld radio, standing along +y, front facing -z."""
    k = hexc("#26282B")
    out = [box([.062, .125, .032], k, LEATHER), capped([[.020, .06, 0], [.020, .20, 0]], [.0055, .004], k * .8, SMOOTH, 10),
           capped([[-.012, .062, 0], [-.012, .078, 0]], [.008, .008], k * 1.6, SMOOTH, 14), box([.044, .026, .004], hexc("#7FA08A") * (.9 if on else .22), GLOW if on else SMOOTH).moved(t=[0, .034, -.0165])]
    for i in range(6):
        out.append(box([.040, .0022, .003], k * .35, SMOOTH).moved(t=[0, -.045 + i * .0085, -.0165]))
    out.append(ball([-.022, .054, -.0165], .0028, np.array([3., .12, .05]) * (1 if on else .05), GLOW, 7))
    return join(out)


@lru_cache(32)
def plane():
    """The wreck: a small plane, nose down, tail in the air. Tail points +z."""
    white, red = hexc("#C9C5BA"), hexc("#A32A1E")
    z = np.linspace(0, 5.4, 110)
    r = np.interp(z, [0, .3, 1.4, 2.4, 5.4], [.42, .58, .66, .58, .14])
    rng = np.random.default_rng(5)
    body = tube(np.stack([0 * z, .12 * z ** 1.1 * .4, z], 1), r * (1 + .035 * np.interp(z, np.linspace(0, 5.4, 26), rng.normal(size=26)) * (z < 1.6)), white, SMOOTH, 72)
    c = body.V.mean(1)
    ang = np.arctan2(c[:, 1] - .048 * c[:, 2] ** 1.1, np.abs(c[:, 0]))
    stripe = np.abs(ang - .04) < .19
    body.K = np.where(stripe[:, None], red, body.K).astype(np.float32)
    fin = lambda pts, col: Mesh(np.array([[pts[0], pts[1], pts[2]], [pts[0], pts[2], pts[3]]]), np.tile([1., .2, 0], (2, 3, 1)), col, SMOOTH)
    parts = [body]
    for dx in (-.02, .02):
        parts.append(fin([[dx, .5, 4.3], [dx, 1.65, 5.1], [dx, 1.65, 5.6], [dx, .4, 5.45]], red))
    for s in (-1, 1):
        q = Mesh(np.array([[[0, .42, 4.6], [s * 1.35, .46, 5.0], [s * 1.35, .46, 5.4]], [[0, .42, 4.6], [s * 1.35, .46, 5.4], [0, .42, 5.4]]]), np.tile([0, 1., 0], (2, 3, 1)), white, SMOOTH)
        parts.append(q)
        for wz in (1.0, 1.55, 2.1):
            parts.append(box([.03, .26, .34], hexc("#0C1014"), SMOOTH, .3).moved(rot(0, 0, s * 18), [s * np.interp(wz, [0, .3, 1.4, 2.4], [.42, .58, .66, .58]) * .905, .33, wz]))
    wing = np.array([[.3, .55, .9], [3.1, .62, 1.2], [3.3, .60, 1.7], [2.7, .58, 2.0], [.3, .55, 2.1]])
    for k in range(1, 4):
        for dy in (0, -.09):
            parts.append(Mesh((np.array([[wing[0], wing[k], wing[k + 1]]]) + [0, dy, 0]), np.tile([0, 1. if dy == 0 else -1, 0], (1, 3, 1)), white * .95, SMOOTH))
    for i in range(9):                    # torn metal
        a = i / 9 * 6.28
        p = np.array([np.cos(a) * .45, np.sin(a) * .45, 0])
        q = p * rng.uniform(1.1, 1.7) + [0, 0, -rng.uniform(.15, .6)]
        w = np.array([-np.sin(a), np.cos(a), 0]) * .12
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
        d = _smin(d, _cap(P, (0, .70, .28), (0, .88, .52), .125, .085), .10)
        d = _smin(d, _cap(P, (0, .90, .52), (0, .87, .66), .092, .066), .06)
        d = _smin(d, _cap(P, (0, .86, .66), (0, .835, .80), .046, .030), .04)
        d = _smin(d, _cap(P, (0, .64, -.40), (0, .36, -.72), .055, .035), .06)
        for s in (-1, 1):
            d = _smin(d, _cap(P, (s * .055, .96, .50), (s * .070, 1.075, .47), .030, .006), .025)
            d = _smin(d, _cap(P, (s * .085, .58, .24), (s * .085, .30, .24 + s * w), .066, .036), .05)
            d = _smin(d, _cap(P, (s * .085, .30, .24 + s * w), (s * .085, .02, .26 + s * w * 1.8), .034, .030), .03)
            d = _smin(d, _cap(P, (s * .085, .56, -.32), (s * .085, .32, -.40 - s * w), .082, .040), .05)
            d = _smin(d, _cap(P, (s * .085, .32, -.40 - s * w), (s * .085, .02, -.34 - s * w * 1.8), .034, .030), .03)
        return d + .012 * np.sin(P[..., 1] * 61) * np.sin(P[..., 2] * 53) * np.sin(P[..., 0] * 47)
    body = solid(f, (-.30, -.04, -.82), (.30, 1.14, .88), .018, hexc("#5B554D") * .5, PELT)
    rng = np.random.default_rng(step)               # shaggy winter coat
    i = rng.integers(0, len(body.V), 9000)
    p, n = body.V[i, 0], body.N[i, 0]
    thick = np.clip((p[:, 1] - .30) / .3, .12, 1) * np.where(p[:, 2] > .58, .22, 1)
    d = unit(n * .55 + np.array([0, -.35, -.9]) + rng.normal(0, .18, (len(i), 3)))
    tip = p + d * (rng.uniform(.03, .085, len(i)) * thick)[:, None]
    w = unit(np.cross(d, n)) * .0045
    return join([body, Mesh(np.stack([p - w, p + w, tip], 1), np.repeat(n[:, None], 3, 1), hexc("#6A635A") * rng.uniform(.25, .85, (len(i), 1)), PELT)])


@lru_cache(32)
def eyes(bright=1., gap=.056, size=.0145):
    c = np.array([1.9, 1.25, .30]) * bright
    return join([ball([s * gap, .925, .618], size, c, GLOW, 8) for s in (-1, 1)])
