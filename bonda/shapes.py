"""Basic 3D shapes made of triangles."""
import numpy as np
from skimage.measure import marching_cubes

(GROUND, BARK, LEAF, CLOTH, SMOOTH, STONE, PELT, LITTER, TREE, NEEDLE, WATER, GLOW, LEATHER, METAL, SNOWM, PAINT,
 SKIN, COTTON, FURM, TILE, WALL, WOOD, GLASSY, FOODM) = range(24)


def hexc(h):
    return (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.) ** 2.2


class Mesh:
    def __init__(self, V, N, K, M, U=None):
        n = len(V)
        self.V = np.asarray(V, np.float32).reshape(n, 3, 3)
        self.N = np.asarray(N, np.float32).reshape(n, 3, 3)
        self.K = np.broadcast_to(np.asarray(K, np.float32), (n, 3))
        self.M = np.broadcast_to(np.asarray(M, np.uint8), (n,))
        self.U = np.zeros((n, 3, 2), np.float32) if U is None else np.asarray(U, np.float32)

    def moved(self, R=None, t=(0, 0, 0), s=1.):
        t = np.asarray(t, np.float32)
        if R is None and s == 1:
            return Mesh(self.V + t, self.N, self.K, self.M, self.U)
        R = np.eye(3, dtype=np.float32) if R is None else np.asarray(R, np.float32)
        return Mesh((self.V.reshape(-1, 3) @ (R.T * np.float32(s)) + t).reshape(-1, 3, 3), (self.N.reshape(-1, 3) @ R.T).reshape(-1, 3, 3), self.K, self.M, self.U)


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
        caps.append(tube([q - unit(d) * 1e-4, q + unit(d) * 1e-3], [r[k], 1e-4], col, mat, sides))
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
