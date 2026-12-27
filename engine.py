"""Talks to render.c. Compiles it by itself the first time."""
import ctypes as ct
import os
import subprocess
from pathlib import Path
import numpy as np
from geo import Mesh, join, rot

HERE = Path(__file__).parent
SRC, LIB = HERE / "render.c", HERE / "render.so"
if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(SRC), "-o", str(LIB), "-lm"], check=True)
L = ct.CDLL(str(LIB))
FIELDS = """w h jx jy fov time seed exposure pos:3 R:9 sun:3 suncol:3 ambup:3 ambdn:3 zenith:3 horizon:3 glow:3 disc stars aurora clouds
fogdens fograys snow wet lpos:3 lcol:3 lrad torch tcol:3 fire:3 firesize focus focusfull blur far ao melt wind""".split()
SLOT, n = {}, 0
for f in FIELDS:
    a, _, k = f.partition(":")
    SLOT[a] = (n, int(k or 1))
    n += int(k or 1)
SIZE = n
fp, vp = ct.POINTER(ct.c_float), ct.c_void_p
for name, res, args in (("mesh_new", vp, [ct.c_int, fp, fp, fp, fp, ct.POINTER(ct.c_uint8)]), ("mesh_free", None, [vp]), ("mesh_moving", None, [vp]),
                        ("sun_new", vp, [vp, ct.c_int, fp, fp, ct.c_float, ct.c_int, vp]), ("sun_free", None, [vp]),
                        ("cube_new", vp, [vp, ct.c_int, fp, ct.c_int, ct.c_float, vp]), ("cube_free", None, [vp]),
                        ("expose", None, [fp, vp, ct.c_int, vp, vp, fp, ct.c_int, fp, ct.c_float]),
                        ("develop", None, [fp, ct.c_int, ct.c_int] + [ct.c_float] * 5 + [fp] + [ct.c_float] * 3 + [ct.c_uint32, ct.POINTER(ct.c_uint8)])):
    getattr(L, name).restype, getattr(L, name).argtypes = res, args


def F(a):
    return np.ascontiguousarray(a, np.float32)


def _p(a):
    return a.ctypes.data_as(fp)


class GPU:
    """A mesh handed over to the C engine."""

    def __init__(self, m, moving=False):
        V, N, K, U, M = F(m.V), F(m.N), F(m.K), F(m.U), np.ascontiguousarray(m.M, np.uint8)
        self.h = L.mesh_new(len(V), _p(V), _p(N), _p(K), _p(U), M.ctypes.data_as(ct.POINTER(ct.c_uint8)))
        if moving:
            L.mesh_moving(self.h)

    def __del__(self):
        L.mesh_free(self.h)


def handles(ms):
    return (vp * len(ms))(*[m.h for m in ms])


# ---------------------------------------------------------------- light
def night(moon=1.):
    return dict(sun=[-.45, .62, .60], suncol=np.array([.30, .42, .70]) * .30 * moon, ambup=[.012, .020, .040], ambdn=[.005, .007, .013], zenith=[.0012, .0028, .009], horizon=[.005, .010, .022],
                glow=np.array([.02, .035, .06]) * moon, disc=0., stars=.8, aurora=0., clouds=.10, fogdens=.017, fograys=1.4, exposure=1.35, focus=9., focusfull=60., blur=.003)


def dusk():
    return dict(sun=[-.55, .13, .82], suncol=[1.75, .82, .38], ambup=[.21, .25, .34], ambdn=[.10, .09, .09], zenith=[.10, .16, .27], horizon=[.46, .37, .32],
                glow=[1.15, .50, .17], disc=5., stars=.12, aurora=0., clouds=.75, fogdens=.015, fograys=1.1, exposure=1.)


def day():
    return dict(sun=[-.60, .52, .60], suncol=[2.7, 2.2, 1.6], ambup=[.42, .48, .58], ambdn=[.24, .20, .17], zenith=[.20, .34, .58], horizon=[.62, .66, .68],
                glow=[.55, .45, .30], disc=6., stars=0., aurora=0., clouds=.7, fogdens=.012, fograys=1., exposure=.72)


def storm():
    return dict(sun=[-.4, .8, .45], suncol=[.10, .11, .13], ambup=[.30, .34, .40], ambdn=[.15, .16, .18], zenith=[.20, .23, .28], horizon=[.36, .40, .45],
                glow=[.03, .03, .03], disc=0., stars=0., aurora=0., clouds=1., fogdens=.060, fograys=.2, exposure=.95, wind=2.6)


def blend(a, b, t):
    out = {}
    for k in {**a, **b}:
        x, y = np.asarray(a.get(k, b.get(k)), float), np.asarray(b.get(k, a.get(k)), float)
        out[k] = x * (1 - t) + y * t
    out["sun"] = np.asarray(a["sun"], float)       # the direction stays put, so shadows can be reused
    return out


BASE = dict(fov=74, time=0, exposure=1, snow=0, wet=0, lrad=0, lpos=[0, 0, 0], lcol=[0, 0, 0], torch=0, tcol=[1., .93, .80], fire=[0, 0, 0], firesize=0,
            focus=9., focusfull=40., blur=.0045, far=62., ao=.95, melt=0, wind=.7)


class Stage:
    """Holds the still world and reuses its shadows between frames."""

    def __init__(self, meshes):
        self.still = [GPU(m) for m in meshes]
        self.sun, self.cube = {}, {}

    def _sun(self, sun, centre, reach, n):
        spot = tuple(np.round(np.asarray(centre) / 4).astype(int)) + tuple(np.round(np.asarray(sun), 3))
        if spot not in self.sun:
            while len(self.sun) >= 2:
                L.sun_free(self.sun.pop(next(iter(self.sun))))
            c, s = F(np.array(spot[:3]) * 4.), F(sun)
            self.sun[spot] = L.sun_new(handles(self.still), len(self.still), _p(s), _p(c), reach, n, None)
        return self.sun[spot], F(np.array(spot[:3]) * 4.)

    def _fire(self, pos):
        k = tuple(np.round(pos, 3))
        if k not in self.cube:
            while len(self.cube) >= 2:
                L.cube_free(self.cube.pop(next(iter(self.cube))))
            self.cube[k] = L.cube_new(handles(self.still), len(self.still), _p(F(pos)), 900, 26., None)
        return self.cube[k]

    def shoot(self, moments, w, h, post, number=0):
        """moments: list of (settings, moving mesh, particles) averaged into one frame."""
        acc = np.zeros((3, h, w, 4), np.float32)
        n = len(moments)
        for i, (st, mesh, parts) in enumerate(moments):
            st = {**BASE, **st}
            g = [GPU(mesh, True)] if mesh is not None else []
            P = np.zeros(SIZE, np.float32)
            R = rot(*st.pop("ypr"))
            st.update(w=w, h=h, R=np.stack([R[:, 0], R[:, 1], R[:, 2]]), seed=(number * 4 + i) % 4096,
                      jx=((i * .5 + .125) % 1 + (i // 2 % 2) * .25) - .5 if n > 1 else 0, jy=(i + .5) / n - .5 if n > 1 else 0)
            for k, (o, c) in SLOT.items():
                P[o:o + c] = np.asarray(st[k], np.float32).ravel()
            ahead = st["R"][2] * [1, 0, 1]
            still, c = (None, None) if i else self._sun(st["sun"], np.asarray(st["pos"]) + ahead * 8, 21., 2100)
            sm = sm if i else L.sun_new(handles(g), len(g), _p(F(st["sun"])), _p(c), 21., 2100, still)
            cm = cm if i else None
            if not i and st["lrad"] > 0:
                base = self._fire(np.asarray(st.get("lfix", st["lpos"]), float))
                cm = L.cube_new(handles(g), len(g), _p(F(st.get("lfix", st["lpos"]))), 900, 26., base)
            q = F(parts).reshape(-1, 12) if parts is not None and len(parts) else np.zeros((0, 12), np.float32)
            ms = self.still + g
            L.expose(_p(P), handles(ms), len(ms), sm, cm, _p(q), len(q), _p(acc), 1 / n)
        L.sun_free(sm)              # shadows are shared by the sub-frames
        if cm:
            L.cube_free(cm)
        out = np.zeros((h, w, 3), np.uint8)
        p = {**dict(blur=st["blur"], bloom=.55, vig=.36, grain=.007, sat=.90, tint=(1, 1, 1), lids=0, fade=0, red=0), **post}
        L.develop(_p(acc), w, h, p["blur"], p["bloom"], p["vig"], p["grain"], p["sat"], _p(F(p["tint"])), p["lids"], p["fade"], p["red"], number + 1, out.ctypes.data_as(ct.POINTER(ct.c_uint8)))
        return out
