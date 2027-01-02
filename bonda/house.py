"""The home: kitchen and living corner, and the things in it."""
from functools import lru_cache
import numpy as np
from shapes import (COTTON, FOODM, GLASSY, GLOW, METAL, SKIN, SMOOTH, TILE, WALL, WOOD, LEAF, Mesh, ball, box, grid, hexc, join, lathe, rot, tube, unit)


def wall(p0, u, v, n, col, holes=()):
    """Flat wall with square holes. holes: (u0, u1, v0, v1) in meters."""
    p0, u, v = map(lambda a: np.asarray(a, float), (p0, u, v))
    U, H = np.linalg.norm(u), np.linalg.norm(v)
    us = np.unique(np.r_[np.linspace(0, U, 18), [h[i] for h in holes for i in (0, 1)]])
    vs = np.unique(np.r_[np.linspace(0, H, 12), [h[i] for h in holes for i in (2, 3)]])
    a, b = np.meshgrid(us, vs, indexing="ij")
    m = grid(p0 + (u / U) * a[..., None] + (v / H) * b[..., None], np.tile(np.asarray(n, float), a.shape + (1,)), col, WALL)
    c = m.V.mean(1) - p0
    cu, cv = c @ (u / U), c @ (v / H)
    keep = np.ones(len(c), bool)
    for h in holes:
        keep &= ~((cu > h[0]) & (cu < h[1]) & (cv > h[2]) & (cv < h[3]))
    return Mesh(m.V[keep], m.N[keep], m.K[keep], m.M[keep])


def at(m, x, y, z, yaw=0.):
    return m.moved(rot(yaw), [x, y, z])


@lru_cache(4)
def pot(lid=True):
    """The biryani handi."""
    st = hexc("#B9BDC2")
    m = [lathe([[.001, 0], [.10, .002], [.145, .03], [.155, .08], [.135, .125], [.125, .14], [.140, .150]], st, METAL, 40)]
    if lid:
        m.append(lathe([[.138, .152], [.10, .168], [.04, .180], [.001, .182]], st * 1.05, METAL, 40))
        m.append(ball([0, .195, 0], [.02, .015, .02], hexc("#2A2A2C"), SMOOTH, 10))
    else:
        m.append(lathe([[.128, .138], [.11, .04], [.001, .03]], st * .45, METAL, 40))
        m += [ball([x, .042, z], [.007, .003, .003], hexc("#F3D78A"), FOODM, 5) for x, z in ((.03, .02), (-.05, .01), (.01, -.06), (.06, -.03))]
    return join(m)


@lru_cache(4)
def plate(food="idli"):
    st = hexc("#C4C8CC")
    m = [lathe([[.001, .004], [.095, .005], [.108, .016], [.114, .017]], st, METAL, 40)]
    if food == "idli":
        m += [ball([x, .018, z], [.036, .015, .036], hexc("#F4EFE2"), SKIN, 12) for x, z in ((-.035, .02), (.035, .025), (0, -.035))]
    if food == "biryani":
        r = np.random.default_rng(1)
        m.append(ball([0, .016, 0], [.082, .036, .082], hexc("#E7B04A"), FOODM, 14))
        for _ in range(260):
            a, q = r.uniform(0, 6.28), np.sqrt(r.random()) * .078
            y = .016 + .036 * np.sqrt(max(1 - (q / .082) ** 2, 0))
            d = unit(np.array([r.normal(), r.normal() * .4, r.normal()])) * .008
            c = np.array([np.cos(a) * q, y, np.sin(a) * q])
            m.append(tube([c - d, c, c + d], [.0008, .0024, .0008], [hexc("#F6E7BE"), hexc("#EFA834"), hexc("#F3CE74")][r.integers(3)], SMOOTH, 5))
        m += [ball([.02, .050, -.02], [.026, .017, .020], hexc("#8E4A1E"), SMOOTH, 9), ball([-.035, .044, .015], [.022, .015, .02], hexc("#7A3B17"), SMOOTH, 9), ball([.0, .052, .03], [.017, .013, .017], hexc("#F5F0E4"), SMOOTH, 9)]
    return join(m)


@lru_cache(2)
def kitchen():
    """A bright small kitchen. The camera looks from z = -2 towards the back wall at z = 2.1."""
    A, B, C = hexc("#F4D9A0"), hexc("#8CC7B5"), hexc("#EFEAE0")
    m = [grid(np.stack([*np.meshgrid(np.linspace(-2.4, 2.4, 14), [0.], np.linspace(-3.2, 2.1, 14), indexing="ij")], -1)[:, 0], np.tile([0., 1, 0], (14, 14, 1)), hexc("#D9C7A8"), TILE)]
    m.append(wall((-2.4, 0, 2.1), (4.8, 0, 0), (0, 2.8, 0), (0, 0, -1), A, holes=((3.45, 4.35, 0, 2.05),)))
    m.append(wall((-2.4, 0, -3.2), (0, 0, 5.3), (0, 2.8, 0), (1, 0, 0), B))
    m.append(wall((2.4, 0, -3.2), (0, 0, 5.3), (0, 2.8, 0), (-1, 0, 0), B, holes=((2.1, 3.6, 1.0, 2.15),)))
    m.append(wall((-2.4, 2.8, -3.2), (4.8, 0, 0), (0, 0, 5.3), (0, -1, 0), C))
    # behind the doorway: the next room
    m += [wall((.6, 0, 3.6), (2.6, 0, 0), (0, 2.8, 0), (0, 0, -1), hexc("#D98F73")), wall((1.0, .001, 2.1), (1.1, 0, 0), (0, 0, 1.6), (0, 1, 0), hexc("#B99B78"))]
    wd, w2 = hexc("#8A5A33"), hexc("#6E4526")
    for x in (1.02, 1.98):
        m.append(at(box([.07, 2.10, .14], wd, WOOD), x, 1.05, 2.10))
    m.append(at(box([1.05, .08, .14], wd, WOOD), 1.5, 2.09, 2.10))
    m += [ball([1.08 + i * .105, 2.0 - .030 * (i % 2), 2.02], [.022, .045, .010], hexc("#3E8E3A") * (.9 + .2 * (i % 2)), LEAF, 7) for i in range(9)]     # mango leaves over the door
    m += [ball([1.13 + i * .105, 2.02, 2.015], .020, hexc("#F29A1F"), SKIN, 7) for i in range(8)]
    # window: frame, bars, curtains
    for y in (1.0, 2.15):
        m.append(at(box([.10, .06, 1.62], hexc("#F6F3EC"), SMOOTH), 2.38, y, -.35))
    for z in (-1.1, .4):
        m.append(at(box([.10, 1.2, .06], hexc("#F6F3EC"), SMOOTH), 2.38, 1.575, z))
    m += [tube([[2.40, 1.0, z], [2.40, 2.15, z]], [.008, .008], hexc("#3A3E44"), METAL, 8) for z in np.linspace(-.95, .25, 7)]
    for z0, z1 in ((-1.30, -.98), (.28, .60)):
        z, y = np.meshgrid(np.linspace(z0, z1, 40), np.linspace(.86, 2.27, 6), indexing="ij")
        x = 2.31 + .022 * np.sin(z * 70)
        m.append(grid(np.stack([x, y, z], -1), unit(np.stack([-np.ones_like(x), 0 * x, .022 * 70 * np.cos(z * 70)], -1)), hexc("#E8674A"), COTTON))
    m.append(tube([[2.31, 2.28, -1.4], [2.31, 2.28, .7]], [.012, .012], wd, WOOD, 8))
    # counter along the back wall
    m += [at(box([2.95, .82, .56], hexc("#F0ECE2"), SMOOTH, .02), -.92, .41, 1.80), at(box([3.02, .045, .62], hexc("#3B3E45"), GLASSY, .3), -.92, .845, 1.78)]
    for i, x in enumerate(np.linspace(-2.1, .25, 5)):
        m += [at(box([.53, .66, .02], hexc("#E3744E") if i % 2 else hexc("#F2B33D"), SMOOTH, .3), x, .43, 1.512), at(box([.12, .014, .02], hexc("#C9CCD0"), METAL), x, .70, 1.495)]
    for i in range(23):                                   # wall tiles above the counter
        for j in range(4):
            c = [hexc("#FBF7EE"), hexc("#CFE6DC"), hexc("#F6D9C2")][(i * 5 + j * 3) % 3]
            m.append(at(box([.122, .122, .012], c, GLASSY, .35), -2.34 + i * .127, .94 + j * .127, 2.096))
    # stove with a kettle, jars on a shelf, steel vessels
    m += [at(box([.62, .07, .36], hexc("#2A2C30"), GLASSY, .3), -1.35, .905, 1.78)]
    for x in (-1.50, -1.20):
        m += [at(lathe([[.03, 0], [.055, .012], [.06, .02], [.03, .024]], hexc("#50545A"), METAL, 20), x, .94, 1.78)]
    m.append(at(lathe([[.001, 0], [.085, .004], [.10, .05], [.08, .10], [.04, .125], [.001, .13]], hexc("#C8CCD0"), METAL, 30), -1.50, .966, 1.78))
    m.append(tube([[-1.42, 1.02, 1.78], [-1.36, 1.05, 1.78], [-1.33, 1.09, 1.78]], [.018, .013, .010], hexc("#C8CCD0"), METAL, 10))
    m.append(at(box([1.75, .035, .24], wd, WOOD), -.95, 1.72, 1.98))
    for i, (c, lid) in enumerate((("#C2352B", "#F2C94C"), ("#E9A62B", "#C2352B"), ("#7A4A28", "#F2C94C"), ("#F3E6C8", "#2C8A6E"), ("#B5651D", "#C2352B"), ("#4F8A3C", "#F2C94C"), ("#D9822B", "#2C8A6E"))):
        x = -1.70 + i * .245
        m += [at(lathe([[.001, 0], [.055, 0], [.06, .012], [.06, .12], [.05, .135]], hexc(c), GLASSY, 24), x, 1.74, 1.96), at(lathe([[.054, .133], [.056, .165], [.001, .168]], hexc(lid), SMOOTH, 24), x, 1.74, 1.96)]
    for i in range(6):
        m.append(at(lathe([[.001, 0], [.075 - i * .006, 0], [.085 - i * .006, .035]], hexc("#C9CDD1"), METAL, 24), -.10, .87 + i * .014, 1.80))
    m.append(at(lathe([[.001, 0], [.07, .01], [.115, .09], [.12, .15], [.07, .23], [.06, .26], [.085, .275]], hexc("#B8683A"), METAL, 34), .34, .868, 1.80))     # copper water pot
    # fridge
    m += [at(box([.62, 1.62, .58], hexc("#5FA3C7"), GLASSY, .12), -2.02, .81, .72, 90), at(box([.025, .34, .03], hexc("#D8DCE0"), METAL), -1.70, 1.18, .50), at(box([.012, .008, .57], hexc("#2F5D78"), SMOOTH), -1.715, .98, .72)]
    for y, z, c in ((1.40, .78, "#F2C94C"), (1.30, .62, "#E8674A"), (1.20, .86, "#7BC47F")):
        m.append(at(box([.012, .07, .07], hexc(c), SMOOTH), -1.712, y, z))
    # calendar and clock
    m += [at(box([.34, .46, .012], hexc("#FAF6EA"), SMOOTH), .52, 1.62, 2.09), at(box([.34, .19, .014], hexc("#D94A35"), SMOOTH), .52, 1.755, 2.085), ball([.52, 1.755, 2.075], [.055, .055, .006], hexc("#F2C94C"), SMOOTH, 12)]
    m += [at(box([.030, .022, .014], hexc("#44484E") if (i * 7 + j) % 6 else hexc("#D94A35"), SMOOTH), .39 + i * .043, 1.61 - j * .045, 2.084) for i in range(7) for j in range(4)]
    t = np.linspace(0, 6.283, 30)
    m += [at(lathe([[.001, 0], [.13, 0], [.145, .02], [.13, .035]], hexc("#C2352B"), SMOOTH, 36).moved(rot(0, 90)), -2.30, 0, 0)][:0]
    m += [ball([-.02, 2.32, 2.09], [.15, .15, .022], hexc("#C2352B"), SMOOTH, 20), ball([-.02, 2.32, 2.082], [.125, .125, .021], hexc("#FBF7EE"), SMOOTH, 20), tube([[-.02, 2.32, 2.055], [.04, 2.37, 2.055]], [.006, .004], hexc("#222222"), SMOOTH, 6), tube([[-.02, 2.32, 2.053], [-.03, 2.42, 2.053]], [.005, .003], hexc("#222222"), SMOOTH, 6)]
    # table
    for x in (-.62, .62):
        for z in (-.02, .50):
            m.append(tube([[x, 0, z], [x * .97, .60, z]], [.026, .034], w2, WOOD, 12))
    m += [at(box([1.50, .045, .78], wd, WOOD, .35), 0, .622, .24), at(box([1.36, .07, .64], w2, WOOD), 0, .575, .24)]
    x, z = np.meshgrid(np.linspace(-.44, .44, 36), np.linspace(-.145, .60, 16), indexing="ij")
    run = grid(np.stack([x, np.full(x.shape, .6475), z], -1), np.tile([0., 1, 0], x.shape + (1,)), hexc("#F6EFE0"), COTTON)
    c = run.V.mean(1)
    run.K = np.where((np.abs(np.abs(c[:, 0]) - .37) < .035)[:, None], hexc("#D94A35"), run.K).astype(np.float32)
    m.append(run)
    # stool for the cat
    m += [at(lathe([[.17, 0], [.18, .02], [.17, .045], [.001, .047]], hexc("#C2352B"), SMOOTH, 30), -.98, .44, -.28)] + [tube([[-.98 + np.cos(a) * .15, 0, -.28 + np.sin(a) * .15], [-.98 + np.cos(a) * .11, .45, -.28 + np.sin(a) * .11]], [.017, .017], w2, WOOD, 8) for a in (.8, 2.4, 3.9, 5.5)]
    return join(m)


STOOL = np.array([-.98, .487, -.28])
TABLE = .650
DOOR = np.array([.62, 0, 2.02])          # the bathroom door in the hall


@lru_cache(2)
def hall():
    """Living room: sofa on the left, bathroom door on the right."""
    wd, w2, pk, cr = hexc("#8A5A33"), hexc("#6E4526"), hexc("#EFA58F"), hexc("#FFF4DD")
    m = [grid(np.stack([*np.meshgrid(np.linspace(-2.4, 2.4, 14), [0.], np.linspace(-3.2, 2.1, 14), indexing="ij")], -1)[:, 0], np.tile([0., 1, 0], (14, 14, 1)), hexc("#C9B79E"), TILE)]
    m += [wall((-2.4, 0, 2.1), (4.8, 0, 0), (0, 2.8, 0), (0, 0, -1), pk), wall((-2.4, 0, -3.2), (0, 0, 5.3), (0, 2.8, 0), (1, 0, 0), hexc("#F4D9A0")),
          wall((2.4, 0, -3.2), (0, 0, 5.3), (0, 2.8, 0), (-1, 0, 0), hexc("#F4D9A0"), holes=((2.1, 3.6, 1.0, 2.15),)), wall((-2.4, 2.8, -3.2), (4.8, 0, 0), (0, 0, 5.3), (0, -1, 0), cr)]
    m.append(at(box([4.8, .12, .03], w2, WOOD), 0, .06, 2.085))
    x = DOOR[0]                                             # bathroom door
    m += [at(box([.86, 1.98, .05], hexc("#3F9BB5"), SMOOTH, .3), x, .99, 2.06), at(box([.07, 2.08, .11], cr, SMOOTH), x - .46, 1.04, 2.05), at(box([.07, 2.08, .11], cr, SMOOTH), x + .46, 1.04, 2.05), at(box([.99, .07, .11], cr, SMOOTH), x, 2.07, 2.05)]
    for y in (.52, 1.40):
        m += [at(box([.62, .62, .02], hexc("#358299"), SMOOTH, .2), x, y, 2.03), at(box([.52, .52, .02], hexc("#4AAEC9"), SMOOTH, .3), x, y, 2.022)]
    m += [ball([x - .34, 1.0, 2.0], .030, hexc("#E8C15A"), METAL, 12)]
    m += [at(lathe([[.001, 0], [.11, 0], [.14, .24], [.15, .245]], hexc("#D2402F"), GLASSY, 30), x + .72, 0, 1.78), at(lathe([[.105, .03], [.128, .20], [.001, .20]], hexc("#8FD0E0"), GLASSY, 30), x + .72, 0, 1.78), at(lathe([[.001, 0], [.05, 0], [.055, .09]], hexc("#F2C94C"), SMOOTH, 20), x + .74, .215, 1.75)]
    # sofa
    so, cu = hexc("#2F7F7A"), hexc("#F2B33D")
    m += [at(box([1.55, .22, .74], so, COTTON, .3), -1.25, .24, 1.50), at(box([1.55, .62, .18], so, COTTON, .3), -1.25, .60, 1.90), at(box([.17, .52, .76], so * .9, COTTON, .3), -2.06, .34, 1.50), at(box([.17, .52, .76], so * .9, COTTON, .3), -.44, .34, 1.50)]
    m += [ball([x_, .42, 1.45], [.35, .10, .33], so * 1.15, COTTON, 18) for x_ in (-1.60, -.90)] + [ball([-1.72, .66, 1.72], [.19, .19, .09], cu, COTTON, 16), ball([-.72, .64, 1.72], [.17, .17, .09], hexc("#D94A35"), COTTON, 16)]
    # rug, low table
    X, Z = np.meshgrid(np.linspace(-1.15, 1.15, 50), np.linspace(-.65, .95, 34), indexing="ij")
    rug = grid(np.stack([X, np.full(X.shape, .012), Z], -1), np.tile([0., 1, 0], X.shape + (1,)), hexc("#B23A3A"), COTTON)
    c = rug.V.mean(1)
    e = np.maximum(np.abs(c[:, 0]) / 1.15, np.abs(c[:, 2] - .15) / .80)
    rug.K = np.where(((e > .82) & (e < .92))[:, None], hexc("#F2C94C"), np.where((e < .45)[:, None], hexc("#D9694A"), rug.K)).astype(np.float32)
    m.append(rug)
    # family photo (four faces), window, curtains, plant, bulb
    m += [at(box([.66, .48, .02], w2, WOOD), -1.22, 1.62, 2.085), at(box([.57, .39, .022], hexc("#BFE3E8"), SMOOTH), -1.22, 1.62, 2.08)]
    for dx, dy, r, k, b in ((-.17, .0, .055, "#AB7650", "#F1EEE6"), (-.03, .02, .05, "#C08D68", "#1F8A70"), (.10, -.05, .042, "#C08A63", "#F2C12E"), (.20, -.09, .036, "#EADBC2", "#EADBC2")):
        m += [ball([-1.22 + dx, 1.62 + dy - r * 1.7, 2.066], [r * 1.05, r * 1.1, .006], hexc(b), SMOOTH, 12), ball([-1.22 + dx, 1.62 + dy, 2.062], [r, r, .008], hexc(k), SMOOTH, 14), ball([-1.22 + dx, 1.62 + dy + r * .55, 2.060], [r * .95, r * .6, .008], hexc("#17120F") if k != "#EADBC2" else hexc("#6B4A36"), SMOOTH, 12)]
    for y in (1.0, 2.15):
        m.append(at(box([.10, .06, 1.62], hexc("#F6F3EC"), SMOOTH), 2.38, y, -.35))
    for z0, z1 in ((-1.30, -.98), (.28, .60)):
        z, y = np.meshgrid(np.linspace(z0, z1, 40), np.linspace(.60, 2.27, 6), indexing="ij")
        m.append(grid(np.stack([2.31 + .022 * np.sin(z * 70), y, z], -1), unit(np.stack([-np.ones_like(z), 0 * z, 1.54 * np.cos(z * 70)], -1)), hexc("#3F9BB5"), COTTON))
    m.append(at(lathe([[.001, 0], [.10, 0], [.14, .22], [.15, .25], [.12, .25], [.001, .22]], hexc("#C96A3C"), SMOOTH, 28), -.12, 0, 1.86))
    rng = np.random.default_rng(3)
    for i in range(22):
        a, l = i * 2.4, rng.uniform(.28, .55)
        d = np.array([np.cos(a) * .32, 1, np.sin(a) * .22 - .06])
        s = np.linspace(0, 1, 8)[:, None]
        p = np.array([-.12, .23, 1.86]) + d * s * l + np.array([np.cos(a), -.55, np.sin(a) * .7]) * s ** 2 * .10
        p[:, 2] = np.minimum(p[:, 2], 2.06)
        m.append(tube(p, .020 * np.sin(np.pi * np.linspace(.10, .97, 8)), hexc("#3E8E3A") * rng.uniform(.75, 1.2), LEAF, 7))
    return join(m)


# ---------------------------------------------------------------- things to hold or put down. Made around (0, 0, 0).
@lru_cache(32)
def thing(name):
    st, bk = hexc("#C4C8CC"), hexc("#16181C")
    if name == "phone":
        return join([box([.075, .150, .010], bk, GLASSY, .3), box([.066, .135, .014], np.array([.55, .85, 1.25]) * .9, GLOW)])
    if name == "tiffin":
        return join([lathe([[.001, 0], [.065, 0], [.07, .01], [.07, .065], [.066, .070], [.07, .075], [.07, .135], [.06, .145], [.001, .15]], st, METAL, 30).moved(t=[0, -.17, 0]), tube([[-.074, -.09, 0], [-.074, .02, 0], [0, .045, 0], [.074, .02, 0], [.074, -.09, 0]], np.full(5, .006), st * .8, METAL, 8)])
    if name == "chappal":
        return join([box([.085, .24, .018], hexc("#2B4F8C"), SMOOTH, .4), box([.078, .23, .006], hexc("#F2EFE6"), SMOOTH, .4).moved(t=[0, 0, -.011]), tube([[-.036, .01, -.015], [0, .07, -.045], [.036, .01, -.015]], [.008, .009, .008], hexc("#2B4F8C"), SMOOTH, 8)]).moved(t=[0, .09, 0])
    if name == "paper":
        m = [box([.17, .23, .003], hexc("#FCFAF2"), SMOOTH)] + [box([.12, .005, .004], hexc("#9DB4CF"), SMOOTH).moved(t=[0, .06 - i * .024, -.001]) for i in range(6)]
        t = np.linspace(0, 6.283, 26)
        return join(m + [tube(np.stack([.035 + np.cos(t) * .032, .080 + np.sin(t) * .024, 0 * t - .003], 1), np.full(26, .003), hexc("#D92B20"), SMOOTH, 6)]).moved(t=[0, .10, 0])
    if name == "remote":
        return join([box([.045, .16, .018], bk, SMOOTH, .4)] + [ball([x, y, -.010], [.006, .006, .003], hexc("#E8674A") if y > .05 else st, SMOOTH, 6) for x in (-.012, .012) for y in (-.05, -.03, -.01, .01, .055)])
    if name == "remote_flat":                                # lying on the sofa or the table, buttons up
        return thing("remote").moved(rot(0, -52, 0) @ rot(0, 0, -35), [0, .075, 0], 1.5)
    if name == "spoon":
        return join([tube([[0, -.05, 0], [0, .10, 0]], [.006, .005], st, METAL, 8), ball([0, .125, 0], [.022, .032, .008], st, METAL, 12)])
    if name == "ladoo":
        r = np.random.default_rng(1)
        d = unit(r.normal(size=(90, 3)))
        return join([ball([0, 0, 0], .038, hexc("#E99A1C"), FOODM, 14)] + [ball(q * .037, .0065, hexc("#F5B534") * r.uniform(.8, 1.1), SMOOTH, 5) for q in d])
    if name == "ladoo_box":
        m = [box([.34, .07, .26], hexc("#D2402F"), SMOOTH, .15).moved(t=[0, .035, 0]), box([.31, .01, .23], hexc("#FFF4DD"), SMOOTH).moved(t=[0, .068, 0])]
        return join(m + [thing("ladoo").moved(t=[x, .095, z]) for x in (-.10, 0, .10) for z in (-.055, .055)])
    if name == "broom":
        r = np.random.default_rng(1)
        return join([tube([[0, -.10, 0], [0, .35, 0]], [.018, .020], hexc("#C2352B"), SMOOTH, 10)] + [tube([[0, .33, 0], [r.normal() * .05, .60, r.normal() * .025], [r.normal() * .10, .80 + r.normal() * .03, r.normal() * .05]], [.005, .004, .001], hexc("#D8B45E") * r.uniform(.7, 1.1), LEAF, 5) for _ in range(70)])
    if name == "gift":
        return join([box([.24, .18, .24], hexc("#7E57C2"), SMOOTH, .1).moved(t=[0, .09, 0]), box([.05, .184, .244], hexc("#F2C94C"), SMOOTH).moved(t=[0, .09, 0]), box([.244, .184, .05], hexc("#F2C94C"), SMOOTH).moved(t=[0, .09, 0])] + [ball([s * .035, .20, 0], [.038, .022, .018], hexc("#F2C94C"), SMOOTH, 10) for s in (-1, 1)])
    if name == "cup":
        return join([lathe([[.001, 0], [.028, 0], [.038, .07], [.035, .072]], st, METAL, 24), lathe([[.034, .060], [.001, .060]], hexc("#A8662E"), GLASSY, 24)])
    if name == "pot":
        return pot(False)
    if name == "pot_lid":
        return pot(True)
    if name in ("idli", "biryani", "empty"):
        return plate(name)
    if name == "bag":
        return join([box([.36, .40, .14], hexc("#6E4526"), WOOD, .25).moved(t=[0, -.24, 0]), tube([[-.09, -.04, 0], [-.07, .03, 0], [.07, .03, 0], [.09, -.04, 0]], np.full(4, .010), bk, SMOOTH, 8)])
    if name == "fishbone":                                   # what is left of a fish, held by the tail
        w = hexc("#FBF6E6")
        m = [tube([[0, 0, 0], [.004, .09, 0], [0, .19, 0]], [.0055, .0065, .0055], w, SMOOTH, 8), ball([0, .215, 0], [.030, .036, .013], w, SMOOTH, 14), ball([.008, .224, -.012], [.008, .008, .004], bk, SMOOTH, 8)]
        m += [tube([[0, .165 - i * .026, 0], [s * (.030 - i * .003), .160 - i * .026, 0], [s * (.052 - i * .006), .138 - i * .026, 0]], [.0045, .0042, .0025], w, SMOOTH, 6) for i in range(5) for s in (-1, 1)]
        m += [tube([[0, .005, 0], [s * .022, -.018, 0], [s * .036, -.045, 0]], [.006, .008, .003], w, SMOOTH, 6) for s in (-1, 1)]
        return join(m).moved(rot(0, 0, -12))
    if name == "router":                                     # the Wi-Fi box, pulled out of the wall: dark lamps, loose plug
        w, c = hexc("#F4F2EC"), np.array([[-.085, .0, 0], [-.115, -.03, 0], [-.105, -.10, 0], [-.060, -.135, 0], [-.050, -.19, 0]])
        m = [box([.22, .085, .035], w, SMOOTH, .25), box([.18, .012, .004], bk, SMOOTH).moved(t=[0, -.018, -.019])] + [ball([-.06 + i * .03, .012, -.019], [.006, .006, .003], hexc("#8A2A22"), SMOOTH, 8) for i in range(5)]
        m += [tube([[x, .03, .012], [x * 1.25, .19, .012]], [.008, .007], bk, SMOOTH, 8) for x in (-.085, 0, .085)]
        m += [tube(c, np.full(5, .005), bk, SMOOTH, 8), box([.035, .035, .022], bk, SMOOTH, .3).moved(t=[-.050, -.20, 0])] + [tube([[x, -.215, 0], [x, -.24, 0]], [.003, .003], st, METAL, 6) for x in (-.059, -.041)]
        return join(m).moved(t=[0, .05, -.01])
    if name == "note":                                       # an invented bank note
        g, dk = hexc("#A9C48A"), hexc("#4E7A46")
        return join([box([.20, .100, .003], dk, SMOOTH), box([.186, .086, .004], g, SMOOTH), box([.150, .008, .005], dk, SMOOTH).moved(t=[0, .030, 0]), box([.150, .008, .005], dk, SMOOTH).moved(t=[0, -.030, 0]), ball([0, 0, -.002], [.020, .020, .003], dk, SMOOTH, 14)]).moved(rot(0, 0, 8), [0, .055, -.01])
    if name in ("clock", "clock_before"):                   # wall clock at twelve, or five minutes before, hung over the painted one
        e = 30 if name == "clock_before" else 0              # how far the long hand still has to go, in degrees
        m = [ball([0, 0, 0], [.17, .17, .022], hexc("#C2352B"), SMOOTH, 24), ball([0, 0, -.009], [.142, .142, .020], hexc("#FBF7EE"), SMOOTH, 24)]
        m += [ball([np.sin(a) * .115, np.cos(a) * .115, -.026], [.010 if i % 3 else .015] * 2 + [.005], bk, SMOOTH, 8) for i, a in enumerate(np.linspace(0, 2 * np.pi, 13)[:-1])]
        m += [tube([[0, -.015, -.032], [0, .068, -.032]], [.009, .007], bk, SMOOTH, 8).moved(rot(0, 0, e / 12)), tube([[0, -.02, -.038], [0, .102, -.038]], [.006, .004], hexc("#D92B20"), SMOOTH, 8).moved(rot(0, 0, e)), ball([0, 0, -.038], [.012, .012, .006], bk, SMOOTH, 10)]
        return join(m)
    raise SystemExit(f"unknown thing {name!r}")


ROOMS = dict(kitchen=kitchen, hall=hall)
