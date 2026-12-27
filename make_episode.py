"""Makes one finished episode.

  python make_episode.py 1                 out/day_001.mp4 (1080x1920, 24 fps, with sound)
  python make_episode.py 1 --stills        out/day_001_stills.jpg, one picture per scene (seconds, not minutes)
  python make_episode.py 1 --draft         small and quick, to check the timing

Every finished scene is kept in work/, so if it stops, run it again and it carries on.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from PIL import Image
import beats as B
import engine as E
import geo as G
import sound
import text as T

HERE = Path(__file__).parent
FPS, SUBS, SHUTTER = 24, 4, .5
END = 1.7                       # seconds of "tomorrow" card


def load(day):
    spec = importlib.util.spec_from_file_location("ep", HERE / "episodes" / f"day_{day:03d}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ep = m.EPISODE
    for s in ep["scenes"]:
        assert s["beat"] in B.BEATS, f"unknown beat {s['beat']}"
        for a, b, _ in s.get("caps", []):
            assert 0 <= a < b <= s["len"] + .01, f"caption outside its scene: {s['beat']} {a}-{b}"
    return ep


def build(ep):
    w = ep["world"]
    W = G.World(**w)
    W.snow = w.get("snow", 0)
    still = [W.mesh]
    props = ep.get("props", [])
    if "pit" in props:
        still.append(G.firepit().moved(t=G.CAMP))
    if "leanto" in props:
        still.append(G.leanto(W).moved(t=G.CAMP + [0, 0, 1.6]))
    for p in props:
        if isinstance(p, tuple) and p[0] == "plane":        # ("plane", side, z)
            at = W.at(p[1], p[2], .25)
            still.append(G.plane().moved(G.rot(155 if p[1] > 0 else 205, 16, 12), at))
            for s in ep["scenes"]:
                if s.get("smoke") == "plane":
                    s["smoke"] = at + [0, .6, 0]
    if "extra" in ep:                                        # an episode may add its own still objects
        still += ep["extra"](W, G)
    for s in ep["scenes"]:
        if "extra_still" in s:
            raise SystemExit("put still objects in EPISODE['extra']")
    return W, E.Stage(still)


def shoot(W, stage, s, t, start, w, h, number):
    ms = [B.frame(W, s, t + i / SUBS * SHUTTER / FPS, start + t + i / SUBS * SHUTTER / FPS) for i in range(SUBS)]
    return stage.shoot([m[:3] for m in ms], w, h, ms[0][3], number)


def check_path(W, scenes):
    """Stop early if the camera would walk into a tree."""
    tr, bad = np.array(W.trunks), []
    for i, s in enumerate(scenes):
        for t in np.arange(0, s["len"], .2):
            p = B.frame(W, s, float(t), 0.)[0]["pos"]
            gap = np.hypot(tr[:, 0] - p[0], tr[:, 1] - p[2]) - tr[:, 2]
            if gap.min() < .55:
                bad.append(f"scene {i + 1} ({s['beat']}) at {t:.1f} s: only {gap.min():.2f} m from a tree")
                break
    if bad:
        raise SystemExit("The camera is too close to a tree. Change z, side or the world's seed.\n" + "\n".join(bad))


def words(img, ep, s, t, first, W, H):
    """Captions on top of one frame."""
    if first and t < 3.0:
        a = B.ease(t, .02, .25) * (1 - B.ease(t, 2.4, 2.9))
        T.paste(img, T.title(ep["day"], ep["title"], W, H), H * .36, a, 1 + .03 * t)
    elif s.get("clock") or s.get("temp"):
        T.paste(img, T.status(ep["day"], s.get("clock", ""), s.get("temp", ""), W, H), H * .095, B.ease(t, 0, .3) if not first else B.ease(t, 3, 3.4))
    for a, b, tx in s.get("caps", []):
        if a <= t < b:
            q = min((t - a) / .13, 1)
            T.paste(img, T.caption(tx, W, H), H * .235, min(q * 1.2, 1) * min((b - t) / .10, 1), .90 + .10 * (1 - (1 - q) ** 3) + .02 * np.sin(np.pi * q))


def pipe(path, w, h, crf, preset="medium", *more):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", *more, str(path)], stdin=subprocess.PIPE)


def read(path, w, h):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            return
        yield Image.frombuffer("RGB", (w, h), b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("day", type=int)
    p.add_argument("--stills", action="store_true")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--at", type=float, default=.6, help="for --stills: how far into each scene, 0 to 1")
    a = p.parse_args()
    ep = load(a.day)
    name = f"day_{a.day:03d}"
    (HERE / "out").mkdir(exist_ok=True)
    t0 = time.time()
    W, stage = build(ep)
    scenes = ep["scenes"]
    check_path(W, scenes)
    starts = np.r_[0, np.cumsum([s["len"] for s in scenes])]
    total = float(starts[-1]) + END
    if a.stills:
        w, h, n = 360, 640, len(scenes)
        cols = min(n, 6)
        sheet = Image.new("RGB", (cols * w, -(-n // cols) * h))
        for i, s in enumerate(scenes):
            t = s["len"] * a.at
            im = Image.fromarray(shoot(W, stage, s, t, starts[i], w, h, i))
            words(im, ep, s, t, i == 0, w, h)
            sheet.paste(im, (i % cols * w, i // cols * h))
        sheet.save(HERE / "out" / f"{name}_stills.jpg", quality=90)
        print(f"out/{name}_stills.jpg, {total:.1f} s film, {time.time() - t0:.0f} s to make")
        return
    w, h = (360, 640) if a.draft else (900, 1600)
    OW, OH = (360, 640) if a.draft else (1080, 1920)
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    code = b"".join((HERE / f).read_bytes() for f in ("render.c", "geo.py", "engine.py", "beats.py"))
    parts = []
    done, frames = 0, sum(round(s["len"] * FPS) for s in scenes)
    for i, s in enumerate(scenes):
        look = {k: v for k, v in s.items() if k not in ("caps", "clock", "temp", "sfx", "mood")}
        key = hashlib.md5(code + repr((look, ep["world"], ep.get("props"), i, w, float(starts[i]))).encode()).hexdigest()[:10]
        f = work / f"{name}_{i:02d}_{key}.mp4"
        n = round(s["len"] * FPS)
        if not f.exists():
            tmp = f.with_suffix(".part.mp4")
            q = pipe(tmp, w, h, 9, "veryfast")
            for j in range(n):
                q.stdin.write(shoot(W, stage, s, j / FPS, starts[i], w, h, int(starts[i] * FPS) + j).tobytes())
            q.stdin.close()
            if q.wait():
                raise SystemExit("ffmpeg failed")
            tmp.rename(f)
        done += n
        parts.append(f)
        print(f"scene {i + 1}/{len(scenes)} {s['beat']} ready, {done}/{frames} frames, {(time.time() - t0) / 60:.1f} min", flush=True)
    wav = work / f"{name}.wav"
    sound.make(ep, starts, total, wav)
    silent = work / f"{name}_silent.mp4"
    q = pipe(silent, OW, OH, 21, "medium", "-maxrate", "16M", "-bufsize", "32M")
    for i, (s, f) in enumerate(zip(scenes, parts)):
        for j, im in enumerate(read(f, w, h)):
            if (w, h) != (OW, OH):
                im = im.resize((OW, OH), Image.LANCZOS)
            words(im, ep, s, j / FPS, i == 0, OW, OH)
            q.stdin.write(im.tobytes())
    for j in range(round(END * FPS)):                        # tomorrow card
        im = Image.new("RGB", (OW, OH), (4, 5, 7))
        t = j / FPS
        T.paste(im, T.title(ep["day"] + 1, "TOMORROW", OW, OH), OH * .46, B.ease(t, .1, .35), 1 + .02 * t)
        q.stdin.write(im.tobytes())
    q.stdin.close()
    q.wait()
    out = HERE / "out" / (name + ("_draft" if a.draft else "") + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav), "-c:v", "copy", "-af", "loudnorm=I=-15:TP=-2:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)], check=True)
    print(f"{out.relative_to(HERE)} ready: {total:.1f} s, {OW}x{OH}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
