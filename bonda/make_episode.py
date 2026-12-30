"""Makes one finished episode of Maa Bonda.

  python make_episode.py 1            out/ep_001.mp4 (1080x1920, 24 fps, with sound)
  python make_episode.py 1 --stills   out/ep_001_stills.jpg, pictures from every shot (about a minute)
  python make_episode.py 1 --draft    small and quick, to check timing and sound

Finished shots are kept in work/, so if it stops, run it again and it carries on.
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
import acting as A
import engine as E
import house as H
import sound
import text as T
import voice as V

HERE = Path(__file__).parent
FPS, SUBS, SHUTTER = 24, 4, .45
CAP_Y = .735                    # captions sit above the app's own buttons


def load(n):
    spec = importlib.util.spec_from_file_location("ep", HERE / "episodes" / f"ep_{n:03d}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ep = m.EPISODE
    assert ep["number"] == n
    ep["shots"].append(dict(clear=True, room="kitchen", things={k: None for s in ep["shots"] for k in s.get("things", {})} | {"end": ("ladoo_box", (.02, H.TABLE, .02))}, cam="close bonda", end=True, music="fun", tail=.9,
                            people=dict(bonda=dict(pos=(0, H.TABLE, .30), mood=[(0, "lazy"), ("L0", "happy"), ("E0", "smug")], arms=[(0, "belly"), ("L0", "wave")], look="cam")), say=[("bonda", ep.get("bye", "రేపు మళ్ళీ రండి... తినడానికి ఏమైనా తెండి!"))], sfx=[("E0+.1", "ding")]))
    for s in ep["shots"]:
        if isinstance(s["cam"], str) and " " in s["cam"]:
            s["cam"] = tuple(s["cam"].split())
    return ep


def record(ep):
    """Say every line and set the length of every shot."""
    (HERE / "work").mkdir(exist_ok=True)
    for s in ep["shots"]:
        s["said"], at = [], s.get("lead", .12)
        for who, tx, *o in s.get("say", []):
            o = o[0] if o else {}
            off, who = who[:3] if who.startswith(("off:", "tel:")) else False, who.split(":")[-1]
            key = hashlib.md5(repr((tx, who, o.get("speed", 1.), V.CAST[who])).encode() + (HERE / "voice.py").read_bytes()).hexdigest()[:12]
            f = HERE / "work" / f"voice_{key}.npz"
            if not f.exists():
                y, w, m = V.speak(tx, who, o.get("speed", 1.))
                np.savez(f, y=y.astype(np.float32), w=json.dumps([w, [[float(v) for v in q] for q in m]]))
            z = np.load(f)
            w, m = json.loads(str(z["w"]))
            at += o.get("wait", 0)
            s["said"].append(dict(who=who, off=off, at=at, y=z["y"].astype(float), words=w, mouth=m, loud=o.get("loud", 1.)))
            at += len(z["y"]) / V.RATE + .14
        s["len"] = max(s.get("len", 0), at - (.14 if s["said"] else 0) + s.get("tail", .16) if s["said"] else 0)
        s["len"] = max(round(s["len"] * FPS), 1) / FPS
    return A.prepare(ep)


def chunks(words):
    """Up to four words at a time."""
    out, cur = [], []
    for w in words:
        ended = cur and cur[-1]["show"][-1] in "?!." and not cur[-1]["show"].endswith("...")
        if cur and (ended or len(cur) >= 4 or sum(len(q["show"]) for q in cur) + len(w["show"]) > 26 or w["t0"] - cur[-1]["t1"] > .35):
            out.append(cur)
            cur = []
        cur.append(w)
    return out + ([cur] if cur else [])


def overlay(img, ep, s, t, first, W, Hh):
    if first and t < 9:
        T.paste(img, T.badge(ep["number"], ep["title"], W), W / 2, Hh * .125, 1, 1 + .25 * (1 - A.ease(t, 0, .18)))
    for q in s["said"]:
        ch = chunks(q["words"])
        for i, ws in enumerate(ch):
            a = q["at"] + ws[0]["t0"] - .04
            b = q["at"] + (ch[i + 1][0]["t0"] - .04 if i + 1 < len(ch) else ws[-1]["t1"] + .22)
            if a <= t < b:
                on = max((j for j, w in enumerate(ws) if t >= q["at"] + w["t0"]), default=0)
                k = min((t - a) / .09, 1)
                T.paste(img, T.spoken(tuple((w["show"], w["hot"]) for w in ws), on, q["who"], W), W / 2, Hh * s.get("cap", CAP_Y), 1, .82 + .18 * k + .05 * np.sin(np.pi * k))
    for a, word, *p in s["emote"]:
        u = t - a
        if 0 <= u < .95:
            x, y = p[0] if p else (.74, .22)
            T.paste(img, T.comic(word, W), W * x, Hh * y, 1 - A.ease(u, .8, .95), (.3 + .7 * A.ease(u, 0, .10)) * (1 + .15 * np.sin(min(u / .22, 1) * np.pi)))
    if s.get("end"):
        u = t - .15
        T.paste(img, T.end(W), W / 2, Hh * .16, 1, A.ease(u, 0, .2) * (1 + .03 * np.sin(t * 5)))


class Rooms:
    def __init__(self):
        self.made = {}

    def __getitem__(self, n):
        if n not in self.made:
            self.made[n] = E.Stage([H.ROOMS[n]()])
        return self.made[n]


def shoot(rooms, s, t, start, w, h, number, subs=SUBS):
    light = dict(morning=E.morning, evening=E.evening, night=E.night)[s["light"]]()
    ms = []
    for i in range(subs):
        d = i / subs * SHUTTER / FPS
        cam, mesh = A.moment(s, t + d, start + t + d)
        ms.append(({**light, **cam, "time": start + t}, mesh, None))
    return rooms[s["room"]].shoot(ms, w, h, {}, number)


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
    p.add_argument("number", type=int)
    p.add_argument("--stills", action="store_true")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--at", type=float, default=.55, help="for --stills: how far into each shot, 0 to 1")
    a = p.parse_args()
    ep = record(load(a.number))
    name = f"ep_{a.number:03d}"
    (HERE / "out").mkdir(exist_ok=True)
    t0, shots, rooms = time.time(), ep["shots"], Rooms()
    starts = np.r_[0, np.cumsum([s["len"] for s in shots])]
    total = float(starts[-1])
    if a.stills:
        w, h, cols = 324, 576, 7
        sheet = Image.new("RGB", (cols * w, -(-len(shots) // cols) * h))
        for i, s in enumerate(shots):
            t = s["len"] * a.at
            im = Image.fromarray(shoot(rooms, s, t, starts[i], w, h, i))
            overlay(im, ep, s, t, i == 0, w, h)
            sheet.paste(im, (i % cols * w, i // cols * h))
        sheet.save(HERE / "out" / f"{name}_stills.jpg", quality=92)
        for i, s in enumerate(shots):
            print(f"shot {i + 1}: {starts[i]:5.1f} s, {s['len']:.1f} s long, {s['cam']}, {' / '.join(q['who'] for q in s['said'])}")
        print(f"out/{name}_stills.jpg, {total:.1f} s film, {time.time() - t0:.0f} s to make")
        return
    w, h = (324, 576) if a.draft else (900, 1600)
    OW, OH = (324, 576) if a.draft else (1080, 1920)
    work = HERE / "work"
    code = b"".join((HERE / f).read_bytes() for f in ("render.c", "shapes.py", "engine.py", "chars.py", "house.py", "acting.py"))
    parts, done, frames = [], 0, sum(round(s["len"] * FPS) for s in shots)
    for i, s in enumerate(shots):
        look = {k: v for k, v in s.items() if k not in ("emote", "say", "said", "music", "people")}
        key = hashlib.md5(code + repr((look, [(q["who"], q["at"], q["mouth"]) for q in s["said"]], w, float(starts[i]))).encode()).hexdigest()[:10]
        f = work / f"{name}_{i:02d}_{key}.mp4"
        n = round(s["len"] * FPS)
        if not f.exists():
            tmp = f.with_suffix(".part.mp4")
            q = pipe(tmp, w, h, 9, "veryfast")
            for j in range(n):
                q.stdin.write(shoot(rooms, s, j / FPS, starts[i], w, h, int(starts[i] * FPS) + j).tobytes())
            q.stdin.close()
            if q.wait():
                raise SystemExit("ffmpeg failed")
            tmp.rename(f)
        done += n
        parts.append(f)
        print(f"shot {i + 1}/{len(shots)} ready, {done}/{frames} frames, {(time.time() - t0) / 60:.1f} min", flush=True)
    wav, silent = work / f"{name}.wav", work / f"{name}_silent.mp4"
    sound.make(ep, starts, total, wav)
    q = pipe(silent, OW, OH, 20, "medium", "-maxrate", "14M", "-bufsize", "28M")
    for i, (s, f) in enumerate(zip(shots, parts)):
        for j, im in enumerate(read(f, w, h)):
            if (w, h) != (OW, OH):
                im = im.resize((OW, OH), Image.LANCZOS)
            overlay(im, ep, s, j / FPS, i == 0, OW, OH)
            q.stdin.write(im.tobytes())
    q.stdin.close()
    if q.wait():
        raise SystemExit("ffmpeg failed")
    out = HERE / "out" / (name + ("_draft" if a.draft else "") + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav), "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-2:LRA=9,aresample=48000,alimiter=limit=0.78:level=false", "-ar", "48000", "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)], check=True)
    print(f"{out.relative_to(HERE)} ready: {total:.1f} s, {OW}x{OH}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
