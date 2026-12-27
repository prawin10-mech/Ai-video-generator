"""Captions, the day title and the small status line."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).parent / "fonts"
WHITE, AMBER = (255, 255, 255), (255, 186, 73)


@lru_cache(32)
def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


@lru_cache(64)
def caption(text, W, H):
    """Big two-line caption. Words between *stars* are amber. Returns an RGBA picture."""
    size = int(W * .080)
    words, hot = [], False
    for w in text.split():
        if w.startswith("*"):
            hot = True
        words.append((w.replace("*", ""), hot))
        if w.rstrip(".,!?…").endswith("*") or w.endswith("*"):
            hot = False
    while True:
        f = font("Poppins-Bold.ttf", size)
        sp, lines, cur, x = f.getlength(" "), [], [], 0
        for w, h in words:
            l = f.getlength(w)
            if cur and x + sp + l > W * .84:
                lines.append((cur, x))
                cur, x = [], 0
            cur.append((w, h, x + (sp if cur else 0)))
            x = cur[-1][2] + l
        lines.append((cur, x))
        if len(lines) <= 3 or size < W * .05:
            break
        size = int(size * .92)
    lh = int(size * 1.22)
    im = Image.new("RGBA", (W, lh * len(lines) + size), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0)
    for layer, d in ((0, ImageDraw.Draw(sh)), (1, ImageDraw.Draw(im))):
        for i, (ln, wd) in enumerate(lines):
            for w, h, x in ln:
                p = ((W - wd) / 2 + x, size * .4 + i * lh)
                if layer:
                    d.text(p, w, font=f, fill=(AMBER if h else WHITE) + (255,))
                else:
                    d.text(p, w, font=f, fill=255, stroke_width=max(2, size // 12), stroke_fill=255)
    soft = np.maximum(np.asarray(sh.filter(ImageFilter.GaussianBlur(size * .16)), float) * 1.25, np.asarray(sh.filter(ImageFilter.GaussianBlur(size * .03)), float) * .72).clip(0, 225)
    back = Image.merge("RGBA", [Image.new("L", im.size, 0)] * 3 + [Image.fromarray(soft.astype(np.uint8))])
    return Image.alpha_composite(back, im)


@lru_cache(8)
def title(day, name, W, H):
    im = Image.new("RGBA", (W, int(H * .30)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    a, b = font("Anton-Regular.ttf", int(W * .30)), font("Poppins-Bold.ttf", int(W * .052))
    d.text((W / 2, H * .115), f"DAY {day}", font=a, fill=WHITE + (255,), anchor="mm")
    s = " ".join(name.upper()) if len(name) < 17 else name.upper()
    d.text((W / 2, H * .222), s, font=b, fill=AMBER + (255,), anchor="mm")
    glow = im.filter(ImageFilter.GaussianBlur(W * .02))
    g = np.asarray(glow).copy()
    g[..., :3] = 0
    return Image.alpha_composite(Image.fromarray(g), im)


@lru_cache(64)
def status(day, clock, temp, W, H):
    im = Image.new("RGBA", (W, int(H * .05)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = font("Poppins-Bold.ttf", int(W * .034))
    x = W * .06
    for i, (s, c) in enumerate(((f"DAY {day}", AMBER), (clock, WHITE), (temp, (170, 214, 255)))):
        if s:
            d.text((x, H * .022), s, font=f, fill=c + (235,), anchor="lm", stroke_width=max(1, W // 540), stroke_fill=(0, 0, 0, 150))
            x += f.getlength(s) + W * .04
    return im


def paste(img, layer, y, alpha=1., scale=1.):
    """Draw a caption picture onto the frame, centred, at height y."""
    if alpha <= .01:
        return
    if scale != 1:
        layer = layer.resize((int(layer.width * scale), int(layer.height * scale)), Image.BILINEAR)
    if alpha < 1:
        a = layer.getchannel("A").point(lambda v: int(v * alpha))
        layer = layer.copy()
        layer.putalpha(a)
    img.paste(layer, ((img.width - layer.width) // 2, int(y - layer.height / 2)), layer)


@lru_cache(256)
def spoken(words, active, W, H):
    """A caption that follows the voice. words: ((text, starred), ...). The word being said is amber."""
    size = int(W * .082)
    f = font("Poppins-Bold.ttf", size)
    sp, lines, cur, x = f.getlength(" "), [], [], 0
    for i, (w, h) in enumerate(words):
        l = f.getlength(w)
        if cur and x + sp + l > W * .86:
            lines.append((cur, x))
            cur, x = [], 0
        cur.append((w, h, i, x + (sp if cur else 0)))
        x = cur[-1][3] + l
    lines.append((cur, x))
    lh = int(size * 1.2)
    im = Image.new("RGBA", (W, lh * len(lines) + size), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0)
    for layer, d in ((0, ImageDraw.Draw(sh)), (1, ImageDraw.Draw(im))):
        for n, (ln, wd) in enumerate(lines):
            for w, h, i, x in ln:
                p = ((W - wd) / 2 + x, size * .4 + n * lh)
                if layer:
                    d.text(p, w, font=f, fill=(AMBER if i == active or (h and i < active) else WHITE) + (255,))
                else:
                    d.text(p, w, font=f, fill=255, stroke_width=max(2, size // 12), stroke_fill=255)
    a = np.maximum(np.asarray(sh.filter(ImageFilter.GaussianBlur(size * .16)), float) * 1.25, np.asarray(sh.filter(ImageFilter.GaussianBlur(size * .03)), float) * .72).clip(0, 225)
    back = Image.merge("RGBA", [Image.new("L", im.size, 0)] * 3 + [Image.fromarray(a.astype(np.uint8))])
    return Image.alpha_composite(back, im)
