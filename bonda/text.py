"""Telugu captions, title badge, end card and big comic words."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = Path(__file__).parent / "fonts"
WHITE, INK, YELLOW, RED = (255, 255, 255), (28, 16, 12), (255, 206, 56), (222, 58, 40)
COLOR = dict(uncle=(150, 232, 130), nanna=(110, 205, 255), bujji=(255, 214, 64), amma=(255, 140, 178), bonda=(255, 164, 82))


@lru_cache(32)
def font(size, name="BalooTammudu2-ExtraBold.ttf"):
    return ImageFont.truetype(str(FONTS / name), size, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(512)
def spoken(words, active, who, W):
    """Caption that follows the voice. words: ((text, starred), ...)."""
    size = int(W * .092)
    f = font(size)
    sp, lines, cur, x = f.getlength(" ") * 1.1, [], [], 0
    for i, (w, h) in enumerate(words):
        l = f.getlength(w)
        if cur and x + sp + l > W * .88:
            lines.append((cur, x))
            cur, x = [], 0
        cur.append((w, h, i, x + (sp if cur else 0)))
        x = cur[-1][3] + l
    lines.append((cur, x))
    lh = int(size * 1.28)
    im = Image.new("RGBA", (W, lh * len(lines) + size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    st = max(2, int(size * .13))
    for go in (0, 1):
        for n, (ln, wd) in enumerate(lines):
            for w, h, i, x in ln:
                p = ((W - wd) / 2 + x, size * .15 + n * lh)
                if go:
                    d.text(p, w, font=f, fill=(COLOR.get(who, YELLOW) if i == active or h else WHITE) + (255,))
                else:
                    d.text((p[0], p[1] + size * .05), w, font=f, fill=INK + (255,), stroke_width=st, stroke_fill=INK + (255,))
    return im


@lru_cache(8)
def badge(number, title, W):
    """Red strip with the show name and the title of today's story."""
    a, b = font(int(W * .050)), font(int(W * .098))
    tw = max(b.getlength(title), a.getlength(f"మా బోండా  •  {number}") + W * .03)
    w, h = int(tw + W * .11), int(W * .26)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, h * .20, w - 1, h - 1), W * .035, fill=RED + (255,), outline=WHITE + (255,), width=max(2, W // 180))
    lw = a.getlength(f"మా బోండా  •  {number}") + W * .06
    d.rounded_rectangle(((w - lw) / 2, 0, (w + lw) / 2, h * .36), W * .03, fill=YELLOW + (255,), outline=WHITE + (255,), width=max(2, W // 240))
    d.text((w / 2, h * .195), f"మా బోండా  •  {number}", font=a, fill=INK + (255,), anchor="mm")
    d.text((w / 2, h * .69), title, font=b, fill=WHITE + (255,), anchor="mm")
    return im


@lru_cache(8)
def end(W, line="రేపు కలుద్దాం!"):
    f = font(int(W * .135))
    im = Image.new("RGBA", (W, int(W * .30)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((W / 2, W * .15), line, font=f, fill=YELLOW + (255,), anchor="mm", stroke_width=W // 70, stroke_fill=INK + (255,))
    d.text((W / 2, W * .15), line, font=f, fill=YELLOW + (255,), anchor="mm")
    return im


@lru_cache(32)
def comic(word, W):
    """A big tilted comic word such as !? or a sound."""
    f = font(int(W * (.24 if len(word) < 4 else .15)))
    w = int(f.getlength(word) + W * .10)
    h = int(f.size * 2.5)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((w / 2, h / 2), word, font=f, fill=WHITE + (255,), anchor="mm", stroke_width=W // 45, stroke_fill=WHITE + (255,))
    d.text((w / 2, h / 2), word, font=f, fill=RED + (255,), anchor="mm", stroke_width=W // 90, stroke_fill=INK + (255,))
    d.text((w / 2, h / 2), word, font=f, fill=RED + (255,), anchor="mm")
    return im.rotate(9, Image.BICUBIC, expand=True)


def paste(img, layer, x, y, alpha=1., scale=1.):
    """Draw a picture centred at (x, y)."""
    if alpha <= .01 or scale <= .02:
        return
    if scale != 1:
        layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.BILINEAR)
    if alpha < 1:
        layer = layer.copy()
        layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(layer, (int(x - layer.width / 2), int(y - layer.height / 2)), layer)
