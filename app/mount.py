"""MOUNT_V1: museum-style handscroll mounting for the live view.

A Song-dynasty handscroll is presented as: dark exhibition surround, wide silk
borders (ling) above and below the painting, wooden roller rods on both ends,
colophon in classical serif type, and a vermilion collector seal. This module
turns the live 1280x720 viewport into that presentation, pure PIL/numpy.
"""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1280, 720
MARGIN_X = 80  # silk side margins
MARGIN_Y = 45  # silk top/bottom margins
ROD_W = 14  # wooden roller width
INK = (74, 58, 42)  # colophon ink brown
SILK = (231, 222, 200)  # aged silk base
VERMILION = (158, 44, 36)

FONT_CANDIDATES = (
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)


def _font(size):
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def silk_texture(w=W, h=H, seed=3):
    """Aged-silk ground with very subtle fibre noise."""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), np.float32)
    base[:] = np.array(SILK, np.float32)
    noise = rng.normal(0, 1.6, (h, w, 1))
    base = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(base, "RGB")


def _draw_rod(canvas, x, y0, y1):
    """Wooden roller with pale end knobs (both tips)."""
    d = ImageDraw.Draw(canvas)
    d.rectangle((x, y0, x + ROD_W, y1), fill=(58, 42, 26))
    d.rectangle((x + 2, y0, x + 4, y1), fill=(86, 64, 40))  # grain highlight
    for yy in (y0, y1 - 10):
        d.rounded_rectangle((x - 3, yy, x + ROD_W + 3, yy + 10), 4, fill=(196, 182, 152))


def _seal(canvas, cx, cy, size, chars="游"):
    """Vermilion square seal with a single character, slightly weathered."""
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(
        (cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2),
        radius=max(2, size // 10),
        fill=VERMILION,
    )
    f = _font(int(size * 0.62))
    d.text((cx, cy), chars, font=f, fill=(232, 222, 204), anchor="mm")


def mount_scroll(
    display, title="清明上河图", subtitle="人在画中游", footer="宋 · 张择端（局部）", seed=3
):
    """Mount a 16:9 viewport image into a silk-bordered handscroll frame.

    display: PIL image (any 16:9 size). Returns 1280x720 RGB image.
    """
    # Only cache the static surround. Never retain a live viewport in the cache.
    canvas = _surround(title, subtitle, footer, seed).copy()
    iw, ih = W - 2 * MARGIN_X, H - 2 * MARGIN_Y
    inner = display.convert("RGB").resize((iw, ih), Image.Resampling.LANCZOS)
    canvas.paste(inner, (MARGIN_X, MARGIN_Y))
    return canvas


@lru_cache(maxsize=2)
def _surround(title, subtitle, footer, seed):
    canvas = silk_texture(seed=seed)
    iw, ih = W - 2 * MARGIN_X, H - 2 * MARGIN_Y
    # soft mount shadow around the painting
    shadow = Image.new("L", (iw + 16, ih + 16), 0)
    ImageDraw.Draw(shadow).rectangle((8, 8, iw + 8, ih + 8), fill=70)
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    canvas.paste((96, 84, 62), (MARGIN_X - 8, MARGIN_Y - 8), shadow)
    # roller rods on both ends
    _draw_rod(canvas, MARGIN_X - ROD_W - 8, MARGIN_Y - 6, MARGIN_Y + ih + 6)
    _draw_rod(canvas, W - MARGIN_X + 8, MARGIN_Y - 6, MARGIN_Y + ih + 6)
    # colophon: title top-right (right-aligned), subtitle to its left, smaller
    d = ImageDraw.Draw(canvas)
    tf = _font(34)
    sf = _font(22)
    ff = _font(18)
    d.text((W - MARGIN_X - 4, 10), title, font=tf, fill=INK, anchor="rt")
    d.text((MARGIN_X + 4, 18), subtitle, font=sf, fill=(110, 88, 62), anchor="lt")
    # bottom border: footer left, seal right
    d.text((MARGIN_X + 4, H - 32), footer, font=ff, fill=(110, 88, 62), anchor="lt")
    _seal(canvas, W - MARGIN_X - 22, H - 24, 30, "游")
    return canvas


def ink_figure(width=60, height=110):
    """Ink-wash silhouette for the demo stand-in: low-saturation ink-blue,
    soft edges, darker robe below the waist (replacing the flat cyan block)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ink = (56, 66, 74, 255)  # ink-blue, desaturated
    ink_dark = (44, 52, 60, 255)
    d.ellipse((width // 3, 0, 2 * width // 3, height // 5), fill=ink)  # head
    d.rounded_rectangle(
        (width // 4, height // 5, 3 * width // 4, int(height * 0.68)), 8, fill=ink
    )  # torso
    d.line(
        (int(width * 0.38), int(height * 0.62), int(width * 0.30), height - 2),
        fill=ink_dark,
        width=max(4, width // 7),
    )  # legs
    d.line(
        (int(width * 0.62), int(height * 0.62), int(width * 0.70), height - 2),
        fill=ink_dark,
        width=max(4, width // 7),
    )
    return img.filter(ImageFilter.GaussianBlur(1.0))
