"""VISUAL_V1: painting-style presentation for the composited person.

Migrated from the legacy project_painting/src/calibration.py silk blending
(dynamic-range compression, desaturation, warm silk tint multiply) and adds:
- soft ground shadow that fades as feet lift,
- feathered rectangle occlusion (Gaussian coverage, not hard cuts),
- turn animation (horizontal squeeze + flip) so the sprite faces travel direction.

Only numpy + Pillow; no cv2/torch, safe for the render thread and unit tests.
"""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter


class TurnAnim:
    """Smooth 180-degree turn: squeeze width to ~0, swap flip at mid, expand back.

    update(dt, direction, face) -> (width_scale, flip)
    direction: current travel request (-1/0/+1). face: sprite foot-pointing
    orientation (+1 right / -1 left / 0 unknown). The shown orientation must
    match the travel direction, flipping the sprite when they disagree.
    """

    def __init__(self, duration=0.32, stable=0.25):
        self.duration = float(duration)
        self.stable = float(stable)
        self.flip = False  # currently displaying mirrored sprite
        self.target = False  # orientation we want to display
        self.hold = 0.0  # seconds the new target has been stable
        self.t = None  # None = idle, else animation progress seconds

    def update(self, dt, direction, face):
        if direction and face:
            want = (face * direction) < 0
            if want != self.target:
                self.target = want
                self.hold = 0.0
            elif want != self.flip and self.t is None:
                self.hold += dt
                if self.hold >= self.stable:
                    self.t = 0.0
        if self.t is not None:
            self.t += dt
            if self.t >= self.duration * 0.5 and self.flip != self.target:
                self.flip = self.target
            if self.t >= self.duration:
                self.t = None
                self.flip = self.target
                self.hold = 0.0
        w = 1.0
        if self.t is not None:
            w = abs(math.cos(math.pi * min(self.t / self.duration, 1.0)))
            w = max(0.06, w)
        return w, self.flip


@lru_cache(maxsize=64)
def _shadow_profile(rx, ry):
    # Cache the footprint, not the moving actor or the pixels under it.
    y, x = np.ogrid[-ry - 2 : ry + 3, -rx - 1 : rx + 2]
    radius2 = (x / (rx + 1.0)) ** 2 + (y / (ry + 1.5)) ** 2
    return (0.45 * np.maximum(0.0, 1.0 - radius2) ** 2).astype(np.float32)


def draw_shadow(arr, cx, cy, height, bob=0.0, amp=0.0):
    """Soft elliptical contact shadow under the feet, written into RGBA canvas arr."""
    H, W = arr.shape[:2]
    lift = min(1.0, abs(bob) / max(amp * 2.5, 1e-6)) if amp else 0.0
    strength = 0.40 - 0.16 * lift
    rx = max(4, int(max(6, int(height * 0.32)) * (1.0 - 0.18 * lift)))
    ry = max(2, int(max(2, int(height * 0.055)) * (1.0 - 0.18 * lift)))
    profile = _shadow_profile(rx, ry)
    x, y = int(cx) - rx - 1, int(cy) - ry - 2
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + profile.shape[1]), min(H, y + profile.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    roi = arr[y0:y1, x0:x1, :3]
    mask = profile[y0 - y : y1 - y, x0 - x : x1 - x]
    roi[:] = np.rint(roi * (1.0 - strength * mask[..., None]))


def silk_blend_rgb(rgb, bg_mean, blend):
    """Legacy silk blend, RGB float 0..1. rgb (h,w,3), bg_mean (3,). Returns blended."""
    t = rgb * 0.72 + 0.18  # lift blacks, compress whites
    gray = t.mean(axis=2, keepdims=True)
    t = t * 0.78 + gray * 0.22  # tame modern saturation
    tint = np.clip(bg_mean / 0.8235, 0.74, 1.08)  # absorb aged-silk warmth
    t = np.clip(t * (0.48 + 0.52 * tint), 0.0, 1.0)
    return rgb * (1.0 - blend) + t * blend


def paste_sprite(arr, layer, px, py, boxes, silk=0.55, foot_y=None):
    """Composite RGBA sprite layer (uint8 h,w,4) into RGBA canvas arr at (px,py).

    Applies silk blending against the local background, then feathered
    occlusion from scene boxes (box bottom must be below the sprite top area,
    matching the legacy y1<=foot_y+2 skip rule), then premultiplied blending.
    """
    H, W = arr.shape[:2]
    lh, lw = layer.shape[:2]
    if foot_y is None:
        foot_y = py + lh
    x1, y1 = max(0, px), max(0, py)
    x2, y2 = min(W, px + lw), min(H, py + lh)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - px, y1 - py
    sub = layer[sy1 : sy1 + (y2 - y1), sx1 : sx1 + (x2 - x1)]
    if not boxes and silk <= 0.01:
        # Native painting colours need no tint pass. Avoid float RGB buffers.
        roi = arr[y1:y2, x1:x2, :3]
        a = sub[..., 3:4].astype(np.uint16)
        roi[:] = (sub[..., :3] * a + roi * (255 - a) + 127) // 255
        return
    rgb = sub[..., :3].astype(np.float32) / 255.0
    alpha = sub[..., 3:4].astype(np.float32) / 255.0
    if silk > 0.01:
        bg = arr[y1:y2, x1:x2, :3].mean(axis=(0, 1)) / 255.0
        rgb = silk_blend_rgb(rgb, bg, float(silk))
    if boxes:
        cover = np.zeros((y2 - y1, x2 - x1), np.float32)
        for x0, y0, xb, yb in boxes:
            if yb <= foot_y - lh * 0.55:  # occluder must reach down near the person
                continue
            mx1, my1 = max(x1, int(x0)), max(y1, int(y0))
            mx2, my2 = min(x2, math.ceil(xb)), min(y2, math.ceil(yb))
            if mx2 <= mx1 or my2 <= my1:
                continue
            cover[my1 - y1 : my2 - y1, mx1 - x1 : mx2 - x1] = 1.0
        if cover.any():
            cm = Image.fromarray((cover * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
            alpha *= (1.0 - np.asarray(cm).astype(np.float32) / 255.0)[..., None]
    roi = arr[y1:y2, x1:x2, :3].astype(np.float32) / 255.0
    out = rgb * alpha + roi * (1.0 - alpha)
    arr[y1:y2, x1:x2, :3] = np.clip(out * 255.0, 0, 255).astype(np.uint8)
