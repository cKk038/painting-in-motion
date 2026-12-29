"""EFFECTS_V1: ambient painting animation, petal particles, scroll-open easing.

All CPU/numpy/Pillow, unit-testable without camera or GPU:
- AmbientFX: gentle cyclic warping of three decoration bands (flags / trees /
  water shimmer) via precomputed sinusoid offsets; blended per frame.
- Petals: gravity + sway particle burst (ink-warm palette), spawned from tree
  positions; triggered by a raise-hand event from gait landmarks.
- scroll_open: ease-out curve for the opening-scroll camera pan.
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def scroll_open(t, duration=2.5):
    """Progress 0..1 with ease-in-out; 1 after duration. Camera pan factor."""
    if t <= 0:
        return 0.0
    if t >= duration:
        return 1.0
    x = t / duration
    return x * x * (3.0 - 2.0 * x)  # smoothstep: gentle start, gentle settle


class AmbientFX:
    """Cyclic decoration-band animation on the scene background.

    bands: list of (x0, y0, x1, y1, kind) scene-pixel rects, kind in
    {'flag','tree','water'}. Each frame we warp the band by a tiny vertical
    sinusoid with per-kind phase/period, plus slight brightness ripple for
    water. Applied onto an RGBA canvas copy in place at low cost.
    """

    PERIOD = {"flag": 1.6, "tree": 3.2, "water": 2.1}
    AMPL = {"flag": 2.2, "tree": 1.2, "water": 1.0}

    def __init__(self, bands):
        self.bands = [tuple(b) for b in bands]
        self.t = 0.0

    def update(self, dt):
        self.t += dt

    def apply(self, arr):
        """arr: RGBA uint8 canvas (scene resolution). Modified in place."""
        H, W = arr.shape[:2]
        for x0, y0, x1, y1, kind in self.bands:
            bx0, by0 = max(0, int(x0)), max(0, int(y0))
            bx1, by1 = min(W, int(x1)), min(H, int(y1))
            if bx1 - bx0 < 4 or by1 - by0 < 4:
                continue
            period = self.PERIOD.get(kind, 3.0)
            amp = self.AMPL.get(kind, 1.0)
            # vertical shift grows toward the band's free edge (bottom for flags).
            w = bx1 - bx0
            xs = np.arange(w, dtype=np.float32)
            phase = 2 * math.pi * (self.t / period)
            wave = np.sin(phase + xs / max(8.0, w * 0.35)) * amp
            depth = (np.linspace(0.0, 1.0, by1 - by0) ** 1.5)[:, None]  # rows deeper -> move more
            shift = np.rint(wave[None, :] * depth).astype(np.int32)
            band = arr[by0:by1, bx0:bx1].copy()
            out = band.copy()
            h = by1 - by0
            # Column-wise roll driven by the BOTTOM row's shift (free edge of
            # flags/branches): top stays anchored, bottom swings.
            col_shift = shift[-1]
            for col in range(0, w, 2):
                s = int(col_shift[col])
                if s > 0:
                    out[: h - s, col : col + 2] = band[s:, col : col + 2]
                elif s < 0:
                    out[-s:, col : col + 2] = band[: h + s, col : col + 2]
            arr[by0:by1, bx0:bx1] = out
            if kind == "water":
                ripple = (0.5 + 0.5 * np.sin(phase * 2 + xs / max(6.0, w * 0.2))) * 8.0
                roi = arr[by0:by1, bx0:bx1, :3].astype(np.float32)
                roi += ripple[None, :, None]
                arr[by0:by1, bx0:bx1, :3] = np.clip(roi, 0, 255).astype(np.uint8)
        return arr


class Petals:
    """Falling petal particles (ink-warm palette) with gravity and sway."""

    PALETTE = ((214, 176, 158), (224, 190, 168), (204, 158, 148), (232, 205, 180))

    def __init__(self):
        self.parts = []  # each: [x, y, vx, vy, size, color_idx, spin]
        self.active_until = 0.0

    def burst(self, now, centers, count=36, spread=60.0):
        """Spawn petals from scene-pixel centers (tree positions)."""
        rng = np.random.default_rng(int(now * 1000) % (2**31))
        for cx, cy in centers:
            n = max(8, count // len(centers))
            xs = rng.normal(cx, spread * 0.4, n)
            ys = rng.normal(cy, spread * 0.15, n)
            for x, y in zip(xs, ys):
                self.parts.append(
                    [
                        float(x),
                        float(y),
                        float(rng.normal(0, 6)),
                        float(rng.normal(18, 8)),
                        float(rng.uniform(2.5, 5.0)),
                        int(rng.integers(4)),
                        float(rng.uniform(0, 6.28)),
                    ]
                )
        self.active_until = now + 3.2

    def update(self, dt, now):
        alive = []
        for p in self.parts:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[6] += dt * 3.0
            p[3] = min(p[3] + 30.0 * dt, 60.0)  # gravity, terminal
            if p[1] < 900 and now < self.active_until + 2.0:
                alive.append(p)
        self.parts = alive

    def draw(self, arr):
        """Draw petals onto RGBA uint8 canvas arr in place."""
        if not self.parts:
            return arr
        H, W = arr.shape[:2]
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for x, y, vx, vy, size, ci, spin in self.parts:
            if not (0 <= x < W and 0 <= y < H):
                continue
            c = self.PALETTE[ci]
            wob = math.sin(spin) * 0.5 + 0.5
            alpha = int(150 + 70 * wob)
            w = max(2, int(size * (0.7 + 0.6 * wob)))
            h = max(1, int(size * 0.45))
            d.ellipse((x - w // 2, y - h // 2, x + w // 2, y + h // 2), fill=c + (alpha,))
        layer = layer.filter(ImageFilter.GaussianBlur(0.6))
        la = np.asarray(layer).astype(np.float32)
        a = la[..., 3:4] / 255.0
        roi = arr[..., :3].astype(np.float32)
        arr[..., :3] = np.clip(la[..., :3] * a + roi * (1.0 - a), 0, 255).astype(np.uint8)
        return arr

    @property
    def empty(self):
        return not self.parts


def hand_raise_event(points, t, state, hold=0.4, cooldown=6.0):
    """Detect wrist(s) above nose for `hold` seconds; returns True on trigger.

    points: 33x4 landmarks or None. state: dict with keys last_t, held_since,
    last_trigger (mutable). Trigger at most once per cooldown window.
    """
    if points is None:
        state["held_since"] = None
        return False
    nose_y = float(points[0, 1])
    left_up = float(points[15, 1]) < nose_y - 0.02 and points[15, 3] > 0.4
    right_up = float(points[16, 1]) < nose_y - 0.02 and points[16, 3] > 0.4
    if left_up or right_up:
        if state.get("held_since") is None:
            state["held_since"] = t
        if t - state["held_since"] >= hold:
            if t - state.get("last_trigger", -1e9) >= cooldown:
                state["last_trigger"] = t
                state["held_since"] = None
                return True
    else:
        state["held_since"] = None
    return False
