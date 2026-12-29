"""PERSONA_V1: static persona images + skeletal animation for the player & NPCs.

LAYERED_V2: the player now renders via layered.py (rigid head+torso, swinging
limbs) which preserves the persona's face/hair/clothing pixel-perfect. The old
cutout PersonaRig remains for NPC sprites.
"""

import math
from pathlib import Path

from PIL import Image

from layered import build_layers, render_frame
from mount import ink_figure
from prepare_persona import ensure_alpha, load_view, prepare
from rig import BREATH_PERIOD, Rig

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "persona"


class LayeredPersona:
    """Front/side persona views rendered with the layered (rigid core) rig."""

    def __init__(self, use_pose=True):
        self.views = {}
        for view in ("front", "left", "right"):
            path = ASSET_DIR / f"{view}.png"
            if not path.exists():
                continue
            img = Image.open(path).convert("RGBA")
            if img.height > 480:
                img = img.resize((int(img.width * 480 / img.height), 480), Image.Resampling.LANCZOS)
            data = prepare(img, side=view, use_pose=use_pose)
            rgba = ensure_alpha(img)
            layers, size = build_layers(rgba, data["skeleton"])
            self.views[view] = (layers, size)
        # fall back: any available view stands in for missing ones
        if self.views and "front" not in self.views:
            self.views["front"] = next(iter(self.views.values()))

    def render(self, direction, phase, walking, t):
        view = "front" if not walking else ("left" if direction < 0 else "right")
        if view not in self.views:
            view = "front"
        if view not in self.views:
            return {"image": ink_figure(), "nominal": 110, "anchor": (30, 110)}
        layers, size = self.views[view]
        arr = render_frame(layers, size, phase=phase, walking=walking, t=t)
        return {
            "image": Image.fromarray(arr),
            "nominal": size[1],
            "anchor": (size[0] / 2.0, size[1]),
        }


class PersonaRig:
    def __init__(self, use_pose=False):
        self.rigs = {}
        for view in ("front", "left", "right"):
            try:
                data = load_view(view, use_pose=use_pose)
                self.rigs[view] = Rig(data["parts"], data["size"]).precompute()
            except FileNotFoundError:
                self.rigs[view] = None

    def render(self, direction, phase, walking, t):
        view = "front" if not walking else ("left" if direction < 0 else "right")
        rig = self.rigs.get(view) or self.rigs.get("front")
        if rig is None:
            return {"image": ink_figure(), "nominal": 110, "anchor": (30, 110)}
        # cached frame lookup: normalized cycle position, no per-frame warping
        if walking:
            arr = rig.frame_at((phase / (2 * math.pi)) % 1.0, True)
        else:
            arr = rig.frame_at((t / BREATH_PERIOD) % 1.0, False)
        return {"image": Image.fromarray(arr), "nominal": rig.h, "anchor": (rig.w / 2.0, rig.h)}


def rig_from_sprite(sprite_rgba, side="left"):
    """Build a Rig from an NPC sprite (RGBA PIL image, cropped painting figure)."""
    data = prepare(sprite_rgba, side=side, use_pose=False)
    if not data["parts"]:
        return None
    return Rig(data["parts"], data["size"]).precompute()
