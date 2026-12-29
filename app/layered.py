"""LAYERED_V1: rigid head+torso, swinging limbs -- the museum-grade approach.

Key insight from failed MLS/cutout attempts: the persona's face, hair and
clothing must NEVER be warped. So the head+torso are cropped as ONE rigid
image (pixel-identical to the source, identity fully preserved), and only
the legs and arms swing gently at the hip/shoulder. The rigid core is pasted
last, covering the limb root seams.

Render order: far arm/leg -> near leg/arm -> rigid core (on top).
"""

import math

import cv2
import numpy as np

LEG_AMP = math.radians(17)
ARM_AMP = math.radians(11)
CORE_TILT = math.radians(1.2)


def build_layers(rgba, skeleton):
    """Crop the persona into: core (rigid head+torso), leg_l/r, arm_l/r.

    All in full-image pixel coords; each layer stores image + origin + pivot.
    """
    h, w = rgba.shape[:2]
    sk = skeleton
    cx = w / 2.0
    pelvis_y = sk["pelvis"][1]
    head_top_y = sk["head_top"][1]
    # core spans head to pelvis, torso width plus a little shoulder margin
    core_x0 = int(max(0, cx - w * 0.20))
    core_x1 = int(min(w, cx + w * 0.20))
    core_y0 = int(max(0, head_top_y - h * 0.01))
    core_y1 = int(min(h, pelvis_y + h * 0.02))
    layers = {}
    core = rgba[core_y0:core_y1, core_x0:core_x1].copy()
    layers["core"] = {
        "image": core,
        "origin": (core_x0, core_y0),
        "pivot": (cx - core_x0, pelvis_y - core_y0),
    }
    # legs: from pelvis to ankle, split by hip x
    for side in ("l", "r"):
        hip = sk[f"hip_{side}"]
        ankle = sk[f"ankle_{side}"]
        knee = sk[f"knee_{side}"]
        lx0 = int(max(0, min(hip[0], ankle[0], knee[0]) - w * 0.06))
        lx1 = int(min(w, max(hip[0], ankle[0], knee[0]) + w * 0.06))
        ly0 = int(max(0, pelvis_y - h * 0.01))
        ly1 = int(min(h, ankle[1] + h * 0.03))
        if lx1 - lx0 < 3 or ly1 - ly0 < 3:
            continue
        leg = rgba[ly0:ly1, lx0:lx1].copy()
        layers[f"leg_{side}"] = {
            "image": leg,
            "origin": (lx0, ly0),
            "pivot": (hip[0] - lx0, hip[1] - ly0),
        }
        # arms: shoulder to wrist, outside the torso
        sho = sk[f"shoulder_{side}"]
        wri = sk[f"wrist_{side}"]
        elb = sk[f"elbow_{side}"]
        ax0 = int(max(0, min(sho[0], wri[0], elb[0]) - w * 0.05))
        ax1 = int(min(w, max(sho[0], wri[0], elb[0]) + w * 0.05))
        ay0 = int(max(0, sho[1] - h * 0.02))
        ay1 = int(min(h, wri[1] + h * 0.03))
        if ax1 - ax0 < 3 or ay1 - ay0 < 3:
            continue
        arm = rgba[ay0:ay1, ax0:ax1].copy()
        layers[f"arm_{side}"] = {
            "image": arm,
            "origin": (ax0, ay0),
            "pivot": (sho[0] - ax0, sho[1] - ay0),
        }
    return layers, (w, h)


def _rotate_paste(canvas, layer, angle, dx=0.0, dy=0.0, flip=False):
    """Rotate a layer around its pivot and alpha-over onto canvas (RGBA np)."""
    img = layer["image"]
    if flip:
        img = cv2.flip(img, 1)
        px = img.shape[1] - 1 - layer["pivot"][0]
    else:
        px = layer["pivot"][0]
    py = layer["pivot"][1]
    ox, oy = layer["origin"]
    h, w = img.shape[:2]
    c, s = math.cos(angle), math.sin(angle)
    # rotation around pivot (in layer-local coords)
    M = np.array([[c, -s, px - c * px + s * py], [s, c, py - s * px - c * py]], dtype=np.float32)
    # place at original origin + translation
    M[0, 2] += ox + dx
    M[1, 2] += oy + dy
    warped = cv2.warpAffine(
        img,
        M,
        (canvas.shape[1], canvas.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    a = warped[..., 3:4].astype(np.float32) / 255.0
    dst_rgb = canvas[..., :3].astype(np.float32)
    src_rgb = warped[..., :3].astype(np.float32)
    canvas[..., :3] = np.clip(src_rgb * a + dst_rgb * (1 - a), 0, 255).astype(np.uint8)
    canvas[..., 3] = np.maximum(canvas[..., 3], warped[..., 3])
    return canvas


def render_frame(layers, size, phase=0.0, walking=False, t=0.0, flip=False):
    """Render the persona. Rigid core stays unwarped; limbs swing gently."""
    w, h = size
    canvas = np.zeros((h, w, 4), np.uint8)
    s = math.sin(phase) if walking else 0.0
    bob = (
        (math.sin(2 * phase) * h * 0.008)
        if walking
        else (math.sin(2 * math.pi * t / 3.6) * h * 0.004)
    )
    tilt = (CORE_TILT if walking else 0.0) + math.radians(0.4) * math.sin(t * 0.7)
    order = ["arm_r", "leg_r", "leg_l", "arm_l"]  # far first
    for name in order:
        if name not in layers:
            continue
        is_leg = name.startswith("leg")
        sign = 1.0 if name.endswith("l") else -1.0
        amp = LEG_AMP if is_leg else ARM_AMP
        angle = amp * s * sign if walking else 0.0
        canvas = _rotate_paste(canvas, layers[name], angle, dy=bob * 0.4, flip=flip)
    # rigid core last (covers limb root seams), only bob + tiny tilt
    canvas = _rotate_paste(canvas, layers["core"], tilt, dy=bob, flip=flip)
    return canvas
