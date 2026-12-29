"""RIG_V1: 2D cutout skeletal animation for persona sprites.

Model borrowed from Spine/OpenBone/Zolid rig: a bone tree with per-part
images, joint pivots, parent-chained affine transforms, and a walk cycle
where legs and arms swing in opposite phase. Rendering is deterministic
(no neural warping), so a static persona image walks with clean edges.

Preprocessing (prepare_persona.py) supplies per-view part data:
    parts = [
      {'name','image'(RGBA np),'origin'(x,y),'joint'(jx,jy),
       'parent'(name|None),'z'(int draw order),'pivot_parent'(joint in parent space)}
    ]
Bone tree:
    torso
      ├─ head
      ├─ upper_arm_l ─ forearm_l      ├─ upper_arm_r ─ forearm_r
      ├─ thigh_l ─ shin_l             └─ thigh_r ─ shin_r
All joint coordinates are in full-image pixels; transforms accumulate
down the tree so children follow their parent's motion.
"""

import math

import cv2
import numpy as np

# ---- walk-cycle tuning: a calm "stroll", never a run -----------------------
THIGH_AMP = math.radians(20)  # thigh swing amplitude
KNEE_AMP = math.radians(32)  # knee flex during swing phase
ARM_AMP = math.radians(13)  # counter-swing arms
TORSO_LEAN = math.radians(2.2)  # gentle forward lean while walking
BOB_AMP = 0.022  # vertical bob as a fraction of body height
HEAD_AMP = math.radians(2.0)
BREATH_PERIOD = 3.6  # idle breathing seconds


def _affine(joint, angle, parent_mat):
    """Local rotation around joint, chained onto parent's matrix (2x3)."""
    jx, jy = joint
    c, s = math.cos(angle), math.sin(angle)
    local = np.array(
        [[c, -s, jx - c * jx + s * jy], [s, c, jy - s * jx - c * jy]], dtype=np.float64
    )
    m = np.eye(3)
    m[:2] = local
    pm = np.eye(3)
    pm[:2] = parent_mat
    out = pm @ m
    return out[:2]


def _identity():
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _warp(part, mat, out_w, out_h):
    img = part["image"]
    ox, oy = part["origin"]
    m = mat.copy()
    # part pixel (u,v) maps to full-image (u+ox, v+oy); the origin offset
    # must be transformed by the SAME rotation, not added raw.
    m[0, 2] += mat[0, 0] * ox + mat[0, 1] * oy
    m[1, 2] += mat[1, 0] * ox + mat[1, 1] * oy
    return cv2.warpAffine(
        img,
        m.astype(np.float32),
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _over(dst, src):
    """Alpha-over src onto dst (both RGBA float 0..1)."""
    sa = src[..., 3:4]
    da = dst[..., 3:4]
    out_a = sa + da * (1 - sa)
    rgb = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(out_a, 1e-6)
    dst[..., :3] = rgb
    dst[..., 3:4] = out_a
    return dst


class Rig:
    """One persona view (front/left/right) with its part images and bone tree."""

    def __init__(self, parts, size):
        self.parts = {p["name"]: p for p in parts}
        self.w, self.h = size  # full-image canvas size
        # parent joint coordinates come from the part named in 'pivot_parent'
        self.order = [
            "torso",
            "head",
            "upper_arm_l",
            "forearm_l",
            "upper_arm_r",
            "forearm_r",
            "thigh_l",
            "shin_l",
            "thigh_r",
            "shin_r",
        ]

    def _matrices(self, angles):
        mats = {}
        for name in self.order:
            part = self.parts.get(name)
            if part is None:
                continue
            parent = part["parent"]
            pm = mats[parent] if parent in mats else _identity()
            mats[name] = _affine(part["joint"], angles.get(name, 0.0), pm)
        return mats

    def render(self, phase=None, t=0.0, walking=False):
        """Render the persona at a walk phase (radians) or idle breathing (t sec)."""
        angles = {}
        bob = 0.0
        if walking and phase is not None:
            s = math.sin(phase)
            s2 = math.sin(phase + math.pi)
            angles["thigh_l"] = THIGH_AMP * s
            angles["thigh_r"] = THIGH_AMP * s2
            # knees flex mostly while the leg swings forward/backward
            angles["shin_l"] = KNEE_AMP * max(0.0, -math.cos(phase))
            angles["shin_r"] = KNEE_AMP * max(0.0, math.cos(phase))
            angles["upper_arm_l"] = -ARM_AMP * s
            angles["upper_arm_r"] = -ARM_AMP * s2
            angles["forearm_l"] = -ARM_AMP * 0.4 * s
            angles["forearm_r"] = -ARM_AMP * 0.4 * s2
            angles["torso"] = TORSO_LEAN
            angles["head"] = HEAD_AMP * math.sin(phase) * 0.4
            bob = BOB_AMP * self.h * math.sin(2 * phase)
        else:
            # idle: subtle breathing (scale torso via tiny angle), head sway
            b = math.sin(2 * math.pi * t / BREATH_PERIOD)
            angles["torso"] = math.radians(0.5) * b
            angles["head"] = math.radians(0.8) * math.sin(2 * math.pi * t / (BREATH_PERIOD * 1.7))
            bob = self.h * 0.004 * b
        mats = self._matrices(angles)
        out = np.zeros((self.h, self.w, 4), np.float32)
        # z-order: far-side limbs behind torso, near-side in front
        zlist = sorted((n for n in self.order if n in self.parts), key=lambda n: self.parts[n]["z"])
        for name in zlist:
            part = self.parts[name]
            m = mats[name].copy()
            m[1, 2] += bob
            layer = _warp(part, m, self.w, self.h).astype(np.float32) / 255.0
            out = _over(out, layer)
        result = (np.clip(out, 0, 1) * 255).astype(np.uint8)
        # one global softening pass: hides hard part boundaries without seams
        result[..., 3] = cv2.GaussianBlur(result[..., 3], (3, 3), 0.6)
        return result

    # ------------------------------------------------------- frame caching

    def precompute(self, walk_frames=24, idle_frames=12):
        """Pre-render one full walk cycle and one idle breathing cycle.

        Runtime then only picks a cached frame (no per-frame warping), which
        keeps many NPCs smooth on the Jetson CPU.
        """
        self.walk_frames = [
            self.render(phase=2 * math.pi * i / walk_frames, walking=True)
            for i in range(walk_frames)
        ]
        self.idle_frames = [
            self.render(t=BREATH_PERIOD * i / idle_frames, walking=False)
            for i in range(idle_frames)
        ]
        return self

    def frame_at(self, phase01, walking):
        """Fetch a cached frame by normalized cycle position (0..1)."""
        if not hasattr(self, "walk_frames"):
            self.precompute()
        frames = self.walk_frames if walking else self.idle_frames
        idx = int(phase01 * len(frames)) % len(frames)
        return frames[idx]


def angles_for_preview(phase):
    """Expose the joint angles (for tests / debug)."""
    return {
        "thigh_l": THIGH_AMP * math.sin(phase),
        "thigh_r": THIGH_AMP * math.sin(phase + math.pi),
        "shin_l": KNEE_AMP * max(0.0, -math.cos(phase)),
        "shin_r": KNEE_AMP * max(0.0, math.cos(phase)),
    }
