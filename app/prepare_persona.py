"""PREPARE_PERSONA_V1: turn a static persona image into rig-ready parts.

Input: a persona image (RGBA preferred; RGB gets an alpha via GrabCut).
Skeleton comes from MediaPipe Pose when enabled and available, else a
heuristic proportion-based skeleton. Parts are assigned per-pixel to the
nearest bone segment (Voronoi split), then cropped with feathered edges.

Output: an in-memory dict of parts compatible with rig.Rig.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "persona"


# heuristic joint layout (fractions of person bounding box, y down)
def heuristic_skeleton(w, h, side="front"):
    cx = w / 2.0
    neck = (cx, h * 0.14)
    pelvis = (cx, h * 0.52)
    pts = {
        "head_top": (cx, h * 0.02),
        "neck": neck,
        "pelvis": pelvis,
        "shoulder_l": (cx - w * 0.12, h * 0.18),
        "elbow_l": (cx - w * 0.20, h * 0.34),
        "wrist_l": (cx - w * 0.22, h * 0.50),
        "shoulder_r": (cx + w * 0.12, h * 0.18),
        "elbow_r": (cx + w * 0.20, h * 0.34),
        "wrist_r": (cx + w * 0.22, h * 0.50),
        "hip_l": (cx - w * 0.06, h * 0.52),
        "knee_l": (cx - w * 0.07, h * 0.74),
        "ankle_l": (cx - w * 0.06, h * 0.97),
        "hip_r": (cx + w * 0.06, h * 0.52),
        "knee_r": (cx + w * 0.07, h * 0.74),
        "ankle_r": (cx + w * 0.06, h * 0.97),
    }
    if side in ("left", "right"):
        # side view: arms/legs nearly overlap in x
        for k in list(pts):
            x, y = pts[k]
            if k.startswith(("shoulder", "elbow", "wrist")):
                pts[k] = (cx + (x - cx) * 0.35, y)
            if k.startswith(("hip", "knee", "ankle")):
                pts[k] = (cx + (x - cx) * 0.5, y)
    return pts


# bone segments: (part name, start key, end key, parent, z)
SEGMENTS = [
    ("torso", "neck", "pelvis", None, 3),
    ("head", "head_top", "neck", "torso", 6),
    ("upper_arm_l", "shoulder_l", "elbow_l", "torso", 2),
    ("forearm_l", "elbow_l", "wrist_l", "upper_arm_l", 1),
    ("upper_arm_r", "shoulder_r", "elbow_r", "torso", 4),
    ("forearm_r", "elbow_r", "wrist_r", "upper_arm_r", 5),
    ("thigh_l", "hip_l", "knee_l", "torso", 2),
    ("shin_l", "knee_l", "ankle_l", "thigh_l", 1),
    ("thigh_r", "hip_r", "knee_r", "torso", 4),
    ("shin_r", "knee_r", "ankle_r", "thigh_r", 5),
]
JOINT_KEY = {
    "torso": "neck",
    "head": "neck",
    "upper_arm_l": "shoulder_l",
    "forearm_l": "elbow_l",
    "upper_arm_r": "shoulder_r",
    "forearm_r": "elbow_r",
    "thigh_l": "hip_l",
    "shin_l": "knee_l",
    "thigh_r": "hip_r",
    "shin_r": "knee_r",
}


def _dist_to_segment(px, py, p0, p1):
    """Distance from points to a segment (vectorized)."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy + 1e-9
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / l2, 0.0, 1.0)
    nx = x0 + t * dx
    ny = y0 + t * dy
    return np.hypot(px - nx, py - ny)


def split_parts(rgba, skeleton=None, feather=1.2):
    """Split an RGBA person image into rig parts by nearest bone segment.

    The torso band is protected: pixels inside the trunk rectangle always
    belong to torso, so swinging limbs never rip chunks out of the body.
    """
    h, w = rgba.shape[:2]
    alpha = rgba[..., 3]
    if skeleton is None:
        skeleton = heuristic_skeleton(w, h)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dists = []
    for name, k0, k1, parent, z in SEGMENTS:
        d = _dist_to_segment(xx, yy, skeleton[k0], skeleton[k1])
        dists.append(d)
    dists = np.stack(dists, axis=0)
    nearest = np.argmin(dists, axis=0)
    # torso band protection: neck..pelvis, within trunk width
    cx = w / 2.0
    neck_y = skeleton["neck"][1]
    pelvis_y = skeleton["pelvis"][1]
    trunk = (np.abs(xx - cx) < w * 0.17) & (yy >= neck_y) & (yy <= pelvis_y + h * 0.04)
    torso_idx = [i for i, s in enumerate(SEGMENTS) if s[0] == "torso"][0]
    nearest[trunk] = torso_idx
    parts = []
    for idx, (name, k0, k1, parent, z) in enumerate(SEGMENTS):
        mask = ((nearest == idx) & (alpha > 25)).astype(np.uint8)
        if mask.sum() < 8:
            continue
        part_img = rgba.copy()
        part_img[..., 3] = (alpha * mask).astype(np.uint8)
        # hard assignment (no per-part alpha blur: avoids bright seam lines);
        # the final composite is blurred once in rig.render instead.
        ys, xs = np.where(part_img[..., 3] > 10)
        if len(xs) < 4:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = part_img[y0:y1, x0:x1]
        parts.append(
            {
                "name": name,
                "image": crop,
                "origin": (x0, y0),
                "joint": skeleton[JOINT_KEY[name]],
                "parent": parent,
                "z": z,
            }
        )
    # side-view rescue: a limb that exists only on one side is the NEAR-side
    # limb in the source image, so it must draw in front of the torso.
    for group in (
        ("upper_arm_l", "upper_arm_r"),
        ("forearm_l", "forearm_r"),
        ("thigh_l", "thigh_r"),
        ("shin_l", "shin_r"),
    ):
        present = [p for p in parts if p["name"] in group]
        if len(present) == 1:
            present[0]["z"] = 4 if present[0]["name"].startswith(("upper_arm", "thigh")) else 5
    return parts, skeleton


def ensure_alpha(image):
    """Return RGBA np; if no alpha, estimate with GrabCut around center."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4 and (arr[..., 3] < 250).any():
        return arr
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    h, w = arr.shape[:2]
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.1), int(h * 0.02), int(w * 0.8), int(h * 0.96))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.medianBlur(fg, 5)
    return np.dstack([arr, fg])


def prepare(image, side="front", use_pose=False):
    """Full pipeline: ensure alpha -> (optional MediaPipe skeleton) -> parts."""
    rgba = ensure_alpha(image)
    skeleton = None
    if use_pose:
        try:
            import mediapipe as mp

            with mp.solutions.pose.Pose(static_image_mode=True) as pose:
                res = pose.process(cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR))
                if res.pose_landmarks:
                    h, w = rgba.shape[:2]
                    lm = res.pose_landmarks.landmark

                    def P(i):
                        return (lm[i].x * w, lm[i].y * h)

                    skeleton = {
                        "head_top": P(0),
                        "neck": ((P(11)[0] + P(12)[0]) / 2, (P(11)[1] + P(12)[1]) / 2),
                        "pelvis": ((P(23)[0] + P(24)[0]) / 2, (P(23)[1] + P(24)[1]) / 2),
                        "shoulder_l": P(11),
                        "elbow_l": P(13),
                        "wrist_l": P(15),
                        "shoulder_r": P(12),
                        "elbow_r": P(14),
                        "wrist_r": P(16),
                        "hip_l": P(23),
                        "knee_l": P(25),
                        "ankle_l": P(27),
                        "hip_r": P(24),
                        "knee_r": P(26),
                        "ankle_r": P(28),
                    }
        except Exception:
            skeleton = None
    if skeleton is None:
        h, w = rgba.shape[:2]
        skeleton = heuristic_skeleton(w, h, side=side)
    parts, skeleton = split_parts(rgba, skeleton)
    return {"parts": parts, "skeleton": skeleton, "size": (rgba.shape[1], rgba.shape[0])}


def load_view(view, use_pose=False):
    """Build a rig directly from its PNG without reading serialized Python objects."""
    with Image.open(ASSET_DIR / f"{view}.png") as src:
        return prepare(src.convert("RGBA"), side=view, use_pose=use_pose)
