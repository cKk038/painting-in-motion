"""DEFORM_V1: MLS (Moving Least Squares) image deformation for smooth skeletal
animation -- replaces cutout parts (which tore clothing at joints).

Reference: Schaefer et al. 2006. cv2.remap gathers, so we solve the MLS affine
map with the TARGET joint positions as controls and the SOURCE positions as
their values, yielding the target->source sampling map directly.
"""

import cv2
import numpy as np


def mls_precompute(points, out_w, out_h, alpha=1.0, head_y=None):
    """Cache output pixel grid + source joints. head_y: pixels above this
    row are bound rigidly to head_top+neck only (face/hair never stretch)."""
    yy, xx = np.mgrid[0:out_h, 0:out_w]
    v = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
    head_mask = (v[:, 1] < head_y) if head_y is not None else None
    return {
        "p": np.asarray(points, dtype=np.float32),
        "v": v,
        "shape": (out_h, out_w),
        "N": len(points),
        "alpha": alpha,
        "head_mask": head_mask,
    }


def mls_deform_image(pre, q, src_img):
    """Deform src_img so the joints move to q (N,2)."""
    H, W = pre["shape"]
    p = pre["p"].astype(np.float64)
    q = np.asarray(q, dtype=np.float64)
    v = pre["v"].astype(np.float64)
    d2 = ((v[:, None, :] - q[None, :, :]) ** 2).sum(axis=2)
    w = 1.0 / np.maximum(d2, 1e-6) ** pre["alpha"]
    hm = pre.get("head_mask")
    if hm is not None:
        # only head_top (0) and neck (1) drive the head region
        allow = np.zeros(w.shape[1], bool)
        allow[0] = True
        allow[1] = True
        w[hm] = w[hm] * allow[None, :]
    wsum = w.sum(axis=1, keepdims=True)
    q_star = (w[..., None] * q[None, :, :]).sum(axis=1) / wsum
    p_star = (w[..., None] * p[None, :, :]).sum(axis=1) / wsum
    qhat = q[None, :, :] - q_star[:, None, :]
    phat = p[None, :, :] - p_star[:, None, :]
    a00 = (w * qhat[..., 0] ** 2).sum(axis=1)
    a01 = (w * qhat[..., 0] * qhat[..., 1]).sum(axis=1)
    a11 = (w * qhat[..., 1] ** 2).sum(axis=1)
    det = a00 * a11 - a01 * a01 + 1e-12
    inv00, inv01, inv11 = a11 / det, -a01 / det, a00 / det
    vres = v - q_star
    m0 = vres[:, 0] * inv00 + vres[:, 1] * inv01
    m1 = vres[:, 0] * inv01 + vres[:, 1] * inv11
    s = (m0[:, None] * qhat[..., 0] + m1[:, None] * qhat[..., 1]) * w
    gx = p_star[:, 0] + (s * phat[..., 0]).sum(axis=1)
    gy = p_star[:, 1] + (s * phat[..., 1]).sum(axis=1)
    map_x = gx.reshape(H, W).astype(np.float32)
    map_y = gy.reshape(H, W).astype(np.float32)
    return cv2.remap(
        src_img,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


# ------------------------------------------------------------------ gait
JOINT_KEYS = [
    "head_top",
    "neck",
    "pelvis",
    "shoulder_l",
    "shoulder_r",
    "elbow_l",
    "elbow_r",
    "wrist_l",
    "wrist_r",
    "hip_l",
    "hip_r",
    "knee_l",
    "knee_r",
    "ankle_l",
    "ankle_r",
]


def skeleton_to_points(skeleton):
    return np.array([skeleton[k] for k in JOINT_KEYS], dtype=np.float64)


def gait_joints(base, phase, walking, t=0.0):
    """Return target joint positions (15,2) for a walking cycle or idle breath.

    base: skeleton dict (image pixels). Walking is a side-view stroll facing
    LEFT (mirror the rendered image for right travel). Legs swing in opposite
    phase with lift on the swing leg; arms counter-swing; torso bobs.
    """
    import math

    pts = skeleton_to_points(base).copy()
    h = abs(base["ankle_l"][1] - base["head_top"][1]) + 1.0
    bob = (
        (math.sin(2 * phase) * h * 0.008)
        if walking
        else (math.sin(2 * math.pi * t / 3.6) * h * 0.004)
    )
    # whole upper body follows pelvis bob + slight forward lean
    for k in ("head_top", "neck", "shoulder_l", "shoulder_r"):
        i = JOINT_KEYS.index(k)
        pts[i] += np.array([0.0, bob])
    for side, sign in (("l", 1.0), ("r", -1.0)):
        ph = phase if side == "l" else phase + math.pi
        s = math.sin(ph)
        hip = np.array(base[f"hip_{side}"], dtype=np.float64)
        hip[1] += bob
        knee = np.array(base[f"knee_{side}"], dtype=np.float64)
        ankle = np.array(base[f"ankle_{side}"], dtype=np.float64)
        leg_len = np.linalg.norm(ankle - hip)
        stride = leg_len * 0.38
        lift = leg_len * 0.20
        if walking:
            # ankle: forward/back swing + lift during swing phase
            ax = hip[0] + stride * s
            ay = ankle[1] - lift * max(0.0, math.sin(ph)) + bob
            # knee: midpoint pulled forward, flexes more when leg swings
            bend = (0.5 + 0.5 * max(0.0, math.sin(ph))) * leg_len * 0.12
            kx = (hip[0] + ax) / 2 + bend * 0.35
            ky = (hip[1] + ay) / 2 - bend * 0.15 + bob
        else:
            ax, ay = ankle[0], ankle[1] + bob
            kx, ky = knee[0], knee[1] + bob
        pts[JOINT_KEYS.index(f"hip_{side}")] = hip
        pts[JOINT_KEYS.index(f"knee_{side}")] = (kx, ky)
        pts[JOINT_KEYS.index(f"ankle_{side}")] = (ax, ay)
        # arms counter-swing
        sho = np.array(base[f"shoulder_{side}"], dtype=np.float64)
        sho[1] += bob
        elb = np.array(base[f"elbow_{side}"], dtype=np.float64)
        wri = np.array(base[f"wrist_{side}"], dtype=np.float64)
        arm = np.linalg.norm(wri - sho)
        sw = arm * 0.30 * (-s) if walking else 0.0
        pts[JOINT_KEYS.index(f"shoulder_{side}")] = sho
        pts[JOINT_KEYS.index(f"elbow_{side}")] = (elb[0] + sw * 0.5, elb[1] + bob)
        pts[JOINT_KEYS.index(f"wrist_{side}")] = (wri[0] + sw, wri[1] + bob + abs(sw) * 0.1)
    return pts
