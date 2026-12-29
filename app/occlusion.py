"""OCCLUSION_V1: true depth-ordered occlusion with per-object alpha silhouettes.

Model: painter's algorithm (Y-sort by foot/ground-anchor y). Movable actors and
static occluders (trees, carriers with poles, carts, figures) are drawn in one
back-to-front order. An occluder whose ground anchor is NEARER (larger y) than
an actor's feet is re-pasted over the actor with its actual alpha silhouette,
so carriers' poles and tree branches occlude correctly while gaps stay open.

Silhouettes are extracted from the scene painting by color distance: painting
figures/branches are dark ink on light silk, so per-box distance from the
surrounding silk color yields a clean mask (no GrabCut needed, works at 20px).
"""

import cv2
import numpy as np


def extract_alpha(box_img):
    """Extract the figure/branch silhouette from one painting crop (RGB).

    Returns uint8 alpha (0..255). Distance from the estimated silk background
    color (median of the crop's outer ring) with adaptive threshold, then
    despeckle and keep the largest connected component(s).
    """
    h, w = box_img.shape[:2]
    if h < 4 or w < 4:
        return np.full((h, w), 255, np.uint8)
    ring = np.concatenate(
        [
            box_img[0, :, :].reshape(-1, 3),
            box_img[-1, :, :].reshape(-1, 3),
            box_img[:, 0, :].reshape(-1, 3),
            box_img[:, -1, :].reshape(-1, 3),
        ]
    ).astype(np.float32)
    bg = np.median(ring, axis=0)
    dist = np.linalg.norm(box_img.astype(np.float32) - bg, axis=2)
    # Otsu auto-threshold on the bimodal distance map (silk ground vs figure);
    # falls back to a fixed floor when the box is nearly uniform.
    dist8 = np.clip(dist, 0, 255).astype(np.uint8)
    thr, mask8 = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (mask8 > 0).mean() < 0.02 or thr < 20:
        thr = 26.0
        mask8 = (dist > thr).astype(np.uint8) * 255
    mask = mask8
    mask = cv2.medianBlur(mask, 3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = np.zeros_like(mask)
    if n > 1:
        # keep components with at least ~6% of the box area or the 2 largest
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.argsort(areas)[-3:]
        for idx in keep:
            if stats[idx, cv2.CC_STAT_AREA] >= max(6, h * w * 0.04):
                out[labels == idx] = 255
    # slight feather for natural edges
    out = cv2.GaussianBlur(out, (3, 3), 0.6)
    return out


class Occluder:
    __slots__ = ("rgba", "origin", "foot_y", "key")

    def __init__(self, rgba, origin, foot_y, key):
        self.rgba = rgba  # RGBA uint8 crop (RGB from painting, A silhouette)
        self.origin = origin  # (x0, y0) scene coords of the crop
        self.foot_y = float(foot_y)
        self.key = key


class OcclusionField:
    def __init__(self, occluders):
        self.occluders = occluders

    @classmethod
    def build(cls, scene_img, boxes, min_h=10):
        """Precompute silhouettes for all detection boxes (cached offline)."""
        img = np.asarray(scene_img.convert("RGB"))
        H, W = img.shape[:2]
        occs = []
        for i, b in enumerate(boxes):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if x1 - x0 < 4 or y1 - y0 < min_h:
                continue
            crop = img[y0:y1, x0:x1]
            alpha = extract_alpha(crop)
            if (alpha > 40).mean() < 0.04:
                continue  # empty box: nothing to occlude with
            rgba = np.dstack([crop, alpha])
            occs.append(Occluder(rgba, (x0, y0), y1, i))
        return cls(occs)

    def near(self, x0, x1, y0, y1):
        """Occluders whose crop intersects the given scene rect."""
        out = []
        for o in self.occluders:
            ox, oy = o.origin
            oh, ow = o.rgba.shape[:2]
            if ox + ow < x0 or ox > x1 or oy + oh < y0 or oy > y1:
                continue
            out.append(o)
        return out

    def save(self, path):
        metadata = np.asarray(
            [(*o.origin, o.foot_y, o.key) for o in self.occluders], dtype=np.float64
        )
        pixels = {f"layer_{i}": o.rgba for i, o in enumerate(self.occluders)}
        np.savez_compressed(path, metadata=metadata, **pixels)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(
                [
                    Occluder(data[f"layer_{i}"], (int(x), int(y)), float(y0), int(key))
                    for i, (x, y, y0, key) in enumerate(data["metadata"])
                ]
            )


def paste_occluder(arr, occ):
    """Alpha-over one occluder onto the RGBA canvas arr (scene resolution)."""
    H, W = arr.shape[:2]
    ox, oy = occ.origin
    rgba = occ.rgba
    h, w = rgba.shape[:2]
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(W, ox + w), min(H, oy + h)
    if x1 <= x0 or y1 <= y0:
        return
    sx, sy = x0 - ox, y0 - oy
    sub = rgba[sy : sy + (y1 - y0), sx : sx + (x1 - x0)]
    a = sub[..., 3:4].astype(np.float32) / 255.0
    roi = arr[y0:y1, x0:x1, :3].astype(np.float32) / 255.0
    rgb = sub[..., :3].astype(np.float32) / 255.0
    arr[y0:y1, x0:x1, :3] = np.clip((rgb * a + roi * (1 - a)) * 255.0, 0, 255).astype(np.uint8)
