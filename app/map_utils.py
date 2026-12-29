"""Pure CPU scene processing. Thresholds are heuristics, not calibrated confidence."""

import cv2
import numpy as np


def starts(length, tile=768, overlap=192):
    if length <= 0 or tile <= 0 or not 0 <= overlap < tile:
        raise ValueError("Invalid tiling dimensions")
    if length <= tile:
        return [0]
    return sorted(set(list(range(0, length - tile + 1, tile - overlap)) + [length - tile]))


def nms(records, threshold=0.5):
    ordered = sorted(records, key=lambda r: -r["score"])
    kept = []
    for r in ordered:
        a = np.asarray(r["box"], dtype=float)
        duplicate = False
        for q in kept:
            if r["kind"] != q["kind"]:
                continue
            b = np.asarray(q["box"], dtype=float)
            wh = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
            inter = float(wh.prod())
            union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)
            if union > 0 and inter / union > threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(r)
    return kept


def build_maps(road_score, negative_score, detections, road_threshold=0.55, margin=0.08):
    if road_score.shape != negative_score.shape:
        raise ValueError("Score maps must have the same shape")
    if not np.isfinite(road_score).all() or not np.isfinite(negative_score).all():
        raise ValueError("Non-finite semantic scores")
    road = ((road_score >= road_threshold) & (road_score - negative_score >= margin)).astype(
        np.uint8
    )
    # Only remove isolated predictions; never close holes over water/obstacles.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    keep = np.zeros(n, dtype=np.uint8)
    for i in range(1, n):
        keep[i] = stats[i, cv2.CC_STAT_AREA] >= 150
    road = keep[labels]
    obstacle = np.zeros_like(road)
    h, w = road.shape
    for item in detections:
        x0, y0, x1, y1 = item["box"]
        x0, y0 = max(0, int(np.floor(x0)) - 2), max(0, int(np.floor(y0)) - 2)
        x1, y1 = min(w, int(np.ceil(x1)) + 2), min(h, int(np.ceil(y1)) + 2)
        if x1 > x0 and y1 > y0:
            obstacle[y0:y1, x0:x1] = 1
    candidates = []
    for item in detections:
        if item["kind"] != "person" or item.get("edge", False):
            continue
        x0, y0, x1, y1 = item["box"]
        bh, bw = y1 - y0, x1 - x0
        if item["score"] < 0.30 or bh < 10 or bh > h * 0.30 or not 1.5 < bh / max(bw, 1) < 6:
            continue
        # A weak geometric filter for likely standing figures, not a pose classifier.
        candidates.append([float((x0 + x1) / 2), float(y1), float(bh)])
    free = road & (1 - obstacle)
    area_fraction = float(road.mean())
    problems = []
    if area_fraction < 0.005:
        problems.append("NO_RELIABLE_ROAD")
    if area_fraction > 0.75:
        problems.append("ROAD_MASK_IMPLAUSIBLY_LARGE")
    if len(candidates) < 3:
        problems.append("INSUFFICIENT_PERSON_SCALE_SAMPLES")
    if not free.any():
        problems.append("NO_FREE_SPACE")
    return road, obstacle, free, candidates, problems


def scale_at(x, y, samples, max_distance=600):
    if len(samples) < 3:
        return None
    a = np.asarray(samples, dtype=float)
    distances = np.hypot(a[:, 0] - x, a[:, 1] - y)
    selected = np.argsort(distances)[:5]
    selected = selected[distances[selected] <= max_distance]
    if len(selected) < 3:
        return None
    values = a[selected, 2]
    median = np.median(values)
    good = values[(values >= median * 0.6) & (values <= median * 1.6)]
    return float(np.median(good)) if len(good) >= 3 else None


def body_clear(obstacle, x, y, height):
    h, w = obstacle.shape
    radius = max(2, int(np.ceil(height * 0.28)))
    x0, x1 = int(x) - radius, int(x) + radius + 1
    y0, y1 = int(y) - int(np.ceil(height)), int(y) + 1
    return x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h and not obstacle[y0:y1, x0:x1].any()


def find_spawn(free, obstacle, samples):
    # Search rather than moving a user to an unvalidated arbitrary point.
    distance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.where(distance[::6, ::6] > 3)
    ys, xs = ys * 6, xs * 6
    indices = np.argsort(-distance[ys, xs])
    for i in indices[:3000]:
        x, y = int(xs[i]), int(ys[i])
        height = scale_at(x, y, samples)
        if height is not None and body_clear(obstacle, x, y, height):
            return [x, y, height]
    return None
