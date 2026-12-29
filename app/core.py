"""Navigation and gait logic; numpy + Pillow only. Coordinates are scene pixels."""

import math
from collections import deque

import numpy as np
from PIL import Image, ImageDraw


def erode_rect(mask, rx, ry):
    p = np.pad(mask.astype(np.int32), ((ry, ry), (rx, rx)))
    a = np.pad(p, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    kh, kw = 2 * ry + 1, 2 * rx + 1
    return (a[kh:, kw:] - a[:-kh, kw:] - a[kh:, :-kw] + a[:-kh, :-kw]) == kh * kw


class Scene:
    def __init__(self, metadata, moving_ids=()):
        self.meta = metadata
        self.w, self.h = metadata["scene_size"]
        a = metadata["annotations"]
        self.spawn = np.asarray(a["spawn"], dtype=float)
        self.samples = np.asarray(a["scale_samples"], dtype=float)
        if not len(self.samples) or not np.isfinite(self.samples).all():
            raise ValueError("Invalid reference heights")
        # Conservative footprint uses the largest manual reference height.
        self.height = float(np.median(self.samples[:, 2]))
        maximum = float(self.samples[:, 2].max())
        if self.height < 12:
            raise ValueError("Reference height too small: re-mark a whole standing adult")
        image = Image.new("L", (self.w, self.h))
        d = ImageDraw.Draw(image)
        for poly in a["roads"]:
            d.polygon([tuple(p) for p in poly], fill=1)
        for poly in a["exclusions"]:
            d.polygon([tuple(p) for p in poly], fill=0)
        self.road = np.asarray(image).copy().astype(bool)
        image = Image.new("L", (self.w, self.h))
        d = ImageDraw.Draw(image)
        removed = set(a["removed"]).union(moving_ids)
        self.boxes = [b for i, b in enumerate(metadata["boxes"]) if i not in removed]
        for x0, y0, x1, y1 in self.boxes:
            # Ground occupancy estimated at the bottom of the detection box.
            depth = max(3, min(6, (y1 - y0) * 0.10))
            d.rectangle((x0, y1 - depth, x1, min(self.h - 1, y1 + 2)), fill=1)
        self.foot_obstacle = np.asarray(image).astype(bool)
        self.rx = max(3, math.ceil(maximum * 0.16))
        self.ry = max(2, math.ceil(maximum * 0.05))
        self.valid = erode_rect(self.road & ~self.foot_obstacle, self.rx, self.ry)
        self.valid[: math.ceil(maximum)] = False
        self.grid = self.valid[::2, ::2].copy()
        self.start = (round(self.spawn[1] / 2), round(self.spawn[0] / 2))
        if not self.grid[self.start] or not self.clear(self.spawn, np.array(self.start[::-1]) * 2):
            raise ValueError("Spawn has no usable ground footprint; choose a nearby clear point")
        self.reachable = self.flood(self.start)[0]
        ys, xs = np.where(self.reachable)
        self.span = [int(xs.min() * 2), int(xs.max() * 2)]

    def height_at(self, p):
        if len(self.samples) == 1:
            return self.height
        ds = np.linalg.norm(self.samples[:, :2] - p, axis=1)
        idx = np.argsort(ds)[:3]
        weights = 1 / np.maximum(ds[idx], 20) ** 2
        return float(np.dot(weights, self.samples[idx, 2]) / weights.sum())

    def clear(self, a, b):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        delta = b - a
        times = [0.0, 1.0]
        for axis in (0, 1):
            if abs(delta[axis]) < 1e-10:
                continue
            low, high = sorted((a[axis], b[axis]))
            boundaries = np.arange(math.ceil(low - 0.5), math.floor(high - 0.5) + 1) + 0.5
            times.extend(((boundaries - a[axis]) / delta[axis]).tolist())
        times = np.unique(np.clip(times, 0, 1))
        times = np.concatenate((times, (times[:-1] + times[1:]) / 2))
        coords = a + times[:, None] * delta
        # Supercover: include both sides at pixel boundaries, including corners.
        pts = np.concatenate(
            [
                np.floor(coords + [dx, dy] + 0.5).astype(int)
                for dx in (-1e-7, 1e-7)
                for dy in (-1e-7, 1e-7)
            ]
        )
        if (pts < 0).any() or (pts[:, 0] >= self.w).any() or (pts[:, 1] >= self.h).any():
            return False
        return bool(self.valid[pts[:, 1], pts[:, 0]].all())

    def flood(self, start, goal=None):
        gh, gw = self.grid.shape
        seen = np.zeros_like(self.grid)
        parent = {}
        q = deque([start])
        seen[start] = True
        while q:
            y, x = q.popleft()
            if goal is not None and (y, x) == goal:
                break
            for ny, nx in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if 0 <= ny < gh and 0 <= nx < gw and self.grid[ny, nx] and not seen[ny, nx]:
                    # Check the pixel between adjacent grid centers as well.
                    if not self.valid[y + ny, x + nx]:
                        continue
                    seen[ny, nx] = True
                    parent[(ny, nx)] = (y, x)
                    q.append((ny, nx))
        return seen, parent

    def route(self, pos, direction):
        sy, sx = round(pos[1] / 2), round(pos[0] / 2)
        candidates = []
        for y in range(max(0, sy - 2), min(self.grid.shape[0], sy + 3)):
            for x in range(max(0, sx - 2), min(self.grid.shape[1], sx + 3)):
                if self.reachable[y, x] and self.clear(pos, [x * 2, y * 2]):
                    candidates.append(((x * 2 - pos[0]) ** 2 + (y * 2 - pos[1]) ** 2, (y, x)))
        if not candidates:
            return []
        start = min(candidates)[1]
        ys, xs = np.where(self.reachable)
        extreme = xs.max() if direction > 0 else xs.min()
        ids = np.where(xs == extreme)[0]
        i = ids[np.argmin(np.abs(ys[ids] * 2 - self.spawn[1]))]
        goal = (int(ys[i]), int(xs[i]))
        _, parent = self.flood(start, goal)
        if goal != start and goal not in parent:
            return []
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        points = [np.asarray(pos, dtype=float)] + [
            np.array([x * 2, y * 2], float) for y, x in reversed(path)
        ]
        # Line-of-sight smoothing, with every pixel checked against footprint map.
        result = []
        i = 0
        while i < len(points) - 1:
            j = min(len(points) - 1, i + 60)
            while j > i + 1 and not self.clear(points[i], points[j]):
                j -= 1
            result.append(points[j])
            i = j
        return result

    def main_street(self):
        """单次计算左右共用的街心线。无法横贯的其他画卷仍用普通寻路。"""
        left, right = self.span
        x0, y0 = np.rint(self.spawn).astype(int)
        if not left <= x0 <= right or not self.clear(self.spawn, (x0, y0)):
            return []
        ys = np.where(self.road[:, left : right + 1].any(axis=1))[0]
        rows = np.arange(ys.min(), ys.max() + 1)
        road = self.road[rows, left : right + 1]
        mid = (rows[road.argmax(axis=0)] + rows[::-1][road[::-1].argmax(axis=0)]) / 2
        mid = np.convolve(np.pad(mid, 26, mode="edge"), np.ones(53) / 53, "valid")
        points = [self.spawn.copy()]
        for step, end in ((-1, left), (1, right)):
            cost = np.where(rows == y0, 0.0, np.inf)
            parents = []
            for x in range(x0 + step, end + step, step):
                # 斜走时四个相邻像素均可落脚，避免切过建筑转角。
                free = self.valid[rows, x] & self.valid[rows, x - step]
                prev = np.where(free, cost, np.inf)
                choices = np.stack((prev, np.roll(prev, 1) + 20, np.roll(prev, -1) + 20))
                choices[1, 0] = choices[2, -1] = np.inf
                parents.append(np.array([0, -1, 1], np.int8)[choices.argmin(axis=0)])
                cost = np.where(free, choices.min(axis=0) + (rows - mid[x - left]) ** 2, np.inf)
            j = int(cost.argmin())
            if not np.isfinite(cost[j]):
                return []
            branch = []
            for x, parent in zip(range(end, x0, -step), reversed(parents)):
                branch.append(np.array([x, rows[j]], float))
                j += int(parent[j])
            points = branch + points if step < 0 else points + branch[::-1]

        # 在约两个像素的误差内拉直阶梯，并重新检查整段脚印。
        def simplify(i, j):
            a, b = points[i], points[j]
            if j <= i + 1:
                return [a] if self.clear(a, b) else []
            err = np.abs(
                data[i : j + 1, 1] - np.interp(data[i : j + 1, 0], [a[0], b[0]], [a[1], b[1]])
            )
            if err.max() <= 2 and self.clear(a, b):
                return [a]
            k = i + int(err.argmax()) if err.max() > 2 else (i + j) // 2
            first, second = simplify(i, k), simplify(k, j)
            return first + second if first and second else []

        data = np.asarray(points)
        i = x0 - left
        a, b = simplify(0, i), simplify(i, len(points) - 1)
        return a + b + [points[-1]] if a and b else []


class Walker:
    def __init__(self, scene, street=()):
        self.street = street
        self.scene = scene
        self.reset()
        self.speed_factor = 1.0

    def reset(self):
        self.pos = self.scene.spawn.copy()
        self.speed = 0.0
        self.direction = 0
        self.path = []
        self.blocked = False
        self.rate = 0.0
        self.hold_t = 0.0

    def update(self, direction, dt, rate=0.0):
        # rate: real stepping frequency (cycles/s, 0 = unknown). Map a natural
        # marching range (~0.7-2.2 Hz) onto 0.45-1.35 speed multiplier so faster
        # stepping walks faster, standing still always stops.
        dt = min(0.1, max(0, dt))
        if rate > 0.0:
            self.rate += (rate - self.rate) * (1 - math.exp(-dt / 0.8))
        elif direction == 0:
            self.rate *= math.exp(-dt / 0.8)
        boost = 1.0
        if self.rate > 0.0:
            boost = 0.45 + 0.9 * min(1.0, max(0.0, (self.rate - 0.7) / 1.5))
        requested = direction
        if direction and direction != self.direction and self.speed > 0.5:
            direction = 0  # Brake along the previous path before reversing.
        if direction and direction != self.direction:
            self.path = [
                p for p in self.street[::direction] if (p[0] - self.pos[0]) * direction > 1e-6
            ]
            if not self.street or (self.path and not self.scene.clear(self.pos, self.path[0])):
                self.path = self.scene.route(self.pos, direction)
            self.direction = direction
        target = (
            self.scene.height_at(self.pos) * 1.25 * boost * self.speed_factor
            if direction and self.path
            else 0.0
        )
        # Reversal brakes first; path remains in validated free ground.
        self.speed += (target - self.speed) * (1 - math.exp(-dt / (0.22 if target else 0.12)))
        if not direction and self.speed < 0.15:
            self.speed = 0
        distance = self.speed * dt
        while distance > 0 and self.path:
            delta = self.path[0] - self.pos
            length = float(np.linalg.norm(delta))
            if length < 0.01:
                self.path.pop(0)
                continue
            amount = min(distance, length)
            nxt = self.pos + delta / length * amount
            if not self.scene.clear(self.pos, nxt):
                self.path = []
                self.speed = 0
                break
            self.pos = nxt
            distance -= amount
            if amount >= length - 1e-6:
                self.path.pop(0)
        self.blocked = bool(requested and not self.path)
        return self.pos


class Gait:
    """Alternating legs + persistent side-facing evidence. No hip translation trigger."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = None
        self.filtered = 0.0
        self.sign = 0
        self.events = deque()
        self.turn = None
        self.turn_time = 0.0
        self.direction = 0
        self.message = "请全身入镜并原地踏步"

    def update(self, landmarks, t, aspect=16 / 9):
        if self.t is not None and t <= self.t:
            return 0
        if self.t is not None and t - self.t > 0.6:
            self.reset()
        dt = 0.05 if self.t is None else t - self.t
        self.t = t
        if (
            landmarks is None
            or min(landmarks[i][3] for i in (11, 12, 23, 24, 25, 26, 27, 28)) < 0.4
        ):
            self.events.clear()
            self.sign = 0
            self.direction = 0
            self.turn = None
            self.message = "请让肩、髋、膝和双脚完整入镜"
            return 0
        p = np.asarray(landmarks)
        torso = max(0.08, abs(p[[23, 24], 1].mean() - p[[11, 12], 1].mean()))
        signal = (0.65 * (p[27, 1] - p[28, 1]) + 0.35 * (p[25, 1] - p[26, 1])) / torso
        self.filtered += (signal - self.filtered) * (1 - math.exp(-min(dt, 0.2) / 0.07))
        sign = 1 if self.filtered > 0.085 else -1 if self.filtered < -0.085 else 0
        if sign and sign != self.sign:
            if self.sign and (not self.events or t - self.events[-1] > 0.12):
                self.events.append(t)
            self.sign = sign
        while self.events and t - self.events[0] > 1.6:
            self.events.popleft()
        feet = []
        for heel, toe in ((29, 31), (30, 32)):
            if min(p[heel, 3], p[toe, 3]) > 0.4:
                feet.append((p[toe, 0] - p[heel, 0]) * aspect / torso)
        foot = float(np.mean(feet)) if feet else 0
        candidate = 1 if foot > 0.08 else -1 if foot < -0.08 else 0
        if len(feet) == 2 and feet[0] * feet[1] < 0:
            candidate = 0
        if candidate != self.turn:
            self.turn = candidate
            self.turn_time = t
        if candidate and t - self.turn_time >= 0.20:
            self.direction = candidate
        elif not candidate:
            self.direction = 0
        walking = len(self.events) >= 2 and t - self.events[-1] < 0.50
        self.message = (
            ("向右行走" if self.direction > 0 else "向左行走")
            if walking and self.direction
            else ("请身体侧向左/右，双脚同向" if not self.direction else "已识别朝向，请交替踏步")
        )
        return self.direction if walking else 0
