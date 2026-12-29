"""真人入画。只在入场时绑定透明贴图，实时传递肩、肘、腕骨向量。"""

import math

import cv2
import numpy as np
from PIL import Image

CHAINS = ((11, 13, 15), (12, 14, 16))
GUIDE = "请正对镜头，全身入镜，双脚分开，双臂自然向外张开，保持一秒"


def geometry(points, width, height):
    return points[:, :3] * (width, height, width)


def reach(vectors, target):
    """两段骨长固定，取更靠近观测肘部的逆运动学解。"""
    a, b = np.linalg.norm(vectors, axis=1)
    d = np.linalg.norm(target)
    if d < 0.15 * (a + b):
        return vectors
    axis = target / d
    d = np.clip(d, abs(a - b) + 0.01, a + b - 0.01)
    along = (a * a - b * b + d * d) / (2 * d)
    normal = np.array([-axis[1], axis[0]])
    sign = 1 if vectors[0] @ normal >= 0 else -1
    elbow = along * axis + sign * math.sqrt(max(0.0, a * a - along * along)) * normal
    return np.array([elbow, d * axis - elbow])


def ready(p):
    # 身体正面，手腕与躯干分离，双脚着地。避免把交叉手臂烘进衣服。
    span = p[11, 0] - p[12, 0]
    torso = p[23:25, 1].mean() - p[11:13, 1].mean()
    if torso < 32 or span < 0.42 * torso or abs(p[11, 2] - p[12, 2]) > 0.95 * torso:
        return False
    if (
        p[27:29, 1].min() - p[23:25, 1].mean() < 1.05 * torso
        or abs(p[27, 1] - p[28, 1]) > 0.24 * torso
    ):
        return False
    if p[27, 0] - p[28, 0] < 0.19 * torso:
        return False
    for sign, (a, b, c) in zip((1, -1), CHAINS):
        if (p[c, 0] - p[a, 0]) * sign < 0.19 * torso or (p[b, 0] - p[a, 0]) * sign < 0.035 * torso:
            return False
        if p[c, 1] < p[b, 1] or p[b, 1] < p[a, 1] + 0.13 * torso:
            return False
    return True


def extract(rgb, mask, p):
    """仅保留躯干所在连通域。返回 RGBA 及同一坐标系下的关节，供后续风格模型使用。"""
    if mask is None or not np.isfinite(mask).all():
        raise ValueError("未取得人体分割，请重新站定")
    h, w = rgb.shape[:2]
    alpha = cv2.resize(mask, (w, h))
    _, labels = cv2.connectedComponents((alpha > 0.42).astype(np.uint8))
    x, y = p[[11, 12, 23, 24], :2].mean(axis=0).astype(int)
    key = labels[y, x]
    if not key:
        raise ValueError(GUIDE)
    region = (labels == key).astype(np.uint8)
    x, y, bw, bh = cv2.boundingRect(region)
    if min(x, y, w - x - bw, h - y - bh) < 2 or bh < h * 0.36:
        raise ValueError("请完整露出头顶、手和鞋，靠近镜头一些或调整距离")
    if bh > 4.9 * (p[23:25, 1].mean() - p[11:13, 1].mean()):
        raise ValueError(GUIDE)
    expanded = cv2.dilate(region, np.ones((5, 5), np.uint8))
    for i in (0, 11, 12, 13, 14, 15, 16, 23, 24, 27, 28):
        if not expanded[int(p[i, 1]), int(p[i, 0])]:
            raise ValueError("手脚轮廓不完整，请站定并稍微张开双臂")
    alpha = cv2.GaussianBlur(np.clip((alpha - 0.18) / 0.68, 0, 1) * expanded, (3, 3), 0.65)
    rgba = np.dstack((rgb, (alpha * 255).astype(np.uint8)))[y : y + bh, x : x + bw].copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return rgba, p - (x, y, 0)


def patch(rgba, mask, root):
    x, y, w, h = cv2.boundingRect((mask & (rgba[:, :, 3] > 0)).astype(np.uint8))
    if min(w, h) < 2:
        raise ValueError(GUIDE)
    sub = rgba[y : y + h, x : x + w].copy()
    sub[~mask[y : y + h, x : x + w]] = 0
    return sub, np.array((x, y)) - root


def paste(canvas, part, pivot, angle=0.0):
    """预乘透明度，旋转只在局部包围盒中进行。"""
    src, offset = part
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    h, w = src.shape[:2]
    origin = pivot + rot @ offset
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) @ rot.T + origin
    x, y = np.maximum(0, np.floor(corners.min(0)).astype(int) - 1)
    r, b = np.minimum(canvas.shape[1::-1], np.ceil(corners.max(0)).astype(int) + 1)
    if x >= r or y >= b:
        return
    layer = cv2.warpAffine(src, np.column_stack((rot, origin - (x, y))), (r - x, b - y))
    dst = canvas[y:b, x:r]
    dst[:] = layer + ((dst.astype(np.uint16) * (255 - layer[:, :, 3:]) + 127) // 255).astype(
        np.uint8
    )


class Cutout:
    def __init__(self, rgba, joints):
        # 固定身高独立于举手后的包围盒，画中脚点也不会随手腕移动。
        self.height = h = 192
        k = h / len(rgba)
        img = Image.fromarray(rgba).convert("RGBa")
        rgba = np.array(img.resize((round(img.width * k), h), Image.Resampling.LANCZOS))
        p = joints[:, :2] * k
        self.root = np.array((p[27:29, 0].mean(), h))
        self.rest = np.array([np.diff(p[list(chain)], axis=0) for chain in CHAINS])
        self.shoulders = p[11:13] - self.root
        self.torso = p[23:25, 1].mean() - p[11:13, 1].mean()
        self.arms, self.legs = [], []
        yy, xx = np.indices(rgba.shape[:2])
        core = np.ones_like(xx, bool)
        for sign, (a, b, c) in zip((1, -1), CHAINS):
            shoulder, elbow, wrist = p[[a, b, c]]
            # 在腋下沿上臂内缘分离袖子，肘关节和肩部留少量重叠。
            rows = np.arange(h)
            edge = np.interp(
                rows,
                [shoulder[1], elbow[1], wrist[1]],
                [
                    shoulder[0] - sign * h * 0.013,
                    elbow[0] - sign * h * 0.037,
                    wrist[0] - sign * h * 0.047,
                ],
            )
            # 手臂和腰部之间已有空隙时，切线落在空隙里，避免带走裤腿或留下半只手。
            for row in range(int(shoulder[1]), min(h, int(wrist[1] + 0.105 * h))):
                x = round(edge[row])
                gaps = np.flatnonzero(rgba[row, :, 3] < 95)
                if len(gaps):
                    nearest = gaps[np.argmin(abs(gaps - x))]
                    if abs(nearest - x) < 0.035 * h:
                        edge[row] = nearest
            outside = sign * (xx - edge[:, None])
            outside = np.where(
                yy > wrist[1], np.minimum(outside, sign * (xx - wrist[0]) + 0.034 * h), outside
            )
            cap = (xx - shoulder[0]) ** 2 + (yy - shoulder[1]) ** 2
            arm = (outside >= 0) & (yy > shoulder[1] - 0.04 * h) & (yy < wrist[1] + 0.105 * h)
            _, labels = cv2.connectedComponents((arm & (rgba[:, :, 3] > 20)).astype(np.uint8))
            ex, ey = np.rint(elbow).astype(int)
            if not (0 <= ex < labels.shape[1] and 0 <= ey < h):
                raise ValueError(GUIDE)
            key = labels[ey, ex]
            if not key:
                raise ValueError(GUIDE)
            arm &= labels == key
            core &= ~arm | (cap < (0.039 * h) ** 2)
            along = (xx - elbow[0]) * (wrist[0] - shoulder[0]) + (yy - elbow[1]) * (
                wrist[1] - shoulder[1]
            )
            joint = 0.019 * h * np.linalg.norm(wrist - shoulder)
            self.arms.append(
                (
                    patch(rgba, arm & (along < joint), shoulder),
                    patch(rgba, arm & (along > -joint), elbow),
                )
            )
        hip = p[23:25].mean(0)
        split = np.interp(
            yy,
            [hip[1], p[25:27, 1].mean(), p[27:29, 1].mean()],
            [hip[0], p[25:27, 0].mean(), p[27:29, 0].mean()],
        )
        for i in (23, 24):
            leg = core & (yy >= hip[1] + 0.04 * h) & ((xx >= split) if i == 23 else (xx < split))
            self.legs.append((patch(rgba, leg, p[i]), p[i] - self.root))
        self.body = patch(rgba, core & (yy < hip[1] + 0.082 * h), self.root)

    def render(self, arms, depth, phase, walking, direction):
        h = self.height
        anchor = np.array((round(h * 0.78), round(h * 1.44)))
        canvas = np.zeros((anchor[1] + 12, anchor[0] * 2, 4), np.uint8)
        swing = math.sin(phase) if walking else 0.0
        root = anchor + (0, -1.4 * swing * swing)

        def draw_arm(i):
            joint = root + self.shoulders[i]
            for part, v, u in zip(self.arms[i], self.rest[i], arms[i]):
                angle = math.atan2(u[1], u[0]) - math.atan2(v[1], v[0])
                paste(canvas, part, joint, angle)
                joint = joint + u

        order = sorted((0, 1), key=lambda i: -depth[i])
        for i in order:
            if depth[i] > 0.08:
                draw_arm(i)
        for i, (part, hip) in enumerate(self.legs):
            angle = swing * direction * (0.17 if i else -0.17)
            paste(canvas, part, root + hip + (0, -max(0, angle) * 25), angle)
        paste(canvas, self.body, root)
        for i in order:
            if depth[i] <= 0.08:
                draw_arm(i)
        x, y, w, bh = cv2.boundingRect(canvas[:, :, 3])
        image = Image.fromarray(canvas[y : y + bh, x : x + w], "RGBa").convert("RGBA")
        return dict(image=image, anchor=tuple(anchor - (x, y)), nominal=h)


class Entry:
    """推理线程持有。发布给渲染线程的贴图和关节快照不会被下一帧原地修改。"""

    def __init__(self, transform=None):
        # 风格化接入口：同尺寸 uint8 RGBA -> RGBA，关节和 alpha 使用采集时的坐标。
        self.transform = transform
        self.rig = self.start = self.reference = self.last = self.seen = None
        self.good = np.zeros(2)
        self.depth = np.zeros(2)
        self.note = GUIDE
        self.side_on = False
        self.step_ready = False
        self.last_side = -math.inf

    def update(self, rgb, mask, points, now):
        h, w = rgb.shape[:2]
        valid = (
            points is not None
            and points.shape == (33, 4)
            and np.isfinite(points).all()
            and any(min(points[i, 3], points[i + 12, 3]) > 0.28 for i in (11, 12))
        )
        if not valid:
            self.start = None
            self.step_ready = False
            self.last_side = -math.inf
            if self.seen is not None and now - self.seen > 3:
                self.__init__(self.transform)
            if not self.rig:
                return None
        else:
            self.seen = now
        p = geometry(points, w, h) if valid else None
        if valid:
            # 正面挥手不应被当成侧身踏步。单侧遮挡时沿用原单腿步态判断。
            height = max(1.0, np.linalg.norm(p[23:25, :2].mean(0) - p[11:13, :2].mean(0)))
            ratio = abs(p[11, 0] - p[12, 0]) / height
            self.side_on = min(points[11:13, 3]) < 0.28 or ratio < (0.47 if self.side_on else 0.39)
        else:
            self.side_on = False
        if self.rig is None:
            ids = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
            if (
                np.min(points[ids, 3]) < 0.45
                or not np.all((points[ids, :2] > 0.01) & (points[ids, :2] < 0.99))
                or not ready(p)
            ):
                self.start = None
                self.note = GUIDE
                return None
            if (
                self.start is None
                or np.linalg.norm(p[ids, :2] - self.reference, axis=1).max() > 0.035 * h
            ):
                self.start, self.reference = now, p[ids, :2]
            self.note = "正在采集，请保持姿势…"
            if now - self.start < 0.65:
                return None
            try:
                rgba, joints = extract(rgb, mask, p)
                if self.transform is not None:
                    styled = self.transform(rgba.copy())
                    if styled.shape != rgba.shape or styled.dtype != np.uint8:
                        raise ValueError("风格化输出需保持原始 RGBA 尺寸")
                    rgba[:, :, :3] = styled[:, :, :3]
                self.rig = Cutout(rgba, joints)
                self.rig.photo = rgba
            except ValueError as exc:
                self.note = str(exc)
                self.start = None
                return None
            self.note = ""
            self.arms = self.rig.rest.copy()
            self.front_ratio = ratio
        if valid:
            # 用本人入场肩宽校准斜侧身。肩部短暂晃动时保留腿部历史，
            # 不延长移动指令，步频、脚尖朝向、停步仍完全由 Gait 判断。
            threshold = min(0.52, max(0.39, 0.84 * self.front_ratio))
            if self.side_on or ratio < threshold:
                self.last_side = now
            self.step_ready = now - self.last_side <= 0.28
        dt = 0.1 if self.last is None else max(0.0, min(0.2, now - self.last))
        self.last = now
        for i, chain in enumerate(CHAINS):
            a, b, c = chain
            target = None
            if (
                valid
                and min(points[list(chain), 3]) > 0.45
                and np.all((points[list(chain), :2] >= 0) & (points[list(chain), :2] <= 1))
            ):
                delta = np.diff(p[list(chain), :2], axis=0)
                lengths = np.linalg.norm(delta, axis=1, keepdims=True)
                if lengths.min() > 3:
                    target = (
                        delta / lengths * np.linalg.norm(self.rig.rest[i], axis=1, keepdims=True)
                    )
                    self.good[i] = now
                    z = (p[[b, c], 2].mean() - p[11:13, 2].mean()) / max(
                        1.0, abs(p[23:25, 1].mean() - p[11:13, 1].mean())
                    )
                    self.depth[i] += (z - self.depth[i]) * (1 - math.exp(-dt / 0.14))
                    # 手向镜头伸出时，纯角度映射会把手腕甩远。用观测到的腕点约束。
                    if not self.side_on and self.depth[i] < -0.45:
                        wrist = delta.sum(0) * self.rig.torso / height
                        weight = min(0.9, -self.depth[i] - 0.45)
                        wrist = (1 - weight) * target.sum(0) + weight * wrist
                        target = reach(target, wrist)
            if target is None:
                if now - self.good[i] <= 0.35:
                    continue
                target = self.rig.rest[i]
                self.depth[i] = 0.0
            # 沿短弧平滑，不改变上臂和前臂的骨长。
            for j, (u, v) in enumerate(zip(self.arms[i], target)):
                diff = math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
                angle = math.atan2(u[1], u[0]) + diff * (1 - math.exp(-dt / 0.062))
                self.arms[i, j] = math.hypot(*u) * np.array([math.cos(angle), math.sin(angle)])
        return self.rig, self.arms.copy(), self.depth.copy()
