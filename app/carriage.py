"""画卷里的骑手和篷车。坐标为原画像素，向左行进。"""

import math

import cv2
import numpy as np
from PIL import Image

from occlusion import Occluder
from pedestrians import SCENE

# 马、车和骑手各自的局部坐标。身躯保留原画，腿从肩髋关节重新绘制。
DRAFT = (925, 575, 1042, 638)
RIDER = (320, 620, 385, 684)
BODY = [
    (20, 32),
    (24, 24),
    (30, 26),
    (39, 27),
    (47, 29),
    (52, 32),
    (52, 38),
    (49, 44),
    (43, 44),
    (39, 41),
    (31, 43),
    (23, 42),
    (20, 38),
]
HEAD = [
    (5, 34),
    (5, 31),
    (10, 24),
    (11, 18),
    (14, 21),
    (21, 22),
    (29, 27),
    (26, 36),
    (20, 31),
    (14, 29),
    (10, 33),
    (7, 35),
]
CAB = [
    (56, 24),
    (62, 15),
    (70, 9),
    (76, 7),
    (106, 5),
    (115, 12),
    (109, 16),
    (109, 41),
    (96, 45),
    (61, 46),
    (60, 23),
]
# 骑者原图朝右，整组镜像后使用同一套朝左的步态。
SADDLE = [
    (17, 38),
    (21, 32),
    (28, 29),
    (25, 24),
    (25, 17),
    (27, 14),
    (25, 12),
    (29, 10),
    (32, 11),
    (33, 16),
    (38, 23),
    (40, 30),
    (44, 30),
    (43, 41),
    (39, 45),
    (32, 46),
    (24, 44),
    (18, 46),
]
PONY_HEAD = [
    (38, 30),
    (52, 27),
    (54, 24),
    (54, 27),
    (57, 26),
    (54, 31),
    (55, 38),
    (53, 40),
    (49, 37),
    (45, 38),
    (41, 42),
]
S = 3
STRIDE = 22.0
STANCE = 0.63
# 同侧后蹄先于前蹄，另一侧相差半周期。
LEGS = ((True, True, 0.5), (False, True, 0.75), (True, False, 0.0), (False, False, 0.25))


def cut(rgb, points):
    h, w = rgb.shape[:2]
    a = np.zeros((h * S, w * S), np.uint8)
    cv2.fillPoly(a, [np.int32(points) * S], 255)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    return np.dstack(((rgb.astype(np.uint16) * a[..., None] // 255).astype(np.uint8), a))


def over(dst, src):
    dst[:] = src + ((dst.astype(np.uint16) * (255 - src[..., 3:4]) + 127) // 255).astype(np.uint8)


def paste(dst, part, dx, dy, angle=0.0, pivot=(0, 0)):
    mat = cv2.getRotationMatrix2D(pivot, angle, S)
    mat[:, 2] += np.array([dx, dy]) * S + np.array(pivot) * (S - 1)
    over(dst, cv2.warpAffine(part, mat, (dst.shape[1], dst.shape[0])))


def line(dst, points, color, width):
    cv2.polylines(
        dst,
        [np.rint(np.array(points) * S).astype(np.int32)],
        False,
        (*color, 255),
        max(1, round(width * S)),
        cv2.LINE_AA,
    )


def hoof(phase):
    """支撑期反向抵消身体平移。摆动期抬蹄向前，落地前恢复支撑速度。"""
    t = phase % 1.0
    if t <= STANCE:
        return STRIDE * (t - STANCE * 0.5), 0.0
    u = (t - STANCE) / (1 - STANCE)
    return STRIDE * (t - STANCE * 0.5 - u * u * (3 - 2 * u)), 4.4 * math.sin(math.pi * u) ** 2


def leg_joints(root, ground, phase, hind):
    """肩/髋、腕/跗关节、球节、蹄。沿蹄轨迹求关节位置，前后关节反向弯曲。"""
    x, y = root
    stride, lift = hoof(phase)
    toe = (x + stride - 1.0, ground - lift)
    x += 0.19 * stride
    root = (x, y)
    ankle = (toe[0] + 1.4, toe[1] - 2.6)
    # 后腿先向前收膝，再向后折至飞节。
    if hind:
        stifle = (x - 2.2 + 0.19 * stride, y + 5.0)
        x, y = stifle

    # 肩胛顺着步伐前后滑动。承重时腕部接近伸直，收蹄时才弯曲。
    dx, dy = ankle[0] - x, ankle[1] - y
    d = max(0.1, math.hypot(dx, dy))
    bend = (2.25 + 0.52 * lift) if hind else -(0.45 + 0.84 * lift)
    joint = (x + dx * 0.5 + bend * dy / d, y + dy * 0.5 - bend * dx / d)
    return ([root, stifle] if hind else [root]) + [joint, ankle, toe]


def draw_leg(dst, joints, far):
    ink = (109, 90, 65) if far else (80, 65, 46)
    hair = (161, 135, 94) if far else (132, 109, 77)
    for k, (a, b) in enumerate(zip(joints, joints[1:])):
        width = (3.7, 2.7, 1.8, 1.45)[5 - len(joints) + k]
        line(dst, [a, b], ink, width)
        line(dst, [a, b], hair, width - 0.9)
    x, y = joints[-1]
    line(dst, [(x + 0.6, y - 0.9), (x - 1, y - 0.65)], ink, 1.5)


def wheel(dst, center, radius, distance):
    x, y = center
    ink = (112, 84, 55)
    hub = (163, 121, 77)
    for i in range(10):
        t = i * math.pi / 5 - distance / radius
        line(dst, [(x, y), (x + 0.77 * radius * math.cos(t), y + radius * math.sin(t))], ink, 0.67)
    cv2.ellipse(
        dst,
        (round(x * S), round(y * S)),
        (round(radius * 0.77 * S), round(radius * S)),
        0,
        0,
        360,
        (*ink, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(dst, (round(x * S), round(y * S)), 5, (*ink, 255), -1, cv2.LINE_AA)
    cv2.circle(dst, (round(x * S), round(y * S)), 3, (*hub, 255), -1, cv2.LINE_AA)


class Horse:
    def __init__(self, image, cart, style=None, start=None, phase=0):
        self.style = style
        self.phase_offset = phase
        self.cart = cart
        rgb = np.asarray(image.crop(DRAFT if cart else RIDER))
        if cart:
            self.body, self.head, self.cab = [cut(rgb, p) for p in (BODY, HEAD, CAB)]
            if style == "freight":
                load = np.asarray(image.crop((240, 610, 310, 670)))
                self.cab = cut(
                    load,
                    [
                        (23, 44),
                        (26, 32),
                        (30, 28),
                        (34, 27),
                        (35, 22),
                        (40, 18),
                        (46, 21),
                        (47, 26),
                        (54, 28),
                        (59, 32),
                        (56, 46),
                        (24, 46),
                    ],
                )
                # 木板车的底梁和捆扎绳
                line_color = (88, 65, 44, 255)
                cv2.line(self.cab, (16, 46), (61, 46), line_color, 2)
                cv2.line(self.cab, (31, 29), (34, 46), line_color)
                cv2.line(self.cab, (52, 29), (51, 46), line_color)
            elif style == "pavilion":
                self.cab = cut(
                    np.asarray(image.crop((800, 570, 870, 626))),
                    [
                        (9, 19),
                        (15, 12),
                        (21, 9),
                        (60, 8),
                        (66, 11),
                        (65, 40),
                        (51, 46),
                        (15, 46),
                        (15, 19),
                    ],
                )
            if style:
                # 同一匹挽马的棕、青两种毛色，沿用原有轮廓与马具。
                tint = [1.19, 1.01, 0.86] if style == "freight" else [1.18, 1.24, 1.31]
                for part in (self.body, self.head):
                    part[..., :3] = np.minimum(part[..., :3] * tint, part[..., 3:4])
        elif style == "guard":
            guard = np.asarray(image.crop((550, 598, 616, 666)))
            self.body = cut(
                guard,
                [
                    (21, 32),
                    (33, 28),
                    (36, 19),
                    (32, 17),
                    (33, 10),
                    (40, 11),
                    (42, 17),
                    (49, 19),
                    (53, 16),
                    (54, 19),
                    (47, 23),
                    (45, 31),
                    (54, 40),
                    (53, 47),
                    (45, 49),
                    (42, 46),
                    (30, 45),
                    (23, 42),
                ],
            )
            cv2.line(self.body, (52, 18), (58, 5), (106, 84, 53, 255), 1)
            self.head = cut(
                guard,
                [(14, 31), (21, 21), (20, 19), (24, 21), (34, 27), (31, 35), (23, 31), (16, 35)],
            )
        else:
            self.body, self.head = [cut(rgb, p)[:, ::-1].copy() for p in (SADDLE, PONY_HEAD)]
        self.distance = 0.0
        self.start = start if start is not None else (705.0 if cart else 354.0)
        self.x = self.start
        self.speed = 10.5
        self.yield_shift = 0.0
        self.street_y = None
        # 每半像素采一帧。一步态周期车轮转半圈，十根辐条首尾对齐。
        self.frames = tuple(self._pose(i * 0.5) for i in range(int(2 * STRIDE)))

    @staticmethod
    def lane(x):
        # 街心穿过两排人物之间，避开轿子、摊位和停放的车辆。
        return float(
            np.interp(
                x,
                [0, 139, 215, 278, 485, 560, 700, 810, 940, 1170, 1400],
                [618, 618, 569, 554, 553, 587, 596, 598, 588, 589, 608],
            )
        )

    def update(self, dt, player):
        dt = min(0.2, max(0.0, dt))
        dx = self.x - player[0]
        dy = self.lane(self.x) - player[1]
        # 接近玩家时在街内错开一条身位，等车尾通过再回到原线。
        if self.street_y is not None:
            # 车尾也要让过弯道上的玩家。车马始终从街心的前景侧通过。
            rear = 76 if self.cart else 20
            gap = max(0.0, dx - 20, -dx - rear)
            x = round(self.x)
            band = self.street_y[max(0, x - 20) : max(0, x + rear + 1)]
            target = max(0.0, band.max() + 11 - self.lane(self.x)) if band.size else 0.0
            target *= min(1.0, max(0.0, (135 - gap) / 95))
        elif -100 < dx < 58 and abs(dy) < 11:
            target = 14 if self.yield_shift > 0 or (not self.yield_shift and dy >= 0) else -14
        else:
            target = 0
        limit = dt * (12 if self.street_y is not None else 4)
        self.yield_shift += max(-limit, min(limit, target - self.yield_shift))
        self.distance += dt * self.speed
        # 两端均在画外或城墙背后，马车不在街上原地翻转。
        self.x = (self.start + 140 - self.distance) % 1660 - 140

    def frame(self):
        ground = self.lane(self.x) + self.yield_shift
        tick = round(2 * self.distance)
        layer = self.frames[(tick + 2 * self.phase_offset) % len(self.frames)]
        x0 = math.floor(round(self.x + self.distance) - tick * 0.5) - 39
        return (
            ground,
            "cart" if self.cart else "horse",
            (self.x, ground),
            43,
            layer,
            x0,
            round(ground) - 64,
            layer.size,
            0.0,
        )

    def _pose(self, distance):
        phase = distance / STRIDE
        bob = 0.7 * math.cos(4 * math.pi * phase)
        nod = 4 * math.sin(4 * math.pi * phase + 0.8)
        bx, gy = 39 + (-distance) % 1, 64
        ox = bx - (35 if self.cart else 34)
        oy = gy - (58 if self.cart else 60) + bob
        w = 127 if self.cart else 78
        out = np.zeros((69 * S, w * S, 4), np.uint8)
        if self.cart:
            shift = {"freight": 41, "pavilion": 42}.get(self.style, 0)
            paste(out, self.cab, ox + shift, gy - 54)
            wheel(out, (ox + 65, gy - 7), STRIDE / math.pi, distance)
            wheel(out, (ox + 97, gy - 7), STRIDE / math.pi, distance)
            line(out, [(ox + 67, gy - 20), (ox + 30, oy + 36)], (91, 68, 47), 1.6)
        tail = bx + (14 if self.cart else 9), gy - 25 + bob
        wave = 2.6 * math.sin(2 * math.pi * phase)
        line(
            out,
            [tail, (bx + 16, gy - 20 + bob), (bx + 20 + wave, gy - 12), (bx + 21 + wave, gy - 9)],
            (101, 80, 56),
            1.65,
        )
        for hind, far, offset in LEGS:
            root = (bx + (10 if hind else -10), gy - 19 + bob)
            joints = leg_joints(root, gy - (2.1 if far else 0.0), phase - offset, hind)
            draw_leg(out, joints, far)
            if far and not hind:
                paste(out, self.body, ox, oy)
                paste(out, self.head, ox, oy, nod, (24, 30))
        if self.cart:
            line(
                out,
                [(ox + 68, gy - 17), (ox + 30, oy + 38), (ox + 24, oy + 37)],
                (98, 72, 46),
                1.45,
            )
            line(
                out, [(ox + 25, oy + 26), (ox + 23, oy + 34), (ox + 25, oy + 40)], (74, 56, 40), 1.0
            )
        rgba = cv2.resize(out, (w, 69), interpolation=cv2.INTER_AREA)
        return Image.fromarray(rgba, "RGBa").convert("RGBA")


# 原位置还包含蹄、挽具、鞭梢等细线，擦除区域与动画分层分开标注。
ERASE = (
    (
        DRAFT,
        (
            HEAD,
            BODY,
            CAB,
            [
                (22, 36),
                (54, 31),
                (65, 30),
                (68, 46),
                (106, 43),
                (100, 51),
                (94, 51),
                (92, 46),
                (64, 50),
                (60, 49),
                (59, 38),
                (54, 40),
                (58, 47),
                (57, 59),
                (53, 59),
                (52, 53),
                (52, 43),
                (48, 48),
                (42, 58),
                (40, 58),
                (42, 52),
                (46, 47),
                (39, 41),
                (24, 42),
                (29, 48),
                (34, 49),
                (33, 52),
                (27, 50),
                (23, 45),
                (17, 51),
                (17, 48),
                (22, 42),
            ],
            [(107, 31), (115, 31), (115, 38), (108, 38)],
        ),
    ),
    (
        RIDER,
        (
            SADDLE,
            PONY_HEAD,
            [
                (25, 29),
                (17, 32),
                (12, 40),
                (15, 57),
                (19, 57),
                (16, 49),
                (22, 45),
                (30, 54),
                (34, 55),
                (39, 49),
                (38, 44),
                (45, 54),
                (49, 55),
                (41, 39),
                (25, 40),
            ],
        ),
    ),
)


class Traffic:
    def __init__(self, meta, image):
        self.horses = []
        self.ids = set()
        self.clearance = {}
        if meta.get("scene_sha256") != SCENE:
            return
        for cart, ids in ((True, (4, 105)), (False, (14, 87))):
            if not set(ids).intersection(meta["annotations"]["removed"]):
                self.ids.update(ids)
                self.horses.append(Horse(image, cart))
                # 用画中其他车厢和货物做流动车队，原地停靠的车仍作前景遮挡。
                if cart:
                    self.horses.append(Horse(image, True, "freight", 128.0, 7))
                    self.horses.append(Horse(image, True, "pavilion", 1115.0, 13))
                else:
                    self.horses.append(Horse(image, False, "guard", 895.0, 18))

    def clean(self, background):
        if not self.horses:
            return background
        arr = np.array(background)
        mask = np.zeros(arr.shape[:2], np.uint8)
        for horse in self.horses:
            (x, y, r, b), paths = ERASE[0 if horse.cart else 1]
            roi = mask[y:b, x:r]
            for path in paths:
                cv2.fillPoly(roi, [np.int32(path)], 255)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        # 车马在空白街面上，取同幅画的绢纹补回空地。
        texture = arr[535:611, 510:548].astype(np.float32)
        texture -= cv2.GaussianBlur(texture, (7, 7), 1.3)
        restored = cv2.inpaint(arr, mask, 4, cv2.INPAINT_TELEA)
        yy, xx = np.where(mask)
        base = cv2.GaussianBlur(restored, (13, 13), 4)[yy, xx].astype(np.float32)
        grain = texture[yy % 76, xx % 38].clip(-6, 6)
        arr[yy, xx] = np.clip(base + grain, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def foreground(self, field, background):
        if not self.horses:
            return
        # 停在路边的前车篷顶是实心的，浅色部分也应挡住后方车马。
        roof = np.array(background.crop((805, 570, 869, 623)).convert("RGBA"))
        a = np.zeros(roof.shape[:2], np.uint8)
        cv2.fillPoly(
            a,
            [
                np.int32(
                    [
                        (4, 19),
                        (10, 12),
                        (17, 9),
                        (56, 8),
                        (62, 11),
                        (61, 40),
                        (46, 46),
                        (10, 46),
                        (10, 19),
                    ]
                )
            ],
            255,
        )
        roof[..., 3] = a
        field.occluders.append(Occluder(roof, (805, 570), 621, 0))
        # 城墙斜边遮住街道尽头，出场时依次露出马头、马身和车厢。
        wall = background.crop((1130, 445, 1590, 710)).convert("RGBA")
        rgba = np.array(wall)
        mask = np.zeros(rgba.shape[:2], np.uint8)
        cv2.fillPoly(
            mask,
            [np.int32([(0, 261), (150, 182), (310, 103), (460, 25), (460, 265), (0, 265)])],
            255,
        )
        rgba[..., 3] = mask
        field.occluders.append(Occluder(rgba, (1130, 445), 710, -1))

    def update(self, dt, player, pedestrians=()):
        for horse in self.horses:
            horse.update(dt, player)
        # 行人每帧从原路线算起，车身通过前保持让行方向，避免突然换边。
        for n in pedestrians:
            if n.local and not n.rig.figure.route:
                continue
            offset, side = self.clearance.get(n.name, (0.0, 0))
            x, y = n.walker.pos
            target = 0.0
            for horse in self.horses:
                rear = 77 if horse.cart else 20
                gap = max(horse.x - 30 - x, x - horse.x - rear)
                if gap >= 49:
                    continue
                ground = horse.lane(horse.x) + horse.yield_shift
                if not side:
                    # 车身会沿街道弯道移动，按两者交会时的道路深度选择让行侧。
                    passing_ground = horse.lane(x - (26 if horse.cart else 0))
                    side = -1 if y < passing_ground else 1
                t = max(0.0, gap / 49)
                target = (
                    side * min(38.0, max(0.0, 12 - side * (y - ground))) * (1 - t * t * (3 - 2 * t))
                )
                break
            else:
                side = 0
            limit = min(0.2, max(0.0, dt)) * 6.0
            offset += max(-limit, min(limit, target - offset))
            self.clearance[n.name] = offset, side
            n.pos = n.walker.pos.copy()
            n.pos[1] += offset

    def actors(self, left, right):
        return [h.frame() for h in self.horses if left - 90 < h.x < right + 40]
