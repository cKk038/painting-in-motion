"""原画坐标下的行人轮廓、负空间及下肢骨架。坐标单位为原图像素。"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCENE = "2a500c6566f27b54c2fa4e27fb1cb8295ba32a8b2d97a2d1daa8ecd98a951e18"


@dataclass(frozen=True)
class Figure:
    box: tuple
    ids: tuple  # 同一人物及其随身物品的所有检测编号
    face: int
    hip: tuple
    knee_y: float
    ankles: tuple
    outlines: tuple
    gaps: tuple = ()
    route: tuple = None  # None 使用道路寻路，空元组表示原地动作

    def sprite(self, bg):
        crop = bg.crop(self.box).convert("RGBA")
        mask = Image.new("L", (crop.width * 8, crop.height * 8))
        draw = ImageDraw.Draw(mask)
        for paths, value in ((self.outlines, 255), (self.gaps, 0)):
            for path in paths:
                draw.polygon([round(float(v) * 8) for v in path.split()], fill=value)
        crop.putalpha(mask.resize(crop.size, Image.Resampling.BOX))
        return crop


FIGURES = (
    # 捧盘人
    Figure(
        (122, 542, 145, 582),
        (67,),
        -1,
        (12, 26),
        31,
        (8, 17),
        (
            "10 3 15 3 16 5 15 7 18 9 20 14 20 19 18 22 19 27 18 28 19.5 35 18 38 16 38 15 36 13 29 12 28 12 36 9 38 6 38 6 36 8 35 7 28 7 24 5 22 3 22 2 19 4 17 6 12 9.5 9 8 7 8 5",
        ),
    ),
    # 挑担人，手、扁担、吊绳与桶作为同一负重上身移动
    Figure(
        (469, 501, 510, 539),
        (75, 203, 246),
        -1,
        (21, 25),
        30,
        (16, 25),
        (
            "15 4 20 3 20 7 24 9 28 13 32 14 31 16 27 16 28 21 27 26 28 32 26 35 24 35 24 32 22 27 21 27 19 34 18 35 14 35 13 34 16 32 16 23 18 18 17 14 12 12 9 9 11 6 14 6",
            "1 9 12 7 30 6 38 7 38 8 29 7.5 13 9 1 10",
            "4 9 5 9 5 12 10 16 10 27 9 29 3 29 2 27 2 17 4 13",
            "33 7 34 7 36 12 39 16 38 28 37 29 32 29 31 27 31 17 35 13",
        ),
        ("3 17 5 14 8.5 17", "32 17 35.5 14 38 17"),
    ),
    # 举手人
    Figure(
        (716, 539, 742, 582),
        (42,),
        -1,
        (15, 29),
        33,
        (12, 20),
        (
            "11 3 16 3 17 5 17 9 20 10 22 14 24 21 23 29 22 30 23 36 20 40 18 40 18 37 16 31 15 31 14 38 10 40 9 39 11 36 10 30 11 24 13 19 7 20 4 19 2 16 3 13 7 14 10 12 9 10 11 8",
            "3 14 3 7 4 7 4 14",
        ),
    ),
    # 背包行人
    Figure(
        (960, 514, 985, 558),
        (40, 220),
        -1,
        (14, 29),
        35,
        (9, 19),
        (
            "8 4 12 3 13 6 17 6 20 10 21 18 23 23 21 30 22 37 19 41 17 41 17 39 19 37 16 31 14 30 12 39 10 41 6 41 6 40 9 38 8 31 5 31 7 28 8 22 5 18 5 14 3 13 3 10 6 7",
            "1 20 19 2 20 3 2 21",
        ),
    ),
)


def selected(meta, count=None):
    if meta.get("scene_sha256") != SCENE:
        return ()
    removed = set(meta["annotations"]["removed"])
    from street_cast import crowd

    figures = FIGURES + tuple(crowd()) if count is None or count > len(FIGURES) else FIGURES
    return tuple(f for f in figures if not removed.intersection(f.ids))[:count]


class LegRig:
    """分腿蒙皮。以髋、膝、踝为控制点，支撑脚相对路面静止，摆动脚屈膝。"""

    def __init__(self, sprite, figure):
        self.figure = figure
        self.pad = 6
        self.width = sprite.width + 2 * self.pad
        self.height = sprite.height + 2 * self.pad
        self.y, self.x = np.indices((self.height, self.width), dtype=np.float32) - self.pad
        self.foot = sprite.getbbox()[3]
        self.nominal = self.foot - sprite.getbbox()[1]
        rgba = np.asarray(sprite.convert("RGBa"))
        y, x = np.indices(rgba.shape[:2])
        hip, hem = figure.hip
        self.rgba = rgba
        self.weight = np.clip((self.foot - self.y) / (0.72 * self.nominal), 0, 1)
        legs = (y >= hem) & (abs(x - hip) <= max(max(abs(a - hip) for a in figure.ankles) + 4, 8))
        self.parts = []
        for mask in (~legs, legs & (x < hip), legs & (x >= hip)):
            self.parts.append(np.where(mask[..., None], rgba, 0).astype(np.uint8))

        # 稳定行走的循环只拆算一次，起停仍使用实时幅度。保留预乘透明度，
        # 便于在两帧之间做亚像素贴地平移，避免黑边。
        self.cycle = ()
        if figure.route != ():
            self.cycle = tuple(self._pose(math.tau * i / 32, 1.0, (0.0, 0.0)) for i in range(32))

    def idle(self, phase):
        # 以脚为支点转移重心，头肩轻微俯仰。
        dx = 1.2 * math.sin(phase) + 0.3 * math.sin(2.3 * phase)
        dy = 0.7 * math.cos(1.7 * phase)
        arr = cv2.remap(
            self.rgba, self.x - self.weight * dx, self.y - self.weight * dy, cv2.INTER_LINEAR
        )
        return Image.fromarray(arr, "RGBa").convert("RGBA")

    def frame(self, phase, amount, offset=(0.0, 0.0)):
        if amount >= 0.98 and self.cycle:
            rgba = self.cycle[round(phase * len(self.cycle) / math.tau) % len(self.cycle)]
            if offset != (0.0, 0.0):
                transform = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
                rgba = cv2.warpAffine(rgba, transform, (self.width, self.height))
        else:
            rgba = self._pose(phase, amount, offset)
        return Image.fromarray(rgba, "RGBa").convert("RGBA")

    def _pose(self, phase, amount, offset):
        f = self.figure
        hip, hem = f.hip
        x, y = self.x - offset[0], self.y - offset[1]
        # 在双脚交替承重时身体略低。整件上衣和负重只做刚性平移。
        bob = -0.021 * self.nominal * amount * math.sin(phase) ** 2
        sway = 0.32 * amount * math.sin(phase)
        out = np.zeros((self.height, self.width, 4), np.uint8)
        for side, ankle, part in zip((0, 1), f.ankles, self.parts[1:]):
            t = (phase / math.pi + side) % 2
            swing = max(0.0, t - 1)
            lift = math.sin(math.pi * swing) ** 2
            travel = 0.5 - t if t < 1 else -0.5 + swing * swing * (3 - 2 * swing)
            dx = amount * (
                hip - ankle + (-1 if not side else 1) * 0.65 + f.face * 0.18 * self.nominal * travel
            )
            dy = -amount * lift * self.nominal * 0.054
            # 逆映射分为大腿、小腿两段，膝盖向前屈曲，鞋底保持平直。
            knee = f.knee_y
            sole = self.foot - 2
            sy = np.interp(
                y,
                [-10, hem + bob, knee + (bob + dy) * 0.5, sole + dy, self.height],
                [-10 - bob, hem, knee, sole, self.height - dy],
            ).astype(np.float32)
            bend = 0.48 * dx + f.face * lift * amount * 1.45
            shift = np.interp(sy, [hem, knee, sole], [sway, bend, dx]).astype(np.float32)
            layer = cv2.remap(part, x - shift, sy, cv2.INTER_LINEAR)
            out = layer + ((out.astype(np.uint16) * (255 - layer[..., 3:4]) + 127) // 255).astype(
                np.uint8
            )
        torso = cv2.remap(self.parts[0], x - sway, y - bob, cv2.INTER_LINEAR)
        # 两部分在衣摆处共用一条边，合并其亚像素覆盖率。
        return cv2.add(out, torso)


# 检测框会截断挑杆、树根，浅色衣裤也常被误判成绢底。分开标注不同落脚深度。
# (替换的检测编号, 左上角, 接地点 y, 各段轮廓)
STREET = (
    (
        (183, 249),
        (249, 397),
        514,
        (
            "23 58 28 61 30 67 35 63 39 60 37 74 38 80 35 89 38 99 38 108 42 115 37 112 35 104 35 111 39 117 35 116 33 108 31 117 30 111 27 117 29 108 27 102 28 95 26 86 29 79 29 69",
        ),
    ),
    (
        (82, 235, 259),
        (549, 532),
        581,
        (
            "3 27 24 16 62 3 71 1 70 3 30 16 4 29",
            "25 14 29 13 31 15 31 18 35 19 38 25 38 34 37 37 39 47 37 50 35 48 33 43 29 37 26 46 20 47 21 45 23 44 23 38 26 32 25 24 21 22 20 26 18 25 18 19 21 17 25 17",
        ),
    ),
    (
        (116, 143),
        (549, 532),
        584,
        (
            "42 19 46 17 49 20 48 22 53 25 55 31 54 35 60 39 59 41 54 39 53 50 48 51 47 44 46 52 41 53 43 50 43 40 45 34 44 30 41 31 38 26 41 23",
        ),
    ),
    (
        (73, 223),
        (1020, 536),
        578,
        (
            "6 18 20 13 41 13 41 14 20 14 6 19",
            "8 18 9 18 13 33 15 36 13 38 5 38 3 35",
            "34 14 35 14 41 21 38 25 37 31 32 31 32 25 36 23",
            "23 11 26 10 29 13 32 15 31 21 26 23 29 29 29 38 31 40 25 40 23 32 20 41 16 41 16 30 17 24 14 20 15 16 21 14",
        ),
    ),
    (
        (12,),
        (931, 510),
        548,
        (
            "11 3 14 2 17 4 16 7 19 9 22 17 25 19 20 20 21 36 18 38 15 36 9 36 6 37 7 35 9 34 9 23 11 16 9 13 3 12 1 8 6 9 10 7",
        ),
    ),
    (
        (65,),
        (104, 538),
        578,
        (
            "9 5 13 4 16 6 15 10 19 13 20 17 17 20 17 33 18 39 14 38 13 36 9 40 4 40 7 38 8 33 6 22 3 17 6 12 9 10",
        ),
    ),
    (
        (43,),
        (740, 536),
        578,
        (
            "11 6 14 5 17 7 16 11 21 16 20 26 21 31 19 34 20 42 17 42 16 37 13 36 11 41 8 41 10 36 9 30 11 21 6 20 3 16 5 12 9 14 12 11",
        ),
    ),
    (
        (51,),
        (864, 530),
        569,
        ("16 5 20 3 23 5 24 9 27 11 28 21 25 29 26 38 12 39 14 24 13 13 17 9",),
    ),
    (
        (48,),
        (864, 530),
        573,
        ("30 9 34 8 37 11 37 14 44 17 43 20 38 23 39 42 26 43 28 33 27 22 30 16",),
    ),
)


def refine_street(field, background, meta, moving=()):
    from occlusion import Occluder

    if meta.get("scene_sha256") != SCENE:
        return
    replaced = {i for ids, *_ in STREET for i in ids}
    field.occluders = [o for o in field.occluders if o.key not in replaced]
    removed = set(meta["annotations"]["removed"])
    for ids, (x, y), depth, paths in STREET:
        if ids[0] in removed or ids[0] in moving:
            continue
        coords = [list(map(float, path.split())) for path in paths]
        w = math.ceil(max(max(p[::2]) for p in coords)) + 1
        h = math.ceil(max(max(p[1::2]) for p in coords)) + 1
        rgba = background.crop((x, y, x + w, y + h)).convert("RGBA")
        mask = Image.new("L", (w * 8, h * 8))
        draw = ImageDraw.Draw(mask)
        for p in coords:
            draw.polygon([round(v * 8) for v in p], fill=255)
        rgba.putalpha(mask.resize((w, h), Image.Resampling.BOX))
        field.occluders.append(Occluder(np.asarray(rgba), (x, y), depth, ids[0]))
