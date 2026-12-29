"""画中行人的选取、行走、让路与绘制。"""

import math

import cv2
import numpy as np
from PIL import Image

from core import Walker
from layered import build_layers, render_frame
from occlusion import extract_alpha
from pedestrians import SCENE, LegRig, selected
from prepare_persona import prepare
from visuals import draw_shadow, paste_sprite


def clean_background(bg_rgb, npcs, meta_boxes):
    """Inpaint each NPC's original figure out of the painting so the spot
    reads as empty ground once the NPC walks away (physical intuition)."""
    arr = np.asarray(bg_rgb.convert("RGB")).copy()
    mask = np.zeros(arr.shape[:2], np.uint8)
    road = np.zeros_like(mask)
    for npc in npcs:
        x0, y0, x1, y1 = npc.source_box
        alpha = np.asarray(npc.sprite)[..., 3]
        roi = mask[y0:y1, x0:x1]
        np.maximum(roi, alpha, out=roi)
        if npc.local and npc.rig.figure.route:
            patch = road[y0:y1, x0:x1]
            np.maximum(patch, alpha, out=patch)
    if mask.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate((mask > 12).astype(np.uint8), kernel)
        # 街面留白用原画空路面的绢纹补足，避免深色衣缘被扩散成人形污迹。
        if road.any():
            ground = arr[544:606, 512:548].astype(np.float32)
            grain = np.clip(ground - cv2.GaussianBlur(ground, (7, 7), 1.6), -6, 6)
            road = cv2.dilate((road > 8).astype(np.uint8), kernel, iterations=2)
            mask |= road
        arr = cv2.inpaint(arr, mask, 4, cv2.INPAINT_TELEA)
        if road.any():
            y, x = np.where(road)
            base = cv2.GaussianBlur(arr, (11, 11), 3)[y, x].astype(np.float32)
            paper = grain[y % grain.shape[0], x % grain.shape[1]]
            # 窄杖与手臂之间的暗色残墨不能扩散到空路面。
            for n in npcs:
                if n.ids[0] == 112 and n.local:
                    left, t, r, b = n.source_box
                    roi = (x >= left) & (x < r) & (y >= t) & (y < b)
                    base[roi] = np.median(arr[t:b, r + 2 : r + 10], axis=1)[y[roi] - t]
            arr[y, x] = np.clip(base + paper, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


class NPC:
    def __init__(self, sprite, pos, nominal_h, name=""):
        self.sprite = sprite  # RGBA PIL image, native scene pixels
        self.nominal = float(nominal_h)
        self.walker = None  # attached Walker (scene injected by manager)
        self.local = False
        self.rig = None
        self.amount = 0.0
        self.name = name
        self.pos = np.asarray(pos, dtype=float)
        self.direction = 1
        self.reverse_in = 6.0 + float(np.random.default_rng(abs(hash(name)) % 2**31).uniform(0, 8))
        self.yield_t = 0.0
        self.walk_phase = 0.0
        self.step_aside = 0.0
        self.pass_side = 0

    def attach(self, scene):
        """Bind an existing Walker positioned at this NPC's feet."""
        w = Walker(scene)
        w.pos = self.pos.copy()
        w.speed = 0.0
        self.walker = w
        w.speed_factor = 0.145  # very slow stroll for painting pedestrians
        return self


class NPCManager:
    """Selects person-like boxes, crops sprites, schedules patrol + yielding."""

    def __init__(self, scene, background, count=4, seed=7):
        self.scene = scene
        self.background = background
        self.npcs = []
        self._spawn(count, seed)

    # ---------------------------------------------------------------- select

    def _person_boxes(self):
        """Human-size boxes whose feet sit on/near walkable ground."""
        meta_h = self.scene.height
        lo, hi = meta_h * 0.5, meta_h * 2.4
        out = []
        for i, b in enumerate(self.scene.meta["boxes"]):
            if i in set(self.scene.meta["annotations"].get("removed", [])):
                continue
            x0, y0, x1, y1 = b
            bw, bh = x1 - x0, y1 - y0
            if not (lo <= bh <= hi):
                continue
            if bh < bw * 0.6:  # standing silhouette, slightly relaxed
                continue
            cx, cy = (x0 + x1) / 2.0, y1  # feet
            if not self._near_road(int(cx), int(cy), pad=12):
                continue
            # must have a reachable grid cell nearby to patrol from
            gy, gx = round(cy / 2.0), round(cx / 2.0)
            if not self.scene.reachable[max(0, gy - 4) : gy + 5, max(0, gx - 4) : gx + 5].any():
                continue
            out.append((i, b, cx, y1, bh))
        return out

    def _snap_to_reachable(self, x, y):
        """Snap feet position to the center of the nearest reachable grid cell."""
        gy, gx = round(y / 2.0), round(x / 2.0)
        ys, xs = np.where(self.scene.reachable)
        d = (ys - gy) ** 2 + (xs - gx) ** 2
        j = int(np.argmin(d))
        return np.array([float(xs[j] * 2), float(ys[j] * 2)])

    def _near_road(self, x, y, pad=6):
        """Feet must sit on (or within pad of) walkable ground."""
        h, w = self.scene.valid.shape
        x0, x1 = max(0, x - pad), min(w, x + pad + 1)
        y0, y1 = max(0, y - pad), min(h, y + pad + 1)
        return bool(self.scene.valid[y0:y1, x0:x1].any())

    def _spawn(self, count, seed):
        if count is not None and count <= 0:
            return
        if self.scene.meta.get("scene_sha256") == SCENE:
            for f in selected(self.scene.meta, count):
                sprite = f.sprite(self.background)
                rig = LegRig(sprite, f)
                pos = np.array([f.box[0] + f.hip[0], f.box[1] + rig.foot], float)
                if f.route is None:
                    pos = self._snap_to_reachable(*pos)
                npc = NPC(sprite, pos, rig.nominal, f"npc{f.ids[0]}").attach(self.scene)
                npc.source_box, npc.ids, npc.rig = f.box, f.ids, rig
                npc.direction = npc.facing = f.face
                if f.route is not None:
                    npc.local = True
                    npc.home = pos.copy()
                    npc.offset = np.array(f.route or (0, 0), float)
                    npc.progress = 0.0
                    npc.rate = 0.12 + (f.ids[0] * 17 % 11) * 0.005
                    npc.wait = (f.ids[0] * 13 % 19) * 0.07
                    if f.route:
                        # 原画朝向只用于镜像，往返顺序由路线本身决定。
                        npc.outbound = 1 if f.route[0] > 0 else -1
                        npc.direction = npc.facing = npc.outbound
                    else:
                        npc.walk_phase = f.ids[0] * 1.7
                self.npcs.append(npc)
            return
        count = 4 if count is None else count
        import random

        rng = random.Random(seed)
        cands = self._person_boxes()
        rng.shuffle(cands)
        spawn = self.scene.spawn
        chosen = []
        min_gap = self.scene.w * 0.12
        for i, b, cx, foot_y, bh in cands:
            if abs(cx - spawn[0]) < 90:  # keep clear of the player's spawn
                continue
            if any(abs(cx - c[1]) < min_gap for c in chosen):
                continue
            chosen.append((i, cx, foot_y, bh))
            if len(chosen) >= count:
                break
        for i, cx, foot_y, bh in chosen:
            x0, y0, x1, y1 = [int(round(v)) for v in self.scene.meta["boxes"][i]]
            x0, y0 = max(0, x0), max(0, y0)
            x1 = min(self.scene.w, x1)
            y1 = min(self.scene.h, y1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            # SILHOUETTE_V1: cut the figure's actual outline (no background
            # rectangle) via color-distance extraction from the painting.
            crop = np.asarray(self.background.crop((x0, y0, x1, y1)).convert("RGB"))
            alpha = extract_alpha(crop)
            if (alpha > 40).mean() < 0.05:
                continue  # extraction failed; skip this figure
            rgba = np.dstack([crop, alpha])
            sprite = Image.fromarray(rgba)
            pos = self._snap_to_reachable(cx, foot_y)
            npc = NPC(sprite, pos, y1 - y0, name=f"npc{i}").attach(self.scene)
            npc.source_box, npc.ids = (x0, y0, x1, y1), (i,)
            npc.direction = 1 if pos[0] < self.scene.span[1] / 2 else -1
            # LAYERED_V2: rigid head+torso (painting pixels, identity kept)
            # with gently swinging limbs -- same renderer as the player.
            data = prepare(sprite, side="left", use_pose=False)
            npc.layers, npc.lsize = build_layers(rgba, data["skeleton"])
            self.npcs.append(npc)

    # -------------------------------------------------------------- schedule

    def _local_step(self, n, dt, player, neighbours):
        # 原画街沿和前景不在玩家道路掩码内，沿逐人指定的短线往返。
        dt = max(0.0, min(dt, 0.1))
        if not n.rig.figure.route:
            n.walk_phase += dt * (0.86 + n.rate * 3)
            return
        n.wait = max(0.0, n.wait - dt)
        length = math.hypot(*n.offset)
        axis = n.offset / length
        sign = n.direction * n.outbound
        heading = axis * sign
        blocked = False
        for other in neighbours:
            if other is n:
                continue
            dx = other.pos[0] - n.pos[0]
            dy = other.pos[1] - n.pos[1]
            if abs(dx) < 15 and abs(dy) < 6 and dx * heading[0] + dy * heading[1] > 0:
                blocked = True
                break
        dx, dy = player - n.pos
        if abs(dx) < 19 and abs(dy) < 8 and dx * heading[0] + dy * heading[1] > 0:
            blocked = True
        n.yield_t = n.yield_t + dt if blocked else 0.0
        speed = n.nominal * n.rate
        target = 0.0 if blocked or n.wait else speed
        n.walker.speed += (target - n.walker.speed) * (1 - math.exp(-dt / 0.16))
        old = n.progress
        n.progress = min(length, max(0.0, old + sign * n.walker.speed * dt))
        d = abs(n.progress - old)
        n.pos = n.walker.pos = n.home + axis * n.progress
        n.walk_phase += d * math.pi / (0.18 * n.nominal)
        n.amount += (min(1.0, d / max(1e-6, speed * dt)) - n.amount) * (1 - math.exp(-dt / 0.13))
        if d > 0 or (n.wait <= 0.35 and n.amount < 0.08):
            n.facing = n.direction
        if (
            not n.wait and (n.progress >= length if sign > 0 else n.progress <= 0)
        ) or n.yield_t > 1.0:
            n.direction *= -1
            n.wait = 0.5 + n.rate * 3
            n.walker.speed = n.yield_t = 0.0

    def update(self, dt, player_pos, player_moving=True):
        """Yield-or-patrol scheduling; movement itself is Walker's job."""
        player = np.asarray(player_pos, dtype=float)
        yield_radius = max(38.0, self.scene.height * 1.4)
        # 一个渲染间隔内行人位移远小于 32 像素；只查本格和左右相邻格。
        bins = {}
        for n in self.npcs:
            bins.setdefault(int(n.pos[0]) // 32, []).append(n)
        for npc in self.npcs:
            cell = int(npc.pos[0]) // 32
            neighbours = bins.get(cell - 1, []) + bins[cell] + bins.get(cell + 1, [])
            if npc.local:
                self._local_step(npc, dt, player, neighbours)
                continue
            dist = float(np.linalg.norm(npc.walker.pos - player))
            wants_move = True
            if dist < yield_radius:
                wants_move = False  # let the player pass
                npc.yield_t += dt
                if npc.yield_t > 5.0:  # blocked too long: step aside (reverse)
                    npc.direction = -npc.direction
                    npc.yield_t = 0.0
            else:
                npc.yield_t = 0.0
            if wants_move and any(
                0 < (other.pos[0] - npc.pos[0]) * npc.direction < 15
                and abs(other.pos[1] - npc.pos[1]) < 7
                for other in neighbours
                if other is not npc
            ):
                npc.direction *= -1
                npc.reverse_in = 6.0
            if wants_move:
                npc.reverse_in -= dt
                if npc.reverse_in <= 0 or npc.walker.blocked:
                    npc.direction = -npc.direction
                    npc.reverse_in = 8.0 + (hash(npc.name) % 100) / 10.0
            prev = npc.walker.pos.copy()
            npc.walker.update(npc.direction if wants_move else 0, dt)
            delta = npc.walker.pos - prev
            distance = float(np.linalg.norm(delta))
            height = self.scene.height_at(npc.walker.pos)
            npc.walk_phase += distance * math.pi / (0.18 * height)
            target = min(1.0, distance / max(0.0001, height * 0.16 * dt))
            npc.amount += (target - npc.amount) * (1 - math.exp(-dt / 0.13))
            if npc.rig and abs(delta[0]) > 0.001:
                npc.facing = 1 if delta[0] > 0 else -1
            npc.pos = npc.walker.pos

    def pass_player(self, dt, player, street_y, direction, horses=()):
        """车马让行后再处理真人会车。脚点、阴影和遮挡共用最终位置。"""
        dt = min(0.1, max(0.0, dt))
        for n in self.npcs:
            if not n.rig or (n.local and not n.rig.figure.route):
                continue
            x, y = n.pos
            dx = x - player[0]
            gap = abs(dx)
            target = 0.0
            if gap < 24 or (0 < dx * direction < 92) or (n.pass_side and gap < 42):
                # 按交会处的街心预测，而非当前玩家高度。弯道给两侧多留余量。
                col = round(x)
                band = street_y[max(0, col - 12) : col + 13]
                back, front = band.min() - 11, band.max() + 11
                if gap < 12:
                    back = min(back, player[1] - 10)
                    front = max(front, player[1] + 10)
                if (
                    not n.pass_side
                    and min(n.walker.pos[1], y) < front
                    and max(n.walker.pos[1], y) > back
                ):
                    # 若近侧将有车经过，从远侧通过，避免让进车道。
                    busy = any(
                        -60 < x - h.x < (110 if h.cart else 55)
                        and abs(h.lane(h.x) + h.yield_shift - front) < 20
                        for h in horses
                    )
                    n.pass_side = -1 if (busy and gap > 35) or y - back < front - y else 1
                if n.pass_side:
                    reach = 92 if dx * direction > 0 else 42
                    t = min(1.0, max(0.0, (reach - gap) / (reach - 20)))
                    delta = min(0.0, back - y) if n.pass_side < 0 else max(0.0, front - y)
                    target = np.clip(delta, -32.0, 32.0) * t * t * (3 - 2 * t)
            else:
                n.pass_side = 0
            if not target and not n.step_aside:
                continue
            limit = dt * (21 if abs(target) > abs(n.step_aside) else 9)
            step = max(-limit, min(limit, target - n.step_aside))
            n.step_aside += step
            n.pos = np.array([x, y + n.step_aside])
            # 横向挪步时，原巡逻即使已经停下，双腿也要继续交替发力。
            if abs(step) > 1e-5:
                n.walk_phase += abs(step) * math.pi / (0.18 * n.nominal)
                n.amount = max(n.amount, min(0.68, abs(step) / max(0.001, dt * 13)))

    # ---------------------------------------------------------------- render

    def draw_prepare(self, arr, boxes, silk=0.5, viewport=None):
        """Precompute each NPC's scaled layer + paste position; return
        [(foot_y, npc)] with npc._layer/_px/_py/_size set (shadow deferred
        to the depth-sorted draw loop in run.py)."""
        feet = []
        for npc in self.npcs:
            pos = npc.pos
            if viewport is not None:
                left, top, right, bottom = viewport
                margin = npc.rig.width if npc.rig else 80
                if not (
                    left - margin <= pos[0] <= right + margin and top - 12 <= pos[1] <= bottom + 80
                ):
                    continue
            height = npc.nominal if npc.local else self.scene.height_at(pos)
            if npc.local and not npc.rig.figure.route:
                npc._layer = npc.rig.idle(npc.walk_phase)
                npc._size = npc._layer.size
                npc._px, npc._py = (v - npc.rig.pad for v in npc.source_box[:2])
                feet.append((pos[1], npc))
                continue
            walking = npc.walker.speed > 1.0
            # LAYERED_V2: rigid head+torso with swinging limbs (same
            # renderer as the player); silhouette alpha, no background block.
            if npc.rig:
                rig = npc.rig
                mirror = npc.facing != rig.figure.face
                ax = rig.pad + rig.figure.hip[0]
                if mirror:
                    ax = rig.width - ax
                scale = height / rig.nominal
                size = (round(rig.width * scale), round(rig.height * scale))
                sx, sy = size[0] / rig.width, size[1] / rig.height
                px, py = pos[0] - ax * sx, pos[1] - (rig.pad + rig.foot) * sy
                npc._px, npc._py = round(px), round(py)
                # Retain fractional travel even when a frame advances less than one pixel.
                offset = ((px - npc._px) / (-sx if mirror else sx), (py - npc._py) / sy)
                layer_img = rig.frame(npc.walk_phase, npc.amount, offset)
                if mirror:
                    layer_img = layer_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                npc._size = size
                npc._layer = (
                    layer_img
                    if size == layer_img.size
                    else layer_img.resize(size, Image.Resampling.LANCZOS)
                )
                feet.append((pos[1], npc))
                continue
            if getattr(npc, "layers", None) is not None:
                frame = render_frame(
                    npc.layers, npc.lsize, phase=npc.walk_phase, walking=walking, t=npc.walk_phase
                )
                sw0, sh0 = npc.lsize
                scale = height / max(1.0, sh0)
                layer_img = Image.fromarray(frame)
            else:
                sw0, sh0 = npc.sprite.size
                scale = height / max(1.0, npc.nominal)
                layer_img = npc.sprite
            size = (max(1, round(sw0 * scale)), max(1, round(sh0 * scale)))
            npc._size = size
            npc._layer = (
                layer_img
                if size == layer_img.size
                else layer_img.resize(size, Image.Resampling.LANCZOS)
            )
            npc._px = round(pos[0] - size[0] / 2.0)
            npc._py = round(pos[1] - size[1])
            feet.append((pos[1], npc))
        return feet

    def draw(self, arr, boxes, silk=0.5):
        """Paste NPCs (with shadows) into RGBA canvas arr; returns list of foot y."""
        feet = self.draw_prepare(arr, boxes, silk=silk)
        feet.sort(key=lambda item: item[0])
        for fy, npc in feet:
            pos = npc.pos
            height = self.scene.height_at(pos)
            bob = math.sin(npc.walk_phase) * height * 0.02
            draw_shadow(
                arr,
                int(pos[0]),
                int(min(pos[1] + 2, arr.shape[0] - 1)),
                height,
                bob=bob,
                amp=height * 0.05,
            )
            paste_sprite(
                arr, np.asarray(npc._layer).copy(), npc._px, npc._py, (), silk=silk, foot_y=pos[1]
            )
        return feet
