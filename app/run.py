"""Interactive scroll server with camera capture, pose tracking and layered rendering.

RENDER_V2: silk-blended sprite, ground shadow, soft occlusion, turn animation,
stepping-rate-linked walk speed, and a restyled museum page.
"""

import argparse
import hashlib
import io
import json
import math
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from carriage import Traffic
from core import Scene, Walker
from effects import AmbientFX, Petals, hand_raise_event, scroll_open
from gait_v3 import Gait
from live_person import GUIDE, Entry
from mount import mount_scroll
from npc import NPCManager, clean_background
from occlusion import OcclusionField, paste_occluder
from pedestrians import SCENE, refine_street, selected
from persona import LayeredPersona
from visuals import TurnAnim, draw_shadow, paste_sprite

ROOT = Path(__file__).resolve().parent
PHOTO_DIR = ROOT / "photos"
PHOTO_DIR.mkdir(exist_ok=True)

PAGE = (ROOT / "web" / "index.html").read_text(encoding="utf-8")


def jpeg(image):
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=85)
    return out.getvalue()


def draw_depth(arr, actors, nearby, demo=False):
    """阴影落在地面，人物和静物按脚底深度与真实透明度合成。"""
    entities = [(a[0], 1, a) for a in actors]
    for fy, kind, pos, height, _, _, _, _, bob in actors:
        draw_shadow(arr, round(pos[0]), round(fy + 1), height, bob=bob, amp=height * 0.05)
        if kind == "cart":
            for axle in (30, 62):
                draw_shadow(arr, round(pos[0] + axle), round(fy + 1), 23)
    for occ in nearby:
        x, y = occ.origin
        h, w = occ.rgba.shape[:2]
        if any(
            fy < occ.foot_y
            and px < x + w
            and py < y + h
            and px + layer.width > x
            and py + layer.height > y
            for fy, _, _, _, layer, px, py, _, _ in actors
        ):
            entities.append((occ.foot_y, 0, occ))
    for _, actor, payload in sorted(entities, key=lambda item: item[:2]):
        if actor:
            fy, kind, _, _, layer, px, py, _, _ = payload
            silk = 0.5 if kind == "player" and not demo else 0.0
            paste_sprite(arr, np.asarray(layer), px, py, (), silk=silk, foot_y=fy)
        else:
            if payload.key == -1:
                # 城墙轮廓是二值的，只恢复角色身后被覆盖的墙面。
                x, y = payload.origin
                for fy, _, _, _, layer, px, py, _, _ in actors:
                    if fy >= payload.foot_y:
                        continue
                    x0, y0 = max(px, x), max(py, y)
                    x1 = min(px + layer.width, x + payload.rgba.shape[1])
                    y1 = min(py + layer.height, y + payload.rgba.shape[0])
                    if x0 < x1 and y0 < y1:
                        sub = payload.rgba[y0 - y : y1 - y, x0 - x : x1 - x]
                        np.copyto(arr[y0:y1, x0:x1, :3], sub[..., :3], where=sub[..., 3:4] > 0)
            else:
                paste_occluder(arr, payload)


class App:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.token = secrets.token_hex(16)
        self.meta = json.loads(args.annotation.read_text(encoding="utf8"))
        moving = [i for f in selected(self.meta) if f.route != () for i in f.ids]
        raw = (args.scene / "scene.jpg").read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.meta["scene_sha256"]:
            raise ValueError("画作与标注不匹配：请使用原分析目录中的 scene.jpg")
        self.background = Image.open(io.BytesIO(raw)).convert("RGB")
        self.traffic = Traffic(self.meta, self.background)
        self.scene = Scene(self.meta, moving + list(self.traffic.ids))
        street = self.scene.main_street() if self.meta["scene_sha256"] == SCENE else []
        self.walker = Walker(self.scene, street)
        self.street_y = None
        if street:
            xs, ys = np.asarray(street).T
            self.street_y = np.interp(np.arange(self.scene.w), xs, ys)
            for horse in self.traffic.horses:
                horse.street_y = self.street_y
        if self.background.size != (self.scene.w, self.scene.h):
            raise ValueError("图像尺寸不匹配")
        self.control = {
            "mode": "keyboard" if args.demo else "camera",
            "direction": 0,
            "zoom": 960,
            "debug": False,
            "invert": False,
            "occlusion": True,
            "stamp": 0,
        }
        self.packet = None
        self.error = None
        self.camera_error = None
        self.camera_frame = None
        self.camera_seq = 0
        self.retake = False
        self.style_config = None if args.demo else getattr(args, "style_config", None)
        self.job = None
        self.original = False
        self.painted = None
        self.subject = None
        self.output = jpeg(self.background.resize((1280, 531)))
        self.preview = jpeg(Image.new("RGB", (320, 180), (25, 25, 25)))
        self.status = "正在启动"
        self.center = self.scene.spawn.copy()
        self.viewwidth = 960.0
        self.navtime = 0.0
        self.last_reset = False
        # EFFECTS_V1: ambient bands (scene pixels), petals, opening scroll, photo capture
        self.fx = AmbientFX(self._default_bands())
        self.petals = Petals()
        self.hand_state = {}
        self.open_t = 0.0
        self.opening = True
        self.capture_req = False
        # NPC_V1: painting-native pedestrians that patrol and yield
        self.npcman = NPCManager(self.scene, self.background, count=None)
        # SILHOUETTE_V1: erase the NPCs' original figures from the painting
        # so their spawn spot reads as empty ground once they walk away.
        self.background = clean_background(
            self.background, self.npcman.npcs, self.scene.meta["boxes"]
        )
        self.background = self.traffic.clean(self.background)
        # 保留一张只读底画，每帧仅复制一次供人物、车马和环境共同绘制。
        self.base_rgba = np.asarray(self.background.convert("RGBA"))
        self.debug_bg = self.background.copy()
        a = np.asarray(self.debug_bg).copy()
        m = self.scene.road
        a[m] = (a[m] * 0.7 + np.array([40, 220, 60]) * 0.3).astype(np.uint8)
        self.debug_bg = Image.fromarray(a)
        a = np.asarray(self.debug_bg).copy()
        m = self.scene.foot_obstacle
        a[m] = [230, 60, 40]
        self.debug_bg = Image.fromarray(a)
        # 原人设保留给演示与键盘测试。
        self.persona = LayeredPersona()
        self.persona_phase = 0.0
        # OCCLUSION_V1: depth-sorted silhouettes (skip boxes used by NPCs)
        self.occfield = self._load_occluders()

    def _load_occluders(self):
        cache = self.args.scene / "occlusion.npz"
        field = (
            OcclusionField.load(cache)
            if cache.exists()
            else OcclusionField.build(self.background, self.scene.meta["boxes"])
        )
        used = {i for n in self.npcman.npcs for i in n.ids} | set(
            self.meta["annotations"]["removed"]
        )  # NPC sprites already move
        used.update(self.traffic.ids)
        field.occluders = [o for o in field.occluders if o.key not in used]
        refine_street(field, self.background, self.meta, used)
        self.traffic.foreground(field, self.background)
        # 大框可能同时覆盖车马、货物和行人。去掉动态像素，保留其余静物。
        moving = np.zeros((self.scene.h, self.scene.w), np.uint8)
        for n in self.npcman.npcs:
            x, y, r, b = n.source_box
            mask = moving[y:b, x:r]
            np.maximum(mask, np.asarray(n.sprite)[..., 3], out=mask)
        for o in field.occluders:
            x, y = o.origin
            h, w = o.rgba.shape[:2]
            mask = moving[y : y + h, x : x + w]
            if mask.any():
                o.rgba = o.rgba.copy()
                o.rgba[..., 3][mask > 8] = 0
                o.rgba[..., :3] = np.asarray(self.background.crop((x, y, x + w, y + h)))
        return field

    def _default_bands(self):
        """只在这幅画已核对的河面和树冠内部做微动，避开建筑。"""
        if self.meta.get("scene_sha256") != SCENE:
            return []
        return [(910, 56, 1200, 84, "water"), (278, 697, 344, 734, "tree")]

    def save_photo(self, canvas, left, top, vw, vh):
        """P1: souvenir photo = the mounted (silk-framed) display, full PNG."""
        name = time.strftime("photo_%Y%m%d_%H%M%S.png")
        path = PHOTO_DIR / name
        self._last_display.save(path, "PNG")
        print(f"[OK] 纪念照已保存: {path}", flush=True)
        return name

    def clear_style(self):
        # 调用者持有 self.lock。旧线程只写自己的 Job，不能覆盖下一人的图。
        self.painted = None
        self.original = False
        if self.job:
            self.job.cancel.set()
            self.job = None

    def scroll_state(self):
        """调用者持锁。完成信号以当前人物已合成的首帧为准。"""
        if not self.style_config:
            return None
        if self.original:
            return "original"
        if not self.job:
            return "idle"
        if self.painted is self.job:
            return "ready"
        if not self.job.thread.is_alive() and self.job.result is None:
            return "failed"
        return "pending"

    def start(self):
        threading.Thread(target=self.render, daemon=True).start()
        if not self.args.demo:
            threading.Thread(target=self.capture, daemon=True).start()
            threading.Thread(target=self.infer, daemon=True).start()

    def capture(self):
        import cv2

        device = Path(self.args.device)
        delay = 1
        blank = jpeg(Image.new("RGB", (320, 180), (25, 25, 25)))
        while not self.stop.is_set():
            cap = None
            try:
                # 记住同一台 USB 相机和视频接口，重插后 videoN 可能改变。
                if device.parent == Path("/dev"):
                    for link in Path("/dev/v4l/by-id").glob("*-video-index*"):
                        if link.resolve() == device:
                            device = link
                            break
                cap = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
                if not cap.isOpened():
                    raise RuntimeError("无法打开摄像头")
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                failures = 0
                while not self.stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None or not frame.size:
                        failures += 1
                        if failures > 20:
                            raise RuntimeError("摄像头持续读取失败")
                        self.stop.wait(0.05)
                        continue
                    failures = 0
                    delay = 1
                    with self.lock:
                        if self.camera_error:
                            self.camera_error = None
                            print(f"摄像头已恢复 {device}", flush=True)
                        self.camera_seq += 1
                        self.camera_frame = (self.camera_seq, time.monotonic(), frame)
            except (cv2.error, OSError, RuntimeError) as exc:
                with self.lock:
                    self.camera_error = "摄像头连接中断，正在自动重连，请检查 USB 连接"
                    self.camera_frame = self.packet = self.subject = None
                    self.preview = blank
                    self.retake = True
                    self.last_reset = True
                    self.clear_style()
                print(f"摄像头 {device} 读取异常，{delay} 秒后重连：{exc}", flush=True)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except (cv2.error, OSError):
                        traceback.print_exc()
            if self.stop.wait(delay):
                break
            delay = min(5, delay * 2)

    def infer(self):
        try:
            import cv2

            transform = getattr(self.args, "person_transform", None)
            entry = Entry(transform)
            pose = None
            pose_note = ""
            try:
                import mediapipe as mp

                pose = mp.solutions.pose.Pose(
                    model_complexity=1,
                    smooth_landmarks=True,
                    enable_segmentation=True,
                    smooth_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception as exc:
                pose_note = "骨架不可用，可切换键盘控制：" + str(exc)
                print(pose_note, flush=True)
            gait = Gait()
            last_seq = -1
            connections = [
                (11, 12),
                (11, 23),
                (12, 24),
                (23, 24),
                (11, 13),
                (13, 15),
                (12, 14),
                (14, 16),
                (23, 25),
                (25, 27),
                (24, 26),
                (26, 28),
                (27, 29),
                (29, 31),
                (28, 30),
                (30, 32),
            ]
            while not self.stop.is_set():
                with self.lock:
                    item = self.camera_frame
                    if self.retake and item is not None and item[0] != last_seq:
                        entry = Entry(transform)
                        gait = Gait()
                        self.retake = False
                if item is None or item[0] == last_seq:
                    self.stop.wait(0.005)
                    continue
                last_seq, stamp, frame = item
                sh = round(frame.shape[0] * 640 / frame.shape[1])
                small = cv2.resize(frame, (640, sh))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                points = None
                if pose:
                    result = pose.process(rgb)
                    if result.pose_landmarks:
                        points = np.array(
                            [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks.landmark]
                        )
                live = entry.update(rgb, result.segmentation_mask, points, stamp) if pose else None
                direction = gait.update(
                    points if live and entry.step_ready else None, stamp, 640 / sh
                )
                if points is not None and not (live and entry.step_ready):
                    gait.debug["stage"] = "front" if live else "entry"
                note = pose_note or entry.note
                message = note or (
                    "已入画，可挥手或侧身踏步"
                    if points is not None and not entry.step_ready
                    else gait.message
                )
                if points is not None:
                    for i, j in connections:
                        if min(points[i, 3], points[j, 3]) > 0.4:
                            cv2.line(
                                small,
                                tuple((points[i, :2] * [640, sh]).astype(int)),
                                tuple((points[j, :2] * [640, sh]).astype(int)),
                                (40, 230, 40),
                                2,
                            )
                preview = jpeg(
                    Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).resize(
                        (480, round(sh * 0.75))
                    )
                )
                now = time.monotonic()
                with self.lock:
                    if self.retake:
                        continue
                    old = (self.packet or {}).get("live")
                    if bool(live) != bool(old) or (live and old and old[0] is not live[0]):
                        if old:
                            self.clear_style()
                        if self.style_config and not live:
                            self.last_reset = True
                        self.subject = secrets.token_hex(12) if live else None
                    self.preview = preview
                    self.packet = {
                        "stamp": stamp,
                        "live": live,
                        "entry": note,
                        "direction": direction if live and points is not None else 0,
                        "message": message,
                        "ms": (now - stamp) * 1000,
                        "gait_debug": dict(gait.debug),
                        "face": gait.direction,
                        "rate": gait.rate,
                        "points": points,
                    }
            if pose:
                pose.close()
        except Exception as exc:
            self.error = "推理错误：" + str(exc)
            traceback.print_exc()

    def render(self):
        last = time.monotonic()
        turn = TurnAnim()
        bob_phase = 0.0
        reveal_start = None
        while not self.stop.is_set():
            start = time.monotonic()
            dt = start - last
            last = start
            try:
                with self.lock:
                    control = dict(self.control)
                    packet = self.packet
                    reset = self.last_reset
                    self.last_reset = False
                    job = self.job
                    gated = self.style_config and control["mode"] == "camera" and not self.original
                    waiting = gated and self.scroll_state() != "ready"
                    capture_req = self.capture_req
                    self.capture_req = False
                if reset:
                    self.walker.reset()
                    self.hand_state.clear()
                # P2 opening scroll: pan from scroll start to spawn, then hand over.
                if self.opening:
                    self.open_t += dt
                    prog = scroll_open(self.open_t)
                    vw = min(self.scene.w, self.viewwidth)
                    vh = vw * 9 / 16
                    self.center[0] = self.scene.spawn[0] * (0.15 + 0.85 * prog) + vw * 0.5 * (
                        1 - prog
                    )
                alive = start - control["stamp"] < 0.6
                fresh = packet is not None and start - packet["stamp"] < 1.0
                if not alive or waiting:
                    direction = 0
                elif control["mode"] == "keyboard":
                    direction = control["direction"]
                else:
                    direction = packet["direction"] if fresh and not self.error else 0
                if control["mode"] == "camera" and control["invert"]:
                    direction = -direction
                if not self.args.demo and not fresh:
                    direction = 0
                if self.opening:
                    direction = 0  # no movement while the scroll unrolls
                    if scroll_open(self.open_t) >= 1.0:
                        self.opening = False
                rate = (
                    packet.get("rate", 0.0)
                    if (packet and fresh and control["mode"] == "camera")
                    else 0.0
                )
                pos = self.walker.update(direction, dt, rate)
                height = self.scene.height_at(pos)
                # NPC_V1: pedestrians patrol and yield to the player
                self.npcman.update(dt, pos, bool(direction))
                self.traffic.update(dt, pos, self.npcman.npcs)
                if self.street_y is not None:
                    self.npcman.pass_player(
                        dt,
                        pos,
                        self.street_y,
                        self.walker.direction if self.walker.speed > 1 else 0,
                        self.traffic.horses,
                    )
                if control["debug"]:
                    canvas = self.debug_bg.convert("RGBA")
                    if self.walker.path:
                        ImageDraw.Draw(canvas).line(
                            [tuple(pos)] + [tuple(p) for p in self.walker.path],
                            fill="#00cfff",
                            width=2,
                        )
                    arr = np.array(canvas)
                else:
                    arr = self.base_rgba.copy()
                    self.fx.update(dt)
                    self.fx.apply(arr)
                # P4 hand-raise petals (camera mode only, needs landmarks)
                if (
                    not waiting
                    and packet
                    and fresh
                    and control["mode"] == "camera"
                    and packet.get("live")
                ):
                    if hand_raise_event(packet.get("points"), start, self.hand_state):
                        w, h = self.scene.w, self.scene.h
                        self.petals.burst(start, [(w * 0.45, h * 0.34), (w * 0.65, h * 0.31)])
                self.petals.update(dt, start)
                # PERSONA_V1: persona skeletal render for both demo and camera
                walking_now = bool(direction) or (self.walker.speed > 1.0)
                # speed-driven phase: feet track ground speed (no sliding,
                # no backward-marching look). stride ~17% of body height.
                stride = max(6.0, height * 0.17)
                if walking_now and self.walker.speed > 0.5:
                    self.persona_phase += dt * (self.walker.speed / stride) * math.pi
                camera = control["mode"] == "camera" and not self.args.demo
                painted = None
                if camera:
                    live = packet.get("live") if fresh else None
                    sprite = None
                    if live:
                        rig, arms, depth = live
                        if job and job.source is rig and job.result is not None:
                            rig = job.result
                            painted = job
                        if painted or not gated:
                            sprite = rig.render(
                                arms,
                                depth,
                                self.persona_phase,
                                walking_now,
                                self.walker.direction or 1,
                            )
                else:
                    sprite = self.persona.render(
                        direction or 1, self.persona_phase, walking_now, start
                    )
                if not self.args.demo and not fresh:
                    sprite = None
                if painted is None:
                    reveal_start = None
                elif reveal_start is None:
                    reveal_start = start
                # Bobbing: feet lift while walking gives the shadow life.
                if direction and self.walker.speed > 0.5:
                    bob_phase += (
                        dt * max(1.0, self.walker.rate if self.walker.rate else 1.2) * math.pi
                    )
                    bob = math.sin(bob_phase) * height * 0.05
                else:
                    bob = 0.0
                # NPC_V1: depth-sort NPCs with the player by foot position;
                # draw shadow + sprite per actor so occlusion reads naturally.
                actors = []
                if sprite:
                    scale = height / sprite["nominal"]
                    sw, sh = sprite["image"].size
                    size = (max(1, round(sw * scale)), max(1, round(sh * scale)))
                    layer = sprite["image"].resize(size, Image.Resampling.LANCZOS)
                    # 让生成的角色在原街景中渐显，沿用同一脚点和遮挡层。
                    if painted is not None and start - reveal_start < 0.55:
                        opacity = 0.08 + 0.92 * scroll_open(start - reveal_start, 0.55)
                        layer.putalpha(layer.getchannel("A").point(lambda a: a * opacity))
                    px = round(pos[0] - sprite["anchor"][0] * scale)
                    py = round(pos[1] - sprite["anchor"][1] * scale)
                    # Turn animation: squeeze horizontally and mirror at midpoint
                    # so the sprite faces the travel direction.
                    face = (
                        packet.get("face", 0)
                        if (packet and control["mode"] == "camera" and fresh)
                        else (1 if direction > 0 else -1 if direction < 0 else 0)
                    )
                    # 正面采集的双臂已按镜头坐标绑定，不能随行走方向再次镜像。
                    width_scale, flip = (
                        (1.0, False) if camera else turn.update(dt, direction, face if face else 0)
                    )
                    if width_scale < 1.0 or flip:
                        nw = max(1, round(size[0] * width_scale))
                        squeezed = layer.resize((nw, size[1]), Image.Resampling.BILINEAR)
                        if flip:
                            squeezed = squeezed.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                        cx = px + size[0] // 2
                        layer = squeezed
                        px = cx - nw // 2
                    actors.append((pos[1], "player", pos, height, layer, px, py, size, bob))
                # viewport + occluder set (needed before unified depth sort)
                self.viewwidth += (control["zoom"] - self.viewwidth) * (
                    1 - math.exp(-min(dt, 0.1) / 0.3)
                )
                vw = min(self.scene.w, self.viewwidth)
                vh = vw * 9 / 16
                target = np.array([pos[0], pos[1] - height * 2])
                self.center += (target - self.center) * (1 - math.exp(-min(dt, 0.1) / 0.35))
                left = max(0, min(self.scene.w - vw, self.center[0] - vw / 2))
                top = max(0, min(self.scene.h - vh, self.center[1] - vh / 2))
                actors.extend(self.traffic.actors(left, left + vw))
                npc_feet = self.npcman.draw_prepare(
                    arr, (), viewport=(left, top, left + vw, top + vh)
                )
                actors.extend(
                    (
                        fy,
                        "npc",
                        npc.pos,
                        npc.nominal if npc.local else self.scene.height_at(npc.pos),
                        npc._layer,
                        npc._px,
                        npc._py,
                        npc._size,
                        math.sin(npc.walk_phase) * npc.amount * npc.nominal * 0.02,
                    )
                    for fy, npc in npc_feet
                )
                # OCCLUSION_V1: merge actors and occluders into one painter's
                # order (back-to-front by ground-anchor y). Nearer occluders
                # are re-pasted with their actual silhouettes.
                nearby = (
                    self.occfield.near(left - 40, left + vw + 40, top - 40, top + vh + 40)
                    if control["occlusion"]
                    else ()
                )
                draw_depth(arr, actors, nearby, self.args.demo)
                # P4 petals drawn above everyone
                if actors:
                    self.petals.draw(arr)
                canvas = Image.fromarray(arr)
                display = mount_scroll(
                    canvas.crop(
                        (round(left), round(top), round(left + vw), round(top + vh))
                    ).resize((1280, 720), Image.Resampling.BILINEAR)
                )
                message = (
                    "键盘占位角色测试（不是摄像头画面）"
                    if self.args.demo
                    else (packet["message"] if packet else "正在加载抠像和骨架…")
                )
                if self.error or self.camera_error:
                    message = self.error or self.camera_error
                elif packet and not fresh:
                    message = "摄像头或推理画面过期，已停止移动"
                if self.walker.blocked:
                    message += "；已到当前道路尽头"
                if control["mode"] == "keyboard":
                    message += "\n键盘模式：按住 ← / → 移动"
                if not alive:
                    message += "\n控制连接未激活，已停止移动"
                message += f"\n位置 {pos[0]:.0f}, {pos[1]:.0f} | 目标身高 {height:.1f}px | 道路横向 {self.scene.span[0]}～{self.scene.span[1]}"
                if packet:
                    message += f"\n采集到推理完成 {packet['ms']:.0f} ms（非完整显示延迟）"
                if packet and control["mode"] == "camera" and "gait_debug" in packet:
                    gd = packet["gait_debug"]
                    message += f"\n步态诊断: {gd.get('stage', 'init')} | 腿可信 {gd.get('score', 0):.2f} | 幅度 {gd.get('amp', 0):.2f} | 转折 {gd.get('turns', 0)} | 步频 {gd.get('cycle', 0):.1f}Hz"
                with self.lock:
                    self.output = jpeg(display)
                    self.status = message
                    self._last_display = display
                    self.painted = painted if painted is self.job else None
                # P1 photo capture: save the full-resolution scene crop with a
                # colophon seal, like the museum souvenir photo.
                if capture_req:
                    try:
                        self.save_photo(canvas, left, top, vw, vh)
                    except Exception:
                        traceback.print_exc()
            except Exception as exc:
                self.error = "渲染错误：" + str(exc)
                traceback.print_exc()
                self.stop.set()
                break
            self.stop.wait(max(0, 1 / 20 - (time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=ROOT / "assets" / "scene")
    parser.add_argument("--annotation", type=Path, default=ROOT / "annotations.json")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument(
        "--style-config", type=Path, help="启用手动上传入场图的古画功能，指定 config/device.json"
    )
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="No camera/models: keyboard movement with geometric stand-in",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check scene and map without starting server or camera"
    )
    args = parser.parse_args()
    if args.style_config and not args.demo:
        if not args.style_config.is_file():
            parser.error("找不到风格服务配置，请检查 --style-config")
    app = App(args)
    print("可通行横向范围：", app.scene.span, "参考身高：", app.scene.height, flush=True)
    if args.check:
        print("画卷校验和地图初始化通过。")
        return

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, body, mime="application/json", status=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.respond(
                    PAGE.replace("__TOKEN__", app.token).encode(), "text/html; charset=utf-8"
                )
            elif path == "/frame.jpg":
                self.respond(app.output, "image/jpeg")
            elif path == "/camera.jpg":
                self.respond(app.preview, "image/jpeg")
            elif path == "/status":
                with app.lock:
                    error = app.error or app.camera_error
                    note = "" if args.demo else error or (app.packet or {}).get("entry", GUIDE)
                    style = subject = None
                    if app.style_config:
                        style = app.job.note if app.job else "当前为真人"
                        if (
                            app.subject
                            and not app.retake
                            and app.packet["points"] is not None
                            and time.monotonic() - app.packet["stamp"] < 1
                        ):
                            if not app.job or (
                                not app.job.result and not app.job.thread.is_alive()
                            ):
                                subject = app.subject
                    active = app.job is not None
                    scroll = app.scroll_state()
                    if active and not app.job.result and app.job.thread.is_alive():
                        style = "古画生成中，请保持入镜。连续丢失骨架超过 3 秒将取消本次绑定"
                self.respond(
                    {
                        "text": app.status,
                        "demo": args.demo,
                        "error": error,
                        "entry": note,
                        "style": style,
                        "subject": subject,
                        "styleActive": active,
                        "scroll": scroll,
                    }
                )
            elif path == "/photos":
                items = sorted([p.name for p in PHOTO_DIR.glob("photo_*.png")])
                self.respond({"photos": items[-20:]})
            elif path.startswith("/photos/"):
                name = path[len("/photos/") :]
                if "/" in name or ".." in name or not name.startswith("photo_"):
                    return self.respond({"error": "bad name"}, status=400)
                f = PHOTO_DIR / name
                if f.is_file():
                    self.respond(f.read_bytes(), "image/png")
                else:
                    self.respond({"error": "not found"}, status=404)
            else:
                self.respond({"error": "not found"}, status=404)

        def do_POST(self):
            if self.path != "/control" or self.headers.get("X-Control-Token") != app.token:
                return self.respond({"error": "forbidden"}, status=403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size < 4096:
                    raise ValueError("invalid size")
                obj = json.loads(self.rfile.read(size))
                mode = obj.get("mode", "camera")
                if mode not in ("camera", "keyboard"):
                    raise ValueError("invalid mode")
                direct = int(obj.get("direction", 0))
                zoom = float(obj.get("zoom", 960))
                if direct not in (-1, 0, 1) or not math.isfinite(zoom):
                    raise ValueError("invalid controls")
                with app.lock:
                    app.control.update(
                        mode=mode,
                        direction=direct,
                        zoom=max(600, min(1600, zoom)),
                        debug=bool(obj.get("debug")),
                        invert=bool(obj.get("invert")),
                        occlusion=bool(obj.get("occlusion", True)),
                        stamp=time.monotonic(),
                    )
                    if obj.get("reset"):
                        app.last_reset = True
                    if obj.get("retake"):
                        app.retake = True
                        app.subject = None
                        app.clear_style()
                    elif obj.get("original"):
                        app.clear_style()
                        app.original = True
                    elif (
                        obj.get("stylize")
                        and obj["stylize"] == app.subject
                        and app.style_config
                        and mode == "camera"
                        and not app.retake
                        and app.packet["points"] is not None
                        and time.monotonic() - app.packet["stamp"] < 1
                        and (not app.job or (not app.job.result and not app.job.thread.is_alive()))
                    ):
                        from nano_style import Job

                        app.original = False
                        app.job = Job(app.style_config, app.packet["live"][0])
                    if obj.get("capture"):
                        app.capture_req = True
                self.respond({"ok": True})
            except Exception as exc:
                self.respond({"error": str(exc)}, status=400)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    app.start()
    print(f"打开 http://127.0.0.1:{args.port} （通过SSH转发）；Ctrl+C停止", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        with app.lock:
            app.clear_style()
        server.server_close()


if __name__ == "__main__":
    main()
