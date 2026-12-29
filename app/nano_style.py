"""FLUX 双视图适配。图像、任务和令牌仅在内存中使用。"""

import io
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image

from live_person import Cutout, patch


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def upload(rgba, boundary):
    # 平铺中性底色，避免服务端丢弃 Alpha 后出现黑边。等比留白。
    person = Image.fromarray(rgba)
    w, h = person.size
    w, h = max(32, w + 8, (h + 11) // 4), max(32, h + 8, (w + 11) // 4)
    if w * h > 16_000_000:
        raise ValueError("输入过大")
    photo = Image.new("RGB", (w, h), (242, 240, 235))
    photo.paste(person, ((w - person.width) // 2, (h - person.height) // 2), person)
    buf = io.BytesIO()
    photo.save(buf, "PNG")
    if buf.tell() > 10 * 1024**2:
        raise ValueError("输入过大")
    parts = []
    for name, value in dict(mode="img2img", style="guofeng", seed="42", prompt="").items():
        parts.append(
            (
                '--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n'
                % (boundary, name, value)
            ).encode()
        )
    parts.extend(
        [
            (
                '--%s\r\nContent-Disposition: form-data; name="image_file"; filename="photo"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n" % boundary
            ).encode(),
            buf.getvalue(),
            ("\r\n--%s--\r\n" % boundary).encode(),
        ]
    )
    return b"".join(parts)


def request_views(config, rgba, cancel):
    cfg = json.loads(config.read_text(encoding="utf-8"))
    url = cfg["url"].rstrip("/")
    if not re.fullmatch(r"https://[a-zA-Z0-9.-]+", url) and url != "http://127.0.0.1:8018":
        raise ValueError("配置地址无效")
    opener = urllib.request.build_opener(NoRedirect)
    headers = {"Authorization": "Bearer " + cfg["token"], "User-Agent": "JetsonFlux/1.0"}
    key, boundary = secrets.token_hex(16), secrets.token_hex(16)
    data = upload(rgba, boundary)
    started = time.monotonic()
    deadline = started + 900
    while not cancel.is_set() and time.monotonic() < deadline:
        route = "/pipeline" if data else "/jobs/" + key
        req = urllib.request.Request(url + route, data=data, headers=headers)
        if data:
            req.add_header("Prefer", "respond-async")
            req.add_header("X-Request-ID", key)
            req.add_header("Content-Type", "multipart/form-data; boundary=" + boundary)
        try:
            with opener.open(req, timeout=45) as reply:
                status = reply.status
                body = reply.read(8 * 1024**2 + 1)
        except urllib.error.HTTPError as exc:
            if exc.code not in (502, 503, 504):
                raise
            cancel.wait(5)
            continue
        except OSError:
            cancel.wait(5)
            continue
        if len(body) > 8 * 1024**2:
            raise ValueError("结果超限")
        if status == 200:
            return body
        if status != 202 or json.loads(body).get("id") != key:
            raise ValueError("任务响应异常")
        data = None
        # 正常热启动在数秒内结束，冷启动或长队列逐步降低轮询频率。
        elapsed = time.monotonic() - started
        cancel.wait(0.25 if elapsed < 10 else (1 if elapsed < 30 else 2))
    raise TimeoutError()


def silhouette(image):
    # 先缩小再做一次背景分离，避免在实时推理中新增分割模型。
    image = image.convert("RGBA").resize((192, 288), Image.Resampling.LANCZOS)
    a = np.array(image)
    if np.mean(a[..., 3] < 32) < 0.03:
        from prepare_persona import ensure_alpha

        rgb = a[..., :3]
        a = ensure_alpha(rgb)
        # GrabCut 的中值滤波可能把纯色底边缘带回人物，去掉与边界相连的底色。
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        bg = np.median(border, axis=0)
        if np.percentile(np.abs(border - bg), 95) < 10:
            near = np.max(np.abs(rgb - bg), axis=2) < 18
            _, regions = cv2.connectedComponents(near.astype("uint8"))
            edge = np.unique(
                np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1]))
            )
            a[np.isin(regions, edge[edge != 0])] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats((a[..., 3] > 40).astype("uint8"))
    if count < 2:
        raise ValueError("无主体")
    k = 1 + stats[1:, 4].argmax()
    x, y, w, h, area = stats[k]
    if h < 120 or w < 18 or w > h or area < 0.12 * w * h or area > 0.92 * w * h:
        raise ValueError("轮廓不可用")
    a[labels != k] = 0
    return Image.fromarray(a[y : y + h, x : x + w])


class View(Cutout):
    """沿生成图自身的轮廓分件，复用 Cutout 的关节旋转和脚点定位。"""

    def __init__(self, image, side):
        self.height = h = 192
        w = round(image.width * h / image.height)
        a = np.array(image.convert("RGBa").resize((w, h), Image.Resampling.LANCZOS))
        yy, xx = np.indices((h, w))
        mask = a[..., 3] > 32

        def span(y):
            cols = np.flatnonzero(mask[y - 3 : y + 4].any(axis=0))
            if len(cols) < 3:
                raise ValueError("轮廓断开")
            return cols[0], cols[-1]

        left, right = span(124)
        cx = (left + right) / 2
        self.root = np.array([cx, h])
        self.arms, self.legs, self.shoulders, self.rest = [], [], [], []
        core = mask.copy()
        # 用肩、肘、腕三个高度的轮廓边缘估计袖子。侧身时两臂共用近侧袖片。
        for sign in (1, -1):
            # 生成图的腕高不固定。追踪腋下到手掌之间的负空间，
            # 袖片结束后停止按外缘切割，防止把腰部当成手腕。
            gaps = {}
            if not side:
                for row in range(56, 118):
                    cols = np.flatnonzero(mask[row] & ((xx[row] - cx) * sign > 0))[::sign]
                    for j in np.flatnonzero(abs(np.diff(cols)) >= 3):
                        if j >= 4 and len(cols) - j >= 4 and abs(cols[j] - cx) > w * 0.12:
                            gaps[row] = (cols[j] + cols[j + 1]) / 2
                            break
            separated = len(gaps) >= 6
            end = max(gaps) + 1 if separated else (106 if side else 118)
            wrist_y = end - 4 if separated else (99 if side else 106)
            elbow_y = (39 + wrist_y) // 2
            chain = []
            for y in (39, elbow_y, wrist_y):
                left, r = span(y)
                x = (
                    (left + r) / 2
                    if side
                    else (r if sign > 0 else left) - sign * max(2, (r - left) * 0.12)
                )
                if separated and y in gaps:
                    x = ((r if sign > 0 else left) + gaps[y]) / 2
                chain.append((x, y))
            shoulder, elbow, wrist = np.array(chain)
            line = np.interp(yy, [39, elbow_y, wrist_y], np.array(chain)[:, 0])
            arm = mask & (yy >= 35) & (yy < end)
            if side:
                arm &= abs(xx - line) <= max(3, w * 0.15)
            else:
                arm &= (xx - line) * sign >= -max(2, w * 0.075)
                arm &= (xx - cx) * sign > w * 0.12
                # 腕点以下只保留裤腿所在范围，避免摆臂后手掌仍留在原位。
                if separated:
                    for row, boundary in gaps.items():
                        arm[row] = mask[row] & ((xx[row] - boundary) * sign > 0)
                else:
                    arm[105:118] = mask[105:118] & (
                        (xx[105:118] - cx) * sign > (right - left) * 0.5 + 1
                    )
                core &= ~arm | (yy < 43)
            self.shoulders.append(shoulder - self.root)
            self.rest.append([elbow - shoulder, wrist - elbow])
            self.arms.append(
                (
                    patch(a, arm & (yy < elbow_y + 3), shoulder),
                    patch(a, arm & (yy >= elbow_y - 3), elbow),
                )
            )
            hip = np.array([cx + sign * w * 0.09, 101])
            leg = core & (yy >= 105) & ((xx >= cx) if sign > 0 else (xx < cx))
            self.legs.append((patch(a, leg, hip), hip - self.root))
        self.rest = np.array(self.rest)
        if side:
            # 侧身袖片遮住了躯干，用相邻衣料补齐，避免挥手时原地残留袖口。
            a[..., :3] = cv2.inpaint(a[..., :3], arm.astype("uint8"), 3, cv2.INPAINT_TELEA)
        self.body = patch(a, core & (yy < 114), self.root)


class DualView:
    def __init__(self, body):
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            names = ["front.png", "side.png"]
            if sorted(archive.namelist()) != names:
                raise ValueError("双视图文件不匹配")
            views = []
            for name in names:
                info = archive.getinfo(name)
                if info.file_size > 4 * 1024**2 or info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError("图片大小或压缩格式异常")
                with Image.open(io.BytesIO(archive.read(name)), formats=["PNG"]) as im:
                    if im.size != (512, 768) or getattr(im, "is_animated", False):
                        raise ValueError("图片尺寸或格式异常")
                    views.append(View(silhouette(im), name == "side.png"))
        self.front, self.side = views

    def render(self, arms, depth, phase, walking, direction):
        rig = self.side if walking else self.front
        vectors = arms * (
            np.linalg.norm(rig.rest, axis=2, keepdims=True)
            / np.maximum(0.001, np.linalg.norm(arms, axis=2, keepdims=True))
        )
        flip = walking and direction > 0
        if flip:
            vectors[:, :, 0] *= -1
        sprite = rig.render(vectors, depth, phase, walking, -1 if walking else direction)
        if flip:
            sprite["image"] = sprite["image"].transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            x, y = sprite["anchor"]
            sprite["anchor"] = (sprite["image"].width - x, y)
        return sprite


class Job:
    def __init__(self, config, rig):
        self.source = rig
        self.cancel = threading.Event()
        self.result = None
        self.note = "正在生成双视图，真人仍可活动"
        self.thread = threading.Thread(target=self._run, args=(config,), daemon=True)
        self.thread.start()

    def _run(self, config):
        try:
            body = request_views(config, self.source.photo, self.cancel)
            if self.cancel.is_set():
                return
            views = DualView(body)
            if not self.cancel.is_set():
                self.result = views
                self.note = "已使用古画双视图"
        except urllib.error.HTTPError as exc:
            self.note = "服务返回 HTTP %d，保留真人，可重试" % exc.code
        except TimeoutError:
            self.note = "生成超时，保留真人，可重试"
        except Exception as exc:
            self.note = "配置或双视图处理失败（%s），保留真人" % type(exc).__name__
