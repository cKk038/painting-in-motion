"""Local browser annotation for one existing analysis crop. No model inference."""

import argparse
import hashlib
import json
import math
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

PAGE = (Path(__file__).resolve().parent / "web" / "annotate.html").read_text(encoding="utf-8")


def masks(state, shape, boxes):
    h, w = shape

    def point(p):
        if len(p) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in p):
            raise ValueError("坐标无效")
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            raise ValueError("坐标超出画面")
        return [int(p[0]), int(p[1])]

    road = np.zeros(shape, np.uint8)
    obstacle = np.zeros(shape, np.uint8)
    if not state["roads"]:
        raise ValueError("请至少圈定一块道路")
    for key, target in [("roads", road), ("exclusions", obstacle)]:
        for polygon in state[key]:
            if len(polygon) < 3 or len(polygon) > 2000:
                raise ValueError("多边形顶点数量无效")
            vertices = np.array([point(p) for p in polygon], np.int32)
            if abs(cv2.contourArea(vertices)) < 10:
                raise ValueError("多边形面积过小")
            cv2.fillPoly(target, [vertices], 1)
    removed = set(state["removed"])
    if any(type(i) is not int or not 0 <= i < len(boxes) for i in removed):
        raise ValueError("障碍框编号无效")
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if i not in removed:
            obstacle[
                max(0, int(y0) - 2) : min(h, math.ceil(y1) + 2),
                max(0, int(x0) - 2) : min(w, math.ceil(x1) + 2),
            ] = 1
    samples = state["scale_samples"]
    if not samples:
        raise ValueError("请标记至少一个站立人物的头顶和脚底作为身高参考")
    for x, y, height in samples:
        point([x, y])
        if not math.isfinite(height) or not 5 <= height <= h or y - height < 0:
            raise ValueError("参考身高无效")
    if state["spawn"] is None:
        raise ValueError("请选择出生点")
    x, y = point(state["spawn"])
    free = road & (1 - obstacle)
    samples_array = np.asarray(samples)
    nearest = np.argmin(np.sum((samples_array[:, :2] - [x, y]) ** 2, axis=1))
    height = float(samples_array[nearest, 2])
    radius = max(2, math.ceil(height * 0.28))
    if x - radius < 0 or x + radius >= w or y - height < 0:
        raise ValueError("出生点太靠近画面边缘，无法容纳人物")
    if not free[max(0, y - 2) : y + 1, x - radius : x + radius + 1].all():
        raise ValueError("出生点脚下空间不足：请选择更宽的道路空地，避开红框")
    if obstacle[int(y - height) : y + 1, x - radius : x + radius + 1].any():
        raise ValueError("出生点人物身体会覆盖障碍：请换一个空旷位置")
    return road, obstacle, free, height


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene", type=Path, required=True, help="Existing analysis output directory"
    )
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    root = args.scene.resolve()
    image_bytes = (root / "scene.jpg").read_bytes()
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("scene.jpg cannot be read")
    h, w = image.shape[:2]
    detections = json.loads((root / "detections.json").read_text(encoding="utf-8"))
    boxes = [x["box"] for x in detections]
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    source = json.loads((root / "source.json").read_text(encoding="utf-8"))
    saved = None
    existing = sorted(root.glob("manual_*/annotations.json"))
    if existing:
        previous = json.loads(existing[-1].read_text(encoding="utf-8"))
        if previous.get("scene_sha256") == image_hash and previous.get("boxes") == boxes:
            saved = previous["annotations"]
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, payload, content_type="application/json", status=200):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/scene.jpg":
                self.send(image_bytes, "image/jpeg")
            elif self.path == "/data":
                self.send({"width": w, "height": h, "boxes": boxes, "saved": saved})
            else:
                self.send({"error": "Not found"}, status=404)

        def do_POST(self):
            nonlocal saved
            if self.path != "/save":
                return self.send({"error": "Not found"}, status=404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000:
                    raise ValueError("请求大小无效")
                state = json.loads(self.rfile.read(length))
                road, obstacle, free, height = masks(state, (h, w), boxes)
                with lock:
                    dest = root / ("manual_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                    dest.mkdir()
                    metadata = {
                        "schema": 1,
                        "scene_sha256": image_hash,
                        "scene_size": [w, h],
                        "source": source,
                        "boxes": boxes,
                        "annotations": state,
                        "spawn_height": height,
                        "scope": "current_crop_only",
                        "live_enabled": False,
                    }
                    (dest / "annotations.json").write_text(
                        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    np.savez_compressed(
                        dest / "maps.npz",
                        road=road,
                        obstacle=obstacle,
                        foot_free=free,
                        scale_samples=np.asarray(state["scale_samples"], np.float32),
                    )
                    preview = image.copy()
                    preview[free > 0] = (
                        preview[free > 0] * 0.55 + np.array([40, 230, 40]) * 0.45
                    ).astype(np.uint8)
                    contours, _ = cv2.findContours(
                        obstacle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(preview, contours, -1, (20, 20, 240), 1)
                    x, y = map(int, state["spawn"])
                    cv2.rectangle(
                        preview,
                        (int(x - height * 0.28), int(y - height)),
                        (int(x + height * 0.28), y),
                        (255, 150, 0),
                        2,
                    )
                    if not cv2.imwrite(str(dest / "manual_review.jpg"), preview):
                        raise RuntimeError("预览保存失败")
                    saved = state
                self.send({"ok": True, "path": str(dest)})
            except Exception as exc:
                self.send({"ok": False, "error": str(exc)}, status=400)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"标注工具：http://127.0.0.1:{args.port}，当前街区 {w} x {h}；Ctrl+C 停止", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
