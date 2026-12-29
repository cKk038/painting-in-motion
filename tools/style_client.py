#!/usr/bin/env python3
"""Jetson Nano client, Python 3.6+ with the standard library only."""

import argparse
import io
import json
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def upload(path, prompt, seed):
    if path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("照片不能超过 10 MiB")
    boundary = uuid.uuid4().hex
    fields = dict(mode="img2img", style="guofeng", seed=str(seed), prompt=prompt)
    pieces = []
    for name, value in fields.items():
        pieces.append(
            (
                '--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n'
                % (boundary, name, value)
            ).encode()
        )
    pieces.extend(
        [
            (
                '--%s\r\nContent-Disposition: form-data; name="image_file"; filename="photo"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n" % boundary
            ).encode(),
            path.read_bytes(),
            ("\r\n--%s--\r\n" % boundary).encode(),
        ]
    )
    return b"".join(pieces), "multipart/form-data; boundary=" + boundary


def save_views(buf, names, targets):
    folder = targets[0].parent
    folder.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(io.BytesIO(buf)) as archive,
        tempfile.TemporaryDirectory(dir=str(folder)) as tmp,
    ):
        if sorted(archive.namelist()) != list(names):
            raise ValueError("需要正视图和侧视图两个文件")
        for name in names:
            info = archive.getinfo(name)
            if info.file_size > 4 * 1024 * 1024 or info.compress_type != zipfile.ZIP_STORED:
                raise ValueError("图片大小或压缩格式异常")
            png = archive.read(name)
            if not png.startswith(b"\x89PNG\r\n\x1a\n") or not png.endswith(b"IEND\xaeB`\x82"):
                raise ValueError("PNG 数据异常")
            (Path(tmp) / name).write_bytes(png)
        for name, path in zip(names, targets):
            (Path(tmp) / name).replace(path)


def main():
    p = argparse.ArgumentParser(description="上传照片生成宋画风格人物，断网后可按编号取回")
    p.add_argument("photo", nargs="?", type=Path)
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("result"),
        help="输出目录，或以 .png 结尾的文件名前缀",
    )
    p.add_argument("--health", action="store_true")
    p.add_argument("--resume", help="已有的请求编号")
    p.add_argument("--prompt", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config" / "device.json",
    )
    a = p.parse_args()
    if sum([a.health, bool(a.photo), bool(a.resume)]) != 1:
        p.error("请选择一张照片、--health 或 --resume")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    url = cfg["url"].rstrip("/")
    if not re.fullmatch(r"https://[a-zA-Z0-9.-]+", url) and url != "http://127.0.0.1:8018":
        raise ValueError("设备配置需要 HTTPS 地址")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
        if url.startswith("http://127.")
        else urllib.request.build_opener(NoRedirect)
    )
    headers = {"Authorization": "Bearer " + cfg["token"], "User-Agent": "JetsonFlux/1.0"}

    def request(route, data=None, extra=None):
        req = urllib.request.Request(url + route, data=data, headers=dict(headers, **(extra or {})))
        with opener.open(req, timeout=45) as r:
            return r.status, r.read(8 * 1024 * 1024)

    if a.health:
        state = json.loads(request("/health")[1].decode())
        if (
            state.get("outputs") != ["front.png", "side.png"]
            or state.get("status") != "ok"
            or state.get("model") != "FLUX.2-klein-4B"
        ):
            raise ValueError("当前地址未返回预期的 FLUX 健康检查")
        print("服务可用", state)
        return
    names = ("front.png", "side.png")
    if a.output.suffix.lower() == ".png":
        targets = [a.output.with_name(a.output.stem + "_" + name) for name in names]
    else:
        targets = [a.output / name for name in names]
    if a.photo and any(a.photo.resolve() == path.resolve() for path in targets):
        raise ValueError("请使用不同的输入和输出文件名")
    key = a.resume or uuid.uuid4().hex
    if not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("任务编号无效")
    print("任务编号", key, flush=True)
    print("断线取图命令：python3 nano.py --resume " + key, flush=True)
    pending = bool(a.photo)
    if pending:
        data, ctype = upload(a.photo, a.prompt, a.seed)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            if pending:
                status, buf = request(
                    "/pipeline",
                    data,
                    {"Content-Type": ctype, "Prefer": "respond-async", "X-Request-ID": key},
                )
                pending = False
            else:
                status, buf = request("/jobs/" + key)
            if status == 200:
                try:
                    save_views(buf, names, targets)
                except (OSError, zipfile.BadZipFile) as exc:
                    raise ValueError("双视图结果读取或保存失败 " + str(exc))
                print("已保存", *targets)
                return
            if status != 202 or json.loads(buf.decode()).get("id") != key:
                raise ValueError("响应异常，检查隧道地址和服务状态")
        except urllib.error.HTTPError as exc:
            if exc.code not in (502, 503, 504):
                raise ValueError(
                    str(exc.code)
                    + " "
                    + {
                        401: "设备密钥无效",
                        404: "地址错误、服务重启或任务过期",
                        422: "请检查图片尺寸、格式及参数",
                        429: "队列已满，稍后再试",
                        500: "生成失败，请查服务日志",
                    }.get(exc.code, "请求失败")
                )
            print("网关暂时不可用，正在重试", flush=True)
            time.sleep(5)
        except (urllib.error.URLError, OSError) as exc:
            print("网络异常，使用相同编号重试", type(exc).__name__, flush=True)
            time.sleep(5)
        time.sleep(2)
    raise ValueError("等待超时，请用 --resume 取回")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
