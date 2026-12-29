"""Record the scroll and the skeleton camera preview over SSH on Windows."""

import http.client
import json
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

root = Path(__file__).resolve().parents[1] / "recordings"

clock = time.monotonic
fps = 20

port = 0
latest = {}


def fetch(name, delay):
    while True:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            c.request("GET", "/" + name)
            r = c.getresponse()
            data = r.read()
            if r.status == 200:
                obj = (
                    json.loads(data)
                    if name == "status"
                    else cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                )
                if obj is not None:
                    latest[name] = (clock(), obj)
        except (OSError, http.client.HTTPException, ValueError, cv2.error):
            time.sleep(0.25)
        finally:
            c.close()
        time.sleep(delay)


def layout():
    im = Image.new("RGB", (1920, 1080), "#1d2421")
    d = ImageDraw.Draw(im)

    def label(x, y, text, size, color="#eee2c6", font="msyh.ttc"):
        d.text(
            (x, y),
            text,
            font=ImageFont.truetype("C:/Windows/Fonts/" + font, size),
            fill=color,
            anchor="lm",
        )

    gold = "#c6a975"
    d.rounded_rectangle((55, 43, 126, 115), 5, "#a43f2d")
    label(63, 79, "入画", 28, "#fff0ce", "simkai.ttf")
    label(149, 81, "人在画中游", 68, font="simkai.ttf")
    label(545, 87, "《清明上河图》体感交互展示", 32, gold)
    label(1632, 85, "人工智能实践课程", 28, gold)
    d.line((56, 150, 1864, 150), gold, 2)
    for x, y, w, h in [(56, 212, 1296, 729), (1400, 280, 464, 261)]:
        d.rectangle((x - 5, y - 5, x + w + 4, y + h + 4), outline=gold, width=2)
    label(1400, 228, "现场镜头", 34)
    d.ellipse((1839, 217, 1857, 235), fill="#c96a4c")
    label(1400, 611, "交互状态", 26, gold)
    d.line((1400, 743, 1864, 743), "#596257")
    label(1400, 807, "原地踏步", 30)
    label(1580, 807, "控制画中行走", 28, gold)
    label(1400, 884, "抬手挥臂", 30)
    label(1580, 884, "驱动画中手臂", 28, gold)
    label(56, 1004, "画卷实景", 29, gold)
    label(231, 1004, "行人与车马沿街穿行，近处人物遮挡远景", 26, "#c8cabc")
    return im


base = layout()
states = {}


def compose():
    snap = latest.copy()
    if len(snap) < 3 or any(clock() - v[0] > 2 for v in snap.values()):
        return None
    s = snap["status"][1]
    status = (
        "摄像头重连中"
        if s.get("error")
        else dict(
            ready="已入画", pending="正在生成古画形象", failed="等待重新开卷", original="真人互动"
        ).get(s.get("scroll"), "等待展开画卷" if s.get("subject") else "等待人物入镜")
    )
    if status not in states:
        im = base.copy()
        ImageDraw.Draw(im).text(
            (1400, 675),
            status,
            font=ImageFont.truetype("C:/Windows/Fonts/simkai.ttf", 48),
            fill="#f2e4c6",
            anchor="lm",
        )
        states[status] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    out = states[status].copy()
    for name, x, y, w, h in [
        ("frame.jpg", 56, 212, 1296, 729),
        ("camera.jpg", 1400, 280, 464, 261),
    ]:
        a = snap[name][1]
        scale = min(w / a.shape[1], h / a.shape[0])
        W, H = round(a.shape[1] * scale), round(a.shape[0] * scale)
        x += (w - W) // 2
        y += (h - H) // 2
        out[y : y + H, x : x + W] = cv2.resize(a, (W, H))
    return out


class Clip:
    def __init__(self, test=False):
        self.path = root / (
            ("双画面预录" if test else "人在画中游") + time.strftime("_%Y%m%d_%H%M%S") + ".mp4"
        )
        self.file = av.open(str(self.path), "w", options={"movflags": "+faststart"})
        self.stream = self.file.add_stream("libx264", rate=fps)
        self.stream.width, self.stream.height = 1920, 1080
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "17", "preset": "veryfast", "tune": "zerolatency"}
        self.start = clock()
        self.n = 0

    def push(self, img):
        target = round((clock() - self.start) * fps)
        if target < self.n:
            return
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        frame.pts = target
        for packet in self.stream.encode(frame):
            self.file.mux(packet)
        self.n = target + 1

    def close(self):
        for packet in self.stream.encode():
            self.file.mux(packet)
        self.file.close()
        return self.path


def gui():
    win = tk.Tk()
    win.title("人在画中游  ·  课程录制")
    win.configure(bg="#1d2421")
    w = min(1120, win.winfo_screenwidth() - 80, int((win.winfo_screenheight() - 190) * 16 / 9))
    pic = tk.Label(win, bg="#1d2421")
    pic.pack()
    msg = tk.StringVar(value="正在连接 Jetson…")
    tk.Label(win, textvariable=msg, bg="#1d2421", fg="white", font=("Microsoft YaHei", 12)).pack()
    bar = tk.Frame(win, bg="#1d2421")
    bar.pack(pady=10)
    clip = None
    armed = False

    def stop():
        nonlocal clip, armed
        armed = False
        if clip:
            msg.set("已保存  " + clip.close().name)
            clip = None
        else:
            msg.set("已取消等待")

    def start(auto=False):
        nonlocal clip, armed
        if clip:
            return
        if compose() is None:
            msg.set("等待两路视频连接")
            return
        armed = auto
        if auto:
            msg.set("等待在 Jetson 上点击展开画卷，开始生成后自动录制 45 秒")
        else:
            clip = Clip()

    def tick():
        im = compose()
        if im is None:
            if clip:
                stop()
            msg.set(
                "视频流中断，等待连接…"
                if ssh.poll() is None
                else "SSH 连接已断开，请重新打开录制工具"
            )
        else:
            if msg.get().startswith(("正在连接", "视频流中断", "等待两路")):
                msg.set("双画面已连接，可开始录制")
            if armed and latest["status"][1].get("scroll") == "pending":
                start()
            if clip:
                clip.push(im)
                t = clock() - clip.start
                msg.set(f"●  录制中   {t:.1f} / 45 秒")
                if t >= 45:
                    stop()
            pic.img = ImageTk.PhotoImage(
                Image.fromarray(cv2.cvtColor(cv2.resize(im, (w, w * 9 // 16)), cv2.COLOR_BGR2RGB))
            )
            pic.configure(image=pic.img)
        win.after(25, tick)

    def quitwin():
        if clip:
            stop()
        win.destroy()

    import os

    for title, fn in [
        ("立即录制", start),
        ("开卷时自动录制", lambda: start(True)),
        ("停止并保存", stop),
        ("打开视频目录", lambda: os.startfile(root)),
    ]:
        tk.Button(
            bar,
            text=title,
            command=fn,
            font=("Microsoft YaHei", 11),
            bg="#e4d4b5",
            relief="flat",
            padx=16,
        ).pack(side="left", padx=6)
    win.protocol("WM_DELETE_WINDOW", quitwin)
    tick()
    win.mainloop()


def main():
    global port, ssh
    root.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ssh = subprocess.Popen(
        [
            "ssh.exe",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=10",
            "-L",
            f"127.0.0.1:{port}:127.0.0.1:8767",
            "jetson",
        ],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    try:
        for name, delay in [("frame.jpg", 0.035), ("camera.jpg", 0.045), ("status", 0.3)]:
            threading.Thread(target=fetch, args=(name, delay), daemon=True).start()
        if "--sample" in sys.argv:
            until = clock() + 25
            while compose() is None and clock() < until:
                time.sleep(0.1)
            if compose() is None:
                raise RuntimeError("No video")
            c = Clip(True)
            while clock() - c.start < 12:
                im = compose()
                if im is None:
                    break
                c.push(im)
                time.sleep(0.028)
            print(c.close())
        else:
            gui()
    finally:
        ssh.terminate()


if __name__ == "__main__":
    main()
