#!/usr/bin/env python3
"""Generate a 10s random-motion skeletal animation video from one persona image.

Usage (on Jetson): python3 make_motion_video.py input.png out.mp4
- Skeleton via MediaPipe Pose (falls back to proportion heuristic)
- Random walk script: left/right/idle segments with varying pace
- H.264 mp4 via ffmpeg rawvideo pipe (browser-playable)
No painting compositing; plain silk background, centered figure.
"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from layered import build_layers, render_frame
from prepare_persona import ensure_alpha, prepare

FPS = 24
DUR = 10.0
W, H = 640, 480
SILK = (232, 222, 200)


def random_script(rng):
    """List of (duration, direction) with direction -1/0/+1 (idle/left/right)."""
    segs = []
    t = 0.0
    while t < DUR:
        d = float(rng.uniform(1.2, 2.6))
        direction = int(rng.choice([-1, 0, 1], p=[0.38, 0.24, 0.38]))
        segs.append((d, direction))
        t += d
    return segs


def main():
    src, out = sys.argv[1], sys.argv[2]
    img = Image.open(src).convert("RGBA")
    # cap size for realtime MLS on CPU
    if img.height > 480:
        img = img.resize((int(img.width * 480 / img.height), 480), Image.Resampling.LANCZOS)
    data = prepare(img, side="left", use_pose=True)
    skeleton = data["skeleton"]
    W0, H0 = data["size"]
    rgba = ensure_alpha(img)
    # LAYERED_V1: rigid head+torso (identity preserved), limbs swing gently
    layers, size = build_layers(rgba, skeleton)
    print("layers:", list(layers.keys()), "image", W0, "x", H0)

    rng = np.random.default_rng(int(Path(src).stat().st_size) % 2**31)
    script = random_script(rng)
    scale = (H * 0.72) / H0
    fw, fh = int(W0 * scale), int(H0 * scale)

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        out,
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    phase = 0.0
    idle_t = 0.0
    seg_i, seg_left = 0, script[0][0]
    speed = 0.0
    for f in range(int(FPS * DUR)):
        # advance current segment
        while seg_left <= 0 and seg_i < len(script) - 1:
            seg_i += 1
            seg_left += script[seg_i][0]
        direction = script[seg_i][1]
        seg_left -= 1.0 / FPS
        # ease travel speed toward segment intent
        target = 90.0 if direction else 0.0  # px/s on canvas
        speed += (target - speed) * 0.12
        walking = speed > 8.0
        if walking:
            stride = fh * 0.17
            phase += (1.0 / FPS) * (speed / stride) * math.pi
        else:
            idle_t += 1.0 / FPS
        arr = render_frame(layers, size, phase=phase, walking=walking, t=idle_t)
        fig = Image.fromarray(arr).resize((fw, fh), Image.Resampling.LANCZOS)
        frame = Image.new("RGB", (W, H), SILK)
        # face travel direction: left view already faces left; mirror for right
        if direction > 0:
            fig = fig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        frame.paste(fig, ((W - fw) // 2, H - fh - 40), fig)
        proc.stdin.write(np.asarray(frame).tobytes())
    proc.stdin.close()
    proc.wait()
    print("video written:", out)


if __name__ == "__main__":
    main()
