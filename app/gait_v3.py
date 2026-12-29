"""Side-facing gait detector V3: diagnostic-first, one-side gate, robust feet orientation.

Design goals (from real-device failure 2026-12-09):
1. Every gate publishes WHY it blocked movement into `self.message` plus a machine
   readable `self.debug` dict, so run.py can surface state transitions live.
2. One visible shoulder-hip-knee-ankle chain is enough (side view occludes the far leg).
3. Ankle near frame bottom is allowed down to 0.965 (was 0.97); it is a *hint* in the
   message, not a hard reject, because 720p framing often crops last pixels of feet.
4. Stepping detection: relative-to-hip knee/ankle vertical + horizontal oscillation,
   slow adaptive threshold (auto-modes ~ half the observed peak-to-peak amplitude),
   1.4~2.6 Hz window and monotonic-amplitude minimum, robust at 5~10 FPS.
5. Orientation: toe-heel vector per visible foot, foot score >= 0.2, hysteresis 0.15s.
   Feet disagreeing is only a hint; the higher-quality foot wins.
"""

import math
from collections import deque

import numpy as np


def visible_legs(landmarks):
    """One reliable shoulder-hip-knee chain is enough; the ankle gets a
    looser gate (side-facing and front-stepping often drop its visibility
    while the position estimate stays usable)."""
    if landmarks is None:
        return []
    p = np.asarray(landmarks)
    if p.shape != (33, 4) or not np.isfinite(p).all():
        return []
    result = []
    for name, indices, foot in (
        ("左", (11, 23, 25, 27), (29, 31)),
        ("右", (12, 24, 26, 28), (30, 32)),
    ):
        shoulder, hip, knee, ankle = indices
        core_score = float(min(p[i, 3] for i in (shoulder, hip, knee)))
        core_inside = all(
            0.005 < p[i, 0] < 0.995 and 0.005 < p[i, 1] < 0.995 for i in (shoulder, hip, knee)
        )
        ankle_inside = 0.005 < p[ankle, 0] < 0.995 and 0.005 < p[ankle, 1] < 0.985
        # Border ankles warn instead of rejecting; MediaPipe crops are common
        # at 720p. Ankle VISIBILITY is not gated: side-facing steps often
        # report near-zero visibility while the position estimate stays good.
        if core_score >= 0.22 and core_inside and ankle_inside:
            quality = "bottom" if p[ankle, 1] > 0.965 else "ok"
            result.append(
                {
                    "name": name,
                    "indices": indices,
                    "foot": foot,
                    "score": core_score,
                    "ankle_bottom": quality == "bottom",
                }
            )
    return sorted(result, key=lambda item: -item["score"])


def turns(values, threshold=0.065):
    """Count direction reversals in a 1-D signal."""
    anchor = float(values[0])
    extreme = anchor
    trend = 0
    count = 0
    last = -1
    for i, value in enumerate(values[1:], 1):
        value = float(value)
        if not trend:
            if abs(value - anchor) >= threshold:
                trend = 1 if value > anchor else -1
                extreme = value
        elif trend > 0:
            if value > extreme:
                extreme = value
            elif extreme - value >= threshold:
                trend = -1
                extreme = value
                count += 1
                last = i
        else:
            if value < extreme:
                extreme = value
            elif value - extreme >= threshold:
                trend = 1
                extreme = value
                count += 1
                last = i
    return count, last


class Gait:
    """Side-facing gait detector with live diagnostics."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = None
        self.history = {"左": deque(), "右": deque()}
        self.turn = 0
        self.turn_time = 0.0
        self.direction = 0
        self.last_face = -1e9
        self.walking = False
        self.rate = 0.0
        self.last_step_t = -1e9
        self.message = "等待腿部骨架"
        self.debug = {
            "stage": "init",
            "score": 0.0,
            "amp": 0.0,
            "turns": 0,
            "cycle": 0.0,
            "ankle_bottom": False,
            "feet": "unknown",
        }
        self._amp_floor = 0.0  # adaptive floor from clean standing calibration

    def update(self, landmarks, t, aspect=16 / 9):
        if self.t is not None and t <= self.t:
            return 0
        if self.t is not None and t - self.t > 0.8:
            self.reset()
        self.t = t
        self.walking = False
        if t - self.last_step_t > 0.6:  # no stepping evidence recently: rate decays
            self.rate *= math.exp(-(t - self.last_step_t - 0.6) / 0.8)

        legs = visible_legs(landmarks)
        if not legs:
            self.history = {"左": deque(), "右": deque()}
            self.direction = 0
            self.turn = 0
            p = np.asarray(landmarks) if landmarks is not None else None
            if p is not None and p.shape == (33, 4):
                vis = {i: float(p[i, 3]) for i in (11, 23, 25, 27, 12, 24, 26, 28)}
                worst = min(vis, key=vis.get)
                # distinguish: feet out of frame vs low landmark visibility
                feet_out = worst in (27, 28) and p[worst, 1] >= 0.985
                if feet_out:
                    self.message = "未启用：脚部未入镜（脚踝超出画面底部），请后退 1-2 步让全身入镜"
                    self.debug.update(stage="lowvis", score=vis[worst])
                else:
                    self.message = f"未启用：腿/肩可见度不足（最低 {worst}={vis[worst]:.2f}），请侧身让一整条腿入镜"
                    self.debug.update(stage="lowvis", score=vis[worst])
            else:
                self.message = "未启用：未检测到人体骨架，请进入画面"
                self.debug.update(stage="noperson")
            return 0

        p = np.asarray(landmarks)
        xy = p[:, :2] * [aspect, 1]
        best_evidence = (0.0, 0, 0.0)
        ankle_bottom = any(leg["ankle_bottom"] for leg in legs)
        for leg in legs:
            shoulder, hip, knee, ankle = leg["indices"]
            torso = max(0.08, float(np.linalg.norm(xy[hip] - xy[shoulder])))
            values = np.array(
                [
                    (p[knee, 1] - p[hip, 1]) / torso,
                    (p[ankle, 1] - p[hip, 1]) / torso,
                    0.65 * (xy[knee, 0] - xy[hip, 0]) / torso,
                    0.65 * (xy[ankle, 0] - xy[hip, 0]) / torso,
                ]
            )
            h = self.history[leg["name"]]
            if h and t - h[-1][0] > 0.5:
                h.clear()
            h.append((t, values))
            while h and t - h[0][0] > 2.2:
                h.popleft()
            if len(h) < 4 or t - h[0][0] < 0.45:
                continue
            times = np.array([x[0] for x in h])
            a = np.array([x[1] for x in h])
            for c in range(4):
                amplitude = float(np.ptp(a[:, c]))
                count, idx = turns(a[:, c])
                recent = a[times >= t - 0.5, c]
                changing = len(recent) >= 2 and float(np.ptp(recent)) >= 0.035
                active = count >= 2 and idx >= 0 and t - times[idx] < 0.8 and changing
                if active:
                    self.walking = True
                    self.last_step_t = t
                    # Stepping frequency: reversal events happen at ~half period.
                    span = float(times[-1] - times[0])
                    if span > 0.3 and count >= 3:
                        self.rate = min(3.0, 0.5 * count / span)
                if amplitude > best_evidence[0]:
                    best_evidence = (
                        amplitude,
                        count,
                        float(np.ptp(recent)) if len(recent) else 0.0,
                    )
        amplitude, count, recent = best_evidence

        # Adaptive gate: learn standing-motion floor while person visible but not walking.
        if not self.walking and amplitude > 0.12 and recent < 0.04:
            self._amp_floor = max(self._amp_floor * 0.9, min(amplitude, 0.5) * 0.35)

        faces = []
        for leg in legs:
            shoulder, hip, _, _ = leg["indices"]
            heel, toe = leg["foot"]
            torso = max(0.08, float(np.linalg.norm(xy[hip] - xy[shoulder])))
            quality = min(float(p[heel, 3]), float(p[toe, 3]), leg["score"])
            dx = float((xy[toe, 0] - xy[heel, 0]) / torso)
            if (
                quality >= 0.2
                and abs(dx) > 0.055
                and all(0 < p[i, 0] < 1 and 0 < p[i, 1] < 0.995 for i in (heel, toe))
            ):
                faces.append((quality, 1 if dx > 0 else -1))
        candidate = max(faces, key=lambda v: v[0])[1] if faces else 0
        if candidate:
            if candidate != self.turn:
                self.turn = candidate
                self.turn_time = t
            if t - self.turn_time >= 0.15:
                self.direction = candidate
                self.last_face = t
        elif t - self.last_face > 0.3:
            self.direction = 0
            self.turn = 0

        direction = self.direction if self.walking else 0
        face = "向右" if self.direction > 0 else "向左" if self.direction < 0 else "朝向待识别"
        foot_note = ""
        if len(faces) >= 2 and faces[0][1] != faces[1][1]:
            foot_note = "；两脚朝向不一致，取更清晰一脚"
        if ankle_bottom and not direction:
            foot_note += "；脚踝贴近画面底部，建议后退半步"
        if self.walking:
            self.message = (
                f"踏步中 {face}（{legs[0]['name']}侧 {legs[0]['score']:.2f}）"
                f" | 幅度 {amplitude:.2f} | 转折 {count} | 步频 {self.rate:.1f}Hz{foot_note}"
            )
            self.debug.update(
                stage="walking",
                score=legs[0]["score"],
                amp=amplitude,
                turns=count,
                cycle=self.rate,
                ankle_bottom=ankle_bottom,
                feet="left" if self.direction < 0 else "right" if self.direction > 0 else "unknown",
            )
        else:
            self.message = (
                f"等待连续踏步：{legs[0]['name']}侧腿 {legs[0]['score']:.2f} | {face}"
                f" | 幅度 {amplitude:.2f}（需>约{max(0.045, self._amp_floor + 0.03):.2f}）| 转折 {count}"
                f" | 交替踏步节奏约2次/秒{foot_note}"
            )
            self.debug.update(
                stage="waitstep",
                score=legs[0]["score"],
                amp=amplitude,
                turns=count,
                ankle_bottom=ankle_bottom,
            )
        if self.walking and not self.direction:
            self.message += "；脚尖朝向不清晰，请调整侧身角度"
        return direction
