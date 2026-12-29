"""合成关节点检查，运行时不依赖摄像头或 MediaPipe。"""

import unittest

import cv2
import numpy as np

from gait_v3 import Gait
from live_person import Entry, extract, geometry, reach
from test_gait_v3 import pose


def sample():
    p = np.zeros((33, 4))
    p[:, 3] = 1.0
    p[0, :2] = (100, 36)
    mask = np.zeros((300, 200), np.float32)
    cv2.circle(mask, (100, 36), 20, 1, -1)
    cv2.rectangle(mask, (76, 51), (124, 153), 1, -1)
    for j, sign in enumerate((1, -1)):
        for i, x, y in [
            (11, 23, 66),
            (13, 40, 104),
            (15, 54, 143),
            (23, 13, 145),
            (25, 14, 201),
            (27, 16, 259),
            (31, 19, 271),
        ]:
            p[i + j, :2] = (100 + sign * x, y)
        for chain in ([11, 13, 15], [23, 25, 27, 31]):
            cv2.polylines(mask, [p[np.array(chain) + j, :2].astype(np.int32)], False, 1, 16)
    mask[20:25, 10:20] = 1.0
    p[:, :2] /= (200, 300)
    return np.full((300, 200, 3), [192, 55, 39], np.uint8), mask, p


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.rgb, self.mask, self.p = sample()
        self.entry = Entry()

    def tick(self, t):
        return self.entry.update(self.rgb, self.mask, self.p, t)

    def enroll(self):
        for i in range(7):
            self.assertIsNone(self.tick(0.1 * i))
        snap = self.tick(0.7)
        self.assertIsNotNone(snap, self.entry.note)
        return snap

    def test_only_subject_and_no_rectangle(self):
        rgba, p = extract(self.rgb, self.mask, geometry(self.p, 200, 300))
        self.assertLess(rgba.shape[1], 150)
        self.assertEqual(rgba[0, 0, 3], 0)
        self.assertEqual(rgba[round(p[0, 1]), round(p[0, 0]), 3], 255)

    def test_wrist_reach_preserves_lengths(self):
        bones = np.array([[0.0, 30.0], [24.0, 0.0]])
        for wrist in (np.array([23.0, 13.0]), np.array([200.0, -80.0]), np.zeros(2)):
            result = reach(bones, wrist)
            np.testing.assert_allclose(np.linalg.norm(result, axis=1), [30, 24])
            if wrist[0] == 23:
                np.testing.assert_allclose(result.sum(0), wrist)

    def test_side_view_with_occluded_far_arm(self):
        rig, _, _ = self.enroll()
        self.p[[12, 14, 16, 24], 3] = 0.08
        for t in range(1, 6):
            self.assertIs(self.tick(t)[0], rig)
            self.assertTrue(self.entry.side_on)

    def test_refuse_partial_or_crossed_and_no_mask(self):
        for index in (0, 15, 27):
            old = self.p[index, 1]
            self.p[index, 1] = 1.1
            self.assertIsNone(self.tick(0))
            self.assertIsNone(self.tick(1))
            self.p[index, 1] = old
        self.mask = None
        self.assertIsNone(self.tick(2))
        self.assertIsNone(self.tick(3))
        self.p[15, 0] = 0.2
        self.assertIsNone(self.tick(4))
        self.assertIsNone(self.tick(5))

    def test_arm_motion_and_stable_feet(self):
        rig, rest, z = self.enroll()
        before = rig.render(rest, z, 0, False, 1)
        self.p[13, :2] = (0.78, 0.22)
        self.p[15, :2] = (0.78, 0.07)
        for i in range(10):
            _, arms, depth = self.tick(0.8 + i * 0.1)
        np.testing.assert_allclose(arms[1], rest[1], atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(arms, axis=2), np.linalg.norm(rest, axis=2))
        self.assertLess(arms[0, 1, 1], -15)
        self.assertGreater(arms[0, 0, 0], 15)
        after = rig.render(arms, depth, 0, False, 1)
        self.assertEqual(before["nominal"], after["nominal"])
        for item in (before, after):
            self.assertEqual(item["anchor"][1], item["image"].height)
        self.p[15, 3] = 0.01
        np.testing.assert_allclose(self.tick(1.8)[1], arms)
        for i in range(12):
            snap = self.tick(2.2 + i * 0.1)
        np.testing.assert_allclose(snap[1], rest, atol=0.01)

    def test_exit_reentry_and_style_once(self):
        calls = []
        self.entry = Entry(lambda rgba: calls.append(rgba.shape) or rgba)
        rig, _, _ = self.enroll()
        self.mask = None
        self.assertIs(self.tick(1.0)[0], rig)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(self.entry.update(self.rgb, None, None, 4.1))
        self.assertIsNone(self.entry.rig)
        self.mask = sample()[1]
        self.tick(5.0)
        self.assertIsNot(self.tick(6.0)[0], rig)
        self.assertEqual(len(calls), 2)

    def test_oblique_step_and_shoulder_jitter(self):
        self.enroll()
        self.assertFalse(self.entry.step_ready)
        for sign in (-1, 1):
            gait = Gait()
            outputs = []
            for i in range(42):
                t = 1 + i * 0.1 + 6 * (sign + 1)
                ratio = 0.58 if i % 4 == 3 else 0.46
                self.p = pose(t, direction=sign, moving=i < 30)
                self.p[11:13, 0] = 0.5 + np.array([1, -1]) * ratio * 0.25 * 300 / 400
                self.tick(t)
                self.assertTrue(self.entry.step_ready)
                outputs.append(gait.update(self.p if self.entry.step_ready else None, t, 200 / 300))
            self.assertIn(sign, outputs[:13])
            self.assertNotIn(-sign, outputs)
            self.assertEqual(outputs[-4:], [0] * 4)
        self.p = sample()[2]
        self.tick(t + 0.4)
        self.assertFalse(self.entry.step_ready)

    def test_step_and_arm_independence(self):
        self.enroll()
        self.assertFalse(self.entry.side_on)
        gait = Gait()
        directions = []
        for i in range(36):
            t = 0.8 + i * 0.15
            self.p[11:13, 0] = (0.51, 0.49)
            self.p[23:] = pose(t)[23:]
            self.p[15, 1] = 0.12 if i % 6 < 3 else 0.48
            rig, arms, depth = self.tick(t)
            self.assertTrue(self.entry.side_on)
            direction = gait.update(self.p if self.entry.step_ready else None, t)
            directions.append(direction)
            self.assertTrue(
                rig.render(arms, depth, t, direction != 0, direction)["image"].getbbox()
            )
        self.assertIn(1, directions)
        self.assertNotIn(-1, directions)
