import json
import unittest
from pathlib import Path

import numpy as np

from core import Gait, Scene, Walker, erode_rect

ROOT = Path(__file__).resolve().parents[1] / "app"


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene(json.loads((ROOT / "annotations.json").read_text(encoding="utf8")))

    def test_actual_map_connected(self):
        self.assertEqual(self.scene.span, [68, 1194])
        self.assertAlmostEqual(self.scene.height, 35.1140782898)

    def test_actual_walk_both_directions(self):
        w = Walker(self.scene)
        for direction, target in [(1, 1194), (-1, 68)]:
            for _ in range(2200):
                before = w.pos.copy()
                w.update(direction, 1 / 30)
                self.assertTrue(self.scene.clear(before, w.pos))
            self.assertAlmostEqual(w.pos[0], target)
            self.assertTrue(w.blocked)

    def test_stop_and_resume(self):
        w = Walker(self.scene)
        for _ in range(60):
            w.update(1, 1 / 30)
        before = w.pos.copy()
        for _ in range(60):
            w.update(0, 1 / 30)
        self.assertLess(np.linalg.norm(w.pos - before), 10)
        self.assertEqual(w.speed, 0)
        for _ in range(30):
            w.update(1, 1 / 30)
        self.assertGreater(w.pos[0], before[0])

    def test_erode(self):
        a = np.ones((9, 9), bool)
        a[4, 4] = False
        v = erode_rect(a, 1, 1)
        self.assertFalse(v[3:6, 3:6].any())
        self.assertFalse(v[0].any())
        self.assertTrue(v[1, 1])

    def landmarks(self, phase=0, direction=1):
        p = np.zeros((33, 4))
        p[:, 3] = 0.99
        p[:, 0] = 0.5
        p[[11, 12], 1] = 0.3
        p[[23, 24], 1] = 0.55
        p[[25, 26], 1] = 0.7
        p[[27, 28], 1] = 0.9
        p[25, 1] += 0.04 * phase
        p[26, 1] -= 0.04 * phase
        p[27, 1] += 0.04 * phase
        p[28, 1] -= 0.04 * phase
        p[[29, 30], 0] = 0.49
        p[[31, 32], 0] = 0.49 + 0.04 * direction
        return p

    def test_standing_does_not_walk(self):
        g = Gait()
        for i in range(80):
            self.assertEqual(g.update(self.landmarks(), i * 0.05), 0)

    def test_alternating_legs_both_directions(self):
        for d in [-1, 1]:
            g = Gait()
            outputs = []
            for i in range(80):
                outputs.append(
                    g.update(self.landmarks(np.sin(i * 0.05 * 2 * np.pi * 2), d), i * 0.05)
                )
            self.assertIn(d, outputs)
            self.assertNotIn(-d, outputs)
            self.assertEqual(g.update(None, 4.1), 0)

    def test_stale_gap_requires_new_gait(self):
        g = Gait()
        for i in range(80):
            g.update(self.landmarks(np.sin(i * 0.5)), i * 0.05)
        self.assertEqual(g.update(self.landmarks(), 10), 0)
        self.assertEqual(g.update(self.landmarks(), 10), 0)


if __name__ == "__main__":
    unittest.main()
