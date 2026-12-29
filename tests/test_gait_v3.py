import unittest

import numpy as np

from gait_v3 import Gait, visible_legs


def pose(t=0, direction=1, moving=True, amp=1.0):
    """Synthetic side-facing pose: standing at x .5, feet point along `direction`."""
    p = np.zeros((33, 4))
    p[:, 0] = 0.5
    p[:, 1] = 0.1
    p[:, 3] = 0.99
    p[[11, 12], 1] = 0.30
    p[[23, 24], 1] = 0.55
    p[[25, 26], 1] = 0.72
    p[[27, 28], 1] = 0.90
    phase = np.sin(t * 2 * np.pi * 1.4) if moving else 0
    p[25, 1] += 0.03 * amp * phase
    p[27, 1] += 0.025 * amp * phase
    p[26, 1] -= 0.03 * amp * phase
    p[28, 1] -= 0.025 * amp * phase
    p[[29, 30], 1] = 0.93
    p[[31, 32], 1] = 0.93
    p[[29, 30], 0] = 0.49
    p[[31, 32], 0] = 0.49 + 0.04 * direction
    return p


class Tests(unittest.TestCase):
    def test_single_side_low_fps(self):
        for direction in (-1, 1):
            g = Gait()
            outputs = []
            for i in range(35):
                p = pose(i * 0.17, direction)
                p[[12, 24, 26, 28, 30, 32], 3] = 0.05
                outputs.append(g.update(p, i * 0.17))
            self.assertIn(direction, outputs)
            self.assertNotIn(-direction, outputs)

    def test_both_sides(self):
        g = Gait()
        self.assertIn(1, [g.update(pose(i * 0.17), i * 0.17) for i in range(35)])

    def test_standing_noise(self):
        g = Gait()
        rng = np.random.default_rng(5)
        for i in range(50):
            p = pose(moving=False)
            p[:, :2] += rng.uniform(-0.001, 0.001, (33, 2))
            self.assertEqual(g.update(p, i * 0.17), 0)

    def test_whole_body_translation(self):
        g = Gait()
        for i in range(50):
            p = pose(moving=False)
            p[:, 0] += 0.02 * np.sin(i * 0.6)
            self.assertEqual(g.update(p, i * 0.17), 0)

    def test_missing_feet_below_frame(self):
        p = pose()
        p[[27, 28], 1] = 1.01
        self.assertFalse(visible_legs(p))
        self.assertEqual(Gait().update(p, 0), 0)

    def test_ankle_near_bottom_now_allowed_with_hint(self):
        p = pose()
        p[27, 1] = 0.975  # inside frame, very close to bottom
        legs = visible_legs(p)
        self.assertTrue(legs)
        self.assertTrue(legs[0]["ankle_bottom"])

    def test_head_border_not_motion_gate(self):
        p = pose()
        p[0, 1] = -0.02
        self.assertEqual(len(visible_legs(p)), 2)

    def test_stops_after_standing(self):
        g = Gait()
        for i in range(30):
            g.update(pose(i * 0.17), i * 0.17)
        outputs = [g.update(pose(moving=False), 5.1 + i * 0.17) for i in range(8)]
        self.assertTrue(all(x == 0 for x in outputs[-3:]))

    def test_gap_and_duplicate(self):
        g = Gait()
        for i in range(30):
            g.update(pose(i * 0.17), i * 0.17)
        self.assertEqual(g.update(pose(8), 8), 0)
        self.assertEqual(g.update(pose(8), 8), 0)

    def test_low_visibility_diagnostic(self):
        g = Gait()
        p = pose()
        p[25, 3] = 0.1  # both knees below the core gate -> lowvis
        p[26, 3] = 0.1
        out = g.update(p, 0)
        self.assertEqual(out, 0)
        self.assertIn("可见度", g.message)
        self.assertEqual(g.debug["stage"], "lowvis")

    def test_no_person_diagnostic(self):
        g = Gait()
        self.assertEqual(g.update(None, 0), 0)
        self.assertEqual(g.debug["stage"], "noperson")

    def test_slower_still_detected(self):
        g = Gait()
        outputs = []
        for i in range(60):
            outputs.append(g.update(pose(i * 0.25), i * 0.25))
        self.assertIn(1, outputs)

    def test_weaker_amplitude_still_detected(self):
        g = Gait()
        outputs = []
        for i in range(40):
            outputs.append(g.update(pose(i * 0.17, amp=0.6), i * 0.17))
        self.assertIn(1, outputs)

    def test_debug_populated_while_walking(self):
        g = Gait()
        stage = None
        for i in range(40):
            g.update(pose(i * 0.17), i * 0.17)
            stage = g.debug["stage"]
        self.assertEqual(stage, "walking")


if __name__ == "__main__":
    unittest.main()
