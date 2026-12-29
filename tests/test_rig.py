import math
import unittest

import numpy as np

from rig import Rig, angles_for_preview


def solid(w, h, color):
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3] = color
    a[..., 3] = 255
    return a


def simple_rig():
    """Two-part rig: torso (blue) + thigh (red) hinged at the hip + green head."""
    parts = [
        {
            "name": "torso",
            "image": solid(40, 60, (0, 0, 200)),
            "origin": (30, 20),
            "joint": (50, 80),
            "parent": None,
            "z": 0,
        },
        {
            "name": "thigh_l",
            "image": solid(12, 50, (200, 0, 0)),
            "origin": (44, 80),
            "joint": (50, 80),
            "parent": "torso",
            "z": 1,
        },
        {
            "name": "head",
            "image": solid(20, 20, (0, 200, 0)),
            "origin": (40, 0),
            "joint": (50, 20),
            "parent": "torso",
            "z": 2,
        },
    ]
    return Rig(parts, (100, 120))


class RigTests(unittest.TestCase):
    def test_idle_renders_all_parts(self):
        rig = simple_rig()
        out = rig.render(t=0.0, walking=False)
        # blue torso present
        blue = ((out[..., 2] > 150) & (out[..., 0] < 100)).sum()
        red = ((out[..., 0] > 150) & (out[..., 2] < 100)).sum()
        self.assertGreater(int(blue), 1000)
        self.assertGreater(int(red), 200)

    def test_walk_cycle_moves_limbs(self):
        rig = simple_rig()
        a = rig.render(phase=0.0, walking=True)
        b = rig.render(phase=math.pi / 2, walking=True)
        self.assertFalse(np.array_equal(a, b))

    def test_walk_opposite_phase_legs(self):
        ang0 = angles_for_preview(0.0)
        ang_half = angles_for_preview(math.pi)
        self.assertAlmostEqual(ang0["thigh_l"], -ang_half["thigh_r"], places=5)

    def test_knee_flex_only_swing_phase(self):
        # at phase=pi/2, shin_l = KNEE*max(0,-cos(pi/2))=0
        ang = angles_for_preview(math.pi / 2)
        self.assertEqual(ang["shin_l"], 0.0)
        self.assertGreater(ang["shin_r"], 0.0)

    def test_idle_is_near_static(self):
        rig = simple_rig()
        a = rig.render(t=0.0, walking=False)
        b = rig.render(t=0.0, walking=False)
        self.assertTrue(np.array_equal(a, b))

    def test_alpha_never_fully_empty(self):
        rig = simple_rig()
        for phase in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
            out = rig.render(phase=phase, walking=True)
            self.assertGreater(int((out[..., 3] > 100).sum()), 500)

    def test_parent_chain_translation(self):
        # rotate torso 90deg: thigh should follow to a different place than torso-only rotation
        rig = simple_rig()
        idle = rig.render(t=0.0, walking=False)
        walked = rig.render(phase=math.pi / 2, walking=True)
        self.assertFalse(np.array_equal(idle, walked))
        # head stays roughly on top of torso region (parent chain works)
        self.assertGreater(int((walked[..., 1] > 120).sum()), 0)


if __name__ == "__main__":
    unittest.main()
