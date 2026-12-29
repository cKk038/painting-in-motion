import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from carriage import LEGS, SCENE, STANCE, STRIDE, Horse, Traffic, hoof, leg_joints


class CarriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = Image.new("RGB", (2048, 850), (155, 120, 88))
        cls.cart = Horse(cls.image, True)

    def test_walk_always_has_support(self):
        self.assertEqual([v[2] for v in sorted(LEGS, key=lambda leg: leg[2])], [0, 0.25, 0.5, 0.75])
        for p in np.linspace(0, 1, 200):
            support = sum(hoof(p - shift)[1] < 1e-7 for _, _, shift in LEGS)
            self.assertIn(support, (2, 3))

    def test_planted_hoof_and_swing(self):
        for hind in (True, False):
            x = []
            for phase in np.linspace(0, STANCE, 20):
                root = (100 - phase * STRIDE, 21)
                points = leg_joints(root, 40, phase, hind)
                self.assertEqual(points[-1][1], 40)
                x.append(points[-1][0])
            self.assertLess(np.ptp(x), 1e-5)
            self.assertLess(leg_joints((100, 21), 40, 0.815, hind)[-1][1], 37)

    def test_stride_and_wheel_cycle(self):
        h = self.cart
        self.assertTrue(np.array_equal(h.frames[0], h._pose(STRIDE)))
        self.assertFalse(np.array_equal(h.frames[0], h.frames[9]))
        for frame in h.frames:
            left, t, r, b = frame.getbbox()
            self.assertGreater(min(left, t, frame.width - r, frame.height - b), 0)
            self.assertTrue(63 <= b <= 66)

    def test_route_and_yield(self):
        h = Horse(self.image, False)
        start = h.x
        player = (start - 47, h.lane(start))
        for _ in range(40):
            h.update(0.1, player)
        self.assertAlmostEqual(start - h.x, 4 * h.speed)
        self.assertGreater(abs(h.yield_shift), 10)
        self.assertEqual(h.frame()[1], "horse")
        h.distance = h.start + 139.9
        h.update(0.1, player)
        self.assertGreater(h.x, 1500)

    def test_convoy_cycle_and_viewport(self):
        t = Traffic({"scene_sha256": SCENE, "annotations": {"removed": []}}, self.image)
        self.assertEqual(len(t.horses), 5)
        self.assertEqual(sum(h.cart for h in t.horses), 3)
        self.assertEqual(len({(h.cart, h.style) for h in t.horses}), 5)
        self.assertEqual([a[1] for a in t.actors(0, 220)], ["cart"])
        self.assertFalse(t.actors(1300, 1550))
        starts = [h.x for h in t.horses]
        for h in t.horses:
            np.testing.assert_array_equal(np.asarray(h.frames[0]), np.asarray(h._pose(STRIDE)))
        for _ in range(1000):
            t.update(1660 / 1000 / t.horses[0].speed, (-500, 0))
            xs = sorted(h.x for h in t.horses)
            self.assertGreater(min(np.diff(xs + [xs[0] + 1660])), 180)
        np.testing.assert_allclose([h.x for h in t.horses], starts)

    def test_pedestrian_yield_preserves_walker_route(self):
        t = Traffic({"scene_sha256": SCENE, "annotations": {"removed": [4]}}, self.image)
        h = t.horses[0]
        origin = np.array([h.x - 30, h.lane(h.x)])
        n = SimpleNamespace(name="walker", local=False, walker=SimpleNamespace(pos=origin.copy()))
        for _ in range(30):
            t.update(0.1, (-500, 0), [n])
        self.assertGreater(abs(n.pos[1] - h.frame()[0]), 9)
        np.testing.assert_array_equal(n.walker.pos, origin)
        for _ in range(110):
            t.update(0.1, (-500, 0), [n])
        np.testing.assert_allclose(n.pos, origin)

    def test_scene_guard(self):
        t = Traffic({"scene_sha256": "other"}, self.image)
        self.assertEqual(t.actors(0, 2048), [])
        self.assertIs(t.clean(self.image), self.image)
        t = Traffic({"scene_sha256": SCENE, "annotations": {"removed": [105, 14]}}, self.image)
        self.assertFalse(t.ids)
