import unittest

import numpy as np

from effects import AmbientFX, Petals, hand_raise_event, scroll_open


def canvas(w=120, h=80):
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., :3] = 180
    arr[..., 3] = 255
    return arr


class ScrollOpenTests(unittest.TestCase):
    def test_bounds_and_easing(self):
        self.assertEqual(scroll_open(0), 0.0)
        self.assertEqual(scroll_open(3.0), 1.0)
        self.assertGreater(scroll_open(0.5), 0.02)
        self.assertLess(scroll_open(0.5), 0.15)  # slow gentle start
        self.assertGreater(scroll_open(1.0), 0.25)
        self.assertLess(scroll_open(1.0), 0.7)  # mid still opening
        self.assertGreater(scroll_open(2.0), 0.85)

    def test_negative_time(self):
        self.assertEqual(scroll_open(-1), 0.0)


class AmbientTests(unittest.TestCase):
    def test_flag_band_changes_over_time(self):
        a = canvas(120, 80)
        rows = np.arange(30, dtype=np.float32)
        a[10:40, 10:60, 0] = (120 + rows[:, None] * 2).astype(np.uint8)  # gradient band
        fx = AmbientFX([(10, 10, 60, 40, "flag")])
        fx.update(0.0)
        before = a[10:40, 10:60].copy()
        fx.apply(a)
        fx.update(0.8)  # half period later
        fx.apply(a)
        after = a[10:40, 10:60]
        self.assertTrue((before != after).any())  # rolled band shows the gradient move

    def test_unchanged_outside_bands(self):
        a = canvas(120, 80)
        rows = np.arange(30, dtype=np.float32)
        a[10:40, 10:60, 0] = (120 + rows[:, None] * 2).astype(np.uint8)  # gradient band
        fx = AmbientFX([(10, 10, 60, 40, "flag")])
        fx.update(0.5)
        fx.apply(a)
        self.assertTrue((a[60:, :, :3] == 180).all())  # below band untouched
        self.assertTrue((a[:, :10, :3] == 180).all())  # left of band untouched

    def test_bad_band_clipped(self):
        a = canvas(50, 40)
        fx = AmbientFX([(-100, -100, 500, 500, "tree")])
        fx.update(0.3)
        fx.apply(a)  # must not raise
        self.assertEqual(a.shape, (40, 50, 4))


class PetalTests(unittest.TestCase):
    def test_burst_then_fall(self):
        p = Petals()
        p.burst(0.0, [(60, 10)], count=20)
        self.assertEqual(len(p.parts), 20)
        ys0 = [q[1] for q in p.parts]
        for _ in range(20):
            p.update(0.05, 0.1)
        ys1 = [q[1] for q in p.parts]
        self.assertGreater(np.mean(ys1), np.mean(ys0))  # gravity pulls down

    def test_draw_leaves_traces(self):
        a = canvas(120, 80)
        p = Petals()
        p.burst(0.0, [(60, 10)], count=20)
        p.draw(a)
        region = a[0:30, 30:90, :3]
        self.assertTrue((region != 180).any())

    def test_empty_draw_noop(self):
        a = canvas(120, 80)
        before = a.copy()
        Petals().draw(a)
        self.assertTrue((a == before).all())

    def test_expiry(self):
        p = Petals()
        p.burst(0.0, [(60, 10)], count=10)
        for i in range(200):
            p.update(0.05, 0.05 * i)
        self.assertTrue(len(p.parts) < 10)


class HandRaiseTests(unittest.TestCase):
    def landmarks(self, wrist_above=False):
        p = np.zeros((33, 4))
        p[:, 3] = 0.9
        p[0, 1] = 0.4  # nose
        p[15, 1] = 0.2 if wrist_above else 0.6  # left wrist
        p[16, 1] = 0.6  # right wrist
        return p

    def test_no_raise_no_trigger(self):
        state = {}
        for i in range(20):
            self.assertFalse(hand_raise_event(self.landmarks(False), i * 0.1, state))

    def test_raise_triggers_after_hold(self):
        state = {}
        triggered = False
        for i in range(10):
            if hand_raise_event(self.landmarks(True), i * 0.1, state):
                triggered = True
        self.assertTrue(triggered)

    def test_cooldown_prevents_rapid_retrigger(self):
        state = {}
        # hold from t=0 so trigger fires at t>=0.4
        first = False
        for i in range(8):
            if hand_raise_event(self.landmarks(True), i * 0.1, state):
                first = True
        self.assertTrue(first)
        # immediately raise again: within cooldown -> no trigger
        again = False
        for i in range(8):
            if hand_raise_event(self.landmarks(True), 1.5 + i * 0.1, state):
                again = True
        self.assertFalse(again)

    def test_none_points_resets(self):
        state = {"held_since": 1.0}
        self.assertFalse(hand_raise_event(None, 2.0, state))
        self.assertIsNone(state["held_since"])


if __name__ == "__main__":
    unittest.main()
