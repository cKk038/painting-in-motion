import unittest

import numpy as np

from visuals import TurnAnim, draw_shadow, paste_sprite, silk_blend_rgb


def canvas(w=200, h=200, color=(208, 190, 152)):
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., :3] = np.array(color, np.uint8)
    arr[..., 3] = 255
    return arr


def sprite(w=40, h=80):
    """Black top, white middle, saturated red bottom (worst modern colors)."""
    s = np.zeros((h, w, 4), np.uint8)
    s[: h // 3, ..., :3] = (0, 0, 0)
    s[h // 3 : 2 * h // 3, ..., :3] = (255, 255, 255)
    s[2 * h // 3 :, ..., :3] = (220, 30, 40)
    s[..., 3] = 255
    return s


class SilkTests(unittest.TestCase):
    def test_black_lifted(self):
        rgb = np.zeros((4, 4, 3), np.float32)
        out = silk_blend_rgb(rgb, np.array([0.79, 0.72, 0.58], np.float32), 0.55)
        self.assertGreater(float(out.mean()), 0.05)

    def test_white_compressed(self):
        rgb = np.ones((4, 4, 3), np.float32)
        out = silk_blend_rgb(rgb, np.array([0.79, 0.72, 0.58], np.float32), 0.55)
        self.assertLess(float(out.mean()), 0.97)

    def test_saturation_tamed(self):
        rgb = np.zeros((4, 4, 3), np.float32)
        rgb[..., 0] = 0.9
        out = silk_blend_rgb(rgb, np.array([0.79, 0.72, 0.58], np.float32), 1.0)
        spread = float(out[..., 0].mean() - out[..., 1].mean())
        self.assertLess(spread, 0.55)  # pure blend keeps some red but much calmer

    def test_blend_zero_keeps_original(self):
        rgb = np.full((4, 4, 3), 0.3, np.float32)
        out = silk_blend_rgb(rgb, np.zeros(3), 0.0)
        self.assertTrue(np.allclose(out, rgb))


class PasteTests(unittest.TestCase):
    def test_paste_silk_changes_modern_colors(self):
        arr = canvas()
        bg_before = arr[100, 100, :3].copy()
        paste_sprite(arr, sprite(), 80, 60, [], silk=0.55)
        top = arr[70, 100, :3]  # black shirt area
        mid = arr[100, 100, :3]  # white area
        self.assertGreater(int(top.mean()), 20)  # black lifted (0 -> ~20+)
        self.assertLess(int(mid.mean()), 252)  # white compressed
        self.assertGreater(int(mid.mean()), int(bg_before.mean()) - 40)  # still bright-ish

    def test_paste_without_silk_keeps_pure_colors(self):
        arr = canvas()
        paste_sprite(arr, sprite(), 80, 60, [], silk=0.0)
        top = arr[70, 100, :3]
        mid = arr[100, 100, :3]
        self.assertEqual(int(top.mean()), 0)
        self.assertEqual(int(mid.mean()), 255)

    def test_occlusion_erases_person_inside_box(self):
        arr = canvas()
        box = (85, 65, 115, 150)  # covers the sprite fully
        paste_sprite(arr, sprite(), 80, 60, [box], silk=0.0, foot_y=140)
        center = arr[100, 100, :3]
        self.assertTrue((center == np.array([208, 190, 152])).all())  # pure background

    def test_occlusion_feathered_edges(self):
        arr = canvas()
        box = (85, 65, 115, 150)
        paste_sprite(arr, sprite(), 80, 60, [box], silk=0.0, foot_y=140)
        # Just outside the box the person's white shirt shows a soft edge value.
        edge = arr[100, 114, :3].astype(int)
        bg = np.array([208, 190, 152], int)
        self.assertFalse((edge == bg).all())  # partially blended, not hard cut

    def test_occlusion_skips_boxes_above_feet(self):
        arr = canvas()
        box = (85, 0, 115, 10)  # far above the sprite's foot area
        paste_sprite(arr, sprite(), 80, 60, [box], silk=0.0, foot_y=140)
        self.assertEqual(int(arr[70, 100, 0]), 0)  # person untouched

    def test_paste_clips_at_canvas_edges(self):
        arr = canvas()
        paste_sprite(arr, sprite(), -20, -20, [], silk=0.5)  # partially outside
        self.assertEqual(arr.shape, (200, 200, 4))
        self.assertEqual(int(arr[5, 5, 3]), 255)


class ShadowTests(unittest.TestCase):
    def test_shadow_darkens_ground(self):
        arr = canvas()
        before = arr[190, 100, :3].astype(int).copy()
        draw_shadow(arr, 100, 188, 40)
        after = arr[190, 100, :3].astype(int)
        self.assertLess(int(after.mean()), int(before.mean()))

    def test_shadow_lift_fades(self):
        a1 = canvas()
        draw_shadow(a1, 100, 188, 40, bob=0.0, amp=1.0)
        a2 = canvas()
        draw_shadow(a2, 100, 188, 40, bob=-1.0, amp=1.0)
        self.assertLess(int(a2[190, 100, :3].mean()), int(a1[190, 100, :3].mean()) + 30)

    def test_shadow_out_of_bounds_safe(self):
        arr = canvas()
        draw_shadow(arr, 0, 0, 40)  # corner
        draw_shadow(arr, 199, 199, 40)
        self.assertEqual(arr.shape, (200, 200, 4))


class TurnAnimTests(unittest.TestCase):
    def test_no_turn_when_aligned(self):
        t = TurnAnim()
        for _ in range(50):
            w, flip = t.update(0.05, 1, 1)
        self.assertFalse(flip)
        self.assertAlmostEqual(w, 1.0)

    def test_turn_after_stable_reverse(self):
        t = TurnAnim(stable=0.2, duration=0.3)
        for _ in range(20):
            t.update(0.05, 1, 1)
        saw_squeeze = False
        flips = []
        for i in range(40):
            w, flip = t.update(0.05, -1, 1)
            flips.append(flip)
            if w < 0.9:
                saw_squeeze = True
        self.assertTrue(saw_squeeze)
        self.assertTrue(flips[-1])

    def test_no_flip_while_unstable(self):
        t = TurnAnim(stable=0.5, duration=0.3)
        for i in range(10):
            w, flip = t.update(0.05, -1 if i % 2 else 1, 1)  # oscillating
        self.assertFalse(flip)
        self.assertAlmostEqual(w, 1.0)

    def test_turn_back(self):
        t = TurnAnim(stable=0.1, duration=0.2)
        for _ in range(30):
            t.update(0.05, -1, 1)
        self.assertTrue(t.flip)
        for _ in range(40):
            t.update(0.05, 1, 1)
        self.assertFalse(t.flip)
        self.assertAlmostEqual(t.update(0.05, 1, 1)[0], 1.0)

    def test_unknown_face_never_flips(self):
        t = TurnAnim()
        for _ in range(50):
            w, flip = t.update(0.05, -1, 0)
        self.assertFalse(flip)


if __name__ == "__main__":
    unittest.main()
