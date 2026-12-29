import unittest

import numpy as np
from PIL import Image

from mount import MARGIN_X, H, W, ink_figure, mount_scroll, silk_texture


class MountTests(unittest.TestCase):
    def test_static_cache_never_reuses_live_pixels(self):
        from mount import _surround

        _surround.cache_clear()
        a = mount_scroll(self.display())
        border = a.getpixel((0, 0))
        a.putpixel((0, 0), (0, 0, 0))
        b = mount_scroll(Image.new("RGB", (W, H), (15, 40, 70)))
        self.assertEqual(_surround.cache_info().hits, 1)
        self.assertEqual(b.getpixel((0, 0)), border)
        self.assertEqual(b.getpixel((W // 2, H // 2)), (15, 40, 70))
        self.assertNotEqual(a.getpixel((W // 2, H // 2)), b.getpixel((W // 2, H // 2)))
        mount_scroll(self.display(), title="2026")
        self.assertEqual(_surround.cache_info().misses, 2)

    def display(self, w=1120, h=630):
        return Image.new("RGB", (w, h), (200, 180, 140))

    def test_output_size(self):
        out = mount_scroll(self.display())
        self.assertEqual(out.size, (W, H))

    def test_silk_border_is_light(self):
        out = np.asarray(mount_scroll(self.display()))
        top = out[10, W // 2]  # top silk border center
        self.assertGreater(int(top.mean()), 200)
        bottom = out[H - 12, W // 2]
        self.assertGreater(int(bottom.mean()), 200)

    def test_painting_area_contains_content(self):
        out = np.asarray(mount_scroll(self.display()))
        center = out[H // 2, W // 2]
        self.assertAlmostEqual(int(center[0]), 200, delta=4)
        self.assertAlmostEqual(int(center[1]), 180, delta=4)

    def test_rod_is_dark(self):
        out = np.asarray(mount_scroll(self.display()))
        rod = out[H // 2, MARGIN_X - 10]
        self.assertLess(int(rod.mean()), 120)

    def test_seal_is_vermilion(self):
        out = np.asarray(mount_scroll(self.display()))
        region = out[H - 34 : H - 12, W - MARGIN_X - 36 : W - MARGIN_X - 8]
        red = (region[..., 0] > 120) & (region[..., 1] < 90) & (region[..., 2] < 90)
        self.assertGreater(int(red.sum()), 20)

    def test_title_ink_pixels_exist(self):
        out = np.asarray(mount_scroll(self.display()))
        top_band = out[6:40, W - 360 : W - MARGIN_X]
        dark = (top_band.mean(axis=2) < 120).sum()
        self.assertGreater(int(dark), 10)  # serif title strokes present

    def test_silk_texture_reproducible(self):
        a = np.asarray(silk_texture(seed=3))
        b = np.asarray(silk_texture(seed=3))
        self.assertTrue((a == b).all())


class InkFigureTests(unittest.TestCase):
    def test_size_and_alpha(self):
        img = ink_figure()
        self.assertEqual(img.size, (60, 110))
        self.assertEqual(img.mode, "RGBA")
        a = np.asarray(img)
        self.assertGreater(int(a[..., 3].max()), 200)

    def test_ink_is_desaturated(self):
        a = np.asarray(ink_figure()).astype(int)
        mask = a[..., 3] > 200
        rgb = a[..., :3][mask]
        spread = rgb.max(axis=1) - rgb.min(axis=1)
        self.assertLess(float(spread.mean()), 30)  # ink-blue, not vivid

    def test_soft_edges(self):
        a = np.asarray(ink_figure())[..., 3]
        partial = ((a > 20) & (a < 220)).sum()
        self.assertGreater(int(partial), 30)  # blur produces soft outline


if __name__ == "__main__":
    unittest.main()
