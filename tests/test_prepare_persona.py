import unittest

import numpy as np
from PIL import Image, ImageDraw

from prepare_persona import ensure_alpha, heuristic_skeleton, prepare, split_parts


def persona_image(w=120, h=240):
    """Standing figure with distinct head/torso/limbs for split verification."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = w // 2
    d.ellipse((cx - 12, 4, cx + 12, 32), fill=(200, 160, 130, 255))  # head
    d.rectangle((cx - 16, 36, cx + 16, 120), fill=(60, 80, 120, 255))  # torso
    d.line((cx - 14, 44, cx - 30, 100), fill=(60, 80, 120, 255), width=8)  # left arm
    d.line((cx + 14, 44, cx + 30, 100), fill=(60, 80, 120, 255), width=8)  # right arm
    d.line((cx - 8, 120, cx - 12, 220), fill=(50, 50, 60, 255), width=10)  # left leg
    d.line((cx + 8, 120, cx + 12, 220), fill=(50, 50, 60, 255), width=10)  # right leg
    return img


class SkeletonTests(unittest.TestCase):
    def test_heuristic_front_symmetry(self):
        sk = heuristic_skeleton(120, 240)
        self.assertAlmostEqual(sk["shoulder_l"][0] + sk["shoulder_r"][0], 120.0)

    def test_side_view_collapses_x(self):
        front = heuristic_skeleton(120, 240, "front")
        side = heuristic_skeleton(120, 240, "left")
        dx_front = abs(front["shoulder_l"][0] - front["shoulder_r"][0])
        dx_side = abs(side["shoulder_l"][0] - side["shoulder_r"][0])
        self.assertLess(dx_side, dx_front)


class SplitTests(unittest.TestCase):
    def test_split_produces_parts(self):
        parts, sk = split_parts(np.asarray(persona_image()))
        names = {p["name"] for p in parts}
        self.assertIn("torso", names)
        self.assertIn("head", names)
        self.assertIn("thigh_l", names)
        self.assertGreaterEqual(len(parts), 6)

    def test_parts_have_joints_and_origins(self):
        parts, _ = split_parts(np.asarray(persona_image()))
        for p in parts:
            self.assertIn("joint", p)
            self.assertIn("origin", p)
            self.assertGreater(p["image"].shape[0], 0)
            self.assertGreater(p["image"].shape[1], 0)

    def test_no_part_outside_person(self):
        img = np.asarray(persona_image())
        parts, _ = split_parts(img)
        total_alpha = sum(int(p["image"][..., 3].sum() // 255) for p in parts)
        original = int(img[..., 3].sum() // 255)
        self.assertLess(abs(total_alpha - original) / original, 0.35)


class PrepareTests(unittest.TestCase):
    def test_ensure_alpha_passthrough(self):
        rgba = np.asarray(persona_image())
        out = ensure_alpha(Image.fromarray(rgba))
        self.assertEqual(out.shape, rgba.shape)

    def test_prepare_end_to_end(self):
        data = prepare(persona_image(), use_pose=False)
        self.assertEqual(data["size"], (120, 240))
        self.assertGreater(len(data["parts"]), 4)

    def test_ensure_alpha_rgb_image(self):
        rgb = Image.new("RGB", (60, 120), (200, 180, 140))
        out = ensure_alpha(rgb)
        self.assertEqual(out.shape[2], 4)


if __name__ == "__main__":
    unittest.main()
