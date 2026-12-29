import unittest

import numpy as np

from map_utils import body_clear, build_maps, find_spawn, nms, scale_at, starts


class MapsTest(unittest.TestCase):
    def test_tiles_cover_edges(self):
        for length in (1, 767, 768, 769, 2048, 28266):
            coverage = np.zeros(length, bool)
            for x in starts(length):
                coverage[x : x + 768] = True
            self.assertTrue(coverage.all())

    def test_negative_semantics_block_water(self):
        pos = np.full((100, 200), 0.8, np.float32)
        neg = np.zeros_like(pos)
        neg[:, 100:] = 0.9
        road, obs, free, samples, errors = build_maps(pos, neg, [])
        self.assertTrue(road[:, :100].all())
        self.assertFalse(road[:, 100:].any())
        self.assertIn("INSUFFICIENT_PERSON_SCALE_SAMPLES", errors)

    def test_unknown_scale_is_not_invented(self):
        self.assertIsNone(scale_at(1, 1, []))
        self.assertIsNone(scale_at(10000, 1, [[1, 1, 30]] * 3))

    def test_body_collision_and_spawn(self):
        free = np.zeros((200, 300), np.uint8)
        free[80:180, 30:270] = 1
        obstacle = np.zeros_like(free)
        obstacle[90:130, 140:160] = 1
        free[obstacle > 0] = 0
        self.assertFalse(body_clear(obstacle, 150, 135, 40))
        samples = [[50, 150, 40], [100, 150, 40], [230, 150, 40]]
        result = find_spawn(free, obstacle, samples)
        self.assertIsNotNone(result)
        x, y, height = result
        self.assertTrue(free[y, x])
        self.assertTrue(body_clear(obstacle, x, y, height))

    def test_reject_empty_and_nonfinite(self):
        empty = np.zeros((100, 200), np.float32)
        self.assertIn("NO_RELIABLE_ROAD", build_maps(empty, empty, [])[4])
        empty[0, 0] = np.nan
        with self.assertRaises(ValueError):
            build_maps(empty, empty, [])

    def test_duplicate_detection_and_obstacle(self):
        r = {"box": [30, 40, 50, 80], "score": 0.8, "kind": "person"}
        self.assertEqual(len(nms([r, dict(r, score=0.6)])), 1)
        pos = np.ones((200, 300), np.float32)
        _, obs, free, _, _ = build_maps(pos, np.zeros_like(pos), [r])
        self.assertTrue(obs[45:75, 35:45].all())
        self.assertFalse(free[45:75, 35:45].any())


if __name__ == "__main__":
    unittest.main()
