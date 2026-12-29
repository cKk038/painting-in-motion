import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from core import Scene, Walker
from npc import NPC, NPCManager

ROOT = Path(__file__).resolve().parents[1] / "app"


def make_bg(w, h):
    """Synthetic background: silk tone + stick figures (head/torso/legs)
    where the person boxes are, so silhouette extraction and layering work."""
    bg = Image.new("RGB", (w, h), (205, 186, 142))
    from PIL import ImageDraw

    d = ImageDraw.Draw(bg)
    meta = json.loads((ROOT / "annotations.json").read_text(encoding="utf8"))
    for b in meta["boxes"]:
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        cx = (x0 + x1) / 2.0
        d.ellipse([cx - bw * 0.2, y0, cx + bw * 0.2, y0 + bh * 0.25], fill=(150, 60, 40))  # head
        d.rectangle(
            [cx - bw * 0.22, y0 + bh * 0.25, cx + bw * 0.22, y0 + bh * 0.55], fill=(150, 60, 40)
        )  # torso
        d.line(
            [cx - bw * 0.12, y0 + bh * 0.55, cx - bw * 0.15, y1],
            fill=(150, 60, 40),
            width=max(2, int(bw * 0.15)),
        )  # left leg
        d.line(
            [cx + bw * 0.12, y0 + bh * 0.55, cx + bw * 0.15, y1],
            fill=(150, 60, 40),
            width=max(2, int(bw * 0.15)),
        )  # right leg
    return bg


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((ROOT / "annotations.json").read_text(encoding="utf8"))
        cls.scene = Scene(cls.meta)
        cls.bg = make_bg(cls.scene.w, cls.scene.h)

    def test_manager_selects_npcs_on_road(self):
        m = NPCManager(self.scene, self.bg, count=4)
        self.assertEqual(len(m.npcs), 4)
        for npc in m.npcs:
            self.assertTrue(0 < npc.pos[0] < self.scene.w)
            self.assertTrue(0 < npc.pos[1] < self.scene.h)
            self.assertTrue(npc.sprite.size[0] > 3 and npc.sprite.size[1] > 3)

    def test_npc_movement_reuses_walker(self):
        m = NPCManager(self.scene, self.bg, count=1)
        npc = m.npcs[0]
        start = npc.walker.pos.copy()
        for _ in range(60):
            m.update(1 / 30, (self.scene.spawn[0], self.scene.spawn[1]))
        moved = float(np.linalg.norm(npc.walker.pos - start))
        self.assertGreater(moved, 5.0)  # patrolling away from spawn

    def test_yield_when_player_close(self):
        m = NPCManager(self.scene, self.bg, count=1)
        npc = m.npcs[0]
        # teleport player right next to the npc
        near = npc.walker.pos.copy()
        for _ in range(30):
            m.update(1 / 30, near)
        self.assertGreater(npc.yield_t, 0.0)
        speed_after = npc.walker.speed
        for _ in range(40):
            m.update(1 / 30, near)
        self.assertLess(npc.walker.speed, speed_after + 1e-6)
        self.assertLess(npc.walker.speed, 5.0)

    def test_resume_after_player_leaves(self):
        m = NPCManager(self.scene, self.bg, count=1)
        npc = m.npcs[0]
        near = npc.walker.pos.copy()
        for _ in range(30):
            m.update(1 / 30, near)
        far = (0.0 if near[0] > 500 else 1100.0, near[1])
        for _ in range(60):
            m.update(1 / 30, far)
        self.assertEqual(npc.yield_t, 0.0)
        self.assertGreater(npc.walker.speed, 1.0)  # walking again

    def test_long_block_turns_npc_around(self):
        m = NPCManager(self.scene, self.bg, count=1)
        npc = m.npcs[0]
        d0 = npc.direction
        near = npc.walker.pos.copy()
        for _ in range(200):  # >5s blocked
            m.update(1 / 30, near)
        self.assertNotEqual(npc.direction, d0)  # turned away

    def test_draw_places_sprites(self):
        m = NPCManager(self.scene, self.bg, count=2)
        arr = np.zeros((self.scene.h, self.scene.w, 4), np.uint8)
        arr[..., :3] = 200
        arr[..., 3] = 255
        feet = m.draw(arr, [])
        self.assertEqual(len(feet), 2)
        # sprites drawn somewhere (canvas no longer uniform where NPCs stand)
        changed = int((arr[..., :3] != 200).any(axis=2).sum())
        self.assertGreater(changed, 50)

    def test_npc_initializable_without_walker(self):
        img = Image.new("RGBA", (10, 20), (120, 60, 40, 255))
        npc = NPC(img, (100.0, 200.0), 20, "x")
        self.assertEqual(npc.nominal, 20.0)
        self.assertEqual(npc.pos[0], 100.0)


class StreetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pedestrians import selected

        meta = json.loads((ROOT / "annotations.json").read_text(encoding="utf8"))
        ids = [i for f in selected(meta) for i in f.ids]
        cls.scene = Scene(meta, ids)
        cls.bg = make_bg(cls.scene.w, cls.scene.h)

    def test_load_and_negative_space(self):
        m = NPCManager(self.scene, self.bg)
        carrier = next(n for n in m.npcs if n.name == "npc75")
        alpha = np.asarray(carrier.sprite)[..., 3]
        self.assertEqual(alpha[21, 12], 0)
        self.assertGreater(alpha[21, 5], 240)
        self.assertGreater(alpha[21, 35], 240)
        for n in m.npcs:
            a = np.asarray(n.sprite)[..., 3]
            self.assertFalse(a[[0, -1], :].any())
            self.assertTrue(self.scene.valid[int(n.pos[1]), int(n.pos[0])])
            for i in n.ids:
                self.assertNotIn(self.scene.meta["boxes"][i], self.scene.boxes)

    def test_slow_gait_tracks_distance(self):
        m = NPCManager(self.scene, self.bg, count=1)
        n = m.npcs[0]
        for _ in range(40):
            pos, phase = n.pos.copy(), n.walk_phase
            m.update(0.05, self.scene.spawn)
            d = np.linalg.norm(pos - n.pos)
            self.assertAlmostEqual(
                (n.walk_phase - phase) * 0.18 * self.scene.height_at(n.pos) / np.pi, d
            )
            self.assertLess(d, 0.4)
        self.assertGreater(n.walk_phase, np.pi)
        for phase in np.linspace(0, 2 * np.pi, 20):
            a = np.asarray(n.rig.frame(phase, 1))[..., 3]
            lowest = np.where(a > 80)[0].max() + 1
            self.assertLessEqual(abs(lowest - n.rig.foot - n.rig.pad), 1)

    def test_depth_gaps_and_actor_order(self):
        from occlusion import Occluder
        from run import draw_depth

        pole = np.zeros((20, 15, 4), np.uint8)
        pole[:, 5] = [0, 255, 0, 255]
        occ = Occluder(pole, (5, 4), 24, 1)

        def actor(y, color):
            return (
                y,
                "npc",
                (12, y),
                20,
                Image.new("RGBA", (15, 20), color),
                5,
                y - 20,
                (15, 20),
                0,
            )

        back = actor(21, "red")
        front = actor(28, "blue")
        arr = np.zeros((40, 30, 4), np.uint8)
        draw_depth(arr, [back], [occ])
        self.assertEqual(arr[12, 10, 1], 255)
        self.assertEqual(arr[12, 11, 0], 255)
        draw_depth(arr, [front, back], [occ])
        self.assertEqual(arr[12, 10, 2], 255)


class CrowdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from types import SimpleNamespace

        from run import App

        scene = ROOT / "assets" / "scene"
        if not (scene / "scene.jpg").exists():
            raise unittest.SkipTest("Original painting is required for integration checks")
        cls.app = App(SimpleNamespace(scene=scene, annotation=ROOT / "annotations.json", demo=True))

    def test_street_is_reversible_and_clear(self):
        s = self.app.scene
        path = self.app.walker.street
        self.assertEqual([path[0][0], path[-1][0]], s.span)
        for a, b in zip(path, path[1:]):
            self.assertLess(a[0], b[0])
            self.assertTrue(s.clear(a, b))
        w = Walker(s, path)
        for direction in (1, -1, 1):
            for _ in range(400):
                x, y = w.update(direction, 0.1, 2.2)
                self.assertAlmostEqual(y, np.interp(x, *np.asarray(path).T), places=4)
                if w.direction == direction and w.blocked:
                    break
            self.assertAlmostEqual(x, s.span[int(direction > 0)])

    def test_walking_yield_and_depth_on_both_sides(self):
        from copy import copy

        m = copy(self.app.npcman)
        n = copy(next(n for n in m.npcs if n.name == "npc75"))
        n.walker = copy(n.walker)
        m.npcs = [n]
        for side, traffic in ((-1, ()), (1, ()), (-1, [self.app.traffic.horses[1]])):
            ground = np.full(m.scene.w, 540.0)
            if traffic:
                traffic[0] = copy(traffic[0])
                traffic[0].x = 475.0
            n.walker.pos = np.array([465.0, 542.0 if traffic else 540.0 + side * 2])
            phase = n.walk_phase
            for x in range(380, 466, 5):
                n.pos = n.walker.pos.copy()
                m.pass_player(0.1, (x, 540), ground, 1, traffic)
            self.assertGreater(n.walk_phase, phase)
            self.assertGreater(n.amount, 0)
            foot = m.draw_prepare(None, ())[0][0]
            self.assertGreaterEqual(side * (foot - 540), 10)
            for _ in range(20):
                n.pos = n.walker.pos.copy()
                m.pass_player(0.1, (580, 540), ground, 1)
            np.testing.assert_allclose(n.pos, n.walker.pos)
            self.assertEqual(n.pass_side, 0)

    def test_animation_pixel_budget(self):
        people = sum(frame.nbytes for n in self.app.npcman.npcs if n.rig for frame in n.rig.cycle)
        horses = sum(f.width * f.height * 4 for h in self.app.traffic.horses for f in h.frames)
        self.assertGreater(people, 0)
        self.assertGreater(horses, 0)
        self.assertLess(people + horses, 18 * 1024 * 1024)

    def test_buildings_do_not_ripple(self):
        from effects import AmbientFX

        fx = AmbientFX(self.app._default_bands())
        base = np.array(self.app.background.convert("RGBA"))
        for dt in (0.22, 0.37, 0.81):
            fx.update(dt)
            frame = fx.apply(base.copy())
            np.testing.assert_array_equal(frame[250:540], base[250:540])
            self.assertTrue(np.any(frame[56:84, 910:1200] != base[56:84, 910:1200]))

    def test_patrol_turns_before_return_step(self):
        m = NPCManager(self.app.scene, self.app.npcman.background, count=None)
        walkers = [n for n in m.npcs if n.local and n.rig.figure.route]
        self.assertEqual(len(walkers), 42)
        for n in walkers:
            self.assertEqual(n.facing, np.sign(n.offset[0]))
            # Isolate one actor so a neighbour cannot force an early turn.
            m.npcs = [n]
            n.wait = 0.0
            n.progress = np.linalg.norm(n.offset) - 0.01
            n.pos = n.walker.pos = n.home + n.offset * n.progress / np.linalg.norm(n.offset)
            for step in range(18):
                before = n.pos[0]
                m.update(0.1, (-100.0, -100.0))
                dx = n.pos[0] - before
                if dx:
                    self.assertEqual(n.facing, np.sign(dx), n.name)
                if step == 9:
                    self.assertEqual(n.facing, -np.sign(n.offset[0]), n.name)
            self.assertLess(dx * n.offset[0], 0, n.name)

    def test_all_walking_silhouettes_face_their_travel_direction(self):
        from types import SimpleNamespace

        m = NPCManager(self.app.scene, self.app.npcman.background, count=None)
        # 逐一看原画确认的朝向，独立于巡逻路线和首程方向。
        left = {
            67,
            75,
            42,
            40,
            82,
            116,
            12,
            65,
            43,
            28,
            69,
            92,
            270,
            26,
            94,
            85,
            72,
            208,
            112,
            181,
            49,
            24,
            170,
        }
        right = {
            73,
            44,
            39,
            61,
            50,
            54,
            32,
            64,
            99,
            140,
            146,
            98,
            38,
            3,
            8,
            84,
            139,
            107,
            159,
            213,
            62,
            106,
            125,
        }
        walkers = [n for n in m.npcs if n.rig.figure.route != ()]
        self.assertEqual({n.ids[0] for n in walkers}, left | right)
        for n in walkers:
            m.npcs = [n]
            face = -1 if n.ids[0] in left else 1
            self.assertEqual(n.rig.figure.face, face, n.name)
            # 统一原尺寸检查骨架帧，排除道路透视缩放和亚像素偏移。
            m.scene = SimpleNamespace(height_at=lambda pos: n.nominal)
            n.amount = 1.0
            n.walk_phase = 0.75
            original = n.rig.frame(n.walk_phase, n.amount)
            for direction in (-1, 1):
                n.facing = direction
                m.draw_prepare(None, ())
                expected = (
                    original
                    if direction == face
                    else original.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                )
                np.testing.assert_array_equal(
                    np.asarray(n._layer), np.asarray(expected), err_msg=n.name
                )

    def test_road_walkers_face_actual_motion_while_reversing(self):
        m = NPCManager(self.app.scene, self.app.npcman.background, count=4)
        for n in list(m.npcs):
            self.assertFalse(n.local)
            m.npcs = [n]
            seen = set()
            for direction in (1, -1):
                n.direction, n.reverse_in = direction, 30.0
                for _ in range(24):
                    before = n.pos[0]
                    m.update(0.1, (-100.0, -100.0))
                    dx = n.pos[0] - before
                    if abs(dx) > 0.001:
                        self.assertEqual(n.facing, np.sign(dx), n.name)
                        seen.add(n.facing)
            self.assertEqual(seen, {-1, 1}, n.name)

    def test_crowd_source_masks(self):
        people = self.app.npcman.npcs
        self.assertEqual(len(people), 96)
        keys = [i for n in people for i in n.ids]
        self.assertEqual(len(keys), len(set(keys)))
        mask = np.zeros((self.app.scene.h, self.app.scene.w), bool)
        for n in people:
            x, y, r, b = n.source_box
            a = np.asarray(n.sprite)[..., 3]
            self.assertLess((a > 128).mean(), 0.9)
            mask[y:b, x:r] |= a > 8
        for occ in self.app.occfield.occluders:
            self.assertNotIn(occ.key, keys)
            x, y = occ.origin
            h, w = occ.rgba.shape[:2]
            self.assertFalse(occ.rgba[..., 3][mask[y : y + h, x : x + w]].any())

    def test_local_patrol_and_idle(self):
        m = self.app.npcman
        local = [n for n in m.npcs if n.local]
        starts = [n.pos.copy() for n in local]
        distances = np.zeros(len(local))
        for _ in range(150):
            m.update(0.08, self.app.scene.spawn)
            for j, n in enumerate(local):
                distances[j] = max(distances[j], np.linalg.norm(n.pos - starts[j]))
                self.assertTrue(0 <= n.progress <= np.linalg.norm(n.offset) + 1e-6)
                np.testing.assert_allclose(
                    n.pos, n.home + n.offset * n.progress / max(1.0, np.linalg.norm(n.offset))
                )
        self.assertEqual(sum(distances > 3), 42)
        self.assertEqual(sum(distances == 0), 50)

    def test_viewport_keeps_partial_silhouettes(self):
        m = self.app.npcman
        all_feet = m.draw_prepare(None, ())
        view = (592, 520, 817, 620)
        visible = {n.name for _, n in m.draw_prepare(None, (), viewport=view)}
        self.assertLess(len(visible), len(all_feet))
        for _, n in all_feet:
            if (
                n._px < view[2]
                and n._px + n._layer.width > view[0]
                and n._py < view[3]
                and n._py + n._layer.height > view[1]
            ):
                self.assertIn(n.name, visible)


if __name__ == "__main__":
    unittest.main()
