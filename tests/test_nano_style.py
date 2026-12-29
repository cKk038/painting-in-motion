"""离线双视图测试。不读取设备令牌，不访问网络。"""

import io
import json
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from live_person import Entry
from nano_style import DualView, Job, request_views, upload
from run import App
from test_live_person import sample


def pair(opaque=False):
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as archive:
        for src, target in [("front", "front"), ("left", "side")]:
            with Image.open(
                Path(__file__).resolve().parents[1] / "app" / "assets" / "persona" / (src + ".png")
            ) as im:
                im = im.convert("RGBA")
            view = Image.new("RGBA", (512, 768), "white" if opaque else (0, 0, 0, 0))
            view.alpha_composite(im, ((512 - im.width) // 2, (768 - im.height) // 2))
            buf = io.BytesIO()
            view.save(buf, "PNG")
            archive.writestr(target + ".png", buf.getvalue())
    return result.getvalue()


class TestNano(unittest.TestCase):
    def setUp(self):
        entry = Entry()
        data = sample()
        entry.update(*data, 0)
        self.rig, self.arms, self.depth = entry.update(*data, 0.8)

    def test_upload(self):
        body = upload(self.rig.photo, "sep")
        self.assertIn(b'name="image_file"', body)
        with Image.open(io.BytesIO(body[body.index(b"\x89PNG") :])) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertGreaterEqual(min(image.size), 32)
            self.assertLessEqual(max(image.size), 4 * min(image.size))
            self.assertLess(image.height, 300)

    def test_protocol(self):
        config = Mock()
        config.read_text.return_value = json.dumps(dict(url="https://unit.invalid", token="demo"))
        received = []
        payload = pair()

        def reply(req, timeout):
            received.append(req)
            response = io.BytesIO()
            response.status = 202 if req.data else 200
            response.write(
                json.dumps({"id": req.get_header("X-request-id")}).encode() if req.data else payload
            )
            response.seek(0)
            return response

        cancel = threading.Event()
        cancel.wait = Mock()
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = reply
            self.assertEqual(request_views(config, self.rig.photo, cancel), payload)
        post, get = received
        cancel.wait.assert_called_once_with(0.25)
        self.assertEqual(post.selector, "/pipeline")
        self.assertEqual(get.selector, "/jobs/" + post.get_header("X-request-id"))
        self.assertEqual(post.get_header("Authorization"), "Bearer demo")
        self.assertIsNone(get.data)

    def test_views(self):
        for opaque in (False, True):
            views = DualView(pair(opaque))

            def draw(walk, direction, arms=self.arms):
                return views.render(arms, self.depth, 0.8, walk, direction)

            original = draw(False, 0)
            self.assertEqual(original["nominal"], 192)
            self.assertEqual(original["image"].getpixel((0, 0))[3], 0)
            raised = self.arms.copy()
            raised[0, :, 1] *= -1
            self.assertNotEqual(
                draw(False, 0, raised)["image"].tobytes(), original["image"].tobytes()
            )
            left = draw(True, -1)
            reflected = self.arms.copy()
            reflected[:, :, 0] *= -1
            right = draw(True, 1, reflected)
            np.testing.assert_array_equal(
                np.asarray(left["image"])[:, ::-1], np.asarray(right["image"])
            )
            self.assertAlmostEqual(left["anchor"][0] + right["anchor"][0], left["image"].width)

    def test_invalid_zip_keeps_original(self):
        with patch("nano_style.request_views", return_value=b"bad"):
            job = Job(None, self.rig)
            job.thread.join(3)
        self.assertIsNone(job.result)
        self.assertIn("保留真人", job.note)

    def test_success_keeps_source_and_motion(self):
        original = self.rig.photo.copy()
        with patch("nano_style.request_views", return_value=pair()):
            job = Job(None, self.rig)
            job.thread.join(5)
        self.assertIsInstance(job.result, DualView)
        self.assertIs(job.source, self.rig)
        np.testing.assert_array_equal(original, self.rig.photo)
        for walking in (True, False):
            frame = job.result.render(self.arms, self.depth, 0, walking, -1)
            self.assertLessEqual(frame["image"].height, 200)
            self.assertGreater(frame["image"].height, 175)

    def test_reject_wrong_job(self):
        config = Mock()
        config.read_text.return_value = json.dumps(dict(url="https://unit.invalid", token="demo"))
        reply = io.BytesIO(b'{"id":"different"}')
        reply.status = 202
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = reply
            with self.assertRaises(ValueError):
                request_views(config, self.rig.photo, threading.Event())

    def test_cancel_before_late_reply(self):
        pending = threading.Event()

        def slow(*args):
            pending.wait(3)
            return b"late"

        app = App.__new__(App)
        with (
            patch("nano_style.request_views", side_effect=slow),
            patch("nano_style.DualView") as decoder,
        ):
            app.job = old = Job(None, self.rig)
            app.clear_style()
            pending.set()
            old.thread.join(3)
            decoder.assert_not_called()
            self.assertIsNone(app.job)
            self.assertIsNone(old.result)

    def test_scroll_waits_for_current_rendered_frame(self):
        app = App.__new__(App)
        app.style_config = True
        app.original = False
        app.job = app.painted = None
        self.assertEqual(app.scroll_state(), "idle")
        job = app.job = Mock(result=None)
        job.thread.is_alive.return_value = True
        self.assertEqual(app.scroll_state(), "pending")
        job.thread.is_alive.return_value = False
        self.assertEqual(app.scroll_state(), "failed")
        job.result = object()
        app.painted = object()
        self.assertEqual(app.scroll_state(), "pending")
        app.painted = job
        self.assertEqual(app.scroll_state(), "ready")
        app.clear_style()
        self.assertEqual(app.scroll_state(), "idle")
        app.original = True
        self.assertEqual(app.scroll_state(), "original")
        app.style_config = None
        self.assertIsNone(app.scroll_state())
