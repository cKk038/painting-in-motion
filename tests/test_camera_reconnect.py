"""模拟 V4L2 断线，不访问实际摄像头或远程服务。"""

import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from run import App


class CameraReconnectTest(unittest.TestCase):
    def setUp(self):
        app = self.app = App.__new__(App)
        app.args = SimpleNamespace(device="/dev/video0")
        app.lock = threading.Lock()
        app.stop = threading.Event()
        app.camera_seq = 7
        app.camera_frame = (7, 0, None)
        app.packet = {"direction": 1}
        app.preview = b"old"
        app.subject = "old"
        app.job = self.job = Mock()
        app.retake = app.last_reset = False
        app.camera_error = None
        app.error = "other error"
        self.frame = np.ones((3, 4, 3), np.uint8)
        self.waits = []

        def wait(t):
            self.waits.append(t)
            if len(self.waits) > 50:
                self.fail("重试循环未退出")
            return app.stop.is_set()

        app.stop.wait = wait

    def camera(self, *reads):
        cap = Mock()
        cap.isOpened.return_value = bool(reads)
        cap.read.side_effect = reads
        return cap

    def final_frame(self):
        cap = self.camera()
        cap.isOpened.return_value = True

        def read():
            self.app.stop.set()
            return True, self.frame

        cap.read.side_effect = read
        return cap

    def run_capture(self, cameras, links=()):
        with (
            patch.object(Path, "glob", return_value=links),
            patch.object(cv2, "VideoCapture", side_effect=cameras) as op,
            patch("builtins.print"),
        ):
            self.app.capture()
        for cap in cameras:
            cap.release.assert_called_once()
        return op

    def test_disconnect_then_replug(self):
        a = self.camera(*([(False, None)] * 21))
        b = self.final_frame()
        link = Mock()
        link.resolve.return_value = Path("/dev/video0")
        link.parent = Path("/dev/v4l/by-id")
        op = self.run_capture([a, b], [link])
        self.assertEqual([c.args[0] for c in op.call_args_list], [str(link)] * 2)
        self.assertEqual(self.app.camera_seq, 8)
        self.assertIs(self.app.camera_frame[2], self.frame)
        self.assertIsNone(self.app.camera_error)
        self.assertEqual(self.app.error, "other error")
        self.assertIsNone(self.app.packet)
        self.assertIsNone(self.app.subject)
        self.assertTrue(self.app.retake and self.app.last_reset)
        self.assertNotEqual(self.app.preview, b"old")
        self.job.cancel.set.assert_called_once()
        self.assertEqual(b.set.call_count, 5)

    def test_missing_at_start_and_repeated_disconnect(self):
        a = self.camera((True, self.frame), cv2.error("unplug"))
        self.run_capture([self.camera() for _ in range(5)] + [a, self.final_frame()])
        self.assertEqual(self.waits[:6], [1, 2, 4, 5, 5, 1])
        self.assertEqual(self.app.camera_seq, 9)
        self.assertIsNone(self.app.camera_error)

    def test_brief_drop_does_not_remove_person(self):
        cap = self.final_frame()
        last = cap.read.side_effect
        reads = iter([(False, None), (True, None), (True, np.empty(0))])
        cap.read.side_effect = lambda: next(reads, None) or last()
        self.run_capture([cap])
        self.assertFalse(self.app.retake)
        self.assertIs(self.app.job, self.job)
        self.assertEqual(self.app.subject, "old")

    def test_stop_during_retry(self):
        self.app.stop.wait = Mock(return_value=True)
        self.run_capture([self.camera()])
        self.assertIsNotNone(self.app.camera_error)
        self.assertIsNone(self.app.camera_frame)
        self.app.stop.wait.assert_called_once_with(1)
