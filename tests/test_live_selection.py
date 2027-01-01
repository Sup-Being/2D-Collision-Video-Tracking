"""带运动、遮挡和非均匀照明的实时点选回归，不访问硬件。"""

import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from colliding.candidates import detect_candidates
from colliding.experiment import StableApp
from colliding.markers import find_markers
from colliding.timing import Stamp
from tests.scenes import BLUE, GREEN, RED, YELLOW, scene
from tests.test_candidates import click, pair


def low_light(n=0):
    """接近实验场景的合成图：暗灰多孔平面、不同明度的两只盘和黑色圆点。"""
    pic = scene(
        dict(x=1196 + n, y=454, arm=52, r=18, body=(46, 46, 46), radius=86, color=(5, 6, 7)),
        dict(x=1276 - n, y=635, arm=52, r=19, body=(39, 39, 39), radius=86, color=(6, 7, 7)),
        shape=(1240, 1624),
    )
    bg = np.linspace(26, 43, 1624, dtype=np.uint8)[None, :, None]
    pic = np.where(pic == 239, bg, pic).astype(np.uint8)
    pic[:, :180] = 6
    pic[:, 1410:] = 3
    pic[:, 180:215] = 10
    pic[170:1030:12, 275:1370:12] = 12
    return cv2.GaussianBlur(pic, (7, 7), 1.5)


class LiveSelection(unittest.TestCase):
    def start(self, image, calibrated=True):
        app = StableApp(image, 100)
        self.addCleanup(app.close)
        app.live_source = True
        if calibrated:
            app.calibrate(np.eye(3))
        return app

    def test_dim_markers_moving_in_opposite_directions(self):
        first = low_light()
        app = self.start(first)
        self.assertEqual(len(app.scan.discs), 2)
        self.assertEqual(len(detect_candidates(first, quick=True)), 2)
        click(app, 1196, 454)
        for i in range(1, 8):
            app.preview(low_light(i), Stamp(3 * i, i * 0.03, "device"))
            if i == 4:
                click(app, 1276 - i, 635)
        self.assertEqual([r[1] for r in app.readings()], ["跟随", "跟随"])
        for tr in app.proposals:
            self.assertEqual(tr.initial["selection_mode"], "enhanced")
            self.assertEqual(len(tr.initial["selection_failures"]), 1)
        self.assertEqual(app.frame_id, 0)
        app.confirm()
        for i in range(8, 15):
            app.track_frame(low_light(i), Stamp(14 + i, (14 + i) / 100, "device"))
            self.assertTrue(all(r.identity_valid for r in app.records[-1]))
            np.testing.assert_allclose([r.x for r in app.records[-1]], [1196 + i, 1276 - i], atol=0.5)

    def test_standard_first_and_same_circle_enhanced_fallback(self):
        for image, x, y, extent, attempts in [
            (pair(), 140, 160, 45, [False]),
            (low_light(), 1196, 454, 85, [False, True]),
        ]:
            with self.subTest(attempts=attempts):
                app = self.start(image)
                with patch("colliding.tracking.find_markers", wraps=find_markers) as locate:
                    app.mouse(cv2.EVENT_LBUTTONDOWN, x, y)
                    app.mouse(cv2.EVENT_LBUTTONUP, x + extent, y)
                self.assertEqual([c.kwargs["enhanced"] for c in locate.call_args_list], attempts)
                for c in locate.call_args_list:
                    self.assertIs(c.args[0], image)
                    self.assertIs(c.args[1], locate.call_args_list[0].args[1])
                self.assertEqual(len(app.proposals), 1, app.message)
                tr = app.proposals[0]
                self.assertEqual(tr.initial["selection_mode"], "enhanced" if attempts[-1] else "standard")
                self.assertIn("增强" if attempts[-1] else "标准", app.readings()[0][-1])
                self.assertEqual(len(tr.initial["selection_failures"]), len(attempts) - 1)
                self.assertEqual(app.records, [])
                self.assertIsNone(app.frames)
                self.assertIsNone(app.journal)

    def test_failed_replacement_preserves_previous_live_tracker(self):
        app = self.start(pair())
        click(app, 455)
        original = app.proposals[0]
        self.assertEqual(original.initial["selection_mode"], "standard")
        app.replace(0)
        app.mouse(cv2.EVENT_LBUTTONDOWN, 290, 260)
        app.mouse(cv2.EVENT_LBUTTONUP, 340, 260)
        self.assertIn("标准和增强识别均未通过", app.message)
        self.assertEqual(app.proposals, [original])
        app.undo()
        app.preview(pair(5), Stamp(2, 0.02, "device"))
        self.assertAlmostEqual(float(app.readings()[0][2]), 450, delta=0.25)

    def test_black_markers_fast_path_is_identical_to_hsv_with_channel_noise(self):
        image = low_light()
        detector = detect_candidates(image)[0].probe.detector
        self.assertIsNotNone(detector.dark_limit)
        crop = image[350:550, 1095:1295].copy()
        crop[5:25, 5:25] = (3, 5, 50)
        crop[135:155, 10:30] = (22, 6, 5)
        expected = detector.colored(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
        actual = detector.direct(crop)
        self.assertEqual(len(actual), len(expected))
        for x, y in zip(actual, expected, strict=True):
            self.assertEqual((x["profiles"], x["area"]), (y["profiles"], y["area"]))
            np.testing.assert_array_equal(x["p"], y["p"])

    def test_no_target_on_first_frame_and_a_late_second_target(self):
        app = self.start(scene())
        self.assertEqual(app.scan.discs, [])
        app.preview(scene(dict(x=140, body=RED, color=YELLOW)), Stamp(1, 0.01, "device"))
        click(app, 140)
        first = app.proposals[0]
        app.scan.next_scan = 0.0
        with patch("colliding.candidates.detect_candidates", wraps=detect_candidates) as scan:
            app.preview(pair(4), Stamp(5, 0.05, "device"))
            scan.assert_not_called()
            self.assertEqual(len(app.scan.discs), 1)
            app.refresh_selection()  # 已选后，只有主动重扫才发现新进入的盘。
            scan.assert_called_once()
        self.assertEqual(len(app.scan.discs), 2)
        click(app, 451)
        self.assertIs(app.proposals[0], first)
        self.assertEqual(len(app.proposals), 2, app.message)
        app.preview(pair(8), Stamp(9, 0.09, "device"))
        self.assertEqual([float(r[2]) for r in app.readings()], [148.0, 447.0])
        self.assertFalse(app.records)

    def test_mouse_down_locks_object_not_old_click_coordinates(self):
        app = self.start(pair())
        app.mouse(cv2.EVENT_LBUTTONDOWN, 455, 160)
        for i in range(1, 15):
            app.preview(pair(i * 5), Stamp(i, i / 30, "host"))
        self.assertIsNone(app.scan.hit((455, 160)))
        app.mouse(cv2.EVENT_LBUTTONUP, 455, 160)
        self.assertEqual(len(app.proposals), 1, app.message)
        self.assertAlmostEqual(float(app.readings()[0][2]), 385, delta=0.25)
        app.preview(pair(75), Stamp(15, 0.5, "host"))
        self.assertAlmostEqual(float(app.readings()[0][2]), 380, delta=0.25)
        self.assertFalse(app.records)

    def test_crossing_order_and_cancel_reselect_without_rescan(self):
        def image(i):
            return scene(
                dict(x=120 + 5 * i, y=90, body=RED, color=YELLOW, angle=2 * i),
                dict(x=520 - 5 * i, y=245, body=BLUE, color=YELLOW, angle=-2 * i),
                dict(x=50 + i, y=240, color=GREEN),
            )

        app = self.start(image(0))
        empty = Mock()
        empty.poll.return_value = []
        click(app, 520, 245)
        for i in range(1, 56):
            app.preview(image(i), Stamp(i, i / 30, "host"), empty)
            if i == 6:
                click(app, 120 + 5 * i, 90)
            if i == 12:
                click(app, 120 + 5 * i, 90)
                self.assertEqual(len(app.proposals), 1)
            if i == 13:
                click(app, 120 + 5 * i, 90)
                self.assertEqual(len(app.proposals), 2, app.message)
        self.assertEqual([t.lost for t in app.proposals], [0, 0])
        self.assertEqual(len(app.scan.discs), 3)
        app.confirm()
        app.track_frame(image(56), Stamp(168, 1.86, "host"))
        np.testing.assert_allclose([r.x for r in app.records[0]], [240, 400], atol=0.5)

    def test_partial_occlusion_during_calibration_does_not_erase_the_other_pick(self):
        app = self.start(scene(dict(x=110), dict(x=450, color=BLUE)), calibrated=False)
        click(app, 450)
        click(app, 110)
        for i in range(1, 8):
            app.preview(
                scene(dict(x=110 + 2 * i), dict(x=450 - i, color=BLUE, hide=(0,) if i == 7 else ())),
                Stamp(i, i / 30, "device"),
            )
        app.calibrate(np.diag([2.0, 2.0, 1.0]))
        self.assertEqual(len(app.proposals), 2)
        self.assertFalse(app.proposals[0].trusted.all())
        self.assertAlmostEqual(float(app.readings()[1][2]), 248, delta=0.5)
        for i in range(8, 13):
            app.preview(
                scene(dict(x=110 + 2 * i), dict(x=450 - i, color=BLUE)), Stamp(i, i / 30, "device")
            )
        self.assertTrue(all(tr.trusted.all() for tr in app.proposals))
        np.testing.assert_allclose([float(r[2]) for r in app.readings()], [876, 268], atol=0.5)

    def test_late_scan_never_overlays_a_stale_candidate(self):
        app = self.start(scene())
        stale = detect_candidates(scene(dict(x=140)))
        discovery = Mock()
        discovery.poll.side_effect = [stale, detect_candidates(scene(dict(x=455)))]
        app.preview(scene(), Stamp(1, 0.01, "host"), discovery)
        self.assertEqual(app.scan.discs, [])
        current = scene(dict(x=462))
        app.preview(current, Stamp(2, 0.02, "host"), discovery)
        self.assertEqual(len(app.scan.discs), 1)
        self.assertAlmostEqual(app.scan.discs[0].center[0], 462, delta=0.25)
        self.assertIs(app.scan.frame, current)
        self.assertIsNone(app.scan.hit((140, 160)))

    def test_native_circle_down_and_up_with_clipped_edge_and_no_motion_event(self):
        app = self.start(scene(dict(x=36), dict(x=150, color=BLUE)))
        app.mouse(cv2.EVENT_LBUTTONDOWN, 36, 160)
        app.mouse(cv2.EVENT_LBUTTONUP, 85, 160)
        self.assertEqual(len(app.proposals), 1, app.message)
        tr = app.proposals[0]
        self.assertAlmostEqual(tr.pixel.mean(0)[0], 36, delta=0.25)
        self.assertGreater(len(tr.initial["selection"]), 80)
        self.assertFalse(app.records)
