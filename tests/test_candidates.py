"""首帧自动扫描、显式选择、遮挡及切换画面。无需桌面和摄像头。"""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from colliding.candidates import detect_candidates
from colliding.experiment import StableApp
from colliding.timing import Stamp
from tests.scenes import BLUE, GREEN, RED, YELLOW, region, scene, select


def click(app, x, y=160):
    app.mouse(cv2.EVENT_LBUTTONDOWN, x, y)
    app.mouse(cv2.EVENT_LBUTTONUP, x, y)


def pair(i=0):
    return scene(
        dict(x=140 + i, body=RED, color=YELLOW),
        dict(x=455 - i, body=BLUE, color=YELLOW, radius=55),
    )


class SelectionTests(unittest.TestCase):
    def app(self, frame=None, live=False):
        app = StableApp(pair() if frame is None else frame, 100)
        self.addCleanup(app.close)
        app.live_source = live
        return app

    def test_repository_example_is_detected_before_calibration(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "input-example.jpg"
        raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        app = self.app(raw)
        self.assertEqual(len(app.scan.discs), 1)
        disk = app.scan.discs[0]
        np.testing.assert_allclose(disk.center, [855, 342], atol=4)
        self.assertTrue(all(app.scan.hit(p) == 0 for p in disk.pixel))
        click(app, 855, 342)
        app.calibrate(np.eye(3))
        self.assertEqual(len(app.proposals), 1, app.message)
        app.confirm()
        self.assertTrue(app.records[0][0].valid)

    def test_multiple_groups_direction_mark_blur_and_no_false_collinear_group(self):
        raw = scene(
            dict(x=100, body=RED, color=YELLOW),
            dict(x=235, color=GREEN),
            dict(x=375, color=BLUE),
            dict(x=510, body=BLUE, color=YELLOW, tip=GREEN),
            blur=1.5,
        )
        detected = detect_candidates(raw)
        np.testing.assert_allclose([d.center[0] for d in detected], [100, 235, 375, 510], atol=1)
        self.assertFalse(detect_candidates(scene()))
        line = scene(*(dict(x=x, hide=(0, 1)) for x in (200, 250, 300)))
        self.assertFalse(detect_candidates(line))
        self.assertFalse(detect_candidates(scene(dict(x=120, hide=(0,)))))

    def test_initial_scan_does_not_spend_its_spot_budget_on_a_perforated_table(self):
        # 标记在 findContours 顺序中排在 4096 个孔之后。首扫和预览扫描都要保留两个盘。
        bg = np.full((1240, 1624, 3), 39, np.uint8)
        for x in range(202, 1400, 11):
            for y in range(50, 1100, 11):
                cv2.circle(bg, (x, y), 2, (8, 8, 8), -1)
        pic = scene(
            dict(x=630, y=648, r=18, arm=52, radius=86, body=(47, 47, 47), color=(6, 6, 6)),
            dict(x=1028, y=648, r=14, arm=43, radius=72, body=(36, 40, 42), color=(6, 6, 6)),
            shape=bg.shape[:2],
        )
        pic = np.where(pic == 239, bg, pic).astype(np.uint8)

        def camera(image):
            bgr = cv2.GaussianBlur(image, (5, 5), 0.9)
            mosaic = np.empty(bgr.shape[:2], np.uint8)
            for y, x, c in ((0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)):
                mosaic[y::2, x::2] = bgr[y::2, x::2, c]
            return cv2.cvtColor(mosaic, cv2.COLOR_BayerRGGB2BGR)

        blank, frame = camera(bg), camera(pic)
        for quick in (False, True):
            self.assertEqual(detect_candidates(blank, quick=quick), [])
            hits = detect_candidates(frame, quick=quick)
            np.testing.assert_allclose([d.center for d in hits], [[630, 648], [1028, 648]], atol=1)

    def test_pending_is_not_recording_and_only_clicked_disc_is_measured(self):
        frame = pair()
        original = frame.copy()
        app = self.app(frame)
        self.assertEqual(len(app.scan.discs), 2)
        app.calibrate(np.eye(3))
        self.assertFalse(app.proposals)
        click(app, 320)
        with self.assertRaises(ValueError):
            app.confirm()
        self.assertIsNone(app.frames)
        self.assertFalse(app.records)
        self.assertFalse(app.readings())
        preview = app.idle_image()
        click(app, 455, 132)  # 点击右盘的一个标记，选择的是整个盘
        self.assertFalse(np.array_equal(app.idle_image(), preview))
        np.testing.assert_array_equal(frame, original)
        self.assertEqual(len(app.readings()), 1)
        app.confirm()
        for i in range(1, 10):
            app.track_frame(pair(i), Stamp(i + 1, i / 100, "file_fps"))
        objects = app.initial_info()["objects"]
        self.assertEqual([(d["candidate_id"], d["label"]) for d in objects], [(2, "A")])
        self.assertEqual(len(app.records), 10)
        for i, rows in enumerate(app.records):
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0].drawing[0]), 3)
            self.assertAlmostEqual(rows[0].x, 455 - i, delta=0.25)

    def test_preselection_survives_calibration_and_can_be_toggled(self):
        app = self.app(live=True)
        click(app, 455)
        click(app, 140)
        self.assertEqual(app.scan.selected, [1, 0])
        for i in range(1, 16):
            app.preview(pair(5 * i), Stamp(i, i / 30, "device"))
        self.assertEqual(app.scan.selected, [1, 0])
        self.assertIsNone(app.scan.hit((455, 160)))
        self.assertEqual(app.scan.hit((380, 160)), 1)
        self.assertIs(app.clean_frame, app.scan.frame)
        app.calibrate(np.diag([2.0, 3.0, 1.0]))
        self.assertEqual(len(app.proposals), 2)
        self.assertFalse(app.scan.selected)
        self.assertAlmostEqual(app.proposals[0].reference.mean(0)[0], 760, delta=0.5)
        click(app, 380)
        self.assertEqual([(tr.initial["candidate_id"]) for tr in app.proposals], [1])
        click(app, 215)
        self.assertFalse(app.proposals)
        click(app, 380)
        click(app, 215)
        app.confirm()
        app.track_frame(pair(76), Stamp(16, 0.51, "device"))
        self.assertEqual([obj["candidate_id"] for obj in app.initial_info()["objects"]], [2, 1])
        self.assertEqual(len(app.records[0]), 2)
        np.testing.assert_allclose([row.x for row in app.records[0]], [758, 432], atol=0.5)

    def test_strong_disc_outline_is_not_a_duplicate_of_each_inner_marker(self):
        image = scene(
            dict(x=210, y=250, r=8, arm=44, body=RED, color=YELLOW, radius=72),
            dict(x=580, y=295, r=8, arm=44, body=BLUE, color=YELLOW, radius=75),
            shape=(720, 900),
        )
        discs = detect_candidates(image)
        np.testing.assert_allclose([d.center for d in discs], [(210, 250), (580, 295)], atol=0.5)

    def test_manual_fallback_when_scan_fails(self):
        with patch("colliding.candidates.detect_candidates", side_effect=cv2.error("bad scan")):
            app = self.app()
        app.calibrate(np.eye(3))
        self.assertFalse(app.scan.discs)
        select(app, region(140))
        self.assertEqual(len(app.proposals), 1, app.message)
        self.assertNotIn("candidate_id", app.proposals[0].initial)

    def test_live_refresh_preserves_choice_and_partial_start_keeps_both_ids(self):
        app = self.app(live=True)
        app.calibrate(np.eye(3))
        click(app, 455)
        first = app.proposals[0]
        for i in range(1, 20):
            app.preview(pair(5 * i), Stamp(3 * i, i * 0.03, "device"))
        app.refresh_selection()
        self.assertEqual(app.proposals, [first])
        self.assertIsNone(app.scan.hit((455, 160)))
        click(app, 235)
        self.assertEqual(len(app.proposals), 2)
        self.assertEqual(app.records, [])
        self.assertIsNone(app.journal)
        self.assertIsNone(app.frames)
        app.confirm()
        only_b = scene(dict(x=236, body=RED, color=YELLOW))
        app.track_frame(only_b, Stamp(58, 0.58, "device"))
        self.assertEqual(app.state, "RUN")
        a, b = app.records[0]
        self.assertEqual((a.object_id, b.object_id), (1, 2))
        self.assertFalse(a.valid)
        self.assertAlmostEqual(b.x, 236, delta=0.25)
        self.assertEqual(b.timing.elapsed, 0)
        for i in range(97, 104):
            app.track_frame(pair(i), Stamp(i - 38, (i - 38) / 100, "device"))
        a, b = app.records[-1]
        self.assertTrue(a.identity_valid and b.identity_valid)
        np.testing.assert_allclose([a.x, b.x], [352, 243], atol=0.5)

    def test_unselected_neighbour_is_not_used_to_fill_an_occlusion(self):
        for changes in [dict(radius=46), dict(color=(8, 146, 246)), dict(r=8), dict(body=BLUE), {}]:
            with self.subTest(other=changes):

                def frame(x, y, changes=changes):
                    other = dict(x=y, body=RED, color=YELLOW)
                    other.update(changes)
                    return scene(dict(x=x, body=RED, color=YELLOW) if x else None, other)

                app = self.app(frame(170, 335), live=True)
                app.calibrate(np.eye(3))
                click(app, 170)
                app.confirm()
                series = [
                    (170, 335),
                    (185, 325),
                    (205, 313),
                    (None, 310),
                    (None, 315),
                    (None, 318),
                    (None, 330),
                    (170, 335),
                    (170, 335),
                ]
                for i, (x, y) in enumerate(series):
                    app.track_frame(frame(x, y), Stamp(i, i / 100, "device"))
                    (row,) = app.records[-1]
                    if x is None or (i >= 3 and not changes):
                        self.assertFalse(row.valid, (i, row.x))
                    else:
                        self.assertTrue(row.valid, (i, row.status))
                        self.assertAlmostEqual(row.x, x, delta=0.5)
                app.close()

    def test_single_selection_after_pause_cannot_switch_to_similar_radius(self):
        def at(x, y):
            return scene(
                dict(x=x, body=RED, color=YELLOW),
                dict(x=y, body=RED, color=YELLOW, radius=48),
            )

        app = self.app(at(160, 430), live=True)
        app.calibrate(np.eye(3))
        click(app, 160)
        app.confirm()
        app.track_frame(at(160, 430), Stamp(1, 0, "device"))
        app.stop()
        app.start()
        app.track_frame(at(430, 160), Stamp(101, 1, "device"))
        (row,) = app.records[-1]
        # 另一只盘占据原位置，所选盘移到远处：既不能借用它，也不能全图追过去。
        self.assertFalse(row.valid)
        self.assertEqual(row.timing.break_reason, "resume")
        tr = app.trackers[0]
        self.assertEqual(tr.last_diag["rejected_other"], 1)
        self.assertTrue(all(box[2] < 430 for box in tr.last_diag["color_search_boxes"]))
        for i in range(102, 105):
            app.track_frame(at(164, 430), Stamp(i, (i - 1) / 100, "device"))
        self.assertEqual(app.records[-1][0].status, "tracked")
        self.assertAlmostEqual(app.records[-1][0].x, 164, delta=0.5)
