"""High-rate live capture: a missing disc must not expand the work for every other disc."""

import math
import unittest
from unittest.mock import patch

import cv2

from colliding.timing import Stamp
from tests.scenes import BLUE, RED, prepare, region, scene


class RecoveryBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)

    @staticmethod
    def pair(i, b=None):
        return scene(dict(x=110 + i, color=RED), dict(x=b, color=BLUE) if b else None)

    def recording(self, *, fps=150, live=True):
        first = self.pair(0, 455)
        app = prepare(self, first, [region(110), region(455)], span=4, fps=fps, live=live)
        if live:
            app.track_frame(first, Stamp(0, 0, "device"))
        return app

    def test_long_absence_keeps_measuring_and_recovers_between_peer_checks(self):
        app = self.recording()
        a, b = app.trackers
        self.assertIsNotNone(b.detector.contrast)
        box = b.neighborhood(app.clean_frame.shape)
        app.track_frame(self.pair(1), Stamp(1, 1 / 150, "device"))
        self.assertEqual(b.lost, 1)
        # After the first miss the old path repeatedly ran weak-contrast segmentation
        # in a growing patch, only to require three hard detections in this smaller box.
        with (
            patch.object(b.detector, "soft_blobs", side_effect=AssertionError("large fallback")),
            patch.object(a, "_flow", side_effect=AssertionError("stable disc left direct path")),
        ):
            for i in range(2, 40):
                app.track_frame(self.pair(i), Stamp(i, i / 150, "device"))
                left, right = app.records[-1]
                self.assertEqual((left.status, left.x), ("tracked", 110 + i))
                self.assertFalse(right.valid)
                self.assertTrue(math.isnan(right.x))
                self.assertEqual(right.status, "lost")
                diag = app.diagnostics[-1]["objects"]
                self.assertEqual(diag[0]["route"], "direct")
                self.assertGreaterEqual(diag[1]["match_ms"], 0)
                if i - 1 in (1, 2, 5, 12, 24, 36):
                    self.assertEqual(diag[1]["route"], "reidentify")
                else:
                    self.assertEqual(diag[1]["route"], "recovery_probe")
                    self.assertEqual(diag[1]["color_search_boxes"], [box])
                    self.assertEqual(
                        diag[1]["color_search_pixels"], (box[2] - box[0]) * (box[3] - box[1])
                    )
            self.assertFalse(b.recheck_due)
            app.track_frame(self.pair(40, 438), Stamp(40, 40 / 150, "device"))
        self.assertEqual(app.records[-1][1].status, "checking")
        self.assertEqual(app.records[-1][1].x, 438)
        # All three search passes (own probe, A and B) must be reported.
        self.assertEqual(b.last_diag["route"], "reidentify")
        self.assertEqual(len(b.last_diag["color_search_boxes"]), 3)
        for i in range(41, 51):
            app.track_frame(self.pair(i, 438), Stamp(i, i / 150, "device"))
        self.assertEqual([r[1].status for r in app.records[40:43]], ["checking", "checking", "tracked"])
        self.assertTrue(all(r[0].has_velocity for r in app.records[2:-2]))
        self.assertFalse(any(r[1].has_velocity for r in app.records[:44]))
        self.assertTrue(app.records[44][1].has_velocity)
        self.assertEqual([r[0].timing.stamp.number for r in app.records], list(range(51)))
        self.assertEqual(app.timeline.missing, 0)
        self.assertEqual(len(app.frames), 51)

    def test_pause_forces_full_identity_check_even_between_scheduled_checks(self):
        app = self.recording(fps=120)
        for i in range(1, 9):
            app.track_frame(self.pair(i), Stamp(i, i / 120, "device"))
        self.assertFalse(app.trackers[1].recheck_due)
        app.stop()
        app.start()
        swapped = scene(dict(x=450, color=RED), dict(x=119, color=BLUE))
        app.track_frame(swapped, Stamp(125, 125 / 120, "device"))
        self.assertEqual([r.x for r in app.records[-1]], [450, 119])
        self.assertTrue(all(tr.last_diag["route"] == "reidentify" for tr in app.trackers))
        self.assertEqual(app.records[-1][0].timing.break_reason, "resume")

    def test_small_source_gap_is_not_a_trigger_for_expanded_recovery(self):
        app = self.recording(fps=120)
        for i in (1, 2, 3, 5, 6, 7):
            app.track_frame(self.pair(i), Stamp(i, i / 120, "device"))
        a, b = app.records[4]
        self.assertEqual(a.timing.gap, 1)
        self.assertEqual(a.timing.break_reason, "dropped")
        self.assertFalse(a.has_velocity)
        self.assertFalse(b.valid)
        self.assertEqual(app.diagnostics[4]["objects"][1]["route"], "recovery_probe")
        self.assertEqual(app.timeline.missing, 1)

    def test_original_search_for_files_and_lower_rates(self):
        for live, fps in ((False, 150), (True, 60)):
            with self.subTest(live=live, fps=fps):
                app = self.recording(fps=fps, live=live)
                for i in range(1, 5):
                    number = i if live else i + 1
                    basis = "device" if live else "file_fps"
                    app.track_frame(self.pair(i), Stamp(number, i / fps, basis))
                self.assertEqual(app.trackers[1].last_diag["route"], "flow_geometry")
                self.assertEqual(app.records[-1][1].status, "lost")
