"""单盘预算用实际搜索面积、调用路径和恢复帧数约束，不依赖运行机器的时钟。"""

import json
import math
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from colliding.experiment import StableApp
from colliding.timing import Stamp
from tests.scenes import BLUE, RED, YELLOW, prepare, region, scene
from tests.test_candidates import click, pair
from tests.test_live_selection import low_light


class LocalTracking(unittest.TestCase):
    def test_shared_mask_trim_preserves_edge_rules_coordinates_and_order(self):
        # 裁掉的只应是空白。极靠边的完整点不能因裁剪被排除，碰到原边缘的点仍要排除。
        from colliding.markers import MarkerDetector

        detector = MarkerDetector.__new__(MarkerDetector)
        detector.area_limit = 1000
        blank = np.zeros((193, 249), np.uint8)
        self.assertEqual(detector._components(blank), [])
        for margin in (0, 1, 32, 33):
            mask = blank.copy()
            cv2.rectangle(mask, (margin, 61), (margin + 7, 67), 255, -1)
            cv2.circle(mask, (147, 137), 11, 255, -1)
            cv2.circle(mask, (93, 99), 8, 255, -1)
            cv2.rectangle(mask, (239 - margin, 182 - margin), (248 - margin, 192 - margin), 255, -1)
            with patch("colliding.markers.cv2.boundingRect", return_value=(0, 0, 249, 193)):
                baseline = detector._components(mask)
            with patch(
                "colliding.markers.cv2.connectedComponentsWithStats",
                wraps=cv2.connectedComponentsWithStats,
            ) as classify:
                actual = detector._components(mask)
            self.assertEqual(len(actual), 2 if margin == 0 else 4)
            self.assertEqual([d["area"] for d in actual], [d["area"] for d in baseline])
            np.testing.assert_array_equal([d["p"] for d in actual], [d["p"] for d in baseline])
            if margin > 1:
                self.assertLess(classify.call_args.args[0].size, mask.size)

    def test_select_before_calibration_stops_automatic_discovery(self):
        app = StableApp(pair(), 150)
        self.addCleanup(app.close)
        app.live_source = True
        discovery = Mock()
        discovery.poll.return_value = []
        click(app, 140)
        with patch("colliding.candidates.detect_candidates", side_effect=AssertionError("重新全图扫描")):
            app.preview(pair(4), Stamp(2, 0.02, "host"), discovery)
            self.assertAlmostEqual(app.scan.picks[0].pixel.mean(0)[0], 144, delta=0.25)
            app.calibrate(np.eye(3))
            app.preview(pair(8), Stamp(3, 0.03, "host"), discovery)
            self.assertAlmostEqual(app.proposals[0].pixel.mean(0)[0], 148, delta=0.25)
            discovery.poll.assert_not_called()
            # 初次已找到的另一盘仍就近更新，既可补选 B，也可撤销回到单盘。
            click(app, 447)
            self.assertEqual(len(app.proposals), 2)
            app.undo()
            app.preview(pair(10), Stamp(4, 0.04, "host"), discovery)
            self.assertEqual(app.proposals[0].last_diag["route"], "single_local")
            self.assertFalse(app.records)
            self.assertIsNone(app.frames)
            app.undo()
            app.preview(pair(12), Stamp(5, 0.05, "host"), discovery)
            discovery.poll.assert_called_once()

    def test_repeated_mvs_gaps_do_not_reset_local_recovery_or_bridge_velocity(self):
        first = low_light()
        moved = low_light(5)
        blank = first.copy()
        blank[350:550, 1095:1295] = 35
        app = StableApp(first, 150)
        self.addCleanup(app.close)
        app.live_source = True
        app.calibrate(np.eye(3))
        app.diff_span = 2
        click(app, 1196, 454)
        tr = app.proposals[0]
        with (
            patch("colliding.candidates.detect_candidates", side_effect=AssertionError("不应全图扫描")),
            patch("colliding.tracking.assign", side_effect=AssertionError("不应跨盘分配")),
            patch.object(tr, "propose", side_effect=AssertionError("不应生成多盘假设")),
            patch.object(tr.detector, "search", wraps=tr.detector.search) as query,
            patch("cv2.calcOpticalFlowPyrLK", wraps=cv2.calcOpticalFlowPyrLK) as lk,
        ):
            app.preview(first, Stamp(1, 0, "device"))
            app.confirm()
            # 一次短暂遮挡，随后每次源帧号都跳十余帧，再恢复正常。
            numbers = [2, 3, 16, 30, 41, 56, 69, 70, 71, 72]
            for k, n in enumerate(numbers):
                img = first if k == 0 else blank if k == 1 else moved
                app.track_frame(img, Stamp(n, n / 150, "mvs_frame_rate", sequence=k + 1))
                self.assertEqual(tr.last_diag["route"], "single_local")
                self.assertLess(
                    tr.last_diag["color_search_pixels"], 0.08 * first.shape[0] * first.shape[1]
                )
            self.assertGreater(lk.call_count, 2)
            self.assertGreaterEqual(query.call_count, len(numbers))
            for call in query.call_args_list:
                x, y, r, b = call.args[1]
                self.assertLess((r - x) * (b - y), 100000)
            for call in lk.call_args_list:
                prev, cur = call.args[:2]
                self.assertEqual(prev.shape, cur.shape)
                self.assertLess(prev.size, 100000)

        rows = [r for (r,) in app.records]
        self.assertEqual(
            [r.status for r in rows], ["tracked", "lost", "checking", "checking"] + ["tracked"] * 6
        )
        self.assertEqual(app.timeline.missing, numbers[-1] - numbers[0] + 1 - len(rows))
        self.assertEqual(rows[0].timing.elapsed, 0)
        self.assertTrue(all(not r.has_velocity for r in rows[:7]))
        self.assertTrue(rows[7].has_velocity)
        self.assertAlmostEqual(rows[-1].x, 1201, delta=0.2)
        self.assertEqual(app.initial_info()["tracking_mode"], "single_local")
        self.assertEqual(len(app.frames), len(rows))
        json.dumps(list(app.diagnostics), allow_nan=False)

    def test_resume_or_counter_reset_does_not_reuse_partial_votes(self):
        image = scene(dict(x=123))
        for reason in ("resume", "source_reset"):
            with self.subTest(reason=reason):
                a = prepare(self, image, [region(123)], fps=150)
                for index, f in enumerate((image, scene(), image, image), 10):
                    a.track_frame(f, Stamp(index, index / 150, "device"))
                self.assertEqual(a.records[-1][0].status, "checking")
                if reason == "resume":
                    a.stop()
                    a.start()
                for k in range(3):
                    number = k + (20 if reason == "resume" else 1)
                    a.track_frame(image, Stamp(number, (k + 20) / 150, "device"))
                self.assertEqual(a.records[-3][0].timing.break_reason, reason)
                self.assertEqual(
                    [r.status for (r,) in a.records[-3:]], ["checking", "checking", "tracked"]
                )
                a.close()

    def test_distant_object_does_not_trigger_any_full_frame_reacquisition(self):
        initial = scene(dict(x=120))
        far = scene(dict(x=490))
        a = prepare(self, initial, [region(120)], fps=150)
        a.track_frame(initial, Stamp(1, 0, "device"))
        with patch("colliding.candidates.detect_candidates", side_effect=AssertionError("全图搜索")):
            for n in range(2, 32):
                a.track_frame(far, Stamp(15 * n, n / 10, "device"))
                self.assertFalse(a.records[-1][0].valid)
                self.assertTrue(all(b[2] < 300 for b in a.trackers[0].last_diag["color_search_boxes"]))
        self.assertEqual(a.state, "STOP")
        self.assertTrue(a.tracking_lost)
        self.assertEqual(a.frame_id, 31)

    def test_translation_rotation_reversal_with_failed_flow(self):
        def pic(i):
            x = 120 + 12 * min(i, 80 - i)
            return scene(
                dict(x=x, arm=40, r=10, body=BLUE, radius=60, color=YELLOW, angle=4 * i),
                dict(x=730, y=260, body=RED, color=YELLOW),
                shape=(400, 860),
            ), x

        first, x = pic(0)
        a = prepare(self, first, [region(x, half=66)], fps=150, span=6)
        for i in range(81):
            image, x = pic(i)
            if i == 15:
                with patch("cv2.calcOpticalFlowPyrLK", side_effect=cv2.error("no flow")):
                    a.track_frame(image, Stamp(i, i / 150, "device"))
                self.assertTrue(a.trackers[0].last_diag["flow_error"])
            else:
                a.track_frame(image, Stamp(i, i / 150, "device"))
            (row,) = a.records[-1]
            self.assertEqual(row.status, "tracked", i)
            self.assertAlmostEqual(row.x, x, delta=0.5)
            self.assertAlmostEqual(row.y, 160, delta=0.5)
        self.assertAlmostEqual(a.records[20][0].vx, 1800, delta=16)
        self.assertAlmostEqual(a.records[60][0].vx, -1800, delta=16)
        self.assertAlmostEqual(a.records[40][0].omega, math.radians(600), delta=0.6)
