"""Use the actual selection, geometry, association and motion code; no canned detections."""

import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from colliding.timing import Stamp, disc_label
from colliding.tracking import Model, RigidTracker, assign
from tests.scenes import BLUE, GREEN, RED, YELLOW, prepare, region, scene, select


class MultiDisc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)

    def test_select_multiple_undo_replace_duplicate_and_bad_input(self):
        pic = scene(dict(x=120), dict(x=300, color=GREEN), dict(x=480, color=BLUE))
        original = pic.copy()
        a = prepare(self, pic, [region(300), region(120)], start=False)
        self.assertEqual(disc_label(27), "AA")
        select(a, region(120))
        self.assertIn("重复", a.message)
        select(a, [(2, 5), (3, 6)])
        self.assertEqual(len(a.proposals), 2)
        a.replace(0)
        select(a, region(120))
        self.assertEqual(a.replace_index, 0)
        self.assertEqual(a.proposals[0].pixel.mean(0)[0], 300)
        a.undo()
        a.replace(0)
        select(a, region(480))
        self.assertEqual(a.proposals[0].pixel.mean(0)[0], 480)
        select(a, region(300))
        self.assertEqual(len(a.proposals), 3)
        a.undo()
        self.assertEqual(len(a.proposals), 2)
        self.assertTrue(np.array_equal(original, a.clean_frame))
        self.assertFalse(np.array_equal(a.idle_image(), original))
        self.assertTrue(np.array_equal(original, pic))

    def test_arbitrary_count_stable_order_and_separate_velocities(self):
        positions = (485, 115, 300, 650)
        velocities = (-2, 1, 0, 2)

        def draw(i):
            return scene(
                *(
                    dict(x=x + i * v, r=r, color=c)
                    for x, v, r, c in zip(
                        positions, velocities, (6, 6, 8, 7), (RED, GREEN, RED, BLUE), strict=True
                    )
                ),
                shape=(360, 820),
            )

        a = prepare(self, draw(0), [region(x) for x in positions])
        for i in range(18):
            a.track_frame(draw(i), Stamp(i, i / 100, "device"))
        self.assertEqual(len(a.records), 18)
        self.assertEqual(len(a.records[0]), 4)
        for i, rows in enumerate(a.records):
            for n, row in enumerate(rows):
                self.assertEqual(row.object_id, n + 1)
                self.assertAlmostEqual(row.x, positions[n] + i * velocities[n], places=4)
                self.assertEqual(row.status, "tracked")
                if 5 <= i < 13:
                    self.assertAlmostEqual(row.vx, velocities[n] * 100)
                    self.assertTrue(row.reliable)
                else:
                    self.assertFalse(row.has_velocity)

    def test_short_occlusion_does_not_steal_neighbour(self):
        # 两个独立上游跟踪器会在 x=310 同时报告三个可靠点。
        def draw(x, y):
            return scene(dict(x=x) if x else None, dict(x=y, r=9))

        a = prepare(self, draw(170, 310), [region(170), region(310)], span=4)
        for i, (x, y) in enumerate([(170, 310)] * 5 + [(200, 280), (None, 310)] + [(170, 310)] * 8):
            a.track_frame(draw(x, y), Stamp(i, i / 100, "device"))
            p, q = a.records[-1]
            self.assertAlmostEqual(q.x, y, places=2)
            self.assertEqual(q.status, "tracked")
            if x is None:
                self.assertFalse(p.valid)
                self.assertTrue(math.isnan(p.x))
            else:
                self.assertAlmostEqual(p.x, x, places=2)
        self.assertEqual([r[0].status for r in a.records[7:10]], ["checking", "checking", "tracked"])
        self.assertTrue(all(not r[0].has_velocity for r in a.records[4:9]))
        self.assertTrue(a.records[6][1].has_velocity)
        self.assertEqual(a.state, "RUN")

    def test_body_color_or_disc_radius_even_with_identical_marker_triangles(self):
        for color, radius in [(BLUE, 44), (RED, 62)]:
            with self.subTest(color=color, radius=radius):

                def draw(x, y, color=color, radius=radius):
                    return scene(
                        dict(x=x, body=RED, color=YELLOW, radius=44) if x else None,
                        dict(x=y, body=color, color=YELLOW, radius=radius),
                    )

                a = prepare(self, draw(170, 335), [region(170, half=70), region(335, half=70)])
                first, second = a.trackers
                if color == RED:
                    self.assertGreater(second.radius / first.radius, 1.3)
                for i, (x, y) in enumerate(
                    [
                        (170, 335),
                        (190, 315),
                        (200, 310),
                        (None, 310),
                        (None, 310),
                        (None, 310),
                        (185, 325),
                        (170, 335),
                    ]
                ):
                    a.track_frame(draw(x, y), Stamp(i, i / 100, "device"))
                    left, right = a.records[-1]
                    self.assertAlmostEqual(right.x, y, delta=0.5)
                    if x is not None:
                        self.assertAlmostEqual(left.x, x, delta=0.5)
                    else:
                        self.assertFalse(left.valid)
                self.assertEqual(a.state, "RUN")

    def test_crossing_horizontal_order_does_not_relabel(self):
        # 不同颜色的盘在不同纵向位置交会，左右顺序交换。
        def draw(i):
            return scene(
                dict(x=130 + 5 * i, y=105, body=RED, color=YELLOW),
                dict(x=330 - 5 * i, y=215, body=BLUE, color=YELLOW),
            )

        a = prepare(self, draw(0), [region(130, 105, 55), region(330, 215, 55)])
        for i in range(42):
            a.track_frame(draw(i), Stamp(i, i / 100, "device"))
            left, right = a.records[-1]
            self.assertAlmostEqual(left.x, 130 + 5 * i)
            self.assertAlmostEqual(right.x, 330 - 5 * i)
            self.assertAlmostEqual(left.y, 105)
        self.assertGreater(a.records[-1][0].x, a.records[-1][1].x)

    def test_same_color_small_radius_difference_switch_after_occlusion(self):
        # 盘面、三点尺寸、布局、点色全相同。遮挡期间两盘换边，同时发生转动。
        def draw(x, y, angle=0):
            return scene(
                dict(x=x, body=BLUE, color=YELLOW, radius=44, angle=angle),
                dict(x=y, body=BLUE, color=YELLOW, radius=46, angle=-2 * angle),
            )

        first = draw(180, 460)
        a = prepare(self, first, [region(180, half=60), region(460, half=60)], span=2)
        a.track_frame(first, Stamp(0, 0.0, "device"))
        for i in range(1, 5):
            a.track_frame(scene(), Stamp(i, i / 100, "device"))
        for i in range(5, 12):
            frame = draw(460, 180, i * 3)
            left = cv2.GaussianBlur(frame[:, :320], (0, 0), 2.0)
            frame[:, :320] = (left * 0.9).astype(np.uint8)
            compressed = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])[1]
            a.track_frame(cv2.imdecode(compressed, cv2.IMREAD_COLOR), Stamp(i, i / 100, "device"))
            for r, x in zip(a.records[-1], (460, 180), strict=True):
                self.assertAlmostEqual(r.x, x, delta=1.0)
                self.assertEqual(r.identity_valid, i >= 7)
        self.assertTrue(all(not r.has_velocity for rows in a.records[:8] for r in rows))
        self.assertTrue(all(r.has_velocity for r in a.records[8]))

    def test_only_subtle_dot_color_or_direction_marker_identifies_after_pause(self):
        for changed in (dict(color=(8, 148, 246)), dict(tip=GREEN)):
            with self.subTest(changed=changed):

                def draw(x, y, changed=changed):
                    other = dict(x=y, body=BLUE, color=YELLOW)
                    other.update(changed)
                    return scene(dict(x=x, body=BLUE, color=YELLOW), other)

                first = draw(150, 460)
                a = prepare(self, first, [region(150, half=55), region(460, half=55)])
                a.track_frame(first, Stamp(1, 0, "device"))
                a.stop()
                a.start()
                a.track_frame(draw(460, 150), Stamp(80, 0.79, "device"))
                left, right = a.records[-1]
                self.assertEqual(left.timing.break_reason, "resume")
                self.assertEqual((left.x, right.x), (460, 150))

    def test_no_identifying_evidence_after_both_disappear_does_not_guess(self):
        first = scene(dict(x=180), dict(x=460))
        a = prepare(self, first, [region(180), region(460)])
        for i, frame in enumerate((first, scene(), first, first)):
            a.track_frame(frame, Stamp(i, i / 100, "device"))
        self.assertTrue(all(r.status == "ambiguous" and not r.valid for r in a.records[-1]))

    def test_rotating_same_markers_touch_then_reverse(self):
        def draw(i):
            delta = 52 + abs(i - 12) * 12
            return scene(
                dict(x=320 - delta, body=BLUE, radius=44, color=YELLOW, angle=5 * i),
                dict(x=320 + delta, body=BLUE, radius=60, color=YELLOW, angle=-4 * i),
            )

        a = prepare(self, draw(0), [region(124, half=65), region(516, half=65)], span=6)
        for i in range(25):
            a.track_frame(draw(i), Stamp(i, i / 100, "device"))
            left, right = a.records[-1]
            self.assertAlmostEqual(left.x, 268 - abs(i - 12) * 12, delta=0.5)
            self.assertAlmostEqual(right.x, 372 + abs(i - 12) * 12, delta=0.5)
        for i, sign in [(5, 1), (19, -1)]:
            left, right = a.records[i]
            self.assertAlmostEqual(left.vx, sign * 1200, delta=15)
            self.assertAlmostEqual(right.vx, -sign * 1200, delta=15)
            self.assertAlmostEqual(left.omega, math.radians(500), delta=0.6)
            self.assertAlmostEqual(right.omega, math.radians(-400), delta=0.6)

    def test_identical_claims_are_ambiguous_but_third_object_survives(self):
        def model(x, score):
            p = np.array([[x, 80], [x + 10, 100], [x - 10, 100]], np.float32)
            return Model(score, p, p, (True, True, True), (81, 81, 81), False)

        a, b, c = model(120, 8), model(121, 8), model(270, 8)
        answer = assign([[a], [b], [c]])
        self.assertIsNone(answer[0])
        self.assertIsNone(answer[1])
        self.assertIs(answer[2], c)
        # 唯一候选也可能与空解打平，此时不能绕过消歧。
        self.assertEqual(assign([[model(300, 0.105)], [], [model(70, 0.05)]]), [None, None, None])
        alt = model(30, 7)
        answer = assign([[a, alt], [b], [c]])
        self.assertIs(answer[0], alt)
        self.assertIs(answer[1], b)

    def test_single_disc_two_point_recovery_and_all_lost(self):
        base = scene(dict(x=170))
        a = prepare(self, base, [region(170)], span=2)
        for i, hide in enumerate([(), (0,), (), (), ()]):
            a.track_frame(scene(dict(x=170, hide=hide)), Stamp(i, i / 100, "device"))
        self.assertEqual(
            [r[0].status for r in a.records], ["tracked", "predicted", "checking", "checking", "tracked"]
        )
        self.assertFalse(a.records[1][0].reliable)
        for i in range(5, 28):
            a.track_frame(scene(), Stamp(i, i / 100, "device"))
        self.assertEqual(a.state, "STOP")
        self.assertTrue(a.tracking_lost)
        self.assertFalse(a.records[-1][0].valid)

    def test_first_live_frame_must_be_rechecked_before_recording(self):
        a = prepare(self, scene(dict(x=170)), [region(170)])
        a.track_frame(scene(dict(x=525)), Stamp(99, 1.0, "device"))
        self.assertEqual(a.state, "POINTS")
        self.assertEqual(a.records, [])
        self.assertEqual(len(a.proposals), 0)
        self.assertIsNone(a.frames)
        select(a, region(525))
        a.confirm()
        a.track_frame(scene(dict(x=525)), Stamp(100, 1.01, "device"))
        self.assertEqual(a.records[0][0].x, 525)

    def test_large_dots_and_nonidentity_homography(self):
        frame = scene(dict(x=170, r=18, arm=35))
        h = np.array([[0.5, 0.0, 2.0], [0.0, 0.5, 5.0], [0.0, 0.0, 1.0]])
        a = prepare(self, frame, [region(170, half=70)], live=False, h=h)
        for i in range(1, 15):
            a.track_frame(scene(dict(x=170 + i * 2, r=18, arm=35)), Stamp(i + 1, i / 100, "file_fps"))
        self.assertEqual(a.frame_id, 15)
        self.assertAlmostEqual(a.records[5][0].vx, 100)
        self.assertAlmostEqual(a.records[0][0].x, 87)

    def test_defocus_fallback_and_blank_rejection(self):
        a = prepare(self, scene(dict(x=170)), [region(170)])
        for i in range(8):
            a.track_frame(scene(dict(x=170), blur=i), Stamp(i, i / 100, "device"))
        self.assertAlmostEqual(a.records[-1][0].x, 170, delta=1.0)
        a.track_frame(scene(dict(x=170, hide=(1, 2))), Stamp(8, 0.08, "device"))
        self.assertFalse(a.records[-1][0].valid)

    def test_projective_table_keeps_physical_shape_and_two_point_pose(self):
        # 异于纯缩放：相同实物在画面上方和下方有不同大小。
        plane = np.float32([[0, 0], [959, 0], [959, 539], [0, 539]])
        image = np.float32([[180, 34], [778, 40], [939, 520], [29, 493]])
        projection = cv2.getPerspectiveTransform(plane, image)

        def truth(i):
            return [(200 + 2 * i, 100 + 5 * i), (700 - 2 * i, 415 - 5 * i)]

        def frame(i):
            (x, y), (u, v) = truth(i)
            original = scene(
                dict(
                    x=x,
                    y=y,
                    body=BLUE,
                    r=8,
                    radius=50,
                    color=YELLOW,
                    angle=2 * i,
                    hide=(0,) if 19 <= i <= 21 else (),
                ),
                dict(x=u, y=v, body=RED, r=8, radius=55, color=YELLOW, angle=-2 * i),
                shape=(540, 960),
            )
            return cv2.warpPerspective(original, projection, (960, 540), borderValue=(200, 203, 206))

        outlines = []
        for x, y in truth(0):
            poly = np.float32(region(x, y, 66)).reshape(-1, 1, 2)
            outlines.append(cv2.perspectiveTransform(poly, projection).reshape(-1, 2).round().astype(int))
        a = prepare(self, frame(0), outlines, h=np.linalg.inv(projection))
        for i in range(61):
            a.track_frame(frame(i), Stamp(i, i / 100, "device"))
            for r, p in zip(a.records[-1], truth(i), strict=True):
                self.assertLess(math.dist((r.x, r.y), p), 0.9)
            self.assertEqual(a.records[-1][1].status, "tracked")
            if 19 <= i <= 21:
                self.assertEqual(a.records[-1][0].status, "predicted")
        self.assertFalse(a.records[20][0].reliable)
        self.assertTrue(a.records[20][1].reliable)
        for row, sign in zip(a.records[42], (1, -1), strict=True):
            self.assertAlmostEqual(row.vx, sign * 200, delta=10)
            self.assertAlmostEqual(row.vy, sign * 500, delta=10)
            self.assertAlmostEqual(row.omega, sign * math.radians(200), delta=0.3)

    def test_real_example_with_controlled_blur(self):
        source = Path(__file__).resolve().parents[1] / "docs" / "input-example.jpg"
        # Windows 的部分 OpenCV 构建无法用 imread 打开含中文的解压路径。
        image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(image)
        crop = image[240:440, 750:960].copy()
        tr = RigidTracker.from_outline(crop, np.eye(3), [(40, 40), (168, 40), (168, 170), (40, 170)])
        center = tr.pixel.mean(0).copy()
        for sigma in [1.0, 3.0, 4.0, 5.0, 6.0, 7.0]:
            p, _, ok = tr.update(cv2.GaussianBlur(crop, (0, 0), sigma), 3)
            self.assertTrue(ok.all())
            self.assertLess(math.dist(p.mean(0), center), 1.5)
        with self.assertRaises(ValueError):
            tr.update(np.full_like(crop, 238), 3)
