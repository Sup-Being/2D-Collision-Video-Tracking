"""暗场多孔平面：先筛掉绝不可能通过面积门的孔，再验证阴影下的点芯。"""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from colliding.markers import area_factor
from colliding.tracking import RigidTracker, _multi_area_floor, match_frame


class DarkMarkers(unittest.TestCase):
    """暗处的点与阴影相连不等于遮住点；真遮挡仍应返回预测 / 缺测。"""

    centers = ((180, 108), (225, 186), (135, 186))

    @classmethod
    def frame(cls, dx=0, *, holes=False, shadows=(), hidden=()):
        frame = np.full((320, 360, 3), 42, np.uint8)
        if holes:
            for y in range(0, 320, 11):
                for x in range(0, 360, 11):
                    cv2.circle(frame, (x, y), 2, (26, 26, 26), -1)
        cv2.circle(frame, (180 + dx, 160), 86, (47, 47, 47), -1)
        for i, (x, y) in enumerate(cls.centers):
            if i in shadows:
                cv2.line(frame, (x + dx, y), (x + dx, 0 if not i else 319), (21, 21, 21), 13)
            if i not in hidden:
                cv2.circle(frame, (x + dx, y), 18, (7, 7, 7) if not i else (5, 5, 5), -1)
        return frame

    def setUp(self):
        first = self.frame()
        roi = (0, 0, np.full(first.shape[:2], 255, np.uint8))
        self.tr = RigidTracker(first, self.centers, np.eye(3), [18] * 3, roi, enhanced=True)

    def test_no_per_hole_profiles_or_whole_patch_rescue_for_visible_markers(self):
        tr = self.tr
        d = tr.detector
        self.assertIsNone(d.dark_limit)
        self.assertEqual(d.dark_union, (27,) * 3)
        holes = self.frame(4, holes=True)
        expected = d.colored(cv2.cvtColor(holes, cv2.COLOR_BGR2HSV))
        self.assertGreater(len(expected), 100)
        with (
            patch.object(d, "colored", side_effect=AssertionError("无需逐孔取色")),
            patch.object(d, "soft_blobs", side_effect=AssertionError("三点已独立，不应回退")),
        ):
            pixel, _, ok = tr.update(holes, 3)
        self.assertTrue(ok.all())
        self.assertEqual(tr.last_diag["detections"], 3)
        self.assertFalse(tr.last_diag["core"])
        np.testing.assert_allclose(pixel, np.array(self.centers) + [4, 0], atol=0.01)

    def test_high_speed_unique_black_points_keep_exact_measurements(self):
        tr = self.tr
        reference = RigidTracker(self.frame(), self.centers, np.eye(3), [18] * 3, enhanced=True)
        for obj in (tr, reference):
            obj.update(self.frame(), 3)
        with patch.object(tr, "_flow", side_effect=AssertionError("三点唯一，不必重复 LK")):
            for dx in range(1, 19):
                frame = self.frame(dx, holes=True, shadows=(0,) if dx > 7 else ())
                expected, world, _ = reference.update(frame, 3)
                _, (model,) = match_frame([tr], frame, high_speed=True)
                self.assertTrue(tr.last_diag["unique_local"])
                self.assertEqual(tr.last_diag["flow_ms"], 0)
                self.assertEqual(tr.commit(frame, model, 3), "tracked")
                np.testing.assert_array_equal(tr.pixel, expected)
                np.testing.assert_array_equal(model.world, world)

    def test_strict_black_union_matches_individual_hsv_masks_including_cutoff(self):
        d = self.tr.detector
        for profile, level in zip(d.profiles, (22, 25, 29), strict=True):
            profile["v_high"] = level
        d._prepare_ranges()
        self.assertEqual(d.dark_union, (29,) * 3)
        # Blank edges force the connected-component crop. Differing channel maxima
        # and a second component inside the first one's bounds test label isolation.
        img = np.full((220, 301, 3), 160, np.uint8)
        cv2.rectangle(img, (72, 50), (145, 130), (29, 11, 6), 6)
        cv2.circle(img, (108, 90), 9, (0, 0, 22), -1)
        for j, n in enumerate((59, 60, 61)):
            square = img[100:110, 170 + j * 20 : 180 + j * 20]
            square[:] = (13, 9, 29)
            square[np.arange(100).reshape(10, 10) < n] = (24, 25, 20)
        for patch_image in (img, img[:, ::-1].copy(), self.frame(4, holes=True), img * 0 + 150):
            expected = d.colored(cv2.cvtColor(patch_image, cv2.COLOR_BGR2HSV))
            with patch.object(d, "colored", side_effect=AssertionError("redundant HSV pass")):
                actual = d.direct(patch_image)
            self.assertEqual(len(actual), len(expected))
            for x, y in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(x["p"], y["p"])
                self.assertEqual((x["area"], x["profiles"]), (y["area"], y["profiles"]))
        self.assertEqual(
            [it["profiles"] for it in d.direct(img) if it["area"] == 100],
            [[2], [1, 2], [1, 2]],
        )

    def test_high_rate_file_uses_same_fast_path_without_retiming_input(self):
        from colliding.experiment import StableApp
        from colliding.timing import Stamp

        app = StableApp(self.frame(), 180)
        self.addCleanup(app.close)
        app.calibrate(np.eye(3))
        app.proposals = [self.tr]
        app.selection_stamp = Stamp(1, 0, "video_pts", file_pts_s=0)
        app.confirm()
        # 用轻微不等间隔的源时间来确认没有按处理完成时刻或名义帧率重定时。
        for i, stamp in enumerate((0.005, 0.011, 0.017), 2):
            app.track_frame(self.frame(i), Stamp(i, stamp, "video_pts", file_pts_s=stamp))
        self.assertTrue(self.tr.last_diag["unique_local"])
        self.assertEqual([r.timing.stamp.number for (r,) in app.records], [1, 2, 3, 4])
        np.testing.assert_allclose([r.timing.elapsed for (r,) in app.records], [0, 0.005, 0.011, 0.017])
        self.assertEqual(len(app.frames), 4)
        self.assertFalse(app.live_source)

    def test_high_speed_falls_back_to_local_lk_for_weak_or_discontinuous_input(self):
        tr = self.tr
        tr.update(self.frame(), 3)
        with patch.object(tr, "_flow", wraps=tr._flow) as lk:
            for discontinuous, img in (
                (True, self.frame(2)),
                (False, self.frame(22)),
                (False, self.frame(3, hidden=(0,))),
            ):
                with self.subTest(discontinuous=discontinuous):
                    _, (m,) = match_frame([tr], img, discontinuous=discontinuous, high_speed=True)
                    lk.assert_called_once()
                    lk.reset_mock()
                    self.assertNotIn("unique_local", tr.last_diag)
                    self.assertEqual(tr.last_diag["route"], "single_local")
                    self.assertIsNotNone(m)
            self.assertFalse(m.observed[0])

    def test_shadow_bridges_rescue_real_centroids_without_switching_to_prediction(self):
        tr = self.tr
        for dx in range(1, 20):
            frame = self.frame(dx, holes=True, shadows=(0, 1))
            if dx == 1:
                self.assertEqual(len(tr.detector.direct(frame, min_area=tr.detector.local_min_area)), 1)
            pixel, _, ok = tr.update(frame, 3)
            self.assertTrue(tr.last_diag["core"])
            self.assertTrue(all(tr.last_diag["observed"]))
            self.assertTrue(ok.all())
            self.assertLess(tr.last_diag["color_search_pixels"], 80000)
            np.testing.assert_allclose(pixel, np.array(self.centers) + [dx, 0], atol=0.01)
            for key in ("flow_ms", "color_ms", "fit_ms"):
                self.assertGreaterEqual(tr.last_diag[key], 0)

    def test_covered_markers_are_not_invented_from_shadow_or_holes(self):
        tr = self.tr
        _, _, trusted = tr.update(self.frame(1, holes=True, shadows=(0,), hidden=(0,)), 3)
        self.assertEqual(trusted.tolist(), [False, True, True])
        with self.assertRaises(ValueError):
            tr.update(self.frame(2, holes=True, shadows=(0, 1), hidden=(0, 1)), 3)
        self.assertEqual(tr.lost, 1)

    def test_soft_response_still_matches_original_contrast_direction(self):
        d = self.tr.detector
        patch = self.frame(4, holes=True)[40:260, 70:290]
        v, bg, peak = d.contrast
        expected = (patch.astype(np.float32) - bg) @ v / peak
        actual = cv2.transform(patch.astype(np.float32), d.projection)
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_dark_pair_reuses_its_own_local_region(self):
        first = np.hstack([self.frame(), self.frame()])
        left, right = [
            RigidTracker(
                first,
                np.array(self.centers) + [x, 0],
                np.eye(3),
                [18] * 3,
                (x, 0, np.full((320, 360), 255, np.uint8)),
                enhanced=True,
            )
            for x in (0, 360)
        ]
        for dx in range(1, 12):
            shade = (0, 1) if dx > 5 else ()
            current = np.hstack([self.frame(dx, holes=True, shadows=shade), self.frame(-dx, holes=True)])
            _, chosen = match_frame([left, right], current)
            for tr, m, x in zip((left, right), chosen, (180 + dx, 540 - dx), strict=True):
                self.assertIsNotNone(m)
                self.assertEqual(tr.commit(current, m, 3), "tracked")
                self.assertAlmostEqual(tr.pixel.mean(0)[0], x, delta=0.1)
                self.assertEqual(tr.last_diag["detections"], 3)
                self.assertEqual(tr.last_diag["route"], "direct")
                self.assertEqual(tr.last_diag["core"], tr is left and bool(shade))
                self.assertLess(tr.last_diag["color_search_pixels"], 80000)

    def test_body_color_stays_the_median_of_inner_rays(self):
        from colliding.markers import _RAYS, body_signature, to_world

        img = np.random.default_rng(84).integers(0, 256, (256, 300, 3), np.uint8)
        inv = np.array([[1, 0.1, 3], [0.05, 0.98, 4], [0.0002, 0.0001, 1]])
        for center in (np.array([0.0, 0.0]), np.array([142.0, 71.0])):
            pix = to_world(center + _RAYS[:7] * 32, inv).reshape(7, -1, 2)
            inner = cv2.remap(img, pix, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            expected = np.median(inner.reshape(-1, 3), axis=0)
            for radius in (True, False):
                core, _ = body_signature(img, center, 32, inv, measure_radius=radius)
                np.testing.assert_array_equal(core, expected)

    def test_projective_minimum_never_discards_a_valid_small_far_marker(self):
        areas = np.array([1500, 1450, 1500])
        h = np.array([[1, 0, 0], [0, 1, 0], [-0.0003, 0.0006, 1.0]])
        floor = _multi_area_floor((700, 1280), h, areas)
        self.assertGreater(floor, 6)
        self.assertLess(floor, 0.24 * min(areas))
        grid = np.mgrid[0:1281:40, 0:701:20].reshape(2, -1).T
        self.assertTrue(np.all(floor * area_factor(grid, h) <= 0.24 * min(areas)))
        self.assertEqual(floor, _multi_area_floor((700, 1280), -h, areas))
        h[2, 0] = -0.001
        self.assertEqual(_multi_area_floor((700, 1280), h, areas), 6)
