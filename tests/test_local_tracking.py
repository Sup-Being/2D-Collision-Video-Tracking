"""只检查局部匹配用的小块；不依赖真实相机或实验照片。"""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from colliding.markers import MarkerDetector, body_signature
from colliding.tracking import RigidTracker


class RadiusTests(unittest.TestCase):
    @staticmethod
    def target(case):
        y, x = np.mgrid[-150:151, -150:151]
        r = np.hypot(x, y)
        image = np.full((301, 301, 3), 150, np.uint8)
        image[r >= 112] = 30  # 更远的桌边，或真的大盘外缘
        if case != "large":
            edge = 84 if case == "offset" else 68
            width = 1 if case == "single" else 3
            image[(r >= edge - 1) & (r <= edge + width)] = 124 if case == "weak" else 116
            image[(r > edge + 3) & (r <= edge + 5)] = 130
            if case == "slope":
                image[(r > edge + 5) & (r <= edge + 11)] = 128
        return image

    def test_confirmed_local_triangle_can_measure_a_thin_rim_without_another_scan(self):
        image = self.target("thin")
        center = np.array([150.0, 150.0])
        _, strict = body_signature(image, center, 40, np.eye(3))
        self.assertGreater(strict, 110)
        with patch("colliding.markers.cv2.remap", wraps=cv2.remap) as remap:
            _, local = body_signature(image, center, 40, np.eye(3), continuous_radius=66.7)
            remap.assert_called_once()
        self.assertAlmostEqual(local, 67.0)
        self.assertNotEqual(local, 66.7)  # 必须是半幅实测值，不是沿用历史值

        # 身份复核与换位路径不能使用连续性提示。
        tr = SimpleNamespace(
            reach=40,
            inv=np.eye(3),
            radius=66.7,
            _chroma=np.ones(3) / 3,
            _brightness=150.0,
        )
        self.assertFalse(math.isfinite(RigidTracker._body_cost(tr, image, center)))
        self.assertLess(RigidTracker._body_cost(tr, image, center, continuous=True), 0.1)

    def test_no_hint_override_for_large_plate_weak_line_or_wrong_radius(self):
        for case in ("large", "weak", "single", "offset", "slope"):
            with self.subTest(case=case):
                image = self.target(case)
                args = (image, np.array([150.0, 150.0]), 40, np.eye(3))
                _, reference = body_signature(*args)
                _, actual = body_signature(*args, continuous_radius=66.7)
                self.assertGreater(actual, 110)
                self.assertEqual(actual, reference)

    def test_multi_mask_crop_keeps_profile_membership_and_coordinates(self):
        detector = SimpleNamespace(area_limit=1200)
        masks = np.zeros((3, 168, 234), np.uint8)
        # 起点有奇偶差异，第二点的取色窗仅覆盖第一点的一小部分。
        cv2.circle(masks[0], (71, 56), 10, 255, -1)
        cv2.circle(masks[1], (71, 56), 4, 255, -1)
        cv2.circle(masks[1], (130, 101), 8, 255, -1)
        cv2.circle(masks[2], (130, 101), 8, 255, -1)
        cv2.circle(masks[2], (166, 45), 7, 255, -1)

        def run():
            return MarkerDetector._components(detector, masks.max(0), list(masks))

        with patch("colliding.markers.cv2.boundingRect", return_value=(0, 0, 234, 168)):
            full = run()
        cropped = run()
        self.assertEqual(len(cropped), 3)
        for a, b in zip(cropped, full, strict=True):
            np.testing.assert_array_equal(a["p"], b["p"])
            self.assertEqual(a["area"], b["area"])
            self.assertEqual(a["profiles"], b["profiles"])
        self.assertEqual(
            {tuple(d["p"]): d["profiles"] for d in cropped},
            {(71, 56): [0], (130, 101): [1, 2], (166, 45): [2]},
        )
        masks[:] = 0
        self.assertEqual(run(), [])
