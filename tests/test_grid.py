"""人工生成带已知形变的桌面，不使用设备、外部标定文件或真实照片。"""

import csv
import json
import math
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from colliding.experiment import StableApp
from colliding.grid import LIVE_SAMPLES, GridCorrection, GridError, fit_empty, fit_grid
from colliding.postprocess import calculate_motion
from colliding.recording import export_bundle
from colliding.timing import CenteredMotion, Measurement, Stamp, Timeline


CORNERS = np.float32([[46, 28], [757, 52], [790, 622], [29, 641]])
WORLD = np.float32([[0, 0], [0, 216], [168, 216], [168, 0]])
H = cv2.getPerspectiveTransform(CORNERS, WORLD)


def distortion(world):
    x, y = (world / [84.0, 108.0] - 1).T
    r = 1 - (x * x + y * y) / 2
    return world + np.column_stack([-3.3 * x * r + 0.4 * (1 - x * x) * (1 - y * y), -4 * y * r])


def table():
    v, u = np.indices((680, 820), dtype=np.float32)
    p = np.stack([u, v], axis=-1)
    world = cv2.perspectiveTransform(p, H).reshape(-1, 2)
    xy = distortion(world)
    holes = np.sum(((xy % 3.0) - 1.5) ** 2, axis=1) < 0.4**2
    gray = (195 - 130 * holes.reshape(u.shape) + 30 * u / 820).astype(np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(gray, (0, 0), 1.1), cv2.COLOR_GRAY2BGR)


def discs(image, offset=0):
    frame = image.copy()
    for i, color in enumerate([(20, 25, 225), (220, 58, 25)]):
        x = 215 + i * 390 + offset
        cv2.circle(frame, (x, 314), 49, (171, 172, 171), -1)
        for j in range(3):
            angle = math.radians(120 * j - 90 + offset)
            p = x + round(29 * math.cos(angle)), 314 + round(29 * math.sin(angle))
            cv2.circle(frame, p, 7, color, -1)
    return frame


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = table()
        cls.frame = discs(cls.image)

    def app(self, empty=False):
        app = StableApp((self.image if empty else self.frame).copy(), 120)
        self.addCleanup(app.close)
        app.corners = CORNERS.tolist()
        return app

    def test_recovers_known_distortion_from_empty_rectangular_table(self):
        # 输入交换了 XY，且透视、照明和形变同时存在。期望值独立于拟合公式。
        p = np.random.default_rng(5).uniform([0.0, 0.0], [168.0, 216.0], (300, 2))
        self.assertGreater(np.linalg.norm(p - distortion(p), axis=1).max(), 1.5)
        for unit, factor in (("mm", 1), ("cm", 10), ("m", 1000)):
            h = cv2.getPerspectiveTransform(CORNERS, WORLD / factor)
            grid = fit_grid(self.image, CORNERS, h, unit, 3)
            np.testing.assert_allclose(grid.project(p / factor)[0] * factor, distortion(p), atol=0.09)
            np.testing.assert_allclose(grid.project(WORLD / factor)[0] * factor, WORLD, atol=0.0001)
            self.assertEqual(grid.project([[85 / factor, 108 / factor]])[1], "inside")
            outside = np.array([[-200.0, -500.0], [-100.0, -400.0]]) / factor
            q, region = grid.project(outside)
            self.assertEqual(region, "extrapolated")
            np.testing.assert_allclose((q - outside) * factor, 0.0, atol=0.0001)

    def test_preserve_pitch_without_stretching_to_imprecise_corners(self):
        biased = (WORLD * [0.99, 1.02] + [45, -23]).astype(np.float32)
        h = cv2.getPerspectiveTransform(CORNERS, biased)
        grid = fit_grid(self.image, CORNERS, h, "mm", 3, preserve_pitch=True)
        corrected, _ = grid.project(biased)
        lengths = np.linalg.norm(np.roll(corrected, -1, axis=0) - corrected, axis=1)
        np.testing.assert_allclose(lengths, [216, 168, 216, 168], atol=0.2)
        np.testing.assert_allclose(corrected.mean(0), biased.mean(0), atol=0.0001)

    def test_rejects_unreliable_calibrations(self):
        blank = np.full_like(self.image, 190)
        noise = np.random.default_rng(7).integers(0, 255, self.image.shape, dtype=np.uint8)
        stripes = blank.copy()
        stripes[:, ::10] = 0
        occluded = self.image.copy()
        occluded[:340, :410] = 0
        pale = self.image.copy()
        cv2.circle(pale, (432, 280), 85, (211, 211, 211), -1)
        for img in (blank, noise, stripes, occluded, self.frame, pale):
            with self.assertRaises(GridError):
                fit_grid(img, CORNERS, H, "mm", 3)
        for unit, pitch in (("px", 3), ("mm", 0), ("cm", 3), ("mm", 30), ("mm", 5)):
            with self.assertRaises(GridError):
                fit_grid(self.image, CORNERS, H, unit, pitch)

    def test_live_requires_confirmation_then_fresh_samples_before_selection(self):
        app = self.app()
        app.live_source = True
        app.scan.toggle(app.scan.hit((215, 314)))
        discovery = Mock()
        with ThreadPoolExecutor(1) as pool:
            app.calibrate(H, grid_pool=pool, preserve_pitch=True)
            self.assertEqual(app.state, "GRID")
            self.assertFalse(app.scan.picks)
            self.assertFalse(app.scan.discs)
            app.preview(self.frame, Stamp(1, 0.0, "device"), discovery)
            self.assertFalse(app.grid_busy)
            self.assertIs(app.idle_image(), self.frame)
            app.begin_grid()
            app.preview(self.frame, Stamp(1, 0.0, "device", host_read_ns=1), discovery)
            for i in range(LIVE_SAMPLES):
                app.preview(self.image, Stamp(i + 2, (i + 1) / 120, "device"), discovery)
                app.begin_grid()  # 重复点击不能重置批次或提交两次
                app.mouse(cv2.EVENT_LBUTTONDOWN, 215, 314)
                app.select_candidate(0)
                self.assertTrue(app.grid_busy)
                self.assertFalse(app.proposals)
                with self.assertRaisesRegex(ValueError, "空桌"):
                    app.confirm()
        discovery.poll.assert_not_called()
        app.poll_grid()
        self.assertEqual(app.state, "POINTS")
        self.assertFalse(app.grid_busy)
        self.assertEqual(app.geometry["mode"], "pitch")
        self.assertEqual(app.geometry["frames"], LIVE_SAMPLES)
        self.assertIsNone(app.timeline)
        self.assertFalse(app.records)
        app.preview(self.frame, Stamp(30, 0.25, "device"))
        self.assertIsNotNone(app.scan.hit((215, 314)))
        app.select_candidate(app.scan.hit((215, 314)))
        app.confirm()
        app.track_frame(self.frame, Stamp(100, 0.825, "device", sequence=100))
        self.assertEqual(len(app.records), 1)
        self.assertEqual(app.records[0][0].timing.elapsed, 0.0)
        self.assertEqual(app.records[0][0].timing.stamp.number, 100)
        self.assertFalse(hasattr(app.records[0][0], "geometry_mode"))
        self.assertEqual(app.initial_info()["geometry"]["mode"], "pitch")
        with self.assertRaisesRegex(ValueError, "重新标记"):
            app.calibrate(H)
        self.assertEqual(app.state, "RUN")

    def test_moving_hand_and_stationary_disc_require_retry_not_four_corner_fallback(self):
        app = self.app()
        app.live_source = True
        with ThreadPoolExecutor(1) as pool:
            app.calibrate(H, grid_pool=pool)
            for occupied in (1, LIVE_SAMPLES, 0):
                app.begin_grid()
                for i in range(LIVE_SAMPLES):
                    app.preview(
                        self.frame if i < occupied else self.image, Stamp(i + 1, i / 120, "device")
                    )
                pool.submit(lambda: None).result(timeout=10)
                app.poll_grid()
                if occupied:
                    self.assertEqual(app.state, "GRID")
                    self.assertIsNone(app.grid)
                    self.assertFalse(app.grid_busy)
                    self.assertIn("未通过", app.message)
                    self.assertEqual(app.geometry["mode"], "pending")
                    with self.assertRaises(ValueError):
                        app.confirm()
        self.assertEqual(app.state, "POINTS")
        self.assertEqual(app.geometry["mode"], "grid")
        self.assertFalse(app.proposals)
        self.assertFalse(app.records)
        np.testing.assert_array_equal(app.h, H)

    def test_reset_invalidates_pending_job_and_keeps_four_corner_mode_available(self):
        app = self.app()
        pool = Mock()
        job = pool.submit.return_value = Future()
        job.set_running_or_notify_cancel()
        app.calibrate(H, grid_pool=pool)
        pool.submit.assert_not_called()
        app.begin_grid()
        self.assertFalse(np.shares_memory(pool.submit.call_args.args[1][0], app.clean_frame))
        app.reset()
        app.corners = CORNERS.tolist()
        job.set_result(fit_grid(self.image, CORNERS, H, "mm", 3))
        app.poll_grid()
        self.assertEqual(app.state, "CALIB")
        self.assertIsNone(app.grid)
        self.assertFalse(app.grid_busy)
        app.unit = "px"
        with self.assertRaises(ValueError):
            app.calibrate(H, grid_pool=pool)
        app.calibrate(H)
        self.assertEqual(app.state, "POINTS")
        self.assertEqual(app.geometry["mode"], "four")
        app.select_candidate(app.scan.hit((215, 314)))
        app.confirm()
        np.testing.assert_allclose(app.records[0][0].world, app.trackers[0].reference)

    def test_profile_is_opt_in_and_uses_mm_even_when_coordinates_are_cm(self):
        import multidisc_launcher as launcher

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text('{"unit":"px"}', encoding="utf8")
            self.assertFalse(launcher.read(path)["grid_enabled"])
            config = dict(launcher.defaults(), grid_enabled=True, unit="cm", grid_pitch_mm=3.0)
            launcher.validate(config)
            launcher.save(path, config)
            self.assertEqual(launcher.read(path), config)
            for wrong in (
                dict(unit="px"),
                dict(grid_enabled="true"),
                dict(grid_pitch_mm=0),
                dict(grid_pitch_mm=float("nan")),
            ):
                with self.assertRaises(ValueError):
                    launcher.validate(dict(config, **wrong))

    def test_multidisc_records_only_tracking_then_exports_independent_motion_tables(self):
        app = self.app(empty=True)
        with ThreadPoolExecutor(1) as pool:
            app.calibrate(H, grid_pool=pool)
            app.begin_grid()
        app.poll_grid()
        self.assertEqual(app.state, "POINTS")
        self.assertEqual(app.geometry["frames"], 1)
        self.assertEqual(app.geometry["mode"], "grid")
        app.clean_frame = app.frame = self.frame
        app.new_selection()  # 文件前进到放盘帧
        for disc in app.scan.discs:
            self.assertTrue(
                all(cv2.pointPolygonTest(CORNERS, tuple(p), False) >= 0 for p in disc.pixel)
            )
        for x in (215, 605):
            app.select_candidate(app.scan.hit((x, 314)))
        with (
            patch.object(GridCorrection, "project", side_effect=AssertionError("live correction")),
            patch.object(Measurement, "observed", side_effect=AssertionError("live measurement")),
            patch.object(CenteredMotion, "add", side_effect=AssertionError("live derivative")),
        ):
            preview = app.readings()
            self.assertEqual(len(preview), 2)
            app.diff_span = 4
            app.confirm()
            for i in range(1, 12):
                app.track_frame(discs(self.image, i), Stamp(i + 1, i / 120, "file_fps"))
                self.assertIs(app.idle_image(), app.frame)
                self.assertEqual(len(app.readings()[0]), 5)
            self.assertEqual(app.video_mode, "split")
            app.stop()
            info = app.initial_info()
        grid = GridCorrection.from_metadata(info["geometry"])
        baseline = calculate_motion(app.records, 120, 4)
        corrected = calculate_motion(app.records, 120, 4, grid=grid, mode="grid")
        for j, tracker in enumerate(app.trackers):
            np.testing.assert_array_equal(tracker.h, H)
            rows = [pair[j] for pair in corrected]
            first = baseline[0][j]
            np.testing.assert_allclose(
                np.array(preview[j][2:4], float), [first.x, first.y], atol=0.006
            )
            for row in rows:
                self.assertEqual(row.status, "tracked")
                xy = cv2.perspectiveTransform(row.drawing[0].astype(float)[None], H)[0]
                np.testing.assert_allclose(np.reshape(row.points, (3, 2)), distortion(xy), atol=0.09)
            a, mid, b = rows[4], rows[6], rows[8]
            self.assertTrue(mid.grid_window_inside)
            self.assertAlmostEqual(mid.vx, (b.x - a.x) * 30)
            self.assertAlmostEqual(mid.vy, (b.y - a.y) * 30)
            self.assertAlmostEqual(mid.omega, math.remainder(b.theta - a.theta, math.tau) * 30)
        with tempfile.TemporaryDirectory() as folder:
            files = export_bundle(
                app.frames,
                app.records,
                app.fps,
                folder,
                app.initial_info(),
                list(app.diagnostics),
                data_only=True,
            )
            self.assertTrue(files[0].name.endswith("_线性修正.csv"))
            self.assertTrue(files[1].name.endswith("_球差修正.csv"))
            with files[0].open(encoding="utf-8-sig", newline="") as f:
                linear = list(csv.DictReader(f))
            with files[1].open(encoding="utf-8-sig", newline="") as f:
                data = list(csv.DictReader(f))
            for left, right in zip(linear, data, strict=True):
                self.assertEqual(left["geometry_mode"], "four")
                self.assertEqual(left["grid_region"], "")
                for key in ("video_frame", "time", "source_frame", "object_id", "p1_u_px", "tracking_status"):
                    self.assertEqual(left[key], right[key])
            self.assertAlmostEqual(float(linear[12]["center_x"]), baseline[6][0].x)
            self.assertNotAlmostEqual(float(data[12]["center_x"]), float(linear[12]["center_x"]))
            self.assertEqual(len(data), 24)
            self.assertEqual(data[12]["geometry_mode"], "grid")
            self.assertEqual(data[12]["grid_window_inside"], "1")
            self.assertAlmostEqual(float(data[12]["center_x"]), corrected[6][0].x)
            self.assertAlmostEqual(
                float(data[12]["p1_u_px"]), app.records[6][0].drawing[0][0, 0], places=4
            )
            diagnostic = json.loads(files[2].read_text(encoding="utf8"))
            self.assertEqual(diagnostic["motion_export"]["csv"]["grid"], files[1].name)
            self.assertIsNone(diagnostic["motion_export"]["video_geometry"])
            info = diagnostic["initial"]["geometry"]
            self.assertEqual(info["mode"], "grid")
            self.assertEqual(len(info["coef"]), 15)
            np.testing.assert_allclose(info["h4"], H)
            self.assertEqual(info["image_size"], [820, 680])

    def test_extrapolation_only_downgrades_affected_window(self):
        motion, timeline = CenteredMotion(2, 120), Timeline(120)
        rows = []
        for i in range(5):
            stamp = Stamp(i + 1, i / 120, "device")
            row = Measurement.observed(timeline.consume(stamp), 1, 2, WORLD[:3], [True] * 3, "tracked")
            row.grid_region = "extrapolated" if i == 0 else "inside"
            motion.add(row)
            rows.append(row)
        self.assertTrue(rows[1].has_velocity)
        self.assertFalse(rows[1].grid_window_inside)
        self.assertFalse(rows[1].reliable)
        self.assertTrue(rows[2].grid_window_inside)
        self.assertTrue(rows[2].reliable)

    @unittest.skipUnless(os.getenv("COLLIDING_TEST_TK") == "1", "可选：隐藏窗口验证")
    def test_live_worker_does_not_wait_for_dialog_or_compute_motion_until_export(self):
        import tkinter as tk
        from tkinter import filedialog, messagebox

        from colliding.window import TrackerWindow

        camera = Mock(spec=["read", "release"])

        def read():
            time.sleep(.008)
            return True, self.frame

        camera.read.side_effect = read
        real_tk = tk.Tk

        def hidden():
            root = real_tk()
            root.withdraw()
            return root

        calls = []
        project = GridCorrection.project

        def checked(grid, xy):
            calls.append(threading.current_thread().name)
            return project(grid, xy)

        def pump(condition):
            deadline = time.monotonic() + 6
            while not condition() and time.monotonic() < deadline:
                w.root.update()
                time.sleep(.005)
            error.assert_not_called()
            self.assertTrue(condition(), app.message)

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(tk, "Tk", side_effect=hidden),
            patch.object(messagebox, "showinfo"),
            patch.object(messagebox, "showerror") as error,
            patch.object(messagebox, "askyesno", return_value=True) as ask,
            patch.object(filedialog, "askdirectory", return_value=folder),
            patch.object(GridCorrection, "project", checked),
        ):
            w = TrackerWindow(camera, self.frame, 120, True)
            app = w.app
            try:
                app.corners = CORNERS.tolist()
                app.calibrate(H)
                app.grid = fit_empty([self.image], CORNERS, H, "mm", 3)
                app.geometry = dict(app.grid.metadata(), mode="grid", pitch_mm=3)
                for x in (215, 605):
                    app.select_candidate(app.scan.hit((x, 314)))
                w.action(w.confirm)
                pump(lambda: app.frame_id >= 14 and w._displayed_count > 0)
                self.assertFalse(calls)
                self.assertFalse(hasattr(w, "plot_window"))

                def decline(*args, **kwargs):
                    start = app.frame_id
                    deadline = time.monotonic() + 2
                    while app.frame_id - start < 3 and time.monotonic() < deadline:
                        time.sleep(.01)
                    grew.append(app.frame_id - start)
                    return False

                grew = []
                ask.side_effect = decline
                for name in ("重新标记", "关闭"):
                    w.buttons[name].invoke()
                self.assertEqual(len(grew), 2)
                self.assertTrue(all(n >= 3 for n in grew))
                self.assertEqual(app.state, "RUN")
                self.assertFalse(calls)
                w.buttons["只存数据"].invoke()
                recorded = app.frame_id
                pump(lambda: app.saved and not w.saving)
                self.assertEqual(app.state, "STOP")
                self.assertEqual(recorded, app.frame_id)
                self.assertEqual(set(calls), {"export"})
                self.assertEqual(len(list(Path(folder).glob("*.csv"))), 2)
                self.assertFalse(list(Path(folder).glob("*.mp4")))
            finally:
                ask.side_effect = None
                if w.saving:
                    w.export_thread.join(timeout=6)
                    w.save_tick()
                w.close()
                w.root.mainloop()
                w.shutdown()
            camera.release.assert_called_once()

    @unittest.skipUnless(os.getenv("COLLIDING_TEST_TK") == "1", "可选：隐藏窗口验证")
    def test_file_controls_block_occupied_table_keep_empty_frame_and_allow_retry(self):
        import tkinter as tk
        from tkinter import messagebox

        import multidisc_launcher as launcher
        from colliding.candidates import FrameScan

        # 第一帧有盘，第二帧空桌，第三帧放盘；后台校正本身不能向前读文件。
        frames = iter([self.image, self.frame])
        video = Mock(spec=["read", "release"])
        video.read.side_effect = lambda: (
            (True, img) if (img := next(frames, None)) is not None else (False, None)
        )
        config = dict(
            launcher.defaults(), corners=CORNERS.tolist(), world=WORLD.tolist(), grid_enabled=True
        )
        errors = []
        real_tk = tk.Tk

        def hidden():
            root = real_tk()
            root.withdraw()
            return root

        with patch.object(tk, "Tk", side_effect=hidden), patch.object(messagebox, "showerror") as error:
            window = launcher.window_type(launcher.load_tracker())
            w = window(video, self.frame, 120, False, scan=FrameScan(self.frame, discover=False))
            w.root.report_callback_exception = lambda cls, exc, tb: errors.append(exc)
            primary = w.buttons["确认 / 开始标定"]
            step = w.buttons["前进 1 帧"]

            def wait_for(condition):
                deadline = time.monotonic() + 8
                while not condition() and time.monotonic() < deadline and not errors:
                    w.root.update()
                    time.sleep(0.005)
                self.assertFalse(errors)
                error.assert_not_called()
                self.assertTrue(condition(), w.app.message)

            try:
                w.prepare(config, Path("test.json"), 1, True)
                wait_for(lambda: "清空桌面" in primary["text"])
                self.assertTrue(w.grid_panel.winfo_manager())
                primary.invoke()
                wait_for(lambda: not w.app.grid_busy)
                self.assertEqual(w.app.state, "GRID")
                self.assertIn("未通过", w.app.message)
                self.assertEqual(w.cap.last_stamp.number, 1)
                step.invoke()
                primary.invoke()
                wait_for(lambda: w.app.state == "POINTS")
                self.assertFalse(w.grid_panel.winfo_manager())
                self.assertEqual(w.cap.last_stamp.number, 2)
                self.assertTrue(primary.instate(["disabled"]))
                step.invoke()
                self.assertEqual(w.cap.last_stamp.number, 3)
                self.assertIsNotNone(w.app.scan.hit((215, 314)))
                self.assertFalse(w.app.records)
                self.assertFalse(hasattr(w, "plot_window"))
                self.assertFalse(w.root.bind("<KeyPress-p>"))
            finally:
                w.close()
                w.root.mainloop()
                w.shutdown()
            video.release.assert_called_once()
