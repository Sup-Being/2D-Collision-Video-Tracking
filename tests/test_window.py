"""Opt-in real Tk event loop, temporary input/exports, no camera or user profile."""

import csv
import gc
import importlib.util
import math
import os
import tempfile
import threading
import time
import tkinter as tk
import traceback
import unittest
from contextlib import ExitStack
from pathlib import Path
from tkinter import filedialog, messagebox
from types import SimpleNamespace
from unittest.mock import patch

import cv2

from tests.scenes import BLUE, GREEN, RED, region, scene, select


def load_launcher():
    path = Path(__file__).resolve().parents[1] / "multidisc_launcher.py"
    spec = importlib.util.spec_from_file_location("test_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    return launcher


def pair(i=0):
    return scene(dict(x=120 + i, color=RED), dict(x=405 - i, color=BLUE))


@unittest.skipUnless(
    os.getenv("COLLIDING_TEST_TK") == "1", "set COLLIDING_TEST_TK=1 to run desktop tests"
)
class WindowTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.temp = Path(
            self.stack.enter_context(tempfile.TemporaryDirectory(prefix="collision-ui-test-"))
        )
        self.errors = []
        self.l = load_launcher()
        self.t = self.l.load_tracker()
        self.stack.enter_context(patch.object(self.l, "load_tracker", return_value=self.t))
        self.stack.enter_context(patch.object(filedialog, "askdirectory", return_value=str(self.temp)))
        self.stack.enter_context(patch.object(messagebox, "showinfo", return_value=None))
        self.stack.enter_context(patch.object(messagebox, "askyesno", return_value=True))
        self.stack.enter_context(
            patch.object(messagebox, "showerror", side_effect=lambda *a, **kw: self.errors.append(a))
        )
        real_tk = tk.Tk

        def hidden(*args, **kwargs):
            r = real_tk(*args, **kwargs)
            r.withdraw()
            return r

        self.stack.enter_context(patch.object(tk, "Tk", side_effect=hidden))
        self.stack.enter_context(patch.object(self.l, "tk_error", self.tk_error))
        self.corners = [[10.0, 10.0], [629.0, 10.0], [629.0, 349.0], [10.0, 349.0]]
        self.cfg = dict(
            self.l.defaults(),
            kind=self.l.KINDS[2],
            source="0",
            world=self.corners,
            corners=self.corners,
            span=4,
        )
        self.profile = self.temp / "experiment.json"

    def tk_error(self, *args):
        self.errors.append("".join(traceback.format_exception(*args)))

    def test_launcher_loads_old_geometry_without_overwriting_it(self):
        launcher = self.l
        launcher.PREVIOUS = self.temp / "old.json"
        launcher.LEGACY = self.temp / "legacy.json"
        launcher.DEFAULT = self.temp / "multi.json"
        launcher.save(launcher.PREVIOUS, self.cfg)
        original = launcher.PREVIOUS.read_bytes()
        root = tk.Tk()
        try:
            ui = launcher.Launcher(root)
            root.update_idletasks()
            self.assertEqual(ui.path, launcher.DEFAULT)
            self.assertEqual(ui.collect(True)["corners"], self.corners)
            ui.vars["span"].set("12")
            self.assertTrue(ui.store(auto=True))
            self.assertEqual(launcher.read(launcher.DEFAULT)["span"], 12)
            self.assertEqual(launcher.PREVIOUS.read_bytes(), original)
        finally:
            root.destroy()

    def run_ui(self, advance, auto, preselect=None):
        self.l.save(self.profile, self.cfg)
        case = self

        class AutoPicker(self.l.Picker):
            def __init__(self, root, *args):
                super().__init__(root, *args)

                def accept():
                    self.zoom(1)
                    if preselect is not None:
                        x, y = preselect
                        self.down(
                            SimpleNamespace(
                                x=round(x * self.sx - self.cv.canvasx(0)),
                                y=round(y * self.sy - self.cv.canvasy(0)),
                                state=0,
                            )
                        )
                    self.finish(True)
                    if not self.go:
                        case.errors.append(self.note.get())
                        root.quit()

                root.after(10, accept)

        class TestWindow(self.l.window_type(self.t)):
            def callback_error(self, *args):
                case.tk_error(*args)

            def prepare(self, *args):
                super().prepare(*args)
                end = time.monotonic() + 20.0

                def drive():
                    try:
                        if time.monotonic() > end or case.errors:
                            raise RuntimeError(
                                f"window timeout/error: {self.app.state} {self.app.message}"
                            )
                        advance(self)
                    except Exception:
                        case.errors.append(traceback.format_exc())
                        self.saving = False
                        self.close()
                    if not self.closed:
                        self.root.after(15, drive)

                self.root.after(50, drive)

        with (
            patch.object(self.l, "Picker", AutoPicker),
            patch.object(self.l, "window_type", return_value=TestWindow),
        ):
            self.l.launch(self.profile, auto)
        gc.collect()
        self.assertFalse(self.errors)
        self.assertFalse(
            any(
                th.name in ("continuous-tracking", "video-reader", "export")
                or th.name.startswith(("jpeg_", "disc-scan_"))
                for th in threading.enumerate()
            )
        )

    def use_clip(self, start=1):
        video = self.temp / "input.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 100, (640, 360))
        try:
            self.assertTrue(writer.isOpened())
            for i in range(35):
                writer.write(pair(i))
        finally:
            writer.release()
        self.cfg.update(kind=self.l.KINDS[1], source=str(video), start=start)

    def test_click_in_calibration_picker_transfers_only_chosen_disc(self):
        self.use_clip()

        def advance(w):
            self.assertEqual(w.app.state, "POINTS")
            self.assertEqual(len(w.app.scan.discs), 2)
            self.assertFalse(w.app.records)
            self.assertEqual([t.initial["candidate_id"] for t in w.app.proposals], [2])
            w.close()

        self.run_ui(advance, False, preselect=(405, 160))
        self.assertNotIn("selected", self.l.read(self.profile))

    def test_calibration_picker_live_preselection_transfers_current_positions(self):
        case = self

        class Capture:
            n = 0

            def poll(self):
                self.n += 1
                return True, pair(self.n * 4)

        class Picker(self.l.Picker):
            def __init__(self, root, *args):
                super().__init__(root, *args)
                self.zoom(1)
                self.deadline = root.after(5000, root.quit)

            def preview(self, cap, discovery):
                super().preview(cap, discovery)
                if cap.n in (1, 5):
                    x = 405 - 4 * cap.n if cap.n == 1 else 120 + 4 * cap.n
                    self.down(
                        SimpleNamespace(
                            x=round(x * self.sx - self.cv.canvasx(0)),
                            y=round(160 * self.sy - self.cv.canvasy(0)),
                            state=0,
                        )
                    )
                if cap.n == 12:
                    self.root.after_cancel(self.deadline)
                    self.finish(True)
                    if not self.go:
                        case.errors.append(self.note.get())
                        self.root.quit()

        cap = Capture()
        with patch.object(self.l, "Picker", Picker):
            scan = self.l.pick(self.t, pair(), self.cfg, self.profile, cap)
        self.assertFalse(self.errors)
        self.assertIsNotNone(scan)
        self.assertEqual(scan.selected, [1, 0])
        app = self.t.StableApp(scan.frame, 100, scan=scan)
        self.addCleanup(app.close)
        app.live_source = True
        app.calibrate(self.t.np.eye(3))
        self.assertEqual([float(r[2]) for r in app.readings()], [357, 168])
        self.assertFalse(app.records)
        self.assertIsNone(app.journal)
        self.assertFalse(any(t.name.startswith("disc-scan_") for t in threading.enumerate()))

    def test_reuse_corners_scaled_single_click_exports_only_selected_disc(self):
        self.use_clip()
        phase = 0

        def advance(w):
            nonlocal phase
            app = w.app
            button = w.buttons["确认 / 开始标定"]
            if phase == 0:
                self.assertEqual(app.state, "POINTS")
                self.assertEqual(len(app.scan.discs), 2)
                self.assertFalse(app.proposals)
                self.assertTrue(button.instate(["disabled"]))
                w.root.after_cancel(w.fit_timer)
                w.zoom.set(60)
                phase = 1
            elif phase == 1 and w.view.percent == 60:
                e = SimpleNamespace(
                    x=round(405 * 0.6 - w.canvas.canvasx(0)), y=round(160 * 0.6 - w.canvas.canvasy(0))
                )
                w.mouse(e, cv2.EVENT_LBUTTONDOWN)
                w.end_drag(e)
                self.assertEqual(len(app.proposals), 1, app.message)
                phase = 2
            elif phase == 2 and not button.instate(["disabled"]):
                self.assertEqual(len(w.table.get_children()), 1)
                button.invoke()
                phase = 3
            elif phase == 3 and app.state == "END":
                self.assertEqual(len(app.records), 35, app.message)
                w.action(lambda: w.save(data_only=True))
                phase = 4
            elif phase == 4 and not w.saving:
                self.assertTrue(app.saved, app.message)
                phase = 5
                w.close()

        self.run_ui(advance, True)
        self.assertEqual(phase, 5)
        with next(self.temp.glob("*.csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 35)
        for i, row in enumerate(rows):
            self.assertEqual(row["object_label"], "A")
            self.assertEqual(int(row["source_frame"]), i + 1)
            self.assertAlmostEqual(float(row["center_x"]), 405 - i, delta=0.5)

    def test_file_selection_picker_to_export(self):
        self.use_clip(start=3)
        phase = 0

        def circle(w, x):
            """走 Tk 同一套取整与坐标转换，而不是直接把原图坐标交给状态机。"""
            ox, oy = w.canvas.canvasx(0), w.canvas.canvasy(0)
            sw, sh = w.view.shown_size
            for j in range(42):
                t = math.tau * j / 42
                event = SimpleNamespace(
                    x=round((x + 48 * math.cos(t)) * sw / 640 - ox),
                    y=round((160 + 48 * math.sin(t)) * sh / 360 - oy),
                )
                w.mouse(event, cv2.EVENT_MOUSEMOVE if j else cv2.EVENT_LBUTTONDOWN)
            w.end_drag(event)

        def advance(w):
            nonlocal phase
            app = w.app
            if phase == 0:
                self.assertEqual(app.state, "POINTS")
                w.action(lambda: w.step(1))
                self.assertEqual(w.file_frame, 4)
                w.root.after_cancel(w.fit_timer)
                w.zoom.set(60)
                phase = 0.5
            elif phase == 0.5 and w.view.percent == 60:
                circle(w, 123)
                circle(w, 402)
                self.assertEqual(len(app.proposals), 2, app.message)
                phase = 1
            elif phase == 1 and len(w.table.get_children()) == 2:
                w.table.selection_set("2")
                w.buttons["重圈所选"].invoke()
                self.assertEqual(app.replace_index, 1)
                select(app, region(402))
                self.assertIsNone(app.replace_index)
                phase = 2
            elif phase == 2 and not w.buttons["确认 / 开始标定"].instate(["disabled"]):
                w.buttons["确认 / 开始标定"].invoke()
                phase = 3
            elif phase == 3 and app.state == "END":
                self.assertEqual(len(app.records), 32, app.message)
                self.assertEqual(app.records[0][0].timing.stamp.number, 4)
                self.assertEqual(app.records[-1][0].timing.stamp.number, 35)
                self.assertEqual(app.records[3][0].status, "tracked")
                w.action(w.save)
                phase = 4
            elif phase == 4 and not w.saving:
                self.assertTrue(app.saved, app.message)
                w.action(w.reset)
                self.assertEqual(app.state, "CALIB")
                self.assertFalse(app.proposals)
                self.assertIsNone(app.frames)
                phase = 5
                w.close()

        self.run_ui(advance, False)
        self.assertEqual(phase, 5)
        with next(self.temp.glob("*.csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 64)
        self.assertEqual(rows[0]["source_frame"], "4")
        self.assertEqual(rows[-1]["source_frame"], "35")
        self.assertAlmostEqual(float(rows[20]["vx"]), 100, delta=8)
        self.assertAlmostEqual(float(rows[21]["vx"]), -100, delta=8)

    def test_plot_before_idle_draw_cannot_leave_old_points_on_tk_photo(self):
        import numpy as np
        from PIL import Image

        from colliding.plot_window import PlotWindow
        from tests.test_trails import observation

        root = tk.Tk()
        self.addCleanup(root.destroy)
        records = [
            (observation(i + 1, 2 + i * 0.125, 21 + 6 * math.sin(i / 23), omega=5 * math.cos(i / 15)),)
            for i in range(268)
        ]
        records[144] = (observation(145, 0, valid=False),)
        owner = SimpleNamespace(
            root=root,
            app=SimpleNamespace(
                corners=[[0, 0], [40, 0], [40, 40], [0, 40]], h=np.eye(3), unit="mm", proposals=[1]
            ),
        )
        snapshots = []
        for early in (True, False):
            window = PlotWindow(owner)
            try:
                # 模拟正式开始时图还没来得及首绘，记录线程就已经送来了数据。
                self.assertEqual(window.mode.current(), 2)
                if not early:
                    # 对照组：先完成首绘，每次都把完整轴区送到 Tk。
                    window.canvas.trajectory = None
                    root.update_idletasks()
                for count in [*range(1, len(records), 6), len(records)]:
                    if count in (157, 193):
                        window.plot.set_mode(1 if count == 157 else 2)
                    window.refresh(records, count)
                    if count == 1:
                        self.assertIsNone(window.canvas._idle_draw_id)
                        self.assertEqual(np.asarray(window.canvas.buffer_rgba())[:, :, 3].min(), 255)
                    root.update_idletasks()
                self.assertEqual(window.plot.archive.count, 256)
                # Tk 对带 bbox 的透明像素使用叠加模式，只检查 Agg 或 Artist 不足以发现残影。
                path = self.temp / f"trajectory-{early}.png"
                window.canvas._tkphoto.write(str(path), format="png")
                with Image.open(path) as im:
                    snapshots.append(np.array(im.convert("RGB")))
                with (
                    patch.object(window.scale, "winfo_width", return_value=330),
                    patch.object(window.scale, "winfo_height", return_value=40),
                ):
                    window._draw_scale()
                    self.assertEqual(window.scale.itemcget("low", "text"), "−5")
                    self.assertEqual(window.scale.itemcget("high", "text"), "+5 rad/s")
            finally:
                window.close()
                root.update_idletasks()
        np.testing.assert_array_equal(*snapshots)

    def test_plot_auto_starts_and_stays_on_the_displayed_frame(self):
        self.use_clip()
        self.cfg["unit"] = "px"
        phase = 0

        def advance(w):
            nonlocal phase
            app = w.app
            if phase == 0:
                self.assertIsNone(w.plot_window)
                app.select_candidate(0)
                app.select_candidate(1)
                w.action(w.confirm)
                self.assertIsNotNone(w.plot_window, self.errors)
                self.assertEqual(app.unit, "px")
                phase = 1
            elif phase == 1 and app.state == "END" and w._displayed_count == 35:
                p = w.plot_window
                self.assertEqual(p.plot.history.count, 35)
                self.assertEqual(p.time.cget("text"), "0.340 s")
                self.assertIs(app.idle_image(), app.frame)
                for mode in (1, 2, 0):
                    p.mode.current(mode)
                    p.mode.event_generate("<<ComboboxSelected>>")
                    self.assertEqual(p.plot.mode, mode)
                    self.assertEqual(len(p.plot.tracks), 2)
                    for j, (path, dot, label) in enumerate(p.plot.tracks):
                        self.assertEqual(label.get_text(), chr(65 + j))
                        self.assertTrue(len(path.get_segments()))
                        self.assertAlmostEqual(dot.get_xdata()[0], app.records[-1][j].x)
                        self.assertAlmostEqual(dot.get_ydata()[0], app.records[-1][j].y)
                p.close()
                self.assertIsNone(w.plot_window)
                w.open_plot()
                self.assertEqual(w.plot_window.plot.history.count, 35)
                w.action(w.reset)
                self.assertIsNone(w.plot_window)
                self.assertEqual(app.frame_id, 0)
                phase = 2
                w.close()

        self.run_ui(advance, True)
        self.assertEqual(phase, 2)

    def test_direct_entry_initial_snapshot_before_any_calibration(self):
        self.use_clip()
        stream = cv2.VideoCapture(self.cfg["source"])
        ok, first = stream.read()
        self.assertTrue(ok)
        win = self.t.TrackerWindow(stream, first, 100, False)
        try:
            self.assertEqual(win.app.state, "CALIB")
            with win.state_lock:
                *_, buttons = win._snapshot()
            win._buttons(*buttons)
            self.assertFalse(win.app.camera_locked)
            self.assertIsNone(win.plot_window)
            self.assertEqual(win.buttons["确认 / 开始标定"].cget("text"), "确认四角")
        finally:
            win.close()
            win.root.mainloop()
            win.shutdown()
        self.assertFalse(self.errors)

    def test_live_click_while_moving_then_record_and_plot_only_the_two_chosen(self):
        def motion(n):
            return round(27 * math.sin(n / 24))

        class Camera:
            n = 0
            released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return 100

            def read(self):
                time.sleep(0.01)
                self.n += 1
                dx = motion(self.n)
                return True, scene(
                    dict(x=120 + dx, color=RED),
                    dict(x=444 - dx, color=BLUE),
                    dict(x=275, y=275 + dx, color=GREEN),
                )

            def release(self):
                self.released = True

        def press(w, index):
            x, y = w.app.scan.discs[index].center
            e = SimpleNamespace(
                widget=w.canvas,
                x=round(x * w.view.shown_size[0] / 640 - w.canvas.canvasx(0)),
                y=round(y * w.view.shown_size[1] / 360 - w.canvas.canvasy(0)),
            )
            w.mouse(e, cv2.EVENT_LBUTTONDOWN)
            w.end_drag(e)

        dev = Camera()
        phase = 0

        def advance(w):
            nonlocal phase, pos, last
            app = w.app
            button = w.buttons["确认 / 开始标定"]
            if phase < 3:
                self.assertEqual(app.state, "POINTS", app.message)
                self.assertFalse(app.records)
                self.assertIsNone(app.frames)
                self.assertIsNone(app.journal)
                self.assertIsNone(w.plot_window)
                self.assertEqual(len(app.scan.discs), 3)
            if phase == 0:
                w.open_plot()
                self.assertIsNone(w.plot_window)
                press(w, 2)
                self.assertEqual(len(app.proposals), 1, app.message)
                pos = float(app.readings()[0][2])
                phase = 1
            elif phase == 1 and abs(float(app.readings()[0][2]) - pos) >= 6:
                press(w, 0)
                self.assertEqual(len(app.proposals), 2, app.message)
                pos = float(app.readings()[0][2])
                phase = 2
            elif phase == 2 and abs(float(app.readings()[0][2]) - pos) >= 6:
                self.assertIn("预跟随 2 / 2", w.selection_tip.get())
                self.assertIn("正式开始记录 · 2 盘", button.cget("text"))
                self.assertEqual(len(w.table.get_children()), 2)
                last = app.selection_stamp.number
                button.invoke()
                self.assertIsNotNone(w.plot_window, self.errors)
                self.assertEqual(app.state, "RUN", app.message)
                phase = 3
            elif phase == 3 and w._displayed_count >= 10:
                w.action(app.stop)
                self.assertIsNotNone(w.plot_window)
                plot = w.plot_window.plot
                self.assertEqual(plot.history.count, w._displayed_count)
                self.assertEqual(len(plot.tracks), 2)
                first = app.records[0][0].timing
                self.assertGreater(first.stamp.number, last)
                self.assertEqual((first.index, first.elapsed), (1, 0))
                for rows in app.records:
                    self.assertEqual(len(rows), 2)
                    dx = motion(rows[0].timing.stamp.number)
                    self.assertAlmostEqual(rows[0].x, 444 - dx, delta=0.35)
                    self.assertAlmostEqual(rows[1].x, 120 + dx, delta=0.35)
                w.action(lambda: w.save(data_only=True))
                phase = 4
            elif phase == 4 and not w.saving:
                self.assertTrue(app.saved, app.message)
                phase = 5
                w.close()

        pos = last = 0
        with patch.object(self.t, "open_source", return_value=dev):
            self.run_ui(advance, True)
        self.assertTrue(dev.released)
        self.assertEqual(phase, 5)
        with next(self.temp.glob("*.csv")).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({r["object_label"] for r in rows}, {"A", "B"})
        self.assertGreater(int(rows[0]["source_frame"]), last)
        self.assertEqual(float(rows[0]["time"]), 0.0)

    def test_live_preview_resume_and_fast_close(self):
        class Camera:
            def __init__(self):
                self.released = False
                self.pic = pair()

            def isOpened(self):
                return True

            def get(self, prop):
                return 80

            def read(self):
                time.sleep(0.010)
                return True, self.pic.copy()

            def release(self):
                self.released = True

        for attempt in range(3):
            dev = Camera()
            phase = 0
            pos = 0

            def advance(w, attempt=attempt):
                nonlocal phase, pos
                app = w.app
                if phase == 0:
                    select(app, region(120))
                    select(app, region(405))
                    w.action(w.confirm)
                    self.assertEqual(app.state, "RUN")
                    phase = 1
                elif phase == 1 and w._displayed_count >= 7:
                    self.assertIsNotNone(w.plot_window)
                    self.assertEqual(w.plot_window.plot.history.count, w._displayed_count)
                    w.action(app.stop)
                    pos = app.frame_id
                    phase = 2
                elif phase == 2:
                    w.action(app.start)
                    phase = 3
                elif phase == 3 and w._displayed_count >= pos + 7:
                    self.assertFalse(w.plot_window.plot.history.continuous[pos])
                    if attempt == 1:
                        with patch.object(
                            w.plot_window, "refresh", side_effect=RuntimeError("plot error")
                        ):
                            w.refresh_plot(w._displayed_count)
                        self.assertIsNone(w.plot_window)
                        self.assertEqual(app.state, "RUN")
                        self.assertFalse(app.tracking_lost)
                    self.assertEqual(app.records[pos][0].timing.break_reason, "resume")
                    self.assertTrue(all(len(row) == 2 for row in app.records))
                    self.assertEqual(len(w.table.get_children()), 2)
                    phase = 4
                    w.close()

            with patch.object(self.t, "open_source", return_value=dev):
                self.run_ui(advance, attempt != 0)
            self.assertTrue(dev.released)
            self.assertEqual(phase, 4)

    def test_full_collection_is_deferred_only_within_live_high_speed_capture(self):
        from colliding.window import TrackerWindow

        w = TrackerWindow.__new__(TrackerWindow)
        w._old_gen2_limit = None
        with patch("colliding.window.gc") as collector:
            state = (700, 10, 10)

            def configure(*values):
                nonlocal state
                state = values

            collector.get_threshold.side_effect = lambda: state
            collector.set_threshold.side_effect = configure
            collector.get_count.return_value = (200, 4, 18)
            collector.isenabled.return_value = True
            for w.live, hz in ((False, 150), (True, 60)):
                w.app = SimpleNamespace(fps=hz)
                w._capture_gc(True)
                w._capture_gc(False)
            collector.set_threshold.assert_not_called()
            collector.collect.assert_not_called()

            w.app.fps = 150
            w._capture_gc(True)
            w._capture_gc(True)
            self.assertEqual(state[:2], (700, 10))
            self.assertGreater(state[2], 18)
            collector.collect.assert_not_called()
            w._capture_gc(False)
            w._capture_gc(False)
            collector.collect.assert_called_once_with(2)
            self.assertEqual(state, (700, 10, 10))
            w._capture_gc(True)
            configure(800, 15, 20)
            w._capture_gc(False)
            self.assertEqual(state, (800, 15, 20))

    def test_only_backlogged_live_recording_defers_preview_without_consuming_frames(self):
        import queue

        from colliding.window import TrackerWindow

        w = TrackerWindow.__new__(TrackerWindow)
        w.app = SimpleNamespace(fps=180, state="RUN", frames=SimpleNamespace(pending=4, workers=4))
        w.cap = SimpleNamespace(queue=queue.Queue(maxsize=12))
        w.live = True
        w._last_preview = 20.0
        for i in range(2):
            w.cap.queue.put(i)
        self.assertFalse(w._defer_preview(20.03))
        w.app.frames.pending = 12
        self.assertTrue(w._defer_preview(20.06))
        self.assertFalse(w._defer_preview(20.09))
        w.app.frames.pending = 4
        w.cap.queue.put(2)
        self.assertTrue(w._defer_preview(20.03))
        self.assertFalse(w._defer_preview(20.06))
        for i in range(3, 10):
            w.cap.queue.put(i)
        self.assertTrue(w._defer_preview(20.06))
        self.assertFalse(w._defer_preview(20.09))
        w.live = False
        self.assertFalse(w._defer_preview(20.03))
        w.live, w.app.state = True, "STOP"
        self.assertFalse(w._defer_preview(20.03))
        self.assertEqual([w.cap.queue.get_nowait() for _ in range(10)], list(range(10)))

    def test_preview_reuses_bitmap_without_changing_measurement_pixels(self):
        from colliding.window import DisplayScale, TrackerWindow

        w = TrackerWindow.__new__(TrackerWindow)
        root = w.root = tk.Tk()
        try:
            w.canvas = tk.Canvas(root)
            w.item = w.canvas.create_image(0, 0, anchor="nw")
            w.photo = w._photo_size = None
            w.zoom = tk.IntVar(master=root, value=100)
            w.view = DisplayScale(640, 360)
            raw = pair()
            raw[:12, :12] = (18, 27, 93)
            w._paint(raw)
            ident = str(w.photo)
            self.assertEqual(tuple(map(int, root.tk.call(ident, "get", 0, 0))), (93, 27, 18))
            raw[:12, :12] = (50, 40, 30)
            with patch("colliding.window.ImageTk", None):
                w._paint(raw)
                self.assertEqual(tuple(map(int, root.tk.call(str(w.photo), "get", 0, 0))), (30, 40, 50))
            w.zoom.set(50)
            w._paint(raw)
            self.assertEqual((w.photo.width(), w.photo.height()), (320, 180))
            ident = str(w.photo)
            raw[:12, :12] = (60, 44, 23)
            w._paint(raw)
            self.assertEqual(str(w.photo), ident)
            self.assertEqual(tuple(map(int, root.tk.call(ident, "get", 0, 0))), (23, 44, 60))
            self.assertEqual(raw[0, 0].tolist(), [60, 44, 23])
            self.assertEqual(w.view.to_source(50, 38), (100, 76))
        finally:
            w.photo = None
            root.destroy()
