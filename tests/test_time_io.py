import csv
import ctypes
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from colliding.diagnostics import logged_process_args, record_exit
from colliding.recording import FrameStore, export_bundle
from colliding.sources import MvsCamera, PrefetchCapture, capture_stamp
from colliding.timing import COLUMNS, CenteredMotion, Measurement, Stamp, Timeline
from tests.scenes import BLUE, RED, prepare, region, scene


class Timing(unittest.TestCase):
    def test_short_gaps_split_velocities_without_repeated_wide_search(self):
        def draw(i):
            return scene(dict(x=120 + i, color=RED), dict(x=410 - i, color=BLUE))

        a = prepare(self, draw(0), [region(120), region(410)], span=2, fps=150)
        for i in [0, 1, 3, 4, 6, 7, 9, 10, 11, 12]:
            a.track_frame(draw(i), Stamp(i, i / 150, "device"))
            p, q = a.records[-1]
            self.assertEqual((p.x, q.x), (120 + i, 410 - i))
            if i in (3, 6, 9):
                self.assertEqual(p.timing.break_reason, "dropped")
                self.assertFalse(any(tr.last_diag["route"] == "reidentify" for tr in a.trackers))
        self.assertTrue(all(not r.has_velocity for rows in a.records[:7] for r in rows))
        self.assertAlmostEqual(a.records[7][0].vx, 150)
        self.assertAlmostEqual(a.records[7][1].vx, -150)
        switched = scene(dict(x=414, color=RED), dict(x=122, color=BLUE))
        a.track_frame(switched, Stamp(90, 0.6, "device"))
        self.assertEqual(tuple(r.x for r in a.records[-1]), (414, 122))
        self.assertTrue(all(tr.last_diag["route"] == "reidentify" for tr in a.trackers))
        for tr in a.trackers:
            self.assertEqual(len(tr.last_diag["color_search_boxes"]), 2)
            self.assertLess(
                tr.last_diag["color_search_pixels"], switched.shape[0] * switched.shape[1] // 3
            )

    def test_frame_gap_never_yields_220(self):
        a = prepare(self, scene(dict(x=170)), [region(170)])
        for i in [0, 1, 2, 3, 4, *range(6, 19)]:
            a.track_frame(scene(dict(x=170 + 2 * i)), Stamp(i, i / 100, "device"))
        self.assertFalse(a.records[5][0].has_velocity)
        self.assertEqual(a.records[5][0].timing.gap, 1)
        self.assertEqual(a.records[5][0].timing.segment, 2)
        self.assertEqual(a.records[5][0].timing.break_reason, "dropped")
        valid = [r[0] for r in a.records if r[0].has_velocity]
        self.assertTrue(valid)
        for row in valid:
            self.assertAlmostEqual(row.vx, 200)
            self.assertTrue(row.reliable)

    def test_resume_does_not_mix_two_segments(self):
        a = prepare(self, scene(dict(x=170)), [region(170)])
        for i in range(6):
            a.track_frame(scene(dict(x=170 + 2 * i)), Stamp(i, i / 100, "device"))
        a.stop()
        a.start()
        for i in range(12, 25):
            a.track_frame(scene(dict(x=170 + 2 * i)), Stamp(i, i / 100, "device"))
        self.assertFalse(a.records[5][0].has_velocity)
        self.assertEqual(a.records[6][0].timing.break_reason, "resume")
        self.assertAlmostEqual(a.records[6][0].timing.elapsed, 0.12)
        self.assertAlmostEqual(a.records[11][0].vx, 200)
        self.assertEqual(a.records[11][0].timing.segment, 2)

    def test_real_dt_angular_wrap_and_timestamp_rollback(self):
        axis = Timeline(100)
        m = CenteredMotion(4, 100)
        rows = []
        for i, t in enumerate((0.0, 0.011, 0.022, 0.034, 0.047)):
            f = axis.consume(Stamp(i, t, "device"))
            row = Measurement(
                f,
                1,
                4,
                "tracked",
                x=300 * t,
                y=-t,
                theta=math.remainder(3.08 + 7 * t, math.tau),
                trust=(True, True, True),
            )
            m.add(row)
            rows.append(row)
        self.assertAlmostEqual(rows[2].vx, 300)
        self.assertAlmostEqual(rows[2].vy, -1)
        self.assertAlmostEqual(rows[2].omega, 7)
        self.assertAlmostEqual(rows[2].dt, 0.047)
        self.assertAlmostEqual(rows[2].velocity_time, 0.0235)
        self.assertAlmostEqual(rows[2].timing.elapsed, 0.022)
        exported = dict(zip(COLUMNS, rows[2].csv_row(), strict=True))
        self.assertEqual(
            COLUMNS[20:34],
            (
                "segment_id",
                "source_frame",
                "source_kind",
                "device_ticks",
                "tick_hz",
                "host_read_ns",
                "time_basis",
                "missing_frames",
                "skipped_reads",
                "event",
                "velocity_time",
                "timing_quality",
                "segment_time",
                "file_pts_s",
            ),
        )
        self.assertAlmostEqual(exported["velocity_time"], 0.0235)
        self.assertEqual(exported["timing_quality"], "hardware")
        f = axis.consume(Stamp(5, 0.01, "device"))
        self.assertEqual(f.break_reason, "clock_reset")
        m.add(Measurement(f, 1, 4, "tracked", x=0, y=0, theta=0.0))
        self.assertIsNone(m.latest)

    def test_hardware_stamp_is_per_frame_and_units_are_not_guessed(self):
        dev = object.__new__(MvsCamera)
        dev.last_id = 111
        dev.tick_hz = 10000000
        dev.device_ticks = 71230000
        first = capture_stamp(dev, 1, 150, True)
        dev.last_id = 115
        dev.device_ticks += 500000
        other = capture_stamp(dev, 2, 150, True)
        self.assertEqual(first.number, 111)
        self.assertEqual(first.tick_hz, 10000000)
        self.assertEqual(first.sequence, 1)
        self.assertGreater(first.host_read_ns, 0)
        self.assertAlmostEqual(other.seconds - first.seconds, 0.05)
        self.assertTrue(first.precise)
        dev.tick_hz = None
        estimate = capture_stamp(dev, 3, 150, True)
        self.assertEqual(estimate.number, 115)
        self.assertEqual(estimate.basis, "mvs_frame_rate")
        self.assertFalse(estimate.precise)

    def test_source_loss_skipped_reads_and_resume_are_distinct(self):
        axis = Timeline(100)

        def sample(n, k, **kwargs):
            return axis.consume(
                Stamp(n, n / 100, "device", ticks=n * 100, tick_hz=10000, sequence=k), **kwargs
            )

        self.assertEqual(sample(250, 76).event, "start")
        f = sample(255, 79)
        self.assertEqual((f.gap, f.skipped_reads, f.missing_frames), (4, 2, 2))
        self.assertEqual((f.event, f.break_reason, f.segment), ("frame_gap", "dropped", 2))
        self.assertEqual(f.segment_time, 0.0)
        self.assertAlmostEqual(f.elapsed, 0.05)
        f = sample(258, 82)
        self.assertEqual((f.event, f.missing_frames, f.skipped_reads), ("skipped_reads", 0, 2))
        f = sample(408, 190, resumed=True)
        self.assertEqual((f.segment, f.event, axis.missing), (4, "resume", 2))
        self.assertAlmostEqual(sample(409, 191).segment_time, 0.01)

    def test_file_pts_gap_reset_and_missing_metadata_do_not_reverse_time(self):
        axis = Timeline(100)

        def pts(n, t):
            return axis.consume(Stamp(n, t, "video_pts", file_pts_s=t))

        pts(40, 10.0)
        f = pts(41, 10.1)
        self.assertEqual((f.event, f.segment), ("pts_gap", 2))
        g = axis.consume(Stamp(44, 0.43, "file_fps"))
        self.assertEqual(g.event, "frame_gap")
        self.assertAlmostEqual(g.elapsed, 0.13)
        h = pts(45, 10.14)
        self.assertAlmostEqual(h.elapsed, 0.14)
        reset = pts(46, 0.01)
        self.assertEqual((reset.event, reset.segment), ("pts_reset", 4))
        self.assertIn("offset_uncertain", reset.timing_quality)
        self.assertFalse(reset.precise)
        self.assertAlmostEqual(reset.elapsed, 0.15)
        self.assertAlmostEqual(pts(47, 0.02).segment_time, 0.01)

    def test_fast_host_samples_are_distinct_even_with_a_coarse_windows_timer(self):
        axis = Timeline(150)
        with patch(
            "colliding.sources.time.perf_counter_ns", side_effect=[51_000_000, 57_666_667, 64_333_333]
        ):
            samples = [axis.consume(capture_stamp(object(), n, 150, True)) for n in range(3)]
        self.assertEqual([s.segment for s in samples], [1, 1, 1])
        self.assertAlmostEqual(samples[-1].elapsed, 2 / 150, places=8)
        self.assertFalse(samples[-1].precise)

    def test_constant_unscaled_device_ticks_are_not_repeated_clock_resets(self):
        axis = Timeline(100)
        for i in range(5):
            f = axis.consume(Stamp(i, i / 100, "mvs_frame_rate", ticks=123, sequence=i))
            self.assertEqual(f.segment, 1)
            self.assertFalse(f.precise)
        axis.consume(Stamp(5, 0.05, "mvs_frame_rate", ticks=140))
        f = axis.consume(Stamp(6, 0.06, "mvs_frame_rate", ticks=140))
        self.assertEqual((f.event, f.segment), ("clock_reset", 2))
        self.assertTrue(axis.consume(Stamp(7, 0.07, "mvs_frame_rate", ticks=140)).elapsed > f.elapsed)

    def test_estimated_time_not_marked_reliable(self):
        a = prepare(self, scene(dict(x=150)), [region(150)], span=2)
        for i in range(3):
            a.track_frame(scene(dict(x=150 + i)), Stamp(i, i * 0.011, "host"))
        self.assertTrue(a.records[1][0].has_velocity)
        self.assertAlmostEqual(a.records[1][0].vx, 1 / 0.011)
        self.assertFalse(a.records[1][0].reliable)


class Capture(unittest.TestCase):
    def test_fast_mvs_does_not_overwrite_retained_views_or_mix_different_sizes(self):
        cam = object.__new__(MvsCamera)
        cam.fps = 180
        code = cv2.COLOR_GRAY2BGR
        raw = np.full((70, 103), 60, np.uint8)
        frame = cam._convert(raw, code)
        roi = frame[10:24, 6:35]
        address = frame.ctypes.data
        del frame
        other = cam._convert(raw + 5, code)
        self.assertNotEqual(address, other.ctypes.data)
        self.assertTrue(np.all(roi == 60))
        self.assertTrue(np.all(other == 65))
        del roi
        recycled = cam._convert(raw + 10, code)
        self.assertEqual(address, recycled.ctypes.data)
        self.assertTrue(np.all(recycled == 70))
        bayer = np.random.default_rng(35).integers(0, 256, (113, 176), dtype=np.uint8)
        old_pool = cam._idle_bgr
        for conversion in (
            cv2.COLOR_BayerRGGB2BGR,
            cv2.COLOR_BayerGBRG2BGR,
            cv2.COLOR_BayerGRBG2BGR,
            cv2.COLOR_BayerBGGR2BGR,
        ):
            np.testing.assert_array_equal(
                cam._convert(bayer, conversion), cv2.cvtColor(bayer, conversion)
            )
        del other, recycled
        self.assertIsNot(old_pool, cam._idle_bgr)
        self.assertTrue(all(len(buf) == bayer.size * 3 for buf in cam._idle_bgr))
        self.assertLessEqual(cam._idle_bgr.maxlen * bayer.size * 3, 48 * 1024**2)

    def test_mvs_buffer_and_metadata_outlive_release(self):
        data = (ctypes.c_ubyte * 16)(*range(16))
        device = object.__new__(MvsCamera)
        device.fps = 180
        device.colors = {1: cv2.COLOR_GRAY2BGR}
        device.last_id = 40
        device.missed = 0
        device.tick_hz = 1000000
        info = SimpleNamespace(
            nFrameNum=44,
            nWidth=4,
            nHeight=4,
            nFrameLen=16,
            enPixelType=1,
            nDevTimeStampHigh=1,
            nDevTimeStampLow=123,
        )
        device.sdk = SimpleNamespace(
            MV_FRAME_OUT=lambda: SimpleNamespace(
                pBufAddr=ctypes.cast(data, ctypes.POINTER(ctypes.c_ubyte)), stFrameInfo=info
            )
        )
        freed = []

        def free(frame):
            freed.append(1)
            data[7] = 254
            return 0

        device.cam = SimpleNamespace(
            MV_CC_GetImageBuffer=lambda f, timeout: 0, MV_CC_FreeImageBuffer=free
        )
        ok, img = device.read()
        self.assertTrue(ok)
        self.assertEqual(len(freed), 1)
        self.assertEqual(int(img[1, 3, 0]), 7)
        self.assertEqual(device.missed, 3)
        stamp = capture_stamp(device, 1, 100, True)
        self.assertEqual(stamp.ticks, (1 << 32) + 123)
        self.assertEqual(stamp.number, 44)
        info.nFrameLen = 4
        with self.assertRaises(RuntimeError):
            device.read()
        self.assertEqual(len(freed), 2)

    def test_child_logging_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracker.log"
            code = (
                "import sys,faulthandler; from colliding.diagnostics import start_session;"
                "start_session(); assert faulthandler.is_enabled();"
                "print('distinct stderr evidence',file=sys.stderr); sys.exit(7)"
            )
            proc = logged_process_args([sys.executable, "-B", "-c", code], path)
            code = proc.wait(timeout=10)
            self.assertEqual(code, 7)
            record_exit(path, code)
            content = path.read_text(encoding="utf8")
            self.assertIn("distinct stderr evidence", content)
            self.assertIn("0x00000007", content)
            self.assertIn("start tracker", content)

    def test_child_interrupted_mid_session_retains_first_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracker.log"
            code = (
                "import os,unittest; from colliding.diagnostics import start_session; start_session();"
                "from tests.scenes import prepare,region,scene,BLUE;"
                "pic=scene(dict(x=145),dict(x=370,color=BLUE));"
                "a=prepare(unittest.TestCase(),pic,[region(145),region(370)],live=False);"
                "os._exit(8)"
            )
            proc = logged_process_args([sys.executable, "-B", "-c", code], path)
            self.assertEqual(proc.wait(timeout=15), 8)
            with path.with_suffix(".recovery.csv").open(encoding="utf-8-sig", newline="") as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual([r["object_label"] for r in rows], ["A", "B"])
            self.assertEqual([float(r["center_x"]) for r in rows], [145, 370])

    def test_blocked_read_has_deadline_owner_releases(self):
        class Busy:
            def __init__(self):
                self.pause = threading.Event()
                self.inside = threading.Event()
                self.released_by = None

            def read(self):
                self.inside.set()
                self.pause.wait(2)
                return False, None

            def release(self):
                self.released_by = threading.current_thread().name

        src = Busy()
        cap = PrefetchCapture(src, live=True, fps=100)
        try:
            self.assertTrue(src.inside.wait(1))
            self.assertFalse(cap.release(timeout=0.02))
            self.assertIsNone(src.released_by)
        finally:
            src.pause.set()
            self.assertTrue(cap.release())
        self.assertEqual(src.released_by, "video-reader")

    def test_live_record_boundary_rejects_both_queued_and_inflight_preview(self):
        inflight, allow_return = threading.Event(), threading.Event()

        class Source:
            index = 1
            released = False

            def read(self):
                self.index += 1
                if self.index == 3:
                    inflight.set()
                    if not allow_return.wait(3):
                        raise TimeoutError("preview read did not finish")
                if self.index > 5:
                    return False, None
                return True, np.full((4, 4, 3), self.index, np.uint8)

            def release(self):
                self.released = True

        dev = Source()
        cap = PrefetchCapture(dev, live=True, fps=150)
        try:
            self.assertTrue(inflight.wait(2))
            cap.set_preview(False)
            allow_return.set()
            result = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result.append((int(frame[0, 0, 0]), cap.last_stamp.number))
            self.assertEqual(result, [(4, 4), (5, 5)])
        finally:
            allow_return.set()
            cap.release()
        self.assertTrue(dev.released)

    def test_capture_queue_is_sized_for_live_mvs_only_and_capped_by_frame_bytes(self):
        # 只在高帧率 MVS 给调度抖动留更多空间；文件、普通相机和大尺寸图仍有硬上限。
        class Camera(MvsCamera):
            def read(self):
                return False, None

            def release(self):
                pass

        for fps, size, expected in (
            (180, 1624 * 1240 * 3, 32),
            (180, 3840 * 2160 * 3, 8),
            (60, 1624 * 1240 * 3, 5),
        ):
            device = object.__new__(Camera)
            device.frame_bytes = size
            cap = PrefetchCapture(device, live=True, fps=fps)
            try:
                self.assertEqual(cap.queue.maxsize, expected)
                self.assertLessEqual(cap.queue.maxsize * size, 192 * 1024**2)
            finally:
                self.assertTrue(cap.release())

    def test_mvs_record_fifo_absorbs_a_short_burst_without_overwriting_frames(self):
        started, release, ready = threading.Event(), threading.Event(), threading.Event()

        class Camera(MvsCamera):
            def __init__(self):
                self.last_id = 1
                self.frame_bytes = 1624 * 1240 * 3

            def read(self):
                if self.last_id == 1:
                    started.set()
                    if not release.wait(2):
                        raise TimeoutError("preview")
                if self.last_id == 26:
                    ready.set()
                    return False, None
                self.last_id += 1
                return True, np.full((2, 2, 3), self.last_id, np.uint8)

            def release(self):
                pass

        camera = Camera()
        cap = PrefetchCapture(camera, live=True, fps=149.968)
        try:
            self.assertTrue(started.wait(2))
            cap.set_preview(False)
            release.set()
            self.assertTrue(ready.wait(2))
            self.assertEqual(cap.queue.maxsize, 27)
            self.assertLessEqual(cap.queue.maxsize * camera.frame_bytes, 192 * 1024**2)
            samples = []
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                samples.append((int(img[0, 0, 0]), cap.last_stamp.number))
            self.assertEqual(samples, [(i, i) for i in range(3, 27)])
        finally:
            release.set()
            cap.release()

    def test_capture_packet_not_overwritten_and_file_no_skipped_frames(self):
        class File:
            def __init__(self):
                self.i = 7
                self.closed = False

            def read(self):
                self.i += 1
                if self.i > 35:
                    return False, None
                return True, np.full((4, 4, 3), self.i, np.uint8)

            def get(self, prop):
                return self.i * 10.0

            def release(self):
                self.closed = True

        dev = File()
        cap = PrefetchCapture(dev, live=False, fps=100, start=7)
        results = []
        try:
            self.assertEqual(cap.last_stamp.number, 7)
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                results.append((int(im[0, 0, 0]), cap.last_stamp.number))
                self.assertAlmostEqual(cap.last_stamp.seconds, int(im[0, 0, 0]) * 0.01)
        finally:
            cap.release()
        self.assertTrue(dev.closed)
        self.assertEqual(results, [(i, i) for i in range(8, 36)])


class Recording(unittest.TestCase):
    def test_fast_camera_buffer_is_bounded_by_count_and_frame_size(self):
        with patch("colliding.recording.os.cpu_count", return_value=12):
            for size, expected in ((1624 * 1240 * 3, 20), (10 * 1024**2, 12), (30 * 1024**2, 6)):
                buf = FrameStore(high_speed=True, frame_bytes=size)
                self.addCleanup(buf.close)
                self.assertEqual(buf.max_pending, expected)
                self.assertEqual(buf.workers, 4)
                self.assertEqual(buf.pending, 0)
        ordinary = FrameStore(frame_bytes=640 * 480 * 3)
        self.addCleanup(ordinary.close)
        self.assertEqual((ordinary.max_pending, ordinary.workers), (6, 2))
        custom = FrameStore(3, high_speed=True, frame_bytes=1000)
        self.addCleanup(custom.close)
        self.assertEqual(custom.max_pending, 3)

    def test_temporary_jpeg_stall_does_not_drop_or_reorder_captured_frames(self):
        ready = threading.Event()
        buf = FrameStore(high_speed=True, frame_bytes=1624 * 1240 * 3)
        self.addCleanup(buf.close)
        encode = cv2.imencode
        camera = object.__new__(MvsCamera)
        camera.fps = 180

        def hold(*args):
            ready.wait(3.0)
            return encode(*args)

        with patch("colliding.recording.cv2.imencode", hold):
            try:
                for k in range(18):
                    raw = np.full((20, 24), 10 * k, np.uint8)
                    buf.append(camera._convert(raw, cv2.COLOR_GRAY2BGR))
                self.assertEqual(buf.pending, 18)
            finally:
                ready.set()
            buf.wait()
        self.assertEqual([int(im[0, 0, 0]) for im in buf.images()], list(range(0, 180, 10)))

    def test_abnormal_close_retains_positions_normal_reset_removes_only_own_file(self):
        im = scene(dict(x=130), dict(x=363, color=BLUE))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.recovery.csv"
            with patch("colliding.recording.recovery_path", return_value=path):
                a = prepare(self, im, [region(130), region(363)], live=False)
                self.assertTrue(path.is_file())
                a.reset()
                self.assertFalse(path.exists())
                b = prepare(self, im, [region(130), region(363)], live=False)
                b.close(keep_journal=True)
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["object_label"] for r in rows], ["A", "B"])
                self.assertEqual(float(rows[1]["center_x"]), 363)
                self.assertNotIn("vx", rows[0])
                copy = path.read_bytes()
                c = prepare(self, im, [region(130)], live=False)
                self.assertTrue(c.journal.failed)
                c.reset()
                self.assertEqual(copy, path.read_bytes())

    def test_disk_cache_order_with_out_of_order_encoding(self):
        store = FrameStore()
        self.addCleanup(store.close)
        orig = cv2.imencode

        def encode(ext, frame, *args):
            if frame[0, 0, 0] == 10:
                time.sleep(0.06)
            return orig(ext, frame, *args)

        with patch("colliding.recording.cv2.imencode", encode):
            for i in range(1, 24):
                store.append(np.full((36, 40, 3), i * 10, np.uint8))
            store.wait()
        self.assertEqual([int(im[0, 0, 0]) for im in store.images()], list(range(10, 240, 10)))
        self.assertEqual(store.pending, 0)
        self.assertTrue(all(isinstance(v, tuple) and len(v) == 2 for v in store._index))
        store.close()
        self.assertTrue(store._file.closed)

    def test_encode_failure_while_recording_preserves_csv(self):
        pic = scene(dict(x=100))
        a = prepare(self, pic, [region(100)])
        with patch("colliding.recording.cv2.imencode", side_effect=RuntimeError("injected encode error")):
            a.track_frame(pic, Stamp(1, 0.1, "device"))
            with self.assertRaisesRegex(OSError, "injected encode error"):
                a.frames.wait()
        a.track_frame(pic, Stamp(2, 0.11, "device"))
        self.assertEqual(a.state, "STOP")
        self.assertIn("injected", a.message)
        self.assertEqual(len(a.records), 1)
        with tempfile.TemporaryDirectory() as folder:
            files = export_bundle(
                a.frames, a.records, 100, folder, a.initial_info(), list(a.diagnostics), data_only=True
            )
            self.assertEqual({f.suffix for f in files}, {".csv", ".json"})
            with files[0].open(encoding="utf-8-sig", newline="") as fp:
                self.assertEqual(len(list(csv.DictReader(fp))), 1)
            self.assertIn("injected", json.loads(files[1].read_text(encoding="utf8"))["video_error"])

    def test_export_matches_frame_object_pairs_odd_size_and_missing(self):
        def raw(i):
            return scene(
                dict(x=120 + i, color=RED) if i != 7 else None,
                dict(x=380 - i, color=BLUE),
                shape=(361, 641),
            )

        a = prepare(self, raw(0), [region(120), region(380)], span=4)
        for i in range(15):
            a.track_frame(raw(i), Stamp(71 + i, 10 + i / 100, "device"))
        a.stop()
        with tempfile.TemporaryDirectory() as tmp:
            files = export_bundle(
                a.frames,
                a.records,
                100,
                tmp,
                a.initial_info(),
                tuple(a.diagnostics),
                a.before_failure,
                a.failure_frame,
            )
            video, table, diag = files[:3]
            self.assertIn(video.suffix, (".mp4", ".avi"))
            self.assertEqual(len(files), 5)
            self.assertFalse(list(Path(tmp).glob("*.part")))
            with table.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames), COLUMNS)
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(None not in row and None not in row.values() for row in rows))
            for i, r in enumerate(rows):
                self.assertEqual(int(r["video_frame"]), 1 + i // 2)
                self.assertEqual(int(r["source_frame"]), 71 + i // 2)
                self.assertEqual(r["object_label"], "AB"[i % 2])
            self.assertTrue(math.isnan(float(rows[14]["center_x"])))
            self.assertEqual(rows[14]["identity_valid"], "0")
            self.assertAlmostEqual(float(rows[15]["vx"]), -100)
            d = json.loads(diag.read_text(encoding="utf8"))
            self.assertEqual(len(d["initial"]["objects"]), 2)
            self.assertEqual(len(d["frames"]), 15)
            cap = cv2.VideoCapture(str(video))
            try:
                self.assertTrue(cap.isOpened())
                for _ in range(15):
                    ok, image = cap.read()
                    self.assertTrue(ok)
                    self.assertEqual(image.shape, (362, 642, 3))
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()
        a.reset()
        self.assertIsNone(a.frames)
        self.assertFalse(a.records)
        self.assertEqual(a.state, "CALIB")
