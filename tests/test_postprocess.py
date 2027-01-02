"""停止后的双表、视频数据源和异常退出备份。无需相机或显示器。"""

import csv
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from colliding.diagnostics import FrameDiagnostics
from colliding.grid import GridCorrection, GridError
from colliding.postprocess import calculate_motion
from colliding.recording import PositionJournal, TrajectoryPanel, export_bundle, video_images
from colliding.timing import Stamp, Timeline, TrackSample


def calibration():
    # 刻意使用非线性修正：投影三个点的平均值必须不同于投影均值。
    coef = np.zeros((15, 2))
    coef[5, 0] = 3.0
    coef[4, 1] = 0.6
    corners = [[0, 0], [100, 0], [100, 100], [0, 100]]
    return dict(
        model="square_phase_v1",
        mode="pitch",
        pitch_mm=3,
        h4=np.eye(3).tolist(),
        corners_px=corners,
        extent=[100, 100],
        to_world=np.eye(3).tolist(),
        to_grid=np.eye(3).tolist(),
        hull=corners,
        coef=coef.tolist(),
    )


def samples(numbers=(1, 2, 3, 4, 5), *, missing=(), checking=(), resumed=()):
    timeline = Timeline(120)
    out = []
    for read_index, i in enumerate(numbers, 1):
        stamp = Stamp(i, i / 120, "device", sequence=read_index)
        time = timeline.consume(stamp, resumed=i in resumed)
        pair = []
        for n in (1, 2):
            if (i, n) in missing:
                pair.append(TrackSample(time, n, "lost"))
                continue
            # A 穿过 +π，B 反转。运动和盘号相互独立。
            direction = 1 if n == 1 else -1
            angle = math.radians(direction * (171 + 4 * i)) + np.arange(3) * math.tau / 3
            xy = [20 * n + i, 40 - i] + 9 * np.column_stack([np.cos(angle), np.sin(angle)])
            ok = (i, n) not in checking
            pair.append(
                TrackSample(
                    time,
                    n,
                    "tracked" if ok else "checking",
                    xy.copy(),
                    xy,
                    (2, 2, 2),
                    (ok,) * 3,
                    (True,) * 3,
                )
            )
        out.append(tuple(pair))
    return out


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.grid = GridCorrection.from_metadata(calibration())

    def test_marker_first_projection_independent_windows_and_unwrap(self):
        raw = samples()
        base = calculate_motion(raw, 120, 2)
        calibrated = calculate_motion(raw, 120, 2, grid=self.grid, mode="pitch")
        again = calculate_motion(raw, 120, 2, grid=self.grid, mode="pitch")
        for i in range(2):
            a, b = base[1][i], calibrated[1][i]
            self.assertIs(a.timing, b.timing)
            self.assertAlmostEqual(a.vx, 120)
            self.assertAlmostEqual(a.vy, -120)
            self.assertAlmostEqual(a.omega, (1 - 2 * i) * math.radians(4) * 120)
            naive = self.grid.project([[a.x, a.y]])[0][0]
            self.assertGreater(abs(naive[0] - b.x), 0.01)
            self.assertNotAlmostEqual(a.omega, b.omega)
            self.assertNotAlmostEqual(a.vx, b.vx)
            self.assertAlmostEqual(b.vx, (calibrated[2][i].x - calibrated[0][i].x) * 60)
            self.assertAlmostEqual(
                b.omega, math.remainder(calibrated[2][i].theta - calibrated[0][i].theta, math.tau) * 60
            )
            self.assertTrue(b.grid_window_inside and b.reliable)
            self.assertIsNone(a.grid_window_inside)
            self.assertFalse(base[0][i].has_velocity)
            self.assertFalse(calibrated[-1][i].has_velocity)
            self.assertIsNot(b, again[1][i])
            np.testing.assert_array_equal(b.points, again[1][i].points)
            self.assertEqual(b.omega, again[1][i].omega)
            self.assertFalse(hasattr(raw[1][i], "vx"))
            np.testing.assert_array_equal(raw[1][i].pixel, raw[1][i].world)

    def test_lost_and_unconfirmed_only_break_the_affected_disc_and_gaps_break_all(self):
        raw = samples(
            [1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17],
            missing={(3, 1)},
            checking={(5, 1)},
            resumed={15},
        )
        for options in ({}, {"grid": self.grid, "mode": "grid"}):
            frames = calculate_motion(raw, 120, 2, **options)
            self.assertFalse(frames[2][0].valid)
            self.assertTrue(frames[4][0].valid)
            self.assertFalse(frames[4][0].identity_valid)
            self.assertEqual(frames[4][0].drawing[2], ("?", "?", "?"))
            self.assertEqual(frames[7][0].timing.missing_frames, 4)
            self.assertEqual(frames[10][0].timing.break_reason, "resume")
            indices = [[r[j].timing.stamp.number for r in frames if r[j].has_velocity] for j in (0, 1)]
            self.assertEqual(indices, [[13, 16], [2, 3, 4, 5, 6, 13, 16]])

    def test_export_sends_the_corrected_rows_and_axes_to_video(self):
        raw = samples()
        args = dict(geometry=calibration(), difference_span=2, unit="mm")
        with tempfile.TemporaryDirectory() as folder, patch("colliding.recording.export_video") as video:
            video.return_value = Path(folder) / "test.mp4"
            files = export_bundle(None, raw, 120, folder, args, [])
            video.assert_called_once()
            _, playback, _, _, _, mode, meta = video.call_args.args
            self.assertEqual(mode, "split")
            self.assertNotIn("plot_corners", args)
            np.testing.assert_allclose(
                meta["plot_corners"], self.grid.project(args["geometry"]["corners_px"])[0]
            )
            self.assertEqual(files[0], video.return_value)
            base_table, grid_table = map(read_csv, files[1:3])
            self.assertEqual(len(grid_table), 10)
            for i, row in enumerate(r for pair in playback for r in pair):
                self.assertEqual(row.geometry_mode, "pitch")
                self.assertEqual(row.x, float(grid_table[i]["center_x"]))
                self.assertNotEqual(row.x, float(base_table[i]["center_x"]))
                if row.has_velocity:
                    self.assertEqual(row.omega, float(grid_table[i]["omega"]))
            info = json.loads(files[3].read_text(encoding="utf8"))
            self.assertEqual(info["motion_export"]["video_geometry"], "pitch")

    def test_no_grid_never_claims_correction_and_invalid_grid_preserves_linear(self):
        args = dict(geometry={"mode": "four"}, difference_span=2)
        with tempfile.TemporaryDirectory() as folder, patch("colliding.recording.export_video") as video:
            files = export_bundle(None, samples(), 120, folder, args, [], data_only=True)
            video.assert_not_called()
            self.assertEqual(len(files), 2)
            self.assertTrue(files[0].name.endswith("_线性修正.csv"))
            self.assertTrue(all(r["geometry_mode"] == "four" for r in read_csv(files[0])))
            args["geometry"] = dict(calibration(), coef=[])
            with self.assertRaisesRegex(RuntimeError, "线性修正"):
                export_bundle(None, samples(), 120, folder, args, [])
            video.assert_not_called()
            self.assertEqual(len(list(Path(folder).glob("*线性修正.csv"))), 2)
            self.assertFalse(list(Path(folder).glob("*球差修正.csv")))
        with self.assertRaises(GridError):
            GridCorrection.from_metadata(dict(calibration(), hull=[]))
        with self.assertRaises(ValueError):
            calculate_motion(samples(), 120, 2, mode="pitch")
        with self.assertRaises(ValueError):
            calculate_motion(samples(), 120, 2, grid=self.grid)

    def test_video_error_leaves_both_csv_files_and_retry_is_reproducible(self):
        args = dict(geometry=calibration(), difference_span=2)
        raw = samples()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("colliding.recording.export_video", side_effect=OSError("disk")),
        ):
            with self.assertRaisesRegex(RuntimeError, "disk"):
                export_bundle(None, raw, 120, folder, args, [])
            existing = sorted(Path(folder).glob("*.csv"))
            self.assertEqual(len(existing), 2)
            retry = export_bundle(None, raw, 120, folder, args, [], data_only=True)
            self.assertEqual(
                sorted(f.read_bytes() for f in existing),
                sorted(f.read_bytes() for f in retry if f.suffix == ".csv"),
            )

    def test_panel_respects_swapped_or_reversed_axes_without_modifying_data(self):
        rows = calculate_motion(samples(), 120, 2)
        for corners in (
            [[0, 0], [0, 370], [370, 370], [370, 0]],
            [[0, 370], [370, 370], [370, 0], [0, 0]],
            [[370, 0], [0, 0], [0, 370], [370, 370]],
        ):
            panel = TrajectoryPanel(680, rows, {"plot_corners": corners})
            tl, tr, br, bl = [panel._position(p) for p in corners]
            self.assertLess(tl[0], tr[0])
            self.assertLess(tl[1], bl[1])
            self.assertEqual(tr[0], br[0])
            self.assertEqual(bl[1], br[1])
            # 两端各自取整会有一个像素的栅格误差。
            self.assertAlmostEqual(tr[0] - tl[0], bl[1] - tl[1], delta=1)

    def test_video_readouts_and_paths_use_same_rows_and_do_not_bridge_gaps(self):
        raw = samples((1, 2, 3, 4, 8), missing={(2, 1)})
        rows = calculate_motion(raw, 120, 2, grid=self.grid, mode="pitch")

        class Store:
            def wait(self):
                pass

            def __len__(self):
                return len(rows)

            def images(self):
                for _ in rows:
                    yield np.zeros((360, 480, 3), np.uint8)

        with patch("colliding.recording.draw_export_motion") as overlay:
            images = list(video_images(Store(), rows))
            self.assertEqual(overlay.call_count, len(rows))
            for i, call in enumerate(overlay.call_args_list):
                self.assertIs(call.args[1], rows[i])
                self.assertTrue(call.kwargs["separate"])
            self.assertGreater(images[0].shape[1], 480)
        panel = TrajectoryPanel(360, rows, {})
        with patch("colliding.recording.cv2.line") as draw_line:
            for pair in rows:
                panel.render(pair)
            # B: 1→2、2→3、3→4；A: 3→4；4→8 两盘都断开。
            self.assertEqual(draw_line.call_count, 4)


class BackupTests(unittest.TestCase):
    def test_background_raw_backup_flushes_on_close_and_does_not_derive_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.recovery.csv"
            data = []
            with patch("colliding.recording.recovery_path", return_value=path):
                journal = PositionJournal(data, {"geometry": calibration()})
                self.assertIsNot(journal._worker, threading.current_thread())
                data.extend(samples(missing={(3, 1)}))
                journal.close(keep=True)
            self.assertFalse(journal.failed)
            self.assertFalse(journal._worker)
            rows = read_csv(path)
            self.assertEqual(len(rows), 10)
            self.assertNotIn("center_x", rows[0])
            self.assertNotIn("omega", rows[0])
            self.assertEqual(rows[4]["tracking_status"], "lost")
            self.assertTrue(math.isnan(float(rows[4]["p1_u_px"])))
            self.assertEqual(float(rows[-1]["p3_v_px"]), data[-1][-1].pixel[2, 1])
            self.assertEqual(json.loads(path.with_suffix(".json").read_text())["geometry"], calibration())

    def test_normal_close_removes_only_its_own_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.recovery.csv"
            with patch("colliding.recording.recovery_path", return_value=path):
                journal = PositionJournal(samples(), {})
                journal.close()
                self.assertFalse(list(Path(folder).iterdir()))
                path.write_text("unrelated", encoding="utf8")
                journal = PositionJournal([], {})
                journal.close()
                self.assertTrue(journal.failed)
                self.assertEqual(path.read_text(encoding="utf8"), "unrelated")

    def test_deferred_diagnostics_keep_frame_and_disc_order(self):
        data = samples()
        trace = FrameDiagnostics(maxlen=2)
        trackers = [SimpleNamespace(), SimpleNamespace()]
        for i, packet in enumerate(data):
            for n, tracker in enumerate(trackers):
                tracker.last_diag = dict(route=f"frame-{i}-disc-{n}")
            trace.add(packet, trackers, 1.0, 1.003, 1.004, 1.005, False)
        a, b = trace
        self.assertEqual(a["objects"][0]["route"], "frame-3-disc-0")
        self.assertEqual(a["objects"][1]["points"], data[3][1].pixel.tolist())
        self.assertEqual(b["video_frame"], 5)
        self.assertEqual((b["match_ms"], b["enqueue_ms"], b["process_ms"]), (3, 1, 5))
