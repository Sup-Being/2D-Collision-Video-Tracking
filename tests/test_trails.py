"""验证 Matplotlib 动画与同一批测量、同一预览帧同步，不干预跟踪。"""

import math
import unittest
from unittest.mock import patch

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from colliding.plotting import TrajectoryAnimation
from colliding.recording import video_images
from colliding.timing import CenteredMotion, FrameTime, Measurement, Stamp
from colliding.trails import PlotHistory
from tests.scenes import BLUE, prepare, region, scene


def observation(
    index,
    x,
    y=35,
    *,
    number=1,
    vx=3.0,
    vy=4.0,
    omega=-2.0,
    segment=1,
    reason="",
    t=None,
    valid=True,
    trusted=True,
):
    t = (index - 1) * 0.1 if t is None else t
    timing = FrameTime(index, t, segment, Stamp(index, t, "device"), reason)
    if not valid:
        return Measurement(timing, number, 4, "lost")
    row = Measurement(
        timing,
        number,
        4,
        "tracked" if trusted else "checking",
        trust=(trusted,) * 3,
        x=x,
        y=y,
        theta=0.0,
        vx=vx,
        vy=vy,
        omega=omega,
        dt=0.4,
        reliable=trusted,
    )
    return row


def pair(count):
    return [
        (observation(i + 1, i * 2), observation(i + 1, 40 - i, number=2, y=62, omega=3))
        for i in range(count)
    ]


class SyncTests(unittest.TestCase):
    def graph(self, n=2):
        fig = Figure(figsize=(7.4, 4.4))
        FigureCanvasAgg(fig)
        p = TrajectoryAnimation(fig, np.float64([[-8, 10], [50, 90]]), n, "mm")
        self.addCleanup(fig.clear)
        self.assertIsInstance(p.animation, FuncAnimation)
        return p

    def test_sample_jumps_match_displayed_frame_not_newest_record(self):
        p = self.graph()
        p.set_mode(0)  # 盘号模式：相同颜色的连续样本应合并成一条折线。
        records = pair(20)
        p.advance(records, 1)
        self.assertEqual(p.history.count, 1)
        self.assertFalse(p.tracks[0][0].get_visible())
        initial = np.asarray(p.figure.canvas.buffer_rgba()).copy()
        for count in (3, 13, 13, 20):
            p.advance(records, count)
            self.assertEqual(p.history.count, count)
            for j, (path, point, label) in enumerate(p.tracks):
                self.assertEqual(len(path.get_segments()), 1)
                self.assertEqual(len(path.get_segments()[0]), count)
                self.assertEqual(point.get_xdata()[0], records[count - 1][j].x)
                self.assertEqual(point.get_ydata()[0], records[count - 1][j].y)
                self.assertEqual(label.get_text(), "AB"[j])
        self.assertFalse(np.array_equal(initial, np.asarray(p.figure.canvas.buffer_rgba())))

    def test_label_uses_one_outline_across_blits_and_resize(self):
        p = self.graph(1)
        rows = [(observation(k + 1, 10 + k, 44),) for k in range(5)]
        label = p.tracks[0][2]
        glyph = label.glyph
        for k in range(1, 6):
            if k == 3:
                p.figure.set_size_inches(6.5, 5)
                p.figure.canvas.draw()
            p.advance(rows, k)
            self.assertIs(label.glyph, glyph)
            self.assertEqual(label.xy, (rows[k - 1][0].x, 44))
            self.assertTrue(label.get_visible())
            image = np.asarray(p.figure.canvas.buffer_rgba())
            x, y = p.ax.transData.transform(label.xy).round().astype(int)
            # 盘号位于点的右上，检查实际渲染结果，不能只有中心点或网格。
            box = image[image.shape[0] - y - 30 : image.shape[0] - y - 8, x + 10 : x + 33, :3]
            self.assertGreater(np.count_nonzero(box[:, :, 0] < 100), 4)

    def test_calibration_coordinates_and_fixed_equal_axes(self):
        p = self.graph(1)
        world = np.float64([[-10, 10], [90, 65], [-110, 75]])
        row = Measurement.observed(observation(1, 1).timing, 1, 4, world, (True,) * 3, "tracked")
        p.advance([(row,)], 1)
        np.testing.assert_allclose(p.history.samples[0, 0, :2], world.mean(axis=0))
        a, b = p.ax.transData.transform([(0, 0), (1, 1)])
        self.assertAlmostEqual(b[0] - a[0], b[1] - a[1])
        self.assertIn("mm", p.ax.get_xlabel())

    def test_pixel_calibration_preserves_screen_direction(self):
        fig = Figure()
        FigureCanvasAgg(fig)
        self.addCleanup(fig.clear)
        c = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], float)
        p = TrajectoryAnimation(fig, c, 1, "px")
        self.assertTrue(p.ax.yaxis_inverted())

    def test_real_difference_backfill_never_reads_future_velocity(self):
        motion = CenteredMotion(4, 10)
        records = []
        for i in range(12):
            row = observation(i + 1, i * 0.3, i * 0.4)
            row.dt = math.nan
            row.theta = -0.1 * i
            motion.add(row)
            records.append((row,))
        h = PlotHistory(1)
        h.append(records, 4)
        self.assertTrue(np.isnan(h.samples[:4, 0, 2:]).all())
        h.append(records, 5)
        self.assertEqual(np.flatnonzero(np.isfinite(h.samples[:5, 0, 2])).tolist(), [2])
        self.assertAlmostEqual(h.samples[2, 0, 2], 5)
        h.append(records, 12)
        np.testing.assert_allclose(h.samples[2:10, 0, 3], -1.0)
        self.assertTrue(np.isnan(h.samples[10:12, 0, 2:]).all())

    def test_pause_loss_and_pending_identity_do_not_bridge(self):
        records = pair(10)
        records[2] = (observation(3, 4, valid=False), records[2][1])
        records[3] = (observation(4, 6, trusted=False), records[3][1])
        p = self.graph()
        p.advance(records, 4)
        self.assertFalse(p.tracks[0][1].get_visible())
        self.assertTrue(p.tracks[1][1].get_visible())
        for reason in ("resume", "dropped", "clock_reset", "source_reset", "time_gap"):
            h = PlotHistory(2)
            records[6] = (observation(7, 12, reason=reason), records[6][1])
            h.append(records, 10)
            self.assertEqual([len(s) for s in h.segments(0)[0]], [2, 2, 4])
            self.assertEqual([len(s) for s in h.segments(1)[0]], [6, 4])
            self.assertTrue(np.isnan(h.samples[2:4, 0]).all())

    def test_default_path_colors_follow_each_signed_omega_not_last_sample(self):
        p = self.graph(1)
        records = [
            (observation(i + 1, 2 * i, omega=w),) for i, w in enumerate((0, -4, -4, 0, 4, 4, 4, 4))
        ]
        p.advance(records, len(records))
        self.assertEqual(p.mode, 2)
        self.assertEqual(p.limit, 4)
        path, point, label = p.tracks[0]
        # 负、零、正、待差分是四种颜色；同色段不丢中间采样，交界不留缝。
        np.testing.assert_allclose(path.get_colors(), p.colors[[0, 32, 64, -1]])
        self.assertEqual([len(a) for a in path.get_segments()], [3, 2, 3, 3])
        self.assertEqual(sum(len(a) - 1 for a in path.get_segments()), len(records) - 1)
        self.assertEqual(list(point.get_xdata()), [14])
        self.assertEqual(label.xy, (14, 35))

    def test_recolor_same_frame_and_signed_omega(self):
        p = self.graph()
        records = pair(20)
        p.advance(records, 12)
        raw = p.history.samples[:12].copy()
        for mode in (1, 2, 0):
            p.set_mode(mode)
            p.advance(records, 12)
            np.testing.assert_array_equal(raw, p.history.samples[:12])
            self.assertEqual(p.history.count, 12)
            if mode:
                left, right = (t[0].get_colors() for t in p.tracks)
                np.testing.assert_allclose(left[-1], p.colors[-1])
                if mode == 1:
                    np.testing.assert_allclose(left[0], right[0])
                else:
                    self.assertFalse(np.array_equal(left[0], right[0]))
                    self.assertEqual(p.limit, 3.0)

    def test_growing_history_keeps_intermediate_samples(self):
        records = pair(501)
        h = PlotHistory(2)
        for n in (1, 230, 390, 501):
            h.append(records, n)
        self.assertEqual(h.count, 501)
        self.assertEqual([len(s) for s in h.segments(0)[0]], [501])
        self.assertEqual(h.samples[500, 1, 0], -460)

    def test_cached_history_matches_full_render_after_gaps_scale_changes_and_resize(self):
        records = [
            (
                observation(
                    i + 1,
                    -5 + i * 0.1,
                    y=50 + 25 * math.sin(i * 0.04),
                    vx=(i % 11) + 1 if i < 340 else 2 * (i % 11) + 1,
                    vy=0,
                    omega=(i % 13) - 6,
                    valid=i not in (77, 127, 256),
                    reason="dropped" if i in (128, 310, 384) else "",
                ),
            )
            for i in range(512)
        ]
        incremental, full = self.graph(1), self.graph(1)
        incremental.set_mode(1)
        for n in (10, 131, 162, 257, 288, 329, 350, 387, 500, 512):
            incremental.advance(records, n)
        self.assertEqual(incremental.archive.count, 384)
        # 尾段与归档块共享一个端点，断帧不能跨块连接。
        self.assertEqual(incremental.history.segments(0, start=383, stop=385), ([], []))
        for mode in (1, 2, 0):
            full.set_mode(mode)
            if incremental.mode != mode:
                incremental.set_mode(mode)
            for redraw in (False, True):
                for plot in (incremental, full):
                    if redraw:
                        plot.figure.set_size_inches(6.8, 4.0)
                        plot.figure.canvas.draw()
                incremental.advance(records, 512)
                with patch.object(full.archive, "prepare", return_value=0):
                    full.advance(records, 512)
                self.assertEqual(incremental.archive.count, 384)
                self.assertEqual(full.archive.count, 0)
                rendered, ref = (
                    np.asarray(p.figure.canvas.buffer_rgba(), dtype=int) for p in (incremental, full)
                )
                # 折线分块处的圆角有亚像素抗锯齿差异，其余轨迹和当前标记应一致。
                self.assertLess(np.abs(rendered - ref).mean(), 0.02)

    def test_long_colored_plot_updates_only_the_unfinished_tail(self):
        plot = self.graph()
        rows = pair(550)
        plot.set_mode(2)
        plot.advance(rows, 536)
        self.assertEqual(plot.archive.count, 512)
        with patch.object(plot.history, "segments", wraps=plot.history.segments) as segments:
            plot.advance(rows, 550)
            self.assertEqual(segments.call_count, 2)
            self.assertTrue(all(c.kwargs["start"] == 511 for c in segments.call_args_list))
        self.assertEqual(plot.history.count, 550)
        self.assertEqual(plot.tracks[1][1].get_xdata()[0], rows[-1][1].x)

    def test_clean_preview_and_replay_are_identical_to_input_before_reencoding(self):
        def draw(i):
            return scene(dict(x=123 + i), dict(x=406 - i, color=BLUE))

        app = prepare(self, draw(0), [region(123), region(406)], span=4)
        for i in range(9):
            app.track_frame(draw(i), Stamp(i + 1, i / 100, "device"))
        app.stop()
        measurements = repr([[r.csv_row() for r in rows] for rows in app.records])
        decoded = list(app.frames.images())
        with (
            patch("colliding.recording.draw_tracks", side_effect=AssertionError),
            patch("colliding.recording.draw_export_motion", side_effect=AssertionError),
        ):
            graph = self.graph()
            for mode in (1, 2, 0):
                graph.set_mode(mode)
                graph.advance(app.records, app.frame_id)
                self.assertIs(app.idle_image(), app.frame)
                np.testing.assert_array_equal(app.idle_image(), draw(8))
                for original, video in zip(decoded, video_images(app.frames, app.records), strict=True):
                    np.testing.assert_array_equal(original, video)
        app.video_mode = "markers"
        self.assertFalse(np.array_equal(app.idle_image(), app.frame))
        self.assertFalse(
            np.array_equal(next(video_images(app.frames, app.records, "readouts")), decoded[0])
        )
        np.testing.assert_array_equal(app.frame, draw(8))
        self.assertEqual(measurements, repr([[r.csv_row() for r in rows] for rows in app.records]))
