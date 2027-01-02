"""录像异步缓存、原始观测救援副本和停止后的双表、视频导出。"""

import csv
import json
import math
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import VERSION
from .diagnostics import log, recovery_path
from .grid import GridCorrection, plane_corners
from .postprocess import calculate_motion
from .timing import COLUMNS, disc_label

VIDEO_MODES = {
    "split": "运动读数 + 同步轨迹（推荐）",
    "readouts": "三点标记 + 运动读数",
    "markers": "仅三点标记",
    "clean": "仅原始画面",
}
PALETTE = (
    (0, 207, 255),
    (255, 196, 49),
    (214, 102, 252),
    (90, 231, 138),
    (96, 124, 255),
    (231, 232, 120),
)


class PositionJournal:
    """追加式原始记录的异常退出备份。录制线程不格式化 CSV、不等磁盘。"""

    def __init__(self, records, initial):
        self.path = recovery_path()
        self.failed = False
        self._owned = []
        self._stop = threading.Event()
        self._worker = None
        if self.path is not None:
            self._worker = threading.Thread(
                target=self._run, args=(records, initial), name="raw-backup", daemon=True
            )
            self._worker.start()

    def _run(self, records, initial):
        try:
            meta = self.path.with_suffix(".json")
            with meta.open("x", encoding="utf-8") as f:
                self._owned.append(meta)
                json.dump(initial, f, ensure_ascii=False, allow_nan=False)
            with self.path.open("x", encoding="utf-8-sig", newline="") as f:
                self._owned.append(self.path)
                writer = csv.writer(f)
                writer.writerow((
                    "video_frame", "source_frame", "time", "segment_id", "break_reason",
                    "missing_frames", "skipped_reads", "device_ticks", "tick_hz", "host_read_ns",
                    "source_time", "time_basis", "timing_quality", "object_id", "tracking_status",
                    "p1_reliable", "p2_reliable", "p3_reliable",
                    "p1_u_px", "p1_v_px", "p2_u_px", "p2_v_px", "p3_u_px", "p3_v_px",
                ))
                count = 0
                while True:
                    closing = self._stop.wait(0.25)
                    # 只读完整的一帧（一个元组），主线程从不修改已提交的样本。
                    batch = records[count:]
                    if batch:
                        for rows in batch:
                            for sample in rows:
                                t, s = sample.timing, sample.timing.stamp
                                writer.writerow((
                                    t.index, s.number, t.elapsed, t.segment, t.break_reason,
                                    t.missing_frames, t.skipped_reads, s.ticks, s.tick_hz, s.host_read_ns,
                                    s.seconds, s.basis, t.timing_quality, sample.object_id, sample.status,
                                    *map(int, sample.trust),
                                    *(sample.pixel.ravel() if sample.pixel is not None else (math.nan,) * 6),
                                ))
                        count += len(batch)
                        f.flush()
                    if closing:
                        break
        except Exception:
            self.failed = True
            log.exception("raw recovery file unavailable; manual export remains available")

    def close(self, keep=False):
        if self._worker is None:
            return
        self._stop.set()
        self._worker.join()
        self._worker = None
        if not keep:
            for path in self._owned:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    log.exception("raw recovery cleanup")


class FrameStore:
    """完成的图片只保留文件偏移和长度。后台写失败不等到导出才通知。"""

    def __init__(self, max_pending=None, directory=None, *, high_speed=False, frame_bytes=None):
        # 高速相机先让采集与测量继续。仅在编码赶不上时才会持有额外原图，
        # 普通录像仍 6 张；高速按图像大小限制增长，最多 20 张。显式传参优先。
        if max_pending is None:
            max_pending = 6
            if high_speed and frame_bytes:
                max_pending = max(6, min(20, 120 * 1024**2 // frame_bytes))
        self.max_pending = max_pending
        self._file = tempfile.TemporaryFile(prefix="collision-", suffix=".mjpg", dir=directory)
        # 线程按需创建，不预占整段录像的内存。
        self.workers = min(4, max(2, 1 + (os.cpu_count() or 1) // 4)) if high_speed else 2
        self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="jpeg")
        self._slots = threading.BoundedSemaphore(max_pending)
        self._pending = 0
        self._condition = threading.Condition()
        self._disk = threading.Lock()
        self._index = []
        self.error = None
        self.closed = False

    def __len__(self):
        return len(self._index)

    @property
    def pending(self):
        with self._condition:
            return self._pending

    def _fail(self, index, exc):
        with self._condition:
            if self.error is None:
                self.error = f"视频缓存第 {index + 1} 帧失败：{exc}"
                log.error(self.error, exc_info=True)

    def _done(self):
        with self._condition:
            self._pending -= 1
            self._condition.notify_all()
        self._slots.release()

    def _encode(self, index, image):
        try:
            # 仅缓存供回放的副本；测量始终在原图上完成。
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise OSError("JPEG 编码器返回失败")
            # 完成顺序不保证等于采集顺序；索引键必须是采样帧号。
            with self._disk:
                self._file.seek(0, os.SEEK_END)
                offset = self._file.tell()
                size = self._file.write(memoryview(encoded).cast("B"))
                if size != encoded.nbytes:
                    raise OSError("磁盘写入不完整")
                self._file.flush()
                self._index[index] = (offset, size)
        except Exception as exc:
            self._fail(index, exc)
        finally:
            self._done()

    def append(self, image):
        if self.closed or self.error:
            raise RuntimeError(self.error or "缓存已关闭")
        if not self._slots.acquire(timeout=0.35):
            self.error = "视频缓存阻塞，测量已暂停。请检查磁盘可用空间及写入速度。"
            log.error(self.error)
            raise OSError(self.error)
        if self.error:
            self._slots.release()
            raise OSError(self.error)
        index = len(self._index)
        self._index.append(None)
        with self._condition:
            self._pending += 1
        try:
            self._pool.submit(self._encode, index, image)
        except Exception as exc:
            self._fail(index, exc)
            self._done()
            raise

    def wait(self, timeout=15.0):
        with self._condition:
            if not self._condition.wait_for(lambda: not self._pending, timeout):
                raise TimeoutError("视频写盘等待超时")
            if self.error:
                raise OSError(self.error)

    def images(self):
        self.wait()
        for i, loc in enumerate(self._index, 1):
            if loc is None:
                raise OSError(f"缺少第 {i} 帧")
            offset, size = loc
            with self._disk:
                self._file.seek(offset)
                data = self._file.read(size)
            if len(data) != size:
                raise OSError(f"缓存第 {i} 帧数据不完整")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"缓存第 {i} 帧无法解码")
            yield image

    def close(self):
        if not self.closed:
            self.closed = True
            self._pool.shutdown(wait=True)
            self._file.close()


def draw_tracks(image, trackers=None, rows=None):
    """图像为独立显示副本；所有盘的测量始终只读原始帧。"""
    if rows is not None:
        drawings = [row.drawing for row in rows]
    else:
        drawings = [None if tr.lost else (tr.pixel, tr.radii, ("", "", "")) for tr in trackers]
    for n, drawing in enumerate(drawings):
        if drawing is None:
            continue
        pixel, radii, suffixes = drawing
        key = disc_label(n + 1)
        color = PALETTE[n % len(PALETTE)]
        pts = np.rint(pixel).astype(np.int32)
        cv2.polylines(image, [pts], True, color, 1, cv2.LINE_AA)
        for j, ((x, y), r) in enumerate(zip(pts, radii, strict=True)):
            r = int(round(r))
            point_color = color
            if suffixes[j]:
                point_color = (255, 180, 80) if suffixes[j] == "?" else (0, 93, 255)
            cv2.circle(image, (int(x), int(y)), r + 1, (23, 19, 15), 2, cv2.LINE_AA)
            cv2.circle(image, (int(x), int(y)), r, point_color, 2, cv2.LINE_AA)
            tag = f"{key}{j + 1}{suffixes[j]}"
            for ink, thick in (((10, 15, 25), 3), (point_color, 1)):
                cv2.putText(
                    image,
                    tag,
                    (int(x) + r + 2, int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    ink,
                    thick,
                    cv2.LINE_AA,
                )
    return image


def draw_export_motion(image, rows, *, unit="mm", separate=False):
    """固定列宽避免数字变化导致面板跳动。取本帧回填值而非界面最近速度。"""
    f = rows[0].timing
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    margin = min(12, width // 60, height // 50)
    panel_width = width - 2 * margin
    if not separate:
        panel_width = min(panel_width, max(420, round(width * 0.48)), 780)
    step = min(round(panel_width / 23), max(1, (height - 2 * margin) // (len(rows) + 2)))
    if step < 2 or panel_width < 40:
        return image
    panel_height = step * (len(rows) + 2)
    x = width - margin - panel_width
    panel = image[margin : margin + panel_height, x : x + panel_width]
    if separate:
        panel[:] = (50, 36, 22)
    else:
        cv2.addWeighted(panel, 0.18, np.full_like(panel, (43, 31, 19)), 0.82, 0, dst=panel)
    white = (247, 246, 239)
    muted = (210, 205, 193)

    def text(value, left, right, line, color, align_right=False, ratio=0.61):
        scale = step * ratio / 28
        thick = max(1, round(step / 29))
        size = cv2.getTextSize(value, font, scale, thick)[0][0]
        if size > right - left:
            scale *= max(1, right - left) / size
            size = cv2.getTextSize(value, font, scale, thick)[0][0]
        x = right - size if align_right else left
        cv2.putText(panel, value, (x, round((line + 0.72) * step)), font, scale, color, thick, cv2.LINE_AA)

    pad = max(2, step // 2)
    geometry = {"four": "4PT", "grid": "GRID", "pitch": "GRID / PITCH"}[rows[0].geometry_mode]
    basis = f"{geometry}   {unit}   {unit}/s"
    vt = next((f"  tv={row.velocity_time:.4f}s" for row in rows if row.has_velocity), "")
    text(
        f"{f.elapsed:.4f}s  #{f.stamp.number}  S{f.segment}  N{rows[0].span}{vt}",
        pad,
        int(panel_width * 0.66),
        0,
        white,
    )
    text(basis, int(panel_width * 0.68), panel_width - pad, 0, muted, True, 0.5)
    stops = [int(panel_width * p) for p in (0, 0.095, 0.24, 0.385, 0.54, 0.695, 0.84, 1)]

    def cells(items, line, color, ratio):
        for j, value in enumerate(items):
            text(value, stops[j] + (pad if j == 0 else 1), stops[j + 1] - pad, line, color, j > 0, ratio)

    cells(("ID", "X", "Y", "Vx", "Vy", "|v|", "w (rad/s)"), 1, muted, 0.52)
    for i, row in enumerate(rows, 2):
        key = disc_label(row.object_id)
        color = PALETTE[(row.object_id - 1) % len(PALETTE)]
        if not row.valid:
            text(key, pad, stops[1] - 2, i, color)
            text(row.status.upper(), stops[1] + pad, panel_width - pad, i, color)
            continue
        if row.status != "tracked":
            key += "?" if row.status == "checking" else "*"
        if row.grid_region == "extrapolated":
            key += "!"
        if row.has_velocity:
            vx, vy, omega = f"{row.vx:.2f}", f"{row.vy:.2f}", f"{row.omega:.3f}"
            magnitude = f"{math.hypot(row.vx, row.vy):.2f}"
            if not row.reliable:
                key += "~"
        else:
            vx = vy = magnitude = omega = "--"
        cells((key, f"{row.x:.2f}", f"{row.y:.2f}", vx, vy, magnitude, omega), i, color, 0.64)
    return image


def write_records(path, records):
    partial = path.with_suffix(".csv.part")
    with partial.open("x", newline="", encoding="utf-8-sig") as handle:
        out = csv.writer(handle)
        out.writerow(COLUMNS)
        for rows in records:
            for row in rows:
                out.writerow(row.csv_row())
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)


class TrajectoryPanel:
    """只在导出视频时绘制。读数和轨迹共用同一条记录，不遮住左侧圆盘。"""

    def __init__(self, height, records, metadata):
        self.height = h = max(320, height)
        self.width = w = max(416, 2 * round(h * 0.54))
        self.grid = np.full((h, w, 3), (36, 25, 16), np.uint8)
        self.scale = min(2.6, max(0.72, h / 570))
        self.unit = metadata.get("unit", "mm")
        self.header = min(round(h * 0.43), (len(records[0]) + 2) * round(w / 23) + 24)
        chart = h - self.header
        corners = np.asarray(metadata.get("plot_corners", []), dtype=float)
        samples = [(r.x, r.y) for rows in records for r in rows if r.identity_valid]
        self.axes = [0, 1]
        self.sign = np.array([1, -1])
        calibrated = corners.shape == (4, 2) and np.isfinite(corners).all()
        if calibrated:
            # 四角按画面左上、右上、右下、左下输入。兼容桌面 X 向下、Y 向右等约定，
            # 只调整放映时的轴顺序和方向，不改变数据表或角速度符号。
            right = corners[[1, 2]].mean(0) - corners[[0, 3]].mean(0)
            down = corners[2:].mean(0) - corners[:2].mean(0)
            if abs(right[1]) > abs(right[0]):
                self.axes = [1, 0]
            self.sign = np.where([right[self.axes[0]] < 0, down[self.axes[1]] < 0], -1, 1)
            samples.extend(corners)
        points = np.asarray(samples or [(0.0, 0.0), (1.0, 1.0)])[:, self.axes]
        low, high = points.min(axis=0), points.max(axis=0)
        self.center = (low + high) * 0.5
        self.origin = np.array([w * 0.53, self.header + chart * 0.505])
        # 横纵轴使用同一物理比例；静止盘也有非零显示范围。
        span = high - low
        span = np.maximum(span, max(span) * 0.3 if max(span) > 0 else 1.0)
        self.factor = min(0.76 * w / span[0], 0.70 * chart / span[1])
        self.previous = {}
        self.last = None
        heading = self.header + 0.082 * chart
        x, y = ("XY"[i] for i in self.axes)
        xdir = "right" if self.sign[0] > 0 else "left"
        ydir = "down" if self.sign[1] > 0 else "up"
        self._text(
            self.grid,
            f"{x} {xdir}   {y} {ydir}   ({self.unit})",
            0.035 * w,
            heading,
            (243, 239, 230),
            0.51,
        )
        self._text(self.grid, "~ uncertain    ! extrapolated", 0.535 * w, heading, size=0.45)
        self._draw_axes(span, chart)
        if calibrated:
            outline = np.array([self._position(p) for p in corners], np.int32)
            cv2.polylines(self.grid, [outline], True, (139, 116, 85), 1, cv2.LINE_AA)

    def _draw_axes(self, span, height):
        start = self.origin - span * self.factor / 2
        end = self.origin + span * self.factor / 2
        # 采用 1、2、5 系列的整齐刻度，避免把图框的额外空白误读成桌面尺寸。
        wanted = max(span) / 5
        power = 10 ** math.floor(math.log10(wanted))
        step = power * next((k for k in (1, 2, 5) if k * power >= wanted), 10)
        for axis in (0, 1):
            low = (self.center[axis] - span[axis] / 2) / step
            high = (self.center[axis] + span[axis] / 2) / step
            for k in range(math.ceil(low - 0.02), math.floor(high + 0.02) + 1):
                value = k * step
                delta = (value - self.center[axis]) * self.factor * self.sign[axis]
                pos = round(self.origin[axis] + delta)
                color = (78, 62, 45)
                if axis == 0:
                    cv2.line(self.grid, (pos, round(start[1])), (pos, round(end[1])), color)
                    self._text(self.grid, f"{value:.5g}", pos, end[1] + 0.078 * height, align=0.5)
                else:
                    cv2.line(self.grid, (round(start[0]), pos), (round(end[0]), pos), color)
                    self._text(
                        self.grid,
                        f"{value:.5g}",
                        start[0] - 0.018 * self.width,
                        pos + 0.012 * height,
                        align=1,
                    )

    def _text(self, image, text, x, y, color=(199, 181, 151), size=0.55, align=0, *, outline=False):
        font = cv2.FONT_HERSHEY_SIMPLEX
        thick = max(1, round(self.scale * 0.85))
        scale = self.scale * size
        width = cv2.getTextSize(text, font, scale, thick)[0][0]
        if align and width > self.width * 0.137:
            scale *= self.width * 0.137 / width
            width = cv2.getTextSize(text, font, scale, thick)[0][0]
        pos = (round(x - align * width), round(y))
        if outline:
            # 只画在当前回放副本，防止盘号和同色的历史线段重合。
            cv2.putText(image, text, pos, font, scale, (36, 25, 16), thick * 3 + 1, cv2.LINE_AA)
        cv2.putText(image, text, pos, font, scale, color, thick, cv2.LINE_AA)

    def _position(self, xy):
        pos = (np.asarray(xy)[self.axes] - self.center) * self.sign * self.factor
        return tuple(np.rint(self.origin + pos).astype(int))

    def point(self, row):
        return self._position((row.x, row.y))

    def render(self, rows):
        f = rows[0].timing
        prev = self.last
        link = (
            prev is not None
            and not f.break_reason
            and f.segment == prev.segment
            and f.index == prev.index + 1
            and f.elapsed > prev.elapsed
        )
        current = {r.object_id: self.point(r) for r in rows if r.identity_valid}
        radius = max(4, round(5 * self.scale))
        for key, p in current.items():
            if link and key in self.previous:
                cv2.line(
                    self.grid,
                    self.previous[key],
                    p,
                    PALETTE[(key - 1) % len(PALETTE)],
                    max(2, round(2 * self.scale)),
                    cv2.LINE_AA,
                )
        self.previous, self.last = current, f
        out = self.grid.copy()
        draw_export_motion(out[: self.header], rows, unit=self.unit, separate=True)
        for key, p in current.items():
            color = PALETTE[(key - 1) % len(PALETTE)]
            cv2.circle(out, p, radius + 2, (245, 245, 245), -1, cv2.LINE_AA)
            cv2.circle(out, p, radius, color, -1, cv2.LINE_AA)
            self._text(out, disc_label(key), p[0] + radius * 1.6, p[1] - radius, color, 0.75, outline=True)
        return out


def video_images(frames, records, mode="split", metadata=None):
    """左右两侧共用同一条测量记录，不读取异步预览的最后一帧。"""
    panel = None
    if mode not in VIDEO_MODES:
        raise ValueError("无效的视频显示模式")
    frames.wait()
    if not len(frames) or len(frames) != len(records):
        raise ValueError("视频帧与测量时刻数量不符")
    shape = None
    for image, rows in zip(frames.images(), records, strict=True):
        if shape and shape != image.shape:
            raise ValueError("视频尺寸变化")
        shape = image.shape
        if mode != "clean":
            draw_tracks(image, rows=rows)
        if mode == "readouts":
            draw_export_motion(image, rows, unit=(metadata or {}).get("unit", "mm"))
        h, w = image.shape[:2]
        if mode == "split":
            if panel is None:
                panel = TrajectoryPanel(h, records, metadata or {})
            if h < panel.height:
                top = (panel.height-h)//2
                image = cv2.copyMakeBorder(image, top, panel.height-h-top, 0, 0, cv2.BORDER_CONSTANT)
            image = cv2.hconcat([image, panel.render(rows)])
            h, w = image.shape[:2]
        if h % 2 or w % 2:
            image = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
        yield image


def export_video(frames, records, fps, base, progress, mode="split", metadata=None):
    from fractions import Fraction
    from itertools import chain

    try:
        import av

        h264 = "libx264" in av.codecs_available
    except (ImportError, OSError):
        h264 = False
    ext = ".mp4" if h264 else ".avi"
    final = base.with_suffix(ext)
    temporary = base.with_suffix(".partial" + ext)
    total = len(records)
    images = video_images(frames, records, mode, metadata)
    first = next(images)
    height, width = first.shape[:2]

    def report(stage, i):
        if i == 1 or i % 10 == 0 or i == total:
            progress(f"CSV 已保存 · {stage} {i}/{total}（{i / total:.0%}）")

    if h264:
        # 每半秒写入一个独立片段，异常终止时已完成片段仍有索引。
        rate = Fraction(str(fps)).limit_denominator(10000)
        options = {"movflags": "+frag_keyframe+empty_moov+default_base_moof", "flush_packets": "1"}
        with av.open(str(temporary), "w", format="mp4", options=options) as container:
            stream = container.add_stream("libx264", rate=rate)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            stream.codec_context.gop_size = max(1, round(fps / 2))
            stream.options = {"preset": "veryfast", "crf": "17", "tune": "zerolatency"}
            for i, image in enumerate(chain((first,), images), 1):
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts = i - 1
                frame.time_base = 1 / rate
                for packet in stream.encode(frame):
                    container.mux(packet)
                report("编码 H.264", i)
            for packet in stream.encode():
                container.mux(packet)
    else:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        try:
            if not writer.isOpened():
                raise RuntimeError("AVI 编码器不可用，请安装 av 或检查保存路径")
            for i, image in enumerate(chain((first,), images), 1):
                writer.write(image)
                report("编码 AVI", i)
        finally:
            writer.release()
    check = cv2.VideoCapture(str(temporary))
    try:
        measured = check.get(cv2.CAP_PROP_FPS)
        if not check.isOpened() or not math.isclose(measured, fps, rel_tol=0.001, abs_tol=0.002):
            raise RuntimeError(f"视频打开或帧率校验失败：{measured:g} / {fps:g}")
        for i in range(1, total + 1):
            ok, img = check.read()
            if not ok or img.shape[:2] != (height, width):
                raise RuntimeError(f"第 {i} 帧回读失败")
            report("逐帧校验", i)
        if check.read()[0]:
            raise RuntimeError("视频帧数多于采样时刻数")
    finally:
        check.release()
    temporary.replace(final)
    return final


def export_bundle(
    frames,
    records,
    fps,
    folder,
    initial,
    diagnostics,
    before=None,
    failure=None,
    progress=lambda text: None,
    *,
    data_only=False,
):
    folder = Path(folder)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = folder / ("追踪_" + stamp)
    files = []
    errors = []
    log.info("export start frames=%d fps=%s data_only=%s", len(records), fps, data_only)
    initial = dict(initial)
    geometry = initial.get("geometry", {})
    mode = geometry.get("mode", "four")
    video_mode = initial.get("video_mode", "split")
    metadata = dict(pipeline="offline", csv={}, video_geometry=None)
    playback = None
    if records:
        span = initial["difference_span"]
        progress("正在计算四角线性修正与运动量…")
        playback = calculate_motion(records, fps, span)
        path = folder / (base.name + "_线性修正.csv")
        write_records(path, playback)
        files.append(path)
        metadata["csv"]["four"] = path.name
        try:
            grid = None
            if mode != "four":
                # 先落盘四角表，再处理孔阵。校正失败时不能把四角数据当成球差数据。
                playback = None
                progress("正在逐点计算孔阵球差修正与运动量…")
                grid = GridCorrection.from_metadata(geometry)
                playback = calculate_motion(records, fps, span, grid=grid, mode=mode)
                path = folder / (base.name + "_球差修正.csv")
                write_records(path, playback)
                files.append(path)
                metadata["csv"][mode] = path.name
            if geometry.get("h4") is not None:
                initial["plot_corners"] = plane_corners(
                    geometry["corners_px"], np.asarray(geometry["h4"], dtype=float), grid
                ).tolist()
            if not data_only and video_mode in ("split", "readouts"):
                metadata["video_geometry"] = mode
        except Exception as exc:
            playback = None
            log.exception("motion export failed")
            errors.append("校正数据：" + str(exc))
            metadata["error"] = str(exc)
    stem = "诊断_多盘_" + stamp
    try:
        path = folder / (stem + ".json")
        tmp = path.with_suffix(".json.part")
        with tmp.open("x", encoding="utf-8") as file:
            json.dump(
                dict(
                    version=VERSION,
                    initial=initial,
                    motion_export=metadata,
                    fps=fps,
                    frames=list(diagnostics),
                    total_frames=len(records),
                    video_error=frames.error if frames is not None else None,
                ),
                file,
                ensure_ascii=False,
                allow_nan=False,
            )
        tmp.replace(path)
        files.append(path)
        for label, frame in (("异常前", before), ("异常帧", failure)):
            if frame is not None:
                path = folder / (stem + "_" + label + ".png")
                ok, data = cv2.imencode(".png", frame)
                if not ok:
                    raise ValueError(label + "编码失败")
                path.write_bytes(data.tobytes())
                files.append(path)
    except Exception as exc:
        log.exception("diagnostic export failed")
        errors.append("诊断：" + str(exc))
    if playback and not data_only:
        try:
            label = {"clean": "_原始画面", "markers": "_三点标记"}.get(
                video_mode, "_线性修正" if mode == "four" else "_球差修正"
            )
            files.insert(
                0, export_video(
                    frames, playback, fps, folder / (base.name + label), progress,
                    video_mode, initial,
                )
            )
        except Exception as exc:
            log.exception("video export failed")
            errors.append("视频：" + str(exc))
    if errors:
        raise RuntimeError(
            "\n".join(errors + ["已保存：", *map(str, files), "原记录保留，可只导出数据。"])
        )
    log.info("export complete")
    return files
