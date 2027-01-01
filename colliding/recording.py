"""有界在途 JPEG、按采样帧索引的临时文件及长表导出。"""

import csv
import json
import math
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import VERSION
from .diagnostics import log, recovery_path
from .timing import COLUMNS, disc_label

VIDEO_MODES = {"clean": "原始画面", "markers": "三点标记", "readouts": "三点标记 + 回放读数"}
PALETTE = (
    (0, 207, 255),
    (255, 196, 49),
    (214, 102, 252),
    (90, 231, 138),
    (96, 124, 255),
    (231, 232, 120),
)


class PositionJournal:
    """异常退出的本地救援副本。只存已观测的逐帧量，不伪造尚未回填的中心差分。"""

    _deferred = {
        "velocity_time",
        "vx",
        "vy",
        "omega",
        "difference_dt",
        "velocity_valid",
        "velocity_window_reliable",
    }

    def __init__(self):
        self.path = recovery_path()
        self.file = None
        self.writer = None
        self.failed = False
        self.next_flush = 0.0

    def append(self, rows):
        if self.path is None or self.failed:
            return
        try:
            if self.file is None:
                self.file = self.path.open("x", encoding="utf-8-sig", newline="")
                self.writer = csv.writer(self.file)
                self.writer.writerow(name for name in COLUMNS if name not in self._deferred)
                log.info("position recovery: %s", self.path.name)
            for row in rows:
                self.writer.writerow(
                    value
                    for key, value in zip(COLUMNS, row.csv_row(), strict=True)
                    if key not in self._deferred
                )
            now = time.monotonic()
            if now >= self.next_flush:
                self.file.flush()
                self.next_flush = now + 0.25
        except OSError:
            self.failed = True
            log.exception("position recovery file unavailable; manual export remains available")

    def close(self, keep=False):
        if self.file is None:
            return
        try:
            self.file.close()
            if not keep:
                self.path.unlink(missing_ok=True)
        except OSError:
            log.exception("position recovery close")
        finally:
            self.file = None
            self.writer = None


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


def draw_export_motion(image, rows):
    """固定列宽避免数字变化导致面板跳动。取本帧回填值而非界面最近速度。"""
    f = rows[0].timing
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    margin = min(12, width // 60, height // 50)
    panel_width = min(width - 2 * margin, max(420, round(width * 0.48)), 780)
    step = min(round(panel_width / 22), max(1, (height - 2 * margin) // (len(rows) + 2)))
    if step < 2 or panel_width < 40:
        return image
    panel_height = step * (len(rows) + 2)
    x = width - margin - panel_width
    panel = image[margin : margin + panel_height, x : x + panel_width]
    cv2.addWeighted(panel, 0.18, np.full_like(panel, (43, 31, 19)), 0.82, 0, dst=panel)
    white = (247, 246, 239)
    muted = (210, 205, 193)

    def text(value, left, right, line, color, align_right=False, ratio=0.61):
        scale = step * ratio / 28
        size = cv2.getTextSize(value, font, scale, 1)[0][0]
        if size > right - left:
            scale *= max(1, right - left) / size
            size = cv2.getTextSize(value, font, scale, 1)[0][0]
        x = right - size if align_right else left
        cv2.putText(panel, value, (x, round((line + 0.72) * step)), font, scale, color, 1, cv2.LINE_AA)

    pad = max(2, step // 2)
    basis = f.stamp.basis.replace("_", " ").upper()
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


def video_images(frames, records, mode="clean"):
    """默认只输出采集图像。可选旧版点号和读数，视频路径完全不依赖 Plot。"""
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
        if mode == "readouts":
            draw_export_motion(image, rows)
        if mode != "clean":
            draw_tracks(image, rows=rows)
        h, w = image.shape[:2]
        if h % 2 or w % 2:
            image = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
        yield image


def export_video(frames, records, fps, base, progress, mode="clean"):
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
    images = video_images(frames, records, mode)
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
    if records:
        progress("正在保存 CSV…")
        path = base.with_suffix(".csv")
        write_records(path, records)
        files.append(path)
    stem = "诊断_多盘_" + stamp
    try:
        path = folder / (stem + ".json")
        tmp = path.with_suffix(".json.part")
        with tmp.open("x", encoding="utf-8") as file:
            json.dump(
                dict(
                    version=VERSION,
                    initial=initial,
                    fps=fps,
                    frames=diagnostics,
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
    if records and not data_only:
        try:
            files.insert(
                0, export_video(frames, records, fps, base, progress, initial.get("video_mode", "clean"))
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
