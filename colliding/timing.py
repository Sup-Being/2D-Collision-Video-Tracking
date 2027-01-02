"""同一张源图只有一个采样时刻；各盘各自保留不跨缺口的差分窗口。"""

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np


def disc_label(object_id):
    """让编号和圈选顺序一致，换边后也不重新排序。"""
    if object_id < 1:
        raise ValueError("物体编号从 1 开始")
    name = ""
    while object_id:
        object_id, r = divmod(object_id - 1, 26)
        name = chr(65 + r) + name
    return name


@dataclass(frozen=True, slots=True)
class Stamp:
    number: int
    seconds: float
    basis: str
    host_seconds: float | None = None
    ticks: int | None = None
    tick_hz: int | None = None
    sequence: int | None = None
    file_pts_s: float | None = None
    host_read_ns: int | None = None

    @property
    def kind(self):
        if self.basis in ("device", "mvs_frame_rate"):
            return "mvs"
        if self.basis in ("video_pts", "file_fps"):
            return "file"
        return "phone" if self.basis == "phone_arrival" else "reader"

    @property
    def precise(self):
        return self.basis in ("device", "video_pts")


@dataclass(frozen=True, slots=True)
class FrameTime:
    index: int  # 从 1 起的视频帧序号，和硬件帧号分开
    elapsed: float  # 全段时间轴，实时暂停也保留真实时间差
    segment: int
    stamp: Stamp
    break_reason: str = ""
    gap: int = 0
    missing_frames: int = 0
    skipped_reads: int = 0
    event: str = ""
    timing_quality: str = "estimated"
    segment_time: float = 0.0

    @property
    def precise(self):
        return self.stamp.precise and not self.timing_quality.startswith("estimated")


class Timeline:
    def __init__(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("帧率必须为有限正数")
        self.fps = fps
        self.last = None
        self.origin = 0.0
        self.offset_known = True
        self.missing = 0
        self.ticks_active = False

    def consume(self, stamp, resumed=False):
        if not math.isfinite(stamp.seconds):
            raise ValueError("采集时间无效")
        prev = self.last
        quality = {"device": "hardware", "video_pts": "presentation"}.get(stamp.basis, "estimated")
        if prev is None:
            self.last = FrameTime(1, 0.0, 1, stamp, event="start", timing_quality=quality)
            return self.last

        last = prev.stamp
        step = stamp.number - last.number
        gap = max(0, step - 1)
        # 上游 v3.3.1：源帧号与采集线程成功读到图像的序号是两件事。
        skipped = (
            max(0, stamp.sequence - last.sequence - 1)
            if stamp.sequence is not None and last.sequence is not None
            else 0
        )
        missing = (
            max(0, gap - skipped)
            if stamp.kind in ("mvs", "phone")
            else (gap if stamp.kind == "file" else 0)
        )
        if not resumed:
            self.missing += missing
        nominal = max(step, 1) / self.fps
        dt = stamp.seconds - last.seconds
        reason = event = ""
        file_pair = stamp.kind == last.kind == "file"
        pts_reset = (
            file_pair
            and stamp.file_pts_s is not None
            and last.file_pts_s is not None
            and last.file_pts_s > 0
            and stamp.file_pts_s <= last.file_pts_s
        )
        tick_reset = False
        if stamp.kind == "mvs" and stamp.ticks is not None and last.ticks is not None:
            delta = stamp.ticks - last.ticks
            tick_reset = delta < 0 or (not delta and self.ticks_active)
            self.ticks_active = delta > 0
            if not delta and not tick_reset and stamp.basis == "device":
                # 某些型号返回固定计数，不要误报每一帧都发生时钟重置。
                stamp = replace(stamp, basis="mvs_frame_rate", seconds=stamp.number / self.fps)
                quality = "estimated"
                dt = nominal
            elif delta > 0 and stamp.tick_hz and stamp.tick_hz == last.tick_hz:
                dt = delta / stamp.tick_hz
        clock_changed = stamp.basis != last.basis or stamp.tick_hz != last.tick_hz
        if file_pair and clock_changed:
            # 缺 PTS 的两侧不能直接做跨基准相减，哪怕同时跳了若干帧。
            dt = nominal
            quality = "estimated"
        if step <= 0:
            reason, event = "source_reset", "counter_reset"
            self.offset_known = False
        elif pts_reset or tick_reset or (clock_changed and not file_pair) or dt <= 0:
            reason, event = "clock_reset", "pts_reset" if file_pair else "clock_reset"
            self.offset_known = False
        elif step > 1 or skipped:
            reason, event = "dropped", "frame_gap" if missing else "skipped_reads"
        elif (
            stamp.precise and (dt * self.fps > 1.5 or (stamp.kind == "mvs" and dt * self.fps < 0.5))
        ) or (not stamp.precise and dt * self.fps > 1.8):
            reason, event = "time_gap", "pts_gap" if file_pair else "clock_gap"
        if reason == "clock_reset" or (reason == "source_reset" and (not stamp.precise or dt <= 0)):
            dt = nominal
            quality = "estimated"
            # 主机时间可用于衔接实时段；文件的读取耗时并不是拍摄时间。
            if not file_pair and stamp.host_seconds is not None and last.host_seconds is not None:
                host_dt = stamp.host_seconds - last.host_seconds
                if host_dt > 0:
                    dt = host_dt
        if resumed:
            reason, event = "resume", "resume"
        elapsed = prev.elapsed + dt
        if reason:
            self.origin = elapsed
        if not self.offset_known:
            quality += "_offset_uncertain"
        self.last = FrameTime(
            prev.index + 1,
            elapsed,
            prev.segment + int(bool(reason)),
            stamp,
            reason,
            gap,
            missing,
            skipped,
            event,
            quality,
            elapsed - self.origin,
        )
        return self.last


EXTRA_COLUMNS = (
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
)

COLUMNS = (
    "time",
    "p1_x",
    "p1_y",
    "p2_x",
    "p2_y",
    "p3_x",
    "p3_y",
    "center_x",
    "center_y",
    "theta",
    "vx",
    "vy",
    "omega",
    "p1_reliable",
    "p2_reliable",
    "p3_reliable",
    "difference_span",
    "difference_dt",
    "velocity_valid",
    "velocity_window_reliable",
    *EXTRA_COLUMNS,
    "object_id",
    "object_label",
    "video_frame",
    "tracking_status",
    "identity_valid",
    "source_time",
    "time_reliable",
    "gap_before",
    "break_reason",
    "host_time",
    "reason",
    "geometry_mode",
    "grid_region",
    "grid_window_inside",
    "p1_u_px", "p1_v_px", "p2_u_px", "p2_v_px", "p3_u_px", "p3_v_px",
)


@dataclass(frozen=True, slots=True)
class TrackSample:
    """匹配器输出的快照。world 是匹配几何所需的四角坐标，不是孔阵读数。"""

    timing: FrameTime
    object_id: int
    status: str
    pixel: np.ndarray | None = None
    world: np.ndarray | None = None
    radii: np.ndarray | None = None
    trust: tuple = (False, False, False)
    observed: tuple = (False, False, False)

    @property
    def drawing(self):
        if self.pixel is None:
            return None
        tags = tuple(
            "" if trusted else "?" if seen else "*"
            for trusted, seen in zip(self.trust, self.observed, strict=True)
        )
        return self.pixel, self.radii, tags


@dataclass(slots=True)
class Measurement:
    timing: FrameTime
    object_id: int
    span: int
    status: str
    points: tuple = (math.nan,) * 6
    trust: tuple = (False, False, False)
    reason: str = ""
    x: float = math.nan
    y: float = math.nan
    theta: float = math.nan
    vx: float = math.nan
    vy: float = math.nan
    omega: float = math.nan
    dt: float = math.nan
    reliable: bool = False
    velocity_time: float = math.nan
    # 回放标记对应原图像素，不把校正后的平面坐标直接画到相机画面上。
    drawing: tuple | None = None
    geometry_mode: str = "four"
    grid_region: str = ""
    grid_window_inside: bool | None = None

    @classmethod
    def observed(cls, timing, object_id, span, world, trusted, status):
        x, y = world.mean(axis=0)
        bearing = math.atan2(world[0, 1] - y, world[0, 0] - x)
        return cls(
            timing,
            object_id,
            span,
            status,
            tuple(map(float, world.ravel())),
            tuple(map(bool, trusted)),
            x=float(x),
            y=float(y),
            theta=bearing,
        )

    @property
    def valid(self):
        return math.isfinite(self.x) and math.isfinite(self.y)

    @property
    def has_velocity(self):
        return math.isfinite(self.dt) and self.dt > 0

    @property
    def identity_valid(self):
        # 整盘找回后处于复核阶段的观测仍留在表中，但不能计为已确认身份。
        return self.valid and sum(self.trust) >= 2

    def csv_row(self):
        f, s = self.timing, self.timing.stamp
        return (
            f.elapsed,
            *self.points,
            self.x,
            self.y,
            self.theta,
            self.vx,
            self.vy,
            self.omega,
            *map(int, self.trust),
            self.span,
            self.dt,
            int(self.has_velocity),
            int(self.reliable),
            f.segment,
            s.number,
            s.kind,
            s.ticks,
            s.tick_hz,
            s.host_read_ns,
            s.basis,
            f.missing_frames,
            f.skipped_reads,
            f.event,
            self.velocity_time,
            f.timing_quality,
            f.segment_time,
            s.file_pts_s,
            self.object_id,
            disc_label(self.object_id),
            f.index,
            self.status,
            int(self.identity_valid),
            s.seconds,
            int(f.precise),
            f.gap,
            f.break_reason,
            s.host_seconds,
            self.reason,
            self.geometry_mode,
            self.grid_region,
            "" if self.grid_window_inside is None else int(self.grid_window_inside),
            *(self.drawing[0].ravel() if self.drawing is not None else (math.nan,) * 6),
        )


def validate_span(span):
    if not isinstance(span, int) or span < 2 or span > 120 or span % 2:
        raise ValueError("差分跨度必须为 2～120 之间的偶数")


class CenteredMotion:
    def __init__(self, span, fps):
        validate_span(span)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("帧率必须为正数")
        self.span = span
        self.samples = deque(maxlen=span + 1)
        self.latest = None

    def reset(self):
        self.samples.clear()
        self.latest = None

    def add(self, row):
        # 整盘找回时的临时坐标可供核对，但确认盘号前不能进入差分窗口。
        if not row.identity_valid:
            self.reset()
            return
        if row.timing.break_reason:
            self.reset()
        angle = row.theta
        if self.samples:
            prev, unwrapped = self.samples[-1]
            if (
                row.timing.segment != prev.timing.segment
                or row.timing.index != prev.timing.index + 1
                or row.timing.elapsed <= prev.timing.elapsed
            ):
                self.reset()
            else:
                angle = unwrapped + math.remainder(angle - prev.theta, math.tau)
        self.samples.append((row, angle))
        if len(self.samples) <= self.span:
            return
        first, a = self.samples[0]
        mid = self.samples[self.span // 2][0]
        dt = row.timing.elapsed - first.timing.elapsed
        if dt <= 0 or not math.isfinite(dt):
            self.reset()
            return
        mid.vx, mid.vy = (row.x - first.x) / dt, (row.y - first.y) / dt
        mid.omega, mid.dt = (angle - a) / dt, dt
        mid.velocity_time = (first.timing.elapsed + row.timing.elapsed) * 0.5
        mid.reliable = all(all(r.trust) and r.timing.precise for r, _ in self.samples)
        if mid.grid_region:
            mid.grid_window_inside = all(r.grid_region == "inside" for r, _ in self.samples)
            mid.reliable &= mid.grid_window_inside
        self.latest = mid
