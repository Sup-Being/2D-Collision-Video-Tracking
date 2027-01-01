"""实验状态机。无 Tk 依赖，可用原始帧重放整个实验。"""

import math
import time
from collections import deque

import cv2
import numpy as np

from .candidates import FrameScan
from .diagnostics import log
from .markers import to_world
from .recording import FrameStore, PositionJournal, draw_tracks
from .timing import CenteredMotion, Measurement, Stamp, Timeline, disc_label
from .tracking import RigidTracker, match_frame, protect_selection

MAX_SECONDS = 30.0


class StableApp:
    def __init__(self, first, fps, *, scan=None):
        self.fps = fps
        self.clean_frame = first
        self.latest_frame = first
        self.frame = first
        self.live_source = False
        self.selection_stamp = None
        self.required = 3
        self.diff_span = 10
        self.frames = None
        self.journal = None
        self.revision = 0
        self.video_mode = "clean"
        self.unit = "mm"
        self.reset(scan=scan)

    def close(self, keep_journal=False):
        if self.frames is not None:
            self.frames.close()
            self.frames = None
        if self.journal is not None:
            self.journal.close(keep=keep_journal)
            self.journal = None

    def reset(self, *, scan=None):
        self.close()
        self.tracking_lost = False
        self.saved = False
        self.records = []
        self.timeline = None
        self.diagnostics = deque(maxlen=1200)
        self.before_failure = None
        self.failure_frame = None
        self.trackers = []
        self.motions = []
        self.state = "CALIB"
        self.h = None
        self.first_live = False
        self.followed = False
        self.resuming = False
        self.all_lost = 0
        self.scan = scan
        self.init_corners()

    @property
    def frame_id(self):
        return len(self.records)

    @property
    def full(self):
        return len(self.records) >= max(1, int(self.fps * MAX_SECONDS))

    @property
    def unsaved(self):
        return not self.saved and bool(self.records or self.diagnostics)

    def init_corners(self):
        hh, ww = self.clean_frame.shape[:2]
        self.corners = [
            [ww * 0.1, hh * 0.1],
            [ww * 0.9, hh * 0.1],
            [ww * 0.9, hh * 0.9],
            [ww * 0.1, hh * 0.9],
        ]
        self.new_selection()
        self.camera_locked = bool(self.scan.selected)
        self.message = "按左上、右上、右下、左下调整四角，确认后输入平面坐标。"

    def validate_corners(self):
        p = np.asarray(self.corners, np.float32)
        if (
            p.shape != (4, 2)
            or not np.isfinite(p).all()
            or not cv2.isContourConvex(p)
            or abs(cv2.contourArea(p)) < 4
        ):
            raise ValueError("四角不可交叉、重合或共线，请按左上、右上、右下、左下调整。")

    def calibrate(self, h):
        self.validate_corners()
        if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
            raise ValueError("无法标定，请检查四角顺序和坐标。")
        selected = self.scan.calibrated(h)
        self.h = h
        self.state = "POINTS"
        self.new_selection()
        self.proposals = selected
        self._selection_changed()

    def preview(self, frame, stamp, discovery=None):
        """实时预选用新图跟随，绝不把预选阶段的时间或坐标带到正式记录中。"""
        self.latest_frame = frame
        if self.state not in ("CALIB", "POINTS"):
            return
        selected = self.proposals if self.state == "POINTS" else None
        self.scan.advance(frame, selected, required=self.required, discovery=discovery)
        self.clean_frame = self.frame = frame
        self.selection_stamp = stamp
        self.followed |= bool(selected)
        self.revision += 1

    def _selection_changed(self):
        self.revision += 1
        if self.proposals:
            protect_selection(self.clean_frame, self.proposals, self.scan.discs)
            self.message = (
                f"已选 {len(self.proposals)} 盘，尚未记录。"
                if self.live_source
                else f"已选 {len(self.proposals)} 盘。"
            ) + " 可继续点选，或正式开始记录。"
        else:
            self.followed = False
            self.message = "点击候选盘，可多选。漏检时从盘中心向外拖出圆圈。"

    def rescan(self):
        self.scan = FrameScan(self.clean_frame)
        self.revision += 1

    def new_selection(self):
        self.drag = None
        self.outline = []
        self.drawing = False
        self.press = None
        self.proposals = []
        self.replace_index = None
        self.revision += 1
        if self.scan is None or self.scan.frame is not self.clean_frame:
            self.rescan()
        n = len(self.scan.discs)
        self.message = (
            f"发现 {n} 个候选盘。点击盘面选中，再点取消；只追踪已选盘。"
            if n
            else "未找到明确的三点组。可按住左键圈住一个盘的三个点。"
        )

    def refresh_selection(self):
        if self.state == "POINTS" and self.live_source:
            self.rescan()
            self._selection_changed()
            self.message = f"已重扫 {len(self.scan.discs)} 个候选，保留已选 {len(self.proposals)} 盘。"

    def undo(self):
        if self.state != "POINTS":
            return
        self.drawing = False
        self.outline = []
        self.press = None
        if self.replace_index is not None:
            self.replace_index = None
            self.message = "已取消重圈，保留原来的盘。"
        elif self.proposals:
            self.proposals.pop()
            self._selection_changed()
            self.message = f"已撤销，现有 {len(self.proposals)} 个盘。可继续点选或圈选。"
        self.revision += 1

    def replace(self, index):
        if self.state != "POINTS" or not 0 <= index < len(self.proposals):
            raise ValueError("请选择需要重圈的盘。")
        self.replace_index = index
        self.outline = []
        self.drawing = False
        self.revision += 1
        self.message = f"请点击候选或重新圈选 {disc_label(index + 1)} 盘。替换成功前保留原盘。"

    def mouse(self, event, x, y):
        if self.state == "POINTS":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.outline = [(x, y)]
                self.drawing = True
                # 按下和松开之间仍在预览。绑定看到的候选，不在松开时按旧坐标重新命中。
                i = self.scan.hit((x, y))
                self.press = None if i is None else self._pick(i)
            elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
                if math.dist(self.outline[-1], (x, y)) >= 2:
                    self.outline.append((x, y))
            elif event == cv2.EVENT_LBUTTONUP and self.drawing:
                if self.outline[-1] != (x, y):
                    self.outline.append((x, y))
                self.finish_selection()
        elif self.state == "CALIB":
            if event == cv2.EVENT_LBUTTONDOWN:
                distances = np.linalg.norm(np.asarray(self.corners) - [x, y], axis=1)
                i = int(np.argmin(distances))
                if distances[i] <= getattr(self, "corner_hit_radius", 20):
                    self.drag = i
                    self.camera_locked = True
                    self.message = "拖动调整四角后点击确认。实时画面会继续更新。"
                elif (index := self.scan.hit((x, y))) is not None:
                    self.scan.toggle(index)
                    self.revision += 1
                    self.message = f"已预选 {len(self.scan.picks)} 盘。请核对四角后确认标定。"
            elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
                hh, ww = self.clean_frame.shape[:2]
                self.corners[self.drag] = [float(np.clip(x, 0, ww - 1)), float(np.clip(y, 0, hh - 1))]
            elif event == cv2.EVENT_LBUTTONUP:
                self.drag = None

    def _add(self, item):
        for i, other in enumerate(self.proposals):
            if i != self.replace_index and not other.lost and item.overlaps(other):
                raise ValueError(f"与 {disc_label(i + 1)} 盘重复用点，请分开选择。")
        if self.replace_index is None:
            self.proposals.append(item)
        else:
            self.proposals[self.replace_index] = item
            self.replace_index = None
        self._selection_changed()

    def _pick(self, index):
        disc = self.scan.discs[index]
        selected = next((tr for tr in self.proposals if not tr.lost and tr.overlaps(disc)), None)
        return self.clean_frame, index, disc, selected

    def _apply_pick(self, pick):
        frame, index, disc, selected = pick
        if self.replace_index is None and selected is not None and selected in self.proposals:
            self.proposals.remove(selected)
            self._selection_changed()
            return
        if frame is not self.clean_frame and disc.probe is not None:
            current = next((d for d in self.scan.discs if d.probe is disc.probe), None)
            if current is not None:
                frame, disc = self.clean_frame, current
        tr = disc.tracker(frame, self.h)
        tr.initial["candidate_id"] = index + 1
        if frame is not self.clean_frame:
            _, (model,) = match_frame([tr], self.clean_frame)
            if not model or not all(model.observed):
                raise ValueError("松开时未能确认这只盘，请在当前画面点选。")
            tr.commit(self.clean_frame, model, self.required)
        self._add(tr)

    def select_candidate(self, index):
        if self.state != "POINTS":
            return
        try:
            self._apply_pick(self._pick(index))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.message = f"该组合未添加：{exc} 可改用手动画圈。"

    def _region(self):
        center = self.outline[0]
        radius = round(math.dist(center, self.outline[-1]))
        # 默认从中心向外拉圆；仍识别旧版沿边缘描闭合轮廓的手势。
        if len(self.outline) >= 3:
            path = np.int32(self.outline)
            extent = max(math.dist(center, p) for p in self.outline)
            if cv2.arcLength(path, False) > 1.8 * extent and cv2.contourArea(path) > 0.23 * extent**2:
                return path
        return cv2.ellipse2Poly(center, (radius, radius), 0, 0, 360, 2)

    def finish_selection(self):
        self.drawing = False
        self.revision += 1
        try:
            if self.outline and all(
                math.dist(self.outline[0], p) <= getattr(self, "click_slop", 4) for p in self.outline
            ):
                if self.press is None:
                    self.message = "点击候选盘内，或在盘中心按住左键向外拖出圆圈。"
                else:
                    self._apply_pick(self.press)
            elif self.outline:
                self._add(RigidTracker.from_outline(self.clean_frame, self.h, self._region()))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.message = f"未添加：{exc} 已选 {len(self.proposals)} 盘不变。"
        finally:
            self.outline = []
            self.press = None

    def idle_image(self):
        if self.state not in ("POINTS", "CALIB"):
            if self.records and self.video_mode != "clean":
                return draw_tracks(self.frame.copy(), rows=self.records[-1])
            return self.frame
        out = self.clean_frame.copy()
        if self.state == "POINTS":
            chosen = {
                i: disc_label(n)
                for i, d in enumerate(self.scan.discs)
                for n, tr in enumerate(self.proposals, 1)
                if not tr.lost and tr.overlaps(d)
            }
            self.scan.draw(out, chosen=chosen)
            draw_tracks(out, self.proposals)
            if len(self.outline) > 1:
                cv2.polylines(out, [self._region()], True, (245, 210, 50), 2, cv2.LINE_AA)
                cv2.drawMarker(out, self.outline[0], (245, 210, 50), cv2.MARKER_CROSS, 10, 1)
            return out
        self.scan.draw(out)
        poly = np.rint(self.corners).astype(np.int32)
        cv2.polylines(out, [poly], True, (0, 255, 255), 2)
        for i, (x, y) in enumerate(poly):
            cv2.circle(out, (int(x), int(y)), 8, (0, 255, 255), -1)
            cv2.putText(
                out,
                str(i + 1),
                (int(x) + 10, int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return out

    def confirm(self):
        if self.state != "POINTS" or not self.proposals:
            raise ValueError("请先点选或圈选至少一个盘。")
        if self.drawing or self.replace_index is not None:
            raise ValueError("请先完成本次圈选，或点击撤销。")
        protect_selection(self.clean_frame, self.proposals, self.scan.discs)
        self.motions = [CenteredMotion(self.diff_span, self.fps) for _ in self.proposals]
        self.timeline = Timeline(self.fps)
        # 高帧率文件也能复用相同的局部快路和录像线程；不更改文件时间戳、帧率或读帧顺序。
        self.high_speed = self.fps >= 100
        self.frames = FrameStore(
            high_speed=self.high_speed, frame_bytes=self.clean_frame.nbytes if self.live_source else None
        )
        self.journal = PositionJournal()
        self.trackers = list(self.proposals)
        self.first_live = self.live_source
        self.state = "RUN"
        self.message = "等待正式记录的第一帧…" if self.first_live else "正在记录"
        for tr in self.trackers:
            tr.initial["record_start_points"] = tr.pixel.tolist() if not tr.lost else None
            tr.velocity.fill(0)
            tr.counts.fill(0)
        log.info(
            "confirm discs=%d fps=%s span=%s size=%s jpeg_workers=%d jpeg_limit=%d",
            len(self.trackers),
            self.fps,
            self.diff_span,
            self.clean_frame.shape,
            self.frames.workers,
            self.frames.max_pending,
        )
        if not self.live_source:
            # 本地选定的第一帧是有效测量，既不遗漏也不重复读取。
            stamp = self.selection_stamp or Stamp(1, 0.0, "file_fps")
            self.track_frame(self.clean_frame, stamp, initial=True)

    def stop(self):
        if self.state == "RUN":
            self.state = "STOP"
            self.message = "已暂停。可继续或保存本段记录。"
            log.info("paused frames=%d", self.frame_id)

    def start(self):
        if self.state != "STOP":
            return
        if self.full or self.tracking_lost or (self.frames and self.frames.error):
            raise ValueError("本段不可继续，请先保存数据并重新标记。")
        self.resuming = self.live_source
        if self.resuming:
            for motion in self.motions:
                motion.reset()
        self.state = "RUN"
        self.message = "继续追踪"
        log.info("resume frames=%d split=%s", self.frame_id, self.resuming)

    def storage_check(self):
        if self.frames is not None and self.frames.error:
            self.state = "STOP"
            self.tracking_lost = True
            self.message = self.frames.error + "；已停止，可只保存数据。"
            return False
        return True

    def _validate_live_start(self, frame, chosen):
        # 不再因为某一个盘暂时不可见而清掉其余盘。跟随中缺测按盘单独记空。
        if self.followed or any(m and all(m.observed) for m in chosen):
            return True
        bad = [disc_label(i + 1) for i, m in enumerate(chosen) if not m or not all(m.observed)]
        self.close()
        self.state = "POINTS"
        self.trackers = []
        self.motions = []
        self.clean_frame = self.latest_frame = self.frame = frame
        # 退回点选界面，由预览线程找候选，不让记录线程同步重扫全图。
        self.scan.frame = frame
        self.scan.discs.clear()
        self.new_selection()
        self.message = f"开拍复核未通过（{', '.join(bad)}），请在当前画面重新点选。"
        log.warning("live start rejected: %s", bad)
        return False

    def track_frame(self, frame, stamp, *, initial=False):
        if self.state != "RUN" or not self.storage_check():
            return self.frame
        if frame is None or frame.shape != self.clean_frame.shape:
            raise ValueError("图像尺寸变化，请重新启动并标定。")
        start = time.perf_counter()
        previous = self.timeline.last
        timing = self.timeline.consume(stamp, self.resuming)
        self.resuming = False
        resync = bool(timing.break_reason) or self.first_live
        if not initial:
            # 缺口始终截断差分。仅多盘长缺口需要在已选盘的邻域间检查换位；
            # 单盘一直沿用原版局部搜索，暂停/时钟重置时额外核对身份。
            gap = timing.break_reason in ("dropped", "time_gap")
            relocate = bool(timing.break_reason) and not gap
            if relocate:
                # 人为暂停或时钟重置后重新计票；普通帧号缺口不等于丢盘。
                for tr in self.trackers:
                    tr.counts.fill(0)
            if len(self.trackers) > 1 and previous is not None and gap:
                duration = max(timing.elapsed - previous.elapsed, (timing.gap + 1) / self.fps)
                relocate = duration > max(0.05, 4 / self.fps)
            options, chosen = match_frame(
                self.trackers,
                frame,
                discontinuous=resync,
                relocate=relocate,
                # 单盘的快速路径同样适用于高速文件；多盘只在实时采集时收窄找回范围。
                high_speed=self.high_speed and (self.live_source or len(self.trackers) == 1),
            )
            if self.first_live and not self._validate_live_start(frame, chosen):
                return self.frame
        matched = time.perf_counter()
        self.first_live = False
        rows = []
        missing = []
        for i, (tr, motion) in enumerate(zip(self.trackers, self.motions, strict=True)):
            if initial:
                tr.last_diag = {"initial": True}
                row = Measurement.observed(
                    timing, i + 1, self.diff_span, tr.reference, tr.trusted, "tracked"
                )
            elif chosen[i] is not None:
                model = chosen[i]
                state = tr.commit(frame, model, self.required, resync)
                row = Measurement.observed(timing, i + 1, self.diff_span, model.world, tr.trusted, state)
            else:
                reason = "ambiguous" if options[i] else "lost"
                tr.miss(reason)
                missing.append(disc_label(i + 1))
                row = Measurement(timing, i + 1, self.diff_span, reason, reason=reason)
            if row.valid:
                # commit 总是替换 pixel 而不原地改写，快照不会被下一帧覆盖。
                row.drawing = (
                    tr.pixel,
                    tr.radii,
                    tuple("" if tr.trusted[j] else "?" if tr.counts[j] else "*" for j in range(3)),
                )
            motion.add(row)
            rows.append(row)
        if missing and self.failure_frame is None:
            self.before_failure = self.clean_frame
            self.failure_frame = frame
        self.all_lost = self.all_lost + 1 if len(missing) == len(rows) else 0
        self.records.append(tuple(rows))
        self.journal.append(rows)
        self.saved = False
        self.diagnostics.append(
            dict(
                video_frame=timing.index,
                source_frame=stamp.number,
                match_ms=round((matched - start) * 1000, 3),
                queue_ms=(
                    round(max(0.0, start - stamp.host_read_ns * 1e-9) * 1000, 3)
                    if self.live_source and stamp.host_read_ns is not None
                    else None
                ),
                segment=timing.segment,
                segment_time=timing.segment_time,
                reason=timing.break_reason,
                event=timing.event,
                time_basis=timing.stamp.basis,
                timing_quality=timing.timing_quality,
                missing_frames=timing.missing_frames,
                skipped_reads=timing.skipped_reads,
                objects=[
                    dict(tr.last_diag, object_id=i + 1, status=rows[i].status)
                    for i, tr in enumerate(self.trackers)
                ],
            )
        )
        self.clean_frame = self.latest_frame = frame
        self.frame = frame
        enqueue = time.perf_counter()
        try:
            self.frames.append(frame)
        except (OSError, RuntimeError) as exc:
            self.state = "STOP"
            self.tracking_lost = True
            self.message = f"{exc}；可只保存数据。"
            log.exception("store frame=%d", timing.index)
            return self.frame
        end = time.perf_counter()
        self.diagnostics[-1].update(
            enqueue_ms=round((end - enqueue) * 1000, 3), process_ms=round((end - start) * 1000, 3)
        )
        # 掉帧密集时不再每次写日志。分开记录匹配、录像缓存等待及总开销，以便实测定位。
        if (
            timing.index == 1
            or timing.index % 100 == 0
            or timing.break_reason in ("resume", "source_reset", "clock_reset")
        ):
            tail = list(self.diagnostics)[-100:]

            def p95(key, samples=tail):
                values = sorted(d[key] for d in samples if d.get(key) is not None)
                return values[math.ceil(0.95 * len(values)) - 1] if values else -1.0

            local = [d["objects"][0] for d in tail if d["objects"][0].get("route") == "single_local"]
            detail = ""
            if local:
                detail = (
                    f" flow_p95_ms={p95('flow_ms', local):.3f} color_p95_ms={p95('color_ms', local):.3f}"
                    f" fit_p95_ms={p95('fit_ms', local):.3f} core_frames={sum(bool(d.get('core')) for d in local)}"
                    f" soft_frames={sum(bool(d.get('soft')) for d in local)}"
                    f" unique_frames={sum(bool(d.get('unique_local')) for d in local)}"
                )
            elif len(self.trackers) > 1:
                for i, tr in enumerate(self.trackers):
                    samples = [d["objects"][i] for d in tail]
                    detail += (
                        f" {disc_label(i + 1)}={tr.last_diag.get('route', 'initial')}"
                        f"/{p95('match_ms', samples):.3f}ms"
                        f"/probe:{sum(d.get('route') == 'recovery_probe' for d in samples)}"
                        f"/reid:{sum(d.get('route') == 'reidentify' for d in samples)}"
                    )

            log.info(
                "processed=%d source=%d clock=%s break=%s pending=%d missing=%s source_missing=%d "
                "route=%s roi_px=%d match_p95_ms=%.3f enqueue_p95_ms=%.3f process_p95_ms=%.3f "
                "queue_p95_ms=%.3f%s",
                timing.index,
                stamp.number,
                stamp.basis,
                timing.break_reason,
                self.frames.pending,
                missing,
                self.timeline.missing,
                self.trackers[0].last_diag.get("route", "initial"),
                sum(t.last_diag.get("color_search_pixels", 0) for t in self.trackers),
                p95("match_ms"),
                p95("enqueue_ms"),
                p95("process_ms"),
                p95("queue_ms"),
                detail,
            )
        self.message = f"追踪 {len(rows) - len(missing)} / {len(rows)} 盘"
        if missing:
            self.message += f"   {', '.join(missing)} 暂无唯一匹配，保留空值"
        if self.all_lost >= max(6, min(30, round(self.fps * 0.2))):
            self.state = "STOP"
            self.tracking_lost = True
            self.message = "所有盘持续丢失，已停止。请保存数据后重新标记。"
        elif self.full:
            self.state = "STOP"
            self.message = "已达到 30 秒标称帧数上限，请保存后重新标记。"
        self.storage_check()
        return self.frame

    def initial_info(self):
        return dict(
            objects=[
                dict(tr.initial, object_id=i + 1, label=disc_label(i + 1))
                for i, tr in enumerate(self.trackers)
            ],
            difference_span=self.diff_span,
            nominal_difference_dt=self.diff_span / self.fps,
            time_basis="see CSV time_basis and velocity_time for each row",
            missing_frames=self.timeline.missing if self.timeline else 0,
            unit=self.unit,
            video_mode=self.video_mode,
            live_source=self.live_source,
            recovery_frames=self.required,
            tracking_mode="single_local" if len(self.trackers) == 1 else "multi_local",
            retained_diagnostics=self.diagnostics.maxlen,
        )

    def readings(self):
        """实时表格：中心对应当前帧，后置差分额外给出速度归属时刻。"""
        latest = self.records[-1] if self.records else ()
        values = []
        for i, tr in enumerate(self.proposals):
            if not latest:
                x, y = to_world(tr.pixel, tr.h).mean(0)
                radius = f"{tr.radius:.2f}" if tr.radius else "—"
                marker = f"{math.sqrt(float(tr.areas.mean()) / math.pi):.1f}"
                surface = "#" + "".join(f"{round(float(ch)):02X}" for ch in tr.color[::-1])
                sample = tr.detector.profiles[0]
                hue = (
                    (f"{sample['h']:.0f}" if sample["chromatic"] else "灰度")
                    if tr.detector.similar
                    else "多色"
                )
                source = f"?{tr.initial['candidate_id']}" if "candidate_id" in tr.initial else "手圈"
                detection = "增强" if tr.initial.get("selection_mode") == "enhanced" else "标准"
                mode = "跟随" if self.live_source else "待确认"
                if tr.lost:
                    mode = "找回中"
                elif not tr.trusted.all():
                    mode = "复核"
                if i == self.replace_index:
                    mode = "重圈中"
                values.append(
                    (
                        disc_label(i + 1),
                        mode,
                        "—" if tr.lost else f"{x:.2f}",
                        "—" if tr.lost else f"{y:.2f}",
                        radius,
                        marker,
                        surface,
                        hue,
                        f"{source} · {detection}",
                    )
                )
                continue
            row = latest[i]
            status = {
                "tracked": "3/3",
                "predicted": "预测",
                "checking": "复核",
                "lost": "缺测",
                "ambiguous": "有歧义",
            }[row.status]
            vel = self.motions[i].latest

            def fmt(x):
                return f"{x:.3f}" if math.isfinite(x) else "—"

            speed = ("—",) * 5
            if vel and row.valid:
                speed = (
                    f"{vel.velocity_time:.4f}" + ("" if vel.reliable else " *"),
                    fmt(vel.vx),
                    fmt(vel.vy),
                    fmt(math.hypot(vel.vx, vel.vy)),
                    fmt(vel.omega),
                )
            values.append((disc_label(i + 1), status, fmt(row.x), fmt(row.y), *speed))
        return values
