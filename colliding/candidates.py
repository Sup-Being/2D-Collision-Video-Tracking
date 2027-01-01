"""标定和点选阶段的候选盘；预跟随不分配采样时间、不写录像。"""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from .diagnostics import log
from .timing import disc_label
from .tracking import RigidTracker, match_frame, protect_selection

_ANGLES = np.arange(16) * math.tau / 16
_RING = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


@dataclass(slots=True)
class _Spot:
    point: tuple
    radius: float
    color: np.ndarray
    surround: np.ndarray
    quality: float


def _masks(image):
    """重叠的色相窗把盘面和标记分开；另查不依赖色相的亮暗圆点。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    for h in range(0, 180, 20):
        mask = cv2.inRange(hsv, (max(0, h - 13), 65, 48), (h + 13, 255, 255))
        if h == 0:
            mask |= cv2.inRange(hsv, (167, 65, 48), (179, 255, 255))
        yield mask
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    # 暗场下全局阈值常把一整块盘面并入背景。另以周围局部平均亮度寻找暗点。
    k = min(123, max(29, round(min(gray.shape) * 0.105) | 1))
    yield cv2.compare(cv2.subtract(cv2.blur(gray, (k, k)), gray), 8, cv2.CMP_GT)


def _suppress_dense_patterns(raw, shape):
    """在截取候选预算前排除密集的同尺度孔阵，不按固定颜色、半径或位置排除圆盘。"""
    if len(raw) <= 72:
        return raw
    height, width = shape
    values = np.asarray(raw, np.float32)
    levels = np.floor(np.log2(values[:, 2])).astype(int)
    keep = np.ones(len(raw), bool)
    for level in np.unique(levels):
        ids = np.flatnonzero(levels == level)
        if len(ids) <= 72:
            continue
        # 每格约一个标记半径，同一孔被多个掩膜命中也只记一个位置。
        step = 1 << int(level)
        grid = np.zeros((height // step + 1, width // step + 1), np.uint8)
        x, y = (values[ids, :2] / step).astype(int).T
        grid[y, x] = 1
        if cv2.countNonZero(grid) <= 72:
            continue
        density = cv2.boxFilter(
            grid, cv2.CV_16U, (37, 37), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        keep[ids] = density[y, x] < 12
    ids = np.flatnonzero(keep)
    if len(ids) > 4096:
        # findContours 的遍历顺序不代表可信度；不要只留下画面下方的前 4096 个孔。
        priority = values[ids, 2] * values[ids, 3]
        ids = ids[np.argsort(-priority, kind="stable")[:4096]]
    return [raw[i] for i in ids]


def _spots(image):
    height, width = image.shape[:2]
    limit = min(height, width) * 0.24
    raw = []
    for mask in _masks(image):
        for shape in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(shape)
            if min(w, h) < 5 or max(w, h) > limit or max(w, h) > 1.8 * min(w, h):
                continue
            area = cv2.contourArea(shape)
            if area < max(12, 0.39 * w * h):
                continue
            roundness = 4 * math.pi * area / cv2.arcLength(shape, True) ** 2
            if roundness < 0.58:
                continue
            m = cv2.moments(shape)
            cx, cy = m["m10"] / area, m["m01"] / area
            r = math.sqrt(area / math.pi) + 0.4
            if min(cx, cy, width - 1 - cx, height - 1 - cy) <= r:
                continue
            raw.append((cx, cy, r, roundness))
    raw = _suppress_dense_patterns(raw, (height, width))
    if not raw:
        return []
    # 在斑点内部和周围取色。先排除低对比噪声，再做有界的邻域组配。
    values = np.array(raw, np.float32)
    centers = values[:, None, :2]
    rings = values[:, None, 2:3] * _RING

    def colors(dist):
        p = np.rint(centers + rings * dist).astype(int)
        return np.median(image[p[:, :, 1].clip(0, height - 1), p[:, :, 0].clip(0, width - 1)], axis=1)

    core, background = colors(0.32), colors(1.55)
    contrast = np.linalg.norm(core - background, axis=1)
    quality = values[:, 3] + 0.45 * np.minimum(1, contrast / 130)
    spots = []
    for i in np.argsort(-quality, kind="stable"):
        if contrast[i] < (22 if background[i].mean() < 90 else 46):
            continue
        x, y, r, _ = raw[i]
        # 被先检测到的盘面大圆不能抹掉盘内三颗小标记；只合并重合的圆心。
        if any(math.dist((x, y), s.point) < 0.7 * min(s.radius, r) for s in spots):
            continue
        spots.append(_Spot((x, y), r, core[i], background[i], float(quality[i])))
        if len(spots) == 72:
            break
    return spots


def _triplets(spots):
    """每个点只与附近大小相近的点配对。允许一个异色的方向标记。"""
    pairs = {}
    for i, a in enumerate(spots):
        adjacent = []
        for j, b in enumerate(spots):
            r = max(a.radius, b.radius)
            if r > 1.65 * min(a.radius, b.radius):
                continue
            d = math.dist(a.point, b.point)
            if 2.2 * r <= d <= 24 * r:
                adjacent.append((d, j))
        pairs[i] = set(j for _, j in sorted(adjacent)[:12])
    options = []
    for i, a in enumerate(spots):
        for j, k in combinations(sorted(j for j in pairs[i] if j > i), 2):
            if k not in pairs[j]:
                continue
            b, c = spots[j], spots[k]
            corners = a, b, c
            sides = [math.dist(p.point, q.point) for p, q in combinations(corners, 2)]
            ratio = min(sides) / max(sides)
            if ratio < 0.48:
                continue
            u, v = a.point
            x, y = b.point
            z, w = c.point
            area2 = abs((x - u) * (w - v) - (y - v) * (z - u))
            if area2 < 0.32 * max(sides) ** 2:
                continue
            base = max(math.dist(p.surround, q.surround) for p, q in combinations(corners, 2))
            if base > 120:
                continue
            colors = [math.dist(p.color, q.color) for p, q in combinations(corners, 2)]
            if min(colors) > 90:
                continue
            radii = [p.radius for p in corners]
            size = min(radii) / max(radii)
            score = sum(p.quality for p in corners) / 3 + 1.4 * ratio + 0.55 * size
            score -= 0.2 * math.log(max(sides) / max(radii)) + 0.003 * base + 0.001 * max(colors)
            options.append((score, (i, j, k)))
    return sorted(options, reverse=True)


def _build(frame, points, radii, homography):
    # 在原图的小矩形内做与手圈相同的颜色复核，避免对每个候选重复全图分割。
    pad = math.ceil(2 * max(radii) + 4)
    x, y = np.maximum(0, np.floor(points.min(0)).astype(int) - pad)
    h, w = frame.shape[:2]
    x2, y2 = np.minimum([w, h], np.ceil(points.max(0)).astype(int) + pad + 1)
    roi = (int(x), int(y), np.full((y2 - y, x2 - x), 255, np.uint8))
    return RigidTracker.initialize(frame, homography, detected=(points, radii, roi))


@dataclass(slots=True, eq=False)
class Candidate:
    pixel: np.ndarray
    radii: np.ndarray
    areas: np.ndarray
    center: tuple
    radius: float
    probe: RigidTracker | None = None

    def tracker(self, frame, h):
        tr = _build(frame, self.pixel, self.radii, h)
        tr.selection_radius = self.radius
        return tr

    @classmethod
    def at(cls, tr, *, probe=False):
        center = tuple(map(float, tr.pixel.mean(0)))
        reach = max(math.dist(center, p) + r for p, r in zip(tr.pixel, tr.radii, strict=True))
        radius = max(reach + 2, getattr(tr, "selection_radius", 1.12 * reach))
        return cls(tr.pixel, tr.radii, tr.areas, center, float(radius), tr if probe else None)


def detect_candidates(frame, *, quick=False):
    """全图找可能的盘，不用盘面颜色或半径硬编码盘号。"""
    if (
        frame is None
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not frame.size
    ):
        raise ValueError("首帧须为非空 BGR 图像")
    height, width = frame.shape[:2]
    if quick and max(width, height) > 960:
        # 仅发现阶段缩小，颜色复核、圆心和标定都在原图完成。
        scale = 960 / max(width, height)
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        spots = _spots(small)
        sx, sy = width / small.shape[1], height / small.shape[0]
        for spot in spots:
            x, y = spot.point
            spot.point = ((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5)
            spot.radius /= scale
    else:
        spots = _spots(frame)
    used = set()
    candidates = []
    checked = 0
    for score, ids in _triplets(spots):
        if used.intersection(ids) or score < 1.6:
            continue
        group = [spots[i] for i in ids]
        points = np.asarray([s.point for s in group], np.float32)
        center = points.mean(0)
        if any(math.dist(center, other.center) < other.radius for other in candidates):
            continue
        angles = np.arctan2(*(points - center).T[::-1])
        order = np.argsort(angles)
        order = np.roll(order, -np.argmin(points[order, 1]))
        radii = np.asarray([max(3, round(group[i].radius)) for i in order])
        checked += 1
        if checked > 48:
            break
        try:
            model = _build(frame, points[order], radii, np.eye(3))
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
        if any(math.dist(model.color, s.surround) > 135 for s in group):
            continue
        center = tuple(map(float, model.pixel.mean(0)))
        reach = max(math.dist(center, p) + r for p, r in zip(model.pixel, radii, strict=True))
        if model.radius and model.radius < 0.88 * reach:
            continue
        radius = min(2 * reach, max(reach + 2, model.radius or 1.12 * reach))
        model.selection_radius = float(radius)
        candidates.append(Candidate.at(model, probe=True))
        used.update(ids)
    return sorted(candidates, key=lambda d: d.center)


class LiveDiscovery:
    """全图重扫只许有一张在途；不挤占正式追踪线程，不积压历史图像。"""

    def __init__(self):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="disc-scan")
        self.future = None
        self.next_scan = 0.0

    def poll(self, frame):
        found = []
        if self.future is not None and self.future.done():
            try:
                found = self.future.result()
            except Exception:
                log.exception("live discovery failed")
            self.future = None
        now = time.monotonic()
        if self.future is None and now >= self.next_scan:
            self.next_scan = now + 0.35
            self.future = self.pool.submit(detect_candidates, frame, quick=True)
        return found

    def suspend(self):
        # 已经进入 OpenCV 的任务不能中断；取消排队任务、丢弃旧结果，绝不等待或续投。
        if self.future is not None:
            self.future.cancel()
            self.future = None

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


@dataclass(slots=True)
class FrameScan:
    """候选和显示图始终属于同一帧。标定前也可用像素坐标跟随已点选的盘。"""

    frame: np.ndarray
    discs: list = field(init=False)
    picks: list = field(default_factory=list)
    next_scan: float = field(default=0.0, init=False)

    def __post_init__(self):
        try:
            self.discs = detect_candidates(self.frame)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            log.exception("first frame scan failed; manual outlines remain available")
            self.discs = []

    def hit(self, point):
        distances = [(math.dist(point, d.center) / d.radius, i) for i, d in enumerate(self.discs)]
        if distances:
            distance, index = min(distances)
            if distance <= 1.04:
                return index
        return None

    @property
    def selected(self):
        return [i for tr in self.picks if not tr.lost for i, d in enumerate(self.discs) if tr.overlaps(d)]

    def toggle(self, index):
        disc = self.discs[index]
        for tr in self.picks:
            if not tr.lost and tr.overlaps(disc):
                self.picks.remove(tr)
                break
        else:
            tr = disc.tracker(self.frame, np.eye(3))
            tr.initial["candidate_id"] = index + 1
            tr.pick_template = self.frame, Candidate.at(tr)
            self.picks.append(tr)
        if self.picks:
            protect_selection(self.frame, self.picks, self.discs)

    def calibrated(self, h):
        # 预选的身份按点击顺序移交，绝不能把新画面按横坐标重新编号。
        result = []
        for tr in self.picks:
            # 以最近一次三点齐全的帧建外观，避免标定确认瞬间的遮挡破坏整组预选。
            source, template = tr.pick_template
            target = template.tracker(source, h)
            target.initial["candidate_id"] = tr.initial["candidate_id"]
            target.pixel = tr.pixel
            target.previous_raw = tr.previous_raw
            target.velocity = tr.velocity.copy()
            target.trusted = tr.trusted.copy()
            target.counts = tr.counts.copy()
            target.lost = tr.lost
            result.append(target)
        self.picks.clear()
        return result

    def advance(self, frame, proposals=None, *, required=3, discovery=None):
        """预跟随只更新位姿。未选候选轻量跟随，不能占用已选盘的观测点。"""
        if frame.shape != self.frame.shape:
            raise ValueError("视频尺寸变化，请重新标定。")
        selected = self.picks if proposals is None else proposals
        unpicked = [
            d
            for d in self.discs
            if d.probe is not None and not any(not tr.lost and tr.overlaps(d) for tr in selected)
        ]
        if selected:
            options, matches = match_frame(selected, frame)
            for tr, options_i, model in zip(selected, options, matches, strict=True):
                if model is None:
                    tr.miss("ambiguous" if options_i else "lost")
                else:
                    tr.commit(frame, model, required)
                    if proposals is None and all(model.observed):
                        tr.pick_template = frame, Candidate.at(tr)

        # 取消点选后沿用该盘的局部跟随器，不必等下一次全图扫描才能再次点中。
        visible = [Candidate.at(tr, probe=True) for tr in selected if not tr.lost]
        if selected:
            # 已知候选仍可就近跟随，方便继续点 B；新增盘由用户主动重扫。
            if discovery is not None:
                discovery.suspend()
        elif discovery is not None:
            unpicked.extend(discovery.poll(frame))
        elif time.monotonic() >= self.next_scan:
            unpicked.extend(detect_candidates(frame, quick=True))
            self.next_scan = time.monotonic() + 0.35
        for candidate in unpicked:
            tr = candidate.probe
            if tr is None:
                continue
            if tr.previous_raw is not frame:
                # 后台扫描返回时物体可能已移动。只画在新帧上复核过的候选。
                options = tr.propose(frame)
                if not options or not all(options[0].observed):
                    continue
                tr.commit(frame, options[0], required)
            current = Candidate.at(tr, probe=True)
            if any(
                tr.overlaps(d) or math.dist(current.center, d.center) < min(current.radius, d.radius)
                for d in visible
            ):
                continue
            visible.append(current)
        self.discs = sorted(visible, key=lambda d: d.center)
        self.frame = frame

    def draw(self, image, *, chosen=None):
        """画在预览副本上。青色问号为待选，绿色字母为已选。"""
        labels = (
            {
                i: disc_label(n)
                for n, tr in enumerate(self.picks, 1)
                if not tr.lost
                for i, disc in enumerate(self.discs)
                if tr.overlaps(disc)
            }
            if chosen is None
            else chosen
        )
        for i, d in enumerate(self.discs):
            active = i in labels
            color = (85, 232, 150) if active else (255, 240, 130)
            label = labels.get(i, f"?{i + 1}")
            center = tuple(round(v) for v in d.center)
            r = round(d.radius)
            pts = np.rint(d.pixel).astype(np.int32)
            for ink, thickness in (((32, 27, 19), 3), (color, 1)):
                cv2.circle(image, center, r, ink, thickness + int(active), cv2.LINE_AA)
                if active and chosen is not None:
                    continue  # 标定完成后正式绘制函数会显示每个标记的点号。
                cv2.polylines(image, [pts], True, ink, thickness, cv2.LINE_AA)
                for point, pr in zip(pts, d.radii, strict=True):
                    cv2.circle(image, tuple(point), round(pr) + 2, ink, thickness, cv2.LINE_AA)
            x = max(0, min(image.shape[1] - 46, center[0] - 16))
            y = center[1] - r - 7
            if y < 21:
                y = min(image.shape[0] - 3, center[1] + r + 22)
            cv2.rectangle(image, (x - 3, y - 18), (x + 37, y + 4), (32, 27, 19), -1)
            cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        return image
