"""单盘走原版邻域跟踪；只有多盘需要跨盘互斥分配。"""

import math
import time
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .local import Model, match_single
from .markers import RADIUS_LOG_LIMIT, MarkerDetector, area_factor, body_signature, find_markers, to_world


def _marker_colors(frame, points):
    """只采样点芯，避免边缘虚焦时混入盘面。"""
    x, y = np.rint(points).astype(int).T
    dy, dx = np.mgrid[-1:2, -1:2]
    samples = frame[y[:, None, None] + dy, x[:, None, None] + dx]
    return np.median(samples, axis=(1, 2))


@dataclass(slots=True)
class _Identity:
    """与平移、旋转和点号无关的静态特征，只在重新认盘时比较。"""

    features: np.ndarray
    radius: float | None

    @classmethod
    def sample(cls, frame, item, h, inv):
        world = to_world(item.pixel, h).astype(float)
        center = world.mean(0)
        reach = float(np.median(np.linalg.norm(world - center, axis=1)))
        core, radius = body_signature(frame, center, reach, inv)
        sides = sorted(math.dist(a, b) for a, b in combinations(world, 2))
        areas = np.sort(item.areas * area_factor(item.pixel, h))
        colors = _marker_colors(frame, item.pixel)
        chroma = colors / np.maximum(30, colors.sum(axis=1, keepdims=True))
        # 比较相对尺寸，不依赖用户用米、厘米还是像素标定。
        features = np.concatenate(
            (
                1.3 * np.log(np.maximum(sides, 1e-12)),
                0.5 * np.log(np.maximum(areas, 1e-12)),
                2 * core / max(30, float(core.sum())),
                [core.mean() / 170],
                np.sort(chroma, axis=0).ravel(),
                np.sort(colors.mean(axis=1)) / 500,
            )
        )
        return cls(features, radius)

    def distance(self, other):
        cost = float(np.abs(self.features - other.features).sum())
        if self.radius and other.radius:
            cost += 4.5 * abs(math.log(self.radius / other.radius))
        return cost


def protect_selection(frame, trackers, candidates):
    """未选盘的当前外观用作反例，不参与正式测量或写入实验记录。"""
    h, inv = trackers[0].h, trackers[0].inv
    excluded = tuple(
        _Identity.sample(frame, disc, h, inv)
        for disc in candidates
        if not any(tr.overlaps(disc) for tr in trackers)
    )
    for tr in trackers:
        tr.excluded = excluded
        if excluded and not hasattr(tr, "identity") and not tr.lost:
            tr.identity = _Identity.sample(frame, tr, h, inv)
        if not hasattr(tr, "identity"):
            tr.excluded = ()


def _multi_area_floor(shape, homography, physical_areas):
    """多盘按标定面判面积，像素下限要保守到远端最小投影，不能直接用初选像素数。"""
    h, w = shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    # 面积缩放与线性分母的绝对值三次方成反比。若分母在图内变号，不提前设限。
    z = corners @ homography[2, :2] + homography[2, 2]
    if z.min() <= 0 <= z.max():
        return 6
    peak = float(area_factor(corners, homography).max())
    if not math.isfinite(peak) or peak <= 0:
        return 6
    # _evidence 允许的最小比例是弱对比标记的 0.24，向下取整只剔除必然不合格的孔。
    return max(6, math.floor(0.24 * float(min(physical_areas)) / peak))


class RigidTracker:
    """一个圈选物体的外观、物理三角形和最近一次有效位姿。"""

    def __init__(self, frame, points, h, radii, roi=None, *, enhanced=False):
        self.h = np.asarray(h, np.float64)
        self.inv = np.linalg.inv(self.h)
        if roi is None:
            roi = (0, 0, np.full(frame.shape[:2], 255, np.uint8))
        self.detector = MarkerDetector(
            frame, np.asarray(points, np.float32), radii, roi, enhanced=enhanced
        )
        self.pixel = self.detector.pixel.copy()
        self.radii = self.detector.radii
        self.areas = self.detector.areas
        self.reference = to_world(self.pixel, self.h).astype(np.float64)
        if (
            not np.isfinite(self.reference).all()
            or cv2.contourArea(self.reference.astype(np.float32)) < 1e-6
        ):
            raise ValueError("标定或三点位形无效，请检查坐标。")
        self.physical_areas = self.areas * area_factor(self.pixel, self.h)
        self.multi_min_area = _multi_area_floor(frame.shape, self.h, self.physical_areas)
        self.sides = {
            (i, j): math.dist(self.reference[i], self.reference[j]) for i, j in combinations(range(3), 2)
        }
        self.image_sides = {(i,j): math.dist(self.pixel[i], self.pixel[j]) for i,j in self.sides}
        center = self.reference.mean(0)
        self.reach = float(np.median(np.linalg.norm(self.reference - center, axis=1)))
        self.color, self.radius = body_signature(frame, center, self.reach, self.inv)
        self._chroma = self.color / max(30, float(sum(self.color)))
        self._brightness = self.color.mean()
        self._affine = not np.any(self.h[2, :2])
        self.initial = {
            "points": self.pixel.tolist(),
            "homography": self.h.tolist(),
            "world_shape": self.reference.tolist(),
            "marker_areas": self.areas.tolist(),
            "hsv_profiles": self.detector.profiles,
            "body_bgr": self.color.tolist(),
            "body_radius": self.radius,
        }
        self.previous_raw = frame
        self.velocity = np.zeros((3, 2), np.float32)
        self.trusted = np.ones(3, bool)
        self.counts = np.zeros(3, int)
        self.lost = 0
        self.last_diag = {}
        self.excluded = ()

    @classmethod
    def initialize(cls, frame, h, *, outline=None, detected=None, brightness=False):
        """手圈与直选共用标准优先的两步验证。始终在同一张图、同一选区复核。"""
        if (outline is None) == (detected is None):
            raise ValueError("须提供圈选轮廓或已检测的三点组。")
        failures = ["HSV 未在此处检出合格三点组"] if brightness else []
        for enhanced in ((True,) if brightness else (False, True)):
            try:
                points, radii, roi = (
                    find_markers(frame, outline, enhanced=enhanced) if detected is None else detected
                )
                obj = cls(frame, points, h, radii, roi, enhanced=enhanced)
                if not enhanced and not all(p["chromatic"] for p in obj.detector.profiles):
                    raise ValueError("三点未全部通过 HSV 彩色复核")
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                failures.append(str(exc))
                continue
            obj.initial.update(
                selection_mode="enhanced" if enhanced else "standard", selection_failures=failures,
                discovery="brightness" if brightness or (enhanced and outline is not None) else "hsv",
            )
            if outline is not None:
                obj.initial["selection"] = np.asarray(outline, int).tolist()
            return obj
        raise ValueError("标准和增强识别均未通过：" + failures[-1])

    @classmethod
    def from_outline(cls, frame, h, outline):
        return cls.initialize(frame, h, outline=outline)

    def overlaps(self, other):
        return any(
            math.dist(p, q) < max(2.0, 0.75 * max(a, b))
            for p, a in zip(self.pixel, self.radii, strict=True)
            for q, b in zip(other.pixel, other.radii, strict=True)
        )

    def _flow(self, frame, *, include_unverified=False):
        # 在相同原图矩形上做前向、反向金字塔 LK，一致时才参与排序。
        height, width = frame.shape[:2]
        pad = int(np.clip(56 + 2 * np.max(np.abs(self.velocity)), 56, 192))
        x, y = np.maximum(0, self.pixel.min(0).astype(int) - pad)
        right, bottom = self.pixel.max(0).astype(int) + pad + 1
        roi = np.s_[y : min(height, bottom), x : min(width, right)]
        origin = np.array([x, y], np.float32)
        guide = self.pixel.copy()
        good = np.zeros(3, bool)
        if self.lost or self.previous_raw is None or not frame[roi].size:
            return guide, good
        prev = cv2.cvtColor(self.previous_raw[roi], cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(frame[roi], cv2.COLOR_BGR2GRAY)
        old = (self.pixel - origin).reshape(-1, 1, 2)
        try:
            new, status, err = cv2.calcOpticalFlowPyrLK(
                prev, gray, old, None, winSize=(31, 31), maxLevel=4
            )
            if new is None or status is None:
                return guide, good
            found = np.isfinite(new.reshape(3, 2)).all(1) & status.ravel().astype(bool)
            guide[found] = new.reshape(3, 2)[found] + origin
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(
                gray, prev, (guide - origin).reshape(-1, 1, 2), None, winSize=(31, 31), maxLevel=4
            )
            if back is not None and reverse is not None and err is not None:
                fb = np.linalg.norm(back.reshape(3, 2) - old.reshape(3, 2), axis=1)
                good = found & reverse.ravel().astype(bool) & (fb <= 2.5) & (err.ravel() <= 35)
        except cv2.error:
            # 光流不是唯一证据，纹理不足时仍走颜色 + 几何。
            self.last_diag["flow_error"] = True
        if not include_unverified:
            guide[~good] = self.pixel[~good]
        return guide, good

    def _marker_appearance(self, frame, found):
        """重新认盘时比较标记核心，而非只看它是否落在较宽的 HSV 阈值内。"""
        colors = _marker_colors(frame, [d["p"] for d in found]).astype(np.uint8)
        hsv = cv2.cvtColor(colors[:, None, :], cv2.COLOR_BGR2HSV)[:, 0].astype(float)
        costs = []
        for profile in self.detector.profiles:
            if profile["chromatic"]:
                hue = np.abs((hsv[:, 0] - profile["h"] + 90) % 180 - 90)
                costs.append(0.065 * np.minimum(18, hue))
            else:
                costs.append(np.abs(hsv[:, 2] - profile["v"]) / 150)
        return costs

    def check_identity(self, frame, options, relocate):
        # 连续画面优先靠运动确定身份。遮挡或长时间暂停之后，宁可留空也不借用邻盘。
        keep = []
        decisions = {}
        for model in options:
            if not all(model.observed):
                continue
            key = tuple(sorted(map(tuple, model.pixel)))
            if key not in decisions:
                observed = _Identity.sample(frame, model, self.h, self.inv)
                best_other = min(observed.distance(d) for d in self.excluded)
                near = math.dist(self.pixel.mean(0), model.pixel.mean(0)) < 2 * max(self.radii)
                margin = -0.08 if near and not (self.lost or relocate) else 0.08
                decisions[key] = observed.distance(self.identity) + margin < best_other
            if decisions[key]:
                keep.append(model)
        self.last_diag["rejected_other"] = len(options) - len(keep)
        return keep

    def neighborhood(self, shape):
        """多盘换位复核也仅检查各盘最后出现的小区块，不能把中间的桌面包进来。"""
        h, w = shape[:2]
        pad = min(120, max(56, math.ceil(3 * max(self.radii) + 20)))
        x, y = self.pixel.min(0)
        r, b = self.pixel.max(0)
        return (
            max(0, math.floor(x) - pad),
            max(0, math.floor(y) - pad),
            min(w, math.ceil(r) + pad + 1),
            min(h, math.ceil(b) + pad + 1),
        )

    def _evidence(self, frame, discontinuous, peer_boxes, recovery_box):
        height, width = frame.shape[:2]
        reidentify = bool(peer_boxes)
        if discontinuous or reidentify or self.lost:
            flow, good = self.pixel.copy(), np.zeros(3, bool)
        else:
            flow, good = self._flow(frame)
        prediction = self.pixel if discontinuous else self.pixel + self.velocity * min(self.lost + 1, 3)
        distance = float(np.max(np.linalg.norm(self.velocity, axis=1)))
        radius = min(150.0, max(32.0, 3 * max(self.radii), 2 * distance + 16) + min(self.lost, 6) * 18)
        if discontinuous:
            radius = max(radius, 90.0)
        if reidentify:
            # 重叠窗口的同一个色块只计一次。这里不调用任何全图检测。
            boxes = peer_boxes
            by_position = {}
            for box in boxes:
                for item in self.detector.search(
                    frame, box, allow_soft=False, min_area=self.multi_min_area
                ):
                    by_position[tuple(item["p"])] = item
            found = list(by_position.values())
        elif recovery_box is not None:
            # 找回必须在邻域复核中找到三个独立的实测点。先在本盘的同一
            # 矩形里用同一取色条件检查，不再逐帧放大到 150 px、做弱对比补查。
            boxes = [recovery_box]
            found = self.detector.search(
                frame, recovery_box, allow_soft=False, min_area=self.multi_min_area
            )
        else:
            pad = math.ceil(radius + max(16.0, 1.5 * max(self.radii)))
            seeds = np.vstack((flow, prediction, self.pixel))
            x, y = np.maximum(0, np.floor(seeds.min(0)).astype(int) - pad)
            r, b = np.minimum([width, height], np.ceil(seeds.max(0)).astype(int) + pad + 1)
            box = tuple(map(int, (x, y, r, b)))
            boxes = [box]
            found = self.detector.search(frame, box, min_area=self.multi_min_area)
        self.last_diag.update(
            color_search_boxes=boxes,
            color_search_pixels=sum((r - x) * (b - y) for x, y, r, b in boxes),
            flow=good.astype(int).tolist(),
            detections=len(found),
        )
        if len(found) < (3 if self.lost or discontinuous or reidentify else 2):
            return None
        pixels = np.array([d["p"] for d in found], np.float32)
        observed = to_world(pixels, self.h).astype(np.float64)
        areas = area_factor(pixels, self.h) * [d["area"] for d in found]
        appearance = self._marker_appearance(frame, found) if reidentify else None
        costs = []
        for i, p in enumerate(self.pixel):
            choices = {}
            for j, d in enumerate(found):
                if i not in d["profiles"]:
                    continue
                ratio = areas[j] / self.physical_areas[i]
                if not (0.24 <= ratio <= 4 if d["soft"] else 0.35 <= ratio <= 2.9):
                    continue
                if reidentify:
                    # 长时间遮挡、实时暂停后，旧位置到新位置的距离不是身份信息。
                    choices[j] = 1.55 * abs(math.log(ratio)) + appearance[i][j]
                    continue
                q = d["p"]
                dist = min(math.dist(q, p), math.dist(q, prediction[i]), math.dist(q, flow[i]))
                if dist > radius:
                    continue
                # 颜色和物理面积是身份信息；碰撞时不能硬性要求匀速。
                flow_cost = min(math.dist(q, flow[i]) / max(5, self.radii[i]), 4) if good[i] else 0.0
                inertia = min(math.dist(q, prediction[i]) / max(10.0, radius), 3.0)
                choices[j] = (
                    (1.55 if not d["soft"] else 0.55) * abs(math.log(ratio))
                    + 0.14 * flow_cost
                    + 0.3 * inertia
                )
            costs.append(dict(sorted(choices.items(), key=lambda kv: kv[1])[: (24 if reidentify else 6)]))
        self.last_diag["candidates"] = [len(c) for c in costs]
        return found, pixels, observed, costs, flow, good

    def _shape(self, obs, i, j, k, a, b):
        """两实测点确定平面旋转和平移；不允许把刚体任意缩放。"""
        u, v = self.reference[j] - self.reference[i]
        dx, dy = obs[b] - obs[a]
        norm = math.hypot(dx, dy) * self.sides[i, j]
        c = (u * dx + v * dy) / norm
        s = (u * dy - v * dx) / norm
        x, y = self.reference[k] - (self.reference[i] + self.reference[j]) * 0.5
        third = (obs[a] + obs[b]) * 0.5 + [c * x - s * y, s * x + c * y]
        return to_world(third, self.inv)[0]

    def _body_cost(self, frame, center, *, continuous=False):
        core, radius = body_signature(
            frame, center, self.reach, self.inv, measure_radius=self.radius is not None,
            continuous_radius=self.radius if continuous else None,
        )
        # 归一化色度降低均匀亮度变化的影响；黑白盘额外比较亮度。
        delta = math.dist(core / max(30, float(sum(core))), self._chroma)
        bright = abs(float(core.mean() - self._brightness)) / 255.0
        if delta > 0.42 or bright > 0.45:
            return math.inf
        cost = 3.5 * delta + 2 * bright
        if radius and self.radius:
            err = abs(math.log(radius / self.radius))
            if err > RADIUS_LOG_LIMIT:
                return math.inf
            cost += 5 * err
        elif self.radius and not radius:
            cost += 0.65
        return cost

    def _consistent_step(self, pixel, world):
        # 非等比例平面标定下旋转会改变单条世界边长。仅允许三点均唯一、
        # 小步连续运动且图像三边和初始周长仍相符的情况，绝不用于丢盘重识别。
        if self.lost or self.previous_raw is None or not self.trusted.all():
            return False
        before = to_world(self.pixel, self.h)
        prev = [math.dist(before[i], before[j]) for i,j in self.sides]
        now = [math.dist(world[i], world[j]) for i,j in self.sides]
        if min(prev) <= 1e-9 or abs(sum(now) / sum(self.sides.values()) - 1) > 0.10:
            return False
        if any(abs(b / a - 1) > 0.065 for a,b in zip(prev, now)):
            return False
        if any(abs(math.dist(pixel[i], pixel[j]) / d - 1) > 0.10
               for (i,j),d in self.image_sides.items()):
            return False
        return True

    def _direct(self, frame, *, continuous=True):
        """低位移且三点均唯一时不必反复跑光流。任何弱证据退回完整搜索。"""
        if self.lost or not self.trusted.all():
            return None
        previous = self.pixel.tolist()
        arm = min(math.dist(previous[i], previous[j]) for i, j in self.sides)
        gate = min(15.0, 0.26 * arm)
        if gate < 1 or np.max(np.abs(self.velocity)) > gate:
            return None
        h, w = frame.shape[:2]
        pad = math.ceil(gate + max(self.radii) * 1.8 + 3)
        xs, ys = zip(*previous, strict=True)
        x, y = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
        x1, y1 = min(w, int(max(xs)) + pad + 2), min(h, int(max(ys)) + pad + 2)
        patch = frame[y:y1, x:x1]
        if not patch.size:
            return None
        found = self.detector.local_blobs(patch, self.multi_min_area, strict=True)
        if len(found) != 3 or (self.detector.similar and any(len(d["profiles"]) < 3 for d in found)):
            return None
        points = np.array([d["p"] for d in found], np.float32)
        points += [x, y]
        distances = np.linalg.norm(self.pixel[:, None, :] - points[None, :, :], axis=2)
        order = np.argmin(distances, axis=1)
        if len(set(order)) < 3 or any(
            i not in found[j]["profiles"] or distances[i, j] > gate for i, j in enumerate(order)
        ):
            return None
        pixel = points[order]
        areas = tuple(found[j]["area"] for j in order)
        # 仿射标定的面积比例恒定，比较前后面积时可消去同一个雅可比。
        ratios = (
            areas / self.areas
            if self._affine
            else areas * area_factor(pixel, self.h) / self.physical_areas
        )
        if np.any(ratios < 0.70) or np.any(ratios > 1.45):
            return None
        world = to_world(pixel, self.h)
        if not np.isfinite(world).all():
            return None
        errors = [abs(math.dist(world[i], world[j]) / side - 1) for (i, j), side in self.sides.items()]
        if not max(errors) <= 0.055:
            if not continuous or self._affine or not self._consistent_step(pixel, world):
                return None
            self.last_diag["verified_local_triangle"] = True
        # 仅连续、短位移且三点唯一的局部直配允许复核窄盘边。换位、找回仍用原判据。
        body = self._body_cost(frame, world.mean(0), continuous=continuous)
        if not math.isfinite(body):
            return None
        score = 9.0 - body - 2.5 * sum(errors) - 0.52 * sum(abs(math.log(r)) for r in ratios)
        score -= 0.1 * sum(distances[i, j] for i, j in enumerate(order)) / gate
        self.last_diag.update(
            route="direct",
            core=any(d.get("core", False) for d in found),
            models=1,
            detections=3,
            color_search_boxes=[tuple(map(int, (x, y, x1, y1)))],
            color_search_pixels=int(patch.shape[0] * patch.shape[1]),
        )
        return Model(float(score), pixel, world, (True, True, True), areas, False)

    @property
    def recheck_due(self):
        # 间歇性检查各已选盘的邻域，不在离场期间反复检查所有同伴。
        return self.lost in (1, 2, 5) or (self.lost > 5 and self.lost % 12 == 0)

    def propose(self, frame, discontinuous=False, *, peer_boxes=(), recovery_box=None):
        """只读上一帧状态；在所有盘完成分配前不改三点位置。"""
        self.last_diag = {}
        reidentify = bool(peer_boxes)
        if not reidentify:
            model = self._direct(frame, continuous=not discontinuous)
            if model is not None:
                return [model]
        self.last_diag["route"] = (
            "reidentify" if reidentify else "recheck" if discontinuous else "flow_geometry"
        )
        if recovery_box is not None:
            self.last_diag["route"] = "recovery_probe"
        data = self._evidence(frame, discontinuous, peer_boxes, recovery_box)
        if data is None:
            return []
        found, pix, obs, costs, flow, good = data
        if (not discontinuous and not self.lost and not reidentify and self.trusted.all()
                and all(costs) and not self._affine):
            # 参考三角形在非等比例标定下随旋转出现系统差异。要求附近有三颗
            # 唯一匹配的实测斑点，逐帧与初始图形双重校验，仍交给跨盘互斥分配。
            ids = []
            for i, choices in enumerate(costs):
                matches = [v for v in choices if good[i] and math.dist(pix[v], flow[i]) < max(3, self.radii[i])]
                if len(matches) != 1:
                    break
                ids.append(matches[0])
            if len(set(ids)) == 3:
                pixel = pix[ids]
                world = obs[ids]
                gate = .42 * min(self.image_sides.values())
                if (all(math.dist(pixel[i], self.pixel[i]) < gate
                        and 0.30 < found[v]["area"] / self.areas[i] < 3 for i,v in enumerate(ids))
                        and self._consistent_step(pixel, world)):
                    body = self._body_cost(frame, world.mean(0))
                    score = 9.0 - body - sum(costs[i][v] for i,v in enumerate(ids)) / 3
                    if score > 1:
                        self.last_diag.update(verified_local_triangle=True, models=1)
                        areas = tuple(found[v]["area"] for v in ids)
                        return [Model(float(score), pixel, world, (True,)*3, areas, any(found[v]["soft"] for v in ids))]
        models = {}
        body_costs = {}
        min_turn = {}
        unique = all(len(c) == 1 for c in costs) and len({next(iter(c)) for c in costs}) == 3
        anchors = (
            range(3)
            if self.lost or discontinuous or sum(self.trusted) < 2
            else np.flatnonzero(self.trusted)
        )
        for i, j in combinations(anchors, 2):
            if unique and models and all(next(iter(models.values())).observed):
                break
            k = 3 - i - j
            for a in costs[i]:
                for b in costs[j]:
                    if a == b:
                        continue
                    side = self.sides[i, j]
                    delta = abs(math.dist(obs[a], obs[b]) / side - 1)
                    if not delta <= 0.10:
                        continue
                    third = self._shape(obs, i, j, k, a, b)
                    if not np.isfinite(third).all():
                        continue
                    gate = max(4.0, min(18.0, math.dist(pix[a], pix[b]) * 0.11))
                    matches = []
                    for d in costs[k]:
                        if d in (a, b):
                            continue
                        residual = math.dist(pix[d], third)
                        if residual > gate:
                            continue
                        errors = [
                            abs(math.dist(obs[d], obs[q]) / self.sides[min(k, p), max(k, p)] - 1)
                            for p, q in ((i, a), (j, b))
                        ]
                        if max(errors) <= 0.10:
                            matches.append((d, delta + sum(errors), residual / gate))
                    # 丢盘后只能用完整三点重新确认，不能把两个散点当作原盘。
                    if not matches and not (self.lost or discontinuous or reidentify):
                        matches = [(None, delta, 0.0)]
                    for d, shape, err in matches:
                        ids = [None] * 3
                        ids[i], ids[j], ids[k] = a, b, d
                        key = tuple(ids)
                        if key in models:
                            continue
                        actual = tuple(v is not None for v in ids)
                        pixel = np.array([pix[v] if v is not None else third for v in ids], np.float32)
                        world = obs[ids] if d is not None else to_world(pixel, self.h)
                        if not np.isfinite(world).all():
                            continue
                        group = tuple(sorted(v for v in ids if v is not None))
                        if group not in body_costs:
                            body_costs[group] = self._body_cost(frame, world.mean(0))
                        body = body_costs[group]
                        if not math.isfinite(body):
                            continue
                        score = 9.0 if d is not None else 5.5
                        score -= body + 2.5 * shape + 0.25 * err
                        # 分离旋转和平移；对称三角形不能因碰撞时反向而换掉点号。
                        old = self.pixel[1] - self.pixel[0]
                        new = pixel[1] - pixel[0]
                        turn = abs(math.atan2(float(old[0] * new[1] - old[1] * new[0]), float(old @ new)))
                        if reidentify:
                            min_turn[group] = min(turn, min_turn.get(group, math.inf))
                        if self.lost:
                            # 别让刚找回的弱证据覆盖相邻盘的连续读数。
                            score -= 0.55
                        score -= 0.65 * turn
                        score -= sum(costs[r][v] for r, v in enumerate(ids) if v is not None) / sum(
                            actual
                        )
                        if score <= 0:
                            continue
                        areas = tuple(found[v]["area"] if v is not None else 0 for v in ids)
                        soft = any(found[v]["soft"] for v in group)
                        models[key] = Model(score, pixel, world, actual, areas, soft)
        if reidentify:
            # 转动连续性只用于同一组三点内部的点号排列，不能把另一个
            # 转角更小、但外观不同的圆盘认成原盘。换位复核必须有三个实测点。
            for key, model in models.items():
                model.score += 0.65 * min_turn[tuple(sorted(key))]
        self.last_diag["models"] = len(models)
        return sorted(models.values(), key=lambda m: -m.score)[:12]

    def commit(self, frame, model, required, discontinuous=False):
        supported = np.asarray(model.observed, bool)
        # 时间缺口只切断速度；连续收到的真实、合格观测仍可累计复核。
        if self.lost:
            self.trusted[:] = False
            self.counts[:] = 0
        self.trusted &= supported
        self.counts = np.where(supported & ~self.trusted, self.counts + 1, 0)
        self.trusted |= self.counts >= required
        self.counts[self.trusted] = 0
        self.velocity = (
            np.zeros_like(self.velocity) if discontinuous or self.lost else model.pixel - self.pixel
        )
        self.pixel = model.pixel
        self.previous_raw = frame
        self.lost = 0
        self.last_diag.update(score=float(model.score), soft=model.soft)
        if not supported.all():
            return "predicted"
        return "tracked" if self.trusted.all() else "checking"

    def miss(self, reason):
        self.lost += 1
        self.last_diag["reason"] = reason
        self.previous_raw = None

    def update(self, frame, required):
        """保留上游的单盘调用方式，不构造多盘分配问题。"""
        _, result = match_single(self, frame)
        if result is None:
            self.miss("lost")
            raise ValueError("没有唯一、可信的圆盘位姿。")
        self.commit(frame, result, required)
        return self.pixel, result.world, self.trusted.copy()


class ObservationPool:
    """不同盘的颜色掩膜可能给同一个斑点略微不同的质心，统一分配观测编号。"""

    def __init__(self):
        self.spots = []

    def add(self, point, radius):
        for index, (p, r) in enumerate(self.spots):
            if math.dist(point, p) <= max(2.0, 0.72 * max(r, radius)):
                return 1 << index
        self.spots.append((point, radius))
        return 1 << (len(self.spots) - 1)


def _choose(indices, options, tolerance):
    """冲突子图内只枚举不重复用点的组合，包括某盘本帧没有观测的情况。"""
    order = sorted(indices, key=lambda i: len(options[i]))
    bound = [0.0] * (len(order) + 1)
    for j in reversed(range(len(order))):
        bound[j] = bound[j + 1] + options[order[j]][0].score
    best = -1.0
    near = []
    path = []
    visits = 0

    def visit(j, used, score):
        nonlocal visits, best, near
        if score + bound[j] < best - tolerance:
            return
        visits += 1
        if visits > 12000:
            return
        if j == len(order):
            if score > best:
                best = score
                near = [pair for pair in near if pair[0] >= best - tolerance]
            near.append((score, tuple(path)))
            return
        for model in options[order[j]]:
            if not (model.mask & used):
                path.append(model)
                visit(j + 1, used | model.mask, score + model.score)
                path.pop()
        path.append(None)
        visit(j + 1, used, score)
        path.pop()

    visit(0, 0, 0.0)
    if visits > 12000 or not near:
        # 复杂干扰场景不使用尚未搜索完的最优解。
        return {}
    choice = max(near, key=lambda pair: pair[0])[1]
    result = {}
    for j, i in enumerate(order):
        current = choice[j]
        if current is None:
            continue
        for _, alternative in near:
            other = alternative[j]
            if other is current:
                continue
            if (
                other is None
                or other.observed != current.observed
                or np.max(np.linalg.norm(other.pixel - current.pixel, axis=1)) > 2.0
            ):
                break
        else:
            result[i] = current
    return result


def match_frame(trackers, frame, *, discontinuous=False, relocate=False, high_speed=False):
    """单盘优先返回；多盘才需要联合消歧，找回范围限于已选盘的邻域。"""
    if discontinuous:
        for tr in trackers:
            tr.velocity.fill(0)
    if len(trackers) == 1:
        options, chosen = match_single(
            trackers[0], frame, restart=relocate, high_speed=high_speed and not discontinuous
        )
        return [options], [chosen]

    check_all = relocate or (all(tr.lost for tr in trackers) and any(tr.recheck_due for tr in trackers))
    neighborhoods = (
        [tr.neighborhood(frame.shape) for tr in trackers]
        if relocate or any(tr.lost for tr in trackers)
        else ()
    )
    options = []
    for i, tr in enumerate(trackers):
        start = time.perf_counter()
        boxes = neighborhoods if check_all or tr.recheck_due else ()
        # 前两次缺测、定期换位复核和长时钟缺口仍直接核对所有已选盘。
        # 其余高速实时帧只收窄失踪盘的搜索范围，不抽帧、不降正常盘的采样率。
        probe = neighborhoods[i] if high_speed and tr.lost and not boxes else None
        choices = tr.propose(frame, discontinuous, peer_boxes=boxes, recovery_box=probe)
        if tr.lost and choices and not boxes:
            # 局部重新出现时，还要排除已知同伴发生了换位。
            local = tr.last_diag
            choices = tr.propose(frame, discontinuous, peer_boxes=neighborhoods)
            tr.last_diag["color_search_pixels"] += local["color_search_pixels"]
            tr.last_diag["color_search_boxes"] = (
                local["color_search_boxes"] + tr.last_diag["color_search_boxes"]
            )
        if tr.excluded and (tr.lost or discontinuous or relocate):
            choices = tr.check_identity(frame, choices, relocate)
        tr.last_diag["match_ms"] = round((time.perf_counter() - start) * 1000, 3)
        options.append(choices)
    return options, assign(options)


def assign(options, tolerance=0.105):
    """同一实测标记不能被两盘共用。远离的盘分开求解，歧义只影响相关物体。"""
    spots = ObservationPool()
    centers = ObservationPool()
    masks = []
    for choices in options:
        mask = 0
        for model in choices:
            model.mask = 0
            for point, area in zip(model.pixel, model.areas, strict=True):
                if area:
                    model.mask |= spots.add(point, math.sqrt(area / math.pi))
            mask |= model.mask
        masks.append(mask)
    # 两种掩膜都可能在同一盘内找到不同色块；盘中心也必须互斥。
    shift = len(spots.spots)
    for i, choices in enumerate(options):
        for model in choices:
            center = model.pixel.mean(0)
            reach = math.dist(center, model.pixel[0])
            model.mask |= centers.add(center, reach * 0.55) << shift
            masks[i] |= model.mask

    remaining = {i for i, m in enumerate(masks) if m}
    selected = [None] * len(options)
    while remaining:
        seed = remaining.pop()
        group = [seed]
        for i in group:
            neighbors = {j for j in remaining if masks[i] & masks[j]}
            group.extend(sorted(neighbors))
            remaining -= neighbors
        # 已做过点与中心的互斥检查。无冲突且只有一个明确胜过空解的选项，
        # 无需每帧为离散的各盘反复构造递归搜索树。
        if len(group) == 1 and len(options[group[0]]) == 1 and options[group[0]][0].score > tolerance:
            selected[group[0]] = options[group[0]][0]
        else:
            for i, model in _choose(group, options, tolerance).items():
                selected[i] = model
    return selected
