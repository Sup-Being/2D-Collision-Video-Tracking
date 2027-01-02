"""圆形选区、标准与增强检测与独立于 UI 的圆盘特征提取。"""

import math
from itertools import combinations

import cv2
import numpy as np


def to_world(points, h):
    p = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, h).reshape(-1, 2)


def color_masks(hsv):
    # 重叠色相窗口，红色跨 0/179。仅允许彩色前景进入第一轮。
    for h in range(0, 180, 20):
        mask = cv2.inRange(hsv, (max(0, h - 13), 50, 38), (h + 13, 255, 255))
        if h == 0:
            mask |= cv2.inRange(hsv, (167, 50, 38), (179, 255, 255))
        yield mask


def find_markers(frame, outline, *, enhanced=False):
    """只在圈选区域内比较颜色边界，返回原图中心、半径及遮罩。"""
    poly = np.asarray(outline, np.int32).reshape(-1, 2)
    hh, ww = frame.shape[:2]
    if len(poly) < 3 or abs(cv2.contourArea(poly)) < 150:
        raise ValueError("圆太小，请从盘中心向外拖到三个标记之外。")
    x0, y0, w, h = cv2.boundingRect(poly)
    x1, y1 = min(ww, x0 + w), min(hh, y0 + h)
    x0, y0 = max(0, x0), max(0, y0)
    w, h = x1 - x0, y1 - y0
    if min(w, h) < 10:
        raise ValueError("圈内图像太小，请重新选择。")
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly - (np.array([x0, y0], np.int32))], 255)
    patch = cv2.bitwise_and(frame[y0 : y0 + h, x0 : x0 + w], frame[y0 : y0 + h, x0 : x0 + w], mask=mask)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    size = 3 if enhanced else 5
    inner = cv2.erode(mask, np.ones((size, size), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(inner) < 80:
        raise ValueError("圈选区域没有足够的内部像素，请重圈。")
    if enhanced:
        # 仅彩色定位或三点复核失败后才运行。归一化滤波不引入圈外亮度。
        weight = (mask > 0).astype(np.float32)
        norm = np.maximum(cv2.GaussianBlur(weight, (5, 5), 1), 1e-6)
        kernel = max(9, min(81, int(min(w, h) * 0.23) | 1))
        win = (kernel, kernel)
        region_weight = np.maximum(cv2.blur(weight, win), 1e-6)
        binaries = []
        for channel in (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), hsv[:, :, 2]):
            plane = np.rint(cv2.GaussianBlur(channel * weight, (5, 5), 1) / norm).clip(0,255).astype(np.uint8)
            level, _ = cv2.threshold(plane[inner > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            delta = plane - cv2.blur(plane.astype(np.float32) * weight, win) / region_weight
            binaries.extend([cv2.Canny(plane, 24, 60, L2gradient=True),
                             cv2.compare(plane, level, cv2.CMP_GT), cv2.compare(plane, level, cv2.CMP_LE),
                             np.uint8(delta > 12) * 255, np.uint8(delta < -12) * 255])
    else:
        binaries = color_masks(hsv)
    items = []
    total = cv2.countNonZero(mask)
    for binary in binaries:
        contours = cv2.findContours(binary & inner, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for shape in contours:
            area = cv2.contourArea(shape)
            if not 15 <= area <= total * 0.14:
                continue
            per = cv2.arcLength(shape, True)
            circ = 4 * math.pi * area / (per * per)
            if circ < 0.55:
                continue
            x, y, bw, bh = cv2.boundingRect(shape)
            if max(bw, bh) > 1.9 * min(bw, bh):
                continue
            m = cv2.moments(shape)
            cx, cy = m["m10"] / area, m["m01"] / area
            r = math.sqrt(area / math.pi)
            margin = max(2, 0.72 * r) if enhanced else r + 1
            if cv2.pointPolygonTest(poly, (cx + x0, cy + y0), True) < margin:
                continue
            k = math.ceil(1.65 * r)
            sy, sx = np.s_[
                max(0, int(cy) - k) : min(h, int(cy) + k + 1),
                max(0, int(cx) - k) : min(w, int(cx) + k + 1),
            ]
            yy, xx = np.ogrid[sy, sx]
            d = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
            ring = (d > 1.45) & (d < 2.65) & (mask[sy, sx] > 0)
            if ring.sum() < 10:
                continue
            if not enhanced and not binary[round(cy), round(cx)]:
                continue  # 排除彩色盘面中的灰色孔洞
            samples = patch[sy, sx]
            color = np.median(samples[d < 0.38], axis=0)
            contrast = np.linalg.norm(color - np.median(samples[ring], axis=0))
            if contrast < (15 if enhanced else 20):
                continue
            score = circ + 0.6 * min(contrast / 90, 1)
            items.append((score, np.array([cx + x0, cy + y0]), r, color))
    distinct = []
    for item in sorted(items, key=lambda d: -d[0]):
        if all(math.dist(item[1], p[1]) > max(item[2], p[2]) for p in distinct):
            distinct.append(item)
        if len(distinct) == 24:
            break
    choices = []
    for group in combinations(distinct, 3):
        pts = np.array([a[1] for a in group], np.float32)
        radii = [a[2] for a in group]
        sides = [math.dist(a[1], b[1]) for a, b in combinations(group, 2)]
        if min(sides) < 2.2 * max(radii) or max(radii) > min(radii) * 1.85:
            continue
        ratio = min(sides) / max(sides)
        if cv2.contourArea(pts) < 0.09 * max(sides) ** 2:
            continue
        spread = max(math.dist(a[3], b[3]) for a, b in combinations(group, 2))
        score = (
            sum(a[0] for a in group) / 3
            + 0.55 * ratio
            + 0.45 * min(radii) / max(radii)
            - 0.25 * min(1, spread / 80)
        )
        choices.append((score, group))
    choices.sort(key=lambda a: -a[0])
    if not choices:
        raise ValueError("未找到三个清晰且独立的圆形标记。请重新圈选，边缘留出少量空白。")
    if len(choices) > 1 and choices[0][0] - choices[1][0] < 0.09:
        raise ValueError("圈内有多组三点难以区分，请排除干扰后重圈。")
    group = choices[0][1]
    center = np.mean([a[1] for a in group], axis=0)
    ordered = sorted(group, key=lambda a: math.atan2(*(a[1] - center)[::-1]))
    i = min(range(3), key=lambda j: ordered[j][1][1])
    ordered = ordered[i:] + ordered[:i]
    return [a[1].tolist() for a in ordered], [max(3, round(a[2])) for a in ordered], (x0, y0, mask)


def area_factor(pixel, homography):
    """平面单应变换在各像素处的面积雅可比：将像素面积换成平面面积。"""
    denom = pixel @ homography[2, :2] + homography[2, 2]
    return abs(np.linalg.det(homography)) / np.maximum(1e-12, np.abs(denom) ** 3)


# 沿圆盘中心向外取样，不把用户画的圈当成盘的物理半径。
_ANGLES = np.arange(24) * (math.tau / 24)
_RADII = np.arange(0.2, 3.05, 0.05)
_RAYS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))[None, :, :] * _RADII[:, None, None]
RADIUS_LOG_LIMIT = 0.27
_MAX_RADIUS_RATIO = math.exp(RADIUS_LOG_LIMIT)
_EDGE_CONTRAST = 42.0


def _thin_rim(contrast, changed, start, expected):
    """三点连续但远处桌纹被判为盘边时，只复核已有的径向剖面，不重采样。"""
    # 仅接受初始半径附近（两个径向采样间隔以内）唯一的窄边。
    near = (np.abs(_RADII[:-2] - expected) <= 0.10) & (_RADII[:-2] >= 0.94)
    peaks = np.flatnonzero(near & changed[:-2] & changed[1:-1] & ~changed[2:])
    if len(peaks) != 1:
        return None
    i = int(peaks[0])
    if i + 3 >= start:
        return None
    # 两圈仍须各有至少 15 个方向超过原阈值，三圈平均也须通过；
    # 边沿内侧和外侧都要回到半幅以下，排除缓变阴影和真正的大盘。
    band = contrast[i : i + 3]
    half = max(25.0, float(band.max()) * 0.5)
    if (
        band.mean() <= _EDGE_CONTRAST
        or contrast[i - 1] >= half
        or contrast[i + 3 : min(i + 6, start)].min() >= half
    ):
        return None
    return i


def body_signature(frame, center, reach, inv, *, measure_radius=True, continuous_radius=None):
    """沿平面上的 24 条射线测量，利用边缘的半幅位置减小虚焦造成的半径偏差。"""
    # 初始帧没有可靠外缘时，后续只比较盘芯，不做无从比较的半径扫描。
    rays = _RAYS if measure_radius else _RAYS[:7]
    pix = to_world(center + rays * reach, inv).reshape(len(rays), -1, 2)
    samples = cv2.remap(frame, pix, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(
        np.float32
    )
    # 每个内圈固定有 24 个方向，灰度来自有限的 8 位图像。直接选中间两个数，
    # 与逐通道 median 完全相同，省去每盘每帧的通用归约和 NaN 检查。
    inside = samples[:7].reshape(-1, 3)
    k = len(inside) // 2
    levels = np.partition(inside, (k - 1, k), axis=0)
    core = (levels[k - 1] + levels[k]) * 0.5
    if not measure_radius:
        return core, None
    h, w = frame.shape[:2]
    x, y = pix.transpose(2, 0, 1)
    valid = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    diff = samples - core
    power = np.einsum("ijk,ijk->ij", diff, diff)
    power[~valid] = 0.0
    # 每圈取第 15 大的色差，要求至少 15 个方向一致；排除标记、线条和邻盘。
    rank = len(_ANGLES) - 15
    contrast = np.sqrt(np.partition(power, rank, axis=1)[:, rank])
    changed = contrast > _EDGE_CONTRAST
    edges = np.flatnonzero(changed[:-2] & changed[1:-1] & changed[2:] & (_RADII[:-2] >= 0.94))
    if not len(edges):
        return core, None
    start = edges[0]
    edge = contrast[start : start + 11]
    if continuous_radius and _RADII[start - 1] * reach > continuous_radius * _MAX_RADIUS_RATIO:
        # 即使半幅插值取最靠内一格，当前外缘也必然被拒绝。不能直接填入历史半径。
        rim = _thin_rim(contrast, changed, start, continuous_radius / reach)
        if rim is not None:
            start = rim
            edge = contrast[start : start + 3]
    threshold = max(25.0, float(edge.max()) * 0.5)
    k = start + int(np.argmax(edge >= threshold))
    radius = _RADII[k]
    if k and contrast[k - 1] < threshold:
        fraction = (threshold - contrast[k - 1]) / (contrast[k] - contrast[k - 1])
        radius = _RADII[k - 1] + fraction * (_RADII[k] - _RADII[k - 1])
    return core, float(radius * reach)


def similar_markers(profiles):
    a = profiles[0]
    return all(
        p["chromatic"] == a["chromatic"]
        and (not p["chromatic"] or abs((p["h"] - a["h"] + 90) % 180 - 90) < 10)
        and abs(a["v_low"] - p["v_low"]) < 24
        for p in profiles[1:]
    )


def contrast_model(frame, pixel, radii):
    """学习点与周围盘面的色差方向，不对整幅图像做去卷积。"""
    models = []
    for p, r in zip(pixel, radii, strict=True):
        x, y = np.rint(p).astype(int)
        k = math.ceil(1.50 * r)
        if x < k or y < k or x + k >= frame.shape[1] or y + k >= frame.shape[0]:
            return None
        patch = frame[y - k : y + k + 1, x - k : x + k + 1].astype(np.float32)
        yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
        rr = (xx**2 + yy**2) / (r * r)
        a = np.median(patch[rr <= 0.20], 0)
        bg = np.median(patch[(rr >= 1.30) & (rr <= 2.20)], 0)
        delta = a - bg
        vec = np.cross(bg, np.ones(3, dtype=np.float32))
        if np.linalg.norm(vec) < 25:
            vec = delta - delta.mean()
        if abs(vec @ delta) < np.linalg.norm(vec) * 20 or np.linalg.norm(vec) < 10:
            vec = delta
        if np.linalg.norm(vec) < 1:
            return None
        vec = vec / np.linalg.norm(vec) * np.sign(vec @ delta)
        if delta @ vec < 24:
            return None
        models.append((vec, bg, delta @ vec))
    v, bg, peak = (np.mean([m[i] for m in models], axis=0) for i in range(3))
    if np.linalg.norm(v) < 0.8:
        return None
    return v, bg, peak


class MarkerDetector:
    def __init__(self, frame, pixel, radii, roi, *, enhanced=False):
        self.radii = np.asarray(radii, float)
        x, y, mask = roi
        h, w = mask.shape
        crop = frame[y : y + h, x : x + w]
        hsv = cv2.cvtColor(cv2.bitwise_and(crop, crop, mask=mask), cv2.COLOR_BGR2HSV)
        self.profiles = [self.sample_color(hsv, p) for p in pixel - [x, y]]
        if enhanced:
            self._refine_gray(hsv, mask, pixel - [x, y])
        self._prepare_ranges()
        self.area_limit = max(1000.0, math.pi * float(max(self.radii)) ** 2 * 4.0)
        ds = self.colored(hsv, mask)
        picked = []
        for i, p in enumerate(pixel - [x, y]):
            options = sorted(
                (math.dist(d["p"], p), j)
                for j, d in enumerate(ds)
                if i in d["profiles"] and math.dist(d["p"], p) <= max(12, self.radii[i] * 1.6)
            )
            if not options:
                raise ValueError(f"{i + 1} 号圆附近没有符合颜色、面积及边界条件的独立标记。")
            if len(options) > 1 and options[1][0] - options[0][0] < 3:
                raise ValueError(f"{i + 1} 号圆附近有多种可能，请排除反光或干扰后重圈。")
            picked.append(options[0][1])
        if len(set(picked)) != 3:
            raise ValueError("三个标记必须互相独立。")
        self.pixel = np.asarray([ds[j]["p"] for j in picked], np.float32) + np.array([x, y], np.float32)
        self.areas = np.array([ds[j]["area"] for j in picked], float)
        self.min_separation = max(3.0, 1.8 * float(np.mean(self.radii)))
        # 单盘匹配要求每个点面积至少为初始值的 1/4，提前筛掉不可能入选的小孔。
        self.local_min_area = max(6, math.ceil(float(min(self.areas)) * 0.25))
        # 轮廓半径可能仅覆盖最亮的核心；用取色连通域估计完整标记的边界，
        # 避免把标记自身采进盘面底色。
        effective_radii = np.maximum(self.radii, np.sqrt(self.areas / math.pi))
        self.contrast = contrast_model(frame, self.pixel, effective_radii) if self.similar else None
        if self.contrast is not None:
            v, bg, peak = self.contrast
            self.projection = np.array([[*(v / peak), -(bg @ v) / peak]], np.float32)
        if any(
            math.dist(q, p) > max(2, 0.55 * r)
            for q, p, r in zip(self.pixel, pixel, self.radii, strict=True)
        ):
            raise ValueError("颜色中心与边界不符，请避开反光并重圈。")

    def _prepare_ranges(self):
        self.ranges = [self.hsv_ranges(p) for p in self.profiles]
        self.similar = similar_markers(self.profiles)
        self.dark_limit = self.dark_union = self.core_limit = None
        if not self.similar or not all(
            len(r) == 1 and r[0][0] == (0, 0, 0) and r[0][1][:2] == (179, 255) for r in self.ranges
        ):
            return
        # V=max(B,G,R)。黑点的三个窗口即使有一两级差异，掩膜并集仍只取决于上界的最大值。
        limits = [r[0][1][2] for r in self.ranges]
        self.dark_levels = tuple(limits)
        self.dark_union = (max(limits),) * 3
        if min(limits) == max(limits):
            self.dark_limit = self.dark_union
        # 阴影可能把黑点和盘外的暗背景连成一片。只在缺点时尝试标记内部
        # 的较暗核心；阈值来自初选时的点芯和点边，而非相机或场地常数。
        peak = max(p["v"] for p in self.profiles)
        if min(limits) - peak >= 6:
            self.core_limit = (math.floor((min(limits) + peak) / 2),) * 3

    def _refine_gray(self, hsv, mask, points):
        # 增强模式才改用点芯与周围环带的中点亮度阈值。
        for p, r, profile in zip(points, self.radii, self.profiles, strict=True):
            if profile["chromatic"]:
                continue
            cx, cy = p
            size = math.ceil(2 * r)
            yl, xl = max(0, int(cy) - size), max(0, int(cx) - size)
            sy, sx = np.s_[yl : int(cy) + size + 1, xl : int(cx) + size + 1]
            region = hsv[sy, sx, 2]
            yy, xx = np.ogrid[yl : yl + region.shape[0], xl : xl + region.shape[1]]
            dist = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
            valid = mask[sy, sx] > 0
            ring = (dist > 1.55) & (dist < 3.3) & valid
            core = (dist < 0.32) & valid
            if ring.sum() < 10 or not core.any():
                continue
            fg = float(np.median(region[core]))
            bg = float(np.median(region[ring]))
            if abs(fg - bg) < 12:
                continue
            if fg < bg:
                profile["v_low"] = 0.0
            profile["v_low" if fg > bg else "v_high"] = (fg + bg) / 2

    @staticmethod
    def sample_color(hsv, point):
        x, y = np.rint(point).astype(int)
        if x < 2 or y < 2 or x >= hsv.shape[1] - 2 or y >= hsv.shape[0] - 2:
            raise ValueError("取色中心过于靠近边缘，请重新对准标记。")
        yy, xx = np.mgrid[-2:3, -2:3]
        values = hsv[y - 2 : y + 3, x - 2 : x + 3][xx * xx + yy * yy <= 4].astype(float)
        saturation = float(np.median(values[:, 1]))
        brightness = float(np.median(values[:, 2]))
        # 色相为环形量，红色跨越 0/179 时也能正确采样。
        angle = values[:, 0] * np.pi / 90
        hue = float((np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) * 90 / np.pi) % 180)
        delta = np.abs((values[:, 0] - hue + 90) % 180 - 90)
        tolerance = float(np.clip(np.percentile(delta, 90) + 6, 14, 20))
        return dict(
            h=hue,
            h_tolerance=tolerance,
            v=brightness,
            # 极暗点的 H/S 由几级噪声决定，黑点应依靠局部亮度分离。
            chromatic=saturation >= 50 and brightness >= 38,
            s_low=0 if brightness < 38 else max(0, saturation * 0.32),
            s_high=255 if brightness < 38 else min(255, saturation + 90),
            v_low=max(0, brightness * 0.35),
            v_high=min(255, brightness + 100),
        )

    @staticmethod
    def hsv_ranges(p):
        # 预先按原判定计算 180 个离散色相，跨红色边界时拆成两段。
        hue = np.arange(180, dtype=float)
        valid = np.abs((hue - p["h"] + 90) % 180 - 90) <= p["h_tolerance"]
        if not p["chromatic"]:
            valid[:] = True
        edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).tolist()
        return [
            (
                (lo, math.ceil(p["s_low"]), math.ceil(p["v_low"])),
                (hi - 1, math.floor(p["s_high"]), math.floor(p["v_high"])),
            )
            for lo, hi in zip(edges[::2], edges[1::2], strict=True)
        ]

    def direct(self, patch, *, min_area=6):
        # 纯黑点只约束 V=max(B,G,R)，先求并集。三个上界不完全相同时，
        # 只在面积合格的斑点内复核各自阈值，避免为整片空桌面转换 HSV。
        if self.dark_union is not None:
            union = cv2.inRange(patch, (0, 0, 0), self.dark_union)
            return self._components(
                union, min_area=min_area, dark_patch=patch if self.dark_limit is None else None
            )
        return self.colored(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), min_area=min_area)

    def colored(self, hsv, valid=None, *, min_area=6):
        # 相同阈值只构造一次掩膜，保留每个候选可兼容的点号。
        cache = {}
        masks = []
        for ranges in self.ranges:
            key = tuple(ranges)
            if key not in cache:
                mask = cv2.inRange(hsv, *ranges[0])
                for limits in ranges[1:]:
                    cv2.bitwise_or(mask, cv2.inRange(hsv, *limits), dst=mask)
                cache[key] = mask
            masks.append(cache[key])
        shared = len(cache) == 1
        mask = masks[0] if shared else masks[0].copy()
        if not shared:
            for m in masks[1:]:
                if m is not masks[0]:
                    mask |= m
        if valid is not None:
            mask &= valid
        return self._components(mask, None if shared else masks, min_area=min_area)

    def _components(self, mask, masks=None, *, min_area=6, core=False, dark_patch=None):
        # 先在完整搜索域里找所有非零像素，再裁掉纯黑空边，不改任何取色阈值。
        # 各点的原取色窗可能略有差别，即使是同色三点也不能只用一张掩膜替代。
        # 保留一圈空像素及偶数起点，以保留贴边剔除和分块顺序。
        left = top = 0
        if mask.size >= 4096:
            x, y, w, h = cv2.boundingRect(mask)
            if not w:
                return []
            left, top = max(0, x - 1) & ~1, max(0, y - 1) & ~1
            region = np.s_[top : y + h + 1, left : x + w + 1]
            mask = mask[region]
            if masks is not None:
                masks = [m[region] for m in masks]  # 同步平移各点的取色窗，仅创建视图
        _, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if left or top:
            centers[1:] += (left, top)
        result = []
        hh, ww = mask.shape
        # 暗场多孔板常含大量孤立像素，先批量排除，避免每帧逐孔执行 Python 循环。
        areas = stats[1:, cv2.CC_STAT_AREA]
        for j in np.flatnonzero((areas >= min_area) & (areas <= self.area_limit)) + 1:
            x, y, w, h, area = map(int, stats[j])
            if min(w, h) < 2 or area / (w * h) < 0.3 or max(w / h, h / w) > 3.5:
                continue
            if core and (area < 0.50 * w * h or max(w, h) > 1.8 * min(w, h)):
                continue
            if x == 0 or y == 0 or x + w >= ww or y + h >= hh:
                continue
            if dark_patch is not None:
                # 只统计该连通域，不把矩形内的孔或另一个斑点算进 60% 的面积门。
                roi = dark_patch[top + y : top + y + h, left + x : left + x + w]
                inside = (labels[y : y + h, x : x + w] == j).view(np.uint8)
                accepted = {self.dark_union[0]: True}
                for limit in self.dark_levels:
                    if limit not in accepted:
                        valid = cv2.inRange(roi, (0, 0, 0), (limit,) * 3)
                        accepted[limit] = cv2.countNonZero(cv2.bitwise_and(valid, inside)) >= 0.6 * area
                profiles = [k for k, limit in enumerate(self.dark_levels) if accepted[limit]]
            elif masks is None:
                profiles = [0, 1, 2]
            else:
                sub = labels[y : y + h, x : x + w] == j
                profiles = [
                    k
                    for k, m in enumerate(masks)
                    if cv2.countNonZero(cv2.bitwise_and(m[y : y + h, x : x + w], sub.view(np.uint8)))
                    >= 0.6 * area
                ]
            if profiles:
                result.append(
                    dict(p=centers[j].astype(np.float32), area=area, profiles=profiles, soft=False)
                )
        return result

    def soft_blobs(self, patch, *, min_area=6):
        # 固定线性投影，和 (patch - bg) @ v / peak 同义，不为整张局部图重复构造中间数组。
        response = cv2.transform(patch.astype(np.float32), self.projection)
        sm = cv2.GaussianBlur(response, (7, 7), 1.0)
        n, labels, stats, _ = cv2.connectedComponentsWithStats((sm > 0.13).astype(np.uint8))
        result = []
        areas = stats[1:, cv2.CC_STAT_AREA]
        for j in np.flatnonzero((areas >= max(8, min_area)) & (areas <= self.area_limit)) + 1:
            x, y, w, h, area = map(int, stats[j])
            if max(w / h, h / w) > 2.5:
                continue
            if x <= 0 or y <= 0 or x + w >= patch.shape[1] or y + h >= patch.shape[0]:
                continue
            sub = labels[y : y + h, x : x + w] == j
            weights = np.maximum(0.0, sm[y : y + h, x : x + w] - 0.13) * sub
            if weights.max() < 0.04:
                continue
            moments = cv2.moments(weights)
            p = np.array(
                [x + moments["m10"] / moments["m00"], y + moments["m01"] / moments["m00"]], np.float32
            )
            result.append(dict(p=p, area=area, profiles=[0, 1, 2], soft=True))
        return result

    def local_blobs(self, patch, min_area, *, strict=False):
        # 多盘近距直配仍要求逐点符合全部取色窗。完整匹配与原来一样允许同色点共用候选。
        if strict or self.dark_union is None:
            result = self.direct(patch, min_area=min_area)
        else:
            mask = cv2.inRange(patch, (0, 0, 0), self.dark_union)
            result = self._components(mask, min_area=min_area)
        if len(result) >= 3 or self.core_limit is None:
            return result
        # 不替换已经量到的点，不对同一块黑斑重复计票。这里仅提供候选；
        # 面积、预测位置和三角形边长仍由原来的匹配器逐一复核。
        core_mask = cv2.inRange(patch, (0, 0, 0), self.core_limit)
        for d in self._components(core_mask, min_area=min_area, core=True):
            if not any(math.dist(d["p"], q["p"]) < self.min_separation for q in result):
                d["core"] = True
                result.append(d)
        return result

    def search(self, frame, box, allow_soft=True, *, min_area=6):
        x, y, right, bottom = box
        patch = frame[y:bottom, x:right]
        if not patch.size:
            return []
        if allow_soft:
            original = self.local_blobs(patch, min_area)
        else:
            original = self.direct(patch, min_area=min_area)
        result = original
        if self.similar and not (len(original) >= 3 and all(len(d["profiles"]) == 3 for d in original)):
            # 仅对同盘确认为同色的三个点进行补充，异色方向点保持独立。
            for d in original:
                d["profiles"] = [0, 1, 2]
            if allow_soft and self.contrast is not None:
                soft = self.soft_blobs(patch, min_area=min_area)
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV) if soft else None
                # 强色差在边缘失焦时仍能给出亚像素中心；不能凭另一种颜色放行。
                result = []
                for d in soft:
                    pos = d["p"]
                    if not any(math.dist(q["p"], pos) < self.min_separation for q in original):
                        u, v = np.rint(pos).astype(int)
                        hue, sat, val = map(int, hsv[v, u])
                        model = self.profiles[0]
                        if model["chromatic"]:
                            # 模糊后饱和度和色调会偏向底盘，允许有限的变化。
                            if sat < 8 or abs((hue - model["h"] + 90) % 180 - 90) > 25:
                                continue
                        elif sat > 110 or abs(val - (model["v_low"] / 0.35)) > 165:
                            continue
                    result.append(d)
                result.extend(
                    d
                    for d in original
                    if not any(math.dist(d["p"], s["p"]) < self.min_separation for s in soft)
                )
        offset = np.array([x, y], np.float32)
        for d in result:
            d["p"] += offset
        return result
