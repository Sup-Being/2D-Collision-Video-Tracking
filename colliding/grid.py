"""从本次空桌原图拟合方形孔阵。只修正测量点，不改变寻点和反投影用的单应矩阵。"""

from dataclasses import dataclass

import cv2
import numpy as np


MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
SAMPLES = 6  # 后台正视图每个孔距的像素数，与相机分辨率无关
LIVE_SAMPLES = 12


class GridError(ValueError):
    """本次空桌测量不可靠，留在校正步骤等待重拍。"""


def fit_empty(frames, corners, h, unit, pitch_mm, preserve_pitch=False):
    """只读灰度快照。先检查桌内变化再平均，避免把经过的手或盘平均成伪孔阵。"""
    image = frames[0]
    if len(frames) > 1:
        height, width = image.shape
        scale = min(240 / max(height, width), 1.0)
        mask = np.zeros((round(height * scale), round(width * scale)), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(corners * scale).astype(np.int32), 1)
        total = np.zeros_like(image, dtype=np.float32)
        for i, gray in enumerate(frames):
            small = cv2.resize(gray, mask.shape[::-1], interpolation=cv2.INTER_AREA)
            if i == 0:
                first = small
            elif np.count_nonzero((cv2.absdiff(first, small) > 16) & (mask > 0)) > max(
                3, mask.sum() * 0.0003
            ):
                raise GridError("画面有变化，请移开手和圆盘，待相机和光照稳定后重拍")
            cv2.accumulate(gray, total)
        image = cv2.convertScaleAbs(total, alpha=1 / len(frames))
    grid = fit_grid(image, corners, h, unit, pitch_mm, preserve_pitch)
    grid.stats.update(frames=len(frames), image_size=list(image.shape[::-1]), model="square_phase_v1")
    return grid


def _project(points, h):
    p = np.asarray(points, np.float64)
    return cv2.perspectiveTransform(p.reshape(-1, 1, 2), h).reshape(p.shape)


def plane_corners(corners, h, grid=None):
    """分屏回放的坐标轴边界，必须与这一版导出数据使用相同的标定。"""
    world = _project(corners, h)
    return grid.project(world)[0] if grid is not None else world


def _basis(q, extent):
    # 归一化后按总次数排列，列序 1, y, x, y², xy, x², ... , x⁴。
    p = 2 * q / extent - 1
    x, y = p[..., 0], p[..., 1]
    return np.stack([x**i * y ** (n - i) for n in range(5) for i in range(n + 1)], axis=-1)


def _wrap(cycles):
    return cycles - np.rint(cycles)


def _plane(corners, h, pitch):
    """以第一条边为横向，建立以孔距为单位的正交坐标，兼容换轴、反向和非零原点。"""
    world = _project(corners, h)
    sides = np.linalg.norm(np.roll(world, -1, axis=0) - world, axis=1)
    pixels = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if not np.isfinite(sides).all() or min(sides) <= 0 or min(pixels * pitch / sides) < 4:
        raise GridError("每孔距不足 4 像素或标尺不符")
    u = (world[1] - world[0]) / sides[0]
    axes = np.array([u, [-u[1], u[0]]])
    if axes[1] @ (world[3] - world[0]) < 0:
        axes[1] *= -1
    q = world @ axes.T / pitch
    low = q.min(axis=0)
    extent = np.ptp(q, axis=0)
    # 限制内存，并保证去掉桌框后仍有足够的周期做空间交叉验证。
    if not (min(extent) >= 20 and max(extent) <= 320):
        raise GridError("孔距数量超出范围，请核对单位和孔距")
    to_grid = np.eye(3)
    to_grid[:2, :2] = axes / pitch
    to_grid[:2, 2] = -low
    return world, to_grid, extent


def _sample(frame, h, corners, extent):
    """一次性正视化、去背景，用两个正交载波解调局部小数相位。"""
    n = SAMPLES
    size = tuple(np.ceil(extent * n).astype(int) + 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    img = cv2.warpPerspective(gray, np.diag([n, n, 1]) @ h, size).astype(np.float32)
    mask = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners * n).astype(np.int32), 1)
    # 采样中心距桌框至少两个周期；外圈仍须通过双向信号和相位残差检查。
    kernel = np.ones((4 * n + 1, 4 * n + 1), np.uint8)
    sub = np.s_[:: 2 * n, :: 2 * n]
    roi = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)[sub].astype(bool)
    if roi.sum() < 100:
        raise GridError("可见孔阵范围太小")
    y, x = np.indices(roi.shape)
    sites = np.stack([x, y], axis=-1) * 2.0
    bg = cv2.GaussianBlur(img, (0, 0), 1.5 * n)
    # 静止的盘不会触发帧差。先滤掉单孔，检查比孔大的明暗轮廓；再检查
    # 连片消失的双向纹理（例如与桌面亮度相近的遮挡）。避开桌框阴影。
    inner = cv2.erode(
        mask, np.ones((10 * n + 1, 10 * n + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    smooth = cv2.GaussianBlur(img, (0, 0), 0.5 * n)
    edges = (np.abs(smooth - bg) > 0.10 * np.maximum(bg, 30)).astype(np.uint8) & inner
    areas = cv2.connectedComponentsWithStats(edges)[2][1:, cv2.CC_STAT_AREA]
    if np.any(areas >= n * n):
        raise GridError("桌内有明显轮廓，请移走圆盘、手和杂物，检查反光后重拍")
    # 半个周期的低通几乎滤掉基频，但保留了缓变的照明和桌边阴影。
    # 用这个局部背景去直流，避免明暗斜坡淹没两侧微弱的孔纹。
    contrast = (smooth - img) / np.maximum(bg, 16.0)

    def low(a):
        return cv2.GaussianBlur(a, (0, 0), 1.15 * n)[sub]

    threshold = np.maximum(0.001, 0.155 * np.sqrt(low(contrast**2)))
    valid = roi & (bg[sub] >= 16)
    phase = []
    for axis in (0, 1):
        t = np.arange(size[axis]) * (2 * np.pi / n)
        if axis:
            t = t[:, None]
        a = low(contrast * np.cos(t).astype(np.float32))
        b = low(contrast * np.sin(t).astype(np.float32))
        valid &= np.hypot(a, b) > threshold
        phase.append(np.arctan2(-b, a) / (2 * np.pi))
    gaps = cv2.distanceTransform((roi & ~valid).astype(np.uint8), cv2.DIST_L2, 5)
    if gaps.max() >= 3.5:
        raise GridError("成片孔阵不可见，请清空桌面，检查对焦、光照与孔距")
    return sites, np.stack(phase, axis=-1).astype(float), roi, valid


def _solve(a, b):
    coef, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != a.shape[1] or not np.isfinite(coef).all():
        raise GridError("孔阵覆盖不完整")
    return coef


def _fit(sites, extent, phase, roi, valid):
    # 每 2×2 个窗口留一个不参与拟合。先拟合相邻窗口的相位差，
    # 再以圆均值补常数项，避免从某个孔逐点展开时误差累积。
    hold = np.zeros_like(valid)
    hold[::2, ::2] = True
    train = valid & ~hold
    test = valid & hold
    if valid.sum() < roi.sum() * 0.55 or test.sum() < 20:
        raise GridError("孔阵信号不足或遮挡过多")
    f = _basis(sites, extent)
    pairs, diffs = [], []
    for axis in (0, 1):
        adjacent = train & np.roll(train, 1, axis=axis)
        adjacent = np.delete(adjacent, 0, axis=axis)
        pairs.append(np.diff(f, axis=axis)[adjacent, 1:])
        diffs.append(_wrap(np.diff(phase, axis=axis)[adjacent]))
    a, b = np.concatenate(pairs), np.concatenate(diffs)
    keep = np.ones(len(b), bool)
    for tol in (0.12, 0.08, 0.06):
        slope = _solve(a[keep], b[keep])
        keep = np.max(np.abs(b - a @ slope), axis=1) < tol
    r = phase[train] - f[train, 1:] @ slope
    offset = np.angle(np.mean(np.exp(2j * np.pi * r), axis=0)) / (2 * np.pi)
    coef = np.vstack([offset, slope])
    for tol in (0.25, 0.15, 0.10, 0.08):
        pred = f @ coef
        delta = _wrap(phase - pred)
        use = train & (np.linalg.norm(delta, axis=-1) < tol)
        coef = _solve(f[use], (pred + delta)[use])

    error = np.linalg.norm(_wrap(phase - f @ coef), axis=-1)
    p90 = float(np.percentile(error[test], 90))
    good = valid & (error < 0.08)
    if p90 > 0.08 or np.median(error[test]) > 0.035 or good.sum() < roi.sum() * 0.53:
        raise GridError("孔阵相位不一致")
    # 不能只凭中央一小块清晰的周期纹理外推整桌。
    left, top = (sites < extent / 2).transpose(2, 0, 1)
    for quadrant in (left & top, left & ~top, ~left & top, ~left & ~top):
        area = quadrant & roi
        if not area.any() or (area & good).sum() < area.sum() * 0.4:
            raise GridError("部分区域缺少可靠孔阵")
    hull = cv2.convexHull(sites[good].astype(np.float32))
    stats = dict(
        windows=int(roi.sum()), inliers=int(good.sum()), holdout=int(test.sum()), p90_cycles=p90
    )
    return coef, hull, stats


def _poly(c, x, y):
    # 与 _basis 相同的 15 项。对三点用嵌套乘加，避免每盘每帧创建各阶数组。
    return (
        c[0]
        + y * (c[1] + y * (c[3] + y * (c[6] + y * c[10])))
        + x
        * (
            c[2]
            + y * (c[4] + y * (c[7] + y * c[11]))
            + x * (c[5] + y * (c[8] + y * c[12]) + x * (c[9] + y * c[13] + x * c[14]))
        )
    )


@dataclass
class GridCorrection:
    to_grid: np.ndarray
    extent: np.ndarray
    coef: np.ndarray
    to_world: np.ndarray
    hull: np.ndarray
    stats: dict

    @classmethod
    def from_metadata(cls, geometry):
        """从本段保存的参数重建修正场，不读相机、不依赖窗口当前状态。"""
        if geometry.get("model") != "square_phase_v1":
            raise GridError("不支持的孔阵模型")

        def array(name, shape):
            value = np.asarray(geometry.get(name), dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise GridError(f"孔阵参数 {name} 缺失或无效")
            return value

        axes = array("to_grid", (3, 3))
        extent = array("extent", (2,))
        coef = array("coef", (15, 2))
        out = array("to_world", (3, 3))
        hull = np.asarray(geometry.get("hull"), dtype=np.float32)
        if (
            hull.ndim != 2
            or hull.shape[1] != 2
            or len(hull) < 3
            or not np.isfinite(hull).all()
            or cv2.contourArea(hull) <= 0
            or min(extent) <= 0
        ):
            raise GridError("孔阵支持区域无效")
        _validate(extent, coef, axes, out)
        keys = ("windows", "inliers", "holdout", "p90_cycles", "frames", "image_size", "model")
        stats = {k: geometry[k] for k in keys if k in geometry}
        return cls(axes, extent, coef, out, hull[:, None, :], stats)

    def __post_init__(self):
        self._axes = self.to_grid[:2].ravel().tolist()
        self._inverse = np.linalg.inv(self.to_grid[:2, :2]).ravel().tolist()
        self._size = self.extent.tolist()
        self._terms = self.coef.T.tolist()
        self._out = self.to_world.ravel().tolist()

    def project(self, world):
        """输入原四角读数。只对三个标记求值，反投影、光流和候选搜索仍用原坐标。"""
        a, b, c, d, e, f = self._axes
        w, h = self._size
        kx, ky = self._terms
        m, n, o, r, s, t, g, j, k = self._out
        result = np.empty((len(world), 2), np.float64)
        inside = True
        for i, (x0, y0) in enumerate(world):
            x, y = float(x0), float(y0)
            u, v = a * x + b * y + c, d * x + e * y + f
            inside = inside and cv2.pointPolygonTest(self.hull, (u, v), False) >= 0
            # 桌外沿用最近边界处的修正向量，避免无限延伸四次多项式。
            du = dv = 0.0
            if not (0 <= u <= w and 0 <= v <= h):
                p, q = min(w, max(0.0, u)), min(h, max(0.0, v))
                xx, xy, yx, yy = self._inverse
                du, dv = xx * (u - p) + xy * (v - q), yx * (u - p) + yy * (v - q)
                u, v = p, q
            x, y = 2 * u / w - 1, 2 * v / h - 1
            u, v = u + _poly(kx, x, y), v + _poly(ky, x, y)
            z = g * u + j * v + k
            result[i] = (m * u + n * v + o) / z + du, (r * u + s * v + t) / z + dv
        return result, "inside" if inside else "extrapolated"

    def metadata(self):
        return dict(
            self.stats,
            model="square_phase_v1",
            to_grid=self.to_grid.tolist(),
            extent=self.extent.tolist(),
            coef=self.coef.tolist(),
            to_world=self.to_world.tolist(),
            hull=self.hull[:, 0].tolist(),
        )


def _validate(extent, coef, to_grid, to_world):
    # 在整个矩形检查局部导数，拒绝折叠、错周期、极端缩放和危险的边缘外推。
    y, x = np.mgrid[0:1:25j, 0:1:25j]
    p = np.stack([x, y], axis=-1) * extent
    native = p + _basis(p, extent) @ coef
    corrected = _project(native, to_grid @ to_world)
    for field in (native, corrected):
        dy, dx = np.gradient(field, extent[1] / 24, extent[0] / 24, axis=(0, 1))
        jac = np.stack([dx, dy], axis=-1)
        if not np.isfinite(jac).all() or np.linalg.norm(jac - np.eye(2), axis=(2, 3)).max() > 0.25:
            raise GridError("局部角度或孔距异常")
        if abs(np.median(np.linalg.det(jac)) - 1) > 0.12:
            raise GridError("孔距与四角尺度不符")


def fit_grid(frame, corners, h, unit, pitch_mm, preserve_pitch=False):
    """后台只读快照。不得从这里操作 Tk、读取下一帧或修改追踪器。"""
    if unit not in MM_PER_UNIT or not np.isfinite(pitch_mm) or pitch_mm <= 0:
        raise GridError("需要实际长度单位和有效孔距")
    pitch = pitch_mm / MM_PER_UNIT[unit]
    world, to_grid, extent = _plane(np.asarray(corners, float), h, pitch)
    q = _project(world, to_grid)
    data = _sample(frame, to_grid @ h, q, extent)
    coef, hull, stats = _fit(data[0], extent, *data[1:])
    native = q + _basis(q, extent) @ coef
    if preserve_pitch:
        # 正交最小二乘：允许旋转、平移和用户的轴向约定，不允许额外缩放或剪切。
        u, _, vt = np.linalg.svd((native - native.mean(0)).T @ (world - world.mean(0)))
        out = np.eye(3)
        out[:2, :2] = pitch * (u @ vt).T
        out[:2, 2] = world.mean(0) - out[:2, :2] @ native.mean(0)
    else:
        out, _ = cv2.findHomography(native, world, 0)
        if out is None or not np.isfinite(out).all():
            raise GridError("孔阵与四角无法对齐")
    _validate(extent, coef, to_grid, out)
    return GridCorrection(to_grid, extent, coef, out, hull, stats)
