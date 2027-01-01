"""v3.4.0 单盘路径：局部光流、取样颜色、两点相似变换与第三点复核。

按原版 RigidTracker._update 拆分。只读上一帧的三点状态，不依赖候选扫描或多盘分配。
"""

import math
import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .markers import to_world


@dataclass(slots=True)
class Model:
    score: float
    pixel: np.ndarray
    world: np.ndarray
    observed: tuple
    areas: tuple
    soft: bool
    mask: int = 0


_PAIRS = ((0, 1), (0, 2), (1, 2))


def _regions(shape, searches):
    """和原版一样，只合并相交的搜索框。留 20 像素边缘，防止截断色块。"""
    h, w = shape[:2]
    boxes = []
    for seeds, radius in searches:
        pad = radius + 20
        for x, y in seeds:
            left, top = max(0, math.floor(x - pad)), max(0, math.floor(y - pad))
            right, bottom = min(w, math.ceil(x + pad + 1)), min(h, math.ceil(y + pad + 1))
            if left >= right or top >= bottom:
                continue
            j = 0
            while j < len(boxes):
                a, b, c, d = boxes[j]
                if c < left or right < a or d < top or bottom < b:
                    j += 1
                    continue
                left, top = min(left, a), min(top, b)
                right, bottom = max(right, c), max(bottom, d)
                boxes.pop(j)
                j = 0
            boxes.append((left, top, right, bottom))
    return boxes


def _local_samples(tr, frame, flow):
    searches = []
    for i, p in enumerate(tr.pixel):
        vx, vy = tr.velocity[i]
        radius = min(120.0, max(32.0, 3 * tr.radii[i], 2 * math.hypot(vx, vy) + 16))
        seeds = [tuple(map(float, p))]
        if vx or vy:
            seeds.append(tuple(map(float, p + tr.velocity[i])))
        # 前向光流只能在邻域内提供候选；通过往返检查的点才能给匹配打分。
        if 0 < math.dist(flow[i], p) <= 2 * radius:
            seeds.append(tuple(map(float, flow[i])))
        searches.append((seeds, float(radius)))
    boxes = _regions(frame.shape, searches)
    found = []
    for box in boxes:
        found.extend(tr.detector.search(frame, box, min_area=tr.detector.local_min_area))
    tr.last_diag.update(
        color_search_boxes=boxes,
        color_search_pixels=sum((r - x) * (b - y) for x, y, r, b in boxes),
        detections=len(found),
    )

    # 先按每个标记的取样色和面积筛选；局部几何复核仍能使用半径外的第三点。
    eligible = []
    candidates = []
    for i, (seeds, radius) in enumerate(searches):
        local, ranked = [], []
        for j, d in enumerate(found):
            if i not in d["profiles"]:
                continue
            ratio = d["area"] / tr.areas[i]
            if not 0.25 <= ratio <= 4:
                continue
            cost = 0.2 * abs(math.log(ratio))
            if 0.35 <= ratio <= 3:
                local.append((j, cost))
            dist = min(math.dist(d["p"], p) for p in seeds)
            if dist <= radius:
                ranked.append((dist / radius + cost, j))
        eligible.append(local)
        candidates.append([j for _, j in sorted(ranked)[:5]])
    tr.last_diag["candidates"] = list(map(len, candidates))
    return found, candidates, eligible


def _nearest(eligible, centers, predicted, gate):
    best, second, winner = math.inf, math.inf, None
    for j, area_cost in eligible:
        dist = abs(centers[j] - predicted)
        if dist > gate:
            continue
        score = dist / gate + area_cost
        if score < best:
            best, second, winner = score, best, j
        elif score < second:
            second = score
    return None if winner is None or second - best < 0.2 else winner


def _fit_three(before, after):
    # 在图像平面求最小二乘相似变换。复数乘法等价于二维旋转和等比缩放，
    # 与原版三点 SVD 一样不允许镜像；两点时直接使用向量之商。
    a, b = sum(before) / 3, sum(after) / 3
    norm = sum(abs(z - a) ** 2 for z in before)
    scale = sum((x - a).conjugate() * (y - b) for x, y in zip(before, after, strict=True)) / max(
        norm, 1e-9
    )
    return [b + scale * (z - a) for z in before]


def _models(tr, found, candidates, eligible, flow, good):
    old = [complex(x, y) for x, y in tr.pixel]
    velocity = [complex(x, y) for x, y in tr.velocity]
    centers = [complex(*d["p"]) for d in found]
    plane = to_world([d["p"] for d in found], tr.h)
    prev = to_world(tr.pixel, tr.h)
    sizes = {(i, j): max(1e-9, math.dist(prev[i], prev[j])) for i, j in _PAIRS}

    def valid_side(i, j, a, b):
        return 0.90 <= math.dist(plane[a], plane[b]) / sizes[i, j] <= 1.10

    # 丢盘后原来的三点都不可信，此时必须全部实测才允许开始复核。
    recovering = tr.lost or sum(tr.trusted) < 2
    anchors = range(3) if recovering else [i for i in range(3) if tr.trusted[i]]
    unique = (
        len(found) == 3 and all(len(c) == 1 for c in candidates) and len({c[0] for c in candidates}) == 3
    )
    seen = set()
    for i, j in combinations(anchors, 2):
        if abs(old[j] - old[i]) < 1e-6:
            continue
        for a in candidates[i]:
            for b in candidates[j]:
                if a == b or not valid_side(i, j, a, b):
                    continue
                scale = (centers[b] - centers[a]) / (old[j] - old[i])
                pose = [centers[a] + scale * (z - old[i]) for z in old]
                span = sorted(abs(pose[u] - pose[v]) for u, v in _PAIRS)[1]
                gate = max(4.0, min(18.0, 0.1 * span))
                ids = [_nearest(eligible[k], centers, pose[k], gate) for k in range(3)]
                if ids[i] != a or ids[j] != b or ids[3 - i - j] in (a, b):
                    continue
                if None not in ids and len(anchors) == 3:
                    if tuple(ids) in seen:
                        continue
                    observed = [centers[d] for d in ids]
                    fit = _fit_three(old, observed)
                    if all(valid_side(u, v, ids[u], ids[v]) for u, v in _PAIRS) and all(
                        abs(observed[k] - fit[k]) <= gate for k in range(3)
                    ):
                        pose = fit
                        seen.add(tuple(ids))
                    else:
                        # 只有第三点不合格，仍可保留两点模型。
                        ids[3 - i - j] = None
                if recovering and None in ids:
                    continue
                trusted = [k for k in anchors if ids[k] is not None]
                residual = sum(abs(centers[ids[k]] - pose[k]) for k in trusted) / (len(trusted) * gate)
                errors = [
                    min(2.0, math.dist(found[ids[k]]["p"], flow[k]) / gate) for k in trusted if good[k]
                ]
                flow_cost = sum(errors) / max(1, len(errors))
                continuity = sum(abs(pose[k] - old[k] - velocity[k]) for k in range(3)) / (
                    3 * max(1, span)
                )
                support = tuple(d is not None for d in ids)
                score = (
                    len(trusted) * 3
                    + sum(support) * 0.3
                    - residual * 0.4
                    - flow_cost * 0.15
                    - min(continuity, 3) * 0.05
                )
                if tr.lost:
                    # 原版整盘丢失会停机。本地续跟时没有光流，沿用丢失前的点号方向，
                    # 避免同色等边三角形的 ±120° 循环编号与原编号获得相同分数。
                    score -= 0.65 * abs(math.atan2(scale.imag, scale.real))
                # 有色块就用实测中心，不用平滑或刚性拟合结果替代读数。
                pixel = np.array(
                    [
                        found[d]["p"] if d is not None else (pose[k].real, pose[k].imag)
                        for k, d in enumerate(ids)
                    ],
                    np.float32,
                )
                world = to_world(pixel, tr.h)
                if not np.isfinite(world).all():
                    continue
                areas = tuple(found[d]["area"] if d is not None else 0 for d in ids)
                soft = any(found[d]["soft"] for d in ids if d is not None)
                yield Model(score, pixel, world, support, areas, soft), tuple(ids), pose, gate
                if unique and all(support) and len(anchors) == 3:
                    return


def _unique_local(tr, frame, start):
    """三点在原来的局部框中都只有一个近邻时，光流评分无法改变这组实测质心。"""
    if tr.lost or tr.previous_raw is None or not tr.trusted.all() or not tr.detector.similar:
        return None
    # 只在旧质心仍落在标记半径内时省略 LK。小标记不能仅靠三角形边长放宽门限。
    arm = min(math.dist(tr.pixel[i], tr.pixel[j]) for i, j in _PAIRS)
    gate = min(15.0, min(tr.radii), 0.22 * arm)
    if np.max(np.abs(tr.velocity)) > gate:
        return None
    found, candidates, eligible = _local_samples(tr, frame, tr.pixel)
    if len(found) != 3 or any(len(c) != 1 for c in candidates) or len({c[0] for c in candidates}) != 3:
        return None
    for i, (index,) in enumerate(candidates):
        d = found[index]
        if (
            d["soft"]
            or math.dist(d["p"], tr.pixel[i]) > gate
            or not 0.70 <= d["area"] / tr.areas[i] <= 1.45
        ):
            return None
    # 与常规路径共用点号、边长、第三点和刚性拟合复核。没有用预测位置替换读数。
    searched = time.perf_counter()
    fit = next(_models(tr, found, candidates, eligible, tr.pixel, (False,) * 3), None)
    if fit is None or not all(fit[0].observed):
        return None
    tr.last_diag.update(
        unique_local=True,
        flow_ms=0.0,
        color_ms=round((searched - start) * 1000, 3),
        fit_ms=round((time.perf_counter() - searched) * 1000, 3),
        models=1,
        core=any(d.get("core", False) for d in found),
    )
    return fit[0]


def match_single(tr, frame, *, restart=False, high_speed=False):
    """返回局部方案和唯一胜者。丢帧、暂停、失配均不会改成全图查找。"""
    # 仅在高速连续帧尝试，上一帧有干扰或缺点时直接走原来的局部双向 LK。
    unique = (
        high_speed
        and not restart
        and tr.last_diag.get("detections") == 3
        and not tr.last_diag.get("soft")
    )
    tr.last_diag = {"route": "single_local"}
    if unique:
        attempted = time.perf_counter()
        result = _unique_local(tr, frame, attempted)
        if result is not None:
            return [result], result
        tr.last_diag["precheck_ms"] = round((time.perf_counter() - attempted) * 1000, 3)
    start = time.perf_counter()
    flow, good = tr._flow(frame, include_unverified=True)
    flowed = time.perf_counter()
    tr.last_diag["flow"] = good.astype(int).tolist()
    found, candidates, eligible = _local_samples(tr, frame, flow)
    searched = time.perf_counter()
    fits = list(_models(tr, found, candidates, eligible, flow, good)) if len(found) >= 2 else []
    tr.last_diag.update(
        models=len(fits),
        flow_ms=round((flowed - start) * 1000, 3),
        color_ms=round((searched - flowed) * 1000, 3),
        fit_ms=round((time.perf_counter() - searched) * 1000, 3),
    )
    if not fits:
        return [], None
    fits.sort(key=lambda fit: -fit[0].score)
    best, ids, pose, gate = fits[0]
    for other, indexes, points, _ in fits[1:]:
        if best.score - other.score > 0.12:
            break
        if ids != indexes and any(abs(p - q) > gate for p, q in zip(pose, points, strict=True)):
            return [best, other], None
    tr.last_diag["core"] = any(d is not None and found[d].get("core", False) for d in ids)
    if tr.excluded:
        # 遮挡时前向 LK 也可能恰好跳到另一组三点。仅在重新接续或突跳时，
        # 对本地命中的这一盘核验外观，绝不去画面别处找替身。
        jump = all(math.dist(best.pixel[k], tr.pixel[k]) > max(32, 3 * tr.radii[k]) for k in range(3))
        if (tr.lost or restart or jump) and not tr.check_identity(frame, [best], restart):
            return [], None
    return [best], best
