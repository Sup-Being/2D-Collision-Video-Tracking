"""仅汇总已显示采样帧的坐标和差分，不改写跟踪数据。"""

import math

import numpy as np


class PlotHistory:
    def __init__(self, discs):
        self.count = 0
        self.lag = 0
        self.samples = np.empty((0, discs, 4))  # X, Y, |v|, ω
        self.continuous = np.empty(0, bool)

    def append(self, records, count):
        if count <= self.count:
            return
        if count > len(self.samples):
            capacity = max(256, count * 2)
            buf = np.empty((capacity, self.samples.shape[1], 4))
            buf[: self.count] = self.samples[: self.count]
            self.samples = buf
            self.continuous = np.resize(self.continuous, capacity)
        self.samples[self.count : count] = np.nan
        for i in range(self.count, count):
            now = records[i][0].timing
            prev = records[i - 1][0].timing if i else None
            self.continuous[i] = (
                prev is not None
                and not now.break_reason
                and now.segment == prev.segment
                and now.index == prev.index + 1
                and now.elapsed > prev.elapsed
            )
            for j, row in enumerate(records[i]):
                if row.identity_valid:
                    self.samples[i, j, :2] = row.x, row.y
        # 中心差分到齐才给对应时刻上色；不能用当前速度涂抹整条轨迹。
        self.lag = records[0][0].span // 2
        for i in range(max(0, self.count - self.lag), count - self.lag):
            for j, row in enumerate(records[i]):
                if row.identity_valid and row.has_velocity:
                    self.samples[i, j, 2:] = math.hypot(row.vx, row.vy), row.omega
        self.count = count

    def segments(self, j, channel=None, limit=None, *, start=0, stop=None):
        """同色连续小段合并成折线，保留每个点；丢帧、暂停和未确认身份都断线。"""
        stop = self.count if stop is None else min(stop, self.count)
        samples = self.samples[start:stop, j]
        xy = samples[:, :2]
        valid = np.isfinite(xy[:, 0])
        link = valid[1:] & valid[:-1] & self.continuous[start + 1 : stop]
        if not link.any():
            return [], []
        # 颜色索引 -1 表示速度暂缺，0..64 对应色带。
        bins = np.zeros(len(link), int)
        if channel is not None:
            v = samples[1:, channel] / limit
            if channel == 3:
                v = (v + 1) / 2
            bins = np.where(np.isfinite(v), np.rint(64 * np.clip(v, 0, 1)), -1).astype(int)
        changes = (~link[1:]) | (~link[:-1]) | (bins[1:] != bins[:-1])
        starts = np.flatnonzero(link & np.r_[True, changes])
        ends = np.flatnonzero(link & np.r_[changes, True]) + 2
        return [xy[a:b] for a, b in zip(starts, ends, strict=True)], bins[starts]
