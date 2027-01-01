"""由视频预览驱动的 Matplotlib 动画，不另开播放时钟。"""

import math

import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.backend_bases import TimerBase
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, Bbox

from .timing import disc_label
from .trails import PlotHistory

MODES = ("按盘号", "线速度 |v|", "角速度 ω")
DEFAULT_MODE = 2  # 默认用带符号的角速度给轨迹着色
DISCS = ("#067B92", "#D05428", "#654EB2", "#248249", "#AD386B", "#376CBE")
RAMPS = (
    None,
    ("#3949A3", "#197BC2", "#009A94", "#E1AB26", "#D83A2A"),
    ("#1545BE", "#0092C4", "#384C65", "#EF7733", "#C32245"),
)


class PreviewClock(TimerBase):
    """由 Tk 显示一帧时触发，FuncAnimation 不会独自走到视频前面。"""

    running = False

    def _timer_start(self):
        self.running = True

    def _timer_stop(self):
        self.running = False

    def tick(self):
        if self.running:
            self._on_timer()


def _line():
    return LineCollection([], linewidths=2.15, capstyle="round", joinstyle="round")


def _set_line(line, history, j, channel, limit, colors, start=0, stop=None):
    segments, bins = history.segments(j, channel, limit, start=start, stop=stop)
    line.set_segments(segments)
    line.set_color(colors[bins] if channel is not None and len(bins) else DISCS[j % len(DISCS)])
    line.set_visible(bool(segments))


class _DiscLabel(Artist):
    """盘号内容始终不变。预排版一次，动画只平移字形，不反复查字体和测文本框。"""

    def __init__(self, ax, name, color):
        super().__init__()
        self.name = name
        self.xy = (0.0, 0.0)
        self.ink = to_rgba(color)
        self.glyph = TextPath((0, 0), name, size=10, prop=FontProperties(weight="bold"))
        self.bounds = self.glyph.get_extents()
        self.set_zorder(3)
        ax.add_artist(self)

    def get_text(self):
        return self.name

    def draw(self, renderer):
        if not self.get_visible():
            return
        x, y = self.axes.transData.transform(self.xy)
        unit = renderer.points_to_pixels(1)
        # 到达标定面边缘时，将盘号翻到内侧。白色描边只围住字形，不挖掉矩形轨迹。
        w, h = self.bounds.width, self.bounds.height
        dx = 6 if x + (8 + w) * unit < self.axes.bbox.xmax else -6 - w
        dy = 5 if y + (7 + h) * unit < self.axes.bbox.ymax else -5 - h
        transform = Affine2D().scale(unit).translate(x + dx * unit, y + dy * unit)
        gc = renderer.new_gc()
        try:
            gc.set_clip_rectangle(self.axes.bbox)
            gc.set_linewidth(2.5)
            gc.set_joinstyle("round")
            gc.set_foreground("white")
            renderer.draw_path(gc, self.glyph, transform)
            gc.set_linewidth(0)
            renderer.draw_path(gc, self.glyph, transform, self.ink)
        finally:
            gc.restore()
        self.stale = False


class _HistoryLayer(Artist):
    """按块缓存已完成差分的轨迹。先于当前点、标签和待回填尾段绘制，避免把它们烙进背景。"""

    def __init__(self, ax, discs):
        super().__init__()
        ax.add_artist(self)
        self.lines = [_line() for _ in range(discs)]
        for line in self.lines:
            line.set_figure(ax.figure)
            line.set_transform(ax.transData)
            line.set_clip_path(ax.patch)
        self.reset()

    def reset(self):
        self.background = None
        self.count = self.pending = 0
        self.set_visible(False)

    def prepare(self, history, channel, limit, colors):
        # 每次至多重建一小段。相邻块共享一个端点；是否连接仍由源帧号和身份决定。
        stop = ((history.count - max(1, history.lag)) // 128) * 128
        if stop <= 0 or not self.figure.canvas.supports_blit:
            return 0
        if stop > self.count:
            for j, line in enumerate(self.lines):
                _set_line(line, history, j, channel, limit, colors, max(0, self.count - 1), stop)
            self.pending = stop
        self.set_visible(True)
        return stop - 1

    def draw(self, renderer):
        if not self.get_visible():
            return
        canvas = self.figure.canvas
        if self.background is not None:
            canvas.restore_region(self.background)
        if self.pending > self.count:
            for line in self.lines:
                line.draw(renderer)
            self.background = canvas.copy_from_bbox(self.axes.bbox)
            self.count = self.pending
        self.stale = False


class TrajectoryAnimation:
    def __init__(self, figure, corners, discs, unit):
        self.figure = figure
        self.unit = unit
        self.history = PlotHistory(discs)
        self.dirty = True
        self.ax = ax = figure.add_axes((0.115, 0.16, 0.845, 0.755))
        # 使用标定面固定两轴，运动过程中不追随目标缩放。
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        pad = (hi - lo) * 0.055
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        # 左上、右上、右下、左下依次标定。像素坐标的 Y 往下增大，避免图形上下镜像。
        if len(corners) == 4 and corners[:2, 1].mean() < corners[2:, 1].mean():
            ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xlabel(f"X  ({unit})", color="#223950")
        ax.set_ylabel(f"Y  ({unit})", color="#223950")
        ax.grid(color="#E5EBF0", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#B3C1CD")
        ax.tick_params(colors="#506575", labelsize=9, length=0, pad=7)
        self.archive = _HistoryLayer(ax, discs)
        self.tracks = []
        for j in range(discs):
            color = DISCS[j % len(DISCS)]
            path = _line()
            ax.add_collection(path, autolim=False)
            (point,) = ax.plot([], [], "o", ms=5.8, mfc=color, mec="white", mew=1)
            label = _DiscLabel(ax, disc_label(j + 1), color)
            self.tracks.append((path, point, label))
        self.artists = [self.archive] + [artist for track in self.tracks for artist in track]
        for artist in self.artists:
            artist.set_visible(False)
        self._changed_from = 0
        self._margin = 10 + max(
            max(label.bounds.width, label.bounds.height) for _, _, label in self.tracks
        )
        self.set_mode(DEFAULT_MODE)
        self.clock = PreviewClock()
        self.animation = FuncAnimation(
            figure,
            self._draw,
            init_func=lambda: self.artists,
            event_source=self.clock,
            blit=True,
            cache_frame_data=False,
        )
        figure.canvas.mpl_connect("draw_event", self._redraw)
        # Tk 时与 FuncAnimation 的首绘请求合并，避免按下记录时连续做两次整图绘制。
        figure.canvas.draw_idle()

    def _redraw(self, event):
        self.archive.reset()
        self.dirty = True  # 暂停时缩放窗口也要恢复已绘制轨迹

    def set_mode(self, mode):
        self.archive.reset()
        self.mode = mode
        self.colors = None
        self.limit = 0.0
        self.dirty = True
        if mode:
            cmap = LinearSegmentedColormap.from_list("motion", RAMPS[mode], N=65)
            self.colors = np.vstack((cmap(np.arange(65)), to_rgba("#AAB8C7")))

    def advance(self, records, count):
        if not count or (count == self.history.count and not self.dirty):
            return
        self.history.append(records, count)
        # Tk 首绘和缩放通过 after_idle 排队。若预览先来，手动 tick 会把透明的
        # 未绘制画布当成 blit 背景；Tk 叠加透明像素时就擦不掉上一帧的点和字。
        # 只在首绘/缩放尚未完成时补一次整图；正常更新仍只画变动部分。
        if not self.clock.running:
            self.figure.canvas.draw()
        self.dirty = False
        self.clock.tick()

    def changed_bbox(self, bbox):
        """Tk 只搬运本次可能变化的矩形，包含上一次的盘号、回填段和新归档块。"""
        xy = self.history.samples[self._changed_from : self.history.count, :, :2].reshape(-1, 2)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return bbox
        corners = self.ax.transData.transform([xy.min(0), xy.max(0)])
        region = Bbox(np.sort(corners, axis=0)).padded(self._margin * self.figure.dpi / 72)
        return Bbox.intersection(region, bbox) or bbox

    def _draw(self, _frame):
        h = self.history
        channel = self.mode + 1 if self.mode else None
        if channel is not None:
            values = np.abs(h.samples[: h.count, :, channel])
            peak = float(np.max(values, where=np.isfinite(values), initial=0))
            step = 10.0 ** math.floor(math.log10(peak)) if peak else 1.0
            limit = math.ceil(peak / step) * step if peak else 1.0
            if limit != self.limit:
                self.limit = limit
                self.archive.reset()
        # 必须在归档推进前记下旧尾段起点。切换配色、色标或缩放会将它重置为零。
        self._changed_from = max(0, self.archive.count - 1)
        start = self.archive.prepare(h, channel, self.limit, self.colors)
        for j, (path, point, label) in enumerate(self.tracks):
            _set_line(path, h, j, channel, self.limit, self.colors, start)
            x, y = h.samples[h.count - 1, j, :2]
            visible = math.isfinite(x)
            point.set_visible(visible)
            label.set_visible(visible)
            if visible:
                point.set_data([x], [y])
                label.xy = (x, y)
        return self.artists
