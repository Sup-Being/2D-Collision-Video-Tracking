"""非阻塞图窗：和预览共用一个 Tk 事件循环。"""

import tkinter as tk
from functools import cache
from tkinter import ttk

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from .plotting import DEFAULT_MODE, MODES, TrajectoryAnimation


class _TrajectoryCanvas(FigureCanvasTkAgg):
    trajectory = None

    def cancel_pending_draw(self):
        pending = getattr(self, "_idle_draw_id", None)
        if pending is not None:
            self.get_tk_widget().after_cancel(pending)
            self._idle_draw_id = None

    def blit(self, bbox=None):
        # 整图首绘 / 缩放仍让 TkAgg 刷新整个画布；平时只更新改动过的一块。
        if bbox is not None and self.trajectory is not None:
            bbox = self.trajectory.changed_bbox(bbox)
        super().blit(bbox)


class PlotWindow:
    @staticmethod
    @cache
    def prepare_renderer():
        # 暖启动字体和坐标轴，避免第一次按“记录”时才加载。只用离屏 Agg，
        # 不创建 Tk 子窗、追踪动画或任何实验数据；一个进程只做一次。
        fig = Figure(figsize=(3, 2), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        ax.set_xlabel("X  (mm)")
        ax.set_ylabel("Y  (mm)")
        ax.tick_params(labelsize=9)
        canvas.draw()
        fig.clear()

    def __init__(self, owner):
        self.owner = owner
        app = owner.app
        self.window = tk.Toplevel(owner.root)
        self.window.title("中心轨迹 · Matplotlib")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda event: self.close())
        self.window.minsize(490, 325)
        if owner.root.state() == "withdrawn":
            self.window.withdraw()
        self.canvas = None
        try:
            footer = tk.Frame(self.window, bg="white", padx=16, pady=8)
            footer.pack(side="bottom", fill="x")
            self.mode = ttk.Combobox(footer, width=11, values=MODES, state="readonly")
            self.mode.current(DEFAULT_MODE)
            self.mode.pack(side="left")
            self.mode.bind("<<ComboboxSelected>>", self.change)
            self.time = tk.Label(footer, bg="white", fg="#42566A", font=("Consolas", 11), width=9)
            self.time.pack(side="right")
            self.scale = tk.Canvas(footer, width=1, height="30p", bg="white", highlightthickness=0)
            self.scale.pack(side="left", padx=12, expand=True, fill="x")
            fig = Figure(figsize=(6.6, 4.8), dpi=100)
            self.canvas = _TrajectoryCanvas(fig, master=self.window)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            xy = cv2.perspectiveTransform(np.array([app.corners], np.float64), app.h)[0]
            self.plot = TrajectoryAnimation(fig, xy, len(app.proposals), app.unit)
            self.canvas.trajectory = self.plot
            self.scale.bind("<Configure>", self._draw_scale)
        except Exception:
            self.close()
            raise

    def change(self, event=None):
        self.plot.set_mode(self.mode.current())
        self._draw_scale()
        self.owner.refresh_plot(self.plot.history.count)

    def _draw_scale(self, event=None):
        # 色带只跟模式和窗口大小变化，记录时仅更新数值，不反复创建几十个 Tk 图元。
        c, p = self.scale, self.plot
        c.delete("all")
        width = c.winfo_width()
        if not p.mode or width < 30:
            return
        height = c.winfo_height()
        show_key = width >= 7 * height
        end = width - (2 * height if show_key else 4)
        bar = np.linspace(3, end, len(p.colors)).round().astype(int).tolist()
        for i, rgba in enumerate(p.colors[:-1]):
            c.create_rectangle(
                bar[i], height * 0.12, bar[i + 1], height * 0.34, fill=to_hex(rgba), outline=""
            )
        opts = dict(fill="#42566A", font=("Segoe UI", 9))
        c.create_text(3, height * 0.69, anchor="w", tags="low", **opts)
        if p.mode == 2:
            c.create_text((3 + end) / 2, height * 0.69, text="0", **opts)
        c.create_text(end, height * 0.69, anchor="e", tags="high", **opts)
        if show_key:
            x = (width + end) / 2
            c.create_line(
                x - height * 0.45,
                height * 0.23,
                x + height * 0.45,
                height * 0.23,
                width=3,
                fill=to_hex(p.colors[-1]),
            )
            c.create_text(x, height * 0.69, text="无差分", **opts)
        self._scale_limits()

    def _scale_limits(self):
        p = self.plot
        if not p.limit:
            return
        if p.mode == 1:
            low, high = "0", f"{p.limit:.3g} {p.unit}/s"
        else:
            low, high = f"−{p.limit:.3g}", f"+{p.limit:.3g} rad/s"
        self.scale.itemconfigure("low", text=low)
        self.scale.itemconfigure("high", text=high)

    def refresh(self, records, count):
        plot = self.plot
        if not count or (plot.history.count == count and not plot.dirty):
            return
        old = plot.limit
        if not plot.clock.running:
            # advance 将立即补首绘，撤销同一张图的空闲回调，避免闪空和重复绘制。
            self.canvas.cancel_pending_draw()
        plot.advance(records, count)
        self.time.configure(text=f"{records[count - 1][0].timing.elapsed:.3f} s")
        if plot.mode and old != plot.limit:
            self._scale_limits()

    def close(self):
        self.owner.plot_window = None
        if self.canvas is not None:
            self.canvas.cancel_pending_draw()
        self.window.destroy()
        if self.canvas is not None:
            self.canvas.trajectory = None
            self.canvas.figure.set_canvas(None)
            self.canvas = None
