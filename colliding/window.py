"""多盘追踪桌面窗口。Tk 操作只在主线程，采集、测量和导出分别使用独立线程。"""

import gc
import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from . import VERSION
from .candidates import LiveDiscovery
from .diagnostics import log, tk_error
from .experiment import StableApp
from .recording import PALETTE, VIDEO_MODES, export_bundle
from .sources import LightControls, MvsCamera, PhoneCamera, PrefetchCapture
from .timing import disc_label

# 在连接设备前装入绘图库。正式开始时只创建图窗，不在采集锁内导入 Matplotlib。
try:
    from .plot_window import PlotWindow
except Exception as exc:
    PlotWindow = None
    PLOT_ERROR = str(exc)


try:
    from PIL import Image, ImageTk
except ImportError:
    # 即使没有 Matplotlib 附带的 Pillow，也能用 Tk 的 PPM 预览和采集。
    ImageTk = None


class DisplayScale:
    """只缩放最终显示图；坐标按实际显示尺寸反算，不改变追踪用的帧。"""

    TRACKBAR = "View %"

    def __init__(self, width, height):
        available_width, available_height = 1100, 650
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                rect = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
                    available_width = max(200, rect.right - rect.left - 80)
                    available_height = max(200, rect.bottom - rect.top - 180)
            except (AttributeError, OSError):
                pass
        self.fit_percent = max(
            5, min(100, int(100 * min(available_width / width, available_height / height)))
        )
        self.percent = self.fit_percent
        self.source_size = (width, height)
        self.shown_size = (width, height)

    def set_percent(self, value):
        self.percent = max(5, min(200, int(value)))

    def render(self, image):
        height, width = image.shape[:2]
        shown_width = max(1, round(width * self.percent / 100))
        shown_height = max(1, round(height * self.percent / 100))
        self.source_size = (width, height)
        self.shown_size = (shown_width, shown_height)
        if (shown_width, shown_height) == (width, height):
            return image
        return cv2.resize(image, self.shown_size, interpolation=cv2.INTER_LINEAR)

    def to_source(self, x, y):
        width, height = self.source_size
        shown_width, shown_height = self.shown_size
        if not (0 <= x < shown_width and 0 <= y < shown_height):
            return None
        return (
            min(width - 1, int(x * width / shown_width)),
            min(height - 1, int(y * height / shown_height)),
        )


# 单段最多 30 秒；高帧率采样时推迟最重的第 2 代回收，0/1 代仍按原阈值运行。
_LIVE_GEN2_LIMIT = 256


class TrackerWindow:
    def __init__(self, cap, first, fps, live, *, scan=None):
        self.live = live
        self.app = StableApp(first, fps, scan=scan)
        self.app.live_source = live
        self.discovery = LiveDiscovery() if live else None
        self.cap = cap if isinstance(cap, PrefetchCapture) else PrefetchCapture(cap, live=live, fps=fps)
        self.app.selection_stamp = self.cap.last_stamp
        self.file_frame = 1
        self.root = tk.Tk()
        self.root.report_callback_exception = self.callback_error
        self.root.title(f"视频追踪 v{VERSION} · 多盘实验")
        width = min(1320, max(920, self.root.winfo_screenwidth() - 64))
        height = min(850, max(650, self.root.winfo_screenheight() - 100))
        self.root.geometry(f"{width}x{height}")
        self.root.configure(bg="#111827")
        self.root.minsize(920, 650)
        self.rate_start = None
        self.rate_count = 0
        self.rate_text = ""
        self.state_lock = threading.RLock()
        self.worker_stop = threading.Event()
        self.ui_ready = threading.Event()
        self.ui_ready.set()
        self.closed = False
        self.saving = False
        self.export_thread = None
        self.results = queue.Queue()
        self.eof = False
        self.lights = (
            LightControls(self.cap.cap, first.shape[0]) if isinstance(self.cap.cap, PhoneCamera) else None
        )
        self.view = DisplayScale(first.shape[1], first.shape[0])
        self.photo = None
        self._paint_key = None
        self._table_rows = ()
        self._button_key = None
        self._photo_size = None
        self._ui_start = None
        self._ui_times = []
        self._next_preview = 0.0
        self._last_preview = 0.0
        self._old_gen2_limit = None
        self.plot_window = None
        self._displayed_count = 0
        self.coord_panel = None
        self._build()
        self.canvas.bind("<ButtonPress-1>", lambda e: self.mouse(e, cv2.EVENT_LBUTTONDOWN))
        self.canvas.bind("<B1-Motion>", lambda e: self.mouse(e, cv2.EVENT_MOUSEMOVE))
        self.root.bind("<ButtonRelease-1>", self.end_drag)
        self.root.bind("<Control-z>", lambda e: self.action(self.app.undo))
        self.root.bind("<KeyPress-p>", lambda e: self.open_plot())
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._prepare_live_preview()
        self.fit_timer = self.root.after(80, self.fit)
        self.worker = threading.Thread(
            target=self.tracking_loop, name="continuous-tracking", daemon=False
        )
        self.worker.start()
        self.tick_timer = self.root.after(10, self.tick)

    def _prepare_live_preview(self):
        # 一次完整 GC 可能独占解释器几十毫秒。把初始化产生的循环对象留在
        # Tk 主线程、正式取样前处理。
        if not self.live or self.app.fps < 100:
            return
        if PlotWindow is not None:
            try:
                PlotWindow.prepare_renderer()
            except Exception:
                log.exception("plot warm-up failed; will retry when recording")
        if gc.get_count()[2]:
            gc.collect()

    def _capture_gc(self, active):
        """只在独立追踪进程的高速记录段延后全堆回收。开始/结束均在 Tk 主线程。"""
        if active:
            if not self.live or self.app.fps < 100 or self._old_gen2_limit is not None:
                return
            young, middle, old = gc.get_threshold()
            if gc.isenabled() and young and 0 < old < _LIVE_GEN2_LIMIT:
                gc.set_threshold(young, middle, _LIVE_GEN2_LIMIT)
                self._old_gen2_limit = old
            return
        if self._old_gen2_limit is None:
            return
        old, self._old_gen2_limit = self._old_gen2_limit, None
        # 若其他代码主动改变了配置，不覆盖它。不能在后台读相机或匹配时回收 Tk 对象。
        if gc.get_threshold()[2] == _LIVE_GEN2_LIMIT:
            try:
                if gc.isenabled() and gc.get_count()[2] >= old:
                    gc.collect(2)
            finally:
                gc.set_threshold(*gc.get_threshold()[:2], old)

    def _build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=6)
        style.configure("Accent.TButton", background="#00756d", foreground="white")
        style.map("Accent.TButton", background=[("disabled", "#455366"), ("active", "#008a80")])
        style.configure(
            "Treeview",
            font=("Consolas", 11),
            rowheight=26,
            fieldbackground="#172337",
            background="#172337",
            foreground="#ecf3fb",
            borderwidth=0,
        )
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"), padding=5)
        side_bg = "#1e293b"
        sidebar = tk.Frame(self.root, bg=side_bg, width=274)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        scroller = tk.Canvas(sidebar, bg=side_bg, highlightthickness=0, width=258)
        scroll = ttk.Scrollbar(sidebar, orient="vertical", command=scroller.yview)
        scroll.pack(side="right", fill="y")
        scroller.pack(side="left", fill="both", expand=True)
        scroller.configure(yscrollcommand=scroll.set)
        side = tk.Frame(scroller, bg=side_bg, padx=14, pady=14)
        slot = scroller.create_window(0, 0, window=side, anchor="nw", width=258)
        side.bind("<Configure>", lambda e: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>", lambda e: scroller.itemconfigure(slot, width=e.width))

        def wheel(e):
            if e.x_root < sidebar.winfo_rootx() + sidebar.winfo_width():
                scroller.yview_scroll(-int(e.delta / 120), "units")

        self.root.bind("<MouseWheel>", wheel)

        def label(text):
            tk.Label(
                side,
                text=text,
                bg=side_bg,
                fg="#cbd5e1",
                justify="left",
                anchor="w",
                font=("Microsoft YaHei UI", 9),
                wraplength=224,
            ).pack(fill="x", pady=(7, 3))

        tk.Label(
            side,
            text="多盘追踪    3.4.0",
            bg=side_bg,
            fg="white",
            font=("Microsoft YaHei UI", 16, "bold"),
        ).pack(anchor="w", pady=(0, 5))
        self.buttons = {}

        def button(name, command, accent=False, parent=None):
            b = ttk.Button(
                parent or side,
                text=name,
                width=8,
                command=lambda: self.action(command),
                style="Accent.TButton" if accent else "TButton",
            )
            if parent is not None:
                b.pack(side="left", fill="x", expand=True, padx=1)
            else:
                b.pack(fill="x", pady=2)
            self.buttons[name] = b

        def group():
            f = tk.Frame(side, bg=side_bg)
            f.pack(fill="x", pady=2)
            return f

        self.selection_tip = tk.StringVar(value="自动扫描，点击盘面可多选。")
        tk.Label(
            side,
            textvariable=self.selection_tip,
            fg="#83ded3",
            bg=side_bg,
            justify="left",
            anchor="w",
            font=("Microsoft YaHei UI", 10),
            wraplength=220,
        ).pack(fill="x", pady=(3, 7))
        button("确认 / 开始标定", self.confirm, True)
        row = group()
        button("撤销", self.app.undo, parent=row)
        button("重圈所选", self.replace_selected, parent=row)
        if self.live:
            button("重扫候选（保留已选）", self.refresh_selection)
        label("采集与记录")
        row = group()
        button("继续记录", self.app.start, parent=row)
        button("暂停记录", self.app.stop, parent=row)
        button("保存视频与数据", self.save, True)
        row = group()
        button("只存数据", lambda: self.save(True), parent=row)
        button("重新标记", self.reset, parent=row)
        if not self.live:
            label("本地视频 · 选起始帧")
            row = group()
            button("前进 1 帧", lambda: self.step(1), parent=row)
            button("前进 10 帧", lambda: self.step(10), parent=row)
        label("预测点恢复 · 连续通过帧数")
        self.required = tk.StringVar(value="3")
        self.spin = ttk.Spinbox(side, from_=1, to=60, textvariable=self.required, width=8)
        self.spin.pack(fill="x")
        label("中心差分跨度 N · 偶数 2～120")
        self.diff_value = tk.StringVar(value="10")
        self.diff_spin = ttk.Spinbox(
            side, from_=2, to=120, increment=2, textvariable=self.diff_value, width=8
        )
        self.diff_spin.pack(fill="x")
        if isinstance(self.cap.cap, MvsCamera):
            label("首次拖动四角前可调整相机")
            button("相机参数 · 帧率 / 亮度", self.camera_dialog)
        label("追踪画面与回放")
        self.video_box = ttk.Combobox(side, values=tuple(VIDEO_MODES.values()), state="readonly")
        self.video_box.set(VIDEO_MODES[self.app.video_mode])
        self.video_box.bind("<<ComboboxSelected>>", self.change_video)
        self.video_box.pack(fill="x")
        label("显示比例（%）")
        self.zoom = tk.DoubleVar(value=50)
        tk.Scale(
            side,
            from_=5,
            to=200,
            orient="horizontal",
            variable=self.zoom,
            bg=side_bg,
            fg="white",
            highlightthickness=0,
        ).pack(fill="x")
        button("适应窗口", self.fit)
        if self.lights:
            button("手机照明 · 开", lambda: self.lights.request(True))
            button("手机照明 · 关", lambda: self.lights.request(False))
        self.info = tk.StringVar()
        tk.Label(
            side, textvariable=self.info, bg=side_bg, fg="#c1ccda", justify="left", wraplength=220
        ).pack(fill="x", pady=8)
        button("关闭", self.close)
        right = tk.Frame(self.root, bg="#111827")
        right.pack(side="left", fill="both", expand=True, padx=12, pady=12)
        self.status = tk.StringVar(value=self.app.message)
        tk.Label(
            right,
            textvariable=self.status,
            bg="#111827",
            fg="#ecfdf5",
            justify="left",
            font=("Microsoft YaHei UI", 11),
            anchor="w",
            wraplength=820,
        ).pack(fill="x", pady=(0, 9))
        grid = tk.Frame(right, bg="#111827")
        grid.pack(fill="x")
        columns = ("盘号", "状态", "X", "Y", "速度时刻 / s", "Vx", "Vy", "|v|", "ω / rad·s⁻¹")
        self.measure_columns = columns
        self.select_columns = (
            "盘号",
            "状态",
            "X",
            "Y",
            "估计盘半径",
            "点半径 / px",
            "盘面色",
            "点色 H",
            "来源",
        )
        self.select_mode = False
        self.table = ttk.Treeview(grid, columns=columns, show="headings", height=2, selectmode="browse")
        for i, (col, w) in enumerate(zip(columns, (49, 62, 76, 76, 104, 84, 84, 78, 100), strict=True)):
            self.table.heading(col, text=col)
            self.table.column(col, width=w, minwidth=38, anchor="center" if i < 2 else "e", stretch=True)
        bar = ttk.Scrollbar(grid, orient="vertical", command=self.table.yview)
        bar.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=bar.set)
        self.table.pack(side="left", fill="x", expand=True)
        for i, (b, g, r) in enumerate(PALETTE):
            shade = "".join(f"{round(0.29 * 255 + 0.71 * v):02x}" for v in (r, g, b))
            self.table.tag_configure(f"disc{i}", foreground="#" + shade)
        self.caption = tk.StringVar()
        tk.Label(
            right,
            textvariable=self.caption,
            bg="#111827",
            fg="#acbcd2",
            font=("Microsoft YaHei UI", 9),
            anchor="w",
            justify="left",
            wraplength=820,
        ).pack(fill="x", pady=(6, 8))
        holder = self.holder = tk.Frame(right, bg="#111827")
        holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(holder, bg="#080e18", highlightthickness=0)
        sy = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
        sx = ttk.Scrollbar(holder, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=sx.set, yscrollcommand=sy.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        self.canvas.pack(fill="both", expand=True)
        self.item = self.canvas.create_image(0, 0, anchor="nw")

    def change_video(self, event=None):
        self.app.video_mode = next(k for k, v in VIDEO_MODES.items() if v == self.video_box.get())

    def open_plot(self):
        if self.closed or self.saving or not self.app.trackers:
            return
        try:
            if self.plot_window is None:
                if PlotWindow is None:
                    raise RuntimeError(PLOT_ERROR)
                self.plot_window = PlotWindow(self)
            elif self.root.state() != "withdrawn":
                self.plot_window.window.deiconify()
                self.plot_window.window.lift()
            self.refresh_plot(self._displayed_count)
        except Exception as exc:
            log.exception("open Plot")
            messagebox.showerror(
                "无法打开轨迹图", f"{exc}\n请运行 setup.ps1 -MultiDisc 检查绘图依赖。", parent=self.root
            )

    def refresh_plot(self, count):
        if self.plot_window is None:
            return
        try:
            self.plot_window.refresh(self.app.records, count)
        except Exception as exc:
            log.exception("plot refresh; acquisition continues")
            self.plot_window.close()
            self.status.set("轨迹图已关闭，采集不受影响：" + str(exc))

    def callback_error(self, cls, exc, tb):
        tk_error(cls, exc, tb)
        self.status.set("窗口操作未完成：" + str(exc))

    def replace_selected(self):
        selection = self.table.selection()
        if not selection:
            raise ValueError("先在上方表格选中要重圈的盘。")
        self.app.replace(int(selection[0]) - 1)

    def refresh_selection(self):
        self.app.refresh_selection()

    def tracking_loop(self):
        while not self.worker_stop.is_set():
            if not self.ui_ready.wait(0.02) or not self.state_lock.acquire(timeout=0.01):
                continue
            idle = True
            active = False
            try:
                app = self.app
                active = not self.saving and app.state == "RUN"
                self.cap.set_preview(not active)
                if not active:
                    self.rate_start = None
                    self.rate_text = ""
                else:
                    if self.rate_start is None:
                        self.rate_start = time.perf_counter()
                        self.rate_count = 0
                    ok, frame = self.cap.poll()
                    if ok is not None:
                        idle = False
                        if ok:
                            stamp = self.cap.last_stamp
                            if not self.live:
                                self.file_frame = stamp.number
                            app.track_frame(frame, stamp)
                            self.rate_count += 1
                            now = time.perf_counter()
                            if now - self.rate_start >= 0.5:
                                self.rate_text = (
                                    f"处理 {self.rate_count / (now - self.rate_start):.1f} fps   ·   "
                                )
                                self.rate_start = now
                                self.rate_count = 0
                        else:
                            app.state = "STOP" if self.live else "END"
                            app.tracking_lost = self.live
                            self.eof = not self.live
                            app.message = (
                                "连接中断，可保存已有数据" if self.live else "视频结束，可保存结果。"
                            )
            except Exception as exc:
                self.app.state = "STOP"
                self.app.tracking_lost = True
                self.app.message = "处理错误：" + str(exc)
                log.exception("tracking at %s", self.app.frame_id)
            finally:
                self.state_lock.release()
            if idle:
                if active:
                    self.cap.wait_for_frame()
                else:
                    self.worker_stop.wait(0.002)

    def camera_dialog(self):
        if self.app.state != "CALIB" or self.app.camera_locked:
            raise ValueError("请在首次拖动四角前设置；如已开始标定，请先重新标记。")
        win = tk.Toplevel(self.root)
        win.title("MVS · 采集与亮度")
        win.transient(self.root)
        win.resizable(False, False)
        win.grab_set()
        panel = ttk.Frame(win, padding=16)
        panel.pack()
        if not hasattr(self, "camera_controls"):
            self.camera_controls = (tk.BooleanVar(self.root), tk.StringVar(self.root))
        limit, mode = self.camera_controls
        modes = ("关闭", "一次", "连续")
        # Tk 变量由主窗口持有，避免取流线程回收弹窗回调时跨线程销毁。
        if not hasattr(self, "camera_vars"):
            self.camera_vars = (tk.StringVar(self.root), tk.StringVar(self.root))
        rate, tip = self.camera_vars
        rate.set("")
        fields = {}
        ranges = {}
        busy = False
        current = {}

        def toggle(*args):
            fields["AcquisitionFrameRate"].configure(state="normal" if limit.get() else "disabled")
            fields["Gain"].configure(state="normal" if mode.get() == modes[0] else "disabled")

        check = ttk.Checkbutton(panel, text="启用采集帧率限制", variable=limit, command=toggle)
        check.grid(row=0, column=0, columnspan=3, sticky="w")
        for row, (key, title) in enumerate(
            [
                ("AcquisitionFrameRate", "采集帧率 (Hz)"),
                ("ExposureTime", "曝光时间 (μs)"),
                ("Gain", "增益 (dB)"),
            ],
            1,
        ):
            ttk.Label(panel, text=title).grid(row=row, column=0, sticky="w", pady=6)
            fields[key] = ttk.Entry(panel, width=15)
            fields[key].grid(row=row, column=1, padx=8)
            ranges[key] = ttk.Label(panel)
            ranges[key].grid(row=row, column=2, sticky="w")
        ttk.Label(panel, text="自动增益").grid(row=4, column=0, sticky="w")
        combo = ttk.Combobox(panel, values=modes, textvariable=mode, width=13, state="readonly")
        combo.grid(row=4, column=1)
        combo.bind("<<ComboboxSelected>>", toggle)
        for row, text in enumerate(
            (
                rate,
                "应用时采用手动曝光。曝光越长，理论帧率可能越低。",
                "自动增益时点“读取”查看当前增益。关闭窗口后再拖动四角。",
                tip,
            ),
            5,
        ):
            opts = {"text": text} if isinstance(text, str) else {"textvariable": text}
            ttk.Label(panel, wraplength=420, **opts).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=4
            )

        def submit(apply=False):
            nonlocal busy
            if busy:
                return
            request = None
            if apply:
                request = dict(limit=limit.get(), GainAuto=modes.index(mode.get()), ExposureAuto=0)
                try:
                    for key, entry in fields.items():
                        request[key] = current[key] if entry.instate(["disabled"]) else float(entry.get())
                except ValueError:
                    tip.set("请输入有效数字。")
                    return
            busy = True
            tip.set("正在与相机通信…")
            for widget in [refresh, save, check, combo, *fields.values()]:
                widget.configure(state="disabled")
            reply = queue.Queue()
            self.cap.commands.put((request, reply))
            deadline = time.perf_counter() + 4.0

            def receive():
                nonlocal busy
                if not win.winfo_exists():
                    return
                try:
                    data = reply.get_nowait()
                except queue.Empty:
                    if self.cap.thread.is_alive() and time.perf_counter() < deadline:
                        win.after(25, receive)
                        return
                    data = RuntimeError("相机响应超时或取流停止，请检查连接。")
                busy = False
                refresh.configure(state="normal")
                if isinstance(data, Exception):
                    tip.set(str(data))
                    if not current:
                        return
                else:
                    current.update(data)
                    limit.set(data["limit"])
                    mode.set(modes[data["GainAuto"]])
                    for key, entry in fields.items():
                        entry.configure(state="normal")
                        entry.delete(0, "end")
                        entry.insert(0, str(round(data[key], 6)))
                        lo, hi = data["limits"][key]
                        if key == "ExposureTime":
                            hi = min(hi, 500000)
                        if key == "AcquisitionFrameRate":
                            lo = max(lo, 2)
                        ranges[key].configure(text=f"{lo:.6g} ～ {hi:.8g}")
                    fps = data["ResultingFrameRate"]
                    self.app.fps = fps
                    rate.set(f"相机理论帧率：{fps:.4f} Hz     采样间隔：{1000 / fps:.3f} ms")
                    tip.set("已应用并读回，请查看预览。" if apply else "已读取相机当前参数。")
                check.configure(state="normal")
                combo.configure(state="readonly")
                save.configure(state="normal")
                fields["ExposureTime"].configure(state="normal")
                toggle()

            win.after(20, receive)

        def dismiss():
            if not busy:
                win.destroy()

        refresh = ttk.Button(panel, text="读取", command=submit)
        save = ttk.Button(panel, text="应用并预览", command=lambda: submit(True), style="Accent.TButton")
        for i, b in enumerate((refresh, save, ttk.Button(panel, text="完成", command=dismiss))):
            b.grid(row=9, column=i, pady=6)
        win.protocol("WM_DELETE_WINDOW", dismiss)
        submit()

    def action(self, fn):
        try:
            if not self.saving and not self.closed:
                self.ui_ready.clear()
                try:
                    with self.state_lock:
                        self.ui_ready.set()
                        selecting = self.app.state == "POINTS"
                        fn()
                        if self.app.state == "RUN":
                            self._capture_gc(True)
                        self.cap.set_preview(self.app.state != "RUN")
                        self._paint_key = None
                        recording = selecting and self.app.state == "RUN"
                    # 先切到正式采集，再在 Tk 主线程建图。图窗不占采集锁。
                    if recording:
                        if self.discovery is not None:
                            self.discovery.suspend()
                        self.open_plot()
                finally:
                    self.ui_ready.set()
                    if self.app.state != "RUN":
                        self._capture_gc(False)
        except Exception as exc:
            log.warning(
                "ui action failed: %s", type(exc).__name__, exc_info=not isinstance(exc, ValueError)
            )
            messagebox.showerror("操作提示", str(exc), parent=self.root)

    def fit(self):
        h, w = self.app.frame.shape[:2]
        self.zoom.set(
            max(
                5,
                min(
                    100,
                    int(
                        100
                        * min(
                            max(1, self.canvas.winfo_width() - 20) / w,
                            max(1, self.canvas.winfo_height() - 20) / h,
                        )
                    ),
                ),
            )
        )

    def end_drag(self, e):
        self.app.drag = None
        if self.app.state == "POINTS" and self.app.drawing:
            if getattr(e, "widget", self.canvas) is self.canvas:
                self.mouse(e, cv2.EVENT_LBUTTONUP)
            if self.app.drawing:
                self.app.finish_selection()
            self._paint_key = None

    def mouse(self, e, event):
        if self.coord_panel is not None or self.saving or self.app.state == "RUN":
            return
        pos = self.view.to_source(self.canvas.canvasx(e.x), self.canvas.canvasy(e.y))
        if pos:
            scale = self.view.source_size[0] / self.view.shown_size[0]
            self.app.corner_hit_radius = 14 * scale
            self.app.click_slop = max(2, 3 * scale)
            self.app.mouse(event, *pos)

    def confirm(self):
        app = self.app
        if app.state == "CALIB" and len(app.corners) == 4:
            app.validate_corners()
            app.camera_locked = True
            app.drag = None
            if self.coord_panel is not None:
                return
            # 在主窗口输入坐标，按钮回调立即返回并释放 state_lock。
            panel = self.coord_panel = ttk.Frame(self.holder.master, padding=6)
            panel.pack(before=self.holder, fill="x", pady=(0, 6))
            app.message = f"请填写四角实际坐标（{app.unit}），按 Enter 确认，Esc 返回。"
            self.entries = []
            for row, name in enumerate(("左上", "右上", "右下", "左下")):
                r, col = divmod(row, 2)
                col *= 5
                ttk.Label(panel, text=name).grid(row=r, column=col, padx=4)
                pair = []
                for k, axis in enumerate(("X", "Y")):
                    ttk.Label(panel, text=axis).grid(row=r, column=col + 2 * k + 1)
                    entry = ttk.Entry(panel, width=10)
                    entry.grid(row=r, column=col + 2 * k + 2, padx=4, pady=4)
                    entry.bind("<Return>", lambda e: self.accept_coordinates())
                    entry.bind("<Escape>", lambda e: self.cancel_coordinates())
                    pair.append(entry)
                self.entries.append(pair)
            ttk.Button(panel, text="确认坐标", command=self.accept_coordinates).grid(
                row=0, column=10, padx=4
            )
            ttk.Button(panel, text="返回调整", command=self.cancel_coordinates).grid(
                row=1, column=10, padx=4
            )
            self.entries[0][0].focus_set()
        elif app.state == "CALIB":
            raise ValueError("请先选择四个角点")
        elif app.state == "POINTS":
            self.apply_required()
            span = int(self.diff_value.get())
            if span < 2 or span > 120 or span % 2:
                raise ValueError("差分跨度必须为2～120之间的偶数，例如10表示用第0与第10帧计算第5帧速度")
            app.diff_span = span
            app.confirm()
            self.diff_spin.configure(state="disabled")
            self._button_key = None

    def cancel_coordinates(self):
        if self.coord_panel is None:
            return
        self.coord_panel.destroy()
        self.coord_panel = None
        self.entries = []
        if self.app.state == "CALIB":
            self.app.message = "可继续拖动角点，实时预览不会停止。" if self.live else "可继续拖动角点。"

    def accept_coordinates(self):
        if self.coord_panel is None:
            return
        app = self.app
        if app.state != "CALIB":
            self.cancel_coordinates()
            return
        try:
            world = np.array([[float(e.get()) for e in pair] for pair in self.entries], np.float32)
            if (
                not np.isfinite(world).all()
                or not cv2.isContourConvex(world)
                or abs(cv2.contourArea(world)) < 1e-6
            ):
                raise ValueError("请输入有效且不共线的四角坐标")
            h, _ = cv2.findHomography(np.array(app.corners, np.float32), world, 0)
            if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
                raise ValueError("无法标定，请检查四角顺序和坐标")
        except (ValueError, cv2.error, OverflowError):
            app.message = "坐标无效：请填写全部 8 个数字，并检查四角顺序和面积。"
            self.status.set(app.message)
            return
        self.cancel_coordinates()
        app.calibrate(h)

    def apply_required(self):
        value = int(self.required.get())
        if not 1 <= value <= 60:
            raise ValueError("连续通过帧数必须为 1～60 的整数")
        self.app.required = value

    def reset(self):
        if self.app.unsaved and not messagebox.askyesno(
            "未保存结果", "重新标记将清空本段结果，是否继续？", parent=self.root
        ):
            return
        self.cancel_coordinates()
        if self.live:
            self.app.clean_frame = self.app.frame = self.app.latest_frame
        if self.plot_window is not None:
            self.plot_window.close()
        self._displayed_count = 0
        self.app.reset()
        self._prepare_live_preview()
        self.app.selection_stamp = self.cap.last_stamp

    def step(self, n):
        if self.live or self.eof or self.app.state not in ("CALIB", "POINTS"):
            return
        if (self.app.proposals or self.app.scan.selected) and not messagebox.askyesno(
            "切换起始帧", "切换帧后会重新扫描，需重新选择目标。继续吗？", parent=self.root
        ):
            return
        for _ in range(n):
            ok, frame = self.cap.read()
            if not ok:
                self.eof = True
                break
            self.app.selection_stamp = self.cap.last_stamp
            self.file_frame = self.cap.last_stamp.number
            self.app.frame = self.app.clean_frame = self.app.latest_frame = frame
        if self.app.state == "CALIB":
            self.app.init_corners()
        else:
            self.app.new_selection()

    def save(self, data_only=False):
        self.app.stop()
        if not self.app.records:
            raise ValueError("尚无数据，请先开始追踪。")
        folder = filedialog.askdirectory(title="选择保存目录", parent=self.root)
        if not folder:
            return
        app = self.app
        args = (
            app.frames,
            tuple(app.records),
            app.fps,
            Path(folder),
            app.initial_info(),
            tuple(app.diagnostics),
            app.before_failure,
            app.failure_frame,
        )
        self.saving = True
        self.save_progress = "正在保存 CSV…"
        self.status.set(self.save_progress)

        def work():
            try:
                result = export_bundle(
                    *args, progress=lambda text: setattr(self, "save_progress", text), data_only=data_only
                )
                self.results.put((True, result))
            except Exception as exc:
                log.exception("save failed")
                self.results.put((False, str(exc)))

        self.export_thread = threading.Thread(target=work, name="export", daemon=False)
        try:
            self.export_thread.start()
        except Exception:
            self.saving = False
            raise

    def save_tick(self):
        self.status.set(self.save_progress)
        try:
            ok, result = self.results.get_nowait()
        except queue.Empty:
            return
        self._paint_key = None
        self.saving = False
        if ok:
            self.app.saved = True
            self.app.message = "已保存：" + str(result[0].parent)
            messagebox.showinfo("保存完成", "\n".join(map(str, result)), parent=self.root)
        else:
            self.app.message = "保存未完成，测量记录已保留，可重试或只存数据。"
            messagebox.showerror("保存未完成", result, parent=self.root)

    def close(self):
        if self.closed:
            return
        if self.saving:
            messagebox.showinfo("正在保存", "请等待导出完成。", parent=self.root)
            return
        self.ui_ready.clear()
        try:
            with self.state_lock:
                if self.app.unsaved and not messagebox.askyesno(
                    "未保存结果", "本段尚未保存，确定关闭？", parent=self.root
                ):
                    return
                self.closed = True
                log.info("close requested frames=%d", self.app.frame_id)
                self.worker_stop.set()
                self.cap.stop_event.set()
        finally:
            self.ui_ready.set()
        if self.plot_window is not None:
            self.plot_window.close()
        self.root.after_cancel(self.tick_timer)
        self.root.after_cancel(self.fit_timer)
        self.status.set("正在停止读取与追踪…")
        for button in self.buttons.values():
            button.configure(state="disabled")
        self.deadline = time.perf_counter() + 3.0
        self.root.after(10, self.finish_close)

    def finish_close(self):
        if self.worker.is_alive() or (self.cap.thread.is_alive() and time.perf_counter() < self.deadline):
            self.root.after(30, self.finish_close)
            return
        self.shutdown()
        self.photo = None
        self.root.destroy()

    def shutdown(self):
        if getattr(self, "_shutdown", False):
            return
        self.worker_stop.set()
        self.ui_ready.set()
        self.cap.stop_event.set()
        try:
            self.worker.join()
        finally:
            self._capture_gc(False)
        if self.export_thread:
            self.export_thread.join()
        if self.discovery is not None:
            self.discovery.close()
        self.cap.release(timeout=0.0 if self.closed else 3.0)
        self.app.close(keep_journal=not self.closed)
        self._shutdown = True
        log.info("tracking window shutdown complete")

    def _readouts(self, rows):
        if rows == self._table_rows:
            return
        previous = len(self._table_rows)
        self._table_rows = rows
        if previous != len(rows):
            self.table.configure(height=max(2, min(5, len(rows))))
        for i in range(len(rows) + 1, previous + 1):
            self.table.delete(str(i))
        for i, row in enumerate(rows, 1):
            key = str(i)
            if self.table.exists(key):
                self.table.item(key, values=row)
            else:
                self.table.insert("", "end", iid=key, values=row, tags=(f"disc{(i - 1) % len(PALETTE)}",))
                self.table.selection_set(key)
                self.table.see(key)

    def _column_mode(self, select):
        if self.select_mode != select:
            self.select_mode = select
            headings = self.select_columns if select else self.measure_columns
            for col, title in zip(self.measure_columns, headings, strict=True):
                self.table.heading(col, text=title)

    def _buttons(self, state, n, ready, can_continue, camera_locked, count):
        key = (
            state,
            n,
            ready,
            can_continue,
            camera_locked,
            bool(count),
            self.coord_panel is not None,
            self.saving,
        )
        if key == self._button_key:
            return
        self._button_key = key
        select = state == "POINTS"
        standby = state in ("CALIB", "POINTS")
        can_choose = self.coord_panel is None and not self.saving
        for name, button in self.buttons.items():
            enabled = not self.saving and (can_choose or name in ("关闭", "重新标记"))
            if name.startswith("相机参数"):
                enabled &= state == "CALIB" and not camera_locked
            elif "前进" in name:
                enabled &= not self.live and not self.eof and standby
            elif name == "继续记录":
                enabled &= can_continue
            elif name == "暂停记录":
                enabled &= state == "RUN"
            elif name == "确认 / 开始标定":
                if select:
                    title = f"正式开始记录 · {n} 盘" if n else "请先点选目标"
                else:
                    title = {
                        "CALIB": "确认四角",
                        "RUN": "正在记录",
                        "STOP": "记录已暂停",
                        "END": "记录已结束",
                    }.get(state, "确认四角")
                button.configure(text=title)
                enabled &= state == "CALIB" or (select and ready)
            elif name in ("撤销", "重圈所选"):
                enabled &= select and n > 0
            elif name == "重扫候选（保留已选）":
                enabled &= select
            elif name in ("只存数据", "保存视频与数据"):
                enabled &= count > 0
            button.configure(state="normal" if enabled else "disabled")
        self.diff_spin.configure(state="normal" if standby and not self.saving else "disabled")
        self.spin.configure(state="normal" if not self.saving else "disabled")
        self.video_box.configure(state="disabled" if self.saving else "readonly")

    def _snapshot(self):
        app = self.app
        try:
            self.apply_required()
        except (ValueError, tk.TclError):
            pass
        app.storage_check()
        if self.live and app.state != "RUN" and not app.tracking_lost:
            ok, frame = self.cap.poll()
            if ok is False:
                app.state = "STOP"
                app.tracking_lost = True
                app.message = "视频连接中断，已有结果可保存。"
            elif ok:
                if frame.shape != app.clean_frame.shape:
                    raise ValueError("视频尺寸变化，请重启并标定。")
                app.preview(frame, self.cap.last_stamp, self.discovery)
        state = app.state
        n = len(app.proposals)
        count = app.frame_id
        key = (
            state,
            app.revision,
            app.video_mode,
            id(app.clean_frame),
            self.zoom.get(),
            len(app.outline),
            app.drawing,
            repr(app.corners),
            count,
        )
        image = None
        if key != self._paint_key:
            self._paint_key = key
            image = app.idle_image()
        rows = app.readings()
        timing = app.records[-1][0].timing if count else None
        status = (self.rate_text if state == "RUN" else "") + app.message
        if timing and timing.stamp.kind in ("mvs", "phone"):
            status += f"   ·   记录期间缺帧 {app.timeline.missing}"
        if state == "POINTS":
            tip = f"候选 {len(app.scan.discs)} 盘  ·  已选 {n} 盘"
            if self.live and n:
                tip = f"预跟随 {sum(not tr.lost for tr in app.proposals)} / {n} 盘  ·  未记录"
            if app.replace_index is not None:
                tip = f"重新圈选 {disc_label(app.replace_index + 1)} 盘"
            if n and self.live:
                caption = "已选后只在附近跟随。可再点已标出的盘；新盘进入时请点「重扫候选」。"
            else:
                caption = "逐个点击盘面选中，再点取消。漏检时从盘中心向外拖圆。正式记录时自动打开轨迹图。"
        elif state == "RUN" and not timing:
            tip = f"已选 {n} 盘  ·  等待第一帧"
            caption = "正式记录只包含点击之后的采样。"
        elif not timing:
            tip = f"候选 {len(app.scan.discs)} 盘  ·  预选 {len(app.scan.picks)} 盘"
            caption = "拖动四角标定。点击浅蓝色候选盘可预选，也可在标定后选择。"
        else:
            mode = "单盘局部" if n == 1 else f"共 {n} 盘"
            tip = f"{mode}   ·   {timing.elapsed:.4f} s   ·   段 {timing.segment}"
            basis = {
                "video_pts": "视频时间戳",
                "file_fps": "文件帧率估计",
                "device": "相机时间戳",
                "mvs_frame_rate": "硬件帧号 / 名义帧率",
                "phone_arrival": "手机到达时间",
                "host": "主机到达时间",
            }.get(timing.stamp.basis, timing.stamp.basis)
            caption = (
                f"{basis}   ·   位置为当前帧，速度延后 {app.diff_span // 2} 帧"
                "   ·   * 含估计或预测    — 暂无有效值   ·   P 轨迹图"
            )
        if app.state == "POINTS" and self.plot_window is not None:
            self.plot_window.close()
        if app.journal is not None and app.journal.failed:
            status += "   ·   临时位置备份不可用，请及时手动保存。"
        number = (
            timing.stamp.number
            if timing
            else (app.selection_stamp.number if app.selection_stamp else self.file_frame)
        )
        info = f"源帧 {number}   ·   已记录 {count} 帧\n名义帧率 {app.fps:.2f} fps   ·   单段上限 30 秒"
        can_continue = state == "STOP" and not app.tracking_lost and not self.eof and not app.full
        ready = any(not tr.lost for tr in app.proposals) and app.replace_index is None and not app.drawing
        return (
            image,
            rows,
            status,
            tip,
            caption,
            info,
            (state, n, ready, can_continue, app.camera_locked, count),
        )

    def _paint(self, image):
        # 原图仍归追踪与录像使用。只更新一个 Tk 位图，尺寸变化时才重建图元、滚动范围。
        self.view.set_percent(self.zoom.get())
        shown = self.view.render(image)
        size = self.view.shown_size
        resized = self._photo_size != size
        if ImageTk is not None:
            rgb = Image.frombytes("RGB", size, np.ascontiguousarray(shown), "raw", "BGR")
            if not resized:
                self.photo.paste(rgb)
                return
            photo = ImageTk.PhotoImage(rgb, master=self.root)
        else:
            rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
            header = f"P6\n{size[0]} {size[1]}\n255\n".encode()
            photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM", master=self.root)
        self.canvas.itemconfigure(self.item, image=photo)
        self.photo = photo
        if resized:
            self._photo_size = size
            self.canvas.configure(scrollregion=(0, 0, *size))

    def _record_ui_cost(self, running, started, painted, plotting):
        if not running:
            self._ui_start = None
            self._ui_times.clear()
            return
        if self._ui_start is None:
            self._ui_start = started
        end = time.perf_counter()
        self._ui_times.append((painted, end - plotting, end - started))
        if end - self._ui_start >= 2.0:
            n = len(self._ui_times)
            p95 = [
                sorted(series)[int(0.95 * (n - 1))] * 1000 for series in zip(*self._ui_times, strict=True)
            ]
            log.info(
                "displayed=%d ui_hz=%.1f plot=%s paint_p95_ms=%.2f plot_p95_ms=%.2f ui_p95_ms=%.2f",
                self._displayed_count,
                n / (end - self._ui_start),
                self.plot_window is not None,
                *p95,
            )
            self._ui_times.clear()
            self._ui_start = end

    def _defer_preview(self, now):
        # 只让正在积压的高速实时源少搬运一次界面位图，不消耗/丢弃任何采集帧。
        # 录像、位置记录始终逐帧进行，下一次预览和曲线会一起推进到同一帧。
        if not self.live or self.app.state != "RUN" or self.app.fps < 100:
            return False
        queued = self.cap.queue.qsize()
        # 只计算等待编码的帧，不把工作线程正在正常处理的几帧当作积压。
        store = self.app.frames
        if store is not None:
            queued = max(queued, store.pending - store.workers)
        if queued < 3:
            return False
        return now - self._last_preview < (0.08 if queued >= 7 else 0.05)

    def tick(self):
        started = time.perf_counter()
        if self.closed:
            return
        try:
            if self.saving:
                self._buttons(
                    self.app.state, len(self.app.proposals), False, False, True, self.app.frame_id
                )
                self.save_tick()
                return
            if self._defer_preview(started):
                return
            self.ui_ready.clear()
            try:
                if not self.state_lock.acquire(timeout=0.012):
                    return
                try:
                    image, rows, status, tip, caption, info, buttons = self._snapshot()
                finally:
                    self.state_lock.release()
            finally:
                self.ui_ready.set()
            if buttons[0] != "RUN":
                # 自动到时、断流和全盘丢失不经过按钮回调。
                self._capture_gc(False)
            self._last_preview = started
            paint_start = time.perf_counter()
            if image is not None:
                self._paint(image)
            painted = time.perf_counter() - paint_start
            self._column_mode(buttons[0] == "POINTS")
            self._readouts(rows)
            self.status.set(status)
            self.selection_tip.set(tip)
            self.caption.set(caption)
            self.info.set(info)
            self._buttons(*buttons)
            self._displayed_count = buttons[-1]
            plotting = time.perf_counter()
            self.refresh_plot(self._displayed_count)
            self._record_ui_cost(buttons[0] == "RUN", started, painted, plotting)
        except Exception as exc:
            log.exception("preview failure")
            with self.state_lock:
                self.app.state = "STOP"
                self.app.tracking_lost = True
                self.app.message = "界面或采集错误：" + str(exc)
                self.status.set(self.app.message)
            self._capture_gc(False)
        finally:
            if not self.closed:
                # Tk 的 after 可能晚醒十几毫秒。使用连续的显示时刻，不让每次迟到都
                # 叠加到下一帧。拖窗、保存等长停顿只刷新最新图，不补播过期的 UI 帧。
                period = 1 / 30
                if started - self._next_preview >= period:
                    self._next_preview = started
                self._next_preview += period
                delay = max(1, round((self._next_preview - time.perf_counter()) * 1000))
                self.tick_timer = self.root.after(delay, self.tick)
