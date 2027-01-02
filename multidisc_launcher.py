"""多盘追踪启动器。与 multidisc_tracker.py 放在同一目录。"""

import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from colliding import VERSION
from colliding.diagnostics import (
    log,
    logged_process_args,
    record_exit,
    session_path,
    start_session,
    tk_error,
)

HERE = Path(__file__).resolve().parent


def runtime():
    """验证实际启动子进程所用的解释器，包括 OpenCV 二进制依赖和 Tk。"""
    import shutil

    candidates = [
        HERE / ".venv/Scripts/python.exe",
        sys.executable,
        HERE / "venv/Scripts/python.exe",
        shutil.which("python"),
    ]
    check = (
        "import sys;assert sys.maxsize>2**32;import av,cv2,numpy,tkinter as tk;"
        "r=tk.Tk();r.withdraw();r.destroy()"
    )
    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        exe = Path(candidate)
        if (
            exe in seen
            or not exe.is_file()
            or "WindowsApps" in exe.parts
            and exe == Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/WindowsApps/python.exe"
        ):
            continue
        seen.add(exe)
        env = os.environ.copy()
        for name in ("PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__"):
            env.pop(name, None)
        if exe != Path(sys.executable):
            for name in ("TCL_LIBRARY", "TK_LIBRARY"):
                env.pop(name, None)
        try:
            result = subprocess.run(
                [str(exe), "-B", "-c", check],
                env=env,
                cwd=HERE,
                timeout=12,
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return str(exe), env
    raise RuntimeError(
        "没有找到可同时运行 OpenCV、NumPy、PyAV 和 Tk 的 64 位 Python。\n请检查项目虚拟环境，或运行 setup.ps1 安装依赖。"
    )


def bootstrap():
    try:
        exe, env = runtime()
        args = [exe, "-B", str(Path(__file__).resolve()), "--ready", *sys.argv[1:]]
        return subprocess.call(args, env=env, cwd=HERE)
    except Exception as exc:
        if os.name == "nt":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, str(exc), "启动器环境检查失败", 16)
        else:
            print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    if sys.argv[1:2] != ["--ready"]:
        sys.exit(bootstrap())
    del sys.argv[1]
    start_session("tracker" if sys.argv[1:2] == ["--launch"] else "launcher")


# 双击时的默认解释器可能未带 Tk。先选定并进入项目环境，再导入界面模块。
import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402

TRACK = HERE / "multidisc_tracker.py"
LEGACY = HERE / "追踪启动器配置" / "上次实验.json"
PREVIOUS = LEGACY.with_name("上次四角标定.json")
DEFAULT = LEGACY.with_name("多盘版.json")
KINDS = ("海康 MVS USB", "本地视频", "普通摄像头", "网络摄像头")
GROUPS = {"corners": (4, 2, "四角像素位置"), "world": (4, 2, "实际坐标")}
GAIN = ("关闭", "一次", "连续")
UNITS = ("mm", "cm", "m", "px")


def defaults():
    return dict(
        kind=KINDS[0],
        source="",
        start=1,
        required=3,
        span=10,
        corners=[],
        world=[],
        unit="mm",
        grid_enabled=False,
        grid_pitch_mm=3.0,
        grid_preserve_pitch=False,
        size=[],
        camera=True,
        limit=True,
        hz=150.0,
        exposure=5000.0,
        gain=0.0,
        auto=GAIN[0],
    )


def save(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        tmp = Path(f.name)
        json.dump(cfg, f, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("请选择启动器保存的配置文件")
    cfg = defaults()
    cfg.update({k: data[k] for k in cfg if k in data})
    # 旧版总开关关闭时，自动模式从未被应用。优先使用填写的手动值。
    if not cfg["camera"]:
        cfg["auto"] = GAIN[0]
    cfg["camera"] = True
    for k, (n, m, label) in GROUPS.items():
        if cfg[k] and (len(cfg[k]) != n or any(len(row) != m for row in cfg[k])):
            raise ValueError(label + "格式错误")
    return cfg


def validate(c, auto=False):
    if c.get("unit", "mm") not in UNITS:
        raise ValueError("坐标单位应为 mm、cm、m 或 px")
    if not all(isinstance(c.get(k, False), bool) for k in ("grid_enabled", "grid_preserve_pitch")):
        raise ValueError("请检查空桌孔阵校正设置")
    if c.get("grid_enabled"):
        if c.get("unit") == "px":
            raise ValueError("孔阵校正请选择 mm、cm 或 m；仅用四角时可用 px。")
        pitch = c.get("grid_pitch_mm", 3.0)
        if type(pitch) not in (int, float) or not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("孔中心距请输入大于零的毫米数。")
    for k, (_, _, label) in GROUPS.items():
        if not c[k]:
            if auto:
                raise ValueError("复用标定缺少" + label + "，请先用“打开画面标定四角”完成一次标定。")
            continue
        if not all(math.isfinite(x) for row in c[k] for x in row):
            raise ValueError(label + "存在无效数字")
        if k != "world" and any(min(row[:2]) < 0 for row in c[k]):
            raise ValueError("像素位置不能为负数")
    if not (1 <= c["required"] <= 60 and 2 <= c["span"] <= 120 and c["span"] % 2 == 0):
        raise ValueError("恢复帧数为 1～60，差分跨度为 2～120 的偶数")
    if c["start"] < 1:
        raise ValueError("起始帧从 1 开始")
    src = c["source"]
    if c["kind"] == KINDS[2] and not src.isdecimal():
        raise ValueError("请输入摄像头编号，例如 0")
    if c["kind"] == KINDS[3]:
        u = urlsplit(src)
        if (
            u.scheme not in ("http", "https", "rtsp", "rtsps")
            or not u.hostname
            or u.username is not None
            or u.query
            or u.fragment
        ):
            raise ValueError("请输入不含账号、密码或查询参数的 HTTP(S) 或 RTSP(S) 地址")
    if c["kind"] == KINDS[0]:
        if not (2 <= c["hz"] <= 100000 and 0 < c["exposure"] <= 500000 and 0 <= c["gain"] < 1000):
            raise ValueError("相机参数无效，请检查帧率、曝光和增益")


def source(c):
    s = c["source"]
    if c["kind"] == KINDS[0]:
        return "mvs://" + s
    return int(s) if c["kind"] == KINDS[2] else s


def load_tracker():
    if not TRACK.is_file():
        raise FileNotFoundError("请将启动器与 " + TRACK.name + " 放在一起")
    spec = importlib.util.spec_from_file_location(TRACK.stem, TRACK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def window_type(t):
    class Experiment(t.TrackerWindow):
        def prepare(self, c, path, start, auto):
            self.cfg = c
            self.profile = path
            self.file_frame = start
            self.app.unit = c.get("unit", "mm")
            self.grid_enabled.set(c.get("grid_enabled", False))
            self.grid_pitch.set(str(c.get("grid_pitch_mm", 3.0)))
            self.grid_preserve.set(c.get("grid_preserve_pitch", False))
            self.required.set(str(c["required"]))
            self.diff_value.set(str(c["span"]))
            self.app.corners = [list(row) for row in c["corners"]]
            self.root.title(
                f"视频追踪 v{VERSION} · 录制后修正 · " + path.stem + "  " + getattr(t, "calibration_info", "")
            )
            # 点选只预跟随，正式记录只留匹配结果，保存时再计算运动量。
            self.action(self.apply_corners)

        def apply_corners(self):
            super().confirm()
            for pair, row in zip(self.entries, self.cfg["world"], strict=True):
                for entry, value in zip(pair, row, strict=True):
                    entry.insert(0, str(value))
            super().accept_coordinates()

    return Experiment


class Picker:
    names = ("左上", "右上", "右下", "左下")

    def __init__(self, root, t, first, c, path):
        self.root, self.t, self.image, self.c, self.path = root, t, first, c, path
        self.empty_first = c.get("grid_enabled", False)
        self.scan = t.FrameScan(first, discover=not self.empty_first)
        self.marked = first if self.empty_first else self.scan.draw(first.copy())
        self.h, self.w = first.shape[:2]
        self.go = False
        self.drag = None
        self.pts = []
        bad = (c["size"] and c["size"] != [self.w, self.h]) or any(
            x >= self.w or y >= self.h for x, y in c["corners"]
        )
        if not bad and c["corners"]:
            self.pts = [list(p) for p in c["corners"]]
        title = "① 四角标定" if self.empty_first else "四角标定与选盘"
        root.title(title + "  ·  " + path.stem + "  " + getattr(t, "calibration_info", ""))
        root.geometry(
            f"{min(1360, root.winfo_screenwidth() - 60)}x{min(850, root.winfo_screenheight() - 100)}"
        )
        side = ttk.Frame(root, padding=12)
        side.pack(side="right", fill="y")
        self.prompt = tk.StringVar()
        ttk.Label(
            side, textvariable=self.prompt, font=("Microsoft YaHei UI", 13, "bold"), foreground="#175993"
        ).pack(anchor="w")
        ttk.Label(side, text="左上 → 右上 → 右下 → 左下。", padding=(0, 6)).pack(anchor="w")

        def row(buttons):
            b = ttk.Frame(side)
            b.pack(fill="x", pady=3)
            for title, fn in buttons:
                ttk.Button(b, text=title, command=fn, width=9).pack(side="left", expand=True, fill="x")

        row([("撤销一点", self.undo), ("全部重选", lambda: self.clear(0))])
        ttk.Separator(side).pack(fill="x", pady=8)
        ttk.Label(
            side, text=f"实际坐标（{c.get('unit', 'mm')}）", font=("Microsoft YaHei UI", 11, "bold")
        ).pack(anchor="w")
        grid = ttk.Frame(side)
        grid.pack(fill="x", pady=4)
        self.world = []
        for j, title in enumerate(("位置", "X", "Y")):
            ttk.Label(grid, text=title).grid(row=0, column=j)
        for i in range(4):
            ttk.Label(grid, text=self.names[i]).grid(row=i + 1, column=0, padx=4)
            pair = []
            for j in range(2):
                e = ttk.Entry(grid, width=11)
                e.grid(row=i + 1, column=j + 1, padx=3, pady=3)
                if c["world"]:
                    e.insert(0, str(c["world"][i][j]))
                pair.append(e)
            self.world.append(pair)
        self.candidate_text = tk.StringVar(
            value="下一步：空桌孔阵校正" if self.empty_first else f"候选 {len(self.scan.discs)} 盘  ·  预选 0 盘"
        )
        ttk.Label(side, textvariable=self.candidate_text, foreground="#175993").pack(pady=(6, 2))
        ttk.Label(
            side,
            text=("先标定四角。请移走圆盘、手和量具，空桌校正通过后再放盘点选。"
                  if self.empty_first else "点浅蓝 ? 盘预选，可多选。按 Shift 点重叠角点。也可在下一步点选或从盘中心向外拖圆。"),
            wraplength=228,
        ).pack(pady=5)
        row(
            [
                ("适应窗口", self.fit),
                ("放大", lambda: self.zoom(1.4)),
                ("缩小", lambda: self.zoom(1 / 1.4)),
            ]
        )
        self.note = tk.StringVar(
            value="分辨率已变化，请重新点选。" if bad else "画面已固定。右键可撤销上一点。"
        )
        ttk.Label(side, textvariable=self.note, foreground="#485e79", wraplength=238).pack(
            anchor="w", pady=6
        )
        next_step = "保存四角，校正空桌" if self.empty_first else "保存四角，核对目标"
        ttk.Button(side, text=next_step, command=lambda: self.finish(True)).pack(
            fill="x", pady=4, ipady=5
        )
        ttk.Button(side, text="仅保存标定，返回启动器", command=lambda: self.finish(False)).pack(fill="x")
        holder = ttk.Frame(root)
        holder.pack(fill="both", expand=True)
        self.cv = tk.Canvas(holder, bg="#101928", highlightthickness=0, cursor="crosshair")
        for axis, edge, fill in [("x", "bottom", "x"), ("y", "right", "y")]:
            bar = ttk.Scrollbar(
                holder,
                orient="horizontal" if axis == "x" else "vertical",
                command=getattr(self.cv, axis + "view"),
            )
            bar.pack(side=edge, fill=fill)
            self.cv.configure(**{axis + "scrollcommand": bar.set})
        self.cv.pack(fill="both", expand=True)
        self.cv.bind("<Button-1>", self.down)
        self.cv.bind("<B1-Motion>", self.move)
        self.cv.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        self.cv.bind("<Button-3>", lambda e: self.undo())
        self.scale = 1
        self.sx = self.sy = 1
        self.photo = None
        self.cv.bind("<Configure>", self.initial_fit)
        self.live_timer = None

    def preview(self, cap, discovery):
        """左侧预选跟随当前帧，独立保留四角和用户输入，不覆盖拖动位置。"""
        try:
            ok, frame = cap.poll()
            if ok is False:
                raise RuntimeError("标定时视频源已断开。")
            if ok:
                if frame.shape != self.image.shape:
                    raise ValueError("视频尺寸变化，请重新标定。")
                self.image = frame
                if self.empty_first:
                    self.scan.frame = self.marked = frame
                else:
                    self.scan.advance(frame, required=self.c["required"], discovery=discovery)
                    self.marked = self.scan.draw(frame.copy())
                    self.candidate_text.set(
                        f"候选 {len(self.scan.discs)} 盘  ·  预选 {len(self.scan.picks)} 盘"
                    )
                if self.photo is not None:
                    self.zoom(1)
        except Exception as exc:
            log.exception("live calibration preview")
            self.note.set("预览停止：" + str(exc))
            return
        self.live_timer = self.root.after(25, self.preview, cap, discovery)

    def initial_fit(self, e):
        if e.width > 10 and e.height > 10 and self.photo is None:
            self.fit()

    def fit(self):
        self.scale = min(1, (self.cv.winfo_width() - 2) / self.w, (self.cv.winfo_height() - 2) / self.h)
        self.zoom(1)

    def zoom(self, factor):
        self.scale = min(4, max(0.01, min(self.scale * factor, 5000 / max(self.w, self.h))))
        w, h = max(1, round(self.w * self.scale)), max(1, round(self.h * self.scale))
        self.sx, self.sy = w / self.w, h / self.h
        cv = self.t.cv2
        rgb = cv.cvtColor(cv.resize(self.marked, (w, h)), cv.COLOR_BGR2RGB)
        self.photo = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes(), format="PPM")
        self.cv.delete("all")
        self.cv.create_image(0, 0, image=self.photo, anchor="nw")
        self.cv.configure(scrollregion=(0, 0, w, h))
        self.draw()

    def draw(self):
        cv = self.cv
        cv.delete("mark")
        n = len(self.pts)
        self.prompt.set(f"{n + 1}/4  请点选 {self.names[n]}" if n < 4 else "4/4  请核对标定")
        coords = [((x + 0.5) * self.sx - 0.5, (y + 0.5) * self.sy - 0.5) for x, y in self.pts]
        color = "#54ddff"
        if n > 1:
            cv.create_line(*(coords + coords[:1] if n == 4 else coords), fill=color, width=2, tags="mark")
        for i, (x, y) in enumerate(coords):
            r = 5
            cv.create_oval(x - r, y - r, x + r, y + r, outline=color, width=2, tags="mark")
            cv.create_line(x - 4, y, x + 4, y, fill=color, tags="mark")
            cv.create_line(x, y - 4, x, y + 4, fill=color, tags="mark")
            cv.create_text(
                x + 8,
                y + 9,
                anchor="nw",
                text=self.names[i],
                fill=color,
                font=("Microsoft YaHei UI", 11, "bold"),
                tags="mark",
            )

    def pos(self, e):
        x, y = self.cv.canvasx(e.x), self.cv.canvasy(e.y)
        if 0 <= x < self.w * self.sx and 0 <= y < self.h * self.sy:
            return [
                max(0, min(n - 1, (p + 0.5) / s - 0.5))
                for p, s, n in [(x, self.sx, self.w), (y, self.sy, self.h)]
            ]

    def down(self, e):
        if self.photo is None:
            return
        p = self.pos(e)
        if p is None:
            return
        ds = [math.hypot((x - p[0]) * self.sx, (y - p[1]) * self.sy) for x, y in self.pts]
        if ds and min(ds) < 7:
            self.drag = ds.index(min(ds))
        elif not self.empty_first and not (e.state & 1) and (index := self.scan.hit(p)) is not None:
            self.scan.toggle(index)
            self.candidate_text.set(f"候选 {len(self.scan.discs)} 盘  ·  预选 {len(self.scan.picks)} 盘")
            self.marked = self.scan.draw(self.image.copy())
            self.zoom(1)
            return
        elif len(self.pts) < 4:
            self.drag = len(self.pts)
            self.pts.append(p)
        else:
            return
        self.draw()

    def move(self, e):
        p = self.pos(e)
        if self.drag is not None and p is not None:
            self.pts[self.drag] = p
            self.draw()

    def clear(self, n):
        self.drag = None
        del self.pts[n:]
        self.draw()

    def undo(self):
        self.clear(max(0, len(self.pts) - 1))

    def finish(self, go):
        try:
            if len(self.pts) != 4:
                raise ValueError("请先点完四角。")
            world = [[float(e.get()) for e in pair] for pair in self.world]
            for group in (self.pts, world):
                arr = self.t.np.array(group, self.t.np.float32)
                if (
                    not self.t.np.isfinite(arr).all()
                    or not self.t.cv2.isContourConvex(arr)
                    or abs(self.t.cv2.contourArea(arr)) < 1e-6
                ):
                    raise ValueError("请检查四角顺序、实际坐标以及四角是否共线。")
            updated = dict(self.c, corners=self.pts, world=world, size=[self.w, self.h])
            validate(updated, True)
            save(self.path, updated)
            self.c.update(updated)
            self.go = go
            self.root.quit()
        except ValueError as e:
            self.note.set("请填完四角实际坐标，仅输入数字。" if "float" in str(e) else str(e))
        except Exception as e:
            self.note.set(str(e))


def pick(t, first, c, path, cap=None):
    root = tk.Tk()
    root.report_callback_exception = tk_error
    discovery = t.LiveDiscovery() if cap is not None and not c.get("grid_enabled") else None
    picker = None
    try:
        picker = Picker(root, t, first, c, path)
        if cap is not None:
            picker.note.set("实时预览，不记录。" if picker.empty_first else "实时预选，不记录。点选各盘后可继续标定。")
            picker.live_timer = root.after(10, picker.preview, cap, discovery)
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.mainloop()
        return picker.scan if picker.go else None
    finally:
        if picker is not None and picker.live_timer is not None:
            root.after_cancel(picker.live_timer)
        if discovery is not None:
            discovery.close()
        root.destroy()


def global_camera(cap, c):
    import time

    mode = GAIN.index(c["auto"])
    cap.configure(
        dict(
            limit=c["limit"],
            AcquisitionFrameRate=c["hz"],
            ExposureTime=c["exposure"],
            ExposureAuto=0,
            GainAuto=mode,
            Gain=c["gain"],
        )
    )
    # MVS 在连接时已开始取流，排除写参数前排队及曝光中的图像。
    if hasattr(cap.cam, "MV_CC_ClearImageBuffer"):
        cap.check(cap.cam.MV_CC_ClearImageBuffer(), "清空旧帧")
    start = time.monotonic()
    stable = 0
    prev = None
    for i in range(240):
        ok, _ = cap.read()
        if not ok:
            raise RuntimeError("等待相机参数生效时取帧失败")
        actual = cap.settings()
        gain = actual["Gain"]
        stable = stable + 1 if prev is not None and abs(gain - prev) < 0.08 else 0
        prev = gain
        elapsed = time.monotonic() - start
        if i >= 4 and (
            not mode
            or (mode == 1 and actual["GainAuto"] == 0)
            or (mode == 2 and ((stable >= 4 and elapsed >= 0.25) or elapsed >= 1.2))
        ):
            break
        if elapsed >= 4:
            break
    if mode == 1 and actual["GainAuto"] != 0:
        raise RuntimeError("单次自动增益尚未完成，请重试或改用固定增益。")
    if (
        actual["ExposureAuto"] != 0
        or actual["limit"] != c["limit"]
        or actual["GainAuto"] != (2 if mode == 2 else 0)
    ):
        raise RuntimeError("相机模式未生效，请检查 MVS 参数。")
    if mode == 0 and abs(gain - c["gain"]) > 0.2:
        raise RuntimeError(f"增益未生效：请求 {c['gain']} dB，读回 {gain:.2f} dB")
    cap.fps = actual["ResultingFrameRate"]
    cap.missed = 0
    cap.last_id = None
    return f"标定帧  {cap.fps:.2f} Hz  ·  {actual['ExposureTime']:.0f} μs  ·  {gain:.2f} dB（{('固定', '单次', '连续')[mode]}）"


def launch(path, auto):
    c = read(path)
    validate(c, auto)
    t = load_tracker()
    cv = t.cv2
    cv.setNumThreads(2)
    log.info(
        "launch cv2=%s numpy=%s source_type=%s span=%d",
        cv.__version__,
        t.np.__version__,
        c["kind"],
        c["span"],
    )
    src = source(c)
    live = t.is_live_source(src)
    cap = t.open_source(src)
    win = None
    try:
        if not cap.isOpened():
            raise ValueError("无法打开视频来源")
        if isinstance(cap, t.MvsCamera):
            t.calibration_info = global_camera(cap, c)
        start = 1 if live else c["start"]
        if start > 1:
            if (
                not cap.set(cv.CAP_PROP_POS_FRAMES, start - 1)
                or abs(cap.get(cv.CAP_PROP_POS_FRAMES) - (start - 1)) > 0.5
            ):
                raise ValueError("无法定位到指定起始帧")
        ok, first = cap.read(timeout=6) if isinstance(cap, t.PhoneCamera) else cap.read()
        if not ok or first is None:
            raise ValueError("读帧失败，请检查视频来源和起始帧")
        fps = cap.get(cv.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 1:
            fps = t.FPS_FALLBACK
        cap = t.PrefetchCapture(cap, live=live, fps=fps, start=start)
        h, w = first.shape[:2]
        scan = None
        if (
            not auto
            or (c["size"] and c["size"] != [w, h])
            or any(x >= w or y >= h for x, y in c["corners"])
        ):
            scan = pick(t, first, c, path, cap if live else None)
            if scan is None:
                return
            gc.collect()
            # 候选和最新预选位姿必须与同一张原图一起交给追踪窗口。
            first = scan.frame
        elif c.get("grid_enabled"):
            scan = t.FrameScan(first, discover=False)
        win = window_type(t)(cap, first, fps, live, scan=scan)
        win.prepare(c, path, start, True)
        win.root.mainloop()
    finally:
        if win is not None:
            win.shutdown()
            del win
            gc.collect()
        else:
            cap.release()


class Launcher:
    def __init__(self, root):
        self.root = root
        root.title(f"二维碰撞 · 多盘追踪启动器 v{VERSION} · 录制后修正")
        root.resizable(False, False)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", padding=(10, 6))
        style.configure("Run.TButton", background="#1964bc", foreground="white")
        style.map("Run.TButton", background=[("active", "#144880")])
        box = ttk.Frame(root, padding=16)
        box.pack()
        self.note = tk.StringVar()
        self.vars = {
            k: (tk.BooleanVar() if isinstance(v, bool) else tk.StringVar())
            for k, v in defaults().items()
            if k not in GROUPS
        }

        def label(p, s, r, col, span=1):
            ttk.Label(p, text=s).grid(row=r, column=col, columnspan=span, sticky="w", padx=5, pady=4)

        def entry(p, k, r, col, width=10, span=1):
            ttk.Entry(p, textvariable=self.vars[k], width=width).grid(
                row=r, column=col, columnspan=span, sticky="ew", padx=5, pady=4
            )

        def btn(p, title, fn, col, r=0, style="TButton"):
            button = ttk.Button(p, text=title, command=fn, style=style)
            button.grid(row=r, column=col, padx=3, pady=4)
            return button

        bar = ttk.Frame(box)
        bar.pack(fill="x")
        ttk.Label(bar, text="实验配置", font=("Microsoft YaHei UI", 15, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        bar.columnconfigure(0, weight=1)
        btn(bar, "新建", self.new, 1)
        btn(bar, "打开配置", self.open, 2)
        btn(bar, "另存为", lambda: self.store(True), 3)
        btn(bar, "保存", self.store, 4)
        self.title = tk.StringVar()
        ttk.Label(box, textvariable=self.title, foreground="#355779", wraplength=700).pack(
            anchor="w", pady=4
        )
        panel = ttk.LabelFrame(box, text="视频来源与追踪参数", padding=6)
        panel.pack(fill="x")
        kind = ttk.Combobox(
            panel, textvariable=self.vars["kind"], values=KINDS, width=15, state="readonly"
        )
        kind.grid(row=0, column=0, columnspan=2, padx=4)
        kind.bind("<<ComboboxSelected>>", self.change)
        entry(panel, "source", 0, 2, 36, 3)
        btn(panel, "选择视频", self.browse, 5)
        panel.columnconfigure(4, weight=1)
        for i, (key, title) in enumerate(
            [("start", "视频起始帧"), ("required", "恢复帧数"), ("span", "差分跨度 N")]
        ):
            label(panel, title, 1, i * 2)
            entry(panel, key, 1, i * 2 + 1, 7)
        self.hint = tk.StringVar()
        ttk.Label(panel, textvariable=self.hint, foreground="#355779").grid(
            row=2, column=0, columnspan=6, sticky="w", padx=5
        )
        nb = ttk.Notebook(box)
        nb.pack(fill="x", pady=10)
        geom = ttk.Frame(nb, padding=8)
        cam = ttk.Frame(nb, padding=10)
        nb.add(geom, text="  四角标定与空桌校正  ")
        nb.add(cam, text="  MVS 相机参数  ")
        self.summary = tk.StringVar()
        summary = ttk.Frame(geom)
        summary.pack(fill="x", pady=6)
        ttk.Label(summary, textvariable=self.summary, foreground="#175993").pack(side="left")
        ttk.Combobox(
            summary, textvariable=self.vars["unit"], values=UNITS, state="readonly", width=5
        ).pack(side="right")
        ttk.Label(summary, text="坐标单位  ").pack(side="right")
        ttk.Label(geom, text="① 按左上、右上、右下、左下点选四角。相机或桌面移动后需重新标定。").pack(anchor="w")
        grid = ttk.LabelFrame(geom, text="② 空桌孔阵校正", padding=6)
        grid.pack(fill="x", pady=5)
        ttk.Checkbutton(grid, text="启用", variable=self.vars["grid_enabled"]).grid(row=0, column=0, sticky="w")
        ttk.Label(grid, text="孔中心距 (mm)").grid(row=0, column=1, padx=6)
        self.pitch_field = ttk.Entry(grid, width=6, textvariable=self.vars["grid_pitch_mm"])
        self.pitch_field.grid(row=0, column=2)
        self.preserve_field = ttk.Checkbutton(
            grid, text="按孔距保长（不强制对齐四角）", variable=self.vars["grid_preserve_pitch"]
        )
        self.preserve_field.grid(row=0, column=3, padx=8)
        ttk.Label(grid, text="启用后每次都要先测空桌，校正通过才能选盘。普通桌面不勾选，仅用四角。",
                  foreground="#355779").grid(row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(geom, text="③ 放盘并点选。录制时只追踪；测过空桌后，保存两份表，视频用孔阵修正。").pack(anchor="w")
        label(cam, "全局设置：标定图、自动启动和追踪共用相机参数。", 0, 0, 4)
        ttk.Checkbutton(cam, text="启用帧率限制", variable=self.vars["limit"]).grid(
            row=1, column=0, sticky="w"
        )
        for i, (k, title) in enumerate(
            [("hz", "采集帧率 (Hz)"), ("exposure", "曝光 (μs)"), ("gain", "增益 (dB)")]
        ):
            label(cam, title, i + 2, 0)
            field = ttk.Entry(cam, textvariable=self.vars[k], width=10)
            field.grid(row=i + 2, column=1, padx=5, pady=4)
            if k == "gain":
                self.gain_field = field
            if k == "hz":
                self.hz_field = field
        label(cam, "自动增益", 2, 2)
        ttk.Combobox(cam, textvariable=self.vars["auto"], values=GAIN, state="readonly", width=10).grid(
            row=2, column=3
        )

        def sync(*args):
            state = "normal" if self.vars["grid_enabled"].get() else "disabled"
            self.pitch_field.configure(state=state)
            self.preserve_field.configure(state=state)
            self.reuse_button.configure(text="复用四角，校正空桌" if state == "normal" else "复用四角，自动扫描")
            self.gain_field.configure(
                state="normal" if self.vars["auto"].get() == GAIN[0] else "disabled"
            )
            self.hz_field.configure(state="normal" if self.vars["limit"].get() else "disabled")

        for key in ("auto", "limit", "grid_enabled"):
            self.vars[key].trace_add("write", sync)
        label(cam, "固定增益请选择“关闭”；“连续”会随光线自动调节。", 5, 0, 4)
        foot = ttk.Frame(box)
        foot.pack(fill="x")
        foot.columnconfigure(0, weight=1)
        ttk.Label(foot, textvariable=self.note, wraplength=380, foreground="#175993").grid(
            row=0, column=0, sticky="w"
        )
        btn(foot, "打开画面标定四角", lambda: self.run(False), 1)
        self.reuse_button = btn(foot, "复用四角，自动扫描", lambda: self.run(True), 2, style="Run.TButton")
        self.path = DEFAULT
        self.fill(defaults())
        if DEFAULT.exists():
            self.load(DEFAULT)
        elif PREVIOUS.exists() or LEGACY.exists():
            try:
                self.fill(read(PREVIOUS if PREVIOUS.exists() else LEGACY))
            except Exception as exc:
                self.note.set(str(exc))

    def new(self):
        path = filedialog.asksaveasfilename(
            title="新建实验配置", defaultextension=".json", filetypes=[("实验配置", "*.json")]
        )
        if path and Path(path).suffix.lower() == ".json":
            self.path = Path(path)
            self.fill(defaults())

    def change(self, event=None):
        i = KINDS.index(self.vars["kind"].get())
        self.hint.set(
            (
                "序列号可留空，默认自动选择唯一相机。",
                "选择视频文件，起始帧从 1 开始。",
                "输入摄像头编号，例如 0。",
                "输入不含密码的网址。手机登录信息在原控制台中输入。",
            )[i]
        )
        if event:
            self.vars["source"].set("0" if i == 2 else "")

    def fill(self, c):
        for k, v in self.vars.items():
            if k != "size":
                v.set(c[k])
        self.geometry = {k: c[k] for k in (*GROUPS, "size")}
        self.summary.set(
            "已保存四角。复用前请核对相机位置。"
            if all(c[k] for k in GROUPS)
            else "尚未完成标定，无需输入像素。"
        )
        self.title.set(str(self.path))
        self.change()
        self.note.set("位置发生变化时请先预览校准。")

    def browse(self):
        path = filedialog.askopenfilename(title="选择实验视频")
        if path:
            self.vars["kind"].set(KINDS[1])
            self.change()
            self.vars["source"].set(path)

    def collect(self, auto=False):
        c = defaults()
        try:
            for k, v in self.vars.items():
                if k == "size":
                    continue
                raw = v.get()
                if isinstance(raw, str):
                    raw = raw.strip()
                if k == "grid_pitch_mm" and not raw and not self.vars["grid_enabled"].get():
                    continue
                c[k] = type(c[k])(raw)
            c["source"] = c["source"].strip('"')
            c.update(self.geometry)
        except ValueError as exc:
            raise ValueError("请检查数字格式。") from exc
        validate(c, auto)
        return c

    def load(self, path):
        try:
            c = read(path)
            validate(c)
            self.path = path
            self.fill(c)
        except Exception as e:
            messagebox.showerror("读取失败", str(e))

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("实验配置", "*.json")])
        if path:
            self.load(Path(path))

    def store(self, choose=False, auto=False, launching=False):
        try:
            c = self.collect(auto)
            if launching and c["kind"] == KINDS[1] and not Path(c["source"]).is_file():
                raise ValueError("请选择有效的视频文件")
            path = self.path
            if choose:
                raw = filedialog.asksaveasfilename(
                    defaultextension=".json", filetypes=[("实验配置", "*.json")]
                )
                if not raw:
                    return False
                path = Path(raw)
            if path.suffix.lower() != ".json":
                raise ValueError("配置扩展名必须是 .json")
            save(path, c)
            self.path = path
            self.title.set(str(path))
            if path != DEFAULT:
                save(DEFAULT, c)
            self.note.set("配置已保存。")
            return True
        except Exception as e:
            messagebox.showerror("请检查配置", str(e))
            return False

    def run(self, auto):
        if not self.store(auto=auto, launching=True):
            return
        try:
            log_file = session_path()
            proc = logged_process_args(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "faulthandler",
                    str(Path(__file__).resolve()),
                    "--ready",
                    "--launch",
                    str(self.path),
                    str(int(auto)),
                ],
                log_file,
            )
        except OSError as e:
            messagebox.showerror("启动失败", str(e))
            return
        self.root.withdraw()

        def check():
            if proc.poll() is None:
                self.root.after(350, check)
                return
            record_exit(log_file, proc.returncode)
            self.root.deiconify()
            self.load(self.path)
            if proc.returncode:
                recovery = log_file.with_suffix(".recovery.csv") if log_file else None
                tip = f"\n已保留位置数据：{recovery.name}" if recovery and recovery.is_file() else ""
                self.note.set(
                    f"追踪进程退出：0x{proc.returncode & 0xFFFFFFFF:08X}，日志：{log_file or '不可写'}{tip}"
                )
            elif self.path != DEFAULT:
                try:
                    save(DEFAULT, read(self.path))
                except OSError as e:
                    self.note.set(str(e))

        check()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--launch"]:
        try:
            launch(Path(sys.argv[2]), bool(int(sys.argv[3])))
        except Exception as e:
            log.exception("launch failure")
            messagebox.showerror("追踪启动失败", str(e))
            sys.exit(1)
    else:
        root = tk.Tk()
        root.report_callback_exception = tk_error
        Launcher(root)
        root.mainloop()
