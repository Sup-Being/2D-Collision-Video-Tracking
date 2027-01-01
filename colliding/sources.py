"""上游的四类输入源 + 采集时绑定元数据的有界预取队列。"""

import base64
import getpass
import math
import os
import queue
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .diagnostics import log, thread_dump
from .timing import Stamp

FPS_FALLBACK = 120.0


def parse_source(value):
    return int(value) if value.isdecimal() else value


def is_live_source(source):
    return isinstance(source, int) or str(source).lower().startswith(
        ("mvs://", "rtsp://", "rtsps://", "http://", "https://")
    )


def phone_url(value):
    parts = urllib.parse.urlsplit(value.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("请输入浏览器里能打开的完整地址（包括 http:// 或 https:// 和端口）。")
    if parts.username is not None or parts.password is not None:
        raise ValueError("地址中不要填写账号密码，下一步会单独询问。")
    _ = parts.port  # 校验端口
    if parts.path.rstrip("/") not in ("", "/video/mjpeg"):
        raise ValueError("请输入手机首页地址，或以 /video/mjpeg 结尾的视频地址。")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/video/mjpeg", "", ""))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # 不将摄像头的登录信息转发到另一个地址。
        return None


class PhoneCamera:
    """持续接收 MJPEG，只保留最新帧；读取线程不参与任何终端输入。"""

    def __init__(self, url, username, password, fps, allow_self_signed=False):
        context = ssl.create_default_context()
        if allow_self_signed:
            # 仅作用于用户本次确认的手机连接，不改变全局 SSL 配置。
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect(), urllib.request.HTTPSHandler(context=context)
        )
        token = base64.b64encode((username + ":" + password).encode("utf-8")).decode("ascii")
        self.control_opener = opener
        self.control_headers = {"Authorization": "Basic " + token, "Connection": "close"}
        parts = urllib.parse.urlsplit(url)
        self.control_url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/", "", ""))
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": "Basic " + token,
                "Accept": "multipart/x-mixed-replace",
                "Connection": "close",
            },
        )
        self.response = opener.open(request, timeout=5)
        if "multipart/x-mixed-replace" not in self.response.headers.get("Content-Type", "").lower():
            self.response.close()
            raise ValueError("手机未返回视频流。请检查手机用户名、密码和服务是否已启动。")
        self.fps = fps
        self.error = None
        self.latest = None
        self.received = 0
        self.last_id = None
        self.arrival_time = None
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        data = bytearray()
        last_frame = time.perf_counter()
        try:
            while not self.stopped.is_set():
                chunk = self.response.read1(65536)
                if not chunk:
                    raise OSError("视频流已关闭")
                data.extend(chunk)
                if len(data) > 16 * 1024 * 1024:
                    raise ValueError("视频帧过大或格式异常，请降低手机分辨率")
                while True:
                    start = data.find(b"\xff\xd8")
                    if start < 0:
                        data[:] = data[-1:]
                        break
                    if start:
                        del data[:start]
                    end = data.find(b"\xff\xd9", 2)
                    if end < 0:
                        break
                    jpeg = bytes(data[: end + 2])
                    del data[: end + 2]
                    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None and frame.size:
                        with self.condition:
                            self.received += 1
                            last_frame = time.perf_counter()
                            self.latest = (frame, self.received, last_frame)
                            self.condition.notify_all()
                if time.perf_counter() - last_frame > 5:
                    raise ValueError("超过 5 秒未收到有效画面")
        except Exception:
            if not self.stopped.is_set():
                with self.condition:
                    self.error = "手机视频连接中断，请检查 Wi-Fi 和手机服务；已有结果仍可 SAVE。"
                    self.condition.notify_all()
        finally:
            self.response.close()

    def isOpened(self):
        return not self.stopped.is_set()

    def set_light(self, enabled):
        if self.stopped.is_set():
            raise RuntimeError("摄像头连接已关闭")
        # Android IP Camera 官方网页使用同一个带认证的控制接口。
        request = urllib.request.Request(
            self.control_url + "?torch=" + ("on" if enabled else "off"), headers=self.control_headers
        )
        with self.control_opener.open(request, timeout=3) as response:
            if response.status != 200:
                raise RuntimeError("手机未接受照明指令")
            # 不把网页内容、登录信息或网络异常直接写入坐标输入终端。
            if b"SECURITY ERROR" in response.read(1024):
                raise RuntimeError("手机照明控制认证失败")

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0

    def read(self, timeout=0.05):
        with self.condition:
            self.condition.wait_for(
                lambda: self.latest is not None or self.error is not None or self.stopped.is_set(),
                timeout=timeout,
            )
            item, self.latest = self.latest, None
            if item is None:
                return False, None
            frame, self.last_id, self.arrival_time = item
            return True, frame

    def release(self):
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        # socket 自带 5 秒超时；避免在界面线程等待被阻塞的网络读取。


class LightControls:
    """画面下方的独立照明栏，不改变视频像素坐标和原 App 的行为。"""

    HEIGHT = 56

    def __init__(self, camera, video_height):
        self.camera = camera
        self.video_height = video_height
        self.lock = threading.Lock()
        self.busy = False
        self.status = "L: ON / K: OFF"
        self.worker = None

    def request(self, enabled):
        with self.lock:
            if self.busy or self.camera.stopped.is_set():
                return
            self.busy = True
            self.status = "Sending..."

        def work():
            try:
                self.camera.set_light(enabled)
                # 接口接受指令不等于手机硬件实际亮灯，实际效果以画面为准。
                status = "ON sent" if enabled else "OFF sent"
            except Exception:
                status = "Failed; retry / check phone"
            with self.lock:
                self.status = status
                self.busy = False

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()


def select_source():
    print("\n选择视频来源：")
    print("  1 - 电脑默认摄像头（编号 0）")
    print("  2 - 其它本机/虚拟摄像头（自行输入编号）")
    print("  3 - 手机 Android IP Camera（同一 Wi-Fi）")
    print("  4 - 追踪已有视频（输入本地视频文件路径）")
    print("  5 - 海康 MVS USB 工业相机（数据线直连）")
    while True:
        choice = input("请选择 1 / 2 / 3 / 4 / 5 [默认 3]：").strip() or "3"
        if choice == "1":
            return 0
        if choice == "2":
            number = input("请输入摄像头编号，如 1：").strip()
            if number.isdecimal():
                return int(number)
            print("编号必须是非负整数。")
        elif choice == "3":
            try:
                return phone_url(input("手机网址（与电脑浏览器中能打开的地址相同）："))
            except ValueError as exc:
                print(exc)
        elif choice == "5":
            return "mvs://"
        elif choice == "4":
            while True:
                path = input("请输入视频文件完整路径（可粘贴带引号的路径；直接回车返回菜单）：").strip()
                if not path:
                    break
                if len(path) >= 2 and path[0] == path[-1] and path[0] in ('"', "'"):
                    path = path[1:-1]
                path = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
                if os.path.isfile(path):
                    return path
                print("找不到该视频文件，请输入文件路径，而不是文件夹或网页地址。")
        else:
            print("请输入 1、2、3、4 或 5。")


def _mvs_setting(name):
    """启动终端早于 MVS 安装时，只读查询当前系统注册的厂商路径。"""
    value = os.getenv(name)
    if value or os.name != "nt":
        return value or ""
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
        ) as key:
            value = winreg.QueryValueEx(key, name)[0]
            return os.path.expandvars(value) if isinstance(value, str) else ""
    except OSError:
        return ""


def _prepare_mvs():
    """启动器和直接运行入口都能用自定义位置的 MVS；不修改系统环境。"""
    import sys

    program_dirs = [Path(os.environ[k]) for k in ("ProgramFiles(x86)", "ProgramFiles") if k in os.environ]
    roots = []
    if development := _mvs_setting("MVCAM_COMMON_RUNENV"):
        roots.append(Path(development))
    roots.extend(p / "MVS/Development" for p in program_dirs)
    for root in roots:
        folder = root / "Samples/Python/MvImport"
        if folder.is_absolute() and (folder / "MvCameraControl_class.py").is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            break

    if os.name == "nt":
        import ctypes

        dirs = [Path(p) for p in _mvs_setting("GENICAM_GENTL64_PATH").split(os.pathsep) if p]
        dirs.extend(p / "Common Files/MVS/Runtime/Win64_x64" for p in program_dirs)
        for path in dirs:
            dll = path / "MvCameraControl.dll"
            if dll.is_absolute() and dll.is_file():
                # 预加载后保留运行目录和 DLL 句柄直至 SDK 释放。
                return os.add_dll_directory(str(path)), ctypes.WinDLL(str(dll))
    return None


class MvsCamera:
    """USB3 Vision：只有读取线程持有取流缓冲，输出独立 BGR 图像。"""

    def __init__(self, serial):
        try:
            self._mvs_runtime = _prepare_mvs()
            import MvCameraControl_class as sdk
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "请安装海康 MVS 客户端及开发组件（含 Python 示例和 USB 驱动），使用 64 位 Python。"
                + str(exc)
            ) from exc
        self.sdk = sdk
        self.cam = sdk.MvCamera()
        self.cleanup = []
        self.last_id = None
        self.device_ticks = None
        self.tick_hz = None
        self.missed = 0
        self.grabbing = False
        try:
            self.connect(serial)
        except BaseException:
            self.release()
            raise

    @staticmethod
    def check(code, operation):
        if code:
            raise RuntimeError(
                f"MVS {operation}失败 (0x{code & 0xFFFFFFFF:08X})。请检查 USB 连接，断开 MVS 客户端或其他程序中的相机后重试。"
            )

    def settings(self):
        import ctypes

        c = self.cam
        data = {"limits": {}}
        enabled = ctypes.c_bool()
        self.check(c.MV_CC_GetBoolValue("AcquisitionFrameRateEnable", enabled), "读取限帧开关")
        data["limit"] = enabled.value
        for key in ("AcquisitionFrameRate", "ExposureTime", "Gain", "ResultingFrameRate"):
            v = self.sdk.MVCC_FLOATVALUE()
            self.check(c.MV_CC_GetFloatValue(key, v), "读取 " + key)
            data[key] = v.fCurValue
            data["limits"][key] = (v.fMin, v.fMax)
        for key in ("GainAuto", "ExposureAuto"):
            v = self.sdk.MVCC_ENUMVALUE()
            self.check(c.MV_CC_GetEnumValue(key, v), "读取 " + key)
            data[key] = int(v.nCurValue)
        return data

    def configure(self, requested):
        old = self.settings()
        if requested is None:
            return old
        for key in ("AcquisitionFrameRate", "ExposureTime", "Gain"):
            lo, hi = old["limits"][key]
            if not lo <= requested[key] <= hi:
                raise ValueError(f"{key} 超出范围：{lo:g} ～ {hi:g}")
        if requested["limit"] and requested["AcquisitionFrameRate"] < 2:
            raise ValueError("本程序要求采集帧率至少 2 Hz")
        if requested["ExposureTime"] > 500000:
            raise ValueError("连续追踪模式下曝光时间不能超过 500000 μs")
        c = self.cam
        undo = []

        def write(fn, key, val, previous):
            if val != previous:
                self.check(fn(key, val), "设置 " + key)
                undo.append((fn, key, previous))

        try:
            write(c.MV_CC_SetBoolValue, "AcquisitionFrameRateEnable", requested["limit"], old["limit"])
            if requested["limit"]:
                write(
                    c.MV_CC_SetFloatValue,
                    "AcquisitionFrameRate",
                    requested["AcquisitionFrameRate"],
                    old["AcquisitionFrameRate"],
                )
            for mode, key in [("ExposureAuto", "ExposureTime"), ("GainAuto", "Gain")]:
                write(c.MV_CC_SetEnumValue, mode, requested[mode], old[mode])
                if requested[mode] == 0:
                    write(c.MV_CC_SetFloatValue, key, requested[key], old[key])
            actual = self.settings()
            if not 1 < actual["ResultingFrameRate"] < math.inf:
                raise ValueError("理论帧率过低，请缩短曝光时间")
            self.fps = actual["ResultingFrameRate"]
            return actual
        except Exception as exc:
            failed = [key for fn, key, val in reversed(undo) if fn(key, val)]
            if failed:
                raise RuntimeError("部分参数未能恢复，请断开重连并检查：" + ", ".join(failed)) from exc
            raise

    def timestamp_frequency(self):
        # 不假定设备计数器的单位；有读回的频率才将 tick 换算为秒。
        getter = getattr(self.cam, "MV_CC_GetIntValueEx", None)
        factory = getattr(self.sdk, "MVCC_INTVALUE_EX", None)
        if getter and factory:
            for key in ("TimestampTickFrequency", "GevTimestampTickFrequency"):
                v = factory()
                try:
                    if not getter(key, v) and v.nCurValue > 0:
                        return int(v.nCurValue)
                except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
                    log.info("MVS optional timestamp node unavailable: %s", key)
        return None

    def connect(self, serial):
        s, c = self.sdk, self.cam
        self.check(s.MvCamera.MV_CC_Initialize(), "初始化")
        self.cleanup.append(s.MvCamera.MV_CC_Finalize)
        devices = s.MV_CC_DEVICE_INFO_LIST()
        self.check(s.MvCamera.MV_CC_EnumDevices(s.MV_USB_DEVICE, devices), "枚举")

        def name(buf):
            return bytes(buf).split(b"\0")[0].decode(errors="replace")

        found = []
        for i in range(devices.nDeviceNum):
            info = devices.pDeviceInfo[i].contents
            usb = info.SpecialInfo.stUsb3VInfo
            sn = name(usb.chSerialNumber)
            if not serial or sn == serial:
                found.append(info)
                print(f"{len(found)}. {name(usb.chModelName)} ({sn})")
        if not found:
            raise RuntimeError("未找到匹配的 MVS USB 工业相机，请检查数据线和驱动。")
        index = input("请选择工业相机序号：").strip() if len(found) > 1 else "1"
        if not index.isdecimal() or not 1 <= int(index) <= len(found):
            raise ValueError("工业相机序号无效")
        self.check(c.MV_CC_CreateHandle(found[int(index) - 1]), "创建句柄")
        self.cleanup.append(c.MV_CC_DestroyHandle)
        self.check(c.MV_CC_OpenDevice(s.MV_ACCESS_Exclusive, 0), "打开相机")
        self.cleanup.append(c.MV_CC_CloseDevice)
        for key, expected in [("TriggerMode", 0), ("AcquisitionMode", 2)]:
            value = s.MVCC_ENUMVALUE()
            self.check(c.MV_CC_GetEnumValue(key, value), key)
            if value.nCurValue != expected:
                raise RuntimeError("请在 MVS 中关闭触发模式、选择连续采集，然后断开相机再试。")
        rate = s.MVCC_FLOATVALUE()
        self.check(c.MV_CC_GetFloatValue("ResultingFrameRate", rate), "读取帧率")
        self.fps = float(rate.fCurValue)
        if not math.isfinite(self.fps) or self.fps <= 1:
            raise ValueError("相机返回的帧率无效")
        self.tick_hz = self.timestamp_frequency()
        log.info("MVS open: result_fps=%.5f timestamp_hz=%s", self.fps, self.tick_hz)
        self.colors = {
            s.PixelType_Gvsp_BayerGB8: cv2.COLOR_BayerGBRG2BGR,
            s.PixelType_Gvsp_BayerGR8: cv2.COLOR_BayerGRBG2BGR,
            s.PixelType_Gvsp_BayerRG8: cv2.COLOR_BayerRGGB2BGR,
            s.PixelType_Gvsp_BayerBG8: cv2.COLOR_BayerBGGR2BGR,
            s.PixelType_Gvsp_Mono8: cv2.COLOR_GRAY2BGR,
        }
        self.check(c.MV_CC_StartGrabbing(), "启动采集")
        self.cleanup.append(c.MV_CC_StopGrabbing)
        self.grabbing = True
        print(f"MVS 相机已连接，设备报告 {self.fps:.3f} FPS")

    def isOpened(self):
        return self.grabbing

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0

    def _convert(self, raw, code):
        # 2 MP @ 180 Hz 每秒会重新申请约 1 GB 的 BGR 目标内存。只复用已经没有
        # 读者的目标；上一帧、ROI 视图、Tk 预览和异步 JPEG 可同时持有不同帧。
        size = raw.size * 3
        if getattr(self, "fps", 0) < 100 or size > 48 * 1024**2:
            return cv2.cvtColor(raw, code)
        if getattr(self, "_bgr_size", 0) != size:
            self._bgr_size = size
            self._idle_bgr = deque(maxlen=min(8, 48 * 1024**2 // size))
        pool = self._idle_bgr
        pixels = pool.pop() if pool else bytearray(size)
        owner = np.frombuffer(pixels, np.uint8)
        # 对底层一维数组设回收回调，而非对其 reshape 结果。即使只剩一个裁剪
        # 视图，其 base 也会保留 owner，不能因下一帧到达就覆盖仍在读取的内存。
        weakref.finalize(owner, pool.append, pixels).atexit = False
        return cv2.cvtColor(raw, code, dst=owner.reshape((*raw.shape, 3)))

    def read(self):
        f = self.sdk.MV_FRAME_OUT()
        self.check(self.cam.MV_CC_GetImageBuffer(f, 1500), "取帧")
        try:
            info = f.stFrameInfo
            w, h, fmt = info.nWidth, info.nHeight, info.enPixelType
            if not f.pBufAddr or w * h == 0 or info.nFrameLen < w * h:
                raise RuntimeError("MVS 返回不完整图像")
            if fmt not in self.colors:
                raise ValueError("请在 MVS 将像素格式设为 Bayer 8 位或 Mono8 后重试。")
            raw = np.ctypeslib.as_array(f.pBufAddr, shape=(h, w))
            image = self._convert(raw, self.colors[fmt])
            self.frame_bytes = image.nbytes
            if self.last_id is not None:
                gap = info.nFrameNum - self.last_id - 1
                if gap > 0:
                    self.missed += gap
            self.last_id = int(info.nFrameNum)
            if hasattr(info, "nDevTimeStampHigh") and hasattr(info, "nDevTimeStampLow"):
                self.device_ticks = (int(info.nDevTimeStampHigh) << 32) | int(info.nDevTimeStampLow)
            return True, image
        finally:
            self.check(self.cam.MV_CC_FreeImageBuffer(f), "归还图像缓冲")

    def release(self):
        self.grabbing = False
        while self.cleanup:
            try:
                self.cleanup.pop()()
            except Exception:
                log.exception("MVS cleanup")


def open_source(source, phone_fps=None):
    if str(source).lower().startswith("mvs://"):
        return MvsCamera(source[6:])
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        url = phone_url(source)
        username = input("手机软件中设置的用户名：").strip()
        password = getpass.getpass("手机软件中设置的密码（输入不显示）：")
        if not username or not password or ":" in username:
            raise ValueError("用户名和密码均不能为空，用户名不能包含冒号。")
        if phone_fps is None:
            print("原脚本按固定帧率计算速度；此处应与手机视频设置一致。")
            while True:
                try:
                    phone_fps = float(input("手机视频帧率 FPS [默认 30]：").strip() or "30")
                    if math.isfinite(phone_fps) and 1 < phone_fps <= 240:
                        break
                except ValueError:
                    pass
                print("请输入大于 1、不超过 240 的帧率。")
        try:
            return PhoneCamera(url, username, password, phone_fps)
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise
            print("手机 HTTPS 证书无法验证，可能是应用生成的自签名证书。")
            print("仅在确认此地址属于你自己的手机时继续；本次连接将跳过证书身份校验。")
            if input("信任此手机地址并继续？输入 y，其它键取消：").strip().lower() != "y":
                raise ValueError("已取消连接。") from None
            return PhoneCamera(url, username, password, phone_fps, allow_self_signed=True)
    if isinstance(source, int) and os.name == "nt":
        return cv2.VideoCapture(source, cv2.CAP_DSHOW)
    return cv2.VideoCapture(source)


def capture_stamp(cap, number, fps, live):
    """仅由当前持有相机的线程调用；不能在 UI 线程事后读取 last_id。"""
    # 本项目的 Windows/Python 3.12 上 monotonic_ns 仍可能只有 15.6 ms 分辨率。
    # 用高分辨率单调计数器记录到达时刻，不把相邻的高速样本误作时间回退。
    host_ns = time.perf_counter_ns()
    host = host_ns * 1e-9
    metadata = dict(sequence=number, host_read_ns=host_ns)
    if isinstance(cap, MvsCamera):
        frame_no = getattr(cap, "last_id", None)
        ticks = getattr(cap, "device_ticks", None)
        hz = getattr(cap, "tick_hz", None)
        if frame_no is not None:
            if ticks is not None and ticks > 0 and hz and hz > 0:
                return Stamp(frame_no, ticks / hz, "device", host, ticks, hz, **metadata)
            # 仍按硬件帧号保留丢帧间隔，不把它标成精确时钟。
            return Stamp(frame_no, frame_no / fps, "mvs_frame_rate", host, ticks, hz, **metadata)
    if isinstance(cap, PhoneCamera) and cap.last_id is not None:
        return Stamp(cap.last_id, cap.arrival_time, "phone_arrival", host, **metadata)
    if live:
        return Stamp(number, host, "host", host, **metadata)
    pts = cap.get(cv2.CAP_PROP_POS_MSEC) if hasattr(cap, "get") else None
    if pts is not None and math.isfinite(pts) and (pts > 0 or (number == 1 and pts == 0)):
        return Stamp(number, pts / 1000, "video_pts", host, file_pts_s=pts / 1000, **metadata)
    return Stamp(
        number, (number - 1) / fps, "file_fps", host, file_pts_s=0.0 if pts == 0 else None, **metadata
    )


class PrefetchCapture:
    """文件不跳帧，实时预览仅保留最新一帧。读线程独占设备及连接的释放。"""

    def __init__(self, cap, *, live=None, fps=None, start=1):
        self.cap = cap
        self.live = isinstance(cap, (MvsCamera, PhoneCamera)) if live is None else live
        self.fps = fps or getattr(cap, "fps", FPS_FALLBACK)
        self.number = start
        self.last_stamp = capture_stamp(cap, start, self.fps, self.live)
        # 高速 MVS 可能遇到百毫秒级的调度停顿，12 帧在 180 Hz 时仅够 67 ms。
        # 只设排队上限，不预分配、不等凑批；预览仍只留最新一张。
        capacity = 3
        if self.live and isinstance(cap, MvsCamera):
            frame_bytes = max(1, getattr(cap, "frame_bytes", 1))
            if self.fps >= 100:
                capacity = max(3, min(32, math.ceil(self.fps * 0.18), 192 * 1024**2 // frame_bytes))
            else:
                capacity = max(3, min(12, math.ceil(self.fps * 0.08), 72 * 1024**2 // frame_bytes))
        self.queue = queue.Queue(maxsize=capacity)
        self._has_packet = threading.Event()
        self.commands = queue.Queue()
        self.preview = self.live
        self.epoch = 0
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="video-reader", daemon=True)
        self.thread.start()

    def set_preview(self, enabled):
        if not self.live or self.preview == enabled:
            return
        self.preview = enabled
        # 改变采集模式时隔离切换前已在读取或排队的帧。
        self.epoch += 1
        self._drain()

    def _drain(self):
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                return

    def _commands(self):
        try:
            request, reply = self.commands.get_nowait()
        except queue.Empty:
            return
        try:
            result = self.cap.configure(request)
            self.fps = result["ResultingFrameRate"]
            reply.put(result)
        except Exception as exc:
            reply.put(exc)

    def _run(self):
        log.info("capture start live=%s fps=%.4f queue_limit=%d", self.live, self.fps, self.queue.maxsize)
        try:
            while not self.stop_event.is_set():
                if not self.commands.empty():
                    self._commands()
                epoch = self.epoch
                ok, image = self.cap.read()
                if not ok:
                    if isinstance(self.cap, PhoneCamera):
                        if self.cap.error:
                            raise RuntimeError(self.cap.error)
                        if not self.cap.stopped.is_set():
                            continue
                    break
                if image is None or image.size == 0:
                    raise ValueError("采集源返回空图像")
                self.number += 1
                stamp = capture_stamp(self.cap, self.number, self.fps, self.live)
                if self.number % 150 == 0:
                    log.info(
                        "read frame=%s basis=%s queue=%s", stamp.number, stamp.basis, self.queue.qsize()
                    )
                if self.preview:
                    self._drain()
                while not self.stop_event.is_set() and epoch == self.epoch:
                    try:
                        self.queue.put((image, stamp, epoch), timeout=0.05)
                        self._has_packet.set()
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self.error = exc
            log.exception("capture error after read %s", self.number)
        finally:
            try:
                self.cap.release()
            except Exception as exc:
                log.exception("release error")
                self.error = self.error or exc
            self._has_packet.set()
            log.info("capture stopped at %s", self.number)

    def poll(self):
        while True:
            try:
                image, stamp, epoch = self.queue.get_nowait()
            except queue.Empty:
                if self.error:
                    raise RuntimeError(str(self.error)) from self.error
                if not self.thread.is_alive():
                    # 线程可能在 get 与 is_alive 之间放入了最后一帧。
                    if not self.queue.empty():
                        continue
                    return False, None
                return None, None
            if epoch == self.epoch:
                self.last_stamp = stamp
                return True, image

    def wait_for_frame(self):
        # 先清通知再查队列，避免遗漏 poll 返回空与进入等待之间刚到的帧。
        # 等待时不持有窗口状态锁，下一帧到达即可唤醒，不靠低分辨率轮询定时器。
        self._has_packet.clear()
        if self.queue.empty() and self.thread.is_alive() and not self.stop_event.is_set():
            self._has_packet.wait(0.02)

    def read(self):
        while not self.stop_event.is_set():
            ok, image = self.poll()
            if ok is not None:
                return ok, image
            self.wait_for_frame()
        return False, None

    def release(self, timeout=3.0):
        self.stop_event.set()
        self._has_packet.set()
        self.thread.join(timeout)
        if self.thread.is_alive():
            thread_dump("capture read did not return; driver not released concurrently")
            return False
        return True
