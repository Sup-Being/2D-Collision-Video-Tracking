import cv2
import numpy as np
import csv
import math
import threading
import argparse

# 1 是本机摄像头/虚拟摄像头编号，不是网络地址。
# 使用网络摄像头直连时，可改为设备提供的完整 HTTP/RTSP 视频流地址。
SOURCE = None
OUTPUT_VIDEO = "实时标定追踪_保存.mp4"
OUTPUT_CSV = "实时标定追踪_保存.csv"
FPS_FALLBACK = 120.0
MAX_SECONDS = 30.0
WINDOW = "2D Collision - Calibration Tracking (1st Generation)"


def read_number(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("请输入数字。")


def get_homography(image_points):
    print("\n请输入四个点的实际坐标，单位建议全部使用 mm。")
    print("顺序必须是：左上、右上、右下、左下。")
    world = []
    for i, name in enumerate(("左上", "右上", "右下", "左下"), 1):
        world.append([read_number(f"第{i}点（{name}）X = "),
                      read_number(f"第{i}点（{name}）Y = ")])
    return cv2.findHomography(
        np.asarray(image_points, np.float32),
        np.asarray(world, np.float32), 0
    )[0]


def to_world(points, h):
    p = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, h).reshape(-1, 2)


class App:
    # CALIB：四角；POINTS：三个点；RUN：追踪；STOP/END：停止
    def __init__(self, first, fps):
        self.frame = first
        self.clean_frame = first.copy()
        self.fps = fps
        self.state = "CALIB"
        self.corners = []
        self.points = []
        self.h = None
        self.prev_gray = None
        self.prev_points = None
        self.prev_center = None
        self.prev_theta = None
        self.frame_id = 0
        self.records = []
        self.frames = []       # JPEG 压缩帧，最多保存 30 秒
        self.saved = False
        self.message = "请点击四角：左上、右上、右下、左下"
        self.input_thread = None
        self.pending_h = None
        self.quit_requested = False

    def reset(self):
        self.state = "CALIB"
        self.corners.clear()
        self.points.clear()
        self.h = None
        self.prev_gray = self.prev_points = None
        self.prev_center = self.prev_theta = None
        self.frame_id = 0
        self.records.clear()
        self.frames.clear()
        self.saved = False
        self.input_thread = None
        self.pending_h = None
        self.frame = self.clean_frame.copy()
        self.message = "已重置，请重新点击四角"

    def clear_segment(self):
        # 每次 START 都建立一个新的追踪段，SAVE 只保存本段内容。
        self.frame_id = 0
        self.records.clear()
        self.frames.clear()
        self.saved = False

    def begin_coordinate_input(self):
        # 不能在 OpenCV 鼠标回调里直接 input()，否则窗口事件循环会被阻塞。
        self.state = "WORLD_INPUT"
        self.message = "请在终端输入四个点的实际坐标"
        image_points = np.asarray(self.corners, dtype=np.float32)

        def worker():
            try:
                self.pending_h = get_homography(image_points)
            except Exception as exc:
                print(f"坐标输入失败：{exc}")
                self.pending_h = None

        self.input_thread = threading.Thread(target=worker, daemon=True)
        self.input_thread.start()

    def poll_coordinate_input(self):
        if self.state != "WORLD_INPUT":
            return
        if self.input_thread is not None and self.input_thread.is_alive():
            return
        if self.pending_h is None:
            self.state = "CALIB"
            self.message = "坐标输入失败，请重新点击四角"
            return
        self.h = self.pending_h
        self.pending_h = None
        self.input_thread = None
        self.state = "POINTS"
        self.points.clear()
        h, w = self.frame.shape[:2]
        size = min(w, h) * .15
        self.points = (np.array([[0, -1], [-.87, .5], [.87, .5]]) * size + [w/2, h/2]).tolist()
        self.radii = [max(8, round(size * .12))] * 3
        self.drag = None
        self.message = "Fit markers, then CONFIRM"

    def confirm(self):
        if self.state == "CALIB":
            if len(self.corners) != 4:
                self.message = f"四角未完成：{len(self.corners)}/4"
                return
            self.begin_coordinate_input()
        elif self.state == "POINTS":
            if len(self.points) != 3:
                self.message = f"追踪点未完成：{len(self.points)}/3"
                return
            # OpenCV 稀疏光流的初始点
            self.prev_gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
            self.prev_points = np.asarray(self.points, np.float32).reshape(-1, 1, 2)
            self.prev_center = self.prev_theta = None
            self.clear_segment()
            self.state = "RUN"
            self.message = "追踪中；点击 STOP 停止"

    def stop(self):
        if self.state == "RUN":
            self.state = "STOP"
            self.message = "已停止；可点击 SAVE 保存，或 RESET 重新定标"

    def start(self):
        if self.state == "STOP":
            self.clear_segment()
            self.frame = self.clean_frame.copy()
            self.prev_gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
            self.prev_center = self.prev_theta = None
            self.state = "RUN"
            self.message = "追踪中；点击 STOP 停止"

    def template_handles(self):
        pts = np.array(self.points)
        c = pts.mean(axis=0)
        v = pts[0] - c
        v = v / max(np.linalg.norm(v), 1e-9)
        gap = max(16, min(self.frame.shape[:2]) * .035)
        return pts[0] + v * (self.radii[0] + gap), c - v * (max(np.linalg.norm(pts-c, axis=1)) + gap)

    def template_mouse(self, event, x, y):
        pos = np.array([x, y], dtype=float)
        h, w = self.frame.shape[:2]
        tol = max(4, min(w,h) * .007)
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif event == cv2.EVENT_LBUTTONDOWN:
            pts = np.array(self.points)
            rot, scale = self.template_handles()
            distances = np.linalg.norm(pts-pos, axis=1)
            i = int(np.argmin(distances))
            ring = int(np.argmin(abs(distances-self.radii)))
            if np.linalg.norm(pos-rot) <= tol*1.7:
                mode = 'rotate'
            elif np.linalg.norm(pos-scale) <= tol*1.7:
                mode = 'scale'
            elif distances[i] <= min(tol,self.radii[i]*.45):
                mode = 'vertex'
            elif abs(distances[ring]-self.radii[ring]) <= tol:
                mode, i = 'radius', ring
            elif cv2.pointPolygonTest(pts.astype(np.float32), (float(x),float(y)), True) >= -tol:
                mode = 'move'
            else:
                return
            self.drag = mode, pos, pts, i
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            mode, start, pts, i = self.drag
            c = pts.mean(axis=0)
            delta = pos-start
            if mode == 'radius':
                self.radii[i] = int(np.clip(round(np.linalg.norm(pos-pts[i])), 4, max(4,min(w,h)//3)))
                return
            if mode == 'move':
                new = pts + np.clip(delta, -pts.min(axis=0), [w-1,h-1]-pts.max(axis=0))
            elif mode == 'vertex':
                new = pts.copy()
                new[i] += delta
            elif mode == 'scale':
                new = c + (pts-c) * max(.02, np.linalg.norm(pos-c)/max(1,np.linalg.norm(start-c)))
            else:
                a = math.atan2(*(pos-c)[::-1]) - math.atan2(*(start-c)[::-1])
                co, si = math.cos(a), math.sin(a)
                new = c + (pts-c) @ np.array([[co,si],[-si,co]])
            if np.all(new >= 0) and np.all(new <= [w-1,h-1]) and cv2.contourArea(new.astype(np.float32)) > 4:
                self.points = new.tolist()

    def mouse(self, event, x, y):
        if self.state == "POINTS" and not (event == cv2.EVENT_LBUTTONDOWN and 5 <= x <= 590 and 8 <= y <= 48):
            self.template_mouse(event, x, y)
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if 5 <= x <= 105 and 8 <= y <= 48:
            self.confirm()
            return
        if 110 <= x <= 205 and 8 <= y <= 48:
            self.start()
            return
        if 210 <= x <= 295 and 8 <= y <= 48:
            self.stop()
            return
        if 300 <= x <= 390 and 8 <= y <= 48:
            if self.state in ("STOP", "END"):
                self.save()
            return
        if 395 <= x <= 490 and 8 <= y <= 48:
            if self.state in ("STOP", "END"):
                self.reset()
            return
        if 495 <= x <= 590 and 8 <= y <= 48:
            self.quit_requested = True
            return
        if self.state == "CALIB" and len(self.corners) < 4:
            self.corners.append([x, y])


    def draw_buttons(self, image):
        for x1, x2, color, label in (
            (5, 105, (40, 120, 60), "CONFIRM"),
            (110, 205, (40, 120, 150), "START"),
            (210, 295, (60, 60, 150), "STOP"),
            (300, 390, (130, 90, 35), "SAVE"),
            (395, 490, (100, 70, 130), "RESET"),
            (495, 590, (80, 40, 40), "EXIT"),
        ):
            cv2.rectangle(image, (x1, 8), (x2, 48), color, -1)
            cv2.putText(image, label, (x1 + 10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)

    def idle_image(self):
        out = self.frame.copy()
        selected = self.corners if self.state in ("CALIB", "WORLD_INPUT") else self.points
        editing = self.state == "POINTS"
        if editing:
            pts = np.int32(np.round(self.points))
            cv2.polylines(out, [pts], True, (80,220,220), 2, cv2.LINE_AA)
            rot, scale = self.template_handles()
            for handle, label, color in ((rot,"ROTATE",(255,100,255)),(scale,"SCALE",(255,220,60))):
                q = tuple(np.int32(np.round(handle)))
                r = max(5, min(out.shape[:2])//110)
                cv2.circle(out,q,r,color,-1)
                cv2.putText(out,label,(q[0]+r+3,q[1]),cv2.FONT_HERSHEY_SIMPLEX,max(.5,r/13),color,2)
        for i, p in enumerate(selected):
            q = tuple(map(int, p))
            if editing:
                cv2.circle(out,q,self.radii[i],(0,255,255),2,cv2.LINE_AA)
                cv2.circle(out,q,max(2,min(out.shape[:2])//350),(0,255,255),-1)
            else:
                cv2.circle(out, q, 8, (0, 255, 255), -1)
            cv2.putText(out, str(i + 1), (q[0] + 10, q[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        if self.state in ("CALIB", "WORLD_INPUT") and len(self.corners) > 1:
            poly = np.asarray(self.corners, np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [poly], len(self.corners)==4, (0, 255, 255), 2)
        cv2.putText(out, self.message, (10, out.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (0, 255, 255), 2)
        self.draw_buttons(out)
        return out

    def track_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # OpenCV Lucas-Kanade 稀疏光流：上一帧三个点 -> 当前帧三个点
        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_points, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        if new_points is None or status is None or int(status.sum()) != 3:
            self.state = "STOP"
            self.message = "光流追踪点丢失，已停止；可点击 RESET"
            self.frame = frame
            return self.idle_image()

        self.clean_frame = frame.copy()
        self.frame = frame
        self.prev_gray = gray
        self.prev_points = new_points
        pixel = new_points.reshape(3, 2)
        world = to_world(pixel, self.h)
        p1, p2, p3 = world
        center = (p1 + p2 + p3) / 3.0
        theta = math.atan2(p1[1] - center[1], p1[0] - center[0])
        vx = vy = omega = float("nan")
        if self.prev_center is not None:
            vx, vy = (center - self.prev_center) * self.fps
        if self.prev_theta is not None:
            dtheta = math.atan2(math.sin(theta - self.prev_theta),
                                math.cos(theta - self.prev_theta))
            omega = dtheta * self.fps
        self.prev_center, self.prev_theta = center.copy(), theta
        self.records.append([
            self.frame_id / self.fps, *p1, *p2, *p3,
            *center, theta, vx, vy, omega
        ])

        for i, p in enumerate(pixel):
            cv2.circle(self.frame, tuple(np.round(p).astype(int)), self.radii[i],
                       (0, 255, 255), 2)
        cv2.drawMarker(self.frame, tuple(np.round(pixel.mean(axis=0)).astype(int)),
                       (255, 255, 255), cv2.MARKER_CROSS, 25, 2)
        lines = [
            f"x = {center[0]:9.3f} mm",
            f"y = {center[1]:9.3f} mm",
            f"vx = {vx:9.3f} mm/s" if np.isfinite(vx) else "vx = ---",
            f"vy = {vy:9.3f} mm/s" if np.isfinite(vy) else "vy = ---",
            f"w  = {omega:9.3f} rad/s" if np.isfinite(omega) else "w  = ---",
        ]
        cv2.rectangle(self.frame, (0, 58), (300, 193), (20, 20, 20), -1)
        for i, line in enumerate(lines):
            cv2.putText(self.frame, line, (10, 83 + 24 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2)
        cv2.putText(self.frame, self.message, (10, self.frame.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (0, 255, 255), 2)
        self.draw_buttons(self.frame)
        self.frame_id += 1
        if self.frame_id <= int(self.fps * MAX_SECONDS):
            ok, encoded = cv2.imencode(".jpg", self.frame)
            if ok:
                self.frames.append(encoded.tobytes())
        return self.frame

    def save(self):
        if self.saved or not self.frames:
            return
        first = cv2.imdecode(np.frombuffer(self.frames[0], np.uint8), 1)
        h, w = first.shape[:2]
        video = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"),
                                self.fps, (w, h))
        for data in self.frames:
            video.write(cv2.imdecode(np.frombuffer(data, np.uint8), 1))
        video.release()
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            out = csv.writer(f)
            out.writerow(["time", "p1_x", "p1_y", "p2_x", "p2_y", "p3_x",
                          "p3_y", "center_x", "center_y", "theta",
                          "vx", "vy", "omega"])
            out.writerows(self.records[:len(self.frames)])
        self.saved = True
        self.message = "已保存前 30 秒以内的追踪结果"
        print(f"已保存：{OUTPUT_VIDEO}")
        print(f"已保存：{OUTPUT_CSV}")


def parse_source(value):
    return int(value) if value.isdecimal() else value


def is_live_source(source):
    return isinstance(source, int) or str(source).lower().startswith(
        ("mvs://", "rtsp://", "rtsps://", "http://", "https://"))


def update_preview(app, frame):
    # 第一次点击四角后冻结选点画面；后台仍持续读取，避免积压旧帧。
    if app.state == "CALIB" and not getattr(app, 'calib_frozen', bool(app.corners)):
        app.frame = frame.copy()
        app.clean_frame = frame.copy()


# 手机视频接入层；下方 App 的标定、追踪、坐标输入和保存逻辑沿用原脚本。
import base64
import getpass
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request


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
            urllib.request.ProxyHandler({}), NoRedirect(),
            urllib.request.HTTPSHandler(context=context))
        token = base64.b64encode((username + ":" + password).encode("utf-8")).decode("ascii")
        self.control_opener = opener
        self.control_headers = {"Authorization": "Basic " + token, "Connection": "close"}
        parts = urllib.parse.urlsplit(url)
        self.control_url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/", "", ""))
        request = urllib.request.Request(url, headers={
            "Authorization": "Basic " + token,
            "Accept": "multipart/x-mixed-replace", "Connection": "close"})
        self.response = opener.open(request, timeout=5)
        if "multipart/x-mixed-replace" not in self.response.headers.get("Content-Type", "").lower():
            self.response.close()
            raise ValueError("手机未返回视频流。请检查手机用户名、密码和服务是否已启动。")
        self.fps = fps
        self.error = None
        self.latest = None
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        data = bytearray()
        last_frame = time.monotonic()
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
                    jpeg = bytes(data[:end + 2])
                    del data[:end + 2]
                    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None and frame.size:
                        with self.condition:
                            self.latest = frame
                            last_frame = time.monotonic()
                            self.condition.notify_all()
                if time.monotonic() - last_frame > 5:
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
            self.control_url + "?torch=" + ("on" if enabled else "off"),
            headers=self.control_headers)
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
                timeout=timeout)
            frame, self.latest = self.latest, None
            return frame is not None, frame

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

    def mouse(self, event, x, y, flags, param, app):
        if y >= self.video_height:
            if event == cv2.EVENT_LBUTTONDOWN and 8 <= y - self.video_height <= 46:
                if 5 <= x <= 140:
                    self.request(True)
                elif 150 <= x <= 285:
                    self.request(False)
            return  # 点击照明栏不会被当成标定点。
        app.mouse(event, x, y)

    def draw(self, display):
        height, width = display.shape[:2]
        result = np.zeros((height + self.HEIGHT, max(width, 640), 3), dtype=display.dtype)
        result[:height, :width] = display
        with self.lock:
            busy, status = self.busy, self.status
        for x1, x2, label, color in (
            (5, 140, "LIGHT ON (L)", (40, 120, 60)),
            (150, 285, "LIGHT OFF (K)", (70, 70, 70)),
        ):
            cv2.rectangle(result, (x1, height + 8), (x2, height + 46),
                          (60, 60, 60) if busy else color, -1)
            cv2.putText(result, label, (x1 + 7, height + 33),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        cv2.putText(result, status, (300, height + 33),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (220, 220, 220), 1)
        return result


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
        self.fit_percent = max(5, min(100, int(100 * min(
            available_width / width, available_height / height))))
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
        return cv2.resize(image,self.shown_size,interpolation=cv2.INTER_LINEAR)

    def to_source(self, x, y):
        width, height = self.source_size
        shown_width, shown_height = self.shown_size
        if not (0 <= x < shown_width and 0 <= y < shown_height):
            return None
        return (min(width - 1, int(x * width / shown_width)),
                min(height - 1, int(y * height / shown_height)))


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


class MvsCamera:
    """USB3 Vision：只有读取线程持有取流缓冲，输出独立 BGR 图像。"""
    def __init__(self, serial):
        import sys
        from pathlib import Path
        roots=[Path(os.environ[k])/'MVS' for k in ('ProgramFiles(x86)','ProgramFiles') if k in os.environ]
        if os.getenv('MVCAM_COMMON_RUNENV'):
            roots.append(Path(os.environ['MVCAM_COMMON_RUNENV']).parent)
        for root in roots:
            folder=root/'Development/Samples/Python/MvImport'
            if (folder/'MvCameraControl_class.py').is_file():
                sys.path.insert(0,str(folder))
                break
        try:
            import MvCameraControl_class as sdk
        except (ImportError,OSError) as exc:
            raise RuntimeError('请安装海康 MVS 客户端及开发组件（含 Python 示例和 USB 驱动），使用 64 位 Python。'+str(exc)) from exc
        self.sdk=sdk
        self.cam=sdk.MvCamera()
        self.cleanup=[]
        self.last_id=None
        self.missed=0
        self.grabbing=False
        try:
            self.connect(serial)
        except BaseException:
            self.release()
            raise

    @staticmethod
    def check(code,operation):
        if code:
            raise RuntimeError(f'MVS {operation}失败 (0x{code & 0xffffffff:08X})。请检查 USB 连接，断开 MVS 客户端或其他程序中的相机后重试。')

    def settings(self):
        import ctypes
        c=self.cam
        data={'limits':{}}
        enabled=ctypes.c_bool()
        self.check(c.MV_CC_GetBoolValue('AcquisitionFrameRateEnable',enabled),'读取限帧开关')
        data['limit']=enabled.value
        for key in ('AcquisitionFrameRate','ExposureTime','Gain','ResultingFrameRate'):
            v=self.sdk.MVCC_FLOATVALUE()
            self.check(c.MV_CC_GetFloatValue(key,v),'读取 '+key)
            data[key]=v.fCurValue
            data['limits'][key]=(v.fMin,v.fMax)
        for key in ('GainAuto','ExposureAuto'):
            v=self.sdk.MVCC_ENUMVALUE()
            self.check(c.MV_CC_GetEnumValue(key,v),'读取 '+key)
            data[key]=int(v.nCurValue)
        return data

    def configure(self,requested):
        old=self.settings()
        if requested is None:
            return old
        for key in ('AcquisitionFrameRate','ExposureTime','Gain'):
            lo,hi=old['limits'][key]
            if not lo<=requested[key]<=hi:
                raise ValueError(f'{key} 超出范围：{lo:g} ～ {hi:g}')
        if requested['limit'] and requested['AcquisitionFrameRate']<2:
            raise ValueError('本程序要求采集帧率至少 2 Hz')
        if requested['ExposureTime']>500000:
            raise ValueError('连续追踪模式下曝光时间不能超过 500000 μs')
        c=self.cam
        undo=[]
        def write(fn,key,val,previous):
            if val!=previous:
                self.check(fn(key,val),'设置 '+key)
                undo.append((fn,key,previous))
        try:
            write(c.MV_CC_SetBoolValue,'AcquisitionFrameRateEnable',requested['limit'],old['limit'])
            if requested['limit']:
                write(c.MV_CC_SetFloatValue,'AcquisitionFrameRate',requested['AcquisitionFrameRate'],old['AcquisitionFrameRate'])
            for mode,key in [('ExposureAuto','ExposureTime'),('GainAuto','Gain')]:
                write(c.MV_CC_SetEnumValue,mode,requested[mode],old[mode])
                if requested[mode]==0:
                    write(c.MV_CC_SetFloatValue,key,requested[key],old[key])
            actual=self.settings()
            if not 1<actual['ResultingFrameRate']<math.inf:
                raise ValueError('理论帧率过低，请缩短曝光时间')
            self.fps=actual['ResultingFrameRate']
            return actual
        except Exception as exc:
            failed=[key for fn,key,val in reversed(undo) if fn(key,val)]
            if failed:
                raise RuntimeError('部分参数未能恢复，请断开重连并检查：'+', '.join(failed)) from exc
            raise


    def connect(self,serial):
        s,c=self.sdk,self.cam
        self.check(s.MvCamera.MV_CC_Initialize(),'初始化')
        self.cleanup.append(s.MvCamera.MV_CC_Finalize)
        devices=s.MV_CC_DEVICE_INFO_LIST()
        self.check(s.MvCamera.MV_CC_EnumDevices(s.MV_USB_DEVICE,devices),'枚举')
        def name(buf):
            return bytes(buf).split(b'\0')[0].decode(errors='replace')
        found=[]
        for i in range(devices.nDeviceNum):
            info=devices.pDeviceInfo[i].contents
            usb=info.SpecialInfo.stUsb3VInfo
            sn=name(usb.chSerialNumber)
            if not serial or sn==serial:
                found.append(info)
                print(f'{len(found)}. {name(usb.chModelName)} ({sn})')
        if not found:
            raise RuntimeError('未找到匹配的 MVS USB 工业相机，请检查数据线和驱动。')
        index=input('请选择工业相机序号：').strip() if len(found)>1 else '1'
        if not index.isdecimal() or not 1<=int(index)<=len(found):
            raise ValueError('工业相机序号无效')
        self.check(c.MV_CC_CreateHandle(found[int(index)-1]),'创建句柄')
        self.cleanup.append(c.MV_CC_DestroyHandle)
        self.check(c.MV_CC_OpenDevice(s.MV_ACCESS_Exclusive,0),'打开相机')
        self.cleanup.append(c.MV_CC_CloseDevice)
        for key,expected in [('TriggerMode',0),('AcquisitionMode',2)]:
            value=s.MVCC_ENUMVALUE()
            self.check(c.MV_CC_GetEnumValue(key,value),key)
            if value.nCurValue!=expected:
                raise RuntimeError('请在 MVS 中关闭触发模式、选择连续采集，然后断开相机再试。')
        rate=s.MVCC_FLOATVALUE()
        self.check(c.MV_CC_GetFloatValue('ResultingFrameRate',rate),'读取帧率')
        self.fps=float(rate.fCurValue)
        if not math.isfinite(self.fps) or self.fps<=1:
            raise ValueError('相机返回的帧率无效')
        self.colors={s.PixelType_Gvsp_BayerGB8:cv2.COLOR_BayerGBRG2BGR,
                     s.PixelType_Gvsp_BayerGR8:cv2.COLOR_BayerGRBG2BGR,
                     s.PixelType_Gvsp_BayerRG8:cv2.COLOR_BayerRGGB2BGR,
                     s.PixelType_Gvsp_BayerBG8:cv2.COLOR_BayerBGGR2BGR,
                     s.PixelType_Gvsp_Mono8:cv2.COLOR_GRAY2BGR}
        self.check(c.MV_CC_StartGrabbing(),'启动采集')
        self.cleanup.append(c.MV_CC_StopGrabbing)
        self.grabbing=True
        print(f'MVS 相机已连接，设备报告 {self.fps:.3f} FPS')

    def isOpened(self):
        return self.grabbing

    def get(self,prop):
        return self.fps if prop==cv2.CAP_PROP_FPS else 0

    def read(self):
        f=self.sdk.MV_FRAME_OUT()
        self.check(self.cam.MV_CC_GetImageBuffer(f,1500),'取帧')
        try:
            info=f.stFrameInfo
            w,h,fmt=info.nWidth,info.nHeight,info.enPixelType
            if not f.pBufAddr or w*h==0 or info.nFrameLen<w*h:
                raise RuntimeError('MVS 返回不完整图像')
            if fmt not in self.colors:
                raise ValueError('请在 MVS 将像素格式设为 Bayer 8 位或 Mono8 后重试。')
            raw=np.ctypeslib.as_array(f.pBufAddr,shape=(h,w))
            image=cv2.cvtColor(raw,self.colors[fmt])
            if self.last_id is not None:
                gap=info.nFrameNum-self.last_id-1
                if gap>0:
                    self.missed+=gap
            self.last_id=info.nFrameNum
            return True,image
        finally:
            self.cam.MV_CC_FreeImageBuffer(f)

    def release(self):
        self.grabbing=False
        while self.cleanup:
            self.cleanup.pop()()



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


def connection_error(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return {
            401: "用户名或密码错误，请填写手机软件设置中的账号。",
            403: "手机拒绝访问，请检查手机软件的用户名、密码和访问设置。",
            404: "找不到视频地址，请确认使用 Android IP Camera 及正确端口。",
            503: "手机视频服务未启动，或用户名密码未配置，请检查手机设置。",
        }.get(exc.code, f"手机返回 HTTP {exc.code}，请先在电脑浏览器确认画面。")
    if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
        return "连接失败或超时。请确认手机服务已启动、电脑与手机在同一 Wi-Fi，且网址协议及端口正确。"
    return str(exc)




# v3.2.0：独立左侧工具栏、刚性位形约束和可恢复的导出。
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from pathlib import Path
import queue
import json
from itertools import combinations


def find_markers(frame, outline):
    """只在手绘多边形内比较颜色边界，返回原图中心、半径及遮罩。"""
    poly=np.asarray(outline,np.int32)
    if len(poly)<3 or abs(cv2.contourArea(poly))<150:
        raise ValueError('圈选过小，请按住左键围住三个标记。')
    x0,y0,w,h=cv2.boundingRect(poly)
    mask=np.zeros((h,w),np.uint8)
    cv2.fillPoly(mask,[poly-(np.array([x0,y0],np.int32))],255)
    patch=cv2.bitwise_and(frame[y0:y0+h,x0:x0+w],frame[y0:y0+h,x0:x0+w],mask=mask)
    lab=cv2.cvtColor(patch,cv2.COLOR_BGR2LAB)
    inner=cv2.erode(mask,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    items=[]
    total=cv2.countNonZero(mask)
    for plane in cv2.split(cv2.GaussianBlur(lab,(5,5),1)):
        edges=cv2.Canny(plane,24,60,L2gradient=True)
        edges=cv2.bitwise_and(edges,inner)
        # 模糊边界可能不闭合；用圈内自适应阈值补充封闭轮廓。
        level,_=cv2.threshold(plane[inner>0],0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        contours=[]
        for binary in (edges,cv2.compare(plane,level,cv2.CMP_GT),cv2.compare(plane,level,cv2.CMP_LE)):
            contours.extend(cv2.findContours(binary & inner,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
        for shape in contours:
            area=cv2.contourArea(shape)
            if not 15<=area<=total*.14:continue
            per=cv2.arcLength(shape,True)
            circ=4*math.pi*area/(per*per)
            if circ<.55:continue
            x,y,bw,bh=cv2.boundingRect(shape)
            if max(bw,bh)>1.9*min(bw,bh):continue
            m=cv2.moments(shape)
            cx,cy=m['m10']/area,m['m01']/area
            r=math.sqrt(area/math.pi)
            if cv2.pointPolygonTest(poly,(cx+x0,cy+y0),True)<r+1:continue
            k=math.ceil(1.65*r)
            sy,sx=np.s_[max(0,int(cy)-k):min(h,int(cy)+k+1),max(0,int(cx)-k):min(w,int(cx)+k+1)]
            yy,xx=np.ogrid[sy,sx]
            d=((xx-cx)**2+(yy-cy)**2)/(r*r)
            ring=(d>1.45)&(d<2.65)&(mask[sy,sx]>0)
            if ring.sum()<10:continue
            samples=lab[sy,sx]
            color=np.median(samples[d<.38],axis=0)
            contrast=np.linalg.norm(color-np.median(samples[ring],axis=0))
            if contrast<20:continue
            score=circ+.6*min(contrast/90,1)
            items.append((score,np.array([cx+x0,cy+y0]),r,color))
    distinct=[]
    for item in sorted(items,key=lambda d:-d[0]):
        if all(math.dist(item[1],p[1])>max(item[2],p[2]) for p in distinct):
            distinct.append(item)
        if len(distinct)==24:break
    choices=[]
    for group in combinations(distinct,3):
        pts=np.array([a[1] for a in group],np.float32)
        radii=[a[2] for a in group]
        sides=[math.dist(a[1],b[1]) for a,b in combinations(group,2)]
        if min(sides)<2.2*max(radii) or max(radii)>min(radii)*1.85:continue
        ratio=min(sides)/max(sides)
        if cv2.contourArea(pts)<.09*max(sides)**2:continue
        spread=max(math.dist(a[3],b[3]) for a,b in combinations(group,2))
        score=sum(a[0] for a in group)/3+.55*ratio+.45*min(radii)/max(radii)-.25*min(1,spread/80)
        choices.append((score,group))
    choices.sort(key=lambda a:-a[0])
    if not choices:
        raise ValueError('未找到三个清晰且独立的圆形标记。请重新圈选，边缘留出少量空白。')
    if len(choices)>1 and choices[0][0]-choices[1][0]<.09:
        raise ValueError('圈内有多组三点难以区分，请排除干扰后重圈。')
    group=choices[0][1]
    center=np.mean([a[1] for a in group],axis=0)
    ordered=sorted(group,key=lambda a:math.atan2(*(a[1]-center)[::-1]))
    i=min(range(3),key=lambda j:ordered[j][1][1])
    ordered=ordered[i:]+ordered[:i]
    return [a[1].tolist() for a in ordered],[max(3,round(a[2])) for a in ordered],(x0,y0,mask)



class RigidTracker:
    """取样颜色标记检测负责图像证据，光流负责定位引导，刚性拟合负责位形。"""
    def __init__(self, frame, points, h, radii, roi=None):
        self.h=np.asarray(h,np.float64)
        self.inv=np.linalg.inv(self.h)
        self.radii=np.asarray(radii,float)
        self.pose=np.eye(3)
        self.pixel=np.asarray(points,np.float32)
        self.trusted=np.ones(3,bool)
        self.counts=np.zeros(3,int)
        self.velocity=np.zeros((3,2),np.float32)
        self.pending=np.zeros(3,bool)
        self.areas=np.ones(3)
        self.roi=roi
        if roi is not None:
            x,y,mask=roi
            rh,rw=mask.shape
            crop=frame[y:y+rh,x:x+rw]
            hsv=cv2.cvtColor(cv2.bitwise_and(crop,crop,mask=mask),cv2.COLOR_BGR2HSV)
            sample_points=self.pixel-[x,y]
        else:
            hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            sample_points=self.pixel
        self.color_profiles=[self.sample_color(hsv,p) for p in sample_points]
        self.ranges=[self.hsv_ranges(p) for p in self.color_profiles]
        detections=self.detect_regions(frame,[(p,max(20,float(r)*1.6)) for p,r in zip(self.pixel,self.radii)])
        self.roi=None  # 仅初始化限于圈内，运动后按跟踪点搜索。
        picked=[]
        for i,p in enumerate(self.pixel):
            options=sorted([(np.linalg.norm(d['p']-p),j) for j,d in enumerate(detections)
                            if i in d['profiles'] and np.linalg.norm(d['p']-p)<=max(12,self.radii[i]*1.6)])
            if not options:
                raise ValueError(f'{i+1} 号圆附近没有清楚的取样颜色标记，请对准取样颜色点再确认。')
            if len(options)>1 and options[1][0]-options[0][0]<3:
                raise ValueError(f'{i+1} 号圆附近存在多个取样颜色候选，请更准确地对准。')
            picked.append(options[0][1])
        if len(set(picked))!=3:
            raise ValueError('三个圆必须分别对准三个不同的取样颜色标记。')
        selected=[detections[j] for j in picked]
        self.pixel=np.array([d['p'] for d in selected],np.float32)
        self.areas=np.array([d['area'] for d in selected],float)
        self.reference=to_world(self.pixel,self.h).astype(float)
        if not np.isfinite(self.reference).all() or cv2.contourArea(self.reference.astype(np.float32))<1e-6:
            raise ValueError('标定或三点位形无效，请检查坐标。')
        self.initial_pixel=self.pixel.copy()
        # fit 返回单位 pose；同一标定下重复投影的面积比例恒定。
        self.fixed_scales=[self.area_scale(i,self.pose) for i in range(3)]
        self.initial={'points':self.pixel.tolist(),'homography':self.h.tolist(),
                      'world_shape':self.reference.tolist(),'hsv_profiles':self.color_profiles,
                      'marker_areas':self.areas.tolist()}
        self.diagnostics=[]
        self.last_diag={}
        self.previous_raw=frame
        self.failure_frame=None
        self.source_frame=None

    @staticmethod
    def sample_color(hsv,point):
        x,y=np.rint(point).astype(int)
        if x<2 or y<2 or x>=hsv.shape[1]-2 or y>=hsv.shape[0]-2:
            raise ValueError('取色中心过于靠近边缘，请重新对准标记。')
        yy,xx=np.mgrid[-2:3,-2:3]
        values=hsv[y-2:y+3,x-2:x+3][xx*xx+yy*yy<=4].astype(float)
        saturation=float(np.median(values[:,1]))
        brightness=float(np.median(values[:,2]))
        # 色相为环形量，红色跨越 0/179 时也能正确采样。
        angle=values[:,0]*np.pi/90
        hue=float((np.arctan2(np.sin(angle).mean(),np.cos(angle).mean())*90/np.pi)%180)
        delta=np.abs((values[:,0]-hue+90)%180-90)
        tolerance=float(np.clip(np.percentile(delta,90)+6,14,20))
        return dict(h=hue,h_tolerance=tolerance,chromatic=saturation>=50,
                    s_low=max(0,saturation*.32),s_high=min(255,saturation+90),
                    v_low=max(0,brightness*.35),v_high=min(255,brightness+100))

    @staticmethod
    def hsv_ranges(p):
        # 预先按原判定计算 180 个离散色相，跨红色边界时拆成两段。
        hue=np.arange(180,dtype=float)
        valid=np.abs((hue-p['h']+90)%180-90)<=p['h_tolerance']
        if not p['chromatic']: valid[:]=True
        edges=np.flatnonzero(np.diff(np.r_[False,valid,False])).tolist()
        return [((lo,math.ceil(p['s_low']),math.ceil(p['v_low'])),
                 (hi-1,math.floor(p['s_high']),math.floor(p['v_high'])))
                for lo,hi in zip(edges[::2],edges[1::2])]

    def detect(self,hsv,initial=False,area_limit=None,valid=None):
        masks=[]
        for ranges in self.ranges:
            mask=cv2.inRange(hsv,*ranges[0])
            for limits in ranges[1:]: cv2.bitwise_or(mask,cv2.inRange(hsv,*limits),dst=mask)
            masks.append(mask.view(np.bool_))
        mask=np.logical_or.reduce(masks).astype(np.uint8)*255
        if valid is not None:mask &= valid
        n,labels,stats,centers=cv2.connectedComponentsWithStats(mask,8)
        result=[]
        hh,ww=mask.shape
        for j in range(1,n):
            x,y,w,h,area=stats[j]
            if area<6 or area>(area_limit if area_limit is not None else max(1000,hh*ww*.002)) or w<2 or h<2:
                continue
            fill=area/(w*h)
            aspect=max(w/h,h/w)
            if fill<.3 or aspect>3.5 or x==0 or y==0 or x+w>=ww or y+h>=hh:
                continue
            component=labels[y:y+h,x:x+w]==j
            result.append({'p':centers[j].astype(np.float32),'area':float(area),
                           'profiles':[k for k,m in enumerate(masks) if np.count_nonzero(m[y:y+h,x:x+w] & component)>=.6*int(area)]})
        return result

    def detect_regions(self,frame,regions):
        # 合并相交搜索框，避免同一标记被重复编号；边缘留白避免截断标记。
        hh,ww=frame.shape[:2]
        boxes=[]
        for center,radius in regions:
            x,y=map(float,center); r=float(radius)+20
            box=[max(0,int(np.floor(x-r))),max(0,int(np.floor(y-r))),
                 min(ww,int(np.ceil(x+r+1))),min(hh,int(np.ceil(y+r+1)))]
            if box[0]>=box[2] or box[1]>=box[3]: continue
            changed=True
            while changed:
                changed=False
                for j,b in enumerate(boxes):
                    if box[0]<=b[2] and b[0]<=box[2] and box[1]<=b[3] and b[1]<=box[3]:
                        box=[min(box[0],b[0]),min(box[1],b[1]),max(box[2],b[2]),max(box[3],b[3])]
                        boxes.pop(j);changed=True;break
            boxes.append(box)
        result=[]
        for x0,y0,x1,y1 in boxes:
            valid=None
            if self.roi is not None:
                x,y,mask=self.roi
                x0,y0=max(x0,x),max(y0,y)
                x1,y1=min(x1,x+mask.shape[1]),min(y1,y+mask.shape[0])
                valid=mask[y0-y:y1-y,x0-x:x1-x]
            patch=frame[y0:y1,x0:x1]
            if valid is not None:patch=cv2.bitwise_and(patch,patch,mask=valid)
            hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
            for detection in self.detect(hsv,area_limit=max(1000,hh*ww*.002),valid=valid):
                detection['p']+=np.array([x0,y0],np.float32)
                result.append(detection)
        self.last_regions=boxes
        return result

    def area_scale(self,index,pose):
        # 平面内运动在斜拍图像中会改变标记的投影面积。
        p=self.initial_pixel[index]
        triangle=np.array([p,p+[1,0],p+[0,1]],np.float32)
        mapped=to_world(triangle,self.inv@pose@self.h)
        a,b=mapped[1]-mapped[0],mapped[2]-mapped[0]
        return max(.05,abs(float(a[0]*b[1]-a[1]*b[0])))

    def candidates(self,detections,index,seeds,radius,pose):
        expected=self.areas[index]*self.fixed_scales[index]
        out=[]
        for j,d in enumerate(detections):
            if index not in d['profiles']: continue
            ratio=d['area']/expected
            if not .25<=ratio<=4: continue
            distance=min(math.dist(d['p'],p) for p in seeds)
            if distance<=radius:
                quality=abs(math.log(ratio))*.2 + distance/max(radius,1)
                out.append((quality,j))
        return [j for _,j in sorted(out)[:5]]

    def local_match(self,detections,index,pixel,pose,gate):
        expected=self.areas[index]*self.fixed_scales[index]
        matches=[]
        for j,d in enumerate(detections):
            if index not in d['profiles']: continue
            distance=math.dist(d['p'],pixel)
            ratio=d['area']/expected
            if distance<=gate and .35<=ratio<=3:
                score=distance/gate + .2*abs(math.log(ratio))
                matches.append((score,j))
        matches.sort()
        if not matches or (len(matches)>1 and matches[1][0]-matches[0][0]<.2):
            return None
        return matches[0][1]

    def fit(self, observed, ids):
        # 相邻帧图像中的局部相似运动；测量坐标转换不参与强制拉回标记。
        a=self.pixel[ids].astype(float)
        b=to_world(observed,self.inv)[ids].astype(float)
        if len(ids)==2:
            # 两点相似变换的闭式解，复数乘法同时表示旋转和等比缩放。
            u,v=a[1]-a[0]; dx,dy=b[1]-b[0]
            denominator=max(2e-9,u*u+v*v)
            real=(u*dx+v*dy)/denominator
            imag=(u*dy-v*dx)/denominator
            pixel=(self.pixel-a[0])@np.array([[real,imag],[-imag,real]])+b[0]
            return np.eye(3),to_world(pixel,self.h),pixel.astype(np.float32)
        ac,bc=a.mean(0),b.mean(0)
        u,_,vt=np.linalg.svd((a-ac).T@(b-bc))
        rot=vt.T@u.T
        if np.linalg.det(rot)<0:
            vt[-1]*=-1
            rot=vt.T@u.T
        scale=float(np.sum((b-bc)*((a-ac)@rot.T))/max(1e-9,np.sum((a-ac)**2)))
        pixel=(self.pixel-ac)@rot.T*scale+bc
        return np.eye(3),to_world(pixel,self.h),pixel.astype(np.float32)

    def update(self,frame,required):
        self.last_diag={'source_frame':self.source_frame,'required':int(required)}
        try:
            result=self._update(frame,required)
        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
            self.last_diag['failure']=str(exc)
            self.failure_frame=frame.copy()
            self.diagnostics.append(self.last_diag)
            raise
        self.diagnostics.append(self.last_diag)
        self.previous_raw=frame
        return result

    def _update(self,frame,required):
        # 两帧使用完全相同的原图矩形；不缩放标记或标定坐标。
        height,width=frame.shape[:2]
        pad=int(np.clip(56+2*np.max(np.abs(self.velocity)),56,192))
        x,y=np.maximum(0,self.pixel.min(0).astype(int)-pad)
        right,bottom=self.pixel.max(0).astype(int)+pad+1
        roi=np.s_[y:min(height,bottom),x:min(width,right)]
        origin=np.array([x,y],np.float32)
        prev=cv2.cvtColor(self.previous_raw[roi],cv2.COLOR_BGR2GRAY)
        gray=cv2.cvtColor(frame[roi],cv2.COLOR_BGR2GRAY)
        old=(self.pixel-origin).reshape(-1,1,2)
        candidate=self.pixel.copy()
        flow_good=np.zeros(3,bool)
        flow_found=np.zeros(3,bool)
        errors=np.full(3,np.inf); fb=np.full(3,np.inf)
        try:
            new,status,err=cv2.calcOpticalFlowPyrLK(prev,gray,old,None,winSize=(31,31),maxLevel=4)
            if new is not None and status is not None:
                finite=np.isfinite(new.reshape(3,2)).all(1)
                flow_found=finite & status.ravel().astype(bool)
                candidate[flow_found]=new.reshape(3,2)[flow_found]+origin
                if err is not None:
                    errors=err.ravel()
                back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,prev,(candidate-origin).reshape(-1,1,2),None,winSize=(31,31),maxLevel=4)
                if back is not None and reverse is not None:
                    fb=np.linalg.norm(back.reshape(3,2)-old.reshape(3,2),axis=1)
                    flow_good=flow_found & reverse.ravel().astype(bool) & (fb<=2.5) & (errors<=35)
        except cv2.error:
            pass  # 光流异常仍尝试直接取样颜色标记识别。
        def numbers(values):
            return [float(v) if np.isfinite(v) else None for v in values]
        self.last_diag.update({'flow_found':flow_found.astype(int).tolist(),
                               'flow_valid':flow_good.astype(int).tolist(),
                               'flow_error':numbers(errors),'forward_backward':numbers(fb)})
        searches=[]
        regions=[]
        for i in range(3):
            radius=float(np.clip(max(32,self.radii[i]*3,np.linalg.norm(self.velocity[i])*2+16),32,120))
            seeds=[self.pixel[i],self.pixel[i]+self.velocity[i]]
            if flow_found[i] and np.linalg.norm(candidate[i]-self.pixel[i])<=radius*2:
                seeds.append(candidate[i])
            searches.append((seeds,radius))
            regions.extend((p,radius) for p in seeds)
        detections=self.detect_regions(frame,regions)
        self.last_diag['color_search_boxes']=self.last_regions
        self.last_diag['color_search_pixels']=sum((b[2]-b[0])*(b[3]-b[1]) for b in self.last_regions)
        lists=[self.candidates(detections,i,seeds,radius,self.pose) for i,(seeds,radius) in enumerate(searches)]
        self.last_diag['local_sampled_color_candidates']=[len(v) for v in lists]
        self.last_diag['candidate_centers']=[[detections[j]['p'].tolist() for j in ids] for ids in lists]
        anchors=np.flatnonzero(self.trusted)
        full_fits={}
        previous_world=to_world(self.pixel,self.h)
        models=[]; rejected_length=0; rejected_geometry=0
        # 仅三个检测且各自唯一时，完整匹配只可能有一种编号。
        unique=(len(detections)==3 and all(len(v)==1 for v in lists)
                and len({v[0] for v in lists})==3)
        for i,j in combinations(anchors,2):
            if unique and models and models[-1][5].all() and len(anchors)==3:
                break
            for ai in lists[i]:
                for aj in lists[j]:
                    if ai==aj:
                        continue
                    observed=self.reference.copy()
                    pair=to_world([detections[ai]['p'],detections[aj]['p']],self.h)
                    if not np.isfinite(pair).all():
                        continue
                    ratio=np.linalg.norm(pair[0]-pair[1])/max(1e-9,np.linalg.norm(previous_world[i]-previous_world[j]))
                    if not .9<=ratio<=1.1:
                        rejected_length+=1
                        continue
                    observed[i],observed[j]=pair
                    pose,world,pixel=self.fit(observed,[i,j])
                    if not np.isfinite(pixel).all():
                        continue
                    span=sorted(math.dist(pixel[a],pixel[b]) for a,b in combinations(range(3),2))[1]
                    gate=max(4,min(18,span*.1))
                    # 联合位形给出第三点的局部搜索位置，即使其光流完全失败也可重新捕获。
                    matches=[self.local_match(detections,k,pixel[k],pose,gate) for k in range(3)]
                    if matches[i]!=ai or matches[j]!=aj:
                        rejected_geometry+=1
                        continue
                    used=[v for v in matches if v is not None]
                    if len(set(used))!=len(used):
                        continue
                    supported=np.array([v is not None for v in matches])
                    ids=np.flatnonzero(supported & self.trusted)
                    if len(ids)==3:
                        key=tuple(matches)
                        if key not in full_fits:
                            obs=to_world([detections[v]['p'] for v in matches],self.h)
                            ratios=[np.linalg.norm(obs[a]-obs[b])/max(1e-9,np.linalg.norm(previous_world[a]-previous_world[b])) for a,b in combinations(range(3),2)]
                            fit=self.fit(obs,[0,1,2])
                            valid=all(.9<=v<=1.1 for v in ratios) and np.isfinite(fit[2]).all()
                            error=max(np.linalg.norm(detections[matches[k]]['p']-fit[2][k]) for k in range(3)) if valid else math.inf
                            full_fits[key]=(fit,error)
                        (full_pose,full_world,full_pixel),error=full_fits[key]
                        full_ok=error<=gate
                        if full_ok:
                            pose,world,pixel=full_pose,full_world,full_pixel
                        else:
                            # 第三点不一致时保留已验证的两点模型，不能因此否决整帧。
                            third=next(k for k in range(3) if k not in (i,j))
                            matches[third]=None
                            supported[third]=False
                            ids=np.array([i,j])
                    residual=np.mean([np.linalg.norm(detections[matches[k]]['p']-pixel[k])/gate for k in ids])
                    flow_cost=np.mean([min(2,np.linalg.norm(detections[matches[k]]['p']-candidate[k])/gate) for k in ids if flow_good[k]]) if any(flow_good[ids]) else 0.
                    continuity=float(np.linalg.norm(pixel-self.pixel-self.velocity,axis=1).mean()/max(span,1))
                    # 运动连续性仅用于相近方案排序，碰撞瞬间不作硬否决。
                    score=len(ids)*3 + supported.sum()*.3 - residual*.4 - flow_cost*.15 - min(continuity,3)*.05
                    models.append((score,pose,world,pixel,matches,supported,gate))
        self.last_diag.update({'length_rejections':rejected_length,'geometry_rejections':rejected_geometry,'valid_models':len(models)})
        if not models:
            raise ValueError('取样颜色重识别后仍不足两个可靠点通过位形检查；请保存诊断后重新标记。')
        models.sort(key=lambda m:m[0],reverse=True)
        best=models[0]
        score,pose,world,pixel,matches,supported,gate=best
        for other in models[1:]:
            if score-other[0]>.12:
                break
            if matches!=other[4] and np.max(np.linalg.norm(pixel-other[3],axis=1))>gate:
                raise ValueError('存在不同编号/位置的近似匹配方案，无法唯一确定，已暂停。')
        previously_trusted=self.trusted.copy()
        trusted=previously_trusted & supported
        self.counts[trusted]=0
        self.pending[:]=False
        for i in np.flatnonzero(~trusted):
            # 只累计真正检测到取样颜色区域且符合当前刚性模型的帧。
            if supported[i]:
                self.counts[i]+=1
                self.pending[i]=True
                if self.counts[i]>=required:
                    trusted[i]=True
                    self.pending[i]=False
                    self.counts[i]=0
            else:
                self.counts[i]=0
        # 恢复后的点从下一帧才参与拟合，本帧位形已由原可靠点确定。
        # 有直接图像证据时使用检测中心；只有缺失点使用预测。
        for k,j in enumerate(matches):
            if j is not None:
                pixel[k]=detections[j]['p']
        world=to_world(pixel,self.h)
        self.velocity=(pixel-self.pixel).astype(np.float32)
        self.pixel=pixel.astype(np.float32)
        self.pose=pose
        self.trusted=trusted
        self.last_diag.update({'detected_centers':[None if j is None else detections[j]['p'].tolist() for j in matches],
                               'corrected_centers':pixel.tolist(),'trusted':trusted.astype(int).tolist(),
                               'pending':self.pending.astype(int).tolist(),'recovery_counts':self.counts.tolist(),
                               'routes':['geometry_prediction' if not supported[i] else 'sampled_color+flow' if flow_good[i] else 'sampled_color_reacquire' for i in range(3)]})
        return self.pixel,world,trusted.copy()


class CenteredMotion:
    """跨度N表示两端相隔N个采样间隔，结果归属中间帧。"""
    def __init__(self, span, fps):
        from collections import deque
        if not isinstance(span,int) or span<2 or span>120 or span%2:
            raise ValueError('差分跨度必须为2～120之间的偶数')
        if not math.isfinite(fps) or fps<=0:
            raise ValueError('帧率必须为正数')
        self.span,self.fps=span,float(fps)
        self.samples=deque(maxlen=span+1)
        self.unwrapped=None
        self.last_angle=None
        self.latest=None

    def add(self,row):
        angle=row[9]
        self.unwrapped=angle if self.last_angle is None else self.unwrapped+math.atan2(math.sin(angle-self.last_angle),math.cos(angle-self.last_angle))
        self.last_angle=angle
        self.samples.append((row,self.unwrapped))
        if len(self.samples)<self.span+1: return
        first,last=self.samples[0],self.samples[-1]
        middle=self.samples[self.span//2][0]
        dt=self.span/self.fps
        middle[10]=(last[0][7]-first[0][7])/dt
        middle[11]=(last[0][8]-first[0][8])/dt
        middle[12]=(last[1]-first[1])/dt
        middle[17]=dt
        middle[18]=1
        middle[19]=int(all(all(sample[0][13:16]) for sample in self.samples))
        self.latest=middle.copy()


class StableApp(App):
    def __init__(self, first, fps):
        super().__init__(first, fps)
        self.required = 3
        self.diff_span = 10
        self.motion = None
        self.live_source = False
        self.tracker = None
        self.tracking_lost = False
        self.trust = np.ones(3,bool)
        self.init_corners()

    def init_corners(self):
        hh,ww=self.clean_frame.shape[:2]
        self.corners=[[ww*.1,hh*.1],[ww*.9,hh*.1],[ww*.9,hh*.9],[ww*.1,hh*.9]]
        self.drag=None
        self.calib_frozen=False
        self.outline=[]
        self.proposal=None
        self.drawing=False
        self.message='拖动四角：1左上、2右上、3右下、4左下；首次拖动冻结画面，调整后点击确认。'

    def validate_corners(self):
        pts=np.asarray(self.corners,np.float32)
        if pts.shape!=(4,2) or not np.isfinite(pts).all() or not cv2.isContourConvex(pts) or abs(cv2.contourArea(pts))<4:
            raise ValueError('四角不可交叉、重合或共线，请按1左上、2右上、3右下、4左下调整。')

    def reset(self):
        super().reset()
        self.motion=None
        self.init_corners()

    def motion_text(self):
        prefix=f'采样 Δt={1/self.fps:.6f}s   跨度={self.diff_span}帧'
        if self.live_source:
            prefix+='  实时源按名义fps估计'
        row=self.motion.latest if self.motion else None
        if row is None:
            return prefix+'\nx=—  y=—\nvx=—  vy=—  ω=—\n等待中心差分所需后续帧'
        quality='窗口含预测点' if not row[19] else '窗口点均可靠'
        return (prefix+f'\n中心帧时间 t={row[0]:.6f}s  {quality}'
                +f'\nx={row[7]:.4f}  y={row[8]:.4f}'
                +f'\nvx={row[10]:.4f}  vy={row[11]:.4f}  ω={row[12]:.4f} rad/s'
                +'\n位置为标定单位；速度为标定单位/s')

    def draw_buttons(self, image):
        pass

    def mouse(self, event, x, y):
        if self.state == 'POINTS':
            if event==cv2.EVENT_LBUTTONDOWN:
                self.new_selection()
                self.outline=[(x,y)]
                self.drawing=True
            elif event==cv2.EVENT_MOUSEMOVE and self.drawing:
                if math.dist(self.outline[-1],(x,y))>=2:self.outline.append((x,y))
            elif event==cv2.EVENT_LBUTTONUP and self.drawing:
                self.finish_selection()
        elif self.state == 'CALIB':
            if event==cv2.EVENT_LBUTTONDOWN:
                distances=np.linalg.norm(np.asarray(self.corners)-[x,y],axis=1)
                i=int(np.argmin(distances))
                if distances[i]<=getattr(self,'corner_hit_radius',20):
                    self.drag=('corner',i)
                    self.calib_frozen=True
                    self.message='画面已固定，可继续拖动四角，完成后点击确认。重新标记可恢复预览。'
            elif event==cv2.EVENT_MOUSEMOVE and self.drag and self.drag[0]=='corner':
                hh,ww=self.clean_frame.shape[:2]
                self.corners[self.drag[1]]=[float(np.clip(x,0,ww-1)),float(np.clip(y,0,hh-1))]
            elif event==cv2.EVENT_LBUTTONUP:
                self.drag=None

    def new_selection(self):
        self.drag=None
        self.points=[]
        self.radii=[]
        self.proposal=None
        self.outline=[]
        self.drawing=False
        self.message='按住鼠标左键，沿圆盘外围圈住三个标记，松开后识别。'

    def finish_selection(self):
        self.drawing=False
        try:
            pts,radii,roi=find_markers(self.clean_frame,self.outline)
            proposal=RigidTracker(self.clean_frame,pts,self.h,radii,roi)
            if any(math.dist(q,p)>max(2,.55*r) for q,p,r in zip(proposal.pixel,pts,radii)):
                raise ValueError('颜色中心与边界不符，请避开反光并重圈。')
            self.points=proposal.pixel.tolist()
            self.radii=radii
            proposal.initial['selection']=[list(p) for p in self.outline]
            self.proposal=proposal
            self.message='已识别 3 点，尚未追踪。请核对圆心和编号，正确后点击「确认三点并追踪」，或直接重圈。'
        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
            self.message='识别未通过：'+str(exc)+' 可直接重圈。'

    def confirm(self):
        if self.state == 'POINTS':
            if self.proposal is None:raise ValueError('请先圈选并识别三个标记。')
            motion=CenteredMotion(self.diff_span,self.fps)
            self.tracker=self.proposal
            self.proposal=None
            self.motion=motion
            self.tracker.initial.update({'difference_span':self.diff_span,'sample_dt':1/self.fps,
                                         'difference_dt':self.diff_span/self.fps,'time_basis':'nominal_fps',
                                         'live_source':self.live_source})
            self.points = self.tracker.pixel.tolist()
            self.tracking_lost = False
            self.trust = np.ones(3,bool)
        super().confirm()

    def start(self):
        if self.state=='STOP':
            if len(self.records)>=int(self.fps*MAX_SECONDS):
                raise ValueError('本段已满，请保存后重新标记。')
            if self.tracking_lost:
                raise ValueError('追踪已丢失，请点击重新标记。')
            # 同一追踪段暂停/继续不清空已有记录。
            self.state='RUN'
            self.message='继续追踪'

    def idle_image(self):
        if self.state=='POINTS':
            out=self.clean_frame.copy()
            if len(self.outline)>1:
                cv2.polylines(out,[np.int32(self.outline)],not self.drawing,(245,210,50),2,cv2.LINE_AA)
            if self.proposal is not None:
                pts=np.rint(self.points).astype(np.int32)
                cv2.polylines(out,[pts],True,(100,240,200),1,cv2.LINE_AA)
                for i,(p,r) in enumerate(zip(pts,self.radii),1):
                    cv2.circle(out,tuple(p),r,(0,255,255),2,cv2.LINE_AA)
                    cv2.drawMarker(out,tuple(p),(0,255,255),cv2.MARKER_CROSS,7,1)
                    for color,thick in [((0,0,0),4),((0,255,255),2)]:
                        cv2.putText(out,str(i),(p[0]+r+3,p[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.7,color,thick,cv2.LINE_AA)
            return out
        original = self.frame
        self.frame = self.clean_frame
        try:
            return super().idle_image()
        finally:
            self.frame = original

    def track_frame(self, frame):
        try:
            self.saved=False
            self.tracker.source_frame=getattr(self, "source_frame", None)
            pixel, world, trust = self.tracker.update(frame, self.required)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            self.clean_frame = frame.copy()
            self.frame = frame
            self.state='STOP'
            self.tracking_lost=True
            self.message=str(exc)
            return self.idle_image()
        self.trust = trust
        self.clean_frame=frame
        self.frame=frame.copy()
        self.points=pixel.tolist()
        self.prev_points=pixel.reshape(-1,1,2)
        center=world.mean(0)
        theta=math.atan2(world[0,1]-center[1],world[0,0]-center[0])
        vx=vy=omega=float('nan')
        for i,p in enumerate(pixel):
            color=(60,220,80) if trust[i] else ((255,200,40) if self.tracker.pending[i] else (0,170,255))
            q=tuple(np.round(p).astype(int))
            cv2.circle(self.frame,q,self.radii[i],color,2)
            cv2.putText(self.frame, f'{i+1} '+('OK' if trust[i] else 'CHECK' if self.tracker.pending[i] else 'PRED'),(q[0]+12,q[1]),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
        self.message=f'可靠点 {int(trust.sum())}/3；恢复计数 {self.tracker.counts.tolist()}'
        row=[self.frame_id/self.fps,*world.reshape(-1),*center,theta,vx,vy,omega,*trust.astype(int),self.diff_span,float('nan'),0,0]
        self.motion.add(row)
        if len(self.frames)<int(self.fps*MAX_SECONDS):
            if hasattr(self,'pipeline'):
                jpeg=self.pipeline.encode(self.frame)
                ok=True
            else:
                ok,jpeg=cv2.imencode('.jpg',self.frame)
            if not ok:
                self.state='STOP'
                self.message='帧编码失败，已暂停；已有结果可保存'
            else:
                self.frames.append(jpeg if hasattr(jpeg,"result") else jpeg.tobytes())
                self.records.append(row)  # 视频和 CSV 同时入队，严格一帧一行。
                self.saved=False
        self.frame_id+=1
        if len(self.records)>=int(self.fps*MAX_SECONDS):
            self.state='STOP'
            self.message='已达到单段 30 秒记录上限，追踪暂停。请保存后重新标记。'
        return self.frame


def export_motion_lines(row):
    def value(v):
        return f'{float(v):.4f}' if math.isfinite(float(v)) else '--'
    valid=bool(row[18]) and all(math.isfinite(float(v)) for v in row[10:13])
    lines=[f't = {float(row[0]):.6f} s',
           'x = '+value(row[7])+'    y = '+value(row[8]),
           'vx = '+(value(row[10]) if valid else '--'),
           'vy = '+(value(row[11]) if valid else '--'),
           'w (omega) = '+(value(row[12]) if valid else '--')+' rad/s',
           f'Central difference: N = {int(row[16])}',
           'Position: calib. unit; velocity: unit/s',
           ('Window contains predicted points' if not row[19] else 'Window points reliable') if valid else 'Velocity unavailable: incomplete window']
    return lines


def draw_export_motion(image,row):
    # 导出时使用已回填的对应行；不把实时面板中较早帧的速度贴到当前帧。
    lines=export_motion_lines(row)
    height,width=image.shape[:2]
    font=cv2.FONT_HERSHEY_SIMPLEX
    scale=max(.3,min(.75,width/1624*.75))
    thickness=1
    margin=max(2,min(12,width//40,height//40))
    pad=margin
    max_width=max(cv2.getTextSize(line,font,scale,thickness)[0][0] for line in lines)
    # 限制面板大小，并保持小尺寸视频不越界。
    scale*=min(1.,max(1,width-4*margin)/max(1,max_width))
    line_height=max(1,int(round(30*scale/.75)))
    if line_height*len(lines)+2*pad>height-2*margin:
        scale*=max(.01,(height-2*margin-2*pad)/(line_height*len(lines)))
        line_height=max(1,int(round(30*scale/.75)))
    max_width=max(cv2.getTextSize(line,font,scale,thickness)[0][0] for line in lines)
    box_width=min(width-2*margin,max_width+2*pad)
    box_height=min(height-2*margin,line_height*len(lines)+2*pad)
    x=max(0,width-margin-box_width);y=margin
    cv2.rectangle(image,(x,y),(min(width-1,x+box_width),min(height-1,y+box_height)),(30,24,16),-1)
    for i,line in enumerate(lines):
        cv2.putText(image,line,(x+pad,y+pad+(i+1)*line_height-int(line_height*.2)),
                    font,scale,(240,240,240),thickness,cv2.LINE_AA)
    return image


def write_records(path, records):
    partial=path.with_suffix('.csv.part')
    with partial.open('x',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f)
        out.writerow(['time','p1_x','p1_y','p2_x','p2_y','p3_x','p3_y','center_x','center_y','theta','vx','vy','omega','p1_reliable','p2_reliable','p3_reliable','difference_span','difference_dt','velocity_valid','velocity_window_reliable'])
        out.writerows(records)
        f.flush()
        os.fsync(f.fileno())
    partial.replace(path)


def video_images(frames, records):
    if not frames or len(frames)!=len(records):
        raise ValueError('视频帧与数据行数量不符')
    shape=None
    for i,(item,row) in enumerate(zip(frames,records),1):
        if hasattr(item,'result'):
            item=item.result()
        image=cv2.imdecode(np.frombuffer(item,np.uint8),1)
        if image is None or (shape and image.shape!=shape):
            raise ValueError(f'第 {i} 帧无法解码或尺寸不一致')
        shape=image.shape
        h,w=shape[:2]
        image=draw_export_motion(image,row)
        if h%2 or w%2:
            image=cv2.copyMakeBorder(image,0,h%2,0,w%2,cv2.BORDER_REPLICATE)
        yield image


def export_video(frames,records,fps,base,progress):
    from fractions import Fraction
    from itertools import chain
    try:
        import av
        h264='libx264' in av.codecs_available
    except (ImportError,OSError):
        h264=False
    ext='.mp4' if h264 else '.avi'
    final=base.with_suffix(ext)
    temporary=base.with_suffix('.partial'+ext)
    total=len(records)
    images=video_images(frames,records)
    first=next(images)
    height,width=first.shape[:2]
    def report(stage,i):
        if i==1 or i%10==0 or i==total:
            progress(f'CSV 已保存 · {stage} {i}/{total}（{i/total:.0%}）')
    if h264:
        # 每半秒写入一个独立片段，异常终止时已完成片段仍有索引。
        rate=Fraction(str(fps)).limit_denominator(10000)
        options={'movflags':'+frag_keyframe+empty_moov+default_base_moof','flush_packets':'1'}
        with av.open(str(temporary),'w',format='mp4',options=options) as container:
            stream=container.add_stream('libx264',rate=rate)
            stream.width,stream.height=width,height
            stream.pix_fmt='yuv420p'
            stream.codec_context.gop_size=max(1,round(fps/2))
            stream.options={'preset':'veryfast','crf':'17','tune':'zerolatency'}
            for i,image in enumerate(chain((first,),images),1):
                frame=av.VideoFrame.from_ndarray(image,format='bgr24')
                frame.pts=i-1
                frame.time_base=1/rate
                for packet in stream.encode(frame):
                    container.mux(packet)
                report('编码 H.264',i)
            for packet in stream.encode():
                container.mux(packet)
    else:
        writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'MJPG'),fps,(width,height))
        try:
            if not writer.isOpened():
                raise RuntimeError('AVI 编码器不可用，请安装 av 或检查保存路径')
            for i,image in enumerate(chain((first,),images),1):
                writer.write(image)
                report('编码 AVI',i)
        finally:
            writer.release()
    check=cv2.VideoCapture(str(temporary))
    try:
        measured=check.get(cv2.CAP_PROP_FPS)
        if not check.isOpened() or not math.isclose(measured,fps,rel_tol=.001,abs_tol=.002):
            raise RuntimeError(f'视频打开或帧率校验失败：{measured:g} / {fps:g}')
        for i in range(1,total+1):
            ok,img=check.read()
            if not ok or img.shape[:2]!=(height,width):
                raise RuntimeError(f'第 {i} 帧回读失败')
            report('逐帧校验',i)
        if check.read()[0]:
            raise RuntimeError('视频帧数多于数据行数')
    finally:
        check.release()
    temporary.replace(final)
    return final


def export_segment(frames,records,fps,folder):
    files=export_bundle(frames,records,fps,folder,None,(),None,None)
    return tuple(files)


def export_bundle(frames,records,fps,folder,initial,diagnostics,before,failure,progress=lambda text:None):
    folder=Path(folder)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    base=folder/('追踪_'+stamp)
    files=[]
    errors=[]
    if records:
        progress('正在保存 CSV…')
        path=base.with_suffix('.csv')
        write_records(path,records)
        files.append(path)
    if initial is not None:
        progress('正在保存诊断…')
        stem='诊断_v3.2.0_'+stamp
        try:
            info=folder/(stem+'.json')
            temp=info.with_suffix('.json.part')
            with temp.open('x',encoding='utf-8') as f:
                json.dump({'initial':initial,'fps':fps,'frames':diagnostics},f,ensure_ascii=False,allow_nan=False)
            temp.replace(info)
            files.append(info)
            for name,frame in (('失败前一帧',before),('失败帧',failure)):
                if frame is not None:
                    path=folder/(stem+'_'+name+'.png')
                    ok,encoded=cv2.imencode('.png',frame)
                    if not ok:raise ValueError('诊断图像编码失败')
                    path.write_bytes(encoded.tobytes())
                    files.append(path)
        except Exception as exc:
            errors.append('诊断：'+str(exc))
    if records or frames:
        try:
            files.insert(0,export_video(frames,records,fps,base,progress))
        except Exception as exc:
            errors.append('视频：'+str(exc))
    if errors:
        raise RuntimeError('\n'.join(errors+['已保存：',*map(str,files),'内存记录已保留，可重试。']))
    return files


from concurrent.futures import ThreadPoolExecutor

# Keep OpenCV native pool configuration unchanged during shutdown.

class PrefetchCapture:
    """Single capture owner; bounded queue preserves file frame order."""
    def __init__(self, cap):
        self.cap=cap
        self.queue=queue.Queue(maxsize=3)
        self.commands=queue.Queue()
        self.preview=isinstance(cap,MvsCamera)
        self.stop_event=threading.Event()
        self.error=None
        self.thread=threading.Thread(target=self._run,name='video-reader',daemon=False)
        self.thread.start()
    def _run(self):
        try:
            while not self.stop_event.is_set():
                if not self.commands.empty():
                    request,reply=self.commands.get_nowait()
                    try:reply.put(self.cap.configure(request))
                    except Exception as exc:reply.put(exc)
                item=self.cap.read()
                if isinstance(self.cap,PhoneCamera) and not item[0] and not self.cap.error and not self.cap.stopped.is_set():
                    continue
                if self.preview:
                    while not self.queue.empty():
                        try: self.queue.get_nowait()
                        except queue.Empty: break
                while not self.stop_event.is_set():
                    try:
                        self.queue.put(item,timeout=.05)
                        break
                    except queue.Full: pass
                if not item[0]: break
        except Exception as exc:
            self.error=exc
        finally:
            # The reader alone releases the capture, after read has returned.
            self.cap.release()
    def poll(self):
        try: return self.queue.get_nowait()
        except queue.Empty:
            if self.error: raise RuntimeError(str(self.error))
            if not self.thread.is_alive(): return False,None
            return None,None
    def read(self):
        while not self.stop_event.is_set():
            try: return self.queue.get(timeout=.05)
            except queue.Empty:
                if self.error: raise RuntimeError(str(self.error))
                if not self.thread.is_alive(): return False,None
        return False,None
    def release(self):
        self.stop_event.set()
        self.thread.join()
    def __getattr__(self,name): return getattr(self.cap,name)

class ThreadPipeline:
    def __init__(self):
        self.encoding=ThreadPoolExecutor(2,thread_name_prefix='encoding')
        self.slots=threading.BoundedSemaphore(6)
    def encode(self,frame):
        self.slots.acquire()
        def work():
            try:
                ok,data=cv2.imencode('.jpg',frame)
                if not ok: raise RuntimeError('JPEG编码失败')
                return data.tobytes()
            finally: self.slots.release()
        try: return self.encoding.submit(work)
        except Exception:
            self.slots.release()
            raise
    def close(self):
        self.encoding.shutdown(wait=True)


class TrackerWindow:
    def __init__(self, cap, first, fps, live):
        self.cap,self.live=cap,live
        self.app=StableApp(first,fps)
        self.app.live_source=live
        self.root=tk.Tk()
        self.root.title('视频追踪 v3.2.0 · 刚性三点追踪')
        self.root.geometry('1280x820')
        self.root.configure(bg='#111827')
        self.root.minsize(880,640)
        self.pipeline=ThreadPipeline()
        self.app.pipeline=self.pipeline
        self.rate_start=None
        self.rate_count=0
        self.rate_text=""
        self.state_lock=threading.RLock()
        self.worker_stop=threading.Event()
        self.ui_ready=threading.Event()
        self.ui_ready.set()
        self.cap=cap if isinstance(cap,PrefetchCapture) else PrefetchCapture(cap)
        self.closed=False
        self.saving=False
        self.results=queue.Queue()
        self.file_frame=1
        self.eof=False
        self.lights=LightControls(self.cap.cap,first.shape[0]) if isinstance(self.cap.cap,PhoneCamera) else None
        self.view=DisplayScale(first.shape[1],first.shape[0])
        self.photo=None
        self.display=first.copy()
        style=ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('TButton',font=('Microsoft YaHei UI',11),padding=7)
        style.configure('Accent.TButton',background='#2563eb',foreground='white')
        sidebar=tk.Frame(self.root,bg='#1e293b',width=264)
        sidebar.pack(side='left',fill='y')
        sidebar.pack_propagate(False)
        scroller=tk.Canvas(sidebar,bg='#1e293b',highlightthickness=0,width=248)
        scroll=ttk.Scrollbar(sidebar,orient='vertical',command=scroller.yview)
        scroll.pack(side='right',fill='y')
        scroller.pack(side='left',fill='both',expand=True)
        scroller.configure(yscrollcommand=scroll.set)
        side=tk.Frame(scroller,bg='#1e293b',padx=16,pady=16)
        slot=scroller.create_window(0,0,window=side,anchor='nw',width=248)
        side.bind('<Configure>',lambda e:scroller.configure(scrollregion=scroller.bbox('all')))
        scroller.bind('<Configure>',lambda e:scroller.itemconfigure(slot,width=e.width))
        def label(text):
            tk.Label(side,text=text,bg='#1e293b',fg='#cbd5e1',anchor='w',font=('Microsoft YaHei UI',10)).pack(fill='x',pady=(8,3))
        tk.Label(side,text='视频追踪  v3.2.0',bg='#1e293b',fg='white',font=('Microsoft YaHei UI',17,'bold')).pack(anchor='w',pady=(0,12))
        self.buttons={}
        def button(name,command,accent=False):
            b=ttk.Button(side,text=name,command=lambda:self.action(command),style='Accent.TButton' if accent else 'TButton')
            b.pack(fill='x',pady=3)
            self.buttons[name]=b
        if isinstance(self.cap.cap,MvsCamera):
            button('相机参数 · 帧率 / 亮度',self.camera_dialog)
            label('首次拖动四角前可调整相机')
        button('确认 / 开始标定',self.confirm,True)
        button('开始 / 继续',self.app.start)
        button('停止',self.app.stop)
        button('保存视频与数据',self.save,True)
        button('重新标记',self.reset)
        label('选取起始帧（仅本地视频）')
        button('10x · 前进 10 帧',lambda:self.step(10))
        button('1x · 前进 1 帧',lambda:self.step(1))
        label('预测点恢复：连续通过帧数')
        self.required=tk.StringVar(value='3')
        self.spin=ttk.Spinbox(side,from_=1,to=60,textvariable=self.required,width=8)
        self.spin.pack(fill='x')
        label('差分跨度 N（偶数 2～120）')
        self.diff_value=tk.StringVar(value='10')
        self.diff_spin=ttk.Spinbox(side,from_=2,to=120,increment=2,textvariable=self.diff_value,width=8)
        self.diff_spin.pack(fill='x')
        label('仅开始前设置；结果延后 N/2 帧')
        label('显示比例（%）')
        self.zoom=tk.DoubleVar(value=50)
        tk.Scale(side,from_=5,to=200,orient='horizontal',variable=self.zoom,bg='#1e293b',fg='white',highlightthickness=0).pack(fill='x')
        button('适应窗口',self.fit)
        if self.lights:
            button('手机照明 · 开',lambda:self.lights.request(True))
            button('手机照明 · 关',lambda:self.lights.request(False))
        button('关闭',self.close)
        label('绿色：可靠  蓝色：待恢复\n橙色：仅预测\n圈选圆盘后检查黄色圆心\n确认前可直接重新圈选')
        self.info=tk.StringVar()
        tk.Label(side,textvariable=self.info,bg='#1e293b',fg='#94a3b8',justify='left',wraplength=215).pack(fill='x',pady=8)
        right=tk.Frame(self.root,bg='#111827')
        right.pack(side='left',fill='both',expand=True,padx=12,pady=12)
        self.status=tk.StringVar(value='拖动四角：1左上、2右上、3右下、4左下，然后确认')
        tk.Label(right,textvariable=self.status,bg='#111827',fg='#e2e8f0',font=('Microsoft YaHei UI',11),anchor='w',wraplength=850).pack(fill='x',pady=(0,10))
        self.motion_info=tk.StringVar(value=self.app.motion_text())
        tk.Label(right,textvariable=self.motion_info,bg='#172554',fg='#e0f2fe',
                 font=('Microsoft YaHei UI',10),justify='right',anchor='e',padx=10,pady=6).pack(fill='x',pady=(0,8))
        self.coord_panel=None
        holder=self.holder=tk.Frame(right,bg='#111827')
        holder.pack(fill='both',expand=True)
        self.canvas=tk.Canvas(holder,bg='#080e18',highlightthickness=0)
        sy=ttk.Scrollbar(holder,orient='vertical',command=self.canvas.yview)
        sx=ttk.Scrollbar(holder,orient='horizontal',command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=sx.set,yscrollcommand=sy.set)
        sy.pack(side='right',fill='y'); sx.pack(side='bottom',fill='x')
        self.canvas.pack(fill='both',expand=True)
        self.item=self.canvas.create_image(0,0,anchor='nw')
        self.canvas.bind('<ButtonPress-1>',lambda e:self.mouse(e,cv2.EVENT_LBUTTONDOWN))
        self.canvas.bind('<B1-Motion>',lambda e:self.mouse(e,cv2.EVENT_MOUSEMOVE))
        self.root.bind('<ButtonRelease-1>',self.end_drag)
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.fit_timer=self.root.after(100,self.fit)
        self.worker=threading.Thread(target=self.tracking_loop,name='continuous-tracking',daemon=False)
        self.worker.start()
        self.tick_timer=self.root.after(30,self.tick)

    def tracking_loop(self):
        while not self.worker_stop.is_set():
            self.ui_ready.wait(.02)
            if not self.state_lock.acquire(timeout=.01):
                continue
            idle=True
            try:
                app=self.app
                if self.saving or app.state!='RUN':
                    self.cap.preview=isinstance(self.cap.cap,MvsCamera)
                    self.rate_start=None
                else:
                    self.cap.preview=False
                    if self.rate_start is None:
                        self.rate_start=time.perf_counter()
                        self.rate_count=0
                        self.rate_text=''
                    ok,frame=self.cap.poll()
                    if ok is not None:
                        idle=False
                        if ok:
                            if not self.live: self.file_frame+=1
                            if frame.shape!=app.clean_frame.shape:
                                raise ValueError('视频尺寸变化，请重启脚本')
                            app.source_frame=self.file_frame if not self.live else None
                            self.display=app.track_frame(frame)
                            if app.state=='RUN':
                                self.rate_count+=1
                                now=time.perf_counter()
                                if now-self.rate_start>=.5:
                                    self.rate_text=f'处理速度 {self.rate_count/(now-self.rate_start):.1f} 帧/秒  |  '
                                    self.rate_start=now
                                    self.rate_count=0
                        else:
                            app.state='STOP' if self.live else 'END'
                            app.tracking_lost=self.live
                            self.eof=not self.live
                            app.message='视频连接中断' if self.live else '视频已结束，可以保存结果'
            except Exception as exc:
                self.app.state='STOP'
                self.app.tracking_lost=True
                self.app.message='处理错误：'+str(exc)
            finally:
                self.state_lock.release()
            # 仅在没有可用帧时休眠，界面请求由 ui_ready 优先调度。
            if idle: self.worker_stop.wait(.001)

    def camera_dialog(self):
        if self.app.state!='CALIB' or self.app.calib_frozen:
            raise ValueError('请在首次拖动四角前设置；如已开始标定，请先重新标记。')
        win=tk.Toplevel(self.root)
        win.title('MVS · 采集与亮度')
        win.transient(self.root)
        win.resizable(False,False)
        win.grab_set()
        panel=ttk.Frame(win,padding=16)
        panel.pack()
        if not hasattr(self,'camera_controls'):
            self.camera_controls=(tk.BooleanVar(self.root),tk.StringVar(self.root))
        limit,mode=self.camera_controls
        modes=('关闭','一次','连续')
        # Tk 变量由主窗口持有，避免取流线程回收弹窗回调时跨线程销毁。
        if not hasattr(self,'camera_vars'):
            self.camera_vars=(tk.StringVar(self.root),tk.StringVar(self.root))
        rate,tip=self.camera_vars
        rate.set('')
        fields={}
        ranges={}
        busy=False
        current={}
        def toggle(*args):
            fields['AcquisitionFrameRate'].configure(state='normal' if limit.get() else 'disabled')
            fields['Gain'].configure(state='normal' if mode.get()==modes[0] else 'disabled')
        check=ttk.Checkbutton(panel,text='启用采集帧率限制',variable=limit,command=toggle)
        check.grid(row=0,column=0,columnspan=3,sticky='w')
        for row,(key,title) in enumerate([('AcquisitionFrameRate','采集帧率 (Hz)'),('ExposureTime','曝光时间 (μs)'),('Gain','增益 (dB)')],1):
            ttk.Label(panel,text=title).grid(row=row,column=0,sticky='w',pady=6)
            fields[key]=ttk.Entry(panel,width=15)
            fields[key].grid(row=row,column=1,padx=8)
            ranges[key]=ttk.Label(panel)
            ranges[key].grid(row=row,column=2,sticky='w')
        ttk.Label(panel,text='自动增益').grid(row=4,column=0,sticky='w')
        combo=ttk.Combobox(panel,values=modes,textvariable=mode,width=13,state='readonly')
        combo.grid(row=4,column=1)
        combo.bind('<<ComboboxSelected>>',toggle)
        for row,text in enumerate((rate,'应用时采用手动曝光。曝光越长，理论帧率可能越低。','自动增益时点“读取”查看当前增益。关闭窗口后再拖动四角。',tip),5):
            opts={'text':text} if isinstance(text,str) else {'textvariable':text}
            ttk.Label(panel,wraplength=420,**opts).grid(row=row,column=0,columnspan=3,sticky='w',pady=4)
        def submit(apply=False):
            nonlocal busy
            if busy:return
            request=None
            if apply:
                request=dict(limit=limit.get(),GainAuto=modes.index(mode.get()),ExposureAuto=0)
                try:
                    for key,entry in fields.items():
                        request[key]=current[key] if entry.instate(['disabled']) else float(entry.get())
                except ValueError:
                    tip.set('请输入有效数字。')
                    return
            busy=True
            tip.set('正在与相机通信…')
            for widget in [refresh,save,check,combo,*fields.values()]:widget.configure(state='disabled')
            reply=queue.Queue()
            self.cap.commands.put((request,reply))
            def receive():
                nonlocal busy
                if not win.winfo_exists():return
                try:data=reply.get_nowait()
                except queue.Empty:
                    if self.cap.thread.is_alive():
                        win.after(25,receive)
                        return
                    data=RuntimeError('取流已停止，请检查相机连接。')
                busy=False
                refresh.configure(state='normal')
                if isinstance(data,Exception):
                    tip.set(str(data))
                    if not current:return
                else:
                    current.update(data)
                    limit.set(data['limit'])
                    mode.set(modes[data['GainAuto']])
                    for key,entry in fields.items():
                        entry.configure(state='normal')
                        entry.delete(0,'end')
                        entry.insert(0,str(round(data[key],6)))
                        lo,hi=data['limits'][key]
                        if key=='ExposureTime':hi=min(hi,500000)
                        if key=='AcquisitionFrameRate':lo=max(lo,2)
                        ranges[key].configure(text=f'{lo:.6g} ～ {hi:.8g}')
                    fps=data['ResultingFrameRate']
                    self.app.fps=fps
                    rate.set(f'相机理论帧率：{fps:.4f} Hz     采样间隔：{1000/fps:.3f} ms')
                    tip.set('已应用并读回，请查看预览。' if apply else '已读取相机当前参数。')
                check.configure(state='normal')
                combo.configure(state='readonly')
                save.configure(state='normal')
                fields['ExposureTime'].configure(state='normal')
                toggle()
            win.after(20,receive)
        def dismiss():
            if not busy:win.destroy()
        refresh=ttk.Button(panel,text='读取',command=submit)
        save=ttk.Button(panel,text='应用并预览',command=lambda:submit(True),style='Accent.TButton')
        for i,b in enumerate((refresh,save,ttk.Button(panel,text='完成',command=dismiss))):
            b.grid(row=9,column=i,pady=6)
        win.protocol('WM_DELETE_WINDOW',dismiss)
        submit()


    def action(self, fn):
        try:
            if not self.saving:
                self.ui_ready.clear()
                try:
                    with self.state_lock:
                        self.ui_ready.set()
                        fn()
                finally:
                    self.ui_ready.set()
        except Exception as exc:
            messagebox.showerror('操作提示',str(exc),parent=self.root)

    def fit(self):
        h,w=self.app.frame.shape[:2]
        self.zoom.set(max(5,min(100,int(100*min(max(1,self.canvas.winfo_width()-20)/w,max(1,self.canvas.winfo_height()-20)/h)))))

    def end_drag(self,e):
        self.app.drag=None
        if self.app.state=='POINTS' and self.app.drawing:
            self.app.finish_selection()
            self._paint_key=None

    def mouse(self,e,event):
        if self.coord_panel is not None or self.saving or self.app.state=='RUN':
            return
        pos=self.view.to_source(self.canvas.canvasx(e.x),self.canvas.canvasy(e.y))
        if pos:
            self.app.corner_hit_radius=14* self.view.source_size[0]/self.view.shown_size[0]
            self.app.mouse(event,*pos)

    def confirm(self):
        app=self.app
        if app.state=='CALIB' and len(app.corners)==4:
            app.validate_corners()
            app.calib_frozen=True
            app.drag=None
            if self.coord_panel is not None:
                return
            # 在主窗口输入坐标，按钮回调立即返回并释放 state_lock。
            panel=self.coord_panel=ttk.Frame(self.holder.master,padding=6)
            panel.pack(before=self.holder,fill='x',pady=(0,6))
            app.message='画面已固定，请填写四角实际坐标（mm），按 Enter 确认，Esc 返回。'
            self.entries=[]
            for row,name in enumerate(('左上','右上','右下','左下')):
                r,col=divmod(row,2)
                col*=5
                ttk.Label(panel,text=name).grid(row=r,column=col,padx=4)
                pair=[]
                for k,axis in enumerate(('X','Y')):
                    ttk.Label(panel,text=axis).grid(row=r,column=col+2*k+1)
                    entry=ttk.Entry(panel,width=10)
                    entry.grid(row=r,column=col+2*k+2,padx=4,pady=4)
                    entry.bind('<Return>',lambda e:self.accept_coordinates())
                    entry.bind('<Escape>',lambda e:self.cancel_coordinates())
                    pair.append(entry)
                self.entries.append(pair)
            ttk.Button(panel,text='确认坐标',command=self.accept_coordinates).grid(row=0,column=10,padx=4)
            ttk.Button(panel,text='返回调整',command=self.cancel_coordinates).grid(row=1,column=10,padx=4)
            self.entries[0][0].focus_set()
        elif app.state=='CALIB':
            raise ValueError('请先选择四个角点')
        elif app.state=='POINTS':
            self.apply_required()
            span=int(self.diff_value.get())
            if span<2 or span>120 or span%2:
                raise ValueError('差分跨度必须为2～120之间的偶数，例如10表示用第0与第10帧计算第5帧速度')
            app.diff_span=span
            app.confirm()
            self.diff_spin.configure(state='disabled')

    def cancel_coordinates(self):
        if self.coord_panel is None:return
        self.coord_panel.destroy()
        self.coord_panel=None
        self.entries=[]
        if self.app.state=='CALIB':
            self.app.message='画面已固定，可继续拖动角点。点击重新标记可恢复实时预览。' if self.live else '可继续拖动角点。'

    def accept_coordinates(self):
        if self.coord_panel is None:return
        app=self.app
        if app.state!='CALIB':
            self.cancel_coordinates()
            return
        try:
            world=np.array([[float(e.get()) for e in pair] for pair in self.entries],np.float32)
            if not np.isfinite(world).all() or abs(cv2.contourArea(world))<1e-6:
                raise ValueError('请输入有效且不共线的四角坐标')
            h,_=cv2.findHomography(np.array(app.corners,np.float32),world,0)
            if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h))<1e-12:
                raise ValueError('无法标定，请检查四角顺序和坐标')
        except (ValueError,cv2.error,OverflowError):
            app.message='坐标无效：请填写全部 8 个数字，并检查四角顺序和面积。'
            self.status.set(app.message)
            return
        self.cancel_coordinates()
        app.pending_h=h
        app.input_thread=None
        app.state='WORLD_INPUT'
        app.poll_coordinate_input()
        app.new_selection()

    def apply_required(self):
        value=int(self.required.get())
        if not 1<=value<=60:
            raise ValueError('连续通过帧数必须为 1～60 的整数')
        self.app.required=value

    def reset(self):
        if (self.app.frames or (self.app.tracker and self.app.tracker.diagnostics)) and not self.app.saved and not messagebox.askyesno('未保存结果','重新标记将清空本段结果，是否继续？',parent=self.root):
            return
        self.cancel_coordinates()
        self.app.reset()
        self.app.tracker=None
        self.app.tracking_lost=False

    def step(self,n):
        if self.live or self.eof or self.app.state not in ('CALIB','POINTS'):
            return
        for _ in range(n):
            ok,frame=self.cap.read()
            if not ok:
                self.eof=True
                break
            self.file_frame+=1
            self.app.frame=frame; self.app.clean_frame=frame.copy()
        if self.app.state=='CALIB':
            self.app.init_corners()
        else:
            self.app.new_selection()

    def save(self):
        self.app.stop()
        tracker=self.app.tracker
        if not self.app.frames and not (tracker and tracker.diagnostics):
            raise ValueError('尚无追踪或诊断数据，请先开始追踪。')
        folder=filedialog.askdirectory(title='选择视频和 CSV 保存目录',parent=self.root)
        if not folder:
            return
        frames=tuple(self.app.frames)
        fps=self.app.fps
        records=tuple(tuple(r) for r in self.app.records)
        tracker=self.app.tracker
        diagnostics=tuple(tracker.diagnostics) if tracker else ()
        initial=tracker.initial if tracker else {}
        failure=tracker.failure_frame.copy() if tracker and tracker.failure_frame is not None else None
        before=tracker.previous_raw.copy() if failure is not None else None
        self.saving=True
        self.save_progress='正在保存 CSV…'
        self.status.set(self.save_progress)
        def work():
            try:
                result=export_bundle(frames,records,fps,folder,initial,diagnostics,before,failure,
                                     lambda text:setattr(self,'save_progress',text))
                self.results.put((True,result))
            except Exception as exc:
                self.results.put((False,str(exc)))
        self.export_thread=threading.Thread(target=work,name='export',daemon=False)
        try:
            self.export_thread.start()
        except Exception:
            self.saving=False
            raise

    def close(self):
        if self.saving:
            messagebox.showinfo('正在保存','请等待导出完成。',parent=self.root)
            return
        if (self.app.frames or (self.app.tracker and self.app.tracker.diagnostics)) and not self.app.saved and not messagebox.askyesno('未保存结果','本段结果尚未保存，确定关闭？',parent=self.root):
            return
        if self.closed:
            return
        self.closed=True
        self.root.after_cancel(self.tick_timer)
        self.root.after_cancel(self.fit_timer)
        self.worker_stop.set()
        self.cap.stop_event.set()
        self.status.set('正在停止读取与追踪，请稍候…')
        for button in self.buttons.values():
            button.configure(state='disabled')
        self.root.after(10,self.finish_close)

    def finish_close(self):
        # Do not block Tk or release a capture while a native read is active.
        if self.worker.is_alive() or self.cap.thread.is_alive():
            self.root.after(30,self.finish_close)
            return
        self.worker.join()
        self.cap.release()
        self.pipeline.close()
        self.photo=None
        self.root.destroy()

    def tick(self):
        tick_started=time.perf_counter()
        if self.closed:
            return
        self.ui_ready.clear()
        acquired=self.state_lock.acquire(timeout=.012)
        self.ui_ready.set()
        try:
            if not acquired:
                return
            if self.saving:
                try:
                    self.status.set(self.save_progress)
                    ok,result=self.results.get_nowait()
                    self._paint_key=None
                    self.saving=False
                    if ok:
                        self.app.saved=True
                        self.app.message='保存完成'
                        messagebox.showinfo('保存完成','\n'.join(map(str,result)),parent=self.root)
                    else:
                        self.app.message='保存失败，记录已保留，可重试'
                        messagebox.showerror('保存失败',result,parent=self.root)
                except queue.Empty:
                    pass
            else:
                app=self.app
                try:
                    self.apply_required()
                except (ValueError,tk.TclError):
                    pass  # 编辑数字期间暂用上一次有效设置。
                if self.live and app.state!='RUN' and not app.tracking_lost:
                    ok,frame=self.cap.poll()
                    # 没有新帧时仍须刷新角点、三点和工具栏。
                    if ok is None:
                        pass
                    elif ok and frame is not None and frame.size:
                        if frame.shape!=app.clean_frame.shape:
                            app.state='STOP'; app.tracking_lost=True
                            app.message='视频尺寸变化，请重启脚本'
                        else:
                            update_preview(app,frame)
                    else:
                        app.state='STOP'; app.tracking_lost=True
                        app.message='视频连接中断，已有结果可保存'
                now=time.perf_counter()
                visual_key=(app.state, id(app.clean_frame), self.zoom.get(),
                            len(app.outline), app.drawing, repr(app.points), repr(app.corners), repr(getattr(app,'radii',())), app.message)
                due=now>=getattr(self,'_next_paint',0)
                changed=visual_key!=getattr(self,'_paint_key',None)
                if due and (app.state=='RUN' or changed):
                    self._paint_key=visual_key
                    self._next_paint=now+1/30
                    if app.state!='RUN':
                        self.display=app.idle_image()
                    self.view.set_percent(self.zoom.get())
                    # 快照与帧对应，耗时的图像转换和 Tk 绘制不持有追踪锁。
                    image=self.display
                    motion=app.motion_text()
                    status=(self.rate_text if app.state=='RUN' else '')+app.message
                    if isinstance(self.cap.cap,MvsCamera):
                        status+=f'  |  MVS 采集帧号累计缺口 {self.cap.cap.missed}'
                    number,count=self.file_frame,len(app.frames)
                    self.state_lock.release()
                    acquired=False
                    shown=self.view.render(image)
                    rgb=cv2.cvtColor(shown,cv2.COLOR_BGR2RGB)
                    hh,ww=rgb.shape[:2]
                    self.photo=tk.PhotoImage(data=f'P6\n{ww} {hh}\n255\n'.encode()+rgb.tobytes(),format='PPM')
                    self.canvas.itemconfigure(self.item,image=self.photo)
                    self.canvas.configure(scrollregion=(0,0,ww,hh))
                    self.motion_info.set(motion)
                    self.status.set(status)
                    self.info.set(f'当前帧：{number if not self.live else "实时"}\n已记录：{count} 帧 / 最多 30 秒\n恢复要求：连续 {app.required} 帧\n边长允许偏差：±10%')
            app=self.app
            self.diff_spin.configure(state='normal' if app.state in ('CALIB','POINTS') and not self.saving else 'disabled')
            for name,b in self.buttons.items():
                enable=not self.saving and (self.coord_panel is None or name in ('关闭','重新标记'))
                if name.startswith('相机参数'):
                    enable &= app.state=='CALIB' and not app.calib_frozen
                if '前进' in name:
                    enable &= not self.live and not self.eof and app.state in ('CALIB','POINTS')
                if name=='开始 / 继续':
                    enable &= app.state=='STOP' and not app.tracking_lost and not self.eof and len(app.records)<int(app.fps*MAX_SECONDS)
                if name=='确认 / 开始标定':
                    b.configure(text='确认三点并追踪' if app.state=='POINTS' else name)
                    enable &= app.state=='CALIB' or (app.state=='POINTS' and app.proposal is not None)
                b.configure(state='normal' if enable else 'disabled')
        except Exception as exc:
            self.app.state='STOP'; self.app.tracking_lost=True
            self.app.message='处理错误：'+str(exc)
            self.status.set(self.app.message)
        finally:
            if acquired:
                self.state_lock.release()
            if not self.closed:
                # 文件追踪逐帧处理，显示限频不再附加30毫秒等待。
                active=not self.saving and (self.live or self.app.state=='RUN')
                period=1/30
                spent=time.perf_counter()-tick_started
                delay=max(1,int(round((period-spent)*1000)))
                self.tick_timer=self.root.after(delay,self.tick)


def main():
    parser=argparse.ArgumentParser(description='视频追踪 v3.2.0')
    parser.add_argument('--source',type=parse_source,default=None)
    parser.add_argument('--phone-fps',type=float)
    args=parser.parse_args()
    if args.phone_fps is not None and (not math.isfinite(args.phone_fps) or not 1<args.phone_fps<=240):
        parser.error('帧率必须大于 1 且不超过 240')
    source=args.source if args.source is not None else select_source()
    cv2.setNumThreads(2)
    cap=open_source(source,args.phone_fps)
    try:
        if not cap.isOpened():
            raise ValueError('无法打开视频来源')
        ok,first=cap.read(timeout=6) if isinstance(cap,PhoneCamera) else cap.read()
        if not ok or first is None:
            raise ValueError('无法读取第一帧')
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=1:
            fps=FPS_FALLBACK
        cap=PrefetchCapture(cap)
        window=TrackerWindow(cap,first,fps,is_live_source(source))
        try:
            window.root.mainloop()
        finally:
            window.worker_stop.set()
            cap.stop_event.set()
            window.worker.join()
            if getattr(window,'export_thread',None) and window.export_thread.is_alive():
                window.export_thread.join()
            window.pipeline.close()
            del window
            import gc
            gc.collect()
    finally:
        cap.release()


if __name__=='__main__':
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        pass
    except Exception as exc:
        print('启动失败：',exc)
        try:
            input('按回车退出…')
        except (EOFError,KeyboardInterrupt):
            pass
