"""视频追踪 v3.4.0 多盘版。选一个或多个三点圆盘，共享视频与采集时间轴。"""

import argparse
import gc
import math
import sys

import cv2
import numpy as np

from colliding.candidates import FrameScan, LiveDiscovery, detect_candidates
from colliding.diagnostics import log, start_session
from colliding.experiment import StableApp
from colliding.markers import find_markers, to_world
from colliding.recording import FrameStore, export_bundle
from colliding.sources import (
    FPS_FALLBACK,
    MvsCamera,
    PhoneCamera,
    PrefetchCapture,
    is_live_source,
    open_source,
    parse_source,
    select_source,
)
from colliding.timing import CenteredMotion, Stamp
from colliding.tracking import RigidTracker, assign
from colliding.window import TrackerWindow

__all__ = [
    "StableApp",
    "FrameScan",
    "LiveDiscovery",
    "detect_candidates",
    "RigidTracker",
    "TrackerWindow",
    "CenteredMotion",
    "Stamp",
    "find_markers",
    "to_world",
    "FrameStore",
    "export_bundle",
    "PrefetchCapture",
    "assign",
    "MvsCamera",
    "PhoneCamera",
    "open_source",
    "is_live_source",
    "cv2",
    "np",
    "FPS_FALLBACK",
]


def main():
    parser = argparse.ArgumentParser(description="视频追踪 v3.4.0 · 多盘实验")
    parser.add_argument("--source", type=parse_source)
    parser.add_argument("--phone-fps", type=float)
    args = parser.parse_args()
    if args.phone_fps is not None and (
        not math.isfinite(args.phone_fps) or not 1 < args.phone_fps <= 240
    ):
        parser.error("帧率必须大于 1，不超过 240")
    log_path = start_session()
    source = args.source if args.source is not None else select_source()
    live = is_live_source(source)
    cv2.setNumThreads(2)
    log.info("direct entry cv2=%s numpy=%s live=%s", cv2.__version__, np.__version__, live)
    if log_path:
        print("诊断日志：", log_path)
    cap = open_source(source, args.phone_fps)
    window = None
    try:
        if not cap.isOpened():
            raise ValueError("无法打开视频来源")
        ok, first = cap.read(timeout=6) if isinstance(cap, PhoneCamera) else cap.read()
        if not ok or first is None or not first.size:
            raise ValueError("无法读取第一帧")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 1:
            fps = FPS_FALLBACK
        cap = PrefetchCapture(cap, live=live, fps=fps)
        window = TrackerWindow(cap, first, fps, live)
        window.root.mainloop()
    finally:
        if window is not None:
            window.shutdown()
            del window
            gc.collect()
        else:
            cap.release()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
    except Exception as exc:
        log.exception("direct run failed")
        print("启动失败：", exc, file=sys.stderr)
        sys.exit(1)
