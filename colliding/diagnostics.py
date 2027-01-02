"""诊断保存在本机。即使解释器异常退出，父进程仍能记下子进程的退出码。"""

import faulthandler
import logging
import os
import sys
import tempfile
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

from . import VERSION

log = logging.getLogger("colliding")
log.addHandler(logging.NullHandler())
_path = None
_fault_file = None


class FrameDiagnostics:
    """只采样耗时与匹配证据的引用；停止后才展开为诊断长表。"""

    def __init__(self, maxlen=1200):
        self.maxlen = maxlen
        self._tail = deque(maxlen=maxlen)

    def add(self, samples, trackers, start, matched, enqueue, end, live):
        # 每次匹配都会替换 last_diag。不能存 tracker 或帧图像本身。
        details = tuple(tr.last_diag for tr in trackers)
        self._tail.append((samples, details, start, matched, enqueue, end, live))

    def __len__(self):
        return len(self._tail)

    def __iter__(self):
        for samples, details, start, matched, enqueue, end, live in self._tail:
            timing = samples[0].timing
            stamp = timing.stamp
            objects = []
            for sample, detail in zip(samples, details, strict=True):
                obj = dict(detail, object_id=sample.object_id, status=sample.status)
                if sample.pixel is not None:
                    obj.update(points=sample.pixel.tolist(), observed=list(sample.observed))
                objects.append(obj)
            yield dict(
                video_frame=timing.index,
                source_frame=stamp.number,
                match_ms=round((matched - start) * 1000, 3),
                enqueue_ms=round((end - enqueue) * 1000, 3),
                process_ms=round((end - start) * 1000, 3),
                queue_ms=(
                    round(max(0.0, start - stamp.host_read_ns * 1e-9) * 1000, 3)
                    if live and stamp.host_read_ns is not None
                    else None
                ),
                segment=timing.segment,
                segment_time=timing.segment_time,
                reason=timing.break_reason,
                event=timing.event,
                time_basis=stamp.basis,
                timing_quality=timing.timing_quality,
                missing_frames=timing.missing_frames,
                skipped_reads=timing.skipped_reads,
                objects=objects,
            )


def session_path(role="tracker"):
    name = f"{role}_{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}.log"
    for folder in (
        Path(__file__).resolve().parents[1] / "logs",
        Path(tempfile.gettempdir()) / "2D-Collision-logs",
    ):
        try:
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / name
            path.touch(exist_ok=False)
            return path
        except OSError:
            continue
    return None


def start_session(role="tracker"):
    global _path, _fault_file
    if _fault_file:
        return _path
    inherited = os.getenv("COLLIDING_SESSION_LOG")
    _path = Path(inherited) if inherited else session_path(role)
    if _path is None:
        return None
    try:
        _fault_file = _path.open("a", encoding="utf-8", buffering=1)
    except OSError:
        return None
    handler = logging.StreamHandler(_fault_file)
    handler.setFormatter(logging.Formatter("%(asctime)s %(threadName)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    faulthandler.enable(file=_fault_file, all_threads=True)
    log.info("start %s version=%s pid=%s python=%s", role, VERSION, os.getpid(), sys.version.split()[0])

    default_sys_hook = sys.excepthook

    def system_error(cls, exc, tb):
        log.error("uncaught exception", exc_info=(cls, exc, tb))
        default_sys_hook(cls, exc, tb)

    sys.excepthook = system_error

    def thread_error(args):
        log.error("worker exception", exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

    threading.excepthook = thread_error
    return _path


def thread_dump(stage):
    log.error("timeout: %s", stage)
    if _fault_file:
        faulthandler.dump_traceback(file=_fault_file, all_threads=True)


def recovery_path():
    return _path.with_suffix(".recovery.csv") if _fault_file is not None else None


def tk_error(cls, exc, tb):
    log.error("Tk callback", exc_info=(cls, exc, tb))
    if sys.stderr is not None:
        sys.__excepthook__(cls, exc, tb)


def logged_process_args(args, path):
    """把早于应用导入的二进制模块错误也交给父进程的日志捕获。"""
    import subprocess

    env = os.environ.copy()
    env["PYTHONFAULTHANDLER"] = "1"
    if path is not None:
        env["COLLIDING_SESSION_LOG"] = str(path)
        with path.open("ab", buffering=0) as err:
            return subprocess.Popen(args, stderr=err, env=env)
    return subprocess.Popen(args, env=env)


def record_exit(path, code):
    if path is not None:
        try:
            with path.open("a", encoding="utf8") as fh:
                fh.write(
                    f"{datetime.now().isoformat()} launcher: child exit={code} (0x{code & 0xFFFFFFFF:08X})\n"
                )
        except OSError:
            log.exception("child exit=%s; cannot append log", code)
