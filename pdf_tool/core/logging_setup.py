"""运行日志：文件轮转、未捕获异常与闪退记录。

日志位置与模型目录保持一致的做法：

- 源码运行：项目根目录下的 ``logs/``
- 打包运行：exe 同级的 ``logs/``
- 环境变量 ``PDFTOOL_LOG_DIR`` 可以指定到别处（绿色版放到只读目录时用）

闪退（进程直接崩溃、没有 Python 异常）由 ``faulthandler`` 捕获，单独写到
``logs/crash-*.log``，下次启动能看出崩在哪个线程、哪一行。
"""

from __future__ import annotations

import atexit
import faulthandler
import logging
import os
import sys
import threading
import time
import traceback
import zipfile
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional

LOGGER_NAME = "pdftool"
_LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)s] %(threadName)s %(name)s: %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False
_fault_file = None
_fault_path: Optional[Path] = None
_fault_header_size = 0
_qt_handler = None


# ==================== 耗时 ====================


def format_duration(seconds: float) -> str:
    """把秒数写成日志里好读的耗时。"""
    if seconds < 1:
        return f"{seconds * 1000:.0f} 毫秒"
    if seconds < 60:
        return f"{seconds:.1f} 秒"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)} 分 {rest:.0f} 秒"


class Timer:
    """给关键操作计时：只记下载、解压、整页识别这类耗时，不逐条记日志。"""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def reset(self) -> None:
        self._start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self._start

    def text(self) -> str:
        return format_duration(self.elapsed())


# ==================== 路径 ====================


def log_dir() -> Path:
    env = os.environ.get("PDFTOOL_LOG_DIR", "").strip()
    if env:
        root = Path(env)
    elif getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent / "logs"
    else:
        root = Path(__file__).resolve().parents[2] / "logs"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return root


def log_file() -> Path:
    return log_dir() / "pdftool.log"


def crash_logs(only_crashes: bool = False) -> list[Path]:
    """按时间从新到旧列出闪退日志。

    ``only_crashes=True`` 时只返回真正含崩溃信息的文件，避免把正常启动时
    预先创建的空日志也算进去。
    """
    root = log_dir()
    if not root.exists():
        return []
    files = [path for path in root.glob("crash-*.log") if path.is_file()]
    if only_crashes:
        files = [path for path in files if _has_fault_text(path)]
    return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)


def _has_fault_text(path: Path) -> bool:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        return False
    return "Fatal Python error" in content or "Windows fatal exception" in content


# ==================== 初始化 ====================


def setup_logging(level: int = logging.INFO) -> Path:
    """配置根日志（幂等），返回主日志文件路径。"""
    global _configured
    path = log_file()
    if _configured:
        return path

    root = logging.getLogger()
    root.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)

    try:
        handler = RotatingFileHandler(
            path, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
    except OSError:
        handler = None
    if handler is not None:
        handler.setFormatter(formatter)
        root.addHandler(handler)

    # 源码运行时同时输出到控制台；打包后没有控制台，只写文件
    if not getattr(sys, "frozen", False) and sys.stderr is not None:
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        root.addHandler(console)

    _configured = True
    enable_faulthandler()
    logger = logging.getLogger(LOGGER_NAME)
    logger.info(
        "启动：版本 %s，Python %s，打包=%s，日志目录=%s",
        _app_version(),
        sys.version.split()[0],
        bool(getattr(sys, "frozen", False)),
        log_dir(),
    )
    return path


def _app_version() -> str:
    try:
        from .. import __version__

        return __version__
    except Exception:  # noqa: BLE001
        return "unknown"


def enable_faulthandler() -> Optional[Path]:
    """捕获解释器级崩溃（段错误等），写入单独的 crash 日志。"""
    global _fault_file, _fault_path, _fault_header_size
    if _fault_file is not None:
        return None
    try:
        path = log_dir() / f"crash-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
        handle = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return None
    header = (
        f"# PdfTool 崩溃日志\n# 启动时间：{datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"# 可执行文件：{sys.executable}\n\n"
    )
    handle.write(header)
    handle.flush()
    faulthandler.enable(file=handle, all_threads=True)
    _fault_file = handle
    _fault_path = path
    try:
        _fault_header_size = path.stat().st_size
    except OSError:
        _fault_header_size = len(header)
    atexit.register(_cleanup_fault_log)
    return path


def _cleanup_fault_log() -> None:
    """正常退出时删掉只有表头的 crash 文件，真正的闪退日志会保留。"""
    global _fault_file, _fault_path
    if _fault_file is None:
        return
    try:
        faulthandler.disable()
        _fault_file.flush()
        _fault_file.close()
    except OSError:
        pass
    path = _fault_path
    _fault_file = None
    _fault_path = None
    if path is None:
        return
    try:
        if path.exists() and path.stat().st_size <= _fault_header_size + 32:
            path.unlink()
    except OSError:
        pass


def install_excepthooks(on_uncaught: Optional[Callable[[str], None]] = None) -> None:
    """接管主线程与子线程的未捕获异常，先落盘再交给 UI 提示。"""
    logger = logging.getLogger(LOGGER_NAME)

    def main_hook(exc_type, exc_value, exc_tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("未捕获异常\n%s", text)
        if on_uncaught is not None:
            try:
                on_uncaught(text)
            except Exception:  # noqa: BLE001 - UI 本身出错时不能再抛
                pass

    def thread_hook(args) -> None:
        text = "".join(
            traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        )
        logger.critical(
            "子线程未捕获异常（%s）\n%s",
            getattr(args.thread, "name", "unknown"),
            text,
        )

    sys.excepthook = main_hook
    threading.excepthook = thread_hook


def install_qt_message_handler() -> None:
    """把 Qt 自己的警告/错误也写进日志，方便定位界面问题。"""
    global _qt_handler
    if _qt_handler is not None:
        return
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except Exception:  # noqa: BLE001
        return

    logger = logging.getLogger(f"{LOGGER_NAME}.qt")
    levels = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }

    def handler(mode, context, message) -> None:
        # 只记录警告及以上，避免 Qt 的调试信息把日志刷满
        level = levels.get(mode, logging.WARNING)
        if level < logging.WARNING:
            return
        logger.log(level, str(message))

    qInstallMessageHandler(handler)
    _qt_handler = handler


# ==================== 读取与导出 ====================


def exception_text(exc: BaseException, context: str = "") -> str:
    """错误弹窗「复制错误信息」用的完整文本。"""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    if context:
        return f"{context}\n\n{text}"
    return text


def recent_log_text(max_chars: int = 300_000) -> str:
    """读取主日志尾部；文件不存在时给出提示。"""
    path = log_file()
    if not path.exists():
        return "（还没有日志文件）"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            if size > max_chars:
                handle.seek(size - max_chars)
                prefix = "（仅显示最近的日志）\n\n"
            else:
                handle.seek(0)
                prefix = ""
            return prefix + handle.read()
    except OSError as exc:
        return f"无法读取日志：{exc}"


def export_logs(dest: Path) -> Path:
    """导出日志：``.zip`` 打包全部日志，其它后缀合并成一个文本文件。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sources: list[Path] = []
    main = log_file()
    if main.exists():
        sources.append(main)
    sources.extend(crash_logs())

    if dest.suffix.lower() == ".zip":
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, arcname=path.name)
        return dest

    with open(dest, "w", encoding="utf-8") as out:
        out.write(f"PdfTool 日志导出 · {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        out.write(f"日志目录：{log_dir()}\n")
        if not sources:
            out.write("\n（还没有日志文件）\n")
        for path in sources:
            out.write(f"\n{'=' * 60}\n# {path.name}\n{'=' * 60}\n")
            try:
                out.write(path.read_text(encoding="utf-8", errors="replace"))
            except OSError as exc:
                out.write(f"（读取失败：{exc}）\n")
    return dest
