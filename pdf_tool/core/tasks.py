"""后台通用任务（导出、合并、打印渲染等），避免 UI 线程被长任务阻塞。"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from .logging_setup import LOGGER_NAME

logger = logging.getLogger(LOGGER_NAME)


class TaskSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int, str)  # current, total, message


class FunctionTask(QRunnable):
    """包装 (progress, is_cancelled) 风格的可调用对象。"""

    def __init__(self, func: Callable[..., Any], *args, **kwargs) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self.signals = TaskSignals()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def run(self) -> None:
        try:
            result = self._func(
                *self._args,
                progress=self.signals.progress.emit,
                is_cancelled=self._cancel.is_set,
                **self._kwargs,
            )
        except Exception as exc:
            logger.exception("后台任务失败：%s", getattr(self._func, "__name__", self._func))
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            if self._cancel.is_set():
                # 任务函数没检查取消标志、正常返回了：也要回一个失败信号，
                # 否则界面的「取消中」状态永远收不到回调，按钮会一直锁着
                logger.info("后台任务已取消：%s", getattr(self._func, "__name__", self._func))
                self.signals.failed.emit("操作已取消")
            else:
                self.signals.finished.emit(result)


class JobRunner(QObject):
    """轻量任务调度：返回 FunctionTask 以便调用方连接信号。"""

    def __init__(self, parent: QObject | None = None, max_threads: int = 3) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max_threads)

    def start(self, func: Callable[..., Any], *args, **kwargs) -> FunctionTask:
        task = FunctionTask(func, *args, **kwargs)
        self._pool.start(task)
        return task

    def wait_for_done(self, msecs: int = 3000) -> bool:
        return self._pool.waitForDone(msecs)
