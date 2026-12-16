"""后台渲染层。

硬性约束落实：
1. fitz.Document 绝不跨线程共享：每个工作线程各自持有一份句柄（线程本地），
   同一份数据源连续渲染时复用，省掉重复打开的开销（实测占单次渲染约 60%）。
   数据源变化（换文件、内容被改）时按 stamp 自动换新句柄。
2. 渲染逻辑全部运行在 QThreadPool 里，UI 线程只负责显示。
3. 后台只产出 QImage；QPixmap 只在 GUI 线程创建。
4. 结果回传时携带 document_token / version / page / dpi，接收方自行校验，
   过期结果（文档已切换、页面已滚出视口、缩放已变化）直接丢弃。

注意：线程缓存的句柄会占住文件，写文件（保存/覆盖）前必须调用
``release_all_documents()`` 让出句柄，否则 Windows 下写入会被占用拦住。
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
import weakref
from concurrent.futures import ProcessPoolExecutor, wait as wait_futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtGui import QImage

from .errors import PdfPasswordInvalid, PdfToolError
from .fitz_backend import fitz
from .render_worker import render_payload, warm_up as warm_up_worker

KIND_THUMB = "thumb"
KIND_PAGE = "page"


@dataclass(frozen=True)
class RenderSource:
    """渲染数据源快照。

    - 未修改文档：直接给 path + password，最省内存。
    - 已修改文档：给临时工作副本的 path（推荐）或内存字节。
    - stamp 标识"这一份内容"：文件源用 (mtime_ns, size)，内存源用 (token, version)。
      渲染线程据此判断缓存的句柄还能不能用。
    """

    path: Optional[Path] = None
    password: Optional[str] = None
    data: Optional[bytes] = None
    stamp: tuple = ()


@dataclass
class RenderRequest:
    kind: str
    page: int
    source: RenderSource
    dpi: float = 96.0
    target_width: int = 0
    # 目标位图尺寸（设备像素）。给定时按它精确出图，使位图与屏幕像素 1:1，
    # 绘制时不需要重采样 —— 文字边缘不会被糊掉。
    target_px: tuple[int, int] = (0, 0)
    # 页内区域（目标像素坐标 x0,y0,x1,y1）：高倍缩放下只渲染视口附近的一块，
    # 整页位图会大到几百 MB、单次渲染几百毫秒。空元组表示整页。
    region: tuple[int, int, int, int] = ()
    document_token: int = 0
    document_version: int = 0
    cancelled: threading.Event = field(default_factory=threading.Event)
    # 是否已经被某个工作线程取走开工（排队中的任务可以被安全丢弃）
    started: bool = False


@dataclass
class RenderResult:
    request: RenderRequest
    image: Optional[QImage]
    elapsed: float = 0.0
    error: str = ""


class _TaskSignals(QObject):
    done = Signal(object)
    failed = Signal(object, str)


class _RenderTask(QRunnable):
    def __init__(self, request: RenderRequest, signals: _TaskSignals) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._request = request
        self._signals = signals

    def run(self) -> None:  # 运行在 QThreadPool 工作线程
        request = self._request
        if request.cancelled.is_set():
            return
        request.started = True
        started = time.perf_counter()
        try:
            image = render_page_image(request)
        except Exception as exc:  # 统一回传错误文本，由 UI 提示
            if not request.cancelled.is_set():
                self._signals.failed.emit(request, f"{type(exc).__name__}: {exc}")
            return
        finally:
            # 兜底线程池只在进程池不可用时才会走到这里：用完就放开句柄，
            # 否则线程本地缓存的文档句柄会一直占着文件，Windows 下保存/删除都会失败
            release_thread_document()
        elapsed = time.perf_counter() - started
        if request.cancelled.is_set():
            return  # 已滚出视口 / 文档已切换，直接丢弃
        self._signals.done.emit(RenderResult(request, image, elapsed))


def render_page_image(request: RenderRequest) -> QImage:
    """独立的渲染函数：可被线程池或同步导出流程复用。

    句柄由调用线程的本地缓存持有，这里不负责关闭（见 release_thread_document）。
    """
    source = request.source
    doc, _reused = acquire_document(source)
    if not (0 <= request.page < doc.page_count):
        raise IndexError(f"页码越界：{request.page + 1}")

    page = doc.load_page(request.page)
    rect = page.rect
    if request.kind == KIND_THUMB and request.target_width > 0:
        zoom = max(request.target_width / max(1.0, rect.width), 0.01)
        matrix = fitz.Matrix(zoom, zoom)
    elif request.target_px[0] > 0 and request.target_px[1] > 0:
        # 按目标像素尺寸出图：宽高分别缩放，保证位图尺寸与屏幕上的
        # 页面矩形（设备像素）完全一致，绘制时是 1:1 直贴
        matrix = fitz.Matrix(
            request.target_px[0] / max(1.0, rect.width),
            request.target_px[1] / max(1.0, rect.height),
        )
    else:
        zoom = max(request.dpi, 1.0) / 72.0
        matrix = fitz.Matrix(zoom, zoom)

    clip = None
    if (
        request.region
        and request.target_px[0] > 0
        and request.target_px[1] > 0
        and request.region[2] > request.region[0]
        and request.region[3] > request.region[1]
    ):
        x0, y0, x1, y1 = request.region
        clip = fitz.Rect(
            rect.width * x0 / request.target_px[0],
            rect.height * y0 / request.target_px[1],
            rect.width * x1 / request.target_px[0],
            rect.height * y1 / request.target_px[1],
        )
    pix = page.get_pixmap(
        matrix=matrix,
        clip=clip,
        alpha=False,
        colorspace=fitz.csRGB,
        annots=True,
    )
    if pix.width <= 0 or pix.height <= 0:
        raise PdfToolError("页面渲染结果为空")
    # QImage 仅引用 pix.samples 缓冲区，必须 copy 后 pix 才能安全释放
    return QImage(
        pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
    ).copy()


# ==================== 线程本地文档句柄 ====================

_local = threading.local()

# 创建过的渲染服务（弱引用）：写文件前要通知它们统统放开句柄
_SERVICES: "list[weakref.ReferenceType[RenderService]]" = []


def release_all_documents(wait_ms: int = 2000) -> None:
    """放开所有渲染服务持有的 PDF 句柄（任何写文件操作前调用）。

    句柄长期被后台线程缓存着，Windows 下会让"覆盖保存"失败；
    所以保存/覆盖/删除文件之前统一走这里。
    """
    for ref in list(_SERVICES):
        service = ref()
        if service is None:
            _SERVICES.remove(ref)
            continue
        try:
            service.release_documents(wait_ms)
        except Exception:
            pass


def _close_quietly(doc) -> None:
    try:
        doc.close()
    except Exception:
        pass


def release_thread_document() -> None:
    """关闭本线程缓存的文档句柄，让出文件（写文件/删文件前需要）。"""
    entry = getattr(_local, "doc", None)
    if entry is not None:
        _local.doc = None
        _close_quietly(entry[1])


def _identity(source: RenderSource) -> tuple:
    if source.path is not None:
        return ("path", str(source.path), source.password, source.stamp)
    return ("data", source.stamp, source.password, id(source.data))


def _open_document(source: RenderSource):
    if source.data is not None:
        doc = fitz.open(stream=source.data, filetype="pdf")
    elif source.path is not None:
        doc = fitz.open(str(source.path))
    else:
        raise PdfToolError("渲染数据源为空")
    if doc.needs_pass:
        if not source.password or not doc.authenticate(source.password):
            _close_quietly(doc)
            raise PdfPasswordInvalid()
    return doc


def acquire_document(source: RenderSource):
    """取得本线程可用的文档句柄：同源复用，换源时替换。

    返回 (document, 是否复用)；不要关闭返回的句柄 —— 它由线程缓存持有，
    并在数据源变化或显式释放时关闭。
    """
    key = _identity(source)
    entry = getattr(_local, "doc", None)
    if entry is not None and entry[0] == key:
        return entry[1], True
    doc = _open_document(source)
    if entry is not None:
        _close_quietly(entry[1])
    # 同时持有 bytes 引用：内存源的字节不能先于句柄被回收
    _local.doc = (key, doc, source.data)
    return doc, False


# ==================== 渲染子进程 ====================

# PyMuPDF 的光栅化几乎全程持有 Python GIL：放在本进程的线程里渲染时，主线程的
# 动画、重绘、事件处理都会被整页渲染按住（实测单次 200~450ms），滚动/缩放于是
# “不跟手”。改成独立进程渲染后，主进程的 GIL 完全不受影响。
#
# 子进程数固定为 2：实测 4 个进程并不会更快（瓶颈在内存带宽与 PDF 解析），
# 反而让每页的平均完成时间变长（883ms → 420ms）。
_POOL_LOCK = threading.Lock()
_EXECUTOR: Optional[ProcessPoolExecutor] = None
_EXECUTOR_FAILED = False
_EXECUTOR_MAX_WORKERS = 2
# 子进程预热状态：spawn 启动 + 导入 PyMuPDF 约 1s，这期间主进程还没有可用
# 的渲染进程。此时页面渲染退回线程池先出一张（几十毫秒），别让用户对着
# “渲染中…”干等进程启动。
_PREP_LOCK = threading.Lock()
_PREP_BUSY = False
_PREP_READY = threading.Event()


def _worker_count() -> int:
    return min(_EXECUTOR_MAX_WORKERS, max(1, (os.cpu_count() or 2) // 2))


def _begin_prep(executor: Optional[ProcessPoolExecutor]) -> None:
    """给刚拉起的进程池提交预热空任务。

    子进程 spawn + 导入 PyMuPDF 约 1s，这段时间页面渲染先走线程兜底，
    别让用户对着“渲染中…”干等；预热完成（_PREP_READY）后正常走子进程。
    """
    global _PREP_BUSY
    if executor is None or _PREP_READY.is_set():
        return
    with _PREP_LOCK:
        if _PREP_BUSY:
            return
        _PREP_BUSY = True
    futures = []
    try:
        for _ in range(_worker_count()):
            futures.append(executor.submit(warm_up_worker))
    except Exception:
        pass
    if not futures:
        with _PREP_LOCK:
            _PREP_BUSY = False
        _PREP_READY.set()
        return

    def _done(_future) -> None:
        global _PREP_BUSY
        with _PREP_LOCK:
            _PREP_BUSY = False
        _PREP_READY.set()

    for future in futures:
        future.add_done_callback(_done)


def _executor() -> Optional[ProcessPoolExecutor]:
    """惰性创建渲染进程池；创建失败（受限环境）时返回 None，走线程兜底。

    新建池时顺手预热：保存文档会关掉旧池释放文件句柄，重建时同样不希望
    用户干等子进程冷启动。
    """
    global _EXECUTOR, _EXECUTOR_FAILED
    with _POOL_LOCK:
        if _EXECUTOR is None and not _EXECUTOR_FAILED:
            try:
                _EXECUTOR = ProcessPoolExecutor(
                    max_workers=_worker_count(),
                    mp_context=multiprocessing.get_context("spawn"),
                )
            except Exception:
                _EXECUTOR_FAILED = True
        executor = _EXECUTOR
    _begin_prep(executor)
    return executor


def _shutdown_executor() -> None:
    global _EXECUTOR
    with _POOL_LOCK:
        executor, _EXECUTOR = _EXECUTOR, None
    if executor is None:
        return
    try:
        # 等正在跑的任务结束：子进程退出时才会释放文件句柄，保存前必须让开
        executor.shutdown(wait=True, cancel_futures=True)
    except Exception:
        pass
    _PREP_READY.clear()


def _payload_for(request: RenderRequest) -> dict:
    source = request.source
    return {
        "kind": request.kind,
        "page": request.page,
        "path": str(source.path) if source.path is not None else None,
        "data": source.data,
        "password": source.password,
        "stamp": tuple(source.stamp or ()),
        "dpi": request.dpi,
        "target_px": tuple(request.target_px),
        "target_width": request.target_width,
        "region": tuple(request.region),
    }


class RenderService(QObject):
    """调度器，UI 层唯一入口。

    渲染实际发生在独立进程里（见 render_worker），结果以原始 RGB 字节回传，
    这里在回调线程包装成 QImage，再通过 Qt 信号投递到 GUI 线程。
    """

    page_ready = Signal(object)   # RenderResult
    thumb_ready = Signal(object)  # RenderResult
    render_failed = Signal(object, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # 兜底线程池：只有进程池创建失败（受限环境）时才会用到
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, _worker_count()))
        self._signals = _TaskSignals(self)
        self._signals.done.connect(self._on_done, Qt.ConnectionType.QueuedConnection)
        self._signals.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
        self._active: list[RenderRequest] = []
        _SERVICES.append(weakref.ref(self))

    @property
    def thread_count(self) -> int:
        return max(1, _worker_count())

    def warm_up(self) -> None:
        """提前拉起渲染子进程（spawn 启动 + 导入 PyMuPDF 约 1s）。

        应用启动后调用一次，打开文档时首屏渲染就不必再等子进程冷启动。
        预热任务由 :func:`_executor` 在创建进程池时自动提交。
        """
        _executor()

    def release_documents(self, wait_ms: int = 2000) -> None:
        """让渲染子进程放开 PDF 文件句柄。

        子进程会缓存打开的文件句柄，Windows 下这会拦住保存/覆盖；关闭整个
        进程池（子进程退出）即可释放。下一次 submit 会自动重建。
        """
        for request in list(self._active):
            request.cancelled.set()
            future = getattr(request, "future", None)
            if future is not None:
                future.cancel()
        self._pool.waitForDone(wait_ms)
        _shutdown_executor()

    def submit(
        self,
        kind: str,
        page: int,
        source: RenderSource,
        dpi: float = 96.0,
        target_width: int = 0,
        target_px: tuple[int, int] = (0, 0),
        document_token: int = 0,
        document_version: int = 0,
        region: tuple[int, int, int, int] = (),
    ) -> RenderRequest:
        global _EXECUTOR_FAILED
        request = RenderRequest(
            kind=kind,
            page=page,
            source=source,
            dpi=dpi,
            target_width=target_width,
            target_px=target_px,
            region=tuple(region),
            document_token=document_token,
            document_version=document_version,
        )
        self._active.append(request)
        executor = _executor()
        # 子进程还在启动：页面渲染先走线程，保证打开文档后首屏立刻出图
        warming = _PREP_BUSY and not _PREP_READY.is_set()
        if executor is not None and not (kind == KIND_PAGE and warming):
            try:
                future = executor.submit(render_payload, _payload_for(request))
                request.future = future
                future.add_done_callback(
                    lambda done, req=request: self._on_future_done(req, done)
                )
                return request
            except Exception:
                # 进程池失效：退回线程渲染，至少还能出图
                _EXECUTOR_FAILED = True
        self._pool.start(_RenderTask(request, self._signals))
        return request

    def cancel(self, request: Optional[RenderRequest]) -> None:
        if request is None:
            return
        request.cancelled.set()
        future = getattr(request, "future", None)
        if future is not None:
            future.cancel()
        try:
            self._active.remove(request)
        except ValueError:
            pass

    def cancel_all(self) -> None:
        for request in list(self._active):
            request.cancelled.set()
            future = getattr(request, "future", None)
            if future is not None:
                future.cancel()
        self._active.clear()

    def wait_for_done(self, msecs: int = 2000) -> bool:
        """退出前等待任务收尾，避免子进程仍在读文件。"""
        futures = [
            future
            for future in (getattr(request, "future", None) for request in self._active)
            if future is not None and not future.done()
        ]
        if futures:
            wait_futures(futures, timeout=max(0.0, msecs / 1000.0))
        return not any(not future.done() for future in futures)

    # ---------------- 内部 ----------------

    def _on_future_done(self, request: RenderRequest, future) -> None:
        """进程池回调（运行在结果收集线程）：包装 QImage 后投递到 GUI 线程。"""
        if request.cancelled.is_set():
            return
        try:
            width, height, stride, data, error = future.result()
        except Exception as exc:
            width, height, stride, data, error = 0, 0, 0, b"", f"{type(exc).__name__}: {exc}"
        if request.cancelled.is_set():
            return
        if error or width <= 0 or height <= 0:
            try:
                self._signals.failed.emit(request, error or "页面渲染结果为空")
            except RuntimeError:
                pass
            return
        image = QImage(data, width, height, stride, QImage.Format.Format_RGB888).copy()
        if request.cancelled.is_set():
            return
        try:
            self._signals.done.emit(RenderResult(request, image, 0.0))
        except RuntimeError:
            pass

    def _on_done(self, result: RenderResult) -> None:
        try:
            self._active.remove(result.request)
        except ValueError:
            pass
        if result.request.cancelled.is_set():
            return
        if result.request.kind == KIND_THUMB:
            self.thumb_ready.emit(result)
        else:
            self.page_ready.emit(result)

    def _on_failed(self, request: RenderRequest, message: str) -> None:
        try:
            self._active.remove(request)
        except ValueError:
            pass
        if request.cancelled.is_set():
            return
        self.render_failed.emit(request, message)
