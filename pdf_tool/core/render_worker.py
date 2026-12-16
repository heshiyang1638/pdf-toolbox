"""后台渲染进程的入口。

这个模块会被 ``ProcessPoolExecutor`` 的子进程导入，因此**不能**导入 Qt：
子进程只负责光栅化，把原始 RGB 字节回传，由主进程再包装成 QImage。

放在独立进程里渲染的原因：PyMuPDF 光栅化期间基本不释放 Python 的 GIL，
在本进程的线程里渲染时，主线程会被整页渲染按在地上（实测单次 200~450ms），
滚动/缩放的动画和重绘全部停摆，这就是“不跟手、卡顿”的真正来源。
"""

from __future__ import annotations

from typing import Optional

from .fitz_backend import fitz
from .performance import disable_background_throttling

# 渲染子进程同样会被 Windows 后台节流，启动时先给自己解除
disable_background_throttling()

# 每个子进程各自持有的文档句柄：同一数据源连续渲染时复用，避免反复解析
_DOCS: dict[str, tuple[tuple, object]] = {}
_MAX_DOCS = 4


def _close(doc) -> None:
    try:
        doc.close()
    except Exception:
        pass


def _open_document(path: Optional[str], data: Optional[bytes], password: Optional[str], stamp: tuple):
    key = path if path else "__memory__"
    identity = (stamp, password, len(data) if data is not None else 0)
    entry = _DOCS.get(key)
    if entry is not None and entry[0] == identity:
        return entry[1]
    if entry is not None:
        _close(entry[1])
        _DOCS.pop(key, None)
    if data is not None:
        doc = fitz.open(stream=data, filetype="pdf")
    else:
        doc = fitz.open(path)
    if doc.needs_pass:
        if not password or not doc.authenticate(password):
            _close(doc)
            raise RuntimeError("PdfPasswordInvalid: 需要正确的文档密码")
    if len(_DOCS) >= _MAX_DOCS:
        old_key = next(iter(_DOCS))
        _close(_DOCS.pop(old_key)[1])
    _DOCS[key] = (identity, doc)
    return doc


def _pixmap(page, kind: str, dpi: float, target_px: tuple[int, int],
            target_width: int, region: tuple[int, int, int, int]):
    rect = page.rect
    if kind == "thumb" and target_width > 0:
        zoom = max(target_width / max(1.0, rect.width), 0.01)
        matrix = fitz.Matrix(zoom, zoom)
    elif target_px[0] > 0 and target_px[1] > 0:
        matrix = fitz.Matrix(
            target_px[0] / max(1.0, rect.width),
            target_px[1] / max(1.0, rect.height),
        )
    else:
        zoom = max(dpi, 1.0) / 72.0
        matrix = fitz.Matrix(zoom, zoom)

    clip = None
    if (
        region
        and target_px[0] > 0
        and target_px[1] > 0
        and region[2] > region[0]
        and region[3] > region[1]
    ):
        x0, y0, x1, y1 = region
        clip = fitz.Rect(
            rect.width * x0 / target_px[0],
            rect.height * y0 / target_px[1],
            rect.width * x1 / target_px[0],
            rect.height * y1 / target_px[1],
        )
    return page.get_pixmap(
        matrix=matrix, clip=clip, alpha=False, colorspace=fitz.csRGB, annots=True
    )


def warm_up() -> bool:
    """空任务：只为了让子进程提前启动并导入 PyMuPDF。

    spawn 方式启动子进程要重新导入主模块和 PyMuPDF（约 1s），若不预热，
    打开文档后的第一页要等这段冷启动时间才出图。
    """
    return True


def render_payload(payload: dict) -> tuple[int, int, int, bytes, str]:
    """在工作进程里渲染一页（或页内一块），返回原始 RGB 字节。

    返回 ``(width, height, stride, data, error)``；失败时 width=0 并带错误文本。
    用原始字节而不是 QImage：QImage 不能跨进程传递，且子进程导入 Qt 既慢又
    容易和主进程的 GUI 资源打架。
    """
    try:
        doc = _open_document(
            payload.get("path"),
            payload.get("data"),
            payload.get("password"),
            tuple(payload.get("stamp") or ()),
        )
        page_no = int(payload.get("page", -1))
        if not (0 <= page_no < doc.page_count):
            raise IndexError(f"页码越界：{page_no + 1}")
        page = doc.load_page(page_no)
        pix = _pixmap(
            page,
            str(payload.get("kind", "page")),
            float(payload.get("dpi", 96.0)),
            tuple(payload.get("target_px") or (0, 0)),
            int(payload.get("target_width", 0) or 0),
            tuple(payload.get("region") or ()),
        )
        if pix.width <= 0 or pix.height <= 0:
            raise RuntimeError("页面渲染结果为空")
        samples = pix.samples
        data = samples if isinstance(samples, bytes) else bytes(samples)
        return pix.width, pix.height, pix.stride, data, ""
    except BaseException as exc:  # 任何异常都转成文本，避免子进程崩溃拖垮线程池
        return 0, 0, 0, b"", f"{type(exc).__name__}: {exc}"
