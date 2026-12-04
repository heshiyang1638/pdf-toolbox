"""打印辅助：后台把页面渲染成 QImage（只在工作线程里打开文档）。"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from PySide6.QtGui import QImage

from ..core.errors import PdfToolError
from ..core.fitz_backend import fitz
from ..core.renderer import RenderSource
from .file_ops import open_source_document

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


def render_pages_for_print(
    source: RenderSource,
    pages: Iterable[int],
    dpi: int = 150,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> list[QImage]:
    pages = list(pages)
    if not pages:
        raise PdfToolError("没有可打印的页面")
    images: list[QImage] = []
    with open_source_document(source) as doc:
        total = len(pages)
        zoom = max(72, min(int(dpi), 600)) / 72.0
        for order, index in enumerate(pages, start=1):
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            if not (0 <= index < doc.page_count):
                continue
            page = doc.load_page(index)
            pix = page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB, annots=True
            )
            image = QImage(
                pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
            ).copy()
            images.append(image)
            if progress:
                progress(order, total, f"正在准备第 {index + 1} 页")
    return images
