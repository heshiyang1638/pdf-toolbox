"""全文搜索：后台打开文档快照逐页查找文字层，避免大文档卡住界面。"""

from __future__ import annotations

from typing import Callable, Optional

from ..core.errors import PdfToolError
from ..core.renderer import RenderSource
from .file_ops import open_source_document

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]

SearchHit = tuple[int, tuple[float, float, float, float]]


def search_document(
    source: RenderSource,
    query: str,
    limit: int = 2000,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> tuple[list[SearchHit], bool]:
    """在整份文档中查找 query，返回 ([(页码, 页面坐标矩形)], 是否达到上限被截断)。

    逐页调用 PyMuPDF 的 search_for（大小写不敏感），只搜索 PDF 的文字层；
    扫描页没有文字层时自然没有结果，需要先做 OCR。
    """
    text = (query or "").strip()
    if not text:
        return [], False
    hits: list[SearchHit] = []
    truncated = False
    with open_source_document(source) as doc:
        total = doc.page_count
        for page_index in range(total):
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            try:
                page = doc.load_page(page_index)
                rects = page.search_for(text)
            except Exception:
                rects = []
            for rect in rects:
                if limit > 0 and len(hits) >= limit:
                    truncated = True
                    break
                hits.append(
                    (
                        page_index,
                        (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                    )
                )
            if truncated:
                break
            if progress and (page_index % 10 == 0 or page_index == total - 1):
                progress(page_index + 1, total, f"正在查找第 {page_index + 1}/{total} 页…")
    return hits, truncated
