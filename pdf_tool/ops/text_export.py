"""导出文本：把 PDF 的文字层提取成 .txt 文件。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional

from ..core.errors import PdfToolError, ensure_free_space, ensure_writable_dir
from ..core.renderer import RenderSource
from .file_ops import open_source_document

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


def export_document_text(
    source: RenderSource,
    pages: Iterable[int],
    out_path: Path,
    page_headings: bool = True,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> Path:
    """按顺序导出指定页面的文字层；没有文字层的页面给出提示。"""
    out_path = Path(out_path)
    if out_path.suffix.lower() != ".txt":
        out_path = out_path.with_suffix(".txt")
    ensure_writable_dir(out_path.parent)
    ensure_free_space(out_path.parent, 256 * 1024)

    wanted = [int(i) for i in pages]
    parts: list[str] = []
    with open_source_document(source) as doc:
        if not wanted:
            wanted = list(range(doc.page_count))
        wanted = [index for index in wanted if 0 <= index < doc.page_count]
        if not wanted:
            raise PdfToolError("没有可导出的页面")
        total = len(wanted)
        multiple = len(wanted) > 1
        for order, index in enumerate(wanted, start=1):
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            page = doc.load_page(index)
            text = (page.get_text("text") or "").strip()
            if page_headings:
                parts.append(f"===== 第 {index + 1} 页 =====")
                parts.append(text if text else "（本页没有可提取的文字）")
                parts.append("")
            elif text:
                parts.append(text)
            if progress:
                progress(order, total, f"正在导出第 {index + 1} 页文字…")

    content = "\n".join(parts) if page_headings else "\n\n".join(parts)
    if not content.strip():
        content = "（文档没有可提取的文字层；扫描件请先使用「OCR 识别翻译」）"
    content = content.rstrip() + "\n"
    try:
        # utf-8-sig 带 BOM，老版 Windows 记事本打开也不会乱码
        out_path.write_text(content, encoding="utf-8-sig")
    except OSError as exc:
        raise PdfToolError("导出文本失败", f"无法写入：{out_path}\n{exc}") from exc
    return out_path
