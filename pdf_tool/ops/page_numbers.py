"""添加页码：在页面边缘写入页码文字，可撤销/重做。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..core.document import PdfDocument
from ..core.errors import PdfToolError
from ..core.fitz_backend import fitz
from .watermark import ContentChange, page_snapshot

POSITION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("bottom-center", "底部居中"),
    ("bottom-left", "左下角"),
    ("bottom-right", "右下角"),
    ("top-center", "顶部居中"),
    ("top-left", "左上角"),
    ("top-right", "右上角"),
)

FORMAT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("{n}", "1（纯数字）"),
    ("第 {n} 页", "第 1 页"),
    ("{n} / {total}", "1 / 总页数"),
    ("- {n} -", "- 1 -"),
    ("Page {n} of {total}", "Page 1 of N"),
)

_POSITIONS = {key for key, _label in POSITION_OPTIONS}


@dataclass
class PageNumberOptions:
    position: str = "bottom-center"
    number_format: str = "{n}"
    start: int = 1
    font_size: float = 10.0
    margin: float = 24.0
    color: tuple[float, float, float] = (0.25, 0.25, 0.25)


def format_number(template: str, number: int, total: int) -> str:
    """替换 {n} / {total}；用 replace 而不是 format，避免自定义文字里的花括号报错。"""
    return template.replace("{total}", str(total)).replace("{n}", str(number)).strip()


def _insert_number(page, text: str, options: PageNumberOptions, font_size: float, margin: float) -> None:
    """把一行页码写到页面指定位置。

    PyMuPDF 的 insert_text 使用的是未旋转坐标；页面带 /Rotate 时，
    先把可见坐标反旋转回去，再按页面角度旋转文字，显示出来才是正向的。
    """
    rect = page.rect
    width, height = float(rect.width), float(rect.height)
    font = "china-s" if any(ord(ch) > 127 for ch in text) else "helv"
    text_width = float(fitz.get_text_length(text, fontname=font, fontsize=font_size))

    position = options.position if options.position in _POSITIONS else "bottom-center"
    vertical, horizontal = position.split("-", 1)
    if horizontal == "left":
        x = margin
    elif horizontal == "right":
        x = width - margin - text_width
    else:
        x = (width - text_width) / 2.0
    if vertical == "top":
        baseline = margin + font_size
    else:
        baseline = height - margin

    # 页面很小或边距过大时，把文字收进页面内
    x = max(2.0, min(max(2.0, width - text_width - 2.0), x))
    baseline = max(font_size + 2.0, min(height - 2.0, baseline))
    visual_point = fitz.Point(x, baseline)
    if page.rotation:
        point = visual_point * page.derotation_matrix
        page.insert_text(
            point,
            text,
            fontname=font,
            fontsize=font_size,
            color=options.color,
            rotate=page.rotation,
        )
    else:
        page.insert_text(
            visual_point,
            text,
            fontname=font,
            fontsize=font_size,
            color=options.color,
        )


def add_page_numbers(
    document: PdfDocument, pages: Iterable[int], options: PageNumberOptions
) -> list[ContentChange]:
    """在内存文档上添加页码，返回每页的内容流变化记录（供撤销/重做）。"""
    if not document.is_open:
        return []
    valid = sorted({int(i) for i in pages if 0 <= int(i) < document.page_count})
    if not valid:
        raise PdfToolError("没有可添加页码的页面")
    if not str(options.number_format or "").strip():
        raise PdfToolError("页码格式不能为空")

    start = int(options.start)
    total = start + len(valid) - 1
    font_size = max(6.0, min(96.0, float(options.font_size)))
    margin = max(0.0, float(options.margin))

    changes: list[ContentChange] = []
    for order, index in enumerate(valid):
        page = document.load_page(index)
        before = page_snapshot(page)
        text = format_number(options.number_format, start + order, total)
        if text:
            _insert_number(page, text, options, font_size, margin)
        after = page_snapshot(page)
        if after.contents != before.contents:
            changes.append(ContentChange(page=index, before=before, after=after))
    return changes
