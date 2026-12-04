"""页面范围解析等纯函数。"""

from __future__ import annotations

import re
from typing import Iterable

from ..core.errors import PdfRangeError


def parse_page_range(text: str, page_count: int, allow_empty: bool = False) -> list[int]:
    """解析 “1-3,5,8-10” 形式的页码，返回 0 基索引（升序去重）。

    支持：
    - ``5`` 单页
    - ``1-3`` 闭区间
    - ``3-`` 到最后一页
    - ``-4`` 从第一页开始
    - 中英文逗号、空格、分号分隔
    """
    if page_count <= 0:
        raise PdfRangeError("文档没有页面。")
    text = (text or "").strip()
    if not text:
        if allow_empty:
            return []
        raise PdfRangeError("请输入页码，例如：1-3,5,8-10")

    result: set[int] = set()
    parts = [p for p in re.split(r"[,，;；\s]+", text) if p]
    for part in parts:
        if re.fullmatch(r"\d+", part):
            start = end = int(part)
        elif re.fullmatch(r"\d*-\d*", part):
            left, right = part.split("-", 1)
            start = int(left) if left else 1
            end = int(right) if right else page_count
        else:
            raise PdfRangeError(f"无法识别的页码片段：{part}")
        if start < 1 or end < 1 or start > page_count or end > page_count:
            raise PdfRangeError(f"页码 {part} 超出范围（共 {page_count} 页）")
        if start > end:
            start, end = end, start
        result.update(range(start - 1, end))
    if not result and not allow_empty:
        raise PdfRangeError("未解析出任何有效页码")
    return sorted(result)


def format_page_range(indices: Iterable[int], page_count: int) -> str:
    """把索引列表压缩成 “1-3,5” 形式的文本（用于拆分命名/提示）。"""
    values = sorted({i + 1 for i in indices if 0 <= i < page_count})
    if not values:
        return ""
    groups: list[str] = []
    start = prev = values[0]
    for value in values[1:]:
        if value == prev + 1:
            prev = value
            continue
        groups.append(f"{start}-{prev}" if prev > start else str(start))
        start = prev = value
    groups.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(groups)
