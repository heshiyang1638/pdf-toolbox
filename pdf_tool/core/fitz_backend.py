"""统一 PyMuPDF 导入入口。

PyMuPDF 新版本推荐 ``import pymupdf``，旧版本只有 ``import fitz``。
全项目只从这里拿后端模块，避免各处重复 try/except。
"""

from __future__ import annotations

try:  # PyMuPDF >= 1.24
    import pymupdf as fitz  # type: ignore
except ImportError:  # 旧版本兼容
    import fitz  # type: ignore

__all__ = ["fitz"]
