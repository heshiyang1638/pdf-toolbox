"""文件级操作：合并、拆分、提取、原子写入。

所有函数都可以在工作线程中运行：内部自己打开/关闭 fitz 文档，
不接收主线程的 fitz.Document。
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..core.errors import (
    PdfAccessError,
    PdfCorruptError,
    PdfPasswordInvalid,
    PdfPasswordRequired,
    PdfToolError,
    ensure_free_space,
    ensure_writable_dir,
)
from ..core.fitz_backend import fitz
from ..core.renderer import RenderSource

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


@contextmanager
def open_source_document(source: RenderSource):
    """独立打开渲染数据源，退出时必定关闭。"""
    doc = None
    try:
        if source.data is not None:
            doc = fitz.open(stream=source.data, filetype="pdf")
        elif source.path is not None:
            if not Path(source.path).exists():
                raise PdfAccessError(f"文件不存在：{source.path}")
            doc = fitz.open(str(source.path))
        else:
            raise PdfToolError("数据源为空")
        if doc.needs_pass:
            if not source.password or not doc.authenticate(source.password):
                raise PdfPasswordInvalid()
        yield doc
    except PdfToolError:
        raise
    except Exception as exc:
        raise PdfCorruptError(str(exc)) from exc
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def save_document_atomic(doc, target: Path) -> Path:
    """把新建文档原子写入目标路径（同目录临时文件 + 替换）。"""
    target = Path(target)
    ensure_writable_dir(target.parent)
    ensure_free_space(target.parent, 8 * 1024 * 1024)
    if not target.exists():
        # 新文件直接落盘：临时文件替换虽然更稳，但本机把「被替换掉的临时文件」
        # 也送进回收站，导出一次就在回收站里多一个 ~xxx.tmp.pdf
        doc.save(str(target), garbage=3, deflate=True)
        return target
    fd, tmp_name = tempfile.mkstemp(prefix=f"~{target.stem}.", suffix=".tmp.pdf", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        doc.save(str(tmp_path), garbage=3, deflate=True)
        os.replace(str(tmp_path), str(target))
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def merge_pdfs(
    paths: Iterable[Path],
    out_path: Path,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> Path:
    """按给定顺序合并多个 PDF。加密文件暂不支持（会抛出友好异常）。"""
    paths = [Path(p) for p in paths]
    if len(paths) < 2:
        raise PdfToolError("至少选择两个 PDF 文件")

    merged = fitz.open()
    handled = 0
    try:
        for path in paths:
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            if not path.exists():
                raise PdfAccessError(f"文件不存在：{path}")
            other = None
            try:
                other = fitz.open(str(path))
                if other.needs_pass:
                    raise PdfPasswordRequired(
                        f"“{path.name}”已加密，暂不支持合并加密 PDF。\n"
                        "请先打开并另存为无密码副本后再合并。"
                    )
                merged.insert_pdf(other)
                handled += 1
            except PdfToolError:
                raise
            except Exception as exc:
                raise PdfCorruptError(f"{path.name}\n{exc}") from exc
            finally:
                if other is not None:
                    try:
                        other.close()
                    except Exception:
                        pass
            if progress:
                progress(handled, len(paths), f"正在合并：{path.name}")

        if is_cancelled and is_cancelled():
            raise PdfToolError("操作已取消")
        return save_document_atomic(merged, out_path)
    finally:
        merged.close()


def extract_pages(
    source: RenderSource,
    pages: Iterable[int],
    out_path: Path,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> Path:
    """把指定页面按顺序另存为新 PDF。"""
    pages = list(pages)
    if not pages:
        raise PdfToolError("没有选中页面")
    with open_source_document(source) as src:
        new_doc = fitz.open()
        try:
            total = len(pages)
            for order, index in enumerate(pages, start=1):
                if is_cancelled and is_cancelled():
                    raise PdfToolError("操作已取消")
                new_doc.insert_pdf(src, from_page=index, to_page=index)
                if progress:
                    progress(order, total, f"正在提取第 {index + 1} 页")
            return save_document_atomic(new_doc, out_path)
        finally:
            new_doc.close()


def split_pdf(
    source: RenderSource,
    groups: list[list[int]],
    out_dir: Path,
    base_name: str,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> list[Path]:
    """按多个页码范围拆分，每个范围输出一个 PDF。"""
    groups = [g for g in groups if g]
    if not groups:
        raise PdfToolError("没有有效的拆分范围")
    ensure_writable_dir(out_dir)
    outputs: list[Path] = []
    with open_source_document(source) as src:
        total = len(groups)
        for gi, group in enumerate(groups, start=1):
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            part = fitz.open()
            try:
                for index in group:
                    part.insert_pdf(src, from_page=index, to_page=index)
                if len(group) == 1:
                    suffix = f"{group[0] + 1:03d}"
                else:
                    suffix = f"{group[0] + 1:03d}-{group[-1] + 1:03d}"
                target = Path(out_dir) / f"{base_name}_{suffix}.pdf"
                outputs.append(save_document_atomic(part, target))
            finally:
                part.close()
            if progress:
                progress(gi, total, f"正在生成：{outputs[-1].name}")
    return outputs


def insert_pdf_pages(source: RenderSource, other_path: Path, index: int, out_path: Path) -> Path:
    """把外部 PDF 插入到指定位置并另存（供不需要改动当前文档的场景使用）。"""
    with open_source_document(source) as src:
        new_doc = fitz.open()
        other = None
        try:
            if index > 0:
                new_doc.insert_pdf(src, from_page=0, to_page=index - 1)
            other = fitz.open(str(other_path))
            if other.needs_pass:
                raise PdfPasswordRequired(f"待插入的 PDF 已加密：{other_path.name}")
            new_doc.insert_pdf(other)
            if index < src.page_count:
                new_doc.insert_pdf(src, from_page=index, to_page=src.page_count - 1)
            return save_document_atomic(new_doc, out_path)
        finally:
            if other is not None:
                other.close()
            new_doc.close()


def read_page_count(path: Path) -> int:
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise PdfCorruptError(f"{path}\n{exc}") from exc
    try:
        return doc.page_count
    finally:
        doc.close()
