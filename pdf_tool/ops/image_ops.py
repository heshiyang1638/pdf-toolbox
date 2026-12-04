"""PDF ↔ 图片 转换（导出图片、图片合成 PDF）。"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Iterable, Optional

from PIL import Image, ImageOps

from ..core.errors import ExportError, PdfToolError, ensure_writable_dir
from ..core.fitz_backend import fitz
from ..core.renderer import RenderSource
from .file_ops import open_source_document, save_document_atomic

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]

A4_PT = (595.0, 842.0)
# 图片像素 → PDF 点的换算（按 96 DPI 的常见屏幕分辨率折算）
PX_TO_PT = 72.0 / 96.0


def export_pages_to_images(
    source: RenderSource,
    pages: Iterable[int],
    out_dir: Path,
    fmt: str = "PNG",
    dpi: int = 150,
    base_name: str = "page",
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> list[Path]:
    """按指定 DPI 把页面导出为图片，命名：原文件名_页码.png。"""
    pages = list(pages)
    if not pages:
        raise PdfToolError("没有可导出的页面")
    out_dir = Path(out_dir)
    ensure_writable_dir(out_dir)
    fmt = fmt.upper()
    suffix = ".jpg" if fmt in ("JPG", "JPEG") else ".png"
    base_name = base_name or "page"

    outputs: list[Path] = []
    with open_source_document(source) as doc:
        total = len(pages)
        digits = max(3, len(str(doc.page_count)))
        for order, index in enumerate(pages, start=1):
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            if not (0 <= index < doc.page_count):
                continue
            page = doc.load_page(index)
            zoom = max(int(dpi), 24) / 72.0
            pix = page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB, annots=True
            )
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            target = out_dir / f"{base_name}_{index + 1:0{digits}d}{suffix}"
            try:
                if suffix == ".jpg":
                    image.save(target, "JPEG", quality=95, optimize=True)
                else:
                    image.save(target, "PNG", optimize=True)
            except OSError as exc:
                raise ExportError(f"写入图片失败：{target}\n{exc}") from exc
            outputs.append(target)
            if progress:
                progress(order, total, f"正在导出：{target.name}")
    return outputs


def _load_image_for_pdf(path: Path) -> tuple[bytes, int, int]:
    """用 Pillow 统一解码（支持 jpg/png/webp），返回 PNG 字节 + 像素尺寸。"""
    try:
        with Image.open(str(path)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGBA" if "A" in img.mode else "RGB")
            width, height = img.size
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue(), width, height
    except Exception as exc:
        raise ExportError(f"无法读取图片：{path.name}\n{exc}") from exc


def images_to_pdf(
    image_paths: Iterable[Path],
    out_path: Path,
    fixed_a4: bool = False,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> Path:
    """把图片按顺序合成 PDF。auto 模式页面与图片等比；A4 模式页面固定 A4 居中缩放。"""
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise PdfToolError("请至少选择一张图片")

    doc = fitz.open()
    try:
        total = len(paths)
        for order, path in enumerate(paths, start=1):
            if is_cancelled and is_cancelled():
                raise PdfToolError("操作已取消")
            stream, px_w, px_h = _load_image_for_pdf(path)
            if px_w <= 0 or px_h <= 0:
                continue
            image_w = px_w * PX_TO_PT
            image_h = px_h * PX_TO_PT

            if fixed_a4:
                page = doc.new_page(width=A4_PT[0], height=A4_PT[1])
                scale = min(A4_PT[0] / image_w, A4_PT[1] / image_h)
                draw_w, draw_h = image_w * scale, image_h * scale
                rect = fitz.Rect(
                    (A4_PT[0] - draw_w) / 2,
                    (A4_PT[1] - draw_h) / 2,
                    (A4_PT[0] + draw_w) / 2,
                    (A4_PT[1] + draw_h) / 2,
                )
            else:
                page = doc.new_page(width=image_w, height=image_h)
                rect = fitz.Rect(0, 0, image_w, image_h)

            page.insert_image(rect, stream=stream, keep_proportion=True, overlay=True)
            if progress:
                progress(order, total, f"正在添加：{path.name}")

        if is_cancelled and is_cancelled():
            raise PdfToolError("操作已取消")
        return save_document_atomic(doc, out_path)
    finally:
        doc.close()
