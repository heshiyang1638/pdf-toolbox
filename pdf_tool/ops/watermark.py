"""水印（文本 / 图片）：单个居中、网格排列、斜向平铺，支持撤销。

写入方式仍为页面内容流（所见即所得），但每次写入都会记录该页内容流 xref
的前后状态，撤销/重做时直接换回，不需要重新生成整份文档。
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image, ImageOps

from ..core.document import PdfDocument
from ..core.errors import PdfToolError
from ..core.fitz_backend import fitz

MODE_SINGLE = "single"
MODE_GRID = "grid"
MODE_TILE = "tile"

MAX_INSTANCES = 160


@dataclass
class WatermarkOptions:
    is_image: bool = False
    text: str = "机密"
    font_size: float = 40.0
    color: tuple[float, float, float] = (0.85, 0.2, 0.2)
    opacity: float = 0.25
    rotation: int = 45
    image_path: Path | None = None
    mode: str = MODE_TILE
    rows: int = 3
    cols: int = 3
    spacing: float = 80.0


@dataclass
class WatermarkInstance:
    center: tuple[float, float]
    angle: float


@dataclass
class WatermarkLayout:
    width: float
    height: float
    instances: list[WatermarkInstance]
    # 旋转中心：None 表示每个实例绕自身中心旋转；否则整体绕该点旋转（斜向平铺）
    pivot: Optional[tuple[float, float]] = None


@dataclass
class ContentSnapshot:
    """一页内容流与资源字典的快照，用于精确撤销/重做。"""

    contents: list[int]
    resources_xref: Optional[int] = None
    resources_object: Optional[str] = None
    resources_inline: Optional[str] = None


@dataclass
class ContentChange:
    """一次水印写入前后的快照，供撤销/重做使用。"""

    page: int
    before: ContentSnapshot
    after: ContentSnapshot


# ================= 尺寸与字体 =================


def _has_cjk(text: str) -> bool:
    return any(ord(ch) > 0x2E7F for ch in text)


def _font(text: str):
    for name in ("china-s" if _has_cjk(text) else "helv", "helv"):
        try:
            return fitz.Font(fontname=name)
        except Exception:
            continue
    raise PdfToolError("水印字体加载失败")


def text_natural_size(text: str, font_size: float) -> tuple[float, float]:
    """水印文字的宽高（pt），与最终写入使用的字体一致。"""
    size = max(6.0, float(font_size))
    if not text.strip():
        return (size, size)
    try:
        width = float(_font(text).text_length(text, size))
    except Exception:
        width = len(text) * size * 0.6
    return (max(1.0, width), size * 1.2)


def image_natural_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(str(path)) as img:
            return int(img.width), int(img.height)
    except Exception as exc:
        raise PdfToolError("无法读取水印图片", f"{path}\n{exc}") from exc


def image_display_size(
    page_width: float, page_height: float, natural: tuple[int, int]
) -> tuple[float, float]:
    """图片水印在页面上的显示尺寸（沿用页面宽 45% 的上限）。"""
    img_w, img_h = max(1, natural[0]), max(1, natural[1])
    target_w = page_width * 0.45
    target_h = target_w * img_h / img_w
    if target_h > page_height * 0.6:
        scale = page_height * 0.6 / target_h
        target_w *= scale
        target_h *= scale
    return (target_w, target_h)


def watermark_size(
    options: WatermarkOptions,
    page_width: float,
    page_height: float,
    natural: Optional[tuple[int, int]] = None,
) -> tuple[float, float]:
    if options.is_image:
        if natural is None:
            if options.image_path is None:
                raise PdfToolError("未选择水印图片")
            natural = image_natural_size(Path(options.image_path))
        return image_display_size(page_width, page_height, natural)
    return text_natural_size(options.text, options.font_size)


# ================= 排版 =================


def _tile_points(
    page_width: float, page_height: float, width: float, height: float, spacing: float
) -> list[tuple[float, float]]:
    """覆盖整页（含旋转后）的斜向平铺网格点。"""
    center = (page_width / 2, page_height / 2)
    radius = math.hypot(page_width, page_height) / 2 + max(width, height)
    step_x = max(8.0, width + max(4.0, spacing))
    step_y = max(8.0, height + max(4.0, spacing) * 0.8)
    nx = int(math.ceil(radius / step_x))
    ny = int(math.ceil(radius / step_y))
    points: list[tuple[float, float]] = []
    for j in range(-ny, ny + 1):
        for i in range(-nx, nx + 1):
            x = center[0] + i * step_x
            y = center[1] + j * step_y
            if math.hypot(x - center[0], y - center[1]) - max(width, height) * 0.5 <= radius:
                points.append((x, y))
            if len(points) >= MAX_INSTANCES:
                return points
    return points


def build_layout(
    options: WatermarkOptions,
    page_width: float,
    page_height: float,
    natural: Optional[tuple[int, int]] = None,
) -> WatermarkLayout:
    """计算全部水印实例的中心点与旋转角，预览与写入共用。"""
    width, height = watermark_size(options, page_width, page_height, natural)
    angle = float(options.rotation) % 360
    mode = options.mode

    if mode == MODE_GRID:
        rows = min(8, max(1, int(options.rows)))
        cols = min(8, max(1, int(options.cols)))
        cell_w = page_width / cols
        cell_h = page_height / rows
        instances = [
            WatermarkInstance(
                center=(cell_w * (col + 0.5), cell_h * (row + 0.5)),
                angle=angle,
            )
            for row in range(rows)
            for col in range(cols)
        ]
        return WatermarkLayout(width, height, instances, None)

    if mode == MODE_SINGLE:
        instance = WatermarkInstance(center=(page_width / 2, page_height / 2), angle=angle)
        return WatermarkLayout(width, height, [instance], None)

    points = _tile_points(page_width, page_height, width, height, options.spacing)
    instances = [WatermarkInstance(center=point, angle=angle) for point in points]
    # 图片水印只能按 90° 整数倍旋转，无法整体旋转坐标，按轴对齐网格排布
    pivot = None if options.is_image else (page_width / 2, page_height / 2)
    return WatermarkLayout(width, height, instances, pivot)


# ================= 写入 =================


def _prepare_image(path: Path, opacity: float) -> bytes:
    try:
        with Image.open(str(path)) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGBA")
            alpha = img.getchannel("A").point(lambda a: int(max(0.0, min(1.0, opacity)) * a))
            img.putalpha(alpha)
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()
    except Exception as exc:
        raise PdfToolError("无法读取水印图片", f"{path}\n{exc}") from exc


def _write_text(
    page, options: WatermarkOptions, layout: WatermarkLayout
) -> None:
    font = _font(options.text)
    size = max(6.0, float(options.font_size))
    angle = float(options.rotation) % 360
    page_rect = page.rect
    baseline_offset = size * 0.35

    def append_to(writer, center: tuple[float, float]) -> None:
        writer.append(
            fitz.Point(center[0] - layout.width / 2, center[1] + baseline_offset),
            options.text,
            font=font,
            fontsize=size,
        )

    def write(writer, pivot: Optional[tuple[float, float]]) -> None:
        morph = None
        if angle:
            morph = (fitz.Point(*pivot), fitz.Matrix(1, 1).prerotate(angle))
        try:
            writer.write_text(page, color=options.color, opacity=options.opacity, morph=morph)
        except TypeError:
            # 旧版 PyMuPDF 不支持 opacity，退化为纯色
            writer.write_text(page, color=options.color, morph=morph)

    if layout.pivot is not None:
        writer = fitz.TextWriter(page_rect)
        for instance in layout.instances:
            append_to(writer, instance.center)
        write(writer, layout.pivot)
        return

    for instance in layout.instances:
        writer = fitz.TextWriter(page_rect)
        append_to(writer, instance.center)
        write(writer, instance.center)


def _write_image(page, options: WatermarkOptions, layout: WatermarkLayout, stream: bytes) -> None:
    rotate = int(options.rotation) % 360
    rotate -= rotate % 90
    for instance in layout.instances:
        cx, cy = instance.center
        box = fitz.Rect(
            cx - layout.width / 2,
            cy - layout.height / 2,
            cx + layout.width / 2,
            cy + layout.height / 2,
        )
        page.insert_image(box, stream=stream, overlay=True, rotate=rotate, keep_proportion=True)


def page_content_xrefs(page) -> list[int]:
    try:
        return [int(x) for x in page.get_contents()]
    except Exception:
        return []


def _find_resources(document, xref: int) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """沿页树向上查找生效的 /Resources，返回 (对象 xref, 对象文本, 内联字典文本)。"""
    current = xref
    for _ in range(64):
        try:
            kind, value = document.xref_get_key(current, "Resources")
        except Exception:
            return (None, None, None)
        if kind == "xref" and value:
            res_xref = int(value.split()[0])
            try:
                return (res_xref, document.xref_object(res_xref, compressed=False), None)
            except Exception:
                return (None, None, None)
        if kind == "dict" and value:
            return (None, None, value)
        try:
            parent_kind, parent_value = document.xref_get_key(current, "Parent")
        except Exception:
            return (None, None, None)
        if parent_kind != "xref" or not parent_value:
            return (None, None, None)
        current = int(parent_value.split()[0])
    return (None, None, None)


def page_snapshot(page) -> ContentSnapshot:
    """记录页面内容流与资源字典的当前状态。"""
    res_xref, res_object, res_inline = _find_resources(page.parent, page.xref)
    return ContentSnapshot(
        contents=page_content_xrefs(page),
        resources_xref=res_xref,
        resources_object=res_object,
        resources_inline=res_inline,
    )


def _reload_page(document, page) -> None:
    """让页面重新读取 /Contents 与 /Resources。

    不能直接依赖 Document.reload_page：同一页还存在其他 Page 对象时，
    它会因为无法确认 fz_page 已被重建而断言失败；此时退化为清空页面缓存。
    """
    index = page.number
    try:
        document.reload_page(page)
        return
    except AssertionError:
        pass
    except Exception:
        pass
    try:
        document._reset_page_refs()
    except Exception:
        pass
    document.load_page(index)


def restore_page_snapshot(page, snapshot: ContentSnapshot) -> None:
    """把页面恢复到快照状态（内容流 + 资源字典），撤销/重做共用。"""
    document = page.parent
    page_xref = page.xref
    if snapshot.resources_xref is not None and snapshot.resources_object is not None:
        # 资源对象可能被多页共用，必须连同对象内容一起还原
        try:
            document.update_object(snapshot.resources_xref, snapshot.resources_object)
        except Exception:
            pass
        document.xref_set_key(page_xref, "Resources", f"{snapshot.resources_xref} 0 R")
    elif snapshot.resources_inline is not None:
        document.xref_set_key(page_xref, "Resources", snapshot.resources_inline)
    else:
        document.xref_set_key(page_xref, "Resources", "null")
    refs = "[" + " ".join(f"{int(x)} 0 R" for x in snapshot.contents) + "]"
    document.xref_set_key(page_xref, "Contents", refs)
    _reload_page(document, page)


def apply_watermark(
    document: PdfDocument, pages: Iterable[int], options: WatermarkOptions
) -> list[ContentChange]:
    """在内存文档上加水印，返回每页的内容流变化记录（供撤销/重做）。"""
    if not document.is_open:
        return []
    if not options.is_image and not options.text.strip():
        raise PdfToolError("请输入水印文字")
    if options.is_image and options.image_path is None:
        raise PdfToolError("未选择水印图片")

    natural: Optional[tuple[int, int]] = None
    stream: Optional[bytes] = None
    if options.is_image:
        path = Path(options.image_path)
        natural = image_natural_size(path)
        stream = _prepare_image(path, options.opacity)

    changes: list[ContentChange] = []
    for index in sorted({i for i in pages if 0 <= i < document.page_count}):
        page = document.load_page(index)
        before = page_snapshot(page)
        layout = build_layout(options, page.rect.width, page.rect.height, natural)
        if not layout.instances:
            continue
        if options.is_image:
            _write_image(page, options, layout, stream or b"")
        else:
            _write_text(page, options, layout)
        after = page_snapshot(page)
        if after.contents != before.contents:
            changes.append(ContentChange(page=index, before=before, after=after))
    # 字体子集化推迟到保存时在副本上做，避免工作文档的字体被裁成残缺字形
    return changes
