"""批注图层：只通过固定 author 标识管理本工具创建的注释。

- 新增批注使用 PyMuPDF 注释对象（属于 PDF 注释图层，不改动原始文字流）。
- 删除 / 橡皮擦只处理 author == AUTHOR_TAG 的注释，PDF 原有注释一律保留。
- 撤销重做覆盖批注的新增、删除、局部擦除与页面内容流变化（水印）；
  页面结构修改会清空撤销栈。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional

from PySide6.QtCore import QObject, Signal

from ..core.document import PdfDocument
from ..core.fitz_backend import fitz
from .watermark import ContentSnapshot, restore_page_snapshot

AUTHOR_TAG = "PdfTool"
ANNOT_TITLE = "PdfTool"

KIND_TEXT = "text"
KIND_RECT = "rect"
KIND_CIRCLE = "circle"
KIND_LINE = "line"
KIND_ARROW = "arrow"
KIND_INK = "ink"

_TYPE_TO_KIND = {
    "FreeText": KIND_TEXT,
    "Square": KIND_RECT,
    "Circle": KIND_CIRCLE,
    "Line": KIND_LINE,
    "Ink": KIND_INK,
}
_KIND_TO_TYPE = {
    KIND_TEXT: "FreeText",
    KIND_RECT: "Square",
    KIND_CIRCLE: "Circle",
    KIND_LINE: "Line",
    KIND_INK: "Ink",
}


@dataclass
class AnnotationSpec:
    kind: str
    page: int
    color: tuple[float, float, float] = (0.85, 0.2, 0.2)
    width: float = 2.0
    rect: Optional[tuple[float, float, float, float]] = None
    points: list[tuple[float, float]] = field(default_factory=list)
    strokes: list[list[tuple[float, float]]] = field(default_factory=list)
    text: str = ""
    font_size: float = 14.0


def _has_cjk(text: str) -> bool:
    return any(ord(ch) > 0x2E7F for ch in text)


def _font_name(text: str) -> str:
    return "china-s" if _has_cjk(text) else "helv"


def make_text_rect(point: tuple[float, float], text: str, font_size: float) -> tuple[float, float, float, float]:
    """根据点击位置估算自由文本批注的矩形。"""
    lines = text.splitlines() or [""]
    longest = max(len(line) for line in lines)
    width = max(120.0, longest * font_size * 0.72 + 16)
    height = max(font_size * 1.8, len(lines) * font_size * 1.45 + 10)
    x, y = point
    return (x, y, x + width, y + height)


def _arrow_strokes(p1: tuple[float, float], p2: tuple[float, float], width: float):
    angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    head = max(8.0, width * 5.0)
    left = (
        p2[0] - head * math.cos(angle - math.pi / 7),
        p2[1] - head * math.sin(angle - math.pi / 7),
    )
    right = (
        p2[0] - head * math.cos(angle + math.pi / 7),
        p2[1] - head * math.sin(angle + math.pi / 7),
    )
    return [[(p1[0], p1[1]), (p2[0], p2[1])], [(p2[0], p2[1]), left], [(p2[0], p2[1]), right]]


def _tag_info(content: Optional[str] = None) -> dict:
    """作者标识写入 PDF 注释的 /T 字段。

    PyMuPDF 旧版把 author 映射到 /T，新版（>=1.28）只认 title，
    因此两个键都传：旧版用 author，新版用 title，读回时两者都接受。
    """
    info = {"author": AUTHOR_TAG, "title": ANNOT_TITLE}
    if content is not None:
        info["content"] = content
    return info


def _annot_tag(annot) -> str:
    try:
        info = annot.info or {}
    except Exception:
        info = {}
    tag = info.get("title") or info.get("author") or ""
    if tag:
        return str(tag)
    # 兜底：直接读注释对象的 /T 字段
    try:
        page = annot.parent
        kind, value = page.parent.xref_get_key(annot.xref, "T")
        if kind in ("string", "name") and value:
            return str(value).strip("()")
    except Exception:
        pass
    return ""


def _style_annot(annot, color, width: float) -> None:
    try:
        annot.set_colors(stroke=color)
    except Exception:
        pass
    try:
        annot.set_border(width=max(0.5, float(width)))
    except Exception:
        pass
    try:
        annot.set_info(_tag_info())
    except Exception:
        pass
    annot.update()


def _points_pairs(strokes: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """PyMuPDF 的 Ink 注释要求 “float 对” 序列，不能传 Point 对象。"""
    return [[(float(x), float(y)) for x, y in stroke] for stroke in strokes if len(stroke) >= 2]


def _annot_kind(annot) -> str:
    try:
        type_name = annot.type[1] if isinstance(annot.type, (tuple, list)) else str(annot.type)
    except Exception:
        return ""
    return _TYPE_TO_KIND.get(type_name, "")


def _as_point(item) -> Optional[tuple[float, float]]:
    if hasattr(item, "x"):
        try:
            return (float(item.x), float(item.y))
        except Exception:
            return None
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        try:
            return (float(item[0]), float(item[1]))
        except Exception:
            return None
    return None


def _ink_strokes(annot) -> list[list[tuple[float, float]]]:
    """读取 Ink 注释的全部笔画（PyMuPDF 1.28 返回“笔画列表的列表”）。"""
    try:
        raw = annot.vertices or []
    except Exception:
        return []
    if not raw:
        return []
    strokes: list[list[tuple[float, float]]] = []
    first = raw[0]
    nested = (
        isinstance(first, (list, tuple))
        and not hasattr(first, "x")
        and bool(first)
        and _as_point(first[0]) is not None
    )
    if nested:
        for stroke in raw:
            pts = [p for p in (_as_point(item) for item in stroke) if p is not None]
            if len(pts) >= 2:
                strokes.append(pts)
    else:
        pts = [p for p in (_as_point(item) for item in raw) if p is not None]
        if len(pts) >= 2:
            strokes.append(pts)
    return strokes


def _annot_style(annot) -> tuple[tuple[float, float, float], float]:
    color = (0.85, 0.2, 0.2)
    try:
        stroke = (annot.colors or {}).get("stroke") or None
        if stroke and len(stroke) >= 3:
            color = (float(stroke[0]), float(stroke[1]), float(stroke[2]))
    except Exception:
        pass
    width = 2.0
    try:
        width = float((annot.border or {}).get("width", 2.0) or 2.0)
    except Exception:
        pass
    return color, max(0.5, width)


def _lerp(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _polyline_length(points: list[tuple[float, float]]) -> float:
    return sum(
        math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    )


def _surviving_intervals(
    a: tuple[float, float],
    b: tuple[float, float],
    centers: list[tuple[float, float]],
    radius: float,
) -> list[tuple[float, float]]:
    """线段 a→b 上未被橡皮擦圆覆盖的参数区间。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-9:
        return [(0.0, 1.0)] if all(math.hypot(a[0] - c[0], a[1] - c[1]) > radius for c in centers) else []

    cuts: list[tuple[float, float]] = []
    for cx, cy in centers:
        fx, fy = a[0] - cx, a[1] - cy
        bb = 2 * (fx * dx + fy * dy)
        cc = fx * fx + fy * fy - radius * radius
        disc = bb * bb - 4 * length_sq * cc
        if disc <= 0:
            continue
        root = math.sqrt(disc)
        t1 = (-bb - root) / (2 * length_sq)
        t2 = (-bb + root) / (2 * length_sq)
        t1, t2 = max(0.0, t1), min(1.0, t2)
        if t2 > t1:
            cuts.append((t1, t2))

    if not cuts:
        return [(0.0, 1.0)]

    cuts.sort()
    merged: list[tuple[float, float]] = []
    for t1, t2 in cuts:
        if merged and t1 <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], t2))
        else:
            merged.append((t1, t2))

    result: list[tuple[float, float]] = []
    cursor = 0.0
    for t1, t2 in merged:
        if t1 > cursor + 1e-9:
            result.append((cursor, t1))
        cursor = max(cursor, t2)
    if cursor < 1.0 - 1e-9:
        result.append((cursor, 1.0))
    return result


def _split_stroke(
    stroke: list[tuple[float, float]],
    centers: list[tuple[float, float]],
    radius: float,
) -> list[list[tuple[float, float]]]:
    """把一条笔画按橡皮擦覆盖区域切成若干段，返回仍然保留的折线。"""
    if len(stroke) < 2:
        return [stroke]

    pieces: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    for index in range(len(stroke) - 1):
        a, b = stroke[index], stroke[index + 1]
        intervals = _surviving_intervals(a, b, centers, radius)
        if not intervals:
            if current:
                pieces.append(current)
                current = []
            continue

        for t1, t2 in intervals:
            p1 = _lerp(a, b, t1)
            p2 = _lerp(a, b, t2)
            if t1 <= 1e-6:
                if current:
                    current.append(p2)
                else:
                    current = [p1, p2]
            else:
                if current:
                    pieces.append(current)
                current = [p1, p2]
            if t2 < 1.0 - 1e-6:
                pieces.append(current)
                current = []

    if current:
        pieces.append(current)

    cleaned: list[list[tuple[float, float]]] = []
    for piece in pieces:
        deduped: list[tuple[float, float]] = []
        for point in piece:
            if not deduped or math.hypot(point[0] - deduped[-1][0], point[1] - deduped[-1][1]) > 0.01:
                deduped.append(point)
        if len(deduped) >= 2 and _polyline_length(deduped) > 0.4:
            cleaned.append(deduped)
    return cleaned


def partial_erase_strokes(
    strokes: list[list[tuple[float, float]]],
    centers: list[tuple[float, float]],
    radius: float,
) -> tuple[list[list[tuple[float, float]]], bool]:
    remaining: list[list[tuple[float, float]]] = []
    changed = False
    for stroke in strokes:
        pieces = _split_stroke(stroke, centers, radius)
        if len(pieces) != 1 or _polyline_length(pieces[0]) < _polyline_length(stroke) - 0.01:
            changed = True
        remaining.extend(pieces)
    return remaining, changed


def partial_erase_ink(
    annot,
    centers: list[tuple[float, float]],
    radius: float,
) -> tuple[list[list[tuple[float, float]]], bool]:
    """返回 (剩余笔画, 是否发生变化)；整条笔迹被覆盖时剩余为空列表。"""
    return partial_erase_strokes(_ink_strokes(annot), centers, radius)


def create_annotation(page, spec: AnnotationSpec) -> dict:
    """在页面上创建批注，返回可用于撤销/重做的 payload。"""
    kind = spec.kind
    color = tuple(spec.color)
    payload = {
        "kind": kind,
        "page": spec.page,
        "xref": 0,
        "rect": None,
        "points": [],
        "strokes": [],
        "color": list(color),
        "width": float(spec.width),
        "text": spec.text,
        "font_size": float(spec.font_size),
    }

    if kind == KIND_TEXT:
        rect = spec.rect or make_text_rect((0, 0), spec.text, spec.font_size)
        freetext = None
        for fontname in (_font_name(spec.text), "helv"):
            try:
                freetext = page.add_freetext_annot(
                    fitz.Rect(rect),
                    spec.text,
                    fontsize=spec.font_size,
                    fontname=fontname,
                    text_color=color,
                    align=0,
                )
                break
            except Exception:
                freetext = None
        if freetext is None:
            raise RuntimeError("创建文本批注失败（字体不支持）")
        try:
            freetext.set_info(_tag_info(spec.text))
        except Exception:
            pass
        try:
            freetext.set_border(width=0)
        except Exception:
            pass
        freetext.update()
        payload.update(xref=freetext.xref, rect=tuple(rect))
        return payload

    if kind in (KIND_RECT, KIND_CIRCLE):
        rect = fitz.Rect(spec.rect or (0, 0, 10, 10))
        annot = page.add_rect_annot(rect) if kind == KIND_RECT else page.add_circle_annot(rect)
        _style_annot(annot, color, spec.width)
        payload.update(xref=annot.xref, rect=tuple(rect))
        return payload

    if kind in (KIND_LINE, KIND_ARROW):
        if len(spec.points) < 2:
            raise RuntimeError("直线/箭头需要两个端点")
        p1, p2 = spec.points[0], spec.points[1]
        if kind == KIND_LINE:
            annot = page.add_line_annot(fitz.Point(*p1), fitz.Point(*p2))
            _style_annot(annot, color, spec.width)
            payload.update(xref=annot.xref, points=[p1, p2])
            return payload
        strokes = _arrow_strokes(p1, p2, spec.width)
        annot = page.add_ink_annot(_points_pairs(strokes))
        _style_annot(annot, color, spec.width)
        payload.update(xref=annot.xref, points=[p1, p2], strokes=strokes)
        return payload

    if kind == KIND_INK:
        strokes = spec.strokes or ([spec.points] if spec.points else [])
        strokes = _points_pairs(strokes)
        if not strokes:
            raise RuntimeError("手绘批注没有有效轨迹")
        annot = page.add_ink_annot(strokes)
        _style_annot(annot, color, spec.width)
        payload.update(xref=annot.xref, strokes=[[(float(x), float(y)) for x, y in s] for s in strokes])
        return payload

    raise RuntimeError(f"未知批注类型：{kind}")


def refresh_payload(target: dict, new_payload: dict) -> None:
    """原位更新 payload。

    撤销栈里多个条目可能引用同一份状态（例如连续切削的 after / before），
    原位更新才能让所有引用同步到重建后的新 xref。
    """
    target.clear()
    target.update(new_payload)


def apply_payload(page, payload: dict) -> dict:
    """按 payload 重新创建批注（撤销删除 / 重做新增）。"""
    spec = AnnotationSpec(
        kind=payload["kind"],
        page=int(payload.get("page", 0)),
        color=tuple(payload.get("color") or (0.85, 0.2, 0.2)),
        width=float(payload.get("width", 2.0)),
        rect=tuple(payload["rect"]) if payload.get("rect") else None,
        points=[tuple(p) for p in payload.get("points") or []],
        strokes=[[tuple(p) for p in s] for s in payload.get("strokes") or []],
        text=payload.get("text", ""),
        font_size=float(payload.get("font_size", 14.0)),
    )
    new_payload = create_annotation(page, spec)
    new_payload["page"] = payload.get("page", 0)
    return new_payload


def payload_from_annot(page_index: int, annot) -> dict:
    """把已有批注（本工具创建的）转成可重建的 payload。"""
    type_name = annot.type[1] if isinstance(annot.type, (tuple, list)) else str(annot.type)
    kind = _TYPE_TO_KIND.get(type_name, KIND_INK)
    colors = {}
    try:
        colors = annot.colors or {}
    except Exception:
        pass
    color = colors.get("stroke") or (0.85, 0.2, 0.2)
    width = 2.0
    try:
        width = float((annot.border or {}).get("width", 2.0) or 2.0)
    except Exception:
        pass

    points: list[tuple[float, float]] = []
    strokes: list[list[tuple[float, float]]] = []
    if kind == KIND_LINE:
        try:
            verts = [p for p in (_as_point(item) for item in (annot.vertices or [])) if p is not None]
        except Exception:
            verts = []
        points = verts[:2]
    elif kind == KIND_INK:
        strokes = _ink_strokes(annot)

    text = ""
    try:
        text = (annot.info or {}).get("content", "") or ""
    except Exception:
        pass

    return {
        "kind": kind,
        "page": page_index,
        "xref": int(annot.xref),
        "rect": tuple(annot.rect),
        "points": points,
        "strokes": strokes,
        "color": list(color),
        "width": width,
        "text": text or "文本",
        "font_size": 14.0,
    }


# ================= 查询 / 删除 =================


def iter_tool_annots(page) -> Iterator:
    """只遍历带本工具 author 标识的批注。"""
    try:
        annots = page.annots()
    except Exception:
        return
    if annots is None:
        return
    for annot in annots:
        if _annot_tag(annot) == AUTHOR_TAG:
            yield annot


def annots_in_rect(page, rect) -> list:
    target = fitz.Rect(rect)
    result = []
    for annot in iter_tool_annots(page):
        try:
            if fitz.Rect(annot.rect).intersects(target):
                result.append(annot)
        except Exception:
            continue
    return result


def _point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _annot_precise_hit(annot, point: tuple[float, float], radius: float) -> bool:
    """橡皮擦命中判断：直线/手绘按到轨迹的距离，其余按包围盒。"""
    kind = _annot_kind(annot)
    width = 2.0
    try:
        width = float((annot.border or {}).get("width", 2.0) or 2.0)
    except Exception:
        pass
    tol = radius + width / 2
    px, py = point

    if kind == KIND_INK:
        for stroke in _ink_strokes(annot):
            for i in range(len(stroke) - 1):
                if _point_segment_distance(px, py, *stroke[i], *stroke[i + 1]) <= tol:
                    return True
        return False

    if kind == KIND_LINE:
        try:
            verts = [p for p in (_as_point(item) for item in (annot.vertices or [])) if p is not None]
        except Exception:
            verts = []
        if len(verts) >= 2:
            return _point_segment_distance(px, py, *verts[0], *verts[1]) <= tol
        return False

    target = fitz.Rect(point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius)
    try:
        return fitz.Rect(annot.rect).intersects(target)
    except Exception:
        return False


def annot_at(page, point: tuple[float, float]):
    """返回点击位置命中的本工具批注（后添加的优先）。"""
    p = fitz.Point(point[0], point[1])
    hit = None
    for annot in iter_tool_annots(page):
        try:
            if fitz.Rect(annot.rect).contains(p):
                hit = annot
        except Exception:
            continue
    return hit


def delete_annot_by_xref(page, xref: int) -> bool:
    for annot in iter_tool_annots(page):
        if annot.xref == xref:
            page.delete_annot(annot)
            return True
    return False


class AnnotationController(QObject):
    """批注增删 + 简化撤销重做。"""

    changed = Signal(int)       # 发生变化的页索引
    undo_state_changed = Signal()
    MAX_STACK = 200

    def __init__(self, document: PdfDocument, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._doc = document
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._created: dict[int, dict] = {}
        self._batch_depth = 0
        self._batch_entries: list[dict] = []
        self._deferred_pages: set[int] = set()
        document.opened.connect(self.clear)
        document.reset.connect(self.clear)
        document.closed.connect(self.clear)

    # ---------------- 栈管理 ----------------

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._created.clear()
        self._batch_depth = 0
        self._batch_entries.clear()
        self._deferred_pages.clear()
        self.undo_state_changed.emit()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _push(self, entry: dict) -> None:
        if self._batch_depth > 0:
            self._batch_entries.append(entry)
            return
        self._undo.append(entry)
        if len(self._undo) > self.MAX_STACK:
            self._undo.pop(0)
        self._redo.clear()
        self.undo_state_changed.emit()

    def record_content_change(
        self, page_index: int, before: ContentSnapshot, after: ContentSnapshot
    ) -> None:
        """记录一次页面内容流变化（例如水印），使其可撤销/重做。"""
        self._push(
            {
                "action": "content",
                "page": int(page_index),
                "before": before,
                "after": after,
            }
        )
        self._commit_page(int(page_index))

    def _commit_page(self, page_index: int) -> None:
        """标记页面已改动。

        批次进行中只记录页号，等 end_batch 统一提交一次：拖动擦除时每个采样点
        都改写批注，如果每次都通知重渲染，GUI 线程会被序列化整份 PDF 拖慢，产生顿挫。
        """
        if self._batch_depth > 0:
            self._deferred_pages.add(page_index)
            return
        self._doc.mark_page_content_changed(page_index)
        self.changed.emit(page_index)

    def begin_batch(self) -> None:
        """开始一次连续操作（如橡皮擦拖动），期间改动合并为一次撤销。"""
        self._batch_depth += 1
        if self._batch_depth == 1:
            self._batch_entries = []

    def end_batch(self) -> None:
        if self._batch_depth <= 0:
            return
        self._batch_depth -= 1
        if self._batch_depth > 0:
            return
        entries = self._batch_entries
        self._batch_entries = []
        pages = self._deferred_pages
        self._deferred_pages = set()
        if entries:
            pack = entries[0] if len(entries) == 1 else {"action": "batch", "items": entries}
            self._undo.append(pack)
            if len(self._undo) > self.MAX_STACK:
                self._undo.pop(0)
            self._redo.clear()
            self.undo_state_changed.emit()
        for page_index in sorted(pages):
            self._doc.mark_page_content_changed(page_index)
            self.changed.emit(page_index)

    # ---------------- 新增 / 删除 ----------------

    def add(self, spec: AnnotationSpec) -> bool:
        if not self._doc.is_open or not (0 <= spec.page < self._doc.page_count):
            return False
        page = self._doc.load_page(spec.page)
        payload = create_annotation(page, spec)
        payload["page"] = spec.page
        self._created[payload["xref"]] = payload
        self._push({"action": "add", "payload": payload})
        self._commit_page(spec.page)
        return True

    def delete(self, page_index: int, xref: int) -> bool:
        if not self._doc.is_open or not (0 <= page_index < self._doc.page_count):
            return False
        page = self._doc.load_page(page_index)
        payload = self._created.get(xref)
        if payload is None:
            target = None
            for annot in iter_tool_annots(page):
                if annot.xref == xref:
                    target = annot
                    break
            if target is None:
                return False
            payload = payload_from_annot(page_index, target)
        if not delete_annot_by_xref(page, xref):
            return False
        self._created.pop(xref, None)
        self._push({"action": "delete", "payload": payload})
        self._commit_page(page_index)
        return True

    def erase(self, page_index: int, point: tuple[float, float], radius: float) -> int:
        return self.erase_many(page_index, [point], radius)

    def erase_many(self, page_index: int, points: list, radius: float) -> int:
        """沿橡皮擦轨迹局部擦除：笔迹类按轨迹切割，形状类整条删除。

        手绘/直线只在被擦到的位置断开，未接触的部分保留；整批只触发一次重绘。
        """
        if not self._doc.is_open or not (0 <= page_index < self._doc.page_count):
            return 0
        points = list(points or [])
        if not points:
            return 0
        page = self._doc.load_page(page_index)
        radius = max(1.0, float(radius))

        affected = 0
        for annot in list(iter_tool_annots(page)):
            try:
                if not any(_annot_precise_hit(annot, point, radius) for point in points):
                    continue
            except Exception:
                continue

            kind = _annot_kind(annot)
            if kind in (KIND_INK, KIND_LINE):
                if self._erase_stroke_annot(page_index, page, annot, points, radius):
                    affected += 1
                continue

            payload = self._created.get(annot.xref)
            if payload is None:
                payload = payload_from_annot(page_index, annot)
            if not delete_annot_by_xref(page, annot.xref):
                continue
            self._created.pop(annot.xref, None)
            self._push({"action": "delete", "payload": payload})
            affected += 1

        if affected:
            self._commit_page(page_index)
        return affected

    def _erase_stroke_annot(self, page_index: int, page, annot, points: list, radius: float) -> bool:
        """按橡皮擦轨迹切割一条笔迹，保留的碎段重建为新的 Ink 批注。"""
        strokes = _ink_strokes(annot)
        if not strokes:
            return False
        remaining, changed = partial_erase_strokes(strokes, points, radius)
        if not changed:
            return False

        color, width = _annot_style(annot)
        before = self._created.get(annot.xref)
        if before is None:
            before = payload_from_annot(page_index, annot)
        if not delete_annot_by_xref(page, annot.xref):
            return False
        self._created.pop(annot.xref, None)

        if not remaining:
            self._push({"action": "delete", "payload": before})
            return True

        try:
            new_annot = page.add_ink_annot(_points_pairs(remaining))
        except Exception:
            restored = apply_payload(page, before)
            refresh_payload(before, restored)
            self._created[int(before["xref"])] = before
            return False

        _style_annot(new_annot, color, width)
        after = payload_from_annot(page_index, new_annot)
        self._created[int(after["xref"])] = after
        self._push({"action": "replace", "before": before, "after": after})
        return True

    # ---------------- 撤销 / 重做 ----------------

    @staticmethod
    def _payload_page(payload: dict) -> int:
        return int(payload.get("page", 0))

    def _apply_undo(self, entry: dict, pages: set[int]) -> bool:
        action = entry.get("action")
        payload = entry.get("payload") or {}
        if action == "add":
            page_index = self._payload_page(payload)
            if not (0 <= page_index < self._doc.page_count):
                return False
            page = self._doc.load_page(page_index)
            delete_annot_by_xref(page, int(payload["xref"]))
            self._created.pop(int(payload["xref"]), None)
            pages.add(page_index)
            return True

        if action == "delete":
            page_index = self._payload_page(payload)
            if not (0 <= page_index < self._doc.page_count):
                return False
            page = self._doc.load_page(page_index)
            new_payload = apply_payload(page, payload)
            refresh_payload(payload, new_payload)
            self._created[int(payload["xref"])] = payload
            pages.add(page_index)
            return True

        if action == "replace":
            before = entry["before"]
            after = entry["after"]
            page_index = self._payload_page(before)
            if not (0 <= page_index < self._doc.page_count):
                return False
            page = self._doc.load_page(page_index)
            delete_annot_by_xref(page, int(after["xref"]))
            self._created.pop(int(after["xref"]), None)
            new_payload = apply_payload(page, before)
            refresh_payload(before, new_payload)
            self._created[int(before["xref"])] = before
            pages.add(page_index)
            return True

        if action == "content":
            page_index = int(entry.get("page", 0))
            if not (0 <= page_index < self._doc.page_count):
                return False
            restore_page_snapshot(self._doc.load_page(page_index), entry["before"])
            pages.add(page_index)
            return True
        return False

    def _apply_redo(self, entry: dict, pages: set[int]) -> bool:
        action = entry.get("action")
        payload = entry.get("payload") or {}
        if action == "add":
            page_index = self._payload_page(payload)
            if not (0 <= page_index < self._doc.page_count):
                return False
            page = self._doc.load_page(page_index)
            new_payload = apply_payload(page, payload)
            refresh_payload(payload, new_payload)
            self._created[int(payload["xref"])] = payload
            pages.add(page_index)
            return True

        if action == "delete":
            page_index = self._payload_page(payload)
            if not (0 <= page_index < self._doc.page_count):
                return False
            page = self._doc.load_page(page_index)
            delete_annot_by_xref(page, int(payload["xref"]))
            self._created.pop(int(payload["xref"]), None)
            pages.add(page_index)
            return True

        if action == "replace":
            before = entry["before"]
            after = entry["after"]
            page_index = self._payload_page(after)
            if not (0 <= page_index < self._doc.page_count):
                return False
            page = self._doc.load_page(page_index)
            delete_annot_by_xref(page, int(before["xref"]))
            self._created.pop(int(before["xref"]), None)
            new_payload = apply_payload(page, after)
            refresh_payload(after, new_payload)
            self._created[int(after["xref"])] = after
            pages.add(page_index)
            return True

        if action == "content":
            page_index = int(entry.get("page", 0))
            if not (0 <= page_index < self._doc.page_count):
                return False
            restore_page_snapshot(self._doc.load_page(page_index), entry["after"])
            pages.add(page_index)
            return True
        return False

    def _history_applied(self, pages: set[int]) -> None:
        for page_index in sorted(pages):
            self._doc.mark_page_content_changed(page_index)
            self.changed.emit(page_index)
        self.undo_state_changed.emit()

    def undo(self) -> bool:
        if not self._undo or not self._doc.is_open:
            return False
        entry = self._undo.pop()
        pages: set[int] = set()
        if entry.get("action") == "batch":
            for item in reversed(entry["items"]):
                self._apply_undo(item, pages)
        else:
            self._apply_undo(entry, pages)
        if not pages:
            self.undo_state_changed.emit()
            return False
        self._redo.append(entry)
        self._history_applied(pages)
        return True

    def redo(self) -> bool:
        if not self._redo or not self._doc.is_open:
            return False
        entry = self._redo.pop()
        pages: set[int] = set()
        if entry.get("action") == "batch":
            for item in entry["items"]:
                self._apply_redo(item, pages)
        else:
            self._apply_redo(entry, pages)
        if not pages:
            self.undo_state_changed.emit()
            return False
        self._undo.append(entry)
        self._history_applied(pages)
        return True
