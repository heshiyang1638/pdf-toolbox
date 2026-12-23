"""中间预览画布：单页 / 连续滚动，虚拟化渲染 + 缩放/平移/批注交互。

交互规范（固定）：
- 普通滚轮：滚动；Ctrl+滚轮：缩放；
- 中键拖拽 / 空格+左键拖拽：平移；
- 批注选择模式：左键用于框选、选中批注，不触发画布平移。

渲染规则：后台只回传 QImage，本控件在主线程创建显示用位图。
"""

from __future__ import annotations

import bisect
import math
import time
from typing import Optional

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QStyle

from ..core.cache import LRUCache
from ..core.document import PdfDocument
from ..core.fitz_backend import fitz
from ..core.renderer import KIND_PAGE, RenderResult, RenderService
from ..ops.annotations import annot_at, annots_in_rect, iter_tool_annots, make_text_rect
from ..ops.text_edit import find_spans

from .resources import eraser_cursor, pen_cursor
from .theme import current_theme

TOOL_PAN = "pan"
TOOL_SELECT = "select"
TOOL_TEXT = "text"
TOOL_RECT = "rect"
TOOL_CIRCLE = "circle"
TOOL_LINE = "line"
TOOL_ARROW = "arrow"
TOOL_INK = "ink"
TOOL_ERASER = "eraser"
TOOL_EDIT_TEXT = "edit_text"

DRAWING_TOOLS = {TOOL_RECT, TOOL_CIRCLE, TOOL_LINE, TOOL_ARROW, TOOL_INK}

MODE_SINGLE = "single"
MODE_CONTINUOUS = "continuous"
# 双页视图：左右并排两页，同样连续滚动
MODE_TWO_PAGE = "two_page"

MARGIN = 18
GAP = 14
# 宽度超过常见页宽这个倍数的页面视为跨页大图（漫画里的双页跨页）：
# 双页视图里单独占一行，不能被拿来当全文档的统一列宽。
SPREAD_PAGE_RATIO = 1.35


def _two_page_rows(widths: list[float]) -> list[list[int]]:
    """双页视图的行分组：普通页两两成对，跨页大图单独一行。"""
    if not widths:
        return []
    typical = sorted(widths)[len(widths) // 2]
    wide = [width > typical * SPREAD_PAGE_RATIO for width in widths]
    rows: list[list[int]] = []
    index = 0
    while index < len(widths):
        if wide[index] or index + 1 >= len(widths) or wide[index + 1]:
            rows.append([index])
            index += 1
        else:
            rows.append([index, index + 1])
            index += 2
    return rows

MIN_ZOOM = 0.12
MAX_ZOOM = 8.0
ERASER_RADIUS_PT = 12.0
# 手绘采样阈值（屏幕逻辑像素）：鼠标事件里的相邻两点比这还近就丢掉。
# 不丢会积累大量重复点（每段都更短、更难画顺），丢掉也不会有可见缺口。
INK_SAMPLE_MIN_PX = 1.5
# 橡皮擦拖动时的刷新节流：每 70ms 提交一次擦除，避免每个鼠标事件都触发整页重渲染
ERASE_FLUSH_INTERVAL = 0.07
# 连续滚动/滚轮触发的渲染去抖：滚动停下后约 35ms 才开始渲染（只用于预取邻居页，
# 视口内缺图的页会立即请求，见 scrollContentsBy）
RENDER_DEBOUNCE_MS = 35
# 缩放去抖：连续按缩放键时不断延后，停手后才渲染，避免每个中间比例都排队。
# 不能太长：这段窗口里画面一直是拉伸的旧图（模糊），超过 ~80ms 就会明显
# “跟不上手”；也不能太短：每个中间比例都真渲染一遍反而把 CPU 占满。
# 45ms 足以合并连续滚轮事件（相邻事件通常 10~30ms），又把“停手→清晰”缩短近一半。
ZOOM_RENDER_DELAY_MS = 45
# 缩放过渡期保留的旧位图张数（拉伸顶替显示，避免出现大片“渲染中…”）
PLACEHOLDER_PAGES = 6

# 高倍缩放分块渲染：整页位图在 8x 下约 27MPx/80MB（dpr 1.25 时更多），
# 渲染一次要 200ms+，缩放后要等很久才清晰，滚动时也只剩空白。
# 整页像素超过阈值后改为只渲染视口附近的 512px 方块：
# 出图快（单块几毫秒）、内存小，滚动/平移时只需要补新露出的块。
TILE_PX = 512
TILE_AREA_LIMIT = 2_000_000
TILE_CACHE_ITEMS = 600
TILE_CACHE_BYTES = 192 * 1024 * 1024
# 同时在途的块请求上限：再多只会排队占住两个渲染进程，被取消时也来不及
TILE_MAX_INFLIGHT = 24
# 缩放过渡时保留的旧块数量（归一化坐标，任意倍率都能拉伸顶上）；
# 一块 512×512 约 0.75MB，48 块约 36MB，只为让缩放瞬间不闪白
TILE_PLACEHOLDER_LIMIT = 48

# 平滑滚轮：鼠标滚轮一格是"瞬移"，快速滚动时画面一顿一顿的。
# 改成把待滚距离按帧逐步扔掉，缓出（先快后慢），鼠标手感就连续了。
# 触控板给的是连续的像素增量（pixelDelta），本身就跟手，不加动画。
#
# 按“屏幕刷新率 + 经过时间”推进，而不是固定 10ms 定时器 + 固定 45% 衰减：
# - 10ms 比 60Hz 刷新还密，滚动条每 10ms 变一次，但画面 16.7ms 才呈现一次，
#   于是有的帧走两步、有的帧走一步，速度忽快忽慢 —— 这正是“一顿一顿”的来源；
# - 固定比例衰减意味着 90% 的距离在前两帧就走完，观感仍是“跳一下再爬”。
# 用时间常数算每帧应走的比例：单格滚轮变成 6~8 帧的连续滑行，且与帧率无关。
WHEEL_STEP_PX = 110
SMOOTH_SCROLL_TAU = 0.045    # 指数缓出的时间常数（秒）：约 100ms 走完 90%
SMOOTH_SCROLL_MIN_STEP = 6.0 # 余量不足 6px 的尾巴一帧走完，避免收尾“爬行”

PAGE_CACHE_ITEMS = 28
PAGE_CACHE_BYTES = 384 * 1024 * 1024
# “编辑内容”模式最多缓存多少页的文字片段（每页一份，含版式信息）
SPANS_CACHE_PAGES = 24


class PdfCanvas(QAbstractScrollArea):
    page_changed = Signal(int)
    zoom_changed = Signal(float)
    status_message = Signal(str)
    annotation_requested = Signal(dict)
    text_annotation_requested = Signal(int, tuple)
    text_edit_requested = Signal(int, tuple)
    erase_requested = Signal(int, list, float)
    erase_started = Signal()
    erase_finished = Signal()
    delete_annotations_requested = Signal(int, list)
    selection_changed = Signal(int)
    # 页面右键菜单：页号、全局坐标（拖动 / 选择工具下右键某一页时发出）
    page_menu_requested = Signal(int, QPoint)

    def __init__(self, render_service: RenderService, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setMouseTracking(True)
        self.viewport().setAutoFillBackground(False)
        self.verticalScrollBar().setSingleStep(48)
        self.horizontalScrollBar().setSingleStep(48)

        self._render = render_service
        self._doc: Optional[PdfDocument] = None
        self._mode = MODE_CONTINUOUS
        self._zoom = 1.0
        self._current = 0
        # 程序化翻页期间置位：此时滚动是"翻页的结果"，滚动事件不应反过来改写当前页
        self._nav_locked = False
        self._cache = LRUCache(
            max_items=PAGE_CACHE_ITEMS,
            max_bytes=PAGE_CACHE_BYTES,
            on_evict=self._on_cache_evict,
        )
        self._pending: dict[int, object] = {}
        # 渲染失败键：整页用 (page,w,h,version)，高倍分块页用带 tx/ty 的块键
        self._failed: set[tuple] = set()
        # 高倍缩放下按块渲染：块缓存、在途请求、缩放过渡用的旧块
        self._tile_cache = LRUCache(
            max_items=TILE_CACHE_ITEMS,
            max_bytes=TILE_CACHE_BYTES,
            on_evict=self._on_tile_evict,
        )
        self._tile_pending: dict[tuple[int, int, int, int, int, int], object] = {}
        # 页号 -> 该页当前在缓存里的块键：绘制时只遍历这几页，不用扫描整个块缓存
        self._tiles_by_page: dict[int, set[tuple[int, int, int, int, int, int]]] = {}
        self._tile_placeholder: dict[int, list[tuple[tuple[float, float, float, float], QImage]]] = {}
        self._tiles_clearing = False
        # 已标记过期、等待重渲染的页：缓存里保留旧位图用于过渡显示，避免刷新时页面变白
        self._stale_pages: set[int] = set()
        # 拖动擦除期间的局部补丁：按 PDF 矩形存放刚渲染出来的干净区域，盖在旧位图上即时显示擦除效果
        self._erase_patches: dict[int, list[tuple[tuple[float, float, float, float], QImage]]] = {}
        # 缩放过渡用的旧位图：按页存一张，新分辨率的位图到位前先拉伸顶上
        self._placeholder: dict[int, QImage] = {}
        self._layout: dict[int, QRectF] = {}
        self._layout_key = None
        # 布局的页序与各页 top：_visible_pages() 用二分查找候选页，
        # 不再对整篇文档逐页求矩形（几百页文档里每次重绘要白花好几毫秒）
        self._layout_order: list[int] = []
        self._layout_tops: list[float] = []
        # _visible_pages() 的记忆化缓存：(键, 可视页列表)
        self._visible_cache = None
        self._content_w = 0.0
        self._content_h = 0.0
        # 滚动条可见性同步的防重入标记：控件隐藏时也能安全完成一次校正
        self._scroll_sync_pending = False
        self._memory_saver = False

        self._tool = TOOL_PAN
        self._annot_color = QColor(220, 50, 50)
        self._annot_width = 2.0
        self._annot_font_size = 14.0

        self._drawing = False
        self._draw_page = -1
        self._draw_points: list[tuple[float, float]] = []
        self._draw_widget_points: list[QPointF] = []
        self._draw_start: Optional[QPointF] = None
        # 松手提笔后、新位图回来前的空档：按 PDF 坐标暂存刚提交的笔迹并继续叠画，
        # 避免笔迹先消失、等渲染回来再“跳”出来
        self._pending_ink: list[tuple[int, list[tuple[float, float]], QColor, float]] = []

        self._rubber_start: Optional[QPointF] = None
        self._rubber_rect: Optional[QRectF] = None
        self._selected: list[tuple[int, int]] = []
        # “编辑内容”模式的文字片段缓存：键为 (页码, 文档版本)，值可点击的方框列表
        self._spans_cache: dict[tuple[int, int], list] = {}
        self._hover_span: Optional[tuple[int, int]] = None
        # 全文搜索高亮：[(页码, 页面坐标矩形)] 与当前选中的结果序号；
        # 按页分组后绘制时只遍历可见页，不用在每一帧里扫描全部命中
        self._search_hits: list[tuple[int, tuple[float, float, float, float]]] = []
        self._search_by_page: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        self._search_current = -1
        self._erase_page = -1
        self._erase_last: Optional[tuple[float, float]] = None
        self._erase_pending: list[tuple[float, float]] = []
        self._erase_flushed_at = 0.0
        self._erase_flush_timer = QTimer(self)
        self._erase_flush_timer.setSingleShot(True)
        self._erase_flush_timer.setInterval(int(ERASE_FLUSH_INTERVAL * 1000))
        self._erase_flush_timer.timeout.connect(self._flush_erase)

        self._space_pressed = False
        self._panning = False
        self._pan_last: Optional[QPoint] = None

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(35)
        self._render_timer.timeout.connect(self._update_render_requests)
        # 缩放的过渡期（已改比例、还没到渲染时机）：此间的滚动是“缩放的副产物”，
        # 不能按“视口缺页”立刻排队渲染，否则每个中间比例都会真渲染一遍，
        # 把线程池塞满过期任务，最终比例反而更晚出图（表现为缩放卡顿）
        self._zoom_settling = False

        # 平滑滚轮：按屏幕刷新节拍把待滚距离落到滚动条上（见 wheelEvent）
        self._wheel_pending: dict[str, float] = {}
        self._wheel_last_tick = 0.0
        self._wheel_anim = QTimer(self)
        # PreciseTimer：默认的粗定时器误差 5%，会让每帧节奏在 16ms 上下浮动
        self._wheel_anim.setTimerType(Qt.TimerType.PreciseTimer)
        self._wheel_anim.setInterval(16)
        self._wheel_anim.timeout.connect(self._advance_wheel_scroll)

        self.verticalScrollBar().valueChanged.connect(lambda _v: self._schedule_render())
        self.horizontalScrollBar().valueChanged.connect(lambda _v: self._schedule_render())
        self._render.page_ready.connect(self._on_page_ready)
        self._render.render_failed.connect(self._on_render_failed)

    # ==================== 属性 ====================

    @property
    def current_page(self) -> int:
        return self._current

    @property
    def zoom(self) -> float:
        return self._zoom

    @property
    def dpi(self) -> float:
        return 96.0 * self._zoom

    @property
    def view_mode(self) -> str:
        return self._mode

    @property
    def tool(self) -> str:
        return self._tool

    def set_annotation_style(self, color: QColor, width: float, font_size: float) -> None:
        self._annot_color = QColor(color)
        self._annot_width = max(0.5, float(width))
        self._annot_font_size = max(6.0, float(font_size))

    def set_tool(self, tool: str) -> None:
        changed_edit_mode = (tool == TOOL_EDIT_TEXT) != (self._tool == TOOL_EDIT_TEXT)
        self._tool = tool
        self._cancel_interaction()
        self._last_mouse_pos = None
        self._hover_span = None
        self._update_cursor()
        if changed_edit_mode:
            # 进入/退出“编辑内容”时立即重绘文字方框
            self.viewport().update()

    def refresh_theme(self) -> None:
        """主题切换后重绘（画布是自绘控件，颜色不跟着 QSS 走）。"""
        self.viewport().update()

    def set_memory_saver(self, enabled: bool) -> None:
        self._memory_saver = bool(enabled)
        if enabled:
            visible = set(self._visible_pages())
            self._cache.retain_where(lambda key: key[0] in visible)
            self._tile_cache.retain_where(lambda key: key[0] in visible)
            self._tile_placeholder.clear()
            self._schedule_render(immediate=True)

    # ==================== 文档 / 布局 ====================

    def set_document(self, doc: Optional[PdfDocument]) -> None:
        self._doc = doc
        self._stop_wheel_scroll()
        self.cancel_requests()
        self._cache.clear()
        self._clear_tiles(repaint=False)
        self._placeholder.clear()
        self._tile_placeholder.clear()
        self._failed.clear()
        self._stale_pages.clear()
        self._erase_patches.clear()
        self._pending_ink.clear()
        self._layout = {}
        self._layout_key = None
        self._current = 0
        self._selected.clear()
        self._spans_cache.clear()
        self._hover_span = None
        self._search_hits = []
        self._search_by_page = {}
        self._search_current = -1
        self._cancel_interaction()
        self._last_mouse_pos = None
        if doc is not None and doc.is_open:
            # 首次打开按“适应页面”显示（整页放进窗口），而不是适应宽度
            self.fit_page(reset_scroll=True)
            self._relayout(schedule=False)
            self._schedule_render(immediate=True)
        else:
            self._relayout()
            self.viewport().update()

    def refresh_layout(self) -> None:
        """页数/顺序/旋转变化后调用。"""
        self.cancel_requests()
        self._layout_key = None
        self._cache.clear()
        self._clear_tiles(repaint=False)
        self._placeholder.clear()
        self._tile_placeholder.clear()
        self._failed.clear()
        self._stale_pages.clear()
        self._erase_patches.clear()
        self._selected.clear()
        self._spans_cache.clear()
        self._hover_span = None
        self._search_hits = []
        self._search_by_page = {}
        self._search_current = -1
        if self._doc is not None and self._doc.is_open:
            self._current = max(0, min(self._current, self._doc.page_count - 1))
        self._relayout()
        self._selection_changed()

    def set_view_mode(self, mode: str) -> None:
        if mode not in (MODE_SINGLE, MODE_CONTINUOUS, MODE_TWO_PAGE) or mode == self._mode:
            return
        self._stop_wheel_scroll()
        old_page = self._current
        # 切视图会丢弃全部位图；先按"切换前画面上那几页"留一份过渡图，
        # 切换瞬间不会变成空白（必须在改模式之前算，否则位置已经全变了）
        self._remember_placeholders()
        self._mode = mode
        self._layout_key = None
        self._cache.clear()
        self._clear_tiles(repaint=False)
        self._failed.clear()
        self._stale_pages.clear()
        self._erase_patches.clear()
        self._relayout(schedule=False)
        # 定位是"切视图的结果"，此间滚动事件不应反过来改写当前页
        if mode == MODE_SINGLE:
            self.goto_page(old_page)
        else:
            # 连续滚动与双页都按行定位，切过去后停在原来那一页
            self._nav_locked = True
            try:
                self._scroll_to_page(old_page)
            finally:
                self._nav_locked = False
        self._schedule_render(immediate=True)

    def goto_page(self, index: int, emit: bool = True) -> None:
        if self._doc is None or not self._doc.is_open:
            return
        # 程序化跳页要立刻到位，不能还在慢慢滑（平滑滚动的余量作废）
        self._stop_wheel_scroll()
        index = max(0, min(int(index), self._doc.page_count - 1))
        changed = index != self._current
        self._current = index
        # 翻页过程中滚动条会移动，此间的 scrollContentsBy 不能再去"推断当前页"，
        # 否则文档末尾（滚动条被夹住、目标页顶部到不了视口顶端）会把当前页改回上一页，
        # 表现为按钮跳页或点了没反应
        self._nav_locked = True
        try:
            if self._mode == MODE_SINGLE:
                self._layout_key = None
                self._relayout(schedule=False)
                self.verticalScrollBar().setValue(0)
                self.horizontalScrollBar().setValue(0)
            else:
                self._ensure_layout()
                self._scroll_to_page(index)
        finally:
            self._nav_locked = False
        self._schedule_render(immediate=True)
        self.viewport().update()
        if emit and changed:
            self.page_changed.emit(index)

    def next_page(self) -> None:
        if self._doc is not None and self._current + 1 < self._doc.page_count:
            self.goto_page(self._current + 1)

    def previous_page(self) -> None:
        if self._current > 0:
            self.goto_page(self._current - 1)

    # ---------------- 布局计算 ----------------

    def _scale(self) -> float:
        return (96.0 / 72.0) * self._zoom

    def _ensure_layout(self) -> None:
        if self._doc is None or not self._doc.is_open:
            self._layout = {}
            self._layout_order = []
            self._layout_tops = []
            self._content_w = self._content_h = 0.0
            self._layout_key = None
            return
        dpr = self.viewport().devicePixelRatioF() or 1.0
        key = (
            self._doc.token,
            self._doc.version,
            round(self._zoom, 4),
            self._mode,
            self._doc.page_count,
            round(dpr, 2),
        )
        if key == self._layout_key:
            return
        self._layout_key = key
        scale = self._scale()
        sizes = [self._doc.page_size_pt(i) for i in range(self._doc.page_count)]
        widths = [w * scale for w, _h in sizes]
        heights = [h * scale for _w, h in sizes]
        content_w = max(widths) + MARGIN * 2 if widths else 0.0

        layout: dict[int, QRectF] = {}
        if self._mode == MODE_SINGLE:
            index = max(0, min(self._current, len(sizes) - 1))
            layout[index] = QRectF(MARGIN, MARGIN, widths[index], heights[index])
            self._content_w = widths[index] + MARGIN * 2
            self._content_h = heights[index] + MARGIN * 2
        elif self._mode == MODE_TWO_PAGE:
            # 每行按本行页宽计算列宽：漫画里常有一张约两倍页宽的跨页大图，
            # 用全文档最宽页统一列宽会让普通两页之间空出整整一个页宽。
            # 跨页大图单独占一行，普通页仍然左右并排。
            row_specs: list[tuple[list[int], float, float]] = []
            max_row_w = 0.0
            for row in _two_page_rows(widths):
                if len(row) == 1:
                    row_w = widths[row[0]]
                else:
                    row_w = max(widths[i] for i in row) * 2 + GAP
                row_h = max(heights[i] for i in row)
                row_specs.append((row, row_w, row_h))
                max_row_w = max(max_row_w, row_w)
            y = MARGIN
            for row, row_w, row_h in row_specs:
                x = MARGIN + (max_row_w - row_w) / 2.0
                if len(row) == 1:
                    index = row[0]
                    layout[index] = QRectF(x, y, widths[index], heights[index])
                else:
                    column_w = max(widths[i] for i in row)
                    for slot, index in enumerate(row):
                        layout[index] = QRectF(
                            x + slot * (column_w + GAP) + (column_w - widths[index]) / 2.0,
                            y,
                            widths[index],
                            heights[index],
                        )
                y += row_h + GAP
            self._content_h = y - GAP + MARGIN
            self._content_w = max_row_w + MARGIN * 2
        else:
            y = MARGIN
            for index in range(len(sizes)):
                x = MARGIN + (content_w - MARGIN * 2 - widths[index]) / 2
                layout[index] = QRectF(x, y, widths[index], heights[index])
                y += heights[index] + GAP
            self._content_h = y - GAP + MARGIN
            self._content_w = content_w
        self._layout = layout
        # 按纵向顺序排好页号与 top：行内两页共享同一 top，二分时一并取到
        self._layout_order = sorted(layout, key=lambda index: (layout[index].top(), index))
        self._layout_tops = [layout[index].top() for index in self._layout_order]

    def _relayout(self, schedule: bool = True) -> None:
        self._ensure_layout()
        viewport_w = max(1, self.viewport().width())
        viewport_h = max(1, self.viewport().height())
        hbar = self.horizontalScrollBar()
        vbar = self.verticalScrollBar()
        hbar.blockSignals(True)
        vbar.blockSignals(True)
        hbar.setRange(0, max(0, int(self._content_w - viewport_w)))
        vbar.setRange(0, max(0, int(self._content_h - viewport_h)))
        hbar.setPageStep(viewport_w)
        vbar.setPageStep(viewport_h)
        hbar.blockSignals(False)
        vbar.blockSignals(False)
        self._sync_scrollbar_visibility()
        # 缩放途中传 schedule=False：由调用方决定何时渲染（去抖），
        # 否则每按一次缩放键都会立刻排队一次渲染
        if schedule:
            self._schedule_render(immediate=True)
        self.viewport().update()

    def _sync_scrollbar_visibility(self) -> None:
        """范围变化后让滚动条重新布局。

        范围是用 setRange 手动同步的，Qt 不会自动重新决定滚动条是否显示：
        窗口最大化 / 全屏后打开 PDF 时，内容是能滚的，但右侧竖滚动条要等
        一次窗口 resize 才出现。重新应用一次策略会触发内部 layoutChildren。
        """
        vbar = self.verticalScrollBar()
        hbar = self.horizontalScrollBar()
        need_v = vbar.maximum() > 0
        need_h = hbar.maximum() > 0
        # 用 isVisibleTo 而不是 isVisible：页面控件自己没显示（后台标签页、
        # 启动早期）时也按「滚动条在本控件内是否可见」判断，否则每条 relayout
        # 都会误判成「需要滚动条但没显示」，在事件循环里不断自我调度。
        if vbar.isVisibleTo(self) == need_v and hbar.isVisibleTo(self) == need_h:
            return
        if self._scroll_sync_pending:
            return
        self._scroll_sync_pending = True
        self.setVerticalScrollBarPolicy(self.verticalScrollBarPolicy())
        self.setHorizontalScrollBarPolicy(self.horizontalScrollBarPolicy())
        # 滚动条出现/消失会改变视口宽度：延迟一帧按新视口重算布局，
        # 否则「适应宽度」会多出一条横向滚动条
        def _finish_sync() -> None:
            self._scroll_sync_pending = False
            self._relayout(schedule=False)

        QTimer.singleShot(0, _finish_sync)

    def _center_offset(self) -> tuple[float, float]:
        vw = self.viewport().width()
        vh = self.viewport().height()
        return max(0.0, (vw - self._content_w) / 2), max(0.0, (vh - self._content_h) / 2)

    def _scroll_offset(self) -> tuple[float, float]:
        return float(self.horizontalScrollBar().value()), float(self.verticalScrollBar().value())

    def _page_screen_rect(self, index: int) -> Optional[QRectF]:
        """页面在视口中的矩形（逻辑坐标）。

        坐标对齐到整数设备像素：绘制时位图与屏幕像素 1:1，不做重采样，
        文字不会因亚像素偏移变模糊；命中测试用的是同一个矩形，二者始终一致。
        """
        device = self._page_device_rect(index)
        if device is None:
            return None
        dpr = self.viewport().devicePixelRatioF() or 1.0
        return QRectF(device.x() / dpr, device.y() / dpr, device.width() / dpr, device.height() / dpr)

    def _visible_pages(self) -> list[int]:
        # 这个方法在滚动时每帧会被调用好几次（重绘、滚动、请求刷新、过渡图）。
        # 先用"布局 + 滚动位置 + 视口尺寸"做记忆化，同一帧内的多次调用只算一遍；
        # 计算本身用二分定位候选页（400 页文档实测 3.2ms → 0.03ms）。
        self._ensure_layout()
        key = (
            self._layout_key,
            self.horizontalScrollBar().value(),
            self.verticalScrollBar().value(),
            self.viewport().width(),
            self.viewport().height(),
        )
        cached = self._visible_cache
        if cached is not None and cached[0] == key:
            return list(cached[1])
        viewport = QRectF(self.viewport().rect())
        # 页面在纵向是单调排布的：二分找出 top 落在视口范围内的候选区间，
        # 只对这几页（再多看一个跨界页）求矩形，不再遍历整篇文档。
        # 布局坐标是“内容坐标”，要先把视口换算过去：screen = content + off - scroll。
        _off_x, off_y = self._center_offset()
        _sx, sy = self._scroll_offset()
        content_top = sy - off_y
        content_bottom = content_top + viewport.height()
        tops = self._layout_tops
        order = self._layout_order
        # 最后一个 top <= 视口顶端的那一页才可能跨进视口
        first = max(0, bisect.bisect_right(tops, content_top) - 1)
        # 双页视图里同一行两页共享 top：退到这一行的第一页
        while first > 0 and tops[first - 1] == tops[first]:
            first -= 1
        last = bisect.bisect_right(tops, content_bottom) + 1
        result = []
        for pos in range(first, min(last, len(order))):
            index = order[pos]
            rect = self._page_screen_rect(index)
            if rect is not None and rect.intersects(viewport):
                result.append(index)
        result.sort()
        self._visible_cache = (key, result)
        return list(result)

    def _scroll_to_page(self, index: int) -> None:
        self._ensure_layout()
        rect = self._layout.get(index)
        if rect is None:
            return
        _off_x, off_y = self._center_offset()
        target = int(rect.top() + off_y - 8)
        self.verticalScrollBar().setValue(max(0, target))

    # ==================== 缩放 ====================

    def _set_zoom(self, zoom: float, anchor: Optional[QPointF] = None) -> None:
        zoom = max(MIN_ZOOM, min(MAX_ZOOM, float(zoom)))
        if abs(zoom - self._zoom) < 1e-6:
            return
        if anchor is None:
            anchor = QPointF(self.viewport().width() / 2, self.viewport().height() / 2)
        # 缩放会改变内容尺寸，还在滑的滚轮余量已经不对了，直接作废
        self._stop_wheel_scroll()
        content_before = self._viewport_to_content(anchor)
        # 留过渡图必须在改缩放之前：_remember_placeholders 用的是当前布局与
        # 滚动位置，此时它们还对应用户真正看到的那一屏；改完再算，页面位置
        # 已经全变了，留下的图很可能不是屏幕上那几页的
        self.cancel_requests()
        self._remember_placeholders()
        self._zoom = zoom
        self._zoom_settling = True
        self._layout_key = None
        self._cache.clear()
        # 缩放后马上 _relayout() 会整屏重绘，这里丢掉旧块即可，不必再逐块刷新
        self._clear_tiles(repaint=False)
        self._failed.clear()
        self._stale_pages.clear()
        self._erase_patches.clear()
        self._relayout(schedule=False)
        self._scroll_content_to_viewport(content_before, anchor)
        self.zoom_changed.emit(zoom)
        # 连续缩放时只重绘过渡图，等停手后再按最终比例渲染一次
        self._schedule_render(delay=ZOOM_RENDER_DELAY_MS)

    def _viewport_to_content(self, point: QPointF) -> QPointF:
        off_x, off_y = self._center_offset()
        sx, sy = self._scroll_offset()
        return QPointF(point.x() - off_x + sx, point.y() - off_y + sy)

    def _scroll_content_to_viewport(self, content_point: QPointF, viewport_point: QPointF) -> None:
        off_x, off_y = self._center_offset()
        hbar = self.horizontalScrollBar()
        vbar = self.verticalScrollBar()
        hbar.setValue(max(0, int(content_point.x() - viewport_point.x() + off_x)))
        vbar.setValue(max(0, int(content_point.y() - viewport_point.y() + off_y)))

    def set_zoom(self, zoom: float) -> None:
        self._set_zoom(zoom)

    def zoom_in(self) -> None:
        self._set_zoom(self._zoom * 1.2)

    def zoom_out(self) -> None:
        self._set_zoom(self._zoom / 1.2)

    def actual_size(self) -> None:
        self._set_zoom(1.0)

    def fit_width(self, reset_scroll: bool = False) -> None:
        if self._doc is None or not self._doc.is_open:
            return
        width_pt = self._doc.page_size_pt(self._current)[0]
        available = max(80, self.viewport().width() - MARGIN * 2 - 8)
        if self._mode == MODE_TWO_PAGE:
            # 双页视图：只按当前这一行（两页或跨页大图）适配宽度，
            # 不能拿全文档最宽页当基准，否则普通页会被缩得很小
            widths_pt = [
                self._doc.page_size_pt(i)[0] for i in range(self._doc.page_count)
            ]
            row = next(
                (item for item in _two_page_rows(widths_pt) if self._current in item),
                [self._current],
            )
            width_pt = max(widths_pt[i] for i in row)
            if len(row) == 2:
                available = max(80, (available - GAP) / 2)
        zoom = available / (width_pt * (96.0 / 72.0))
        zoom = max(MIN_ZOOM, min(MAX_ZOOM, zoom))
        self.cancel_requests()
        self._remember_placeholders()
        self._zoom = zoom
        self._zoom_settling = True
        self._layout_key = None
        self._cache.clear()
        # 缩放后马上 _relayout() 会整屏重绘，这里丢掉旧块即可，不必再逐块刷新
        self._clear_tiles(repaint=False)
        self._stale_pages.clear()
        self._erase_patches.clear()
        self._relayout(schedule=False)
        if reset_scroll:
            self.verticalScrollBar().setValue(0)
            self.horizontalScrollBar().setValue(0)
        self.zoom_changed.emit(self._zoom)
        self._schedule_render(delay=ZOOM_RENDER_DELAY_MS)

    def fit_page(self, reset_scroll: bool = False) -> None:
        if self._doc is None or not self._doc.is_open:
            return
        width_pt, height_pt = self._doc.page_size_pt(self._current)
        available_w = max(80, self.viewport().width() - MARGIN * 2 - 8)
        available_h = max(80, self.viewport().height() - MARGIN * 2 - 8)
        if self._mode == MODE_TWO_PAGE:
            # 双页：当前行两页一起放进窗口；跨页大图单独按整页适配
            widths_pt = [
                self._doc.page_size_pt(i)[0] for i in range(self._doc.page_count)
            ]
            row = next(
                (item for item in _two_page_rows(widths_pt) if self._current in item),
                [self._current],
            )
            width_pt = max(widths_pt[i] for i in row)
            height_pt = max(self._doc.page_size_pt(i)[1] for i in row)
            if len(row) == 2:
                available_w = max(80, (available_w - GAP) / 2)
        zoom = min(
            available_w / (width_pt * (96.0 / 72.0)),
            available_h / (height_pt * (96.0 / 72.0)),
        )
        self._set_zoom(zoom)
        if reset_scroll:
            self.verticalScrollBar().setValue(0)
            self.horizontalScrollBar().setValue(0)

    # ==================== 渲染 ====================

    def _page_pixel_size(self, index: int) -> tuple[int, int]:
        """页面位图应有的像素尺寸 —— 与屏幕上的页面矩形（设备像素）严格一致。

        位图尺寸一旦和屏幕矩形差零点几个像素，绘制时就要重采样，整页文字会
        被均匀地"糊"一层；所以这里一律按设备像素算整数尺寸。
        """
        if self._doc is None or not self._doc.is_open:
            return (0, 0)
        width_pt, height_pt = self._doc.page_size_pt(index)
        factor = self._scale() * (self.viewport().devicePixelRatioF() or 1.0)
        return max(1, int(round(width_pt * factor))), max(1, int(round(height_pt * factor)))

    def _page_device_rect(self, index: int) -> Optional[QRect]:
        """页面在屏幕上的整数设备像素矩形。"""
        rect = self._layout.get(index)
        if rect is None:
            return None
        width, height = self._page_pixel_size(index)
        if width <= 0 or height <= 0:
            return None
        off_x, off_y = self._center_offset()
        sx, sy = self._scroll_offset()
        dpr = self.viewport().devicePixelRatioF() or 1.0
        left = int(round((rect.x() + off_x - sx) * dpr))
        top = int(round((rect.y() + off_y - sy) * dpr))
        return QRect(left, top, width, height)

    def _cache_key(self, page: int) -> tuple[int, int, int, int]:
        width, height = self._page_pixel_size(page)
        version = self._doc.version if self._doc is not None else -1
        return (page, width, height, version)

    def _on_cache_evict(self, key, _image) -> None:
        # 只有被淘汰的位图还盖在屏幕上时才需要重画；预取页、滚出去的页不用管
        self._update_page_region(key[0])

    # ---------------- 高倍缩放：分块渲染 ----------------

    def _use_tiles(self, page: int) -> bool:
        """这一页是否该按视口分块渲染（整页像素太大时）。"""
        width, height = self._page_pixel_size(page)
        return width * height > TILE_AREA_LIMIT

    def _tile_key(self, page: int, tx: int, ty: int) -> tuple[int, int, int, int, int, int]:
        width, height = self._page_pixel_size(page)
        version = self._doc.version if self._doc is not None else -1
        return (page, width, height, version, tx, ty)

    def _tile_rect_px(self, page: int, tx: int, ty: int) -> tuple[int, int, int, int]:
        width, height = self._page_pixel_size(page)
        x0, y0 = tx * TILE_PX, ty * TILE_PX
        return (x0, y0, min(x0 + TILE_PX, width), min(y0 + TILE_PX, height))

    def _visible_tiles(self, page: int, margin: int = TILE_PX) -> list[tuple[int, int, int, int, int, int]]:
        """当前视口需要显示的块（默认四周各留一块的余量），离视口中心近的排在前面。"""
        width, height = self._page_pixel_size(page)
        device = self._page_device_rect(page)
        if device is None or width <= 0 or height <= 0:
            return []
        dpr = self.viewport().devicePixelRatioF() or 1.0
        view = QRect(0, 0, int(self.viewport().width() * dpr), int(self.viewport().height() * dpr))
        inter = device.intersected(view)
        if inter.isNull():
            return []
        local_x0 = max(0, inter.left() - device.left() - margin)
        local_y0 = max(0, inter.top() - device.top() - margin)
        local_x1 = min(width, inter.right() - device.left() + margin)
        local_y1 = min(height, inter.bottom() - device.top() + margin)
        tx0, tx1 = local_x0 // TILE_PX, max(0, (local_x1 - 1) // TILE_PX)
        ty0, ty1 = local_y0 // TILE_PX, max(0, (local_y1 - 1) // TILE_PX)
        center_x = (inter.left() + inter.right()) / 2.0 - device.left()
        center_y = (inter.top() + inter.bottom()) / 2.0 - device.top()
        keys: list[tuple[float, tuple[int, int, int, int, int, int]]] = []
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                cx = tx * TILE_PX + TILE_PX / 2.0
                cy = ty * TILE_PX + TILE_PX / 2.0
                keys.append(((cx - center_x) ** 2 + (cy - center_y) ** 2, self._tile_key(page, tx, ty)))
        keys.sort(key=lambda item: item[0])
        return [key for _distance, key in keys]

    def _clear_tiles(self, repaint: bool = True) -> None:
        """丢弃全部块（缩放/换文档/切视图时）。"""
        for request in self._tile_pending.values():
            self._render.cancel(request)
        self._tile_pending.clear()
        self._tiles_clearing = not repaint
        try:
            self._tile_cache.clear()
        finally:
            self._tiles_clearing = False
        self._tiles_by_page.clear()

    def _put_tile(self, key, image: QImage) -> None:
        self._tile_cache.put(key, image)
        self._tiles_by_page.setdefault(key[0], set()).add(key)

    def _drop_page_tiles(self, page: int) -> None:
        """丢掉某一页的全部块（该页内容已变）。"""
        for key in list(self._tiles_by_page.pop(page, ())):
            self._tile_cache.pop(key)

    def _pop_tile_request(self, request) -> Optional[tuple]:
        """按请求对象找出它在 _tile_pending 里的块键（键本身可能已随版本变化）。"""
        for key, pending in list(self._tile_pending.items()):
            if pending is request:
                self._tile_pending.pop(key, None)
                return key
        return None

    def _on_tile_evict(self, key, _image) -> None:
        page = key[0]
        keys = self._tiles_by_page.get(page)
        if keys is not None:
            keys.discard(key)
            if not keys:
                self._tiles_by_page.pop(page, None)
        if self._tiles_clearing:
            return
        _page, _w, _h, _version, tx, ty = key
        rect = self._page_screen_rect(_page)
        if rect is None or not rect.intersects(QRectF(self.viewport().rect())):
            return
        self._update_tile_region(_page, tx, ty)

    def _update_tile_region(self, page: int, tx: int, ty: int) -> None:
        device = self._page_device_rect(page)
        if device is None:
            return
        x0, y0, x1, y1 = self._tile_rect_px(page, tx, ty)
        dpr = self.viewport().devicePixelRatioF() or 1.0
        rect = QRectF(
            (device.x() + x0) / dpr,
            (device.y() + y0) / dpr,
            (x1 - x0) / dpr,
            (y1 - y0) / dpr,
        )
        if rect.intersects(QRectF(self.viewport().rect())):
            self.viewport().update(rect.adjusted(-2, -2, 2, 2).toAlignedRect())

    def _remember_placeholders(self) -> None:
        """缩放前把当前显示的位图留作过渡图。

        缩放会作废旧分辨率的全部位图，若直接落到“渲染中…”状态，用户会看到
        整屏空白并且体感很慢。保留一份旧图，新位图到达前先拉伸显示，观感上
        就是平滑过渡；新位图一到就自动被替换掉。

        高倍缩放用的是块位图，这里把块换算成“页面内的归一化矩形”保存：
        之后无论缩放到哪个比例，都能按新布局拉伸到正确位置。
        """
        visible = set(self._visible_pages())
        if not visible:
            self._placeholder.clear()
            self._tile_placeholder.clear()
            return
        total = self._doc.page_count if self._doc is not None else 0
        # 除了可视页，上下各留一页：缩放时可视范围会变，这些页会在视口边缘
        # 露出来，有旧图顶着就不会显示“渲染中…”
        wanted = set(visible)
        for page in (min(visible) - 1, max(visible) + 1):
            if 0 <= page < total:
                wanted.add(page)
        # 按缓存里的实际键取值：缓存里存的是上一层缩放比例下的位图，
        # 键里的尺寸和现在的目标尺寸并不相同，直接用 _cache_key() 是取不到的
        for key in list(self._cache.keys()):
            page = key[0]
            if page not in wanted:
                continue
            image = self._cache.get(key)
            if image is not None and not image.isNull():
                self._placeholder[page] = image
        # 已经用不上的过渡图先丢
        for page in [p for p in self._placeholder if p not in wanted]:
            self._placeholder.pop(page, None)
        # 超过上限时（双页视图高缩放下一个屏幕就能装下七八页）先丢非可视页，
        # 再丢离当前页最远的；绝不能按插入顺序乱丢，否则会把正好在看的那几页
        # 弹掉，缩放瞬间它们会退回“渲染中…”
        while len(self._placeholder) > PLACEHOLDER_PAGES:
            self._placeholder.pop(
                max(
                    self._placeholder,
                    key=lambda page: (page in visible, abs(page - self._current), page),
                )
            )

        # 分块过渡图：只留屏幕上看得见的块，控制内存（每块约 0.75MB）
        budget = TILE_PLACEHOLDER_LIMIT
        for page in sorted(visible):
            if budget <= 0:
                break
            keys = [key for key in self._visible_tiles(page) if key in self._tile_cache]
            if not keys:
                # 这一页还没有新块（上几层缩放留下的过渡块仍然有效，不动它）
                continue
            entries: list[tuple[tuple[float, float, float, float], QImage]] = []
            for key in keys[:budget]:
                image = self._tile_cache.get(key)
                if image is None or image.isNull():
                    continue
                width, height = key[1], key[2]
                x0, y0 = key[4] * TILE_PX, key[5] * TILE_PX
                x1, y1 = min(x0 + TILE_PX, width), min(y0 + TILE_PX, height)
                entries.append(((x0 / width, y0 / height, x1 / width, y1 / height), image))
            if entries:
                self._tile_placeholder[page] = entries
                budget -= len(entries)
        for page in [p for p in self._tile_placeholder if p not in visible]:
            self._tile_placeholder.pop(page, None)

    def _drop_placeholder(self, page: int) -> None:
        self._placeholder.pop(page, None)

    def _schedule_render(self, immediate: bool = False, delay: int = 0) -> None:
        if immediate:
            self._render_timer.stop()
            self._update_render_requests()
            return
        if delay:
            # 连续缩放：每次调用都重新计时，停手后才真正排队渲染
            self._render_timer.setInterval(int(delay))
            self._render_timer.start()
            return
        if not self._render_timer.isActive():
            self._render_timer.setInterval(RENDER_DEBOUNCE_MS)
            self._render_timer.start()

    def _update_render_requests(self) -> None:
        # 走到这里说明缩放已经停手（去抖到点），从此再缺页就可以即时排队
        self._zoom_settling = False
        if self._doc is None or not self._doc.is_open:
            return
        self._ensure_layout()
        total = self._doc.page_count
        visible = set(self._visible_pages())
        needed = set(visible)
        # 页面已经远高于视口（高倍缩放）时不要预取邻页：邻页要过几十屏才滚得到，
        # 却要按当前缩放渲染整页（8 倍下一张 160MB+/130ms），既占内存又拖慢
        # 当前页出图。滚到它时再立刻渲染（scrollContentsBy 会对缺失页即时排队）。
        page_h = max((self._layout[i].height() for i in visible), default=0.0)
        prefetch = page_h <= self.viewport().height() * 2.5
        if visible and prefetch and self._mode != MODE_SINGLE:
            # 视口上下各多渲染一两页：翻页或继续滚动时通常已有现成位图，
            # 不会点一下按钮就先看到“渲染中…”。双页视图一次要换两页，多备一页。
            span = 2 if self._mode == MODE_TWO_PAGE else 1
            for delta in range(1, span + 1):
                needed.add(min(visible) - delta)
                needed.add(max(visible) + delta)
        if not visible or (self._mode == MODE_SINGLE and prefetch):
            # 单页视图多备两页，翻页时已有现成位图；高缩放下不预取
            for delta in (-2, -1, 0, 1, 2):
                needed.add(self._current + delta)
        needed = {page for page in needed if 0 <= page < total}

        for page, request in list(self._pending.items()):
            if page not in needed:
                self._render.cancel(request)
                self._pending.pop(page, None)

        # 高倍页只排“视口附近的块”：整页位图在 8 倍下要 200ms+、几十到几百 MB，
        # 排它等于把画面卡住。滚出视口的块请求立刻取消，别让渲染进程做无用功。
        tile_needed: set[tuple] = set()
        tile_order: list[tuple] = []
        for page in sorted(visible):
            if self._use_tiles(page):
                keys = self._visible_tiles(page)
                tile_needed.update(keys)
                tile_order.extend(keys)
        for key, request in list(self._tile_pending.items()):
            if key not in tile_needed:
                self._render.cancel(request)
                self._tile_pending.pop(key, None)

        if self._memory_saver:
            self._cache.retain_where(lambda key: key[0] in visible)
            self._tile_cache.retain_where(lambda key: key[0] in visible)

        # 先提交可视页、再提交上下预渲染的邻居页：渲染进程数是有限的
        # （重文档上一个整页光栅化要上百毫秒），正在看的那几页必须排在前面
        # 拿到进程，否则它们会堵在预渲染任务后面，表现为翻页/滚动后迟迟不出图。
        # 数据源整轮只取一次：同一批次里所有页用的是同一份内容快照。
        try:
            source = self._doc.render_source()
        except Exception as exc:
            self.status_message.emit(f"渲染数据准备失败：{exc}")
            return
        dpi = 96.0 * self._zoom * (self.viewport().devicePixelRatioF() or 1.0)
        for page in sorted(visible) + [page for page in sorted(needed) if page not in visible]:
            if self._use_tiles(page):
                continue  # 高倍页由下面的块调度负责
            key = self._cache_key(page)
            if key[1] <= 0 or key[2] <= 0:
                continue
            # 该页已标记过期：即使缓存里还有过渡用的旧位图，也要重新渲染
            stale = page in self._stale_pages
            if (key in self._cache and not stale) or page in self._pending or key in self._failed:
                continue
            request = self._render.submit(
                KIND_PAGE,
                page,
                source,
                dpi=dpi,
                target_px=(key[1], key[2]),
                document_token=self._doc.token,
                document_version=self._doc.version,
            )
            self._pending[page] = request

        # 提交块请求：按“离视口中心由近到远”排，先到的是用户盯着看的那一块；
        # 在途数量封顶，否则快速平移时队列里堆满马上就会过期的块，最终比例反而更慢
        budget = TILE_MAX_INFLIGHT - len(self._tile_pending)
        for key in tile_order:
            if budget <= 0:
                break
            if key in self._tile_cache or key in self._tile_pending or key in self._failed:
                continue
            page, _w, _h, _version, tx, ty = key
            if page in self._pending:
                continue
            request = self._render.submit(
                KIND_PAGE,
                page,
                source,
                dpi=dpi,
                target_px=(key[1], key[2]),
                region=self._tile_rect_px(page, tx, ty),
                document_token=self._doc.token,
                document_version=self._doc.version,
            )
            self._tile_pending[key] = request
            budget -= 1

        if self._placeholder:
            # 过渡图只对"下一批要显示的页"有意义：缩放后滚走的页不会再被请求，
            # 留着白占全分辨率位图（高缩放下每张几十 MB），下一批渲染时清掉
            for page in [p for p in self._placeholder if p not in needed]:
                self._placeholder.pop(page, None)
        for page in [p for p in self._tile_placeholder if p not in visible]:
            self._tile_placeholder.pop(page, None)

    def _on_page_ready(self, result: RenderResult) -> None:
        request = result.request
        doc = self._doc
        if doc is None or not doc.is_open:
            return
        if request.document_token != doc.token or request.document_version != doc.version:
            # 文档已切换或已修改：丢弃过期结果，并按新版本重新排队
            if request.region:
                key = self._pop_tile_request(request)
                if key is not None:
                    self._failed.add(key)
            else:
                self._pending.pop(request.page, None)
                self._stale_pages.add(request.page)
            if not self._zoom_settling:
                self._schedule_render()
            return
        if request.region:
            self._on_tile_ready(request, result)
            return
        page = request.page
        target_px = getattr(request, "target_px", (0, 0))
        self._pending.pop(page, None)
        if not (0 <= page < doc.page_count):
            return
        key = self._cache_key(page)
        if target_px[0] > 0 and (target_px[0] != key[1] or target_px[1] != key[2]):
            # 缩放/视图已变化，位图尺寸对不上屏幕矩形，作废后按新尺寸重排。
            # 缩放过渡期内不单独排期：_set_zoom 已经挂了“停手后渲染”的定时器，
            # 这里再挂一个只会提前抢跑、把过期比例的渲染塞进线程池
            self._stale_pages.add(page)
            if not self._zoom_settling:
                self._schedule_render()
            return
        if result.image is None or result.image.isNull():
            return
        image: QImage = result.image
        # 位图尺寸与屏幕矩形一致，绘制时按设备像素 1:1 直贴，不需要 devicePixelRatio
        self._cache.put(key, image)
        self._stale_pages.discard(page)
        # 新位图已经包含刚提交的手绘笔迹，临时叠画可以撤掉
        if self._pending_ink:
            self._pending_ink = [item for item in self._pending_ink if item[0] != page]
        # 新分辨率的位图已到位，过渡图可以释放了
        self._drop_placeholder(page)
        self._tile_placeholder.pop(page, None)
        # 整页新位图已经包含擦除结果，旧补丁可以丢弃
        self._erase_patches.pop(page, None)
        # 只刷新这一页：预取回来的邻页通常在视口外，整屏 update() 会让
        # 正在滚动的画面白贴一遍所有可见位图
        self._update_page_region(page)

    def _on_tile_ready(self, request, result: RenderResult) -> None:
        """一块渲染完成：写进块缓存，只刷新这一块。"""
        key = self._pop_tile_request(request)
        if key is None:
            return  # 已在缩放/切页时取消，结果作废
        doc = self._doc
        page = request.page
        if doc is None or not doc.is_open or not (0 <= page < doc.page_count):
            return
        target_px = getattr(request, "target_px", (0, 0))
        if target_px[0] != key[1] or target_px[1] != key[2]:
            return
        _page, _w, _h, _version, tx, ty = key
        if key[3] != doc.version or self._tile_rect_px(page, tx, ty) != tuple(request.region):
            # 缩放/版本已变化，这块像素位置已经对不上，丢弃
            if not self._zoom_settling:
                self._schedule_render()
            return
        image = result.image
        if image is None or image.isNull():
            return
        self._put_tile(key, image)
        self._failed.discard(key)
        # 视口范围内的块都到齐后，过渡块可以丢掉（省内存、少一层拉伸绘制）
        if all(item in self._tile_cache for item in self._visible_tiles(page)):
            self._tile_placeholder.pop(page, None)
            # 新块已经覆盖整个视口，拖动擦除期间的旧补丁可以丢弃了
            self._erase_patches.pop(page, None)
        self._update_tile_region(page, tx, ty)

    def _on_render_failed(self, request, message: str) -> None:
        if getattr(request, "kind", "") != KIND_PAGE:
            return
        page = getattr(request, "page", -1)
        if getattr(request, "region", ()):
            key = self._pop_tile_request(request)
            if key is not None:
                self._failed.add(key)
            self.status_message.emit(f"第 {page + 1} 页局部渲染失败：{message}")
            self.viewport().update()
            return
        self._pending.pop(page, None)
        if 0 <= page < (self._doc.page_count if self._doc is not None else 0):
            self._failed.add(self._cache_key(page))
        self.status_message.emit(f"第 {page + 1} 页渲染失败：{message}")
        self.viewport().update()

    def cancel_requests(self) -> None:
        for request in self._pending.values():
            self._render.cancel(request)
        self._pending.clear()
        for request in self._tile_pending.values():
            self._render.cancel(request)
        self._tile_pending.clear()
        self._render_timer.stop()

    def invalidate_page(self, page: int) -> None:
        version = self._doc.version if self._doc is not None else -1
        # 单页内容/批注变化不影响其它页：把已有位图整体改挂到新版本继续显示，
        # 只把该页标记为过期并强制重渲染。这样刷新时页面不会先变空白，
        # 也不会因为版本号变化把可视区其它页全部重新渲染。
        for key in self._cache.keys():
            k_page, k_w, k_h, k_version = key
            if k_version == version:
                continue
            image = self._cache.pop(key)
            if image is not None and not image.isNull():
                self._cache.put((k_page, k_w, k_h, version), image)
        for key in list(self._tile_cache.keys()):
            k_page, k_w, k_h, k_version, tx, ty = key
            if k_version == version or k_page == page:
                continue
            image = self._tile_cache.pop(key)
            if image is not None and not image.isNull():
                self._put_tile((k_page, k_w, k_h, version, tx, ty), image)
        # 这一页的块与大图都作废，等新内容渲染回来
        self._drop_page_tiles(page)
        for key, request in list(self._tile_pending.items()):
            if key[0] == page:
                self._render.cancel(request)
                self._tile_pending.pop(key, None)
        self._stale_pages.add(page)
        self._failed = {key for key in self._failed if key[0] != page}
        self._drop_spans(page)
        # 内容已变，过渡图上的还是旧画面，丢掉以免误导
        self._drop_placeholder(page)
        self._tile_placeholder.pop(page, None)
        if self._hover_span is not None and self._hover_span[0] == page:
            self._hover_span = None
        request = self._pending.pop(page, None)
        if request is not None:
            self._render.cancel(request)
        self._schedule_render(immediate=True)
        self.viewport().update()

    def invalidate_all(self) -> None:
        self._cache.clear()
        self._clear_tiles(repaint=False)
        self._tile_placeholder.clear()
        self._failed.clear()
        self._stale_pages.clear()
        self._erase_patches.clear()
        self._pending_ink.clear()
        self._spans_cache.clear()
        self._hover_span = None
        self._search_hits = []
        self._search_by_page = {}
        self._search_current = -1
        self._schedule_render(immediate=True)
        self.viewport().update()

    # ==================== 绘制 ====================

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self.viewport())
        # 默认关掉抗锯齿与平滑重采样：整帧里最费时的两块（页面投影、整页位图）
        # 都是轴对齐的大矩形，开着抗锯齿会让软件光栅化多花一倍时间（实测
        # 整帧 2.0ms → 1.2ms），滚动时每一帧都要付这笔钱。
        # 真正需要抗锯齿的小面积叠加层（文字方框、批注、选中框）由各自的
        # 绘制函数自己打开；只有过渡图是缩放贴图，那一处单独开平滑。
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        background = QLinearGradient(0, 0, 0, self.viewport().height())
        theme = current_theme()
        background.setColorAt(0.0, QColor(theme.canvas_top))
        background.setColorAt(1.0, QColor(theme.canvas_bottom))
        painter.fillRect(self.viewport().rect(), background)

        if self._doc is None or not self._doc.is_open:
            self._paint_empty_state(painter)
            painter.end()
            return

        self._ensure_layout()
        dpr = self.viewport().devicePixelRatioF() or 1.0
        for index in self._visible_pages():
            rect = self._page_screen_rect(index)
            if rect is None:
                continue
            # 纸张投影：三层由浅到深的同心矩形叠出柔和的立体感。
            # 全部是轴对齐矩形，不需要抗锯齿（圆角投影在关了 AA 的整帧里
            # 会有锯齿，开了 AA 又太贵），滚动时成本几乎为零。
            painter.setPen(Qt.PenStyle.NoPen)
            base_alpha = theme.page_shadow_alpha
            for spread, drop, factor in ((4, 5, 0.30), (2, 3, 0.55), (1, 1, 0.85)):
                layer = theme.shadow_color()
                layer.setAlpha(max(4, int(base_alpha * factor)))
                painter.setBrush(layer)
                painter.drawRect(rect.adjusted(-spread, -spread + drop, spread, spread + drop))
            painter.setBrush(QColor(theme.surface))
            painter.setPen(QPen(QColor(theme.page_border), 1))
            painter.drawRect(rect)

            image = self._cache.get(self._cache_key(index))
            drew = False
            if image is not None and not image.isNull():
                # 位图尺寸与 rect 的设备像素尺寸一致：关掉平滑，直接整块拷贝，
                # 避免任何重采样把文字边缘糊掉
                painter.drawImage(rect, image, QRectF(image.rect()))
                drew = True
            else:
                placeholder = self._placeholder.get(index)
                if placeholder is not None and not placeholder.isNull():
                    # 新分辨率的位图还没到：先把旧图拉伸顶上（这里要平滑），
                    # 缩放时不会闪空白
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    painter.drawImage(rect, placeholder, QRectF(placeholder.rect()))
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
                    drew = True
                if self._use_tiles(index):
                    # 高倍页：先贴上一倍率的过渡块，再贴已经到位的新块；
                    # 块之间没有重叠，新块盖住的地方过渡块自然被替换
                    drew = self._paint_tiles(painter, index, rect) or drew
            if drew:
                # 橡皮擦拖动产生的局部补丁：即时显示刚擦掉的部分。
                # 补丁位图带 DPR、与屏幕设备像素 1:1，左上角吸附到设备像素网格，
                # 避免亚像素缩放把补丁里的文字“扭一下再恢复”。
                for patch_rect, patch_image in self._erase_patches.get(index, ()):
                    patch_screen = self._pdf_rect_to_screen(index, patch_rect)
                    if patch_screen is not None and patch_screen.intersects(rect):
                        target = QPointF(
                            round(patch_screen.x() * dpr) / dpr,
                            round(patch_screen.y() * dpr) / dpr,
                        )
                        painter.drawImage(target, patch_image)
            elif not self._use_tiles(index):
                painter.setPen(QColor(theme.text_disabled))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "渲染中…")

            if self._mode == MODE_SINGLE and index == self._current:
                painter.setPen(QPen(QColor(theme.accent_border), 1))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect.adjusted(-1, -1, 1, 1))

        self._paint_search_hits(painter)
        self._paint_edit_spans(painter)
        self._paint_annotations_overlay(painter)
        painter.end()

    # ==================== 全文搜索高亮 ====================

    def set_search_hits(self, hits, current_index: int = -1) -> None:
        """设置搜索结果高亮；hits 为 [(页码, 页面坐标矩形)]。"""
        self._search_hits = [
            (int(page), tuple(float(v) for v in rect[:4])) for page, rect in hits
        ]
        self._search_by_page = {}
        for index, (page, rect) in enumerate(self._search_hits):
            self._search_by_page.setdefault(page, []).append((index, rect))
        self._search_current = int(current_index)
        self.viewport().update()

    def show_search_hit(self, page: int, rect_pt, current_index: int = -1) -> None:
        """跳到某条搜索结果，并把该处滚动到视口中央。"""
        if self._doc is None or not self._doc.is_open:
            return
        self._stop_wheel_scroll()
        page = max(0, min(int(page), self._doc.page_count - 1))
        changed = page != self._current
        self._current = page
        if current_index >= 0:
            self._search_current = int(current_index)
        self._nav_locked = True
        try:
            self._layout_key = None if self._mode == MODE_SINGLE else self._layout_key
            self._ensure_layout()
            self._relayout(schedule=False)
            layout = self._layout.get(page)
            if layout is not None:
                try:
                    doc_page = self._doc.load_page(page)
                    rotated = fitz.Rect(rect_pt) * doc_page.rotation_matrix
                    scale = self._scale()
                    cx = layout.x() + (rotated.x0 + rotated.x1) / 2.0 * scale
                    cy = layout.y() + (rotated.y0 + rotated.y1) / 2.0 * scale
                    off_x, off_y = self._center_offset()
                    hbar = self.horizontalScrollBar()
                    vbar = self.verticalScrollBar()
                    hbar.setValue(
                        int(max(0, min(hbar.maximum(), cx + off_x - self.viewport().width() / 2.0)))
                    )
                    vbar.setValue(
                        int(max(0, min(vbar.maximum(), cy + off_y - self.viewport().height() / 2.0)))
                    )
                except Exception:
                    pass
        finally:
            self._nav_locked = False
        self._schedule_render(immediate=True)
        self.viewport().update()
        if changed:
            self.page_changed.emit(page)

    def _paint_search_hits(self, painter: QPainter) -> None:
        if not self._search_by_page or self._doc is None:
            return
        current_hit = None
        normal_pen = QPen(QColor(220, 190, 0), 1.2)
        normal_brush = QColor(255, 235, 59, 90)
        for page in self._visible_pages():
            entries = self._search_by_page.get(page)
            if not entries:
                continue
            screen_rect = self._page_screen_rect(page)
            if screen_rect is None:
                continue
            try:
                doc_page = self._doc.load_page(page)
            except Exception:
                continue
            scale = screen_rect.width() / max(1.0, doc_page.rect.width)
            matrix = doc_page.rotation_matrix
            for index, rect_pt in entries:
                rotated = fitz.Rect(rect_pt) * matrix
                rect = QRectF(
                    screen_rect.x() + rotated.x0 * scale,
                    screen_rect.y() + rotated.y0 * scale,
                    max(1.0, (rotated.x1 - rotated.x0) * scale),
                    max(1.0, (rotated.y1 - rotated.y0) * scale),
                ).adjusted(-1.0, -1.0, 1.0, 1.0)
                if index == self._search_current:
                    # 当前命中最后画，避免被同一位置附近的其他命中盖住
                    current_hit = rect
                    continue
                painter.setPen(normal_pen)
                painter.setBrush(normal_brush)
                painter.drawRect(rect)
        if current_hit is not None:
            painter.setPen(QPen(QColor(230, 110, 0), 1.2))
            painter.setBrush(QColor(255, 150, 30, 110))
            painter.drawRect(current_hit)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_tiles(self, painter: QPainter, index: int, rect: QRectF) -> bool:
        """按块绘制高倍页；返回是否画出了内容。"""
        view = QRectF(self.viewport().rect())
        drew = False
        places = self._tile_placeholder.get(index)
        if places:
            # 过渡块来自上一倍率，尺寸与新布局不同，只能平滑拉伸；
            # 只画落在视口里的块，避免整页几十块都走一遍重采样
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            for (nx0, ny0, nx1, ny1), image in places:
                if image.isNull():
                    continue
                target = QRectF(
                    rect.x() + nx0 * rect.width(),
                    rect.y() + ny0 * rect.height(),
                    (nx1 - nx0) * rect.width(),
                    (ny1 - ny0) * rect.height(),
                )
                if target.intersects(view):
                    painter.drawImage(target, image, QRectF(image.rect()))
                    drew = True
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        device = self._page_device_rect(index)
        if device is None:
            return drew
        dpr = self.viewport().devicePixelRatioF() or 1.0
        for key in self._tiles_by_page.get(index, ()):
            image = self._tile_cache.get(key)
            if image is None or image.isNull():
                continue
            width, height = key[1], key[2]
            x0, y0 = key[4] * TILE_PX, key[5] * TILE_PX
            x1, y1 = min(x0 + TILE_PX, width), min(y0 + TILE_PX, height)
            target = QRectF(
                (device.x() + x0) / dpr,
                (device.y() + y0) / dpr,
                (x1 - x0) / dpr,
                (y1 - y0) / dpr,
            )
            if target.intersects(view):
                # 块位图与屏幕像素 1:1，关平滑直贴，文字边缘不会被糊掉
                painter.drawImage(target, image, QRectF(image.rect()))
                drew = True
        return drew

    # ==================== “编辑内容”方框 ====================

    def _drop_spans(self, page: int) -> None:
        for key in [key for key in self._spans_cache if key[0] == page]:
            self._spans_cache.pop(key, None)

    def _edit_spans_for(self, index: int) -> list:
        """当前页的可编辑文字片段（按文档版本缓存）。"""
        if self._doc is None:
            return []
        key = (index, self._doc.version)
        cached = self._spans_cache.get(key)
        if cached is None:
            try:
                cached = find_spans(self._doc.load_page(index))
            except Exception:
                cached = []
            self._drop_spans(index)
            self._spans_cache[key] = cached
            # 长文档里翻页会不断累积，超出上限时丢掉最早记录的页
            while len(self._spans_cache) > SPANS_CACHE_PAGES:
                self._spans_cache.pop(next(iter(self._spans_cache)))
        return cached

    def edit_span_at(self, index: int, pdf_point: tuple[float, float]) -> Optional[int]:
        """返回命中的文字方框序号（未命中返回 None）。"""
        x, y = float(pdf_point[0]), float(pdf_point[1])
        for order, span in enumerate(self._edit_spans_for(index)):
            x0, y0, x1, y1 = span.bbox
            if x0 - 1 <= x <= x1 + 1 and y0 - 1 <= y <= y1 + 1:
                return order
        return None

    def edit_span(self, index: int, order: int):
        """按方框序号取回文字片段（与画面上显示的一致）。"""
        spans = self._edit_spans_for(index)
        if 0 <= order < len(spans):
            return spans[order]
        return None

    def _span_widget_rect(self, index: int, order: int) -> Optional[QRectF]:
        spans = self._edit_spans_for(index)
        if not (0 <= order < len(spans)):
            return None
        return self._pdf_rect_to_screen(index, spans[order].bbox)

    def _paint_edit_spans(self, painter: QPainter) -> None:
        """WPS 风格的文字方框：浅蓝底 + 虚线框，鼠标悬停时高亮。"""
        if self._tool != TOOL_EDIT_TEXT or self._doc is None:
            return
        theme = current_theme()
        # 方框是圆角 + 虚线，需要抗锯齿；面积小，开着不影响帧率
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for index in self._visible_pages():
            for order, span in enumerate(self._edit_spans_for(index)):
                rect = self._pdf_rect_to_screen(index, span.bbox)
                if rect is None or rect.width() < 2.0 or rect.height() < 2.0:
                    continue
                # 略微外扩，避免紧贴字形导致方框看起来像被裁切
                rect = rect.adjusted(-2.5, -2.0, 2.5, 2.0)
                hovered = self._hover_span == (index, order)
                painter.setPen(Qt.PenStyle.NoPen)
                fill = QColor(theme.accent)
                fill.setAlpha(60 if hovered else 30)
                painter.setBrush(fill)
                painter.drawRoundedRect(rect, 3.0, 3.0)
                line = QColor(theme.accent_hover if hovered else theme.accent)
                pen = QPen(line, 2.0 if hovered else 1.3)
                pen.setStyle(Qt.PenStyle.DashLine)
                pen.setDashPattern([4.0, 2.5])
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(rect, 3.0, 3.0)

    def _paint_empty_state(self, painter: QPainter) -> None:
        view = self.viewport().rect()
        card = QRectF(view.center().x() - 170, view.center().y() - 78, 340, 156)
        theme = current_theme()
        # 圆角卡片需要抗锯齿（空文档界面，一帧一次，成本可忽略）
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        card_bg = QColor(theme.surface)
        card_bg.setAlpha(210)
        painter.setBrush(card_bg)
        painter.drawRoundedRect(card, 14, 14)
        painter.setPen(QPen(QColor(theme.border), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(card, 14, 14)

        font = painter.font()
        font.setPointSizeF(16)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(theme.accent))
        painter.drawText(
            QRectF(card.left(), card.top() + 32, card.width(), 34),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "PDF 工具箱",
        )

        font.setPointSizeF(9.5)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor(theme.text_muted))
        painter.drawText(
            QRectF(card.left(), card.top() + 76, card.width(), 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "打开 PDF 开始使用 · Ctrl + O",
        )

    def _paint_ink_stroke(self, painter: QPainter, points, color: QColor, width: float) -> None:
        """画一条手绘笔迹：圆头圆角，屏幕粗细与提交后渲染的线宽一致。"""
        if not points:
            return
        width = max(1.0, width)
        if len(points) == 1:
            # 单点（点一下）：画成圆点，不然什么反馈都没有
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(points[0], width / 2.0, width / 2.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            return
        path = QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        pen = QPen(color, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def _paint_annotations_overlay(self, painter: QPainter) -> None:
        # 选中框是虚线、画笔/圆形/橡皮笔刷都是曲线，需要抗锯齿；
        # 这些都是小面积叠加层，开着的代价远小于整帧开启
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        theme = current_theme()

        # 已选中的批注
        if self._selected and self._doc is not None:
            painter.setPen(QPen(QColor(theme.accent), 2, Qt.PenStyle.DashLine))
            for page, xref in self._selected:
                if page not in self._layout:
                    continue
                try:
                    annot_page = self._doc.load_page(page)
                except Exception:
                    continue
                found = None
                for annot in iter_tool_annots(annot_page):
                    if annot.xref == xref:
                        found = annot
                        break
                if found is None:
                    continue
                rect = self._pdf_rect_to_screen(page, tuple(found.rect))
                if rect is not None:
                    painter.drawRect(rect.adjusted(-2, -2, 2, 2))

        # 橡皮擦笔刷：半径与真实擦除范围一致（pt → 屏幕像素）
        if self._tool == TOOL_ERASER and self._last_mouse_pos is not None:
            radius = max(6.0, ERASER_RADIUS_PT * self._scale())
            center = self._last_mouse_pos
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(224, 74, 63, 26))
            painter.drawEllipse(center, radius, radius)
            pen = QPen(QColor("#e05a4e"), 1.4, Qt.PenStyle.DashLine)
            pen.setDashPattern([3.0, 2.5])
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius, radius)
            painter.setPen(QPen(QColor("#e05a4e"), 1.6))
            painter.drawLine(
                QPointF(center.x() - 3, center.y()), QPointF(center.x() + 3, center.y())
            )
            painter.drawLine(
                QPointF(center.x(), center.y() - 3), QPointF(center.x(), center.y() + 3)
            )

        # 已提交、还没等到新位图的手绘笔迹：继续叠在旧画面上，
        # 松手后笔迹不会先消失再跳出来
        for page_index, stroke_points, color, width in self._pending_ink:
            if page_index not in self._layout:
                continue
            screen_points = self._pdf_points_to_screen(page_index, stroke_points)
            self._paint_ink_stroke(painter, screen_points, color, width * self._scale())

        # 绘制预览
        if self._drawing and self._draw_page in self._layout:
            painter.setPen(QPen(self._annot_color, max(1.0, self._annot_width)))
            points = self._draw_widget_points
            if self._tool in (TOOL_RECT, TOOL_CIRCLE):
                if len(points) >= 2:
                    rect = QRectF(points[0], points[-1]).normalized()
                    if self._tool == TOOL_RECT:
                        painter.drawRect(rect)
                    else:
                        painter.drawEllipse(rect)
            elif self._tool in (TOOL_LINE, TOOL_ARROW):
                if len(points) >= 2:
                    p1, p2 = points[0], points[-1]
                    painter.drawLine(p1, p2)
                    if self._tool == TOOL_ARROW:
                        angle = math.atan2(p2.y() - p1.y(), p2.x() - p1.x())
                        head = max(8.0, self._annot_width * 5)
                        for sign in (-1, 1):
                            a = angle + sign * math.pi / 7
                            painter.drawLine(
                                p2,
                                QPointF(p2.x() - head * math.cos(a), p2.y() - head * math.sin(a)),
                            )
            elif self._tool == TOOL_INK and points:
                # 圆头圆角 + 按缩放换算线宽，和松手后真正写进 PDF 的笔画一致
                self._paint_ink_stroke(
                    painter,
                    points,
                    self._annot_color,
                    max(1.0, self._annot_width) * self._scale(),
                )

        # 框选
        if self._rubber_rect is not None:
            painter.setPen(QPen(QColor(theme.accent), 1, Qt.PenStyle.DashLine))
            fill = QColor(theme.accent)
            fill.setAlpha(30)
            painter.setBrush(fill)
            painter.drawRect(self._rubber_rect)

    # ==================== 坐标转换 ====================

    def _hit_page(self, pos: QPointF) -> tuple[Optional[int], Optional[tuple[float, float]]]:
        if self._doc is None:
            return None, None
        # 鼠标事件只可能落在视口内的页上：用可见页（二分 + 记忆化）代替遍历全文档，
        # 几百页的文档里每次鼠标移动都能省下几百次矩形计算
        for index in self._visible_pages():
            rect = self._page_screen_rect(index)
            if rect is None or not rect.contains(pos):
                continue
            if rect.width() <= 0 or rect.height() <= 0:
                continue
            page = self._doc.load_page(index)
            scale = rect.width() / max(1.0, page.rect.width)
            rotated = fitz.Point((pos.x() - rect.x()) / scale, (pos.y() - rect.y()) / scale)
            pdf_point = rotated * page.derotation_matrix
            return index, (float(pdf_point.x), float(pdf_point.y))
        return None, None

    def _pdf_rect_to_screen(self, page_index: int, pdf_rect) -> Optional[QRectF]:
        rect = self._page_screen_rect(page_index)
        if rect is None or self._doc is None:
            return None
        try:
            page = self._doc.load_page(page_index)
        except Exception:
            return None
        scale = rect.width() / max(1.0, page.rect.width)
        rotated = fitz.Rect(pdf_rect) * page.rotation_matrix
        return QRectF(
            rect.x() + rotated.x0 * scale,
            rect.y() + rotated.y0 * scale,
            max(1.0, (rotated.x1 - rotated.x0) * scale),
            max(1.0, (rotated.y1 - rotated.y0) * scale),
        )

    def _pdf_points_to_screen(self, page_index: int, points) -> list[QPointF]:
        rect = self._page_screen_rect(page_index)
        if rect is None or self._doc is None:
            return []
        try:
            page = self._doc.load_page(page_index)
        except Exception:
            return []
        scale = rect.width() / max(1.0, page.rect.width)
        rotation = page.rotation_matrix
        result = []
        for point in points:
            rotated = fitz.Point(float(point[0]), float(point[1])) * rotation
            result.append(QPointF(rect.x() + rotated.x * scale, rect.y() + rotated.y * scale))
        return result

    def _screen_points_to_pdf(self, page_index: int, points: list[QPointF]) -> list[tuple[float, float]]:
        if self._doc is None:
            return []
        rect = self._page_screen_rect(page_index)
        if rect is None:
            return []
        page = self._doc.load_page(page_index)
        scale = rect.width() / max(1.0, page.rect.width)
        result = []
        for point in points:
            rotated = fitz.Point((point.x() - rect.x()) / scale, (point.y() - rect.y()) / scale)
            pdf_point = rotated * page.derotation_matrix
            result.append((float(pdf_point.x), float(pdf_point.y)))
        return result

    def _screen_rect_to_pdf(self, page_index: int, rect: QRectF) -> Optional[fitz.Rect]:
        points = self._screen_points_to_pdf(
            page_index,
            [rect.topLeft(), rect.bottomRight()],
        )
        if len(points) < 2:
            return None
        p1, p2 = points
        return fitz.Rect(
            min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1])
        )

    # ==================== 鼠标 / 键盘 ====================

    def _update_cursor(self) -> None:
        if self._panning:
            return
        if self._space_pressed or self._tool == TOOL_PAN:
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._tool == TOOL_SELECT:
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        elif self._tool == TOOL_ERASER:
            # 与幻灯片一致的橡皮指针；擦除范围仍由画布上的圆环指示
            self.viewport().setCursor(eraser_cursor())
        elif self._tool == TOOL_INK:
            # 铅笔指针，热点在笔尖，落笔点就是鼠标尖端
            self.viewport().setCursor(pen_cursor())
        elif self._tool in (TOOL_TEXT, TOOL_EDIT_TEXT):
            shape = (
                Qt.CursorShape.PointingHandCursor
                if self._tool == TOOL_EDIT_TEXT and self._hover_span is not None
                else Qt.CursorShape.IBeamCursor
            )
            self.viewport().setCursor(shape)
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def _start_pan(self, pos: QPointF) -> None:
        self._panning = True
        self._pan_last = QPoint(int(pos.x()), int(pos.y()))
        self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        # 手一按下去，平滑滚动的余量就该停住（跟手）
        self._stop_wheel_scroll()
        self.setFocus()
        if self._doc is None or not self._doc.is_open:
            return
        pos = event.position()
        middle = event.button() == Qt.MouseButton.MiddleButton
        left = event.button() == Qt.MouseButton.LeftButton

        if middle or (left and self._space_pressed):
            self._start_pan(pos)
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._cancel_interaction()
            # 拖动 / 选择工具下右键页面：弹出页面菜单（复制当前页到剪贴板等）
            if self._tool in (TOOL_PAN, TOOL_SELECT):
                page, _ = self._hit_page(pos)
                if page is not None:
                    self.page_menu_requested.emit(page, event.globalPosition().toPoint())
            return
        if not left:
            return

        page, pdf_point = self._hit_page(pos)
        if self._tool == TOOL_PAN:
            self._start_pan(pos)
            return

        if self._tool == TOOL_SELECT:
            if page is None:
                self._set_selection([])
                return
            annot = annot_at(self._doc.load_page(page), pdf_point)
            additive = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            if annot is not None:
                entry = (page, annot.xref)
                if additive:
                    if entry in self._selected:
                        self._selected.remove(entry)
                    else:
                        self._selected.append(entry)
                else:
                    self._selected = [entry]
                self._selection_changed()
                self.viewport().update()
            else:
                if not additive:
                    self._selected = []
                    self._selection_changed()
                self._rubber_start = pos
                self._rubber_rect = QRectF(pos, pos)
                self.viewport().update()
            return

        if self._tool == TOOL_ERASER:
            if page is not None:
                self._begin_erase(page, pdf_point)
            return

        if page is None:
            return

        if self._tool == TOOL_TEXT:
            self.text_annotation_requested.emit(page, pdf_point)
            return

        if self._tool == TOOL_EDIT_TEXT:
            self.text_edit_requested.emit(page, pdf_point)
            return

        if self._tool in DRAWING_TOOLS:
            self._drawing = True
            self._draw_page = page
            self._draw_widget_points = [QPointF(pos)]
            self._draw_points = [pdf_point]
            self._draw_start = QPointF(pos)
            self._last_mouse_pos = pos
            self.viewport().update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        prev_pos = self._last_mouse_pos
        self._last_mouse_pos = pos
        if self._panning and self._pan_last is not None:
            delta = QPoint(int(pos.x()), int(pos.y())) - self._pan_last
            self._pan_last = QPoint(int(pos.x()), int(pos.y()))
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return

        if self._rubber_start is not None:
            self._rubber_rect = QRectF(self._rubber_start, pos).normalized()
            self.viewport().update()
            return

        if self._drawing:
            if self._tool == TOOL_INK:
                last = self._draw_widget_points[-1] if self._draw_widget_points else None
                if last is not None:
                    dx = pos.x() - last.x()
                    dy = pos.y() - last.y()
                    # 太近的点直接丢：既省重绘面积，也避免大量重复点把笔迹画糙
                    if dx * dx + dy * dy < INK_SAMPLE_MIN_PX * INK_SAMPLE_MIN_PX:
                        return
                _, pdf_point = self._hit_page(pos)
                if pdf_point is not None:
                    self._draw_points.append(pdf_point)
                self._draw_widget_points.append(QPointF(pos))
                # 只重绘笔迹增量所在的小区域：全视口重绘在页面大、缩放高时
                # 会让每一步都贴上整页位图，手感明显发滞
                if last is not None:
                    self.viewport().update(self._ink_dirty_rect(last, QPointF(pos)))
                else:
                    self.viewport().update()
                return
            self._draw_widget_points.append(QPointF(pos))
            _, pdf_point = self._hit_page(pos)
            if pdf_point is not None:
                if len(self._draw_points) < 2:
                    self._draw_points.append(pdf_point)
                else:
                    self._draw_points[-1] = pdf_point
            self.viewport().update()
            return

        if self._tool == TOOL_ERASER:
            if event.buttons() & Qt.MouseButton.LeftButton:
                page, pdf_point = self._hit_page(pos)
                if page is not None and pdf_point is not None:
                    self._extend_erase(page, pdf_point)
            # 只重绘圆环覆盖的小区域，整屏重绘会让鼠标跟随变卡
            dirty = self._eraser_marker_rect(pos)
            if prev_pos is not None:
                dirty = dirty.united(self._eraser_marker_rect(prev_pos))
            self.viewport().update(dirty)
        elif self._tool == TOOL_EDIT_TEXT:
            self._update_edit_hover(pos)

        self._update_cursor()

    def _update_edit_hover(self, pos: QPointF) -> None:
        """更新“编辑内容”模式的悬停方框，只重绘新旧两个方框所在的小区域。"""
        page, pdf_point = self._hit_page(pos)
        target: Optional[tuple[int, int]] = None
        if page is not None and pdf_point is not None:
            order = self.edit_span_at(page, pdf_point)
            if order is not None:
                target = (page, order)
        if target == self._hover_span:
            return
        dirty: Optional[QRect] = None
        for entry in (self._hover_span, target):
            if entry is None:
                continue
            rect = self._span_widget_rect(entry[0], entry[1])
            if rect is None:
                continue
            area = rect.toAlignedRect().adjusted(-5, -4, 5, 4)
            dirty = area if dirty is None else dirty.united(area)
        self._hover_span = target
        if dirty is not None:
            self.viewport().update(dirty)
        self._update_cursor()

    def _ink_dirty_rect(self, start: QPointF, end: QPointF) -> QRect:
        """手绘新增线段需要重绘的区域（含半线宽的圆头和抗锯齿余量）。"""
        pad = max(1.0, self._annot_width) * self._scale() * 0.5 + 2.0
        return QRectF(start, end).normalized().adjusted(-pad, -pad, pad, pad).toAlignedRect()

    def _eraser_marker_rect(self, pos: QPointF) -> QRect:
        radius = max(6.0, ERASER_RADIUS_PT * self._scale()) + 4.0
        return QRectF(pos.x() - radius, pos.y() - radius, radius * 2, radius * 2).toAlignedRect()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._erase_page >= 0:
            self._end_erase()
            self.viewport().update()
            return

        if self._panning:
            self._panning = False
            self._pan_last = None
            self._update_cursor()
            return

        if self._rubber_start is not None and self._rubber_rect is not None:
            rect = self._rubber_rect
            self._rubber_start = None
            self._rubber_rect = None
            if rect.width() > 4 and rect.height() > 4:
                self._select_in_rect(rect, bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))
            self.viewport().update()
            return

        if self._drawing:
            self._finish_drawing()

    def _finish_drawing(self) -> None:
        self._drawing = False
        page = self._draw_page
        self._draw_page = -1
        widget_points = self._draw_widget_points
        self._draw_widget_points = []
        if page < 0 or len(widget_points) < 2:
            self._draw_points = []
            self.viewport().update()
            return

        kind = self._tool
        spec = {
            "kind": kind,
            "page": page,
            "color": (self._annot_color.redF(), self._annot_color.greenF(), self._annot_color.blueF()),
            "width": self._annot_width,
            "font_size": self._annot_font_size,
            "points": [],
            "rect": None,
            "strokes": [],
        }

        if kind in (TOOL_RECT, TOOL_CIRCLE):
            pdf_rect = self._screen_rect_to_pdf(page, QRectF(widget_points[0], widget_points[-1]).normalized())
            if pdf_rect is None or pdf_rect.width < 3 or pdf_rect.height < 3:
                return
            spec["rect"] = tuple(pdf_rect)
        elif kind in (TOOL_LINE, TOOL_ARROW):
            points = self._screen_points_to_pdf(page, [widget_points[0], widget_points[-1]])
            if len(points) < 2:
                return
            spec["points"] = points
        elif kind == TOOL_INK:
            points = self._screen_points_to_pdf(page, widget_points)
            if len(points) < 2:
                return
            spec["strokes"] = [points]
            # 先叠在旧位图上继续显示，等这一页的新位图回来再撤掉
            entry = (page, points, QColor(self._annot_color), float(self._annot_width))
            self._pending_ink.append(entry)
            QTimer.singleShot(1500, lambda e=entry: self._expire_pending_ink(e))
        else:
            return

        self._draw_points = []
        self.viewport().update()
        self.annotation_requested.emit(spec)

    def _expire_pending_ink(self, entry) -> None:
        """兜底清理：渲染失败或提交没成功时，临时笔迹不会一直留在画面上。"""
        for index, item in enumerate(self._pending_ink):
            if item is entry:
                del self._pending_ink[index]
                self.viewport().update()
                return

    # ==================== 橡皮擦 ====================

    def _begin_erase(self, page: int, pdf_point: tuple[float, float]) -> None:
        fresh = self._erase_page < 0
        self._erase_flush_timer.stop()
        self._flush_erase()
        self._erase_page = page
        self._erase_last = pdf_point
        self._erase_pending = [pdf_point]
        if fresh:
            self.erase_started.emit()
        self._flush_erase()

    def _extend_erase(self, page: int, pdf_point: tuple[float, float]) -> None:
        """沿拖动轨迹按固定间距采样，避免快速拖动时漏擦。

        擦除按 ERASE_FLUSH_INTERVAL 节流提交：高频 mouseMove 只累积采样点，
        不再每个事件都改写批注并触发整页重渲染，拖动因此保持顺滑。
        """
        if page != self._erase_page or self._erase_last is None:
            self._begin_erase(page, pdf_point)
            return
        x0, y0 = self._erase_last
        x1, y1 = pdf_point
        distance = math.hypot(x1 - x0, y1 - y0)
        step = max(1.5, ERASER_RADIUS_PT * 0.4)
        if distance < step * 0.5:
            return
        steps = max(1, int(distance / step))
        for index in range(1, steps + 1):
            t = index / steps
            self._erase_pending.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
        self._erase_last = pdf_point

        now = time.perf_counter()
        if now - self._erase_flushed_at >= ERASE_FLUSH_INTERVAL:
            self._erase_flush_timer.stop()
            self._flush_erase()
        elif not self._erase_flush_timer.isActive():
            # 鼠标停住时也要把最后一段补上，不需要等到松开
            self._erase_flush_timer.start()

    def _flush_erase(self) -> None:
        if self._erase_page >= 0 and self._erase_pending:
            page = self._erase_page
            points = self._erase_pending
            self._erase_pending = []
            self._erase_flushed_at = time.perf_counter()
            # 同步执行擦除（PDF 只改小幅批注数据，开销很小），随后只重渲染被擦到的小块区域
            self.erase_requested.emit(page, points, ERASER_RADIUS_PT)
            self._patch_erased_region(page, points)

    def _patch_erased_region(self, page_index: int, points: list[tuple[float, float]]) -> None:
        """局部重渲染刚被擦到的区域并盖在旧位图上。

        拖动期间不做整页重渲染、也不序列化整份 PDF，因此鼠标跟随不受阻塞；
        松开鼠标后再统一整页重绘一次，得到干净结果。
        """
        if self._doc is None or not self._doc.is_open or not points:
            return
        key = self._cache_key(page_index)
        base = self._cache.get(key)
        if (base is None or base.isNull()) and not self._use_tiles(page_index):
            # 高倍页没有整页位图，但块位图同样需要即时补丁
            return
        try:
            page = self._doc.load_page(page_index)
        except Exception:
            return
        if page.rotation % 360 != 0:
            # 旋转页的坐标映射容易出偏差，直接交给松手后的整页刷新
            return
        pad = ERASER_RADIUS_PT + 6.0
        x0 = min(p[0] for p in points) - pad
        y0 = min(p[1] for p in points) - pad
        x1 = max(p[0] for p in points) + pad
        y1 = max(p[1] for p in points) + pad
        # 与整页位图使用完全相同的缩放矩阵，并把补丁边界对齐到整页位图的
        # 设备像素网格：这样补丁里的字形光栅化结果与底图逐像素一致，
        # 不会出现“文字先被轻微缩放/挪动、松手后又恢复”的扭动感。
        page_w_pt = max(1.0, page.rect.width)
        page_h_pt = max(1.0, page.rect.height)
        sx = key[1] / page_w_pt
        sy = key[2] / page_h_pt
        x0_px = max(0, int(math.floor(x0 * sx)))
        y0_px = max(0, int(math.floor(y0 * sy)))
        x1_px = min(key[1], int(math.ceil(x1 * sx)))
        y1_px = min(key[2], int(math.ceil(y1 * sy)))
        if x1_px <= x0_px or y1_px <= y0_px:
            return
        clip = fitz.Rect(x0_px / sx, y0_px / sy, x1_px / sx, y1_px / sy)
        try:
            pix = page.get_pixmap(
                matrix=fitz.Matrix(sx, sy),
                clip=clip,
                alpha=False,
                colorspace=fitz.csRGB,
                annots=True,
            )
        except Exception:
            return
        if pix.width <= 0 or pix.height <= 0:
            return
        image = QImage(
            pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
        ).copy()
        if image.isNull():
            return
        # 补丁是按设备像素出图的，必须带上 DPR 才能按 1:1 贴回屏幕；
        # 否则 Qt 会把它当成逻辑像素做一次无平滑缩放，补丁里的文字会扭曲，
        # 等整页新位图回来又恢复原样
        image.setDevicePixelRatio(self.viewport().devicePixelRatioF() or 1.0)
        patch_rect = (float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1))
        self._erase_patches.setdefault(page_index, []).append((patch_rect, image))
        screen = self._pdf_rect_to_screen(page_index, patch_rect)
        if screen is not None:
            self.viewport().update(screen.toAlignedRect().adjusted(-2, -2, 2, 2))

    def _end_erase(self) -> None:
        self._erase_flush_timer.stop()
        self._flush_erase()
        finished = self._erase_page >= 0
        self._erase_page = -1
        self._erase_last = None
        self._erase_pending = []
        if finished:
            self.erase_finished.emit()

    def _select_in_rect(self, widget_rect: QRectF, additive: bool) -> None:
        if self._doc is None:
            return
        found: list[tuple[int, int]] = []
        for index in self._visible_pages():
            page_rect = self._page_screen_rect(index)
            if page_rect is None or not page_rect.intersects(widget_rect):
                continue
            pdf_rect = self._screen_rect_to_pdf(index, widget_rect)
            if pdf_rect is None:
                continue
            for annot in annots_in_rect(self._doc.load_page(index), pdf_rect):
                found.append((index, annot.xref))
        if additive:
            for entry in found:
                if entry not in self._selected:
                    self._selected.append(entry)
        else:
            self._selected = found
        self._selection_changed()

    def _set_selection(self, entries: list[tuple[int, int]]) -> None:
        self._selected = entries
        self._selection_changed()
        self.viewport().update()

    def _selection_changed(self) -> None:
        self.selection_changed.emit(len(self._selected))
        self.viewport().update()

    def clear_annotation_selection(self) -> None:
        if self._selected:
            self._set_selection([])

    def selected_annotations(self) -> list[tuple[int, int]]:
        return list(self._selected)

    def _cancel_interaction(self) -> None:
        self._drawing = False
        self._draw_page = -1
        self._draw_widget_points = []
        self._draw_points = []
        self._rubber_start = None
        self._rubber_rect = None
        if self._erase_page >= 0:
            self._erase_flush_timer.stop()
            self._flush_erase()
            self.erase_finished.emit()
        self._erase_page = -1
        self._erase_last = None
        self._erase_pending = []
        self.viewport().update()

    def viewportEvent(self, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Leave:
            self._last_mouse_pos = None
            self.viewport().update()
        elif event.type() == QEvent.Type.Enter and self._tool == TOOL_ERASER:
            self.viewport().update()
        return super().viewportEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta:
                factor = 1.15 ** (delta / 120.0)
                self._set_zoom(self._zoom * factor, event.position())
            event.accept()
            return
        # 触控板是连续的像素增量，本身就跟手，直接交给默认实现，不再叠动画
        if not event.pixelDelta().isNull():
            self._stop_wheel_scroll()
            super().wheelEvent(event)
            return
        angle = event.angleDelta()
        if angle.x() and not angle.y():
            # 真·横向滚轮：向右 ∈ 正
            axis, delta = "h", -angle.x()
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            # Shift + 滚轮向下 = 内容向右滚
            axis, delta = "h", angle.y()
        else:
            axis, delta = "v", angle.y()
        if not delta:
            super().wheelEvent(event)
            return
        self._queue_wheel_scroll(axis, delta)
        event.accept()

    def _queue_wheel_scroll(self, axis: str, delta: int) -> None:
        """把滚轮增量累加成"待滚距离"，由定时器逐帧落下去（平滑滚动）。"""
        bar = self.verticalScrollBar() if axis == "v" else self.horizontalScrollBar()
        if bar.maximum() <= bar.minimum():
            return
        # 滚轮向下/向右时 delta 为负，换算成"待滚距离"取正值（向下/向右滚）
        distance = delta / 120.0 * WHEEL_STEP_PX
        pending = self._wheel_pending.get(axis, 0.0) - distance
        limit = float(bar.maximum() - bar.minimum())
        self._wheel_pending[axis] = max(-limit, min(limit, pending))
        if not self._wheel_anim.isActive():
            # 立刻走一帧：等一个定时器周期才动会"慢半拍"；随后按屏幕刷新节拍补齐。
            # 定时器间隔按当前屏幕刷新率取，保证一次滚动值变更对应一帧画面。
            self._wheel_anim.setInterval(self._frame_interval_ms())
            self._wheel_last_tick = time.perf_counter()
            self._advance_wheel_scroll()
        if any(self._wheel_pending.values()) and not self._wheel_anim.isActive():
            self._wheel_anim.start()

    def _frame_interval_ms(self) -> int:
        """当前屏幕的一帧时长（毫秒）；取不到刷新率时按 60Hz。"""
        screen = self.screen()
        rate = 0.0
        if screen is not None:
            try:
                rate = float(screen.refreshRate())
            except Exception:
                rate = 0.0
        if not (1.0 < rate <= 240.0):
            rate = 60.0
        return max(6, int(round(1000.0 / rate)))

    def _advance_wheel_scroll(self) -> None:
        """每帧消化掉一部分待滚距离：缓出，越接近目标越慢，收尾自然停住。

        按“经过时间”算这一步该走的比例（而不是固定百分比）：定时器偶尔晚到、
        或屏幕是 120/144Hz 时，速度曲线都保持一致，不会忽快忽慢。
        """
        now = time.perf_counter()
        dt = now - self._wheel_last_tick
        self._wheel_last_tick = now
        frame = self._wheel_anim.interval() / 1000.0
        if dt < frame * 0.5:
            # 事件里同步推的第一帧（dt≈0）：按一帧算，否则这一步几乎不动
            dt = frame
        # 主线程被占住导致这一帧严重迟到时，也别一次跳太远（上限 1.5 帧）
        dt = min(dt, 0.024)
        alpha = 1.0 - math.exp(-dt / SMOOTH_SCROLL_TAU)
        active = False
        for axis in ("v", "h"):
            pending = self._wheel_pending.get(axis, 0.0)
            if not pending:
                continue
            bar = self.verticalScrollBar() if axis == "v" else self.horizontalScrollBar()
            if abs(pending) <= SMOOTH_SCROLL_MIN_STEP:
                step = pending          # 收尾：很小的余量一帧走完，避免"爬行"
            else:
                step = pending * alpha
                step = max(-WHEEL_STEP_PX * 1.5, min(WHEEL_STEP_PX * 1.5, step))
            before = bar.value()
            bar.setValue(before + int(round(step)))
            actual = bar.value() - before
            pending -= actual
            # 碰到边界走不动了就直接收尾；余量很小则下一帧一次走完。
            # 注意不能把余量直接清零 —— 每格丢几像素，连滚十几格就会明显少走一截
            if actual == 0 or abs(pending) < 1.0:
                pending = 0.0
            else:
                active = True
            self._wheel_pending[axis] = pending
        if not active:
            self._wheel_anim.stop()

    def _stop_wheel_scroll(self) -> None:
        self._wheel_pending.clear()
        self._wheel_anim.stop()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pressed = True
            self._update_cursor()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._cancel_interaction()
            self.clear_annotation_selection()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace:
            if self._selected:
                grouped: dict[int, list[int]] = {}
                for page, xref in self._selected:
                    grouped.setdefault(page, []).append(xref)
                for page, xrefs in grouped.items():
                    self.delete_annotations_requested.emit(page, xrefs)
                event.accept()
                return
        if event.key() == Qt.Key.Key_PageDown:
            self.next_page()
            event.accept()
            return
        if event.key() == Qt.Key.Key_PageUp:
            self.previous_page()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Home and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.goto_page(0)
            event.accept()
            return
        if event.key() == Qt.Key.Key_End and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if self._doc is not None:
                self.goto_page(self._doc.page_count - 1)
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self.zoom_in()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Minus:
                self.zoom_out()
                event.accept()
                return
            if event.key() == Qt.Key.Key_0:
                self.actual_size()
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pressed = False
            self._update_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    # ==================== 滚动 / 尺寸 ====================

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        super().scrollContentsBy(dx, dy)
        if (
            not self._nav_locked
            and self._mode != MODE_SINGLE
            and self._doc is not None
            and self._doc.is_open
        ):
            page = self._page_at_viewport_top()
            if page is not None and page != self._current:
                self._current = page
                self.page_changed.emit(page)
        # 视口里已经露出、但还没有位图的页要立刻排队渲染：若按 35ms 去抖等下去，
        # 快速滚动时新页会一直停在“渲染中…”上（去抖计时器被一次次滚动推后），
        # 观感就是滚动中大片空白。邻居页的预取仍然走去抖，避免每个中间位置都排队。
        if not self._zoom_settling and self._missing_visible_pages():
            self._schedule_render(immediate=True)
        else:
            self._schedule_render()
        # 不再整视口重绘：基类的 scrollContentsBy 已经做了位块搬移（blit），
        # 只会重画新露出来的那一条。再调一次 update() 等于把两整页位图重新
        # 贴一遍，滚动时每个滚动事件都要白付这笔钱，手感就“不跟手”。

    def _missing_visible_pages(self) -> bool:
        """视口内是否存在“既没有位图、也没有在渲染”的页（高倍页按块判断）。"""
        for page in self._visible_pages():
            if self._use_tiles(page):
                if self._cache_key(page) in self._cache:
                    continue
                for key in self._visible_tiles(page, margin=0):
                    if key in self._tile_cache or key in self._tile_pending or key in self._failed:
                        continue
                    return True
                continue
            if page in self._pending:
                continue
            key = self._cache_key(page)
            if key not in self._cache and key not in self._failed:
                return True
        return False

    def _update_page_region(self, page: int) -> None:
        """只重画这一页（含投影）覆盖的区域。

        页面位图到位、缓存淘汰都不该整屏刷新：滚动时整帧重贴所有可见位图，
        在 4K/高分屏上一次就是好几毫秒，正好卡在滚动帧预算里。
        """
        rect = self._page_screen_rect(page)
        if rect is None:
            return
        if not rect.intersects(QRectF(self.viewport().rect())):
            return
        self.viewport().update(rect.adjusted(-10, -10, 10, 10).toAlignedRect())

    def _page_at_viewport_top(self) -> Optional[int]:
        if not self._layout:
            return None
        y = 8.0
        # 页面之间不会互相重叠：先在当前页附近找，命中就说明顶端就是它。
        # 常规滚动时视口顶端总在当前页附近，这样每个滚动事件都不用遍历整篇
        # 文档（几百页的文档里，全量遍历会被压在每一个滚动事件上）。
        total = self._doc.page_count if self._doc is not None else 0
        for index in range(max(0, self._current - 3), min(total, self._current + 4)):
            rect = self._page_screen_rect(index)
            if rect is not None and rect.top() <= y <= rect.bottom():
                return index
        # 附近没有跨越顶端的页（缩小后视口顶端可能跳到很远的地方），退回全量遍历
        nearest = self._current
        best_distance = None
        for index in sorted(self._layout):
            rect = self._page_screen_rect(index)
            if rect is None:
                continue
            if rect.top() <= y <= rect.bottom():
                return index
            distance = abs(rect.top() - y)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                nearest = index
        return nearest

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # 拖动窗口边框时 resizeEvent 会连发几十次，用去抖合并成一次渲染
        self._relayout(schedule=False)
        self._schedule_render()
        self._update_cursor()

    def event(self, event) -> bool:  # noqa: N802
        # 让空格键在 QAbstractScrollArea 默认处理之前被捕获
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Space:
            self.keyPressEvent(event)
            return True
        if event.type() == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_Space:
            self.keyReleaseEvent(event)
            return True
        return super().event(event)

    _last_mouse_pos: Optional[QPointF] = None
