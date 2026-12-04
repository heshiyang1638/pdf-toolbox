"""左侧缩略图面板：QAbstractListModel + QListView + Delegate 虚拟化实现。

关键约束：
- 一页一个 QWidget 是禁止的，这里只有数据模型 + 自定义绘制。
- 只有进入（或靠近）视口的页面才会提交后台渲染任务。
- 位图只存在 LRU 缓存中，模型不持有图片引用，淘汰后内存可真正释放。
- 每个渲染任务独立打开文档，结果回来要校验 token/version/page。
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import (
    QAbstractListModel,
    QItemSelectionModel,
    QModelIndex,
    QPoint,
    QRect,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QLabel,
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from ..core.cache import LRUCache
from ..core.document import PdfDocument
from ..core.renderer import KIND_THUMB, RenderResult, RenderService
from .theme import current_theme

PAGE_ROLE = int(Qt.ItemDataRole.UserRole) + 1
IMAGE_ROLE = int(Qt.ItemDataRole.UserRole) + 2
LOADING_ROLE = int(Qt.ItemDataRole.UserRole) + 3
CURRENT_ROLE = int(Qt.ItemDataRole.UserRole) + 4

ITEM_WIDTH = 156
ITEM_HEIGHT = 208
THUMB_WIDTH = 132          # 渲染目标像素宽度（逻辑像素）
THUMB_CACHE_ITEMS = 240
THUMB_CACHE_BYTES = 64 * 1024 * 1024


class ThumbnailModel(QAbstractListModel):
    def __init__(self, cache: LRUCache, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cache = cache
        self._page_count = 0
        self._pending: set[int] = set()
        self._current = 0

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return self._page_count

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        page = index.row()
        if role == Qt.ItemDataRole.DisplayRole:
            return str(page + 1)
        if role == PAGE_ROLE:
            return page
        if role == IMAGE_ROLE:
            return self._cache.get(page)
        if role == LOADING_ROLE:
            return page in self._pending
        if role == CURRENT_ROLE:
            return page == self._current
        return None

    # ---------------- 状态更新 ----------------

    def set_page_count(self, count: int, force: bool = False) -> None:
        if count == self._page_count and not force:
            return
        self.beginResetModel()
        self._page_count = max(0, int(count))
        self._pending.clear()
        if force:
            self._current = min(self._current, max(0, self._page_count - 1))
        else:
            self._current = 0
        self.endResetModel()

    def set_pending(self, page: int, pending: bool) -> None:
        if not (0 <= page < self._page_count):
            return
        changed = page not in self._pending if pending else page in self._pending
        if not changed:
            return
        if pending:
            self._pending.add(page)
        else:
            self._pending.discard(page)
        index = self.index(page)
        self.dataChanged.emit(index, index, [LOADING_ROLE])

    def set_current(self, page: int) -> None:
        old = self._current
        if old == page:
            return
        self._current = page
        for row in (old, page):
            if 0 <= row < self._page_count:
                index = self.index(row)
                self.dataChanged.emit(index, index, [CURRENT_ROLE])

    def notify_page(self, page: int) -> None:
        if 0 <= page < self._page_count:
            index = self.index(page)
            self.dataChanged.emit(index, index, [IMAGE_ROLE, LOADING_ROLE])


class ThumbnailDelegate(QStyledItemDelegate):
    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802
        return QSize(ITEM_WIDTH, ITEM_HEIGHT)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        page = index.row()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        current = bool(index.data(CURRENT_ROLE))
        image = index.data(IMAGE_ROLE)
        loading = bool(index.data(LOADING_ROLE))

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        card = option.rect.adjusted(7, 5, -7, -7)
        theme = current_theme()

        # 卡片投影
        painter.setPen(Qt.PenStyle.NoPen)
        shadow = theme.shadow_color()
        painter.setBrush(shadow)
        painter.drawRoundedRect(card.translated(0, 2), 8, 8)

        if selected:
            background = QColor(theme.accent_quiet)
            border = QColor(theme.accent)
            border_width = 2
        elif hovered:
            background = QColor(theme.surface)
            border = QColor(theme.accent_border)
            border_width = 1
        else:
            background = QColor(theme.surface)
            border = QColor(theme.border)
            border_width = 1

        painter.setPen(QPen(border, border_width))
        painter.setBrush(background)
        painter.drawRoundedRect(card, 8, 8)

        # 当前页左侧强调条
        if current:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.accent))
            painter.drawRoundedRect(QRect(card.left() + 5, card.top() + 12, 3, 26), 1.5, 1.5)

        # 图片区域
        inner = card.adjusted(7, 7, -7, -24)
        if image is not None and not image.isNull():
            iw, ih = image.width(), image.height()
            dpr = image.devicePixelRatio() or 1.0
            logical_w, logical_h = iw / dpr, ih / dpr
            scale = min(inner.width() / logical_w, inner.height() / logical_h)
            draw_w, draw_h = logical_w * scale, logical_h * scale
            target = QRect(
                int(inner.center().x() - draw_w / 2),
                int(inner.center().y() - draw_h / 2),
                max(1, int(draw_w)),
                max(1, int(draw_h)),
            )
            painter.setPen(QPen(QColor(theme.border), 1))
            painter.setBrush(QColor(theme.surface))
            painter.drawRect(target)
            painter.drawImage(target, image)
        else:
            painter.setPen(QPen(QColor(theme.border), 1))
            painter.setBrush(QColor(theme.surface_alt))
            painter.drawRoundedRect(inner, 5, 5)
            painter.setPen(QColor(theme.text_disabled))
            painter.drawText(inner, Qt.AlignmentFlag.AlignCenter, "加载中…" if loading else "…")

        # 页码徽标
        badge = QRect(card.center().x() - 18, card.bottom() - 20, 36, 16)
        if current:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.accent))
            painter.drawRoundedRect(badge, 8, 8)
            painter.setPen(QColor(theme.on_accent))
        else:
            painter.setPen(QColor(theme.text_muted))
        font = painter.font()
        font.setPointSizeF(8.5)
        font.setBold(current or selected)
        painter.setFont(font)
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(page + 1))

        painter.restore()


class ThumbnailView(QListView):
    """自定义拖拽排序（比 Qt 内部 DnD 更可控，也避免模型被误移动）。"""

    reorder_requested = Signal(int, int)
    context_requested = Signal(int, QPoint)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._press_pos: Optional[QPoint] = None
        self._press_row = -1
        self._reorder_mode = False
        self._drop_row: Optional[int] = None
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    # ---------------- 拖拽排序 ----------------

    def _insertion_row(self, pos: QPoint) -> int:
        index = self.indexAt(pos)
        count = self.model().rowCount() if self.model() is not None else 0
        if index.isValid():
            rect = self.visualRect(index)
            return index.row() + (1 if pos.y() > rect.center().y() else 0)
        return count

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
            index = self.indexAt(self._press_pos)
            self._press_row = index.row() if index.isValid() else -1
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if (
            self._press_pos is not None
            and self._press_row >= 0
            and (event.buttons() & Qt.MouseButton.LeftButton)
            and len(self.selectedIndexes()) <= 1
        ):
            distance = (event.position().toPoint() - self._press_pos).manhattanLength()
            if self._reorder_mode or distance >= QApplication.startDragDistance():
                self._reorder_mode = True
                self._drop_row = self._insertion_row(event.position().toPoint())
                self.viewport().update()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._reorder_mode:
            source = self._press_row
            target = self._insertion_row(event.position().toPoint())
            self._reorder_mode = False
            self._drop_row = None
            self._press_pos = None
            self._press_row = -1
            self.viewport().update()
            if source >= 0 and target != source and target != source + 1:
                self.reorder_requested.emit(source, target)
            return
        self._press_pos = None
        self._press_row = -1
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._reorder_mode or self._drop_row is None:
            return
        count = self.model().rowCount() if self.model() is not None else 0
        painter = QPainter(self.viewport())
        painter.setPen(QPen(QColor(current_theme().accent), 2))
        if count == 0:
            y = 4
        elif self._drop_row >= count:
            y = self.visualRect(self.model().index(count - 1)).bottom() + 1
        else:
            y = self.visualRect(self.model().index(self._drop_row)).top() - 1
        painter.drawLine(6, y, self.viewport().width() - 6, y)
        painter.end()

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        index = self.indexAt(event.pos())
        row = index.row() if index.isValid() else -1
        self.context_requested.emit(row, event.globalPos())


class ThumbnailPanel(QWidget):
    page_clicked = Signal(int)
    reorder_requested = Signal(int, int)
    context_requested = Signal(int, QPoint)
    selection_changed = Signal()
    status_message = Signal(str)

    def __init__(
        self,
        render_service: RenderService,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._doc: Optional[PdfDocument] = None
        self._render = render_service
        self._memory_saver = False
        self._requests: dict[int, object] = {}
        self._failed: set[tuple[int, int]] = set()

        self._cache = LRUCache(
            max_items=THUMB_CACHE_ITEMS,
            max_bytes=THUMB_CACHE_BYTES,
            on_evict=self._on_evict,
        )
        self._model = ThumbnailModel(self._cache, self)
        self._delegate = ThumbnailDelegate(self)

        self._header = QLabel("页面缩略图")
        self._header.setObjectName("thumbHeader")

        self._view = ThumbnailView(self)
        self._view.setModel(self._model)
        self._view.setItemDelegate(self._delegate)
        self._view.setGridSize(QSize(ITEM_WIDTH, ITEM_HEIGHT))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._header)
        layout.addWidget(self._view, 1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._refresh_requests)

        self._view.verticalScrollBar().valueChanged.connect(self._schedule_refresh)
        self._view.clicked.connect(self._on_clicked)
        self._view.selectionModel().selectionChanged.connect(lambda *_: self.selection_changed.emit())
        self._view.reorder_requested.connect(self.reorder_requested.emit)
        self._view.context_requested.connect(self.context_requested.emit)
        self._render.thumb_ready.connect(self._on_thumb_ready)
        self._render.render_failed.connect(self._on_render_failed)

    # ---------------- 对外 ----------------

    def set_document(self, doc: Optional[PdfDocument]) -> None:
        self._doc = doc
        self.cancel_requests()
        self._cache.clear()
        self._failed.clear()
        count = doc.page_count if doc is not None and doc.is_open else 0
        self._model.set_page_count(count, force=True)
        self._header.setText(f"页面缩略图（{count} 页）")
        self._view.scrollToTop()
        self._schedule_refresh(immediate=True)

    def refresh_theme(self) -> None:
        """主题切换后重绘列表（卡片配色是自绘的，不跟 QSS 走）。"""
        self._view.viewport().update()

    def refresh_after_structure_change(self) -> None:
        """页数/顺序变化后重建占位条目。"""
        self.cancel_requests()
        self._cache.clear()
        self._failed.clear()
        count = self._doc.page_count if self._doc is not None and self._doc.is_open else 0
        self._model.set_page_count(count, force=True)
        self._header.setText(f"页面缩略图（{count} 页）")
        self._schedule_refresh(immediate=True)

    def invalidate_page(self, page: int) -> None:
        for key in self._cache.keys():
            if key == page:
                self._cache.pop(key)
        self._failed = {k for k in self._failed if k[0] != page}
        self._schedule_refresh(immediate=True)

    def set_current_page(self, page: int, ensure_visible: bool = True) -> None:
        if not (0 <= page < self._model.rowCount()):
            return
        self._model.set_current(page)
        selected_rows = {i.row() for i in self._view.selectedIndexes()}
        if page not in selected_rows and len(selected_rows) <= 1:
            self._view.setCurrentIndex(self._model.index(page))
        if ensure_visible:
            self._view.scrollTo(self._model.index(page), QAbstractItemView.ScrollHint.EnsureVisible)
        self._schedule_refresh()

    def selected_pages(self) -> list[int]:
        rows = sorted({index.row() for index in self._view.selectedIndexes()})
        return [row for row in rows if 0 <= row < self._model.rowCount()]

    def select_pages(self, rows: list[int]) -> None:
        selection_model = self._view.selectionModel()
        selection_model.clearSelection()
        for row in rows:
            if 0 <= row < self._model.rowCount():
                selection_model.select(
                    self._model.index(row), QItemSelectionModel.SelectionFlag.Select
                )
        if rows:
            self._view.setCurrentIndex(self._model.index(rows[-1]))

    def clear_selection(self) -> None:
        self._view.clearSelection()

    def set_memory_saver(self, enabled: bool) -> None:
        self._memory_saver = bool(enabled)
        if enabled:
            self._schedule_refresh(immediate=True)

    def set_thumbnail_width(self, width: int) -> None:
        # 仅保留接口：第一版固定宽度，避免布局抖动
        return

    def cancel_requests(self) -> None:
        for page, request in list(self._requests.items()):
            self._render.cancel(request)
            self._model.set_pending(page, False)
        self._requests.clear()
        self._timer.stop()

    # ---------------- 内部 ----------------

    def _on_clicked(self, index: QModelIndex) -> None:
        if index.isValid():
            self.page_clicked.emit(index.row())

    def _schedule_refresh(self, immediate: bool = False) -> None:
        if immediate:
            self._timer.stop()
            self._refresh_requests()
        else:
            self._timer.start()

    def _visible_rows(self) -> range:
        count = self._model.rowCount()
        if count == 0:
            return range(0, 0)
        viewport_h = self._view.viewport().height()
        scroll = self._view.verticalScrollBar().value()
        row_h = ITEM_HEIGHT
        first = max(0, scroll // row_h - 1)
        last = min(count - 1, (scroll + viewport_h) // row_h + 2)
        return range(first, last + 1)

    def _refresh_requests(self) -> None:
        if self._doc is None or not self._doc.is_open:
            return
        rows = set(self._visible_rows())
        extended = set()
        for row in rows:
            extended.update(range(max(0, row - 2), min(self._model.rowCount(), row + 3)))

        for page, request in list(self._requests.items()):
            if page not in extended:
                self._render.cancel(request)
                self._requests.pop(page, None)
                self._model.set_pending(page, False)

        if self._memory_saver:
            self._cache.retain_where(lambda p: p in extended)

        for page in sorted(extended):
            if page in self._cache or page in self._requests:
                continue
            dpr = self.view_dpr()
            failed_key = (page, int(round(THUMB_WIDTH * dpr)))
            if failed_key in self._failed:
                continue
            try:
                source = self._doc.render_source()
            except Exception as exc:
                self.status_message.emit(f"缩略图渲染失败：{exc}")
                return
            request = self._render.submit(
                KIND_THUMB,
                page,
                source,
                target_width=int(round(THUMB_WIDTH * dpr)),
                document_token=self._doc.token,
                document_version=self._doc.version,
            )
            self._requests[page] = request
            self._model.set_pending(page, True)

    def view_dpr(self) -> float:
        return max(1.0, float(self._view.devicePixelRatioF() or 1.0))

    def _on_thumb_ready(self, result: RenderResult) -> None:
        request = result.request
        doc = self._doc
        if doc is None or not doc.is_open:
            return
        if request.document_token != doc.token or request.document_version != doc.version:
            # 文档已切换 / 已修改：丢弃过期结果，并按新版本重新排队
            self._requests.pop(request.page, None)
            self._model.set_pending(request.page, False)
            self._schedule_refresh()
            return
        page = request.page
        self._requests.pop(page, None)
        self._model.set_pending(page, False)
        if not (0 <= page < doc.page_count):
            return
        if result.image is None or result.image.isNull():
            return
        image: QImage = result.image
        image.setDevicePixelRatio(self.view_dpr())
        self._cache.put(page, image)
        self._model.notify_page(page)

    def _on_render_failed(self, request, message: str) -> None:
        if getattr(request, "kind", "") != KIND_THUMB:
            return
        page = getattr(request, "page", -1)
        self._requests.pop(page, None)
        self._model.set_pending(page, False)
        self._failed.add((page, int(getattr(request, "target_width", 0))))
        self.status_message.emit(f"第 {page + 1} 页缩略图渲染失败：{message}")

    def _on_evict(self, page: int, _image) -> None:
        self._model.notify_page(page)
