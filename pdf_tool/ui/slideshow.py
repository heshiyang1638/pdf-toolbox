"""幻灯片播放（全屏演示）。

设计要点：
- 整页等比铺满屏幕、深色底居中；按 devicePixelRatio 渲染，位图与逻辑像素
  1:1 对应，在高 DPI 屏上既清晰又不浪费内存；
- 键盘 / 鼠标 / 滚轮翻页，Esc（或 Q）退出；顶部浮动工具栏与底部 HUD 同时
  显示与隐藏，播放中随时可改显示方式 / 自动播放 / 间隔；
- 播放时可开画笔批注：笔迹按归一化坐标存在页面会话里，只在屏幕上叠加，
  不写回 PDF，退出播放即消失；
- 复用后台渲染服务：只保留最近几页位图并预取下一页，翻页不卡顿；
- 文档版本或页数变化（水印、文字改写、增删页）时自动丢弃缓存重渲染，
  保证画面始终是最新内容。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QLabel,
    QMenu,
    QToolBar,
    QToolButton,
    QWidget,
)

from ..core.document import PdfDocument
from ..core.renderer import KIND_PAGE, RenderRequest, RenderResult, RenderService
from .resources import eraser_cursor, pen_cursor
from .theme import style_menus

BACKGROUND = QColor(13, 17, 23)
PAGE_BORDER = QColor(255, 255, 255, 30)
HUD_BG = QColor(24, 30, 38, 234)
HUD_BORDER = QColor(255, 255, 255, 36)
HUD_TEXT = QColor(233, 239, 247)
HUD_MUTED = QColor(152, 165, 181)
HUD_HIDE_MS = 2600
# 双页播放时当前对 2 张 + 下一对预取 2 张，单页模式也要留邻居，给到 6 张
PAGE_CACHE_LIMIT = 6
MAX_ZOOM = 12.0
# 双页并排时两页之间的间隙（屏幕逻辑像素）：固定值，不随缩放放大
SPREAD_GAP_PX = 14.0
HINT_TEXT = "← → 翻页　·　空格 下一页　·　P 自动播放　·　右键菜单　·　Esc 退出"

# 播放窗口是深色背景，顶部工具栏与右键菜单固定用深色半透明配色，
# 不跟随应用主题（浅色工具栏压在黑色幻灯片上会很突兀）
_TOOLBAR_QSS = """
QToolBar {
    background: rgba(24, 30, 38, 234);
    border: 1px solid rgba(255, 255, 255, 40);
    border-radius: 12px;
    padding: 4px 8px;
    spacing: 3px;
}
QToolBar QToolButton {
    color: #e9eff7;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
}
QToolBar QToolButton:hover { background: rgba(255, 255, 255, 26); }
QToolBar QToolButton:pressed { background: rgba(255, 255, 255, 40); }
QToolBar QToolButton:checked {
    background: rgba(47, 111, 237, 160);
    border-color: rgba(120, 170, 255, 150);
}
QToolBar QToolButton:disabled { color: rgba(152, 165, 181, 110); }
QToolBar::separator { width: 1px; background: rgba(255, 255, 255, 40); margin: 4px 6px; }
QToolBar QLabel { color: #98a5b5; }
QToolBar QDoubleSpinBox {
    color: #e9eff7;
    background: rgba(255, 255, 255, 20);
    border: 1px solid rgba(255, 255, 255, 60);
    border-radius: 6px;
    padding: 2px 4px;
}
QToolBar QDoubleSpinBox::up-button, QToolBar QDoubleSpinBox::down-button {
    width: 12px;
    border: none;
    background: transparent;
}
"""

# 批注工具
TOOL_POINTER = "pointer"
TOOL_PEN = "pen"
TOOL_ERASER = "eraser"
# 橡皮判定半径（屏幕像素）：笔迹点落在这个范围内就整条擦掉
ERASER_RADIUS = 12.0
# 采样阈值（归一化坐标）：手绘时相邻两点太近就不记，控制笔迹点数
SAMPLE_MIN_DIST = 0.0012
PEN_WIDTHS = (2.0, 4.0, 8.0)
PEN_COLORS = (
    ("红", QColor(229, 57, 53)),
    ("黄", QColor(253, 216, 53)),
    ("绿", QColor(67, 160, 71)),
    ("蓝", QColor(30, 136, 229)),
    ("白", QColor(255, 255, 255)),
    ("黑", QColor(20, 20, 20)),
)


@dataclass
class _Stroke:
    """一条手绘笔迹：归一化到所在页面的坐标（0~1），缩放/换页都不影响。"""

    points: list[QPointF] = field(default_factory=list)
    color: QColor = field(default_factory=lambda: QColor(229, 57, 53))
    width: float = 3.0


class SlideShowWindow(QWidget):
    """全屏幻灯片播放窗口：由主窗口创建，Esc 退出后回到编辑界面。

    播放期间不改动文档，只读取渲染结果；页码变化通过 :attr:`page_changed`
    通知主窗口同步（缩略图与页码框会跟着走）。批注笔迹只保存在本窗口内。
    """

    closed = Signal()
    page_changed = Signal(int)
    # 播放中修改的偏好（双页 / 自动播放 / 间隔）通知主窗口写回配置
    settings_changed = Signal(bool, bool, float)

    def __init__(
        self,
        document: PdfDocument,
        render_service: RenderService,
        start_page: int = 0,
        autoplay: bool = False,
        interval: float = 5.0,
        spread: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("幻灯片播放")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAutoFillBackground(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        self._doc = document
        self._render = render_service
        self._total = max(1, document.page_count)
        # 双页模式固定按"左页 + 右页"成对显示，起始页要对齐到所在对的左页
        self._spread = bool(spread)
        self._page = self._pair_left(min(max(0, int(start_page)), self._total - 1))

        self._images: dict[int, QImage] = {}
        self._cache_key: Optional[tuple] = None
        self._request: list[RenderRequest] = []
        self._prefetch: list[RenderRequest] = []
        self._zoom = 1.0
        self._dpr = 1.0
        self._error = ""

        self._autoplay = bool(autoplay)
        self._interval = max(1.0, float(interval))
        self._hud_visible = True
        self._hud_message = ""

        # ---- 批注状态（只在本次播放内有效）----
        self._strokes: dict[int, list[_Stroke]] = {}
        self._annotate = False
        self._tool = TOOL_POINTER
        self._pen_color = QColor(229, 57, 53)
        self._pen_width = PEN_WIDTHS[1]
        self._drawing: Optional[_Stroke] = None
        self._draw_page: Optional[int] = None
        self._erasing = False

        self._hud_timer = QTimer(self)
        self._hud_timer.setSingleShot(True)
        self._hud_timer.timeout.connect(self._hide_hud)

        self._player = QTimer(self)
        self._player.timeout.connect(self.next_page)

        self._build_toolbar()

        self._render.page_ready.connect(self._on_page_ready)
        # 播放期间主界面仍可编辑（例如投影时在笔记本上改内容）：
        # 文档一变就让缓存失效并重渲染，避免画面上还是旧内容
        self._doc.reset.connect(self._on_document_changed)
        self._doc.content_changed.connect(self._on_document_changed)
        self._doc.page_content_changed.connect(self._on_document_changed)
        self._doc.closed.connect(self._on_document_closed)
        self._sync_toolbar()

        # 工具栏上的间隔输入框会拿到焦点，Esc 必须仍然能退出播放
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        escape.setContext(Qt.ShortcutContext.WindowShortcut)
        escape.activated.connect(self.stop)
        self._escape_shortcut = escape

    # ==================== 顶部工具栏 ====================

    def _build_toolbar(self) -> None:
        """播放中随时可改的控制条：批注 / 翻页 / 显示方式 / 自动播放 / 退出。

        用 QToolBar 而不是自绘：全局 QSS 已经给了工具栏和按钮的主题配色，
        浅色与暗色主题下都协调；按钮全部 NoFocus，键盘焦点始终留在窗口上，
        方向键 / 空格 / Esc 不会被按钮抢走。
        """
        bar = QToolBar(self)
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        bar.setStyleSheet(_TOOLBAR_QSS)
        self._toolbar = bar

        self._act_annotate = QAction("批注", self)
        self._act_annotate.setCheckable(True)
        self._act_annotate.setToolTip("开关画笔批注：开启后可在页面上手绘（也可右键选择）")
        self._act_annotate.toggled.connect(self.set_annotate)
        bar.addAction(self._act_annotate)

        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        self._tool_actions: dict[str, QAction] = {}
        for key, text, tip in (
            (TOOL_POINTER, "指针", "指针：左键点击翻页，不绘制"),
            (TOOL_PEN, "画笔", "画笔：按住左键在页面上手绘"),
            (TOOL_ERASER, "橡皮", "橡皮：按住左键划过笔迹即擦除"),
        ):
            action = QAction(text, self)
            action.setCheckable(True)
            action.setToolTip(tip)
            action.triggered.connect(lambda _checked=False, k=key: self.set_tool(k))
            tool_group.addAction(action)
            bar.addAction(action)
            self._tool_actions[key] = action
        self._tool_actions[TOOL_POINTER].setChecked(True)

        self._color_button = QToolButton(self)
        self._color_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._color_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._color_button.setText("颜色")
        self._color_button.setToolTip("画笔颜色")
        self._color_menu = QMenu(self._color_button)
        self._color_menu.aboutToShow.connect(self._hud_timer.stop)
        self._color_menu.aboutToHide.connect(self._show_hud)
        self._fill_color_menu()
        self._color_button.setMenu(self._color_menu)
        bar.addWidget(self._color_button)

        self._act_clear_page = QAction("清除本页", self)
        self._act_clear_page.setToolTip("清除当前页上的全部笔迹")
        self._act_clear_page.triggered.connect(self.clear_page_strokes)
        bar.addAction(self._act_clear_page)

        bar.addSeparator()

        self._act_prev = QAction("上一页", self)
        self._act_prev.setToolTip("上一页（← / ↑ / PageUp）")
        self._act_prev.triggered.connect(lambda: self._step(-1))
        bar.addAction(self._act_prev)
        self._act_next = QAction("下一页", self)
        self._act_next.setToolTip("下一页（→ / ↓ / 空格）")
        self._act_next.triggered.connect(lambda: self._step(1))
        bar.addAction(self._act_next)

        bar.addSeparator()

        self._act_spread = QAction("双页", self)
        self._act_spread.setCheckable(True)
        self._act_spread.setToolTip("双页并排：像翻书一样同时显示左右两页")
        self._act_spread.toggled.connect(self.set_spread)
        bar.addAction(self._act_spread)

        self._act_autoplay = QAction("自动播放", self)
        self._act_autoplay.setCheckable(True)
        self._act_autoplay.setToolTip("自动播放（P）：每页停留指定时间后自动翻页")
        self._act_autoplay.toggled.connect(self.set_autoplay)
        bar.addAction(self._act_autoplay)

        bar.addWidget(self._spin_label("间隔"))
        self._interval_spin = QDoubleSpinBox(self)
        self._interval_spin.setRange(1.0, 600.0)
        self._interval_spin.setSingleStep(0.5)
        self._interval_spin.setDecimals(1)
        self._interval_spin.setSuffix(" 秒")
        self._interval_spin.setValue(self._interval)
        self._interval_spin.setFixedWidth(92)
        self._interval_spin.setToolTip("自动播放的切换间隔")
        self._interval_spin.valueChanged.connect(self.set_interval)
        bar.addWidget(self._interval_spin)

        bar.addSeparator()

        self._act_quit = QAction("退出播放", self)
        self._act_quit.setToolTip("退出播放（Esc）")
        self._act_quit.triggered.connect(self.stop)
        bar.addAction(self._act_quit)

        for button in bar.findChildren(QToolButton):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.installEventFilter(self)

    def _spin_label(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        label.setContentsMargins(8, 0, 4, 0)
        return label

    def _fill_color_menu(self) -> None:
        self._color_menu.clear()
        for name, color in PEN_COLORS:
            action = QAction(self._color_icon(color), f"{name} {color.name()}", self)
            action.triggered.connect(lambda _checked=False, c=color: self.set_pen_color(c))
            self._color_menu.addAction(action)
        self._color_menu.addSeparator()
        widths = QMenu("线宽", self._color_menu)
        for width in PEN_WIDTHS:
            action = QAction(f"{width:.0f} pt", widths)
            action.triggered.connect(lambda _checked=False, w=width: self.set_pen_width(w))
            widths.addAction(action)
        self._color_menu.addMenu(widths)
        # 菜单是弹出窗口，要关掉矩形窗口底色，QSS 圆角外才不会露出直角
        style_menus(self._color_menu)

    @staticmethod
    def _color_icon(color: QColor) -> QIcon:
        pixmap = QPixmap(16, 16)
        pixmap.fill(color)
        return QIcon(pixmap)

    def _sync_toolbar(self) -> None:
        """把内部状态刷到工具栏按钮上（右键菜单改的设置也要反映出来）。"""
        for widget, checked in (
            (self._act_annotate, self._annotate),
            (self._act_spread, self._spread),
            (self._act_autoplay, self._player.isActive()),
        ):
            widget.blockSignals(True)
            widget.setChecked(checked)
            widget.blockSignals(False)
        action = self._tool_actions.get(self._tool)
        if action is not None:
            action.blockSignals(True)
            action.setChecked(True)
            action.blockSignals(False)
        self._act_spread.setEnabled(self._total > 1)
        self._act_prev.setEnabled(self._page > 0)
        self._act_next.setEnabled(self._last_visible_page() < self._total - 1)
        self._act_clear_page.setEnabled(
            any(self._strokes.get(page) for page in self._visible_pages_now())
        )
        self._interval_spin.blockSignals(True)
        self._interval_spin.setValue(self._interval)
        self._interval_spin.blockSignals(False)
        self._refresh_pen_cursor()

    # ==================== 对外接口 ====================

    def start(self, page: int) -> None:
        """在指定页开始播放（进入全屏并抢焦点）。"""
        self._page = self._pair_left(min(max(0, int(page)), self._total - 1))
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._relayout()
        self._apply_autoplay()
        self._sync_toolbar()
        self._show_hud()

    def stop(self) -> None:
        """退出播放（关闭窗口）。"""
        self.close()

    def show_page(self, index: int) -> None:
        index = self._pair_left(min(max(0, int(index)), self._total - 1))
        if index == self._page:
            return
        self._page = index
        self.page_changed.emit(index)
        # 每对页面尺寸可能不同（漫画里还有跨页大图）：重新按当前页面适配缩放，
        # 否则会沿用上一页的缩放，翻到更大的跨页图时画面就会被裁掉/显得放大。
        # 1% 以内的差异沿用原缩放，避免每翻一页都清空位图重新渲染。
        self._relayout(zoom_tolerance=0.01)
        self._sync_toolbar()
        self.update()

    def next_page(self) -> None:
        step = 2 if self._spread else 1
        if self._last_visible_page() >= self._total - 1:
            if self._player.isActive():
                self._autoplay = False
                self._player.stop()
                self._sync_toolbar()
                self._show_hud("已到最后一页，自动播放已停止")
            return
        self.show_page(self._page + step)

    def previous_page(self) -> None:
        if self._page > 0:
            self.show_page(self._page - (2 if self._spread else 1))

    def _step(self, direction: int) -> None:
        if direction > 0:
            self.next_page()
        else:
            self.previous_page()
        self._show_hud()

    def set_annotate(self, enabled: bool) -> None:
        self._annotate = bool(enabled)
        if not self._annotate and self._tool != TOOL_POINTER:
            self._tool = TOOL_POINTER
            self._drawing = None
            self._erasing = False
        self._sync_toolbar()
        self._show_hud("批注已开启：按住左键手绘" if self._annotate else "批注已关闭")
        self.update()

    def set_tool(self, tool: str) -> None:
        self._tool = tool
        if tool != TOOL_POINTER and not self._annotate:
            self._annotate = True
        self._sync_toolbar()
        self.update()

    def set_pen_color(self, color: QColor) -> None:
        self._pen_color = QColor(color)
        self._color_button.setToolTip(f"画笔颜色 {self._pen_color.name()}")
        self._show_hud(f"画笔颜色已换成 {self._pen_color.name()}")

    def set_pen_width(self, width: float) -> None:
        self._pen_width = float(width)

    def clear_page_strokes(self) -> None:
        removed = False
        for page in self._visible_pages_now():
            if self._strokes.pop(page, None) is not None:
                removed = True
        if removed:
            self._show_hud("已清除本页笔迹")
        self._sync_toolbar()
        self.update()

    def clear_all_strokes(self) -> None:
        if self._strokes:
            self._strokes.clear()
            self._show_hud("已清除全部笔迹")
        self._sync_toolbar()
        self.update()

    def set_autoplay(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and self._total > 1 and self._last_visible_page() >= self._total - 1:
            self.show_page(0)  # 从最后一页开播时自动回到首页
        self._autoplay = enabled
        self._apply_autoplay()
        self._sync_toolbar()
        self._show_hud()
        self.settings_changed.emit(self._spread, self._autoplay, self._interval)

    def set_interval(self, seconds: float) -> None:
        self._interval = max(1.0, float(seconds))
        if self._player.isActive():
            self._apply_autoplay()
        self._sync_toolbar()
        self.settings_changed.emit(self._spread, self._autoplay, self._interval)

    def set_spread(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._spread:
            return
        self._spread = enabled
        page = self._pair_left(min(self._page, self._total - 1))
        changed = page != self._page
        self._page = page
        if changed:
            self.page_changed.emit(page)
        self._drawing = None
        if self.isVisible():
            self._relayout()  # 缩放变了会重渲染，笔迹不丢（按归一化坐标存）
        self._sync_toolbar()
        self.update()
        self.settings_changed.emit(self._spread, self._autoplay, self._interval)

    @property
    def page(self) -> int:
        return self._page

    @property
    def spread(self) -> bool:
        return self._spread

    @property
    def autoplay(self) -> bool:
        # 用开关状态而不是 timer 是否在跑：手动暂停/到末页停播后，
        # 用户配置的"自动播放"偏好仍然要能记住
        return self._autoplay

    @property
    def interval(self) -> float:
        return self._interval

    def _pair_left(self, page: int) -> int:
        """双页模式下把页码对齐到所在对的左页（第 1-2 页为一对）。"""
        return (page // 2) * 2 if self._spread else page

    def _last_visible_page(self) -> int:
        """当前画面上最后一页的索引（双页时是右页）。"""
        return min(self._total - 1, self._page + (1 if self._spread else 0))

    # ==================== 渲染 ====================

    def _dpi(self) -> float:
        return max(6.0, 72.0 * self._zoom * self._dpr)

    def _cache_key_now(self) -> tuple:
        return (self._doc.token, self._doc.version, round(self._dpi(), 2))

    def _relayout(self, zoom_tolerance: float = 0.002) -> None:
        """按窗口尺寸重算缩放；缩放或 DPR 变了就丢弃旧位图。

        zoom_tolerance 用于翻页：相邻页尺寸只差一点点时沿用原缩放，
        避免每翻一页都清缓存重渲染（跨页大图这种明显差异仍会重新适配）。
        """
        self._sync_total()
        area = self.rect()
        margin = max(6.0, min(area.width(), area.height()) * 0.02)
        avail_w = max(40.0, area.width() - 2 * margin)
        avail_h = max(40.0, area.height() - 2 * margin)
        slots = self._layout_slots()
        # 页间距是固定的屏幕像素，算缩放时要从可用宽度里先扣掉，
        # 不能把它当成页面尺寸的一部分再整体缩放
        gap = SPREAD_GAP_PX * (len(slots) - 1)
        total_w = sum(slot[1] for slot in slots)
        max_h = max(slot[2] for slot in slots)
        zoom = (
            min(max(1.0, avail_w - gap) / total_w, avail_h / max_h)
            if total_w > 1 and max_h > 1
            else 1.0
        )
        zoom = max(0.05, min(zoom, MAX_ZOOM))
        dpr = float(self.devicePixelRatioF() or 1.0)
        if abs(zoom - self._zoom) > zoom_tolerance or abs(dpr - self._dpr) > 0.01:
            self._zoom = zoom
            self._dpr = dpr
            self._images.clear()
        self._render_current()

    def _sync_total(self) -> None:
        """播放期间文档结构可能被改（增删页），同步总页数并对齐当前对。"""
        total = max(1, self._doc.page_count)
        if total != self._total:
            self._total = total
            self._page = self._pair_left(min(self._page, total - 1))

    def _layout_slots(self) -> list[tuple[Optional[int], float, float]]:
        """当前画面上的槽位：(页码或 None, 宽 pt, 高 pt)。

        双页模式固定两个槽：最后一页单独时右侧留一个空槽，
        这样翻到末页时页面尺寸不会突然放大跳一下。
        """
        page = self._page
        width, height = self._doc.page_size_pt(page)
        if not self._spread:
            return [(page, width, height)]
        if page + 1 < self._total:
            width2, height2 = self._doc.page_size_pt(page + 1)
            return [(page, width, height), (page + 1, width2, height2)]
        return [(page, width, height), (None, width, height)]

    def _slot_cells(self) -> list[tuple[Optional[int], QRectF]]:
        """每个槽位在屏幕上的矩形：单页居中；双页左右并排、整组水平居中。

        绘制页面与画笔坐标映射共用这份计算，保证"画在哪里"与"显示在哪里"
        完全一致。
        """
        slots = self._layout_slots()
        widths = [slot[1] * self._zoom for slot in slots]
        heights = [slot[2] * self._zoom for slot in slots]
        gap = SPREAD_GAP_PX * (len(slots) - 1)
        group_h = max(heights)
        x = (self.width() - (sum(widths) + gap)) / 2.0
        top = (self.height() - group_h) / 2.0
        cells: list[tuple[Optional[int], QRectF]] = []
        for slot, width, height in zip(slots, widths, heights):
            cells.append((slot[0], QRectF(x, top + (group_h - height) / 2.0, width, height)))
            x += width + gap
        return cells

    def _visible_pages_now(self) -> list[int]:
        """当前画面上需要就绪的页（双页模式是两页）。"""
        return [page for page, _w, _h in self._layout_slots() if page is not None]

    def _submit(self, page: int) -> Optional[RenderRequest]:
        try:
            source = self._doc.render_source()
            return self._render.submit(
                KIND_PAGE,
                page,
                source,
                dpi=self._dpi(),
                document_token=self._doc.token,
                document_version=self._doc.version,
            )
        except Exception as exc:
            self._error = str(exc)
            return None

    def _render_current(self) -> None:
        self._sync_total()
        key = self._cache_key_now()
        if key != self._cache_key:
            self._cache_key = key
            self._images.clear()
        pages = self._visible_pages_now()
        if pages and all(page in self._images for page in pages):
            self._error = ""
            self.update()
            self._prefetch_next()
            return
        self._error = ""
        for request in self._request:
            self._render.cancel(request)
        self._request = []
        for page in pages:
            if page in self._images:
                continue
            request = self._submit(page)
            if request is not None:
                self._request.append(request)
        self.update()

    def _prefetch_next(self) -> None:
        for request in self._prefetch:
            self._render.cancel(request)
        self._prefetch = []
        # 双页模式预取"下一对"的两页，单页模式预取下一页
        step = 2 if self._spread else 1
        for offset in range(step):
            page = self._page + step + offset
            if page >= self._total or page in self._images:
                continue
            request = self._submit(page)
            if request is not None:
                self._prefetch.append(request)

    def _on_page_ready(self, result: RenderResult) -> None:
        if not self.isVisible():
            return
        request = result.request
        if request.document_token != self._doc.token or request.document_version != self._doc.version:
            # 文档已切换或内容被修改：丢弃过期结果，按新版本重排队
            if request in self._request:
                self._request = []
                self._cache_key = None
                self._render_current()
            return
        if abs(request.dpi - self._dpi()) > 1.0:
            if request in self._request:
                self._request = []
                self._render_current()
            return
        if request in self._request:
            self._request.remove(request)
        if request in self._prefetch:
            self._prefetch.remove(request)

        page = request.page
        image = result.image
        if image is None or image.isNull():
            if page in self._visible_pages_now():
                self._error = "本页渲染失败"
                self.update()
            return
        image.setDevicePixelRatio(self._dpr)
        self._images[page] = image
        while len(self._images) > PAGE_CACHE_LIMIT:
            farthest = max(self._images, key=lambda item: abs(item - self._page))
            self._images.pop(farthest, None)
        pages = self._visible_pages_now()
        if page in pages:
            self.update()
            if all(item in self._images for item in pages):
                self._prefetch_next()

    # ==================== 自动播放 ====================

    def _apply_autoplay(self) -> None:
        if self._autoplay and self._total > 1:
            self._player.setInterval(int(self._interval * 1000))
            self._player.start()
        else:
            self._player.stop()

    # ==================== 绘制 ====================

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), BACKGROUND)
        cells = self._slot_cells()
        pages = [page for page, _cell in cells if page is not None]
        if any(page in self._images for page in pages):
            self._paint_pages(painter, cells)
            self._paint_strokes(painter, cells)
        else:
            message = self._error or "正在渲染…"
            idle_font = QFont(self.font())
            idle_font.setPointSizeF(13.0)
            painter.setFont(idle_font)
            painter.setPen(QColor(226, 132, 132) if self._error else HUD_MUTED)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)
        self._paint_hud(painter)
        painter.end()

    def _paint_pages(self, painter: QPainter, cells: list[tuple[Optional[int], QRectF]]) -> None:
        """按槽位绘制页面：某页的位图还没回来时，只在该页的位置上画一个空框与
        提示，另一页照常显示，不会整屏停在"正在渲染…"。"""
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        message = self._error or "渲染中…"
        for page, cell in cells:
            image = self._images.get(page) if page is not None else None
            if image is None or image.isNull():
                if page is not None:
                    painter.setPen(QPen(PAGE_BORDER, 1))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(cell)
                    painter.setPen(QColor(226, 132, 132) if self._error else HUD_MUTED)
                    painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, message)
                continue
            ratio = max(1.0, float(image.devicePixelRatio()))
            draw_w, draw_h = image.width() / ratio, image.height() / ratio
            target = QRectF(
                cell.x() + (cell.width() - draw_w) / 2.0,
                cell.y() + (cell.height() - draw_h) / 2.0,
                draw_w,
                draw_h,
            )
            painter.drawImage(target, image)
            painter.setPen(QPen(PAGE_BORDER, 1))
            painter.drawRect(
                QRectF(target.x() - 0.5, target.y() - 0.5, target.width() + 1, target.height() + 1)
            )

    # ---- 画笔批注 ----

    def _paint_strokes(self, painter: QPainter, cells: list[tuple[Optional[int], QRectF]]) -> None:
        if not self._strokes:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for page, cell in cells:
            if page is None:
                continue
            for stroke in self._strokes.get(page, ()):
                self._paint_stroke(painter, stroke, cell)
        if self._drawing is not None and self._draw_page is not None:
            for page, cell in cells:
                if page == self._draw_page:
                    self._paint_stroke(painter, self._drawing, cell)

    def _paint_stroke(self, painter: QPainter, stroke: _Stroke, cell: QRectF) -> None:
        if not stroke.points:
            return
        width = max(1.0, stroke.width * self._zoom)
        if len(stroke.points) == 1:
            # 单点（点一下）：画成圆点，不然什么都看不到
            point = self._map_to_screen(stroke.points[0], cell)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(stroke.color)
            painter.drawEllipse(point, width / 2.0, width / 2.0)
            return
        path = QPainterPath(self._map_to_screen(stroke.points[0], cell))
        for point in stroke.points[1:]:
            path.lineTo(self._map_to_screen(point, cell))
        pen = QPen(stroke.color, width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    @staticmethod
    def _map_to_screen(point: QPointF, cell: QRectF) -> QPointF:
        """归一化坐标 -> 屏幕坐标。"""
        return QPointF(cell.x() + point.x() * cell.width(), cell.y() + point.y() * cell.height())

    @staticmethod
    def _map_to_page(position: QPointF, cell: QRectF) -> QPointF:
        """屏幕坐标 -> 归一化坐标（超出的部分夹到页面内）。"""
        if cell.width() <= 0 or cell.height() <= 0:
            return QPointF(0.0, 0.0)
        nx = (position.x() - cell.x()) / cell.width()
        ny = (position.y() - cell.y()) / cell.height()
        return QPointF(min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny)))

    def _page_cell_at(self, position: QPoint) -> Optional[tuple[int, QRectF]]:
        for page, cell in self._slot_cells():
            if page is not None and cell.contains(QPointF(position)):
                return page, cell
        return None

    def _begin_stroke(self, page: int, cell: QRectF, position: QPointF) -> None:
        self._drawing = _Stroke(color=QColor(self._pen_color), width=self._pen_width)
        self._drawing.points.append(self._map_to_page(position, cell))
        self._draw_page = page

    def _append_stroke(self, cell: QRectF, position: QPointF) -> None:
        stroke = self._drawing
        if stroke is None:
            return
        point = self._map_to_page(position, cell)
        last = stroke.points[-1]
        if abs(point.x() - last.x()) + abs(point.y() - last.y()) < SAMPLE_MIN_DIST:
            return
        stroke.points.append(point)
        self.update()

    def _finish_stroke(self) -> None:
        stroke, page = self._drawing, self._draw_page
        self._drawing = None
        self._draw_page = None
        if stroke is None or page is None or not stroke.points:
            return
        self._strokes.setdefault(page, []).append(stroke)
        self._sync_toolbar()

    def _erase_at(self, page: int, cell: QRectF, position: QPointF) -> None:
        strokes = self._strokes.get(page)
        if not strokes:
            return
        keep: list[_Stroke] = []
        removed = False
        for stroke in strokes:
            hit = False
            for point in stroke.points:
                screen = self._map_to_screen(point, cell)
                if (screen.x() - position.x()) ** 2 + (screen.y() - position.y()) ** 2 <= (
                    ERASER_RADIUS**2
                ):
                    hit = True
                    break
            if hit:
                removed = True
            else:
                keep.append(stroke)
        if not removed:
            return
        if keep:
            self._strokes[page] = keep
        else:
            self._strokes.pop(page, None)
        self._sync_toolbar()
        self.update()

    def _refresh_pen_cursor(self) -> None:
        if self._annotate and self._tool == TOOL_PEN:
            self.setCursor(pen_cursor())
        elif self._annotate and self._tool == TOOL_ERASER:
            self.setCursor(eraser_cursor())
        else:
            self.unsetCursor()

    def _paint_hud(self, painter: QPainter) -> None:
        if not self._hud_visible:
            return
        # 沿用应用的界面字体，避免硬编码字体名在缺字体的环境里退化成方块
        title_font = QFont(self.font())
        title_font.setPointSizeF(11.0)
        title_font.setBold(True)
        hint_font = QFont(self.font())
        hint_font.setPointSizeF(9.0)
        title = self._page_title()
        if self._player.isActive():
            title += f"　·　自动播放中（每 {self._interval:.0f} 秒）"
        elif self._total == 1:
            title += "　·　单页文档"
        if self._annotate:
            title += f"　·　批注中（{self._tool_label()}）"
        if self._hud_message:
            title = f"{self._hud_message}　·　{title}"
        title_metrics = QFontMetrics(title_font)
        hint_metrics = QFontMetrics(hint_font)
        width = max(
            title_metrics.horizontalAdvance(title), hint_metrics.horizontalAdvance(HINT_TEXT)
        ) + 40.0
        height = title_metrics.height() + hint_metrics.height() + 26.0
        rect = QRectF((self.width() - width) / 2.0, self.height() - height - 28.0, width, height)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(HUD_BORDER, 1))
        painter.setBrush(HUD_BG)
        painter.drawRoundedRect(rect, 12, 12)

        painter.setFont(title_font)
        painter.setPen(HUD_TEXT)
        painter.drawText(
            QRectF(rect.x(), rect.y() + 12, rect.width(), title_metrics.height()),
            Qt.AlignmentFlag.AlignCenter,
            title,
        )
        painter.setFont(hint_font)
        painter.setPen(HUD_MUTED)
        painter.drawText(
            QRectF(rect.x(), rect.y() + 12 + title_metrics.height(), rect.width(), hint_metrics.height()),
            Qt.AlignmentFlag.AlignCenter,
            HINT_TEXT,
        )

    def _tool_label(self) -> str:
        return {TOOL_POINTER: "指针", TOOL_PEN: "画笔", TOOL_ERASER: "橡皮"}.get(self._tool, "画笔")

    def _page_title(self) -> str:
        """HUD 上的页码：双页时显示当前对的两页（如"第 3-4 / 12 页"）。"""
        if self._spread and self._page + 1 < self._total:
            return f"第 {self._page + 1}-{self._page + 2} / {self._total} 页"
        return f"第 {self._page + 1} / {self._total} 页"

    def _show_hud(self, message: str = "") -> None:
        self._hud_message = message
        self._hud_visible = True
        self._toolbar.setVisible(True)
        self._hud_timer.start(HUD_HIDE_MS)
        self.update()

    def _hide_hud(self) -> None:
        self._hud_visible = False
        self._toolbar.setVisible(False)
        self.update()

    def _layout_toolbar(self) -> None:
        hint = self._toolbar.sizeHint()
        margin = 10
        width = min(hint.width(), max(120, self.width() - 2 * margin))
        self._toolbar.setGeometry(QRect(margin, margin, width, hint.height()))

    # ==================== 事件 ====================

    def eventFilter(self, obj, event):  # noqa: N802
        # 鼠标停在工具栏上时别把工具栏收起来（否则点到一半就没了）
        if obj is self._toolbar:
            if event.type() == event.Type.Enter:
                self._hud_timer.stop()
            elif event.type() == event.Type.Leave:
                self._hud_timer.start(HUD_HIDE_MS)
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._layout_toolbar()
        if self.isVisible():
            self._relayout()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._layout_toolbar()
        self._toolbar.raise_()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.stop()
            return
        if key in (
            Qt.Key.Key_Right,
            Qt.Key.Key_Down,
            Qt.Key.Key_Space,
            Qt.Key.Key_PageDown,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_N,
        ):
            self.next_page()
            self._show_hud()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_PageUp, Qt.Key.Key_Backspace):
            self.previous_page()
            self._show_hud()
            return
        if key == Qt.Key.Key_Home:
            self.show_page(0)
            self._show_hud()
            return
        if key == Qt.Key.Key_End:
            self.show_page(self._total - 1)
            self._show_hud()
            return
        if key == Qt.Key.Key_P:
            self.set_autoplay(not self._player.isActive())
            return
        if key == Qt.Key.Key_D and self._annotate:
            self.clear_page_strokes()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.position().toPoint())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        position = event.position()
        if self._annotate and self._tool in (TOOL_PEN, TOOL_ERASER):
            hit = self._page_cell_at(position.toPoint())
            if hit is not None:
                page, cell = hit
                if self._tool == TOOL_PEN:
                    self._begin_stroke(page, cell, position)
                else:
                    self._erasing = True
                    self._erase_at(page, cell, position)
                self.update()
                return
            return
        self.next_page()
        self._show_hud()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        position = event.position()
        if self._drawing is not None or self._erasing:
            hit = self._page_cell_at(position.toPoint())
            if hit is not None:
                page, cell = hit
                if self._drawing is not None:
                    self._append_stroke(cell, position)
                else:
                    self._erase_at(page, cell, position)
            return
        self._show_hud()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._drawing is not None:
            self._finish_stroke()
            self.update()
        if self._erasing:
            self._erasing = False
        self._show_hud()

    def leaveEvent(self, event) -> None:  # noqa: N802
        # 拖到窗口外松手不会收到 release，这里补一次收尾，避免笔迹卡在半途
        if self._drawing is not None:
            self._finish_stroke()
            self.update()
        self._erasing = False
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta > 0:
            self.previous_page()
        elif delta < 0:
            self.next_page()
        else:
            return
        self._show_hud()

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        self._show_context_menu(event.pos())

    def _show_context_menu(self, position: QPoint) -> None:
        """右键菜单：翻页、批注画笔、显示方式与自动播放都能在这里改。"""
        self._hud_timer.stop()
        menu = self._build_context_menu()
        menu.exec(self.mapToGlobal(position))
        menu.deleteLater()
        self._show_hud()

    def _build_context_menu(self) -> QMenu:
        # 不单独指定深色样式：跟应用主题（设置里的配色）一致，
        # 浅色主题下就是白底菜单，不会在白色幻灯片上出现一块突兀的黑框
        menu = QMenu(self)

        menu.addAction(self._context_action(menu, "上一页", self.previous_page, "←", self._page > 0))
        menu.addAction(
            self._context_action(
                menu,
                "下一页",
                self.next_page,
                "→",
                self._last_visible_page() < self._total - 1,
            )
        )
        menu.addSeparator()

        annotate = menu.addAction("批注")
        annotate.setCheckable(True)
        annotate.setChecked(self._annotate)
        annotate.toggled.connect(self.set_annotate)

        tool_menu = menu.addMenu("批注工具")
        tool_group = QActionGroup(tool_menu)
        tool_group.setExclusive(True)
        for key, text in ((TOOL_POINTER, "指针"), (TOOL_PEN, "画笔"), (TOOL_ERASER, "橡皮")):
            action = tool_menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(self._tool == key)
            action.triggered.connect(lambda _checked=False, k=key: self.set_tool(k))
            tool_group.addAction(action)

        color_menu = menu.addMenu("画笔颜色")
        color_group = QActionGroup(color_menu)
        color_group.setExclusive(True)
        for name, color in PEN_COLORS:
            action = color_menu.addAction(self._color_icon(color), f"{name} {color.name()}")
            action.setCheckable(True)
            action.setChecked(color.name() == self._pen_color.name())
            action.triggered.connect(lambda _checked=False, c=color: self.set_pen_color(c))
            color_group.addAction(action)

        width_menu = menu.addMenu("画笔线宽")
        width_group = QActionGroup(width_menu)
        width_group.setExclusive(True)
        for width in PEN_WIDTHS:
            action = width_menu.addAction(f"{width:.0f} pt")
            action.setCheckable(True)
            action.setChecked(abs(width - self._pen_width) < 0.01)
            action.triggered.connect(lambda _checked=False, w=width: self.set_pen_width(w))
            width_group.addAction(action)

        clear_page = menu.addAction("清除本页笔迹")
        clear_page.setEnabled(
            any(self._strokes.get(page) for page in self._visible_pages_now())
        )
        clear_page.triggered.connect(self.clear_page_strokes)
        clear_all = menu.addAction("清除全部笔迹")
        clear_all.setEnabled(bool(self._strokes))
        clear_all.triggered.connect(self.clear_all_strokes)
        menu.addSeparator()

        spread = menu.addAction("双页并排")
        spread.setCheckable(True)
        spread.setChecked(self._spread)
        spread.setEnabled(self._total > 1)
        spread.toggled.connect(self.set_spread)
        autoplay = menu.addAction("自动播放")
        autoplay.setCheckable(True)
        autoplay.setChecked(self._player.isActive())
        autoplay.toggled.connect(self.set_autoplay)
        menu.addSeparator()

        menu.addAction(self._context_action(menu, "退出播放", self.stop, "Esc", True))
        # 连同“批注工具 / 画笔颜色 / 画笔线宽”子菜单一起去掉矩形窗口底色
        style_menus(menu)
        return menu

    def _context_action(self, menu: QMenu, text: str, slot, shortcut: str = "", enabled: bool = True):
        # 只创建、不加入：调用方用 menu.addAction(...) 统一添加，避免重复条目
        action = QAction(text, menu)
        action.setEnabled(enabled)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        return action

    def closeEvent(self, event) -> None:  # noqa: N802
        self._player.stop()
        self._hud_timer.stop()
        for request in self._request:
            self._render.cancel(request)
        for request in self._prefetch:
            self._render.cancel(request)
        self._request = []
        self._prefetch = []
        for signal, slot in (
            (self._render.page_ready, self._on_page_ready),
            (self._doc.reset, self._on_document_changed),
            (self._doc.content_changed, self._on_document_changed),
            (self._doc.page_content_changed, self._on_document_changed),
            (self._doc.closed, self._on_document_closed),
        ):
            try:
                signal.disconnect(slot)
            except Exception:
                pass
        self.closed.emit()
        super().closeEvent(event)

    # ==================== 文档变化 ====================

    def _on_document_changed(self, *_args) -> None:
        # 重新算缩放：旋转/增删页会改变页面尺寸，必须按新尺寸重排
        if self.isVisible():
            self._relayout()
            self._sync_toolbar()

    def _on_document_closed(self) -> None:
        self.close()
