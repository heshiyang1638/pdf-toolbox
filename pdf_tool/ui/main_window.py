"""主窗口：菜单、工具栏、状态栏与全部业务编排。"""

from __future__ import annotations

import os
import tempfile
from functools import partial
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPalette,
    QPixmap,
    QPolygonF,
)
from PySide6.QtPrintSupport import QPrintDialog, QPrinter
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QSpinBox,
    QSplitter,
    QStyle,
    QToolBar,
    QToolButton,
    QWidget,
)

from .. import APP_NAME
from ..core.document import PdfDocument
from ..core.fitz_backend import fitz
from ..core.renderer import RenderService
from ..core.settings import AppSettings, as_bool
from ..core.tasks import JobRunner
from ..ops.annotations import AnnotationController, AnnotationSpec, make_text_rect
from ..ops.file_ops import extract_pages, merge_pdfs as op_merge_pdfs, open_source_document, split_pdf as op_split_pdf
from ..ops.image_ops import export_pages_to_images, images_to_pdf as op_images_to_pdf
from ..ops.page_numbers import add_page_numbers as op_add_page_numbers
from ..ops.page_ops import format_page_range
from ..ops.text_export import export_document_text
from ..ops.text_search import search_document
from ..ops.printing import render_pages_for_print
from ..ops.text_edit import replace_span_text, resolve_font
from ..ops.watermark import apply_watermark, page_snapshot
from . import dialogs
from .ocr_dialog import OcrTranslateDialog
from .page_canvas import (
    MODE_CONTINUOUS,
    MODE_SINGLE,
    MODE_TWO_PAGE,
    TOOL_ARROW,
    TOOL_CIRCLE,
    TOOL_EDIT_TEXT,
    TOOL_ERASER,
    TOOL_INK,
    TOOL_LINE,
    TOOL_PAN,
    TOOL_RECT,
    TOOL_SELECT,
    TOOL_TEXT,
    PdfCanvas,
)
from .slideshow import SlideShowWindow
from .thumbnail_panel import ThumbnailPanel
from .resources import app_icon, eraser_icon, pen_icon
from .theme import (
    DEFAULT_THEME_KEY,
    THEMES,
    current_theme,
    set_theme,
    style_menus,
    tint_icon,
)


def _format_size(size: int) -> str:
    if size <= 0:
        return "-"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / 1024 / 1024:.2f} MB"


def _set_label(label: QLabel, text: str) -> None:
    """只在文字真的变化时才写 QLabel。

    状态栏刷新挂在每一次翻页和每一次缩放上，而 QLabel.setText 会触发布局与重绘：
    反复写入同样的文字（页码没变、路径没变）会白白吃掉每步 2~3ms 的帧预算。
    """
    if label.text() != text:
        label.setText(text)


class WidthSpinBox(QDoubleSpinBox):
    """线宽输入框：样式表把原生微调按钮画成了透明区，这里补画一对小箭头。"""

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = self.palette().color(QPalette.ColorRole.WindowText)
        color.setAlpha(150)
        painter.setBrush(color)
        painter.setPen(Qt.PenStyle.NoPen)
        center_x = float(self.width()) - 8.0
        half = 3.5
        for center_y, direction in ((self.height() * 0.25, -1.0), (self.height() * 0.75, 1.0)):
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(center_x - half, center_y + direction * -2.0),
                        QPointF(center_x + half, center_y + direction * -2.0),
                        QPointF(center_x, center_y + direction * 2.5),
                    ]
                )
            )


class SearchLineEdit(QLineEdit):
    """查找输入框：Enter 下一个，Shift+Enter 上一个，Esc 关闭查找栏。"""

    next_requested = Signal()
    previous_requested = Signal()
    escape_requested = Signal()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.previous_requested.emit()
            else:
                self.next_requested.emit()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.escape_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    FIND_RESULT_LIMIT = 2000

    def __init__(self, settings: Optional[AppSettings] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings or AppSettings()
        self.doc = PdfDocument(self)
        self.render = RenderService(self)
        self.jobs = JobRunner(self)
        self.annot = AnnotationController(self.doc, self)

        self._annot_color = QColor(220, 50, 50)
        self._annot_width = 2.0
        self._annot_font_size = 14.0
        self._job_task = None
        self._syncing_page = False
        self._erasing = False
        # 全文搜索状态
        self._find_hits: list[tuple[int, tuple[float, float, float, float]]] = []
        self._find_index = -1
        self._find_truncated = False
        self._find_task = None
        self._find_generation = 0
        # 状态栏文件大小的缓存（避免每次刷新都 stat 磁盘）
        self._status_size_path = None
        self._status_size_text = "-"
        # 用了标准图标的动作：(动作, 标准图标枚举)，切主题时需要按主题重新着色
        self._std_icons: list[tuple[QAction, QStyle.StandardPixmap]] = []
        self._erase_pages: set[int] = set()
        # 幻灯片播放窗口与其独立渲染服务（与主画布互不干扰）
        self._slideshow: Optional[SlideShowWindow] = None
        self._slide_render: Optional[RenderService] = None
        # OCR 识别翻译窗口：做成独立非模态窗口，翻译时可以继续看 PDF
        self._ocr_dialog: Optional[OcrTranslateDialog] = None
        try:
            self._slide_interval = max(1.0, float(self.settings.value("slide_interval", 5.0) or 5.0))
        except (TypeError, ValueError):
            self._slide_interval = 5.0
        # 幻灯片显示方式：False=单页，True=双页并排（记住上次选择）
        # QSettings 在注册表里可能把布尔值存成 "false" 字符串，必须按文本解析
        self._slide_spread = as_bool(self.settings.value("slide_spread", False))
        self._slide_autoplay = as_bool(self.settings.value("slide_autoplay", False))

        # 右键复制页面：默认 200 DPI；也可选整页图片的原图无损复制
        self._copy_page_dpi = self._parse_copy_dpi(self.settings.value("copy_page_dpi", 200))
        self._copy_page_original = as_bool(self.settings.value("copy_page_original", False))

        self._build_ui()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_find_bar()
        self._build_status_bar()
        self._connect_signals()
        self._restore_geometry()
        QTimer.singleShot(0, self._ensure_on_screen)
        self._refresh_document_ui()
        self._apply_memory_saver(self.settings.memory_saver)
        # 事件循环一启动就预热渲染子进程，避免打开第一份 PDF 时白等冷启动
        QTimer.singleShot(0, self.render.warm_up)

    # ==================== 构建界面 ====================

    def _build_ui(self) -> None:
        self.thumbnails = ThumbnailPanel(self.render, self)
        self.canvas = PdfCanvas(self.render, self)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.addWidget(self.thumbnails)
        self.splitter.addWidget(self.canvas)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([230, 1000])
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.resize(1320, 880)

    def _fill_theme_menu(self, menu: QMenu) -> None:
        """主题菜单：按 THEMES 里的顺序生成单选，选完立即生效并记住。"""
        group = QActionGroup(self)
        group.setExclusive(True)
        self._theme_group = group
        current = current_theme().key
        for key, theme in THEMES.items():
            action = QAction(theme.label, self)
            action.setCheckable(True)
            action.setChecked(key == current)
            action.setToolTip(f"切换到「{theme.label}」配色")
            action.triggered.connect(lambda _checked=False, k=key: self.apply_theme(k))
            group.addAction(action)
            menu.addAction(action)

    def apply_theme(self, key: str) -> None:
        """切换皮肤：全局改 QSS 与调色板，再让自绘的画布跟上。"""
        app = QApplication.instance()
        if app is None:
            return
        theme = set_theme(app, key)
        self.settings.set_value("theme", theme.key)
        self.canvas.refresh_theme()
        # 缩略图面板也是自绘的，同样得让它重画
        self.thumbnails.refresh_theme()
        self._refresh_action_icons()
        for action in self._theme_group.actions():
            action.setChecked(action.text() == theme.label)
        self.statusBar().showMessage(f"已切换到「{theme.label}」主题", 3000)

    def _refresh_action_icons(self) -> None:
        """标准图标是深色的，暗色主题下看不见：按主题给它们重新着色。"""
        tint = current_theme().icon_tint
        for action, pixmap in self._std_icons:
            icon = self.style().standardIcon(pixmap)
            action.setIcon(tint_icon(icon, tint) if tint else icon)

    def _make_action(
        self,
        text: str,
        icon: Optional[QStyle.StandardPixmap] = None,
        shortcut: Optional[str] = None,
        slot=None,
        checkable: bool = False,
    ) -> QAction:
        action = QAction(text, self)
        if icon is not None:
            # 记下用了哪个标准图标：切到暗色主题时要重新着色，否则深色图标在
            # 深色底上几乎看不见
            self._std_icons.append((action, icon))
            standard = self.style().standardIcon(icon)
            tint = current_theme().icon_tint
            action.setIcon(tint_icon(standard, tint) if tint else standard)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if slot is not None:
            action.triggered.connect(slot)
        action.setCheckable(checkable)
        return action

    def _build_actions(self) -> None:
        S = QStyle.StandardPixmap

        self.act_open = self._make_action("打开…", S.SP_DialogOpenButton, "Ctrl+O", self.open_dialog)
        self.act_save = self._make_action("保存", S.SP_DialogSaveButton, "Ctrl+S", self.save)
        self.act_save_as = self._make_action("另存为…", None, "Ctrl+Shift+S", self.save_as)
        self.act_export_images = self._make_action("导出图片…", None, None, self.export_images)
        self.act_export_text = self._make_action("导出文本…", None, None, self.export_text_file)
        self.act_images_to_pdf = self._make_action("图片合成 PDF…", None, None, self.images_to_pdf)
        self.act_find = self._make_action("查找…", None, "Ctrl+F", self.show_find_bar)
        self.act_find.setToolTip("在整份文档中查找文字（Ctrl+F，Enter 下一个，Shift+Enter 上一个）")
        self.act_merge = self._make_action("合并 PDF…", None, None, self.merge_pdfs)
        self.act_split = self._make_action("拆分 PDF…", None, None, self.split_pdf)
        self.act_ocr_translate = self._make_action("OCR 识别翻译…", None, None, self.ocr_translate)
        self.act_ocr_translate.setToolTip(
            "对扫描件 / 外文 PDF 做文字识别并翻译成中文，可选英译中或日译中工作流"
        )
        self.act_print = self._make_action("打印…", S.SP_FileDialogDetailedView, "Ctrl+P", self.print_document)
        self.act_quit = self._make_action("退出", S.SP_DialogCloseButton, "Ctrl+Q", self.close)

        self.act_undo = self._make_action("撤销", S.SP_ArrowBack, "Ctrl+Z", self.undo_annotation)
        self.act_redo = self._make_action("重做", S.SP_ArrowForward, "Ctrl+Y", self.redo_annotation)

        self.act_delete_pages = self._make_action("删除选中页面", S.SP_TrashIcon, "Ctrl+Delete", self.delete_pages)
        self.act_rotate_left = self._make_action("向左旋转 90°", None, None, lambda: self.rotate_pages(-90))
        self.act_rotate_180 = self._make_action("旋转 180°", None, None, lambda: self.rotate_pages(180))
        self.act_rotate_right = self._make_action("向右旋转 90°", None, None, lambda: self.rotate_pages(90))
        self.act_insert_blank_before = self._make_action("在当前页前插入空白页", None, None, lambda: self.insert_blank(True))
        self.act_insert_blank_after = self._make_action("在当前页后插入空白页", None, None, lambda: self.insert_blank(False))
        self.act_insert_pdf = self._make_action("插入 PDF…", None, None, self.insert_pdf)
        self.act_extract = self._make_action("提取选中页面…", None, None, self.extract_selected)
        self.act_watermark = self._make_action("添加水印…", None, None, self.add_watermark)
        self.act_page_numbers = self._make_action("添加页码…", None, None, self.add_page_numbers)
        self.act_metadata = self._make_action("文档元信息…", None, None, self.edit_metadata)

        self.act_single = self._make_action("单页", None, "Ctrl+1", lambda: self.set_view_mode(MODE_SINGLE), True)
        self.act_continuous = self._make_action("连续滚动", None, "Ctrl+2", lambda: self.set_view_mode(MODE_CONTINUOUS), True)
        self.act_two_page = self._make_action("双页", None, "Ctrl+5", lambda: self.set_view_mode(MODE_TWO_PAGE), True)
        self.act_single.setToolTip("单页视图：一次显示一页")
        self.act_continuous.setToolTip("连续滚动视图：上下滚动浏览全部页面")
        self.act_two_page.setToolTip("双页视图：左右并排显示两页，支持连续滚动")
        view_group = QActionGroup(self)
        view_group.setExclusive(True)
        view_group.addAction(self.act_single)
        view_group.addAction(self.act_continuous)
        view_group.addAction(self.act_two_page)
        self.act_continuous.setChecked(True)

        self.act_zoom_in = self._make_action("放大", S.SP_ArrowUp, "Ctrl+=", self.canvas.zoom_in)
        self.act_zoom_out = self._make_action("缩小", S.SP_ArrowDown, "Ctrl+-", self.canvas.zoom_out)
        self.act_fit_width = self._make_action("适应宽度", None, "Ctrl+3", lambda: self.canvas.fit_width())
        self.act_fit_page = self._make_action("适应页面", None, "Ctrl+4", self.canvas.fit_page)
        self.act_actual = self._make_action("实际大小", None, "Ctrl+0", self.canvas.actual_size)
        self.act_goto = self._make_action("跳转页码…", None, "Ctrl+G", self.goto_page_dialog)
        self.act_slideshow = self._make_action("幻灯片", S.SP_MediaPlay, "F5", self.start_slideshow)
        self.act_slideshow.setToolTip("幻灯片播放（全屏演示，F5）")
        self.act_slideshow_settings = self._make_action(
            "幻灯片播放设置", None, None, self.slideshow_settings_dialog
        )
        self.act_copy_page_settings = self._make_action(
            "复制页面设置", None, None, self.copy_page_settings_dialog
        )
        self.act_toggle_sidebar = self._make_action("显示缩略图面板", None, "Ctrl+B", self.toggle_sidebar, True)
        self.act_toggle_sidebar.setChecked(True)
        self.act_memory_saver = self._make_action(
            "内存节省模式（离开视口即释放位图）", None, None, self.toggle_memory_saver, True
        )

        self.tool_actions: dict[str, QAction] = {}
        self._tool_groups: list[QToolButton] = []
        tool_group = QActionGroup(self)
        tool_group.setExclusive(True)
        tools = [
            (TOOL_PAN, "拖动"),
            (TOOL_SELECT, "选择"),
            (TOOL_TEXT, "文本"),
            (TOOL_EDIT_TEXT, "编辑内容"),
            (TOOL_RECT, "矩形"),
            (TOOL_CIRCLE, "圆形"),
            (TOOL_LINE, "直线"),
            (TOOL_ARROW, "箭头"),
            (TOOL_INK, "画笔"),
            (TOOL_ERASER, "橡皮"),
        ]
        tool_hints = {
            TOOL_PAN: "拖动页面（也可按住空格或中键拖动）",
            TOOL_SELECT: "点击选中批注，在空白处拖动可框选",
            TOOL_TEXT: "点击页面添加文本批注",
            TOOL_EDIT_TEXT: "自动标出可修改的文本框，点击方框即可改写（保存时建议另存）",
            TOOL_RECT: "按住左键拖动绘制矩形",
            TOOL_CIRCLE: "按住左键拖动绘制圆形",
            TOOL_LINE: "按住左键拖动绘制直线",
            TOOL_ARROW: "按住左键拖动绘制箭头",
            TOOL_INK: "按住左键自由手绘",
            TOOL_ERASER: "按住左键拖动擦除，仅影响本工具创建的批注",
        }
        for tool, label in tools:
            action = self._make_action(
                label, None, None, lambda _checked=False, t=tool: self.set_tool(t), True
            )
            action.setToolTip(tool_hints.get(tool, label))
            tool_group.addAction(action)
            self.tool_actions[tool] = action
        # 画笔 / 橡皮用与幻灯片播放一致的自绘图形，工具栏按钮与下拉菜单都能认出来
        self.tool_actions[TOOL_INK].setIcon(pen_icon())
        self.tool_actions[TOOL_ERASER].setIcon(eraser_icon())
        self.tool_actions[TOOL_PAN].setChecked(True)

        self.act_about = self._make_action("关于", None, None, self.show_about)
        self.act_logs = self._make_action("运行日志…", None, None, self.show_logs)
        self.act_font_size = self._make_action("批注字号…", None, None, self.ask_font_size)

    def _build_menus(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("文件")
        file_menu.addAction(self.act_open)
        self.recent_menu = file_menu.addMenu("最近打开")
        self._rebuild_recent_menu()
        file_menu.addSeparator()
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_as)
        file_menu.addSeparator()
        file_menu.addAction(self.act_export_images)
        file_menu.addAction(self.act_export_text)
        file_menu.addAction(self.act_images_to_pdf)
        file_menu.addSeparator()
        file_menu.addAction(self.act_merge)
        file_menu.addAction(self.act_split)
        file_menu.addSeparator()
        file_menu.addAction(self.act_print)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = menubar.addMenu("编辑")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_find)

        tools_menu = menubar.addMenu("工具")
        tools_menu.addAction(self.act_ocr_translate)
        tools_menu.addSeparator()
        page_menu = tools_menu.addMenu("页面操作")
        page_menu.addAction(self.act_delete_pages)
        page_menu.addSeparator()
        page_menu.addAction(self.act_rotate_left)
        page_menu.addAction(self.act_rotate_180)
        page_menu.addAction(self.act_rotate_right)
        page_menu.addSeparator()
        page_menu.addAction(self.act_insert_blank_before)
        page_menu.addAction(self.act_insert_blank_after)
        page_menu.addAction(self.act_insert_pdf)
        page_menu.addSeparator()
        page_menu.addAction(self.act_extract)
        tools_menu.addSeparator()
        annot_menu = tools_menu.addMenu("批注与文字")
        for action in self.tool_actions.values():
            annot_menu.addAction(action)
        tools_menu.addAction(self.act_font_size)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_watermark)
        tools_menu.addAction(self.act_page_numbers)
        tools_menu.addAction(self.act_metadata)

        view_menu = menubar.addMenu("视图")
        view_menu.addAction(self.act_single)
        view_menu.addAction(self.act_continuous)
        view_menu.addAction(self.act_two_page)
        view_menu.addSeparator()
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addAction(self.act_fit_width)
        view_menu.addAction(self.act_fit_page)
        view_menu.addAction(self.act_actual)
        view_menu.addSeparator()
        view_menu.addAction(self.act_slideshow)
        view_menu.addSeparator()
        view_menu.addAction(self.act_goto)
        view_menu.addAction(self.act_toggle_sidebar)
        view_menu.addSeparator()
        view_menu.addAction(self.act_memory_saver)

        # 播放设置独立成"设置"菜单：不再播放前弹窗，直接开播，
        # 偏好项在这里预先配置，播放过程中也能在顶部工具栏随时改
        settings_menu = menubar.addMenu("设置")
        settings_menu.addAction(self.act_slideshow_settings)
        settings_menu.addAction(self.act_copy_page_settings)

        help_menu = menubar.addMenu("帮助")
        help_menu.addAction(self.act_about)
        help_menu.addAction(self.act_logs)
        # 主题单独占一个顶级菜单：换皮肤是常用的显性需求，藏在"视图"里不好找
        self.theme_menu = menubar.addMenu("主题")
        self._fill_theme_menu(self.theme_menu)
        # 菜单栏的菜单和子菜单都是独立的矩形弹出窗口，统一去掉窗口底色，
        # QSS 的圆角外才真正透明（子菜单也一并处理）
        for menu in menubar.findChildren(QMenu):
            style_menus(menu)

    def _icon_only(self, toolbar: QToolBar, action: QAction) -> None:
        """把工具栏按钮缩成纯图标。

        一轮下来工具栏要放的东西太多，文件/翻页/撤销这些有标准图标的动作
        只留图标，说明文字全部放进 tooltip，横向省下四成以上空间。
        """
        toolbar.addAction(action)
        button = toolbar.widgetForAction(action)
        if not isinstance(button, QToolButton):
            return
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        tip = action.toolTip()
        if not tip:
            tip = action.text()
            shortcut = action.shortcut().toString()
            if shortcut:
                tip = f"{tip}（{shortcut}）"
        button.setToolTip(tip)

    def _make_menu_button(self, tooltip: str) -> QToolButton:
        """整块按钮就是一个菜单，标题由调用方随时改写（缩放 / 视图这类分组）。"""
        button = QToolButton(self)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        button.setAutoRaise(True)
        menu = QMenu(button)
        menu.setToolTipsVisible(True)
        style_menus(menu)
        button.setMenu(menu)
        button.setToolTip(tooltip)
        return button

    def _refresh_zoom_button(self) -> None:
        self.zoom_button.setText(f"{self.canvas.zoom * 100:.0f}%")
        self.zoom_button.setToolTip(
            "缩放：点这里选择\n放大 Ctrl+= / 缩小 Ctrl+- / 适应宽度 Ctrl+3 / "
            "适应页面 Ctrl+4 / 实际大小 Ctrl+0\n（也可直接 Ctrl+滚轮缩放）"
        )

    def _make_tool_group(self, group_title: str, tools: tuple[str, ...], hint: str) -> QToolButton:
        """把同类工具收进一个带下拉箭头的按钮。

        工具栏一行放不下 10 个独立按钮，同类工具（形状 / 文本 / 画笔）合并后
        只占一个位置：按钮显示"当前选中的那个工具"，点主体直接切换，点右侧
        小箭头展开整组。菜单项保留了各自的操作提示。
        """
        button = QToolButton(self)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        # 有图标的工具（画笔 / 橡皮）同时显示图形，其余组只有文字
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setAutoRaise(True)
        menu = QMenu(button)
        menu.setToolTipsVisible(True)
        style_menus(menu)
        for tool in tools:
            menu.addAction(self.tool_actions[tool])
        button.setMenu(menu)
        button.setDefaultAction(self.tool_actions[tools[0]])
        button._group_title = group_title  # type: ignore[attr-defined]
        button._group_hint = hint  # type: ignore[attr-defined]
        button._group_tools = tools  # type: ignore[attr-defined]
        self._refresh_tool_group_tip(button)
        self._tool_groups.append(button)
        return button

    def _refresh_tool_group_tip(self, button: QToolButton) -> None:
        tools = button._group_tools  # type: ignore[attr-defined]
        title = button._group_title  # type: ignore[attr-defined]
        hint = button._group_hint  # type: ignore[attr-defined]
        names = " / ".join(self.tool_actions[t].text() for t in tools)
        button.setToolTip(f"{title}：{names}\n{hint}\n（点右侧箭头切换组内工具）")

    def _sync_tool_groups(self, tool: str) -> None:
        """组内工具切换后，把按钮文字改成当前工具，保持“按钮即当前工具”。"""
        for button in self._tool_groups:
            tools = button._group_tools  # type: ignore[attr-defined]
            active = tool in tools
            if active:
                action = self.tool_actions[tool]
                if button.defaultAction() is not action:
                    button.setDefaultAction(action)
                self._refresh_tool_group_tip(button)
            button.setChecked(active)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("浏览工具栏", self)
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(16, 16))
        self.addToolBar(toolbar)
        self.main_toolbar = toolbar

        # ---- 文件（纯图标，说明在 tooltip 里）----
        self._icon_only(toolbar, self.act_open)
        self._icon_only(toolbar, self.act_save)
        toolbar.addSeparator()

        # ---- 翻页：图标 + 页码框 ----
        prev_action = self._make_action("上一页", QStyle.StandardPixmap.SP_ArrowLeft, None, self.canvas.previous_page)
        next_action = self._make_action("下一页", QStyle.StandardPixmap.SP_ArrowRight, None, self.canvas.next_page)
        self._icon_only(toolbar, prev_action)
        self.page_spin = QSpinBox(self)
        self.page_spin.setRange(1, 1)
        self.page_spin.setFixedWidth(46)
        self.page_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.page_spin.setToolTip("当前页码（Ctrl+G 跳转）")
        self.page_spin.valueChanged.connect(self._on_page_spin_changed)
        toolbar.addWidget(self.page_spin)
        self._icon_only(toolbar, next_action)
        toolbar.addSeparator()

        # ---- 缩放 / 视图：各收成一个下拉按钮，标题即当前状态 ----
        self.zoom_button = self._make_menu_button("缩放")
        zoom_menu = self.zoom_button.menu()
        zoom_menu.addAction(self.act_zoom_in)
        zoom_menu.addAction(self.act_zoom_out)
        zoom_menu.addSeparator()
        zoom_menu.addAction(self.act_fit_width)
        zoom_menu.addAction(self.act_fit_page)
        zoom_menu.addAction(self.act_actual)
        toolbar.addWidget(self.zoom_button)

        # ---- 视图模式：三个并排的单选按钮（当前模式高亮）----
        # 之前收在一个下拉里，按钮只显示当前模式，另外两种藏起来了；
        # 只有三项，并排放反而一眼看清全部模式，切换也少一次点击。
        for action in (self.act_single, self.act_continuous, self.act_two_page):
            toolbar.addAction(action)
            mode_button = toolbar.widgetForAction(action)
            if isinstance(mode_button, QToolButton):
                mode_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
                mode_button.setAutoRaise(True)
        # 幻灯片是"动作"不是"视图模式"，混进上面这个下拉里会让菜单变成杂物筐，
        # 单独做成工具栏按钮（图标 + 文字，一眼看得出是播放）
        toolbar.addAction(self.act_slideshow)
        toolbar.addSeparator()

        self._icon_only(toolbar, self.act_undo)
        self._icon_only(toolbar, self.act_redo)
        toolbar.addSeparator()

        # ---- 批注工具：同类合并成下拉按钮，一行放得下全部功能 ----
        toolbar.addAction(self.tool_actions[TOOL_PAN])
        toolbar.addAction(self.tool_actions[TOOL_SELECT])
        toolbar.addWidget(
            self._make_tool_group("文本批注", (TOOL_TEXT, TOOL_EDIT_TEXT),
                                  "文本：点页面输入；编辑内容：改 PDF 原有文字")
        )
        toolbar.addWidget(
            self._make_tool_group("形状批注", (TOOL_RECT, TOOL_CIRCLE, TOOL_LINE, TOOL_ARROW),
                                  "按住左键拖动绘制")
        )
        toolbar.addWidget(
            self._make_tool_group("手绘与擦除", (TOOL_INK, TOOL_ERASER),
                                  "自由手绘 / 擦除本工具添加的批注")
        )

        toolbar.addSeparator()
        # ---- 批注样式：色块 + 线宽 + 字号。
        # 只有数字没有文字用户看不懂（"2 和 14 是什么"），所以线宽/字号各带一个
        # 小字标签；色块本身就是颜色预览，说明放在 tooltip 里。
        self.color_button = dialogs.ColorButton(self._annot_color, self, compact=True)
        self.color_button.setToolTip("批注 / 画笔颜色：点击更换")
        # ColorButton 自己会弹出一次选色框；这里只接收结果，不要再连 clicked，
        # 否则同一次点击会依次弹出两个选色框
        self.color_button.color_changed.connect(self._on_color_changed)
        toolbar.addWidget(self.color_button)

        width_label = QLabel("线宽")
        width_label.setObjectName("toolbarLabel")
        toolbar.addWidget(width_label)
        # 线宽用带上下箭头的小数值输入框（支持小数，箭头每次 ±1，上限 50）
        self.width_spin = WidthSpinBox(self)
        self.width_spin.setRange(0.1, 50.0)
        self.width_spin.setDecimals(1)
        self.width_spin.setSingleStep(1.0)
        self.width_spin.setValue(self._annot_width)
        self.width_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.width_spin.setToolTip("批注线宽：形状描边、手绘线的粗细（0.1 - 50，单位：点）")
        self.width_spin.setFixedWidth(64)
        self.width_spin.valueChanged.connect(self._on_width_changed)
        toolbar.addWidget(self.width_spin)

        font_label = QLabel("字号")
        font_label.setObjectName("toolbarLabel")
        toolbar.addWidget(font_label)
        self.font_spin = QSpinBox(self)
        self.font_spin.setRange(8, 96)
        self.font_spin.setValue(int(self._annot_font_size))
        self.font_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.font_spin.setToolTip("文本批注字号（单位：点 / pt）")
        self.font_spin.setFixedWidth(46)
        self.font_spin.valueChanged.connect(self._on_font_size_changed)
        toolbar.addWidget(self.font_spin)

        self._refresh_zoom_button()

    def _build_find_bar(self) -> None:
        """顶部第二行查找栏：默认隐藏，Ctrl+F 显示。"""
        bar = QToolBar("查找栏", self)
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBarBreak()
        self.addToolBar(bar)
        self.find_bar = bar

        self.find_edit = SearchLineEdit(bar)
        self.find_edit.setPlaceholderText("输入要查找的文字…")
        self.find_edit.setClearButtonEnabled(True)
        self.find_edit.setFixedWidth(260)
        bar.addWidget(self.find_edit)

        self.act_find_prev = self._make_action("上一个", None, "Shift+F3", self._find_previous)
        self.act_find_next = self._make_action("下一个", None, "F3", self._find_next)
        bar.addAction(self.act_find_prev)
        bar.addAction(self.act_find_next)

        self.find_label = QLabel("")
        self.find_label.setMinimumWidth(140)
        bar.addWidget(self.find_label)

        self.find_close_action = self._make_action("关闭", None, None, self.hide_find_bar)
        bar.addAction(self.find_close_action)
        bar.setVisible(False)

        self._find_timer = QTimer(self)
        self._find_timer.setSingleShot(True)
        self._find_timer.setInterval(250)
        self._find_timer.timeout.connect(self._run_search)

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        self.lbl_path = QLabel("未打开文件")
        self.lbl_path.setMinimumWidth(220)
        self.lbl_path.setObjectName("statusLabel")
        bar.addWidget(self.lbl_path, 1)

        self.lbl_page = QLabel("页码 - / -")
        self.lbl_dpi = QLabel("DPI -")
        self.lbl_zoom = QLabel("缩放 100%")
        self.lbl_size = QLabel("大小 -")
        for label in (self.lbl_page, self.lbl_dpi, self.lbl_zoom, self.lbl_size):
            label.setMinimumWidth(92)
            label.setObjectName("statusLabel")
            bar.addPermanentWidget(self._status_separator())
            bar.addPermanentWidget(label)

        bar.showMessage("就绪", 4000)

    def _status_separator(self) -> QFrame:
        line = QFrame(self)
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Plain)
        line.setFixedHeight(14)
        line.setStyleSheet("color:#e3e8f0;")
        return line

    # ==================== 信号连接 ====================

    def _connect_signals(self) -> None:
        self.canvas.page_changed.connect(self._on_page_changed)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.canvas.status_message.connect(lambda msg: self.statusBar().showMessage(msg, 6000))
        self.canvas.annotation_requested.connect(self._on_annotation_requested)
        self.canvas.text_annotation_requested.connect(self._on_text_annotation)
        self.canvas.text_edit_requested.connect(self._on_text_edit)
        self.canvas.erase_requested.connect(self._on_erase)
        self.canvas.erase_started.connect(self._on_erase_started)
        self.canvas.erase_finished.connect(self._on_erase_finished)
        self.canvas.delete_annotations_requested.connect(self._on_delete_annotations)
        self.canvas.page_menu_requested.connect(self._show_canvas_page_menu)

        self.find_edit.textChanged.connect(self._on_find_text_changed)
        self.find_edit.next_requested.connect(self._find_next)
        self.find_edit.previous_requested.connect(self._find_previous)
        self.find_edit.escape_requested.connect(self.hide_find_bar)

        self.thumbnails.page_clicked.connect(self._on_thumbnail_clicked)
        self.thumbnails.reorder_requested.connect(self._on_reorder)
        self.thumbnails.context_requested.connect(self._show_thumbnail_menu)
        self.thumbnails.status_message.connect(lambda msg: self.statusBar().showMessage(msg, 6000))
        self.thumbnails.selection_changed.connect(self._on_thumb_selection_changed)

        self.doc.reset.connect(self._on_document_reset)
        self.doc.content_changed.connect(self._on_document_content_changed)
        self.doc.page_content_changed.connect(self._on_page_content_changed)
        self.doc.modified_changed.connect(lambda _m: self._refresh_document_ui())

        self.annot.changed.connect(self._on_annotation_changed)
        self.annot.undo_state_changed.connect(self._update_undo_actions)

    # ==================== 打开 / 保存 ====================

    def open_dialog(self) -> None:
        start = self.settings.last_directory
        name, _ = QFileDialog.getOpenFileName(self, "打开 PDF", start, "PDF 文件 (*.pdf);;所有文件 (*)")
        if name:
            self.open_path(Path(name))

    def open_path(self, path: Path) -> None:
        path = Path(path)
        if not self._confirm_discard_changes():
            return
        self._close_slideshow()
        password: Optional[str] = None
        while True:
            try:
                self.doc.open(path, password)
                break
            except Exception as exc:
                from ..core.errors import PdfPasswordInvalid, PdfPasswordRequired

                if isinstance(exc, PdfPasswordRequired):
                    ok, value = dialogs.ask_password(self, path.name)
                    if not ok:
                        return
                    password = value
                    continue
                if isinstance(exc, PdfPasswordInvalid):
                    ok, value = dialogs.ask_password(self, path.name, "密码不正确，请重试。")
                    if not ok:
                        return
                    password = value
                    continue
                dialogs.show_error(self, exc)
                return

        self.settings.add_recent(path)
        self.settings.last_directory = str(path.parent)
        self._rebuild_recent_menu()
        self._after_open()
        self.statusBar().showMessage(f"已打开 {path.name}（{self.doc.page_count} 页）", 6000)

    def _after_open(self) -> None:
        self._reset_find_state()
        self.thumbnails.set_document(self.doc)
        self.canvas.set_document(self.doc)
        self.canvas.goto_page(0)
        self.thumbnails.set_current_page(0)
        self._refresh_document_ui()
        self._schedule_find_refresh()

    def _confirm_discard_changes(self) -> bool:
        if not self.doc.is_open or not self.doc.modified:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("有未保存的修改")
        box.setText("当前文档有未保存的修改。")
        box.setInformativeText("是否保存后再继续？")
        save_button = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        discard_button = box.addButton("不保存", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is save_button:
            return self.save()
        return box.clickedButton() is discard_button

    def save(self) -> bool:
        if not self.doc.is_open:
            return False
        if not self.doc.modified:
            self.statusBar().showMessage("当前文档没有需要保存的修改", 4000)
            return True
        if self.doc.path is None:
            return self.save_as()

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("保存修改")
        box.setText("默认建议另存为新文件，避免破坏原 PDF。")
        save_as_button = box.addButton("另存为…", QMessageBox.ButtonRole.AcceptRole)
        overwrite_button = box.addButton("覆盖原文件", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save_as_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_as_button:
            return self.save_as()
        if clicked is overwrite_button:
            if not dialogs.confirm(
                self,
                "确认覆盖原文件？",
                "覆盖后将无法恢复原文件。建议先备份。",
                "覆盖原文件",
                "取消",
            ):
                return False
            return self._save_to(self.doc.path, check_overwrite=False)
        return False

    def save_as(self) -> bool:
        if not self.doc.is_open:
            return False
        source = self.doc.path
        if source is not None:
            default = str(source.with_name(f"{source.stem}_已编辑.pdf"))
        else:
            default = str(Path(self.settings.last_directory) / "未命名.pdf")
        name, _ = QFileDialog.getSaveFileName(self, "另存为 PDF", default, "PDF 文件 (*.pdf)")
        if not name:
            return False
        target = Path(name)
        if target.suffix.lower() != ".pdf":
            target = target.with_suffix(".pdf")
        return self._save_to(target, check_overwrite=True)

    def _save_to(self, target: Path, check_overwrite: bool) -> bool:
        if check_overwrite and target.exists():
            if not dialogs.confirm(self, "目标文件已存在", f"是否覆盖：{target.name}？", "覆盖", "取消"):
                return False
        try:
            self.canvas.cancel_requests()
            self.thumbnails.cancel_requests()
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.doc.save(target)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return False

        self.settings.last_directory = str(target.parent)
        self.settings.add_recent(target)
        self._rebuild_recent_menu()
        self._refresh_document_ui()
        self.canvas.refresh_layout()
        self.thumbnails.refresh_after_structure_change()
        self.statusBar().showMessage(f"已保存：{target}", 6000)
        return True

    # ==================== 视图 / 状态 ====================

    def set_view_mode(self, mode: str) -> None:
        self.canvas.set_view_mode(mode)
        self.act_single.setChecked(mode == MODE_SINGLE)
        self.act_continuous.setChecked(mode == MODE_CONTINUOUS)
        self.act_two_page.setChecked(mode == MODE_TWO_PAGE)
        self._on_page_changed(self.canvas.current_page)

    def goto_page_dialog(self) -> None:
        if not self.doc.is_open:
            return
        page = dialogs.ask_goto_page(self, self.canvas.current_page, self.doc.page_count)
        if page is not None:
            self.canvas.goto_page(page)

    # ==================== 全文搜索 ====================

    def _cancel_find_task(self) -> None:
        task = self._find_task
        self._find_task = None
        if task is not None:
            task.cancel()

    def _reset_find_state(self) -> None:
        self._find_generation += 1
        self._cancel_find_task()
        self._find_hits = []
        self._find_index = -1
        self._find_truncated = False
        self._find_timer.stop()
        if hasattr(self, "find_label"):
            self.find_label.setText("")
        if hasattr(self, "canvas"):
            self.canvas.set_search_hits([], -1)

    def show_find_bar(self) -> None:
        if not self.doc.is_open:
            self.statusBar().showMessage("请先打开 PDF 再查找", 3000)
            return
        self.find_bar.show()
        self.find_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.find_edit.selectAll()
        if self.find_edit.text().strip() and not self._find_hits and self._find_task is None:
            self._run_search()

    def hide_find_bar(self) -> None:
        self.find_bar.hide()
        self._reset_find_state()
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_find_text_changed(self, _text: str) -> None:
        # 查询词一变，旧结果和还在跑的旧搜索都立即作废，避免旧命中短暂闪回
        self._reset_find_state()
        if self.find_edit.text().strip() and self.find_bar.isVisible():
            self._find_timer.start()

    def _run_search(self) -> None:
        self._find_timer.stop()
        query = self.find_edit.text().strip()
        if not self.doc.is_open or not query or not self.find_bar.isVisible():
            self._reset_find_state()
            return
        # 先作废旧搜索，再把查找放到后台线程：几百页的文档逐页 search_for
        # 放在主线程会把界面卡住，输入过程中每改一个字都会顿一下
        self._reset_find_state()
        generation = self._find_generation
        try:
            source = self.doc.render_source()
        except Exception as exc:
            self.find_label.setText("查找失败")
            self.statusBar().showMessage(f"查找失败：{exc}", 5000)
            return
        self.find_label.setText("查找中…")
        task = self.jobs.start(search_document, source, query, self.FIND_RESULT_LIMIT)
        self._find_task = task
        task.signals.finished.connect(
            lambda result, g=generation: self._on_search_finished(g, result)
        )
        task.signals.failed.connect(
            lambda message, g=generation: self._on_search_failed(g, message)
        )

    def _on_search_finished(self, generation: int, result) -> None:
        if generation != self._find_generation or not self.doc.is_open:
            return
        self._find_task = None
        hits, truncated = result if isinstance(result, tuple) else (result, False)
        self._find_hits = list(hits or [])
        self._find_truncated = bool(truncated)
        if not self._find_hits:
            self._find_index = -1
            self.canvas.set_search_hits([], -1)
            self.find_label.setText("未找到")
            return
        current = self.canvas.current_page
        self._find_index = 0
        for index, (page_index, _rect) in enumerate(self._find_hits):
            if page_index >= current:
                self._find_index = index
                break
        # 只在搜索结果变化时把整份命中的高亮交给画布；上下跳转仅改当前序号，
        # 不用每次都重新复制/分组最多 2000 条命中
        self.canvas.set_search_hits(self._find_hits, self._find_index)
        self._show_find_hit()

    def _on_search_failed(self, generation: int, message: str) -> None:
        if generation != self._find_generation:
            return
        self._find_task = None
        if "取消" in message or "Cancelled" in message:
            return
        self.find_label.setText("查找失败")
        self.statusBar().showMessage(f"查找失败：{message}", 5000)

    def _schedule_find_refresh(self) -> None:
        """页面内容变化后刷新搜索结果：用去抖合并整册操作（如批量加页码/水印）。"""
        if self.find_bar.isVisible() and self.find_edit.text().strip():
            self._find_timer.start()

    def _find_next(self) -> None:
        if not self.find_bar.isVisible():
            self.show_find_bar()
            return
        if not self._find_hits:
            if self._find_task is None and self.find_edit.text().strip():
                self._run_search()
            return
        self._find_index = (self._find_index + 1) % len(self._find_hits)
        self._show_find_hit()

    def _find_previous(self) -> None:
        if not self.find_bar.isVisible():
            self.show_find_bar()
            return
        if not self._find_hits:
            if self._find_task is None and self.find_edit.text().strip():
                self._run_search()
            return
        self._find_index = (self._find_index - 1) % len(self._find_hits)
        self._show_find_hit()

    def _show_find_hit(self) -> None:
        if not (0 <= self._find_index < len(self._find_hits)):
            return
        page, rect = self._find_hits[self._find_index]
        self.canvas.show_search_hit(page, rect, self._find_index)
        suffix = f"（仅显示前 {self.FIND_RESULT_LIMIT} 处）" if self._find_truncated else ""
        self.find_label.setText(f"{self._find_index + 1}/{len(self._find_hits)}{suffix}")

    # ==================== 幻灯片播放 ====================

    def start_slideshow(self) -> None:
        if not self.doc.is_open:
            return
        if self._slideshow is not None:
            self._slideshow.raise_()
            self._slideshow.activateWindow()
            return
        # 不再弹"播放前设置"窗口：直接按"设置"菜单里记住的偏好从当前页开播，
        # 播放中随时可在顶部工具栏改
        page = self.canvas.current_page

        if self._slide_render is None:
            self._slide_render = RenderService(self)
        window = SlideShowWindow(
            self.doc,
            self._slide_render,
            page,
            self._slide_autoplay,
            self._slide_interval,
            self._slide_spread,
            parent=None,
        )
        window.closed.connect(self._on_slideshow_closed)
        window.page_changed.connect(self._on_slideshow_page_changed)
        window.settings_changed.connect(self._on_slideshow_settings_changed)
        self._slideshow = window
        window.start(page)
        mode = "双页并排" if self._slide_spread else "单页"
        self.statusBar().showMessage(
            f"幻灯片播放中（{mode}）：← → 翻页，P 自动播放，右键可开画笔批注，Esc 退出",
            4000,
        )

    def slideshow_settings_dialog(self) -> None:
        """“设置”菜单里的幻灯片播放设置：改完立即保存，播放中也立即生效。"""
        values = dialogs.ask_slideshow_settings(
            self, self._slide_interval, self._slide_spread, self._slide_autoplay
        )
        if values is None:
            return
        spread, autoplay, interval = values
        self._on_slideshow_settings_changed(spread, autoplay, interval)
        window = self._slideshow
        if window is not None:
            window.set_spread(spread)
            window.set_autoplay(autoplay)
            window.set_interval(interval)
        self.statusBar().showMessage("幻灯片播放设置已保存（播放中会立即生效）", 3000)

    def _on_slideshow_settings_changed(self, spread: bool, autoplay: bool, interval: float) -> None:
        # 播放窗口里改了显示方式 / 自动播放 / 间隔：随时写回配置，
        # 下次播放（或下次启动应用）沿用
        self._slide_spread = bool(spread)
        self._slide_autoplay = bool(autoplay)
        self._slide_interval = max(1.0, float(interval))
        self.settings.set_value("slide_spread", self._slide_spread)
        self.settings.set_value("slide_autoplay", self._slide_autoplay)
        self.settings.set_value("slide_interval", self._slide_interval)

    def _on_slideshow_page_changed(self, page: int) -> None:
        # 播放时同步主界面当前页（页码框与缩略图由 _on_page_changed 一并刷新），
        # 退出播放后就停留在最后看到的那一页
        self.canvas.goto_page(page)

    def _on_slideshow_closed(self) -> None:
        window = self._slideshow
        if window is not None:
            self._on_slideshow_settings_changed(
                window.spread, window.autoplay, window.interval
            )
        self._slideshow = None
        if self._slide_render is not None:
            self._slide_render.cancel_all()
        self.activateWindow()
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self.statusBar().showMessage("已退出幻灯片播放", 3000)

    def _close_slideshow(self) -> None:
        """强制退出播放（切换文档或关闭主窗口时调用）。"""
        window = self._slideshow
        if window is not None:
            window.stop()

    def toggle_sidebar(self, checked: bool) -> None:
        self.thumbnails.setVisible(checked)

    def toggle_memory_saver(self, checked: bool) -> None:
        self.settings.memory_saver = checked
        self._apply_memory_saver(checked)

    def _apply_memory_saver(self, enabled: bool) -> None:
        self.act_memory_saver.setChecked(enabled)
        self.canvas.set_memory_saver(enabled)
        self.thumbnails.set_memory_saver(enabled)
        self.statusBar().showMessage("已开启内存节省模式" if enabled else "已关闭内存节省模式", 3000)

    def _on_page_spin_changed(self, value: int) -> None:
        if self._syncing_page or not self.doc.is_open:
            return
        self.canvas.goto_page(value - 1)

    def _on_page_changed(self, page: int) -> None:
        self._syncing_page = True
        try:
            self.page_spin.setValue(page + 1)
        finally:
            self._syncing_page = False
        self.thumbnails.set_current_page(page)
        self._update_status_labels()

    def _on_thumbnail_clicked(self, page: int) -> None:
        self.canvas.goto_page(page)

    def _on_zoom_changed(self, _zoom: float) -> None:
        self._update_status_labels()
        self._refresh_zoom_button()

    def _on_thumb_selection_changed(self) -> None:
        count = len(self.thumbnails.selected_pages())
        if count > 1:
            self.statusBar().showMessage(f"已选中 {count} 页", 4000)

    def _update_status_labels(self) -> None:
        if not self.doc.is_open:
            _set_label(self.lbl_page, "页码 - / -")
            _set_label(self.lbl_zoom, "缩放 -")
            _set_label(self.lbl_dpi, "DPI -")
            _set_label(self.lbl_size, "大小 -")
            _set_label(self.lbl_path, "未打开文件")
            if self.lbl_path.toolTip():
                self.lbl_path.setToolTip("")
            return
        current = self.canvas.current_page + 1
        total = self.doc.page_count
        _set_label(self.lbl_page, f"页码 {current} / {total}")
        _set_label(self.lbl_zoom, f"缩放 {self.canvas.zoom * 100:.0f}%")
        _set_label(self.lbl_dpi, f"{self.canvas.dpi:.0f} DPI")
        # 文件大小要 stat 磁盘；同一个文件不必每帧都取一次
        if self._status_size_path != self.doc.path:
            self._status_size_path = self.doc.path
            self._status_size_text = _format_size(self.doc.file_size)
        _set_label(self.lbl_size, f"大小 {self._status_size_text}")
        _set_label(self.lbl_path, self.doc.display_name)
        tip = str(self.doc.path)
        if self.lbl_path.toolTip() != tip:
            self.lbl_path.setToolTip(tip)

    def _refresh_document_ui(self) -> None:
        has_doc = self.doc.is_open
        self._syncing_page = True
        try:
            self.page_spin.setRange(1, max(1, self.doc.page_count))
            self.page_spin.setValue(self.canvas.current_page + 1 if has_doc else 1)
        finally:
            self._syncing_page = False
        self._update_status_labels()
        self._update_undo_actions()

        name = self.doc.display_name if has_doc else "未打开文件"
        mark = "*" if has_doc and self.doc.modified else ""
        self.setWindowTitle(f"{mark}{name} - {APP_NAME}")

        doc_actions = [
            self.act_save,
            self.act_save_as,
            self.act_export_images,
            self.act_export_text,
            self.act_find,
            self.act_print,
            self.act_goto,
            self.act_delete_pages,
            self.act_rotate_left,
            self.act_rotate_180,
            self.act_rotate_right,
            self.act_insert_blank_before,
            self.act_insert_blank_after,
            self.act_insert_pdf,
            self.act_extract,
            self.act_watermark,
            self.act_page_numbers,
            self.act_metadata,
            self.act_single,
            self.act_continuous,
            self.act_two_page,
            self.act_zoom_in,
            self.act_zoom_out,
            self.act_fit_width,
            self.act_fit_page,
            self.act_actual,
            self.act_slideshow,
        ]
        for action in doc_actions:
            action.setEnabled(has_doc)
        for action in self.tool_actions.values():
            action.setEnabled(has_doc)
        self.act_save.setEnabled(has_doc and self.doc.modified)

    def _update_undo_actions(self) -> None:
        self.act_undo.setEnabled(self.annot.can_undo)
        self.act_redo.setEnabled(self.annot.can_redo)

    # ==================== 文档变化 ====================

    def _on_document_reset(self) -> None:
        self.canvas.refresh_layout()
        self.thumbnails.refresh_after_structure_change()
        self.canvas.goto_page(min(self.canvas.current_page, max(0, self.doc.page_count - 1)))
        self.thumbnails.set_current_page(self.canvas.current_page)
        self._refresh_document_ui()
        self._reset_find_state()
        self._schedule_find_refresh()

    def _on_document_content_changed(self) -> None:
        self.canvas.refresh_layout()
        self.thumbnails.refresh_after_structure_change()
        self._refresh_document_ui()
        self._schedule_find_refresh()

    def _on_page_content_changed(self, page: int) -> None:
        self.canvas.invalidate_page(page)
        self.thumbnails.invalidate_page(page)
        self._refresh_document_ui()
        self._schedule_find_refresh()

    def _on_annotation_changed(self, page: int) -> None:
        if self._erasing:
            # 拖动擦除期间画布用局部补丁即时显示效果，不做整页重渲染；
            # 缩略图、状态栏与最终整页刷新留到松手后统一执行
            self._erase_pages.add(page)
            return
        self.canvas.invalidate_page(page)
        self.thumbnails.invalidate_page(page)
        self._refresh_document_ui()
        self._update_undo_actions()

    def _on_erase_started(self) -> None:
        self._erasing = True
        self._erase_pages.clear()
        self.annot.begin_batch()

    def _on_erase_finished(self) -> None:
        self._erasing = False
        self.annot.end_batch()
        for page in sorted(self._erase_pages):
            self.thumbnails.invalidate_page(page)
        if self._erase_pages:
            self._refresh_document_ui()
            self._update_undo_actions()
        self._erase_pages.clear()

    # ==================== 页面操作 ====================

    def _target_pages(self) -> list[int]:
        pages = self.thumbnails.selected_pages()
        if not pages and self.doc.is_open:
            pages = [self.canvas.current_page]
        return pages

    def delete_pages(self) -> None:
        if not self.doc.is_open:
            return
        pages = self._target_pages()
        if not pages:
            return
        preview = format_page_range(pages, self.doc.page_count)
        if not dialogs.confirm(
            self,
            f"删除第 {preview} 页？",
            "页面删除属于破坏性修改，保存时建议另存为新文件。",
            "删除",
            "取消",
        ):
            return
        try:
            removed = self.doc.delete_pages(pages)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        target = min(pages[0], max(0, self.doc.page_count - 1))
        self.canvas.goto_page(target)
        self.thumbnails.set_current_page(target)
        self.statusBar().showMessage(f"已删除 {removed} 页，请记得保存", 6000)

    def rotate_pages(self, delta: int) -> None:
        if not self.doc.is_open:
            return
        pages = self._target_pages()
        if not pages:
            return
        try:
            count = self.doc.rotate_pages(pages, delta)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.statusBar().showMessage(f"已旋转 {count} 页，请记得保存", 6000)

    def insert_blank(self, before: bool) -> None:
        if not self.doc.is_open:
            return
        index = self.canvas.current_page if before else self.canvas.current_page + 1
        try:
            self.doc.insert_blank_page(index)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.canvas.goto_page(index)
        self.thumbnails.set_current_page(index)
        self.statusBar().showMessage("已插入 A4 空白页，请记得保存", 6000)

    def insert_pdf(self) -> None:
        if not self.doc.is_open:
            return
        name, _ = QFileDialog.getOpenFileName(
            self, "选择要插入的 PDF", self.settings.last_directory, "PDF 文件 (*.pdf)"
        )
        if not name:
            return
        index = self.canvas.current_page + 1
        try:
            added = self.doc.insert_pdf(Path(name), index)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.canvas.goto_page(index)
        self.statusBar().showMessage(f"已插入 {added} 页，请记得保存", 6000)

    def extract_selected(self) -> None:
        if not self.doc.is_open:
            return
        pages = self._target_pages()
        if not pages:
            return
        default = str(Path(self.settings.last_directory) / f"{self.doc.path.stem}_提取.pdf")
        name, _ = QFileDialog.getSaveFileName(self, "提取页面另存为", default, "PDF 文件 (*.pdf)")
        if not name:
            return
        try:
            source = self.doc.render_source()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self._run_job(
            extract_pages,
            dict(source=source, pages=pages, out_path=Path(name)),
            "正在提取页面…",
            lambda path: self.statusBar().showMessage(f"已提取到：{path}", 8000),
        )

    # ==================== 批注 ====================

    def set_tool(self, tool: str) -> None:
        self.canvas.set_tool(tool)
        action = self.tool_actions.get(tool)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self._sync_tool_groups(tool)
        if tool == TOOL_ERASER:
            self.statusBar().showMessage("橡皮擦只会删除本工具添加的批注", 5000)
        elif tool == TOOL_EDIT_TEXT:
            self.statusBar().showMessage(
                "已标出本页可修改的文字框，点击方框改写；扫描件和图片无法编辑", 6000
            )

    def _on_color_changed(self, color: QColor) -> None:
        """色块选好颜色后同步给全部批注工具（含手绘画笔），只弹一次选色框。"""
        self._annot_color = QColor(color)
        self._apply_annotation_style()

    def _on_width_changed(self, value: float) -> None:
        self._annot_width = float(value)
        self._apply_annotation_style()

    def _on_font_size_changed(self, value: int) -> None:
        self._annot_font_size = float(value)
        self._apply_annotation_style()

    def _apply_annotation_style(self) -> None:
        self.canvas.set_annotation_style(self._annot_color, self._annot_width, self._annot_font_size)

    def ask_font_size(self) -> None:
        value, ok = QInputDialog.getInt(self, "批注字号", "字号（pt）：", int(self._annot_font_size), 8, 96)
        if ok:
            self._annot_font_size = float(value)
            self.font_spin.setValue(value)

    def _on_annotation_requested(self, spec_dict: dict) -> None:
        spec = AnnotationSpec(
            kind=spec_dict["kind"],
            page=spec_dict["page"],
            color=tuple(spec_dict.get("color") or (0.85, 0.2, 0.2)),
            width=float(spec_dict.get("width", 2.0)),
            rect=spec_dict.get("rect"),
            points=[tuple(p) for p in spec_dict.get("points") or []],
            strokes=[[tuple(p) for p in s] for s in spec_dict.get("strokes") or []],
            font_size=float(spec_dict.get("font_size", self._annot_font_size)),
        )
        try:
            self.annot.add(spec)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.statusBar().showMessage("已添加批注，保存后写入 PDF 注释图层", 4000)

    def _on_text_annotation(self, page: int, point: tuple[float, float]) -> None:
        text, ok = QInputDialog.getMultiLineText(self, "文本批注", "请输入批注内容：")
        if not ok or not text.strip():
            return
        rect = make_text_rect(point, text, self._annot_font_size)
        spec = AnnotationSpec(
            kind="text",
            page=page,
            color=(self._annot_color.redF(), self._annot_color.greenF(), self._annot_color.blueF()),
            width=self._annot_width,
            rect=rect,
            text=text,
            font_size=self._annot_font_size,
        )
        try:
            self.annot.add(spec)
        except Exception as exc:
            dialogs.show_error(self, exc)

    def _on_text_edit(self, page: int, point: tuple[float, float]) -> None:
        if not self.doc.is_open:
            return
        # 用画布缓存的方框做命中判断，保证点击的就是屏幕上看到的那个框
        order = self.canvas.edit_span_at(page, point)
        span = self.canvas.edit_span(page, order) if order is not None else None
        if span is None:
            self.statusBar().showMessage(
                "此位置没有可编辑的文字（扫描件或图片需要 OCR，当前版本不支持）", 6000
            )
            return

        try:
            pdf_page = self.doc.load_page(page)
            choice = resolve_font(self.doc, pdf_page, span, span.text)
            font_hint = choice.label
        except Exception:
            font_hint = ""

        new_text = dialogs.ask_text_edit(self, span, font_hint)
        if new_text is None or new_text == span.text:
            return

        try:
            before = page_snapshot(self.doc.load_page(page))
            result = replace_span_text(self.doc, page, span, new_text)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return

        # 记入与批注/水印同一条撤销栈，Ctrl+Z 即可撤回这次改写
        self.annot.record_content_change(page, before, page_snapshot(self.doc.load_page(page)))
        self.canvas.invalidate_page(page)
        self.thumbnails.invalidate_page(page)
        self._refresh_document_ui()

        used = f"（字体：{result.font_label}）" if result.font_label else ""
        if result.overflow:
            self.statusBar().showMessage(
                f"文字已改写{used}；新文字明显更长，可能与相邻内容重叠（Ctrl+Z 可撤销）", 7000
            )
        else:
            self.statusBar().showMessage(
                f"文字已改写{used}，Ctrl+Z 可撤销；保存时默认另存为新文件", 5000
            )

    def _on_erase(self, page: int, points: list, radius: float) -> None:
        try:
            count = self.annot.erase_many(page, points, radius)
        except Exception as exc:
            self.statusBar().showMessage(f"擦除失败：{exc}", 5000)
            return
        if count:
            self.statusBar().showMessage(f"已擦除 {count} 处批注内容（Ctrl+Z 可撤销）", 2500)

    def _on_delete_annotations(self, page: int, xrefs: list[int]) -> None:
        removed = 0
        for xref in xrefs:
            try:
                if self.annot.delete(page, xref):
                    removed += 1
            except Exception as exc:
                dialogs.show_error(self, exc)
                return
        self.canvas.clear_annotation_selection()
        if removed:
            self.statusBar().showMessage(f"已删除 {removed} 个批注（Ctrl+Z 可撤销）", 4000)

    def undo_annotation(self) -> None:
        if self.annot.undo():
            self.statusBar().showMessage("已撤销上一步操作", 3000)

    def redo_annotation(self) -> None:
        if self.annot.redo():
            self.statusBar().showMessage("已重做上一步操作", 3000)

    # ==================== 缩略图右键菜单 ====================

    def _show_thumbnail_menu(self, row: int, global_pos: QPoint) -> None:
        if not self.doc.is_open:
            return
        if row >= 0 and row not in self.thumbnails.selected_pages():
            self.thumbnails.select_pages([row])
        self._syncing_page = True
        try:
            if row >= 0:
                self.page_spin.setValue(row + 1)
        finally:
            self._syncing_page = False
        if row >= 0:
            self.canvas.goto_page(row)

        menu = QMenu(self)
        style_menus(menu)
        menu.addAction(self.act_delete_pages)
        menu.addSeparator()
        menu.addAction(self.act_rotate_left)
        menu.addAction(self.act_rotate_180)
        menu.addAction(self.act_rotate_right)
        menu.addSeparator()
        menu.addAction(self.act_insert_blank_before)
        menu.addAction(self.act_insert_blank_after)
        menu.addAction(self.act_insert_pdf)
        menu.addSeparator()
        menu.addAction(self.act_extract)
        menu.exec(global_pos)

    @staticmethod
    def _parse_copy_dpi(value) -> int:
        try:
            dpi = int(float(value or 200))
        except (TypeError, ValueError):
            dpi = 200
        return max(72, min(600, dpi))

    def _copy_mode_text(self) -> str:
        return "原图无损" if self._copy_page_original else f"{self._copy_page_dpi} DPI"

    def _show_canvas_page_menu(self, page: int, global_pos: QPoint) -> None:
        """拖动 / 选择工具下右键页面：提供「复制当前页到剪贴板」。"""
        if not self.doc.is_open:
            return
        menu = QMenu(self)
        style_menus(menu)
        copy_action = menu.addAction(f"复制当前页到剪贴板（{self._copy_mode_text()}）")
        copy_action.setToolTip("把这一页复制成图片到剪贴板，可直接粘贴到聊天或文档里")
        copy_action.triggered.connect(lambda _checked=False, p=page: self.copy_page_to_clipboard(p))
        menu.exec(global_pos)

    def copy_page_settings_dialog(self) -> None:
        values = dialogs.ask_copy_page_settings(self, self._copy_page_dpi, self._copy_page_original)
        if values is None:
            return
        original, dpi = values
        self._copy_page_original = bool(original)
        self._copy_page_dpi = self._parse_copy_dpi(dpi)
        self.settings.set_value("copy_page_original", self._copy_page_original)
        self.settings.set_value("copy_page_dpi", self._copy_page_dpi)
        self.statusBar().showMessage(f"复制页面设置已保存（{self._copy_mode_text()}）", 3000)

    @staticmethod
    def _full_page_image_xref(page) -> Optional[int]:
        """整页只有一张铺满页面的图片时返回其 xref，否则返回 None。"""
        images = page.get_images(full=True)
        if len(images) != 1 or images[0][1]:
            return None
        if "cmyk" in str(images[0][5]).lower():
            return None
        xref = images[0][0]
        rects = page.get_image_rects(xref)
        if not rects:
            return None
        page_area = abs(page.rect)
        # 扫描页常有细小页边距，图片覆盖 90% 以上即视为整页图
        return xref if max(abs(rect) for rect in rects) >= page_area * 0.90 else None

    def _clipboard_page_image(self, pdf, page_index: int) -> tuple[QImage, str]:
        page = pdf.load_page(page_index)
        if self._copy_page_original:
            xref = self._full_page_image_xref(page)
            if xref is not None:
                image = QImage.fromData(pdf.extract_image(xref).get("image", b""))
                if not image.isNull():
                    return image, "原图无损"
        # 矢量页 / 多图排版 / 无法直接解码的图片：按设定 DPI 渲染
        zoom = self._copy_page_dpi / 72.0
        pix = page.get_pixmap(
            matrix=fitz.Matrix(zoom, zoom), alpha=False, colorspace=fitz.csRGB, annots=True
        )
        image = QImage(
            pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
        ).copy()
        if self._copy_page_original:
            return image, f"该页不是整页图片，已按 {self._copy_page_dpi} DPI 渲染"
        return image, f"{self._copy_page_dpi} DPI"

    def copy_page_to_clipboard(self, page: int) -> None:
        """按设置渲染指定页并放入系统剪贴板。"""
        if not self.doc.is_open:
            return
        try:
            with open_source_document(self.doc.render_source()) as pdf:
                if not (0 <= page < pdf.page_count):
                    return
                image, note = self._clipboard_page_image(pdf, page)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        QApplication.clipboard().setPixmap(QPixmap.fromImage(image))
        self.statusBar().showMessage(f"已将第 {page + 1} 页复制到剪贴板（{note}）", 5000)

    def _on_reorder(self, source: int, target: int) -> None:
        if not self.doc.is_open:
            return
        index = target - 1 if target > source else target
        index = max(0, min(index, self.doc.page_count - 1))
        if index == source:
            return
        try:
            if not self.doc.move_page(source, index):
                return
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.canvas.goto_page(index)
        self.thumbnails.set_current_page(index)
        self.statusBar().showMessage(f"已移动第 {source + 1} 页到第 {index + 1} 页，请记得保存", 6000)

    # ==================== 文件工具 ====================

    def export_images(self) -> None:
        if not self.doc.is_open:
            return
        dialog = dialogs.ExportImagesDialog(
            self,
            self.doc.page_count,
            self.canvas.current_page,
            self.settings.last_directory,
            self.doc.path.stem if self.doc.path else "page",
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.options()
        try:
            source = self.doc.render_source()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.settings.last_directory = str(options["out_dir"])
        self._run_job(
            export_pages_to_images,
            dict(
                source=source,
                pages=options["pages"],
                out_dir=options["out_dir"],
                fmt=options["fmt"],
                dpi=options["dpi"],
                base_name=options["base_name"],
            ),
            "正在导出图片…",
            lambda paths: dialogs.show_info(self, f"已导出 {len(paths)} 张图片", str(options["out_dir"])),
        )

    def export_text_file(self) -> None:
        """把当前 PDF 的文字层导出为 txt（扫描页需先 OCR）。"""
        if not self.doc.is_open:
            return
        source_path = self.doc.path
        if source_path is not None:
            default = str(source_path.with_name(f"{source_path.stem}_文本.txt"))
        else:
            default = str(Path(self.settings.last_directory) / "导出的文本.txt")
        dialog = dialogs.ExportTextDialog(self, self.doc.page_count, default)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.options()
        try:
            source = self.doc.render_source()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.settings.last_directory = str(options["out_path"].parent)
        self._run_job(
            export_document_text,
            dict(
                source=source,
                pages=options["pages"],
                out_path=options["out_path"],
                page_headings=options["page_headings"],
            ),
            "正在导出文本…",
            lambda path: dialogs.show_info(self, "文本已导出", str(path)),
        )

    def images_to_pdf(self) -> None:
        dialog = dialogs.ImageToPdfDialog(self, self.settings.last_directory)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.options()
        self.settings.last_directory = str(options["out_path"].parent)
        self._run_job(
            op_images_to_pdf,
            dict(
                image_paths=options["images"],
                out_path=options["out_path"],
                fixed_a4=options["fixed_a4"],
            ),
            "正在生成 PDF…",
            lambda path: self.statusBar().showMessage(f"已生成：{path}", 8000),
        )

    def ocr_translate(self) -> None:
        """OCR 识别翻译入口：默认拿当前文档做源，也可在对话框里另选 PDF。"""
        if not self.doc.is_open:
            dialogs.show_warning(self, "请先打开一个 PDF", "打开 PDF 后即可使用「OCR 识别翻译」。")
            return
        if self._ocr_dialog is not None:
            # 已有窗口：先激活，别再生成一次源快照/临时文件
            self._ocr_dialog.raise_()
            self._ocr_dialog.activateWindow()
            return
        try:
            source = self.doc.render_source()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        # render_source() 返回的是 RenderSource 快照，普通情况下带 path；
        # 只有临时副本也写不出来时才只剩内存字节，这里兜底落成临时 PDF。
        path = source.path
        temp_path: Path | None = None
        if path is None:
            try:
                fd, name = tempfile.mkstemp(prefix="pdftool_ocr_src_", suffix=".pdf")
                with os.fdopen(fd, "wb") as handle:
                    handle.write(source.data or b"")
                temp_path = Path(name)
                path = temp_path
            except OSError as exc:
                dialogs.show_error(self, exc)
                return
        try:
            dialog = OcrTranslateDialog(
                path, self.doc.page_count, self.settings, self.jobs, None
            )
        except Exception as exc:  # noqa: BLE001
            if temp_path is not None:
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            dialogs.show_error(self, exc)
            return

        # 独立窗口而不是模态对话框：翻译跑着的时候主界面还能继续翻页看 PDF
        dialog.setWindowFlag(Qt.WindowType.Window, True)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.finished.connect(lambda _code, d=dialog: self._forget_ocr_dialog(d))
        if temp_path is not None:
            def cleanup(_code=0, path_to_remove=temp_path) -> None:
                try:
                    path_to_remove.unlink()
                except OSError:
                    pass

            dialog.finished.connect(cleanup)
        self._ocr_dialog = dialog
        dialog.show()
        geometry = dialog.frameGeometry()
        geometry.moveCenter(self.frameGeometry().center())
        dialog.move(geometry.topLeft())
        dialog.raise_()
        dialog.activateWindow()

    def _forget_ocr_dialog(self, dialog) -> None:
        if self._ocr_dialog is dialog:
            self._ocr_dialog = None

    def merge_pdfs(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(
            self, "选择要合并的 PDF（按选择顺序）", self.settings.last_directory, "PDF 文件 (*.pdf)"
        )
        if len(names) < 2:
            if names:
                dialogs.show_warning(self, "至少选择两个 PDF 文件")
            return
        out_name, _ = QFileDialog.getSaveFileName(
            self, "合并后另存为", str(Path(self.settings.last_directory) / "合并结果.pdf"), "PDF 文件 (*.pdf)"
        )
        if not out_name:
            return
        paths = [Path(n) for n in names]
        self._run_job(
            op_merge_pdfs,
            dict(paths=paths, out_path=Path(out_name)),
            f"正在合并 {len(paths)} 个 PDF…",
            lambda path: self.statusBar().showMessage(f"合并完成：{path}", 8000),
        )

    def split_pdf(self) -> None:
        if not self.doc.is_open:
            return
        dialog = dialogs.SplitDialog(
            self,
            self.doc.page_count,
            self.settings.last_directory,
            self.doc.path.stem if self.doc.path else "split",
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.options()
        try:
            source = self.doc.render_source()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self.settings.last_directory = str(options["out_dir"])
        self._run_job(
            op_split_pdf,
            dict(
                source=source,
                groups=options["groups"],
                out_dir=options["out_dir"],
                base_name=options["base_name"],
            ),
            "正在拆分 PDF…",
            lambda paths: dialogs.show_info(self, f"已生成 {len(paths)} 个文件", str(options["out_dir"])),
        )

    def add_watermark(self) -> None:
        if not self.doc.is_open:
            return
        selected = self.thumbnails.selected_pages()
        page_index = self.canvas.current_page
        preview_image = None
        try:
            pix = self.doc.load_page(page_index).get_pixmap(
                dpi=72, alpha=False, colorspace=fitz.csRGB, annots=True
            )
            if pix.width > 0 and pix.height > 0:
                preview_image = QImage(
                    pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
                ).copy()
        except Exception:
            preview_image = None
        dialog = dialogs.WatermarkDialog(
            self,
            self.doc.page_count,
            page_index,
            len(selected),
            self.settings.last_directory,
            page_size=self.doc.page_size_pt(page_index),
            preview_image=preview_image,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.options()
        pages = dialog.pages(selected)
        try:
            changes = apply_watermark(self.doc, pages, options)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        if not changes:
            self.statusBar().showMessage("没有写入水印", 3000)
            return
        # 整次水印操作合并为一条撤销记录
        self.annot.begin_batch()
        try:
            for change in changes:
                self.annot.record_content_change(change.page, change.before, change.after)
        finally:
            self.annot.end_batch()
        self.statusBar().showMessage(
            f"已为 {len(changes)} 页添加水印（Ctrl+Z 可撤销），保存时建议另存为新文件", 8000
        )

    def add_page_numbers(self) -> None:
        if not self.doc.is_open:
            return
        selected = self.thumbnails.selected_pages()
        page_index = self.canvas.current_page
        dialog = dialogs.PageNumbersDialog(self, self.doc.page_count, page_index, len(selected))
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        options = dialog.options()
        pages = dialog.pages(selected)
        try:
            changes = op_add_page_numbers(self.doc, pages, options)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        if not changes:
            self.statusBar().showMessage("没有添加页码", 3000)
            return
        self.annot.begin_batch()
        try:
            for change in changes:
                self.annot.record_content_change(change.page, change.before, change.after)
        finally:
            self.annot.end_batch()
        self.statusBar().showMessage(
            f"已为 {len(changes)} 页添加页码（Ctrl+Z 可撤销），保存时建议另存为新文件", 8000
        )

    def edit_metadata(self) -> None:
        if not self.doc.is_open:
            return
        info = self.doc.info()
        dialog = dialogs.MetadataDialog(
            self, info, self.doc.page_count, self.doc.file_size, str(self.doc.path)
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        title, author, subject = dialog.values()
        try:
            self.doc.set_metadata(title, author, subject)
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self._refresh_document_ui()
        self.statusBar().showMessage("元信息已修改，请保存", 6000)

    def print_document(self) -> None:
        if not self.doc.is_open:
            return
        dialog = dialogs.PrintRangeDialog(self, self.doc.page_count, self.canvas.current_page)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        pages = dialog.pages()
        try:
            source = self.doc.render_source()
        except Exception as exc:
            dialogs.show_error(self, exc)
            return
        self._run_job(
            render_pages_for_print,
            dict(source=source, pages=pages, dpi=150),
            "正在准备打印…",
            self._print_images,
        )

    def _print_images(self, images: list[QImage]) -> None:
        if not images:
            return
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        dialog = QPrintDialog(printer, self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        painter = QPainter()
        if not painter.begin(printer):
            dialogs.show_error(self, "无法初始化打印机")
            return
        try:
            page_rect = QRectF(painter.viewport())
            for index, image in enumerate(images):
                if index:
                    printer.newPage()
                scaled = image.scaled(
                    int(page_rect.width()),
                    int(page_rect.height()),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                x = page_rect.x() + (page_rect.width() - scaled.width()) / 2
                y = page_rect.y() + (page_rect.height() - scaled.height()) / 2
                painter.drawImage(QRectF(x, y, scaled.width(), scaled.height()), scaled)
        finally:
            painter.end()
        self.statusBar().showMessage(f"已发送 {len(images)} 页到打印机", 6000)

    # ==================== 后台任务 ====================

    def _run_job(self, func, kwargs: dict, title: str, on_success) -> None:
        progress = QProgressDialog(title, "取消", 0, 100, self)
        progress.setWindowTitle(APP_NAME)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(300)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        task = self.jobs.start(func, **kwargs)
        self._job_task = task

        task.signals.progress.connect(
            lambda current, total, message: (
                progress.setMaximum(max(1, total)),
                progress.setValue(min(current, max(1, total))),
                progress.setLabelText(message),
            )
        )
        task.signals.finished.connect(partial(self._job_finished, progress, on_success))
        task.signals.failed.connect(partial(self._job_failed, progress))
        progress.canceled.connect(partial(self._job_cancelled, progress, task))
        progress.show()

    def _job_cancelled(self, progress: QProgressDialog, task) -> None:
        task.cancel()
        progress.close()
        self._job_task = None
        self.statusBar().showMessage("正在取消…", 3000)

    def _job_finished(self, progress: QProgressDialog, on_success, result) -> None:
        progress.setValue(progress.maximum())
        progress.close()
        self._job_task = None
        try:
            on_success(result)
        except Exception as exc:
            dialogs.show_error(self, exc)

    def _job_failed(self, progress: QProgressDialog, message: str) -> None:
        progress.close()
        self._job_task = None
        if "取消" in message or "Cancelled" in message:
            self.statusBar().showMessage("操作已取消", 3000)
            return
        dialogs.show_error(self, "操作失败", message)

    # ==================== 最近文件 / 帮助 ====================

    def _rebuild_recent_menu(self) -> None:
        self.recent_menu.clear()
        files = self.settings.recent_files()
        if not files:
            empty = self.recent_menu.addAction("（暂无）")
            empty.setEnabled(False)
            return
        for path in files:
            action = self.recent_menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.triggered.connect(lambda _checked=False, p=path: self.open_path(Path(p)))
        self.recent_menu.addSeparator()
        clear_action = self.recent_menu.addAction("清除列表")
        clear_action.triggered.connect(self._clear_recent)

    def _clear_recent(self) -> None:
        self.settings.clear_recent()
        self._rebuild_recent_menu()

    def show_logs(self) -> None:
        from .log_dialog import LogDialog

        LogDialog(self).exec()

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            f"关于 {APP_NAME}",
            f"<b>{APP_NAME}</b><br>"
            "纯本地 PDF 查看与批注工具：文件不会上传，全部在本机处理。<br><br>"
            "技术栈：Python + PySide6 + PyMuPDF + Pillow<br><br>"
            "许可证提示：PyMuPDF 底层为 AGPLv3 协议。个人自用、开源分发无问题；"
            "闭源商用分发需向官方申请商业授权。",
        )

    # ==================== 窗口生命周期 ====================

    def _restore_geometry(self) -> None:
        geometry = self.settings.restore_geometry()
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except Exception:
                pass

    def _ensure_on_screen(self) -> None:
        """窗口恢复后收进可用屏幕区域，避免底部跑到任务栏下面。"""
        if self.isMaximized() or self.isFullScreen():
            return
        screen = QApplication.screenAt(self.frameGeometry().center()) or self.screen()
        if screen is None:
            return
        area = screen.availableGeometry()
        frame = self.frameGeometry()
        # resize() 改的是客户区尺寸，frameGeometry() 还包含标题栏与边框：
        # 直接按 frame 的宽高当客户区去缩，会多出一圈边框，窗口反而被推到屏幕外
        extra_w = max(0, frame.width() - self.width())
        extra_h = max(0, frame.height() - self.height())
        max_client_w = max(200, area.width() - extra_w)
        max_client_h = max(150, area.height() - extra_h)
        if self.width() > max_client_w or self.height() > max_client_h:
            self.resize(min(self.width(), max_client_w), min(self.height(), max_client_h))
            frame = self.frameGeometry()
        max_x = max(area.left(), area.right() - frame.width() + 1)
        max_y = max(area.top(), area.bottom() - frame.height() + 1)
        x = min(max(frame.x(), area.left()), max_x)
        y = min(max(frame.y(), area.top()), max_y)
        if x != frame.x() or y != frame.y():
            self.move(x, y)

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._confirm_discard_changes():
            event.ignore()
            return
        if self._slideshow is not None:
            self._close_slideshow()
        self.settings.save_geometry(self.saveGeometry())
        self._reset_find_state()
        self.canvas.cancel_requests()
        self.thumbnails.cancel_requests()
        self.render.cancel_all()
        if self._slide_render is not None:
            self._slide_render.cancel_all()
            self._slide_render.wait_for_done(2000)
        self.render.wait_for_done(2000)
        self.jobs.wait_for_done(2000)
        self.doc.close()
        super().closeEvent(event)
