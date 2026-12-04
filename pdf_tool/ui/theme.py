"""视觉主题：颜色令牌 + 由令牌生成的 QSS。

整个应用只有这里维护配色与控件样式：
- `Theme` 是一套主题的颜色令牌（颜色、透明度、暗色标记等）；
- `build_qss()` 把令牌填进同一份样式模板，所有主题共享完全相同的结构，
  只差颜色，所以新增主题只需要再写一组令牌；
- `set_theme(app, key)` 负责应用（QPalette + QSS），`current_theme()` 取当前主题，
  画布这类自绘控件从它读颜色，切主题后能一起变。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from string import Template

from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QComboBox, QMenu


@dataclass(frozen=True)
class Theme:
    """一套主题的完整颜色令牌。"""

    key: str
    label: str
    dark: bool
    # 大面
    window: str          # 窗口底色
    surface: str         # 工具栏 / 菜单 / 面板
    surface_alt: str     # 列表、次级面板
    input_bg: str        # 输入控件底色
    border: str
    border_strong: str
    # 文字
    text: str
    text_muted: str
    text_disabled: str
    on_accent: str       # 强调色上的文字
    # 强调色
    accent: str
    accent_hover: str
    accent_soft: str     # 悬停底色
    accent_pressed: str  # 按下底色
    accent_quiet: str    # 选中（checked）底色
    accent_border: str
    # 画布
    canvas_top: str
    canvas_bottom: str
    page_border: str
    page_shadow: str
    page_shadow_alpha: int
    # 其它
    scrollbar: str
    scrollbar_hover: str
    tooltip_bg: str
    tooltip_text: str
    # 标准图标自带配色（比如金色的文件夹 + 黑色软盘），混在一起不统一；
    # 统一着成文字色（暗色主题用亮色），整套工具栏图标就只有一种颜色了
    icon_tint: str = ""

    def shadow_color(self) -> QColor:
        color = QColor(self.page_shadow)
        color.setAlpha(self.page_shadow_alpha)
        return color


# ---------------------------------------------------------------- 主题定义

DEFAULT_THEME = Theme(
    key="default",
    label="默认·云灰",
    dark=False,
    window="#f4f6fa",
    surface="#ffffff",
    surface_alt="#f5f7fb",
    input_bg="#ffffff",
    border="#e3e8f0",
    border_strong="#cfd8e5",
    text="#2f3948",
    text_muted="#5b6778",
    text_disabled="#a8b2c1",
    on_accent="#ffffff",
    accent="#2f6fed",
    accent_hover="#1758c9",
    accent_soft="#eef3fb",
    accent_pressed="#e3edfd",
    accent_quiet="#dce9ff",
    accent_border="#c4dafd",
    canvas_top="#eef1f6",
    canvas_bottom="#e6eaf2",
    page_border="#d7dfeb",
    page_shadow="#172234",
    page_shadow_alpha=24,
    scrollbar="#c8d3e3",
    scrollbar_hover="#aebdd4",
    tooltip_bg="#2b3443",
    tooltip_text="#ffffff",
    icon_tint="#39465c",
)

CHERRY_THEME = Theme(
    key="cherry",
    label="樱桃红",
    dark=False,
    window="#fdf5f7",
    surface="#ffffff",
    surface_alt="#fbf0f2",
    input_bg="#ffffff",
    border="#f1dee2",
    border_strong="#e3c3ca",
    text="#3a2a2e",
    text_muted="#7c626a",
    text_disabled="#c4a8ae",
    on_accent="#ffffff",
    accent="#d2385a",
    accent_hover="#ad2745",
    accent_soft="#fdeef1",
    accent_pressed="#fbdce2",
    accent_quiet="#f9d2da",
    accent_border="#efb3c0",
    canvas_top="#f9eff1",
    canvas_bottom="#f2e1e5",
    page_border="#ecd3d9",
    page_shadow="#4a1f28",
    page_shadow_alpha=26,
    scrollbar="#e2c2c8",
    scrollbar_hover="#d2a2ac",
    tooltip_bg="#43242c",
    tooltip_text="#fdf3f5",
    icon_tint="#5b3b44",
)

HALLOWEEN_THEME = Theme(
    key="halloween",
    label="万圣节",
    dark=True,
    window="#17131d",
    surface="#221c2b",
    surface_alt="#1b1623",
    input_bg="#1b1623",
    border="#362c44",
    border_strong="#4a3c5c",
    text="#f1eaf8",
    text_muted="#b4a7c5",
    text_disabled="#6f6480",
    on_accent="#1c1220",
    accent="#ff7a18",
    accent_hover="#ffa04a",
    accent_soft="#312639",
    accent_pressed="#3b2f46",
    accent_quiet="#4a2a12",
    accent_border="#7a4a17",
    canvas_top="#15111c",
    canvas_bottom="#0e0b14",
    page_border="#2b2335",
    page_shadow="#000000",
    page_shadow_alpha=110,
    scrollbar="#4a3d58",
    scrollbar_hover="#6b557c",
    tooltip_bg="#2e2537",
    tooltip_text="#f7f1ff",
    icon_tint="#e8dcf3",
)

OCEAN_THEME = Theme(
    key="ocean",
    label="碧海蓝",
    dark=False,
    window="#f0f7f9",
    surface="#ffffff",
    surface_alt="#eef7f9",
    input_bg="#ffffff",
    border="#dbeef2",
    border_strong="#bcdce4",
    text="#1f3b42",
    text_muted="#4f6f78",
    text_disabled="#9cb9c0",
    on_accent="#ffffff",
    accent="#0f9ba8",
    accent_hover="#0b7d89",
    accent_soft="#e6f6f8",
    accent_pressed="#d4eff3",
    accent_quiet="#c8ecf1",
    accent_border="#a2dae2",
    canvas_top="#e9f4f6",
    canvas_bottom="#daedf0",
    page_border="#cfe6ea",
    page_shadow="#0d3b42",
    page_shadow_alpha=26,
    scrollbar="#bcd8de",
    scrollbar_hover="#9cc0c8",
    tooltip_bg="#14464e",
    tooltip_text="#eefafc",
    icon_tint="#2c545c",
)

# 初号机紫：暗紫黑机身 + 亮紫装甲，on_accent 取深色（亮紫上白字对比不够）
EVA_THEME = Theme(
    key="eva",
    label="初号机紫",
    dark=True,
    window="#120e1c",
    surface="#1c1630",
    surface_alt="#17112a",
    input_bg="#17112a",
    border="#2c2244",
    border_strong="#423360",
    text="#ece6fa",
    text_muted="#b3a6d0",
    text_disabled="#6d6189",
    on_accent="#150c28",
    accent="#a274f5",
    accent_hover="#b98cff",
    accent_soft="#241b3d",
    accent_pressed="#2d2249",
    accent_quiet="#382a5e",
    accent_border="#5b3f96",
    canvas_top="#100c1b",
    canvas_bottom="#09060f",
    page_border="#241c39",
    page_shadow="#000000",
    page_shadow_alpha=120,
    scrollbar="#3d3160",
    scrollbar_hover="#55447e",
    tooltip_bg="#251d3d",
    tooltip_text="#f3edff",
    icon_tint="#d9ccf5",
)

# 奶龙黄：奶油底 + 蛋黄强调，文字走暖棕，强调色够亮所以配深色字
CREAMDRAGON_THEME = Theme(
    key="creamdragon",
    label="奶龙黄",
    dark=False,
    window="#fffaf0",
    surface="#ffffff",
    surface_alt="#fff7e8",
    input_bg="#ffffff",
    border="#f2e4c8",
    border_strong="#e6d3a9",
    text="#4a3a1c",
    text_muted="#8a7449",
    text_disabled="#c2ac86",
    on_accent="#3b2c08",
    accent="#f0b429",
    accent_hover="#dfa212",
    accent_soft="#fdf4dd",
    accent_pressed="#fbecc2",
    accent_quiet="#fbe7ad",
    accent_border="#f2d68a",
    canvas_top="#fdf6e3",
    canvas_bottom="#f6ebd2",
    page_border="#ecdcb8",
    page_shadow="#4a3a14",
    page_shadow_alpha=22,
    scrollbar="#e6d3a9",
    scrollbar_hover="#d6bf8b",
    tooltip_bg="#4a3a1c",
    tooltip_text="#fff7e0",
    icon_tint="#6f5a2c",
)

# 幽森绿：林间暗绿，强调色是偏荧光的森绿，同样配深色字
FOREST_THEME = Theme(
    key="forest",
    label="幽森绿",
    dark=True,
    window="#0f1712",
    surface="#16211a",
    surface_alt="#121b16",
    input_bg="#121b16",
    border="#24352a",
    border_strong="#364b3c",
    text="#e4efe6",
    text_muted="#a6bbac",
    text_disabled="#61766a",
    on_accent="#08160e",
    accent="#4ec98a",
    accent_hover="#6fdba3",
    accent_soft="#1b2a20",
    accent_pressed="#223428",
    accent_quiet="#1f3d2b",
    accent_border="#2f5c42",
    canvas_top="#0e150f",
    canvas_bottom="#070c08",
    page_border="#223026",
    page_shadow="#000000",
    page_shadow_alpha=120,
    scrollbar="#2d4335",
    scrollbar_hover="#415f4b",
    tooltip_bg="#1d2b22",
    tooltip_text="#e8f4ea",
    icon_tint="#cfe6d6",
)

THEMES: dict[str, Theme] = {
    theme.key: theme
    for theme in (
        DEFAULT_THEME,
        CHERRY_THEME,
        HALLOWEEN_THEME,
        OCEAN_THEME,
        EVA_THEME,
        CREAMDRAGON_THEME,
        FOREST_THEME,
    )
}
DEFAULT_THEME_KEY = DEFAULT_THEME.key

_current: Theme = DEFAULT_THEME


def current_theme() -> Theme:
    return _current


def theme_keys() -> list[str]:
    return list(THEMES)


class ArrowComboBox(QComboBox):
    """右侧带可见下拉箭头的 QComboBox。

    QSS 里一旦定制了 ``QComboBox::drop-down``，Qt 就不再画原生箭头；
    而只写 ``QComboBox::down-arrow`` 的宽高也不会出现任何图形。
    这里在控件最右侧自绘一个 V 形箭头，只读与可编辑模式都适用。
    """

    # 与 QSS 中 ::drop-down 的宽度保持一致，箭头正好落在按钮区域中间
    ARROW_WIDTH = 18

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        theme = _current
        color = QColor(theme.text_disabled if not self.isEnabled() else theme.text_muted)
        center_x = self.width() - self.ARROW_WIDTH / 2.0
        center_y = self.height() / 2.0
        half_w, half_h = 4.0, 2.5
        path = QPainterPath()
        path.moveTo(center_x - half_w, center_y - half_h)
        path.lineTo(center_x, center_y + half_h)
        path.lineTo(center_x + half_w, center_y - half_h)
        painter.setPen(QPen(color, 1.4))
        painter.drawPath(path)


# ---- 对话框里的提示文字：固定色在暗色主题下会看不见，统一从这里取 ----

def muted_text_style() -> str:
    return f"color:{_current.text_muted};"


def danger_text_style() -> str:
    return f"color:{'#ff8b7f' if _current.dark else '#c0392b'};"


def warning_text_style() -> str:
    return f"color:{'#ffc978' if _current.dark else '#9a6a1f'};"


def warning_box_style() -> str:
    """注意事项提示条：文字 + 底色 + 描边，暗色下换成低饱和的琥珀色。"""
    if _current.dark:
        return (
            "color:#ffc978; background:#3a2a14; border:1px solid #5d431c; "
            "border-radius:8px; padding:8px;"
        )
    return (
        "color:#9a6a1f; background:#fff8e6; border:1px solid #f0dfb8; "
        "border-radius:8px; padding:8px;"
    )


# ---------------------------------------------------------------- 样式模板

_QSS = Template(
    """
QWidget { color: $text; }

QMainWindow, QDialog { background: $window; }
QLabel { color: $text; }
QLabel:disabled { color: $text_disabled; }

/* ---------------- 菜单栏 / 菜单 ---------------- */
QMenuBar {
    background: $surface;
    border-bottom: 1px solid $border;
    padding: 3px 8px;
}
QMenuBar::item {
    background: transparent;
    padding: 5px 10px;
    border-radius: 6px;
    color: $text;
}
QMenuBar::item:selected { background: $accent_soft; color: $accent_hover; }
QMenuBar::item:pressed { background: $accent_pressed; }

QMenu {
    background: $surface;
    border: 1px solid $border_strong;
    border-radius: 10px;
    padding: 6px;
}
QMenu::item {
    padding: 6px 26px 6px 24px;
    border-radius: 6px;
    color: $text;
}
QMenu::item:selected { background: $accent_soft; color: $accent_hover; }
QMenu::item:disabled { color: $text_disabled; }
QMenu::separator { height: 1px; background: $border; margin: 5px 8px; }
QMenu::indicator { width: 14px; height: 14px; }

/* ---------------- 工具栏 ---------------- */
QToolBar {
    background: $surface;
    border: none;
    border-bottom: 1px solid $border;
    padding: 4px 6px;
    spacing: 2px;
}
QToolBar::separator {
    width: 1px;
    background: $border_strong;
    margin: 5px 6px;
}
QToolBar QToolButton {
    color: $text;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 4px 5px;
    margin: 0px;
}
QToolBar QToolButton:hover { background: $accent_soft; color: $accent_hover; }
QToolBar QToolButton:pressed { background: $accent_pressed; }
QToolBar QToolButton:checked {
    background: $accent_quiet;
    color: $accent_hover;
    border-color: $accent_border;
}
QToolBar QToolButton:disabled { color: $text_disabled; }
/* 不要给 ::menu-indicator 设 image: none —— 分组按钮和右侧 » 折叠按钮的箭头全靠它 */

/* ---------------- 输入控件 ---------------- */
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit {
    background: $input_bg;
    border: 1px solid $border_strong;
    border-radius: 7px;
    padding: 3px 6px;
    min-height: 20px;
    color: $text;
    selection-background-color: $accent;
    selection-color: $on_accent;
}
QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover, QLineEdit:hover {
    border-color: $accent_border;
}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {
    border-color: $accent;
}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {
    background: $surface_alt;
    color: $text_disabled;
    border-color: $border;
}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 15px;
    border: none;
    background: transparent;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background: $accent_soft;
    border-radius: 4px;
}
QComboBox::drop-down { border: none; width: 18px; }
QComboBox::down-arrow { width: 8px; height: 8px; }
QComboBox QAbstractItemView {
    background: $surface;
    border: 1px solid $border_strong;
    border-radius: 8px;
    padding: 4px;
    selection-background-color: $accent_soft;
    selection-color: $accent_hover;
    outline: none;
}

/* ---------------- 按钮 ---------------- */
QPushButton {
    background: $surface;
    border: 1px solid $border_strong;
    border-radius: 7px;
    padding: 5px 14px;
    color: $text;
}
QPushButton:hover { background: $accent_soft; border-color: $accent_border; color: $accent_hover; }
QPushButton:pressed { background: $accent_pressed; }
QPushButton:default {
    background: $accent;
    border-color: $accent;
    color: $on_accent;
    font-weight: 600;
}
QPushButton:default:hover { background: $accent_hover; border-color: $accent_hover; }
QPushButton:disabled {
    background: $surface_alt;
    color: $text_disabled;
    border-color: $border;
}

/* ---------------- 勾选 / 单选 ---------------- */
QCheckBox, QRadioButton { spacing: 6px; color: $text; }
QCheckBox:disabled, QRadioButton:disabled { color: $text_disabled; }
QCheckBox::indicator, QRadioButton::indicator { width: 14px; height: 14px; }
QCheckBox::indicator {
    border: 1px solid $border_strong;
    border-radius: 4px;
    background: $input_bg;
}
QCheckBox::indicator:hover { border-color: $accent; }
QCheckBox::indicator:checked {
    background: $accent;
    border-color: $accent;
    image: url("$check_icon");
}
QCheckBox::indicator:checked:disabled {
    background: $text_disabled;
    border-color: $text_disabled;
}
QRadioButton::indicator {
    border: 1px solid $border_strong;
    border-radius: 8px;
    background: $input_bg;
}
QRadioButton::indicator:checked { background: $accent; border-color: $accent; }

/* ---------------- 列表 / 滚动条 ---------------- */
QListView, QListWidget, QTreeView, QTableView {
    background: $surface_alt;
    border: none;
    outline: none;
    color: $text;
}
QListView::item:selected, QListWidget::item:selected {
    background: $accent_quiet;
    color: $accent_hover;
}
QHeaderView::section {
    background: $surface;
    color: $text_muted;
    border: none;
    border-bottom: 1px solid $border;
    padding: 5px 8px;
}
QScrollBar:vertical { background: transparent; width: 12px; margin: 2px; }
QScrollBar::handle:vertical {
    background: $scrollbar;
    border-radius: 4px;
    min-height: 32px;
}
QScrollBar::handle:vertical:hover { background: $scrollbar_hover; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { background: transparent; height: 12px; margin: 2px; }
QScrollBar::handle:horizontal {
    background: $scrollbar;
    border-radius: 4px;
    min-width: 32px;
}
QScrollBar::handle:horizontal:hover { background: $scrollbar_hover; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

QSplitter::handle { background: $border; }
QSplitter::handle:hover { background: $accent_border; }

/* ---------------- 状态栏 ---------------- */
QStatusBar {
    background: $surface;
    border-top: 1px solid $border;
    color: $text_muted;
}
QStatusBar::item { border: none; }
QLabel#statusLabel { color: $text_muted; padding: 0 9px; }

/* ---------------- 其它 ---------------- */
QToolTip {
    background: $tooltip_bg;
    color: $tooltip_text;
    border: none;
    padding: 5px 8px;
    border-radius: 5px;
}
QMessageBox { background: $surface; }
QMessageBox QLabel { color: $text; }
QProgressDialog { background: $surface; }
QProgressBar {
    background: $surface_alt;
    border: none;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    color: $text_muted;
}
QProgressBar::chunk { background: $accent; border-radius: 5px; }

/* 工具栏上的小字标签（"线宽"/"字号"）：说明右边控件的含义，颜色比正文轻 */
QToolBar QLabel#toolbarLabel { color: $text_muted; padding: 0 0 0 5px; }

QLabel#thumbHeader {
    padding: 10px 12px;
    color: $text;
    font-weight: 600;
    background: $surface;
    border-bottom: 1px solid $border;
}
QLabel#panelHint { color: $text_muted; padding: 2px 12px 8px 12px; }

QGroupBox {
    border: 1px solid $border;
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: $text_muted;
}
"""
)


def _check_icon_path() -> str:
    """勾选框的对勾图片：打包后位于 _internal/pdf_tool/ui/assets。"""
    path = Path(__file__).resolve().parent / "assets" / "check.png"
    return str(path).replace("\\", "/")


def build_qss(theme: Theme) -> str:
    values = dict(vars(theme))
    values["check_icon"] = _check_icon_path()
    return _QSS.substitute(**values)


def _build_palette(theme: Theme) -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(theme.window))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Base, QColor(theme.input_bg))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(theme.surface_alt))
    palette.setColor(QPalette.ColorRole.Text, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.Button, QColor(theme.surface))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(theme.text))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(theme.on_accent))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(theme.accent))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(theme.on_accent))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(theme.text_disabled))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(theme.tooltip_bg))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(theme.tooltip_text))
    # Fusion 的立体边框靠这几个角色，暗色主题不设置会出现刺眼的浅灰描边
    palette.setColor(QPalette.ColorRole.Light, QColor(theme.surface))
    palette.setColor(QPalette.ColorRole.Midlight, QColor(theme.surface_alt))
    palette.setColor(QPalette.ColorRole.Mid, QColor(theme.border))
    palette.setColor(QPalette.ColorRole.Dark, QColor(theme.border_strong))
    palette.setColor(QPalette.ColorRole.Shadow, QColor(theme.page_shadow))
    palette.setColor(QPalette.ColorRole.Link, QColor(theme.accent))
    # 禁用态
    disabled = QPalette.ColorGroup.Disabled
    palette.setColor(disabled, QPalette.ColorRole.WindowText, QColor(theme.text_disabled))
    palette.setColor(disabled, QPalette.ColorRole.Text, QColor(theme.text_disabled))
    palette.setColor(disabled, QPalette.ColorRole.ButtonText, QColor(theme.text_disabled))
    return palette


def set_theme(app: QApplication, key: str) -> Theme:
    """应用主题（全局 QSS + 调色板），返回生效的主题。"""
    global _current
    theme = THEMES.get(key) or DEFAULT_THEME
    _current = theme
    app.setStyle("Fusion")
    app.setPalette(_build_palette(theme))
    app.setStyleSheet(build_qss(theme))
    return theme


def apply_theme(app: QApplication, key: str = DEFAULT_THEME_KEY) -> Theme:
    """启动时应用主题（在创建主窗口之前调用）。"""
    return set_theme(app, key)


def style_menu(menu: QMenu) -> QMenu:
    """让 QSS 的圆角菜单真正裁掉四角。

    QMenu 是独立的弹出窗口，窗口本身是矩形：只设 QSS 的 border-radius 时，
    圆角外仍会露出窗口底色。必须同时打开透明窗口并去掉系统边框，圆角外的
    区域才会真正透明；另外关掉系统投影，避免圆角外再压出一圈方形阴影。
    """
    menu.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
    menu.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint, True)
    menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    menu.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
    menu.setAutoFillBackground(False)
    return menu


def style_menus(menu: QMenu) -> QMenu:
    """给菜单及其所有子菜单应用透明弹窗背景（子菜单同样有圆角）。"""
    style_menu(menu)
    for child in menu.findChildren(QMenu):
        style_menu(child)
    return menu


def tint_icon(icon: QIcon, color: str, size: int = 64) -> QIcon:
    """把单色图标整体着成指定颜色（暗色主题下标准图标偏暗，需要提亮）。"""
    source = icon.pixmap(size, size)
    if source.isNull():
        return icon
    target = QPixmap(source.size())
    target.setDevicePixelRatio(source.devicePixelRatio())
    target.fill(Qt.GlobalColor.transparent)
    painter = QPainter(target)
    painter.drawPixmap(0, 0, source)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(target.rect(), QColor(color))
    painter.end()
    return QIcon(target)