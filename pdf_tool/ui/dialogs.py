"""全部对话框与通用提示。"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Iterable, Optional

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QIcon, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.errors import PdfRangeError, describe_exception
from ..core.logging_setup import LOGGER_NAME, exception_text
from ..ops.page_numbers import FORMAT_OPTIONS, POSITION_OPTIONS, PageNumberOptions
from ..ops.page_ops import parse_page_range
from ..ops.watermark import (
    MODE_GRID,
    MODE_SINGLE,
    MODE_TILE,
    WatermarkOptions,
    build_layout,
    image_natural_size,
)
from . import theme

# ================= 通用提示 =================


def show_error(parent, exc_or_title, detail: str = "", full_text: str = "") -> None:
    if isinstance(exc_or_title, BaseException):
        title, text = describe_exception(exc_or_title)
        full_text = full_text or exception_text(exc_or_title)
        logging.getLogger(LOGGER_NAME).error("界面报错：%s: %s", title, exc_or_title)
    else:
        title, text = str(exc_or_title), detail
        full_text = full_text or f"{title}\n{detail}".strip()
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("出错了")
    box.setText(title)
    if text:
        box.setInformativeText(text)
    copy_button = box.addButton("复制错误信息", QMessageBox.ButtonRole.ActionRole)
    log_button = box.addButton("查看日志", QMessageBox.ButtonRole.ActionRole)
    close_button = box.addButton("关闭", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(close_button)
    # 点「复制」后不关窗，改按钮文字再弹一次，让用户能确认复制成功
    copied = False
    while True:
        box.exec()
        clicked = box.clickedButton()
        if clicked is copy_button and not copied:
            QGuiApplication.clipboard().setText(full_text)
            copy_button.setText("已复制")
            copied = True
            continue
        if clicked is log_button:
            from .log_dialog import open_log_dialog

            open_log_dialog(parent, full_text)
        break


def show_warning(parent, title: str, text: str = "") -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("提示")
    box.setText(title)
    if text:
        box.setInformativeText(text)
    box.exec()


def show_info(parent, title: str, text: str = "") -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("提示")
    box.setText(title)
    if text:
        box.setInformativeText(text)
    box.exec()


def confirm(parent, title: str, text: str, ok_text: str = "确定", cancel_text: str = "取消") -> bool:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("请确认")
    box.setText(title)
    box.setInformativeText(text)
    ok = box.addButton(ok_text, QMessageBox.ButtonRole.AcceptRole)
    box.addButton(cancel_text, QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(ok)
    box.exec()
    return box.clickedButton() is ok


def _button_box() -> QDialogButtonBox:
    """固定使用中文的标准按钮盒，不依赖 Qt 翻译文件是否加载成功。"""
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    ok = box.button(QDialogButtonBox.StandardButton.Ok)
    if ok is not None:
        ok.setText("确定")
    cancel = box.button(QDialogButtonBox.StandardButton.Cancel)
    if cancel is not None:
        cancel.setText("取消")
    return box


class ColorButton(QPushButton):
    """显示当前颜色：中性底色 + 色块（可选十六进制文本），避免整块填色。"""

    color_changed = Signal(QColor)

    def __init__(
        self, color: QColor = QColor(220, 50, 50), parent=None, compact: bool = False
    ) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self._compact = compact
        if compact:
            # 工具栏里只显示色块，避免占满一行
            self.setFixedSize(30, 26)
        else:
            self.setFixedSize(150, 28)
        self.clicked.connect(self._pick)
        self._refresh()

    def _refresh(self) -> None:
        swatch = QPixmap(20, 20)
        swatch.fill(self._color)
        self.setIcon(QIcon(swatch))
        self.setIconSize(QSize(20, 20))
        self.setText("" if self._compact else self._color.name())
        # 不在按钮上设置 styleSheet：样式表会传递给以按钮为父对象的
        # QColorDialog，导致整个选色窗口被染成同一种颜色
        self.setToolTip(f"当前颜色 {self._color.name()}，点击更换")

    def _pick(self) -> None:
        color = QColorDialog.getColor(self._color, self, "选择颜色")
        if color.isValid():
            self.set_color(color)

    def color(self) -> QColor:
        return QColor(self._color)

    def set_color(self, color: QColor) -> None:
        self._color = QColor(color)
        self._refresh()
        self.color_changed.emit(QColor(self._color))


# ================= 密码 / 跳转 =================


class PasswordDialog(QDialog):
    def __init__(self, parent, filename: str, message: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("需要密码")
        self.setMinimumWidth(380)
        layout = QVBoxLayout(self)
        tip = QLabel(f"“{filename}” 已加密，请输入打开密码：")
        tip.setWordWrap(True)
        layout.addWidget(tip)
        if message:
            error = QLabel(message)
            error.setStyleSheet(theme.danger_text_style())
            layout.addWidget(error)
        self.edit = QLineEdit()
        self.edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit.setPlaceholderText("PDF 打开密码")
        layout.addWidget(self.edit)
        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.edit.returnPressed.connect(self.accept)

    def password(self) -> str:
        return self.edit.text()


def ask_password(parent, filename: str, message: str = "") -> tuple[bool, str]:
    dialog = PasswordDialog(parent, filename, message)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return True, dialog.password()
    return False, ""


class GotoPageDialog(QDialog):
    def __init__(self, parent, current: int, total: int) -> None:
        super().__init__(parent)
        self.setWindowTitle("跳转页码")
        layout = QFormLayout(self)
        self.spin = QSpinBox()
        self.spin.setRange(1, max(1, total))
        self.spin.setValue(min(max(1, current + 1), max(1, total)))
        layout.addRow(f"页码（1 - {total}）：", self.spin)
        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def page_index(self) -> int:
        return self.spin.value() - 1


def ask_goto_page(parent, current: int, total: int) -> Optional[int]:
    dialog = GotoPageDialog(parent, current, total)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.page_index()
    return None


# ================= 文字改写 =================


class TextEditDialog(QDialog):
    def __init__(self, parent, span, font_hint: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("改写文字")
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)

        info = QLabel(
            f"原字体：{span.font_name or '未知'} · {span.size:.1f} pt"
            + ("（中文）" if span.is_cjk else "")
        )
        info.setStyleSheet(theme.muted_text_style())
        layout.addWidget(info)

        if font_hint:
            hint = QLabel(f"将使用字体：{font_hint}")
            hint.setStyleSheet(theme.muted_text_style())
            layout.addWidget(hint)

        self.edit = QLineEdit(span.text)
        self.edit.selectAll()
        self.edit.setMinimumWidth(520)
        layout.addWidget(self.edit)

        warning = QLabel(
            "将删除这段原文并写入新文字（自动选用与原文字体最接近的字体）。\n"
            "留空表示删除这段文字；保存时建议另存为新文件。"
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(theme.warning_box_style())
        layout.addWidget(warning)

        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def text(self) -> str:
        return self.edit.text()


def ask_text_edit(parent, span, font_hint: str = "") -> Optional[str]:
    dialog = TextEditDialog(parent, span, font_hint)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.text()
    return None


# ================= 导出图片 =================


class ExportImagesDialog(QDialog):
    def __init__(self, parent, page_count: int, current: int, default_dir: str, default_name: str) -> None:
        super().__init__(parent)
        self._page_count = page_count
        self.setWindowTitle("PDF 导出图片")
        self.setMinimumWidth(460)
        form = QFormLayout(self)

        self.range_edit = QLineEdit(str(current + 1))
        self.range_edit.setPlaceholderText("例如：1-3,5,8-10")
        form.addRow("页码范围：", self.range_edit)

        self.format_combo = theme.ArrowComboBox()
        self.format_combo.addItems(["PNG", "JPG"])
        form.addRow("图片格式：", self.format_combo)

        self.dpi_combo = theme.ArrowComboBox()
        self.dpi_combo.setEditable(True)
        self.dpi_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.dpi_combo.addItem("72 DPI · 屏幕预览（文件最小）", 72)
        self.dpi_combo.addItem("150 DPI · 标准清晰", 150)
        self.dpi_combo.addItem("300 DPI · 打印与存档（推荐）", 300)
        self.dpi_combo.addItem("600 DPI · 高清印刷（文件很大）", 600)
        self.dpi_combo.setCurrentIndex(2)
        if self.dpi_combo.lineEdit() is not None:
            self.dpi_combo.lineEdit().setPlaceholderText("输入自定义 DPI（36 - 1200）")
        form.addRow("渲染 DPI：", self.dpi_combo)

        dpi_hint = QLabel("推荐 300 DPI：适合打印与存档；也可直接在输入框输入 36 - 1200 的自定义数值。")
        dpi_hint.setWordWrap(True)
        dpi_hint.setStyleSheet(f"{theme.muted_text_style()} font-size:11px;")
        form.addRow(dpi_hint)

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(default_dir)
        browse = QPushButton("浏览…")
        browse.clicked.connect(self._pick_dir)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(browse)
        form.addRow("输出目录：", dir_row)

        self.name_edit = QLineEdit(default_name)
        form.addRow("文件名前缀：", self.name_edit)
        form.addRow(QLabel(f"命名示例：{default_name}_001.png"))

        buttons = _button_box()
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _pick_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择输出目录", self.dir_edit.text())
        if directory:
            self.dir_edit.setText(directory)

    def _dpi_value(self) -> int:
        """读取预设或手输的 DPI；手输时取文本里的数字。"""
        index = self.dpi_combo.currentIndex()
        # 只有文本与预设项完全一致时才使用预设值，否则按手输数值解析
        if index >= 0 and self.dpi_combo.currentText() == self.dpi_combo.itemText(index):
            data = self.dpi_combo.itemData(index)
            if data is not None:
                return int(data)
        text = self.dpi_combo.currentText().strip()
        digits = ""
        for ch in text:
            if ch.isdigit():
                digits += ch
            elif digits:
                break
        if not digits:
            raise ValueError("请输入有效的 DPI 数值（36 - 1200）")
        return int(digits)

    def _on_accept(self) -> None:
        try:
            parse_page_range(self.range_edit.text(), self._page_count)
            dpi = self._dpi_value()
            if not (36 <= dpi <= 1200):
                raise ValueError("DPI 需在 36 到 1200 之间")
        except Exception as exc:
            show_error(self, exc)
            return
        if not self.dir_edit.text().strip():
            show_warning(self, "请选择输出目录")
            return
        self.accept()

    def options(self) -> dict:
        return {
            "pages": parse_page_range(self.range_edit.text(), self._page_count),
            "fmt": self.format_combo.currentText(),
            "dpi": self._dpi_value(),
            "out_dir": Path(self.dir_edit.text().strip()),
            "base_name": self.name_edit.text().strip() or "page",
        }


# ================= 图片合并 PDF =================

A4_ASPECT = 595.0 / 842.0


def _fit_aspect(area: QRectF, aspect: float) -> QRectF:
    """在 area 内按宽高比居中撑满，返回页面矩形（与合成时的排版一致）。"""
    if aspect <= 0:
        aspect = 1.0
    width = area.width()
    height = width / aspect
    if height > area.height():
        height = area.height()
        width = height * aspect
    left = area.left() + (area.width() - width) / 2
    top = area.top() + (area.height() - height) / 2
    return QRectF(left, top, width, height)


class _MergePreviewCanvas(QWidget):
    """把合成后的 PDF 每一页按网格排出缩略图，交给滚动区域展示。"""

    TARGET_WIDTH = 132
    MAX_COLUMNS = 4
    PAGE_GAP = 12
    CAPTION_HEIGHT = 20
    MARGIN = 12

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._images: list[QImage] = []
        self._fixed_a4 = False
        self._cells: list[tuple[QRectF, QImage, int]] = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_pages(self, images: list[QImage], fixed_a4: bool) -> None:
        self._images = images
        self._fixed_a4 = bool(fixed_a4)
        self._relayout()
        self.update()

    def _page_aspect(self, image: QImage) -> float:
        if self._fixed_a4:
            return A4_ASPECT
        if image.isNull() or image.height() <= 0:
            return A4_ASPECT
        return image.width() / image.height()

    def _columns(self) -> int:
        available = max(1.0, self.width() - self.MARGIN * 2)
        columns = int((available + self.PAGE_GAP) // (self.TARGET_WIDTH + self.PAGE_GAP))
        return max(1, min(self.MAX_COLUMNS, columns))

    def _cell_width(self, columns: int) -> float:
        available = max(1.0, self.width() - self.MARGIN * 2)
        return (available - self.PAGE_GAP * (columns - 1)) / columns

    def _relayout(self) -> None:
        """按当前宽度算每页在网格中的位置，并撑出足够的高度给滚动区域。"""
        self._cells = []
        if not self._images:
            self.setMinimumHeight(80)
            return
        columns = self._columns()
        width = self._cell_width(columns)
        height = float(self.MARGIN)
        for start in range(0, len(self._images), columns):
            # 同一行按最高的页对齐，自动比例模式下也能排整齐
            row_height = max(
                width / self._page_aspect(self._images[index])
                for index in range(start, min(start + columns, len(self._images)))
            )
            for slot, index in enumerate(range(start, min(start + columns, len(self._images)))):
                left = self.MARGIN + slot * (width + self.PAGE_GAP)
                page = QRectF(left, height, width, width / self._page_aspect(self._images[index]))
                self._cells.append((page, self._images[index], index))
            height += row_height + self.CAPTION_HEIGHT + self.PAGE_GAP
        self.setMinimumHeight(int(max(80, height + self.MARGIN)))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        if not self._cells:
            painter.setPen(self.palette().color(self.foregroundRole()))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "添加图片后，这里会显示合成后的 PDF 预览"
            )
            return

        caption_color = self.palette().color(self.foregroundRole())
        caption_color.setAlpha(150)
        for page, image, index in self._cells:
            painter.setPen(QColor(0, 0, 0, 55))
            painter.setBrush(QColor(255, 255, 255))
            painter.drawRect(page)
            if not image.isNull():
                inner = _fit_aspect(
                    page.adjusted(0.5, 0.5, -0.5, -0.5), image.width() / image.height()
                )
                painter.drawImage(inner, image)
            else:
                painter.setPen(QColor(120, 120, 120))
                painter.drawText(page, Qt.AlignmentFlag.AlignCenter, "无法预览")
            painter.setPen(caption_color)
            painter.drawText(
                QRectF(page.left(), page.bottom() + 2, page.width(), self.CAPTION_HEIGHT),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                f"第 {index + 1} 页",
            )


class MergedPdfPreview(QScrollArea):
    """合成结果预览：按网格排布所有合成页，可滚动查看整份 PDF。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(self.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(240)
        self._canvas = _MergePreviewCanvas(self)
        self.setWidget(self._canvas)

    def set_pages(self, images: list[QImage], fixed_a4: bool) -> None:
        self._canvas.set_pages(images, fixed_a4)
        self.verticalScrollBar().setValue(0)


class ImageToPdfDialog(QDialog):
    def __init__(self, parent, default_dir: str, images: Optional[Iterable[Path]] = None) -> None:
        super().__init__(parent)
        self._default_dir = default_dir
        self._preview_cache: dict[str, QImage] = {}
        self.setWindowTitle("图片合并为 PDF")
        self.setMinimumSize(760, 500)
        layout = QVBoxLayout(self)

        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("图片列表（拖拽调整顺序）："))
        self.list = QListWidget()
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        left.addWidget(self.list, 1)

        row = QHBoxLayout()
        add_btn = QPushButton("添加图片…")
        add_btn.clicked.connect(self._add_images)
        remove_btn = QPushButton("移除选中")
        remove_btn.clicked.connect(self._remove_selected)
        row.addWidget(add_btn)
        row.addWidget(remove_btn)
        row.addStretch(1)
        left.addLayout(row)
        body.addLayout(left, 3)

        right = QVBoxLayout()
        right.addWidget(QLabel("合成后的 PDF 预览："))
        self.preview = MergedPdfPreview()
        right.addWidget(self.preview, 1)
        self.preview_info = QLabel("")
        self.preview_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right.addWidget(self.preview_info)
        body.addLayout(right, 2)
        layout.addLayout(body, 1)

        form = QFormLayout()
        self.mode_combo = theme.ArrowComboBox()
        self.mode_combo.addItems(["自动适配图片尺寸", "固定 A4 尺寸"])
        form.addRow("页面尺寸：", self.mode_combo)

        out_row = QHBoxLayout()
        self.out_edit = QLineEdit(str(Path(default_dir) / "图片合并.pdf"))
        browse = QPushButton("浏览…")
        browse.clicked.connect(self._pick_output)
        out_row.addWidget(self.out_edit)
        out_row.addWidget(browse)
        form.addRow("输出文件：", out_row)
        layout.addLayout(form)

        buttons = _button_box()
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._rebuild_preview)
        # 增删、拖拽排序都重建「合成后」的完整页序预览；防抖合并批量添加
        model = self.list.model()
        model.rowsInserted.connect(lambda *_: self._preview_timer.start())
        model.rowsRemoved.connect(lambda *_: self._preview_timer.start())
        model.rowsMoved.connect(lambda *_: self._preview_timer.start())
        self.mode_combo.currentIndexChanged.connect(lambda *_: self._preview_timer.start())

        for path in images or []:
            self._append(path)
        self._rebuild_preview()
        if self.list.count():
            self.list.setCurrentRow(0)

    def _append(self, path: Path) -> None:
        from PySide6.QtWidgets import QListWidgetItem

        item = QListWidgetItem(f"{Path(path).name}")
        item.setData(Qt.ItemDataRole.UserRole, str(path))
        item.setToolTip(str(path))
        self.list.addItem(item)

    def _add_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择图片", self._default_dir, "图片 (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        first = self.list.count()
        for name in files:
            self._append(Path(name))
        if files:
            self.list.setCurrentRow(first)

    def _remove_selected(self) -> None:
        for item in self.list.selectedItems():
            self.list.takeItem(self.list.row(item))

    def _preview_image(self, path: Path) -> QImage:
        """读取一张缩到预览尺寸的图片（带缓存，避免拖动排序时反复解码）。"""
        key = str(path)
        image = self._preview_cache.get(key)
        if image is not None:
            return image
        reader = QImageReader(key)
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid() and max(size.width(), size.height()) > 640:
            reader.setScaledSize(size.scaled(640, 640, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        self._preview_cache[key] = image
        # 预览要显示全部页面，缓存上限给大一点，但别让超大清单一直占内存
        if len(self._preview_cache) > 48:
            self._preview_cache.pop(next(iter(self._preview_cache)))
        return image

    def _rebuild_preview(self) -> None:
        """重建合成后的 PDF 预览：按列表顺序显示每一页。"""
        fixed_a4 = self.mode_combo.currentIndex() == 1
        images = [
            self._preview_image(
                Path(self.list.item(row).data(Qt.ItemDataRole.UserRole))
            )
            for row in range(self.list.count())
        ]
        self.preview.set_pages(images, fixed_a4)
        self.preview_info.setText(
            f"共 {len(images)} 页 · 可上下滚动查看" if images else ""
        )

    def _pick_output(self) -> None:
        name, _ = QFileDialog.getSaveFileName(self, "保存 PDF", self.out_edit.text(), "PDF 文件 (*.pdf)")
        if name:
            self.out_edit.setText(name)

    def _on_accept(self) -> None:
        if self.list.count() == 0:
            show_warning(self, "请至少添加一张图片")
            return
        if not self.out_edit.text().strip():
            show_warning(self, "请选择输出文件")
            return
        self.accept()

    def images(self) -> list[Path]:
        result = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            result.append(Path(item.data(Qt.ItemDataRole.UserRole)))
        return result

    def options(self) -> dict:
        return {
            "images": self.images(),
            "out_path": Path(self.out_edit.text().strip()),
            "fixed_a4": self.mode_combo.currentIndex() == 1,
        }


# ================= 拆分 =================


class SplitDialog(QDialog):
    def __init__(self, parent, page_count: int, default_dir: str, base_name: str) -> None:
        super().__init__(parent)
        self._page_count = page_count
        self.setWindowTitle("PDF 拆分")
        self.setMinimumWidth(500)
        form = QFormLayout(self)

        self.range_edit = QLineEdit(f"1-{page_count}")
        self.range_edit.setPlaceholderText("用分号分隔多个输出，例如：1-3;4-6;7-10")
        form.addRow("拆分范围：", self.range_edit)
        form.addRow(QLabel("每个分号分隔的片段会输出为一个独立 PDF。"))

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(default_dir)
        browse = QPushButton("浏览…")
        browse.clicked.connect(self._pick_dir)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(browse)
        form.addRow("输出目录：", dir_row)

        self.name_edit = QLineEdit(base_name)
        form.addRow("文件名前缀：", self.name_edit)

        buttons = _button_box()
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _pick_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择输出目录", self.dir_edit.text())
        if directory:
            self.dir_edit.setText(directory)

    def _on_accept(self) -> None:
        try:
            self.groups()
        except Exception as exc:
            show_error(self, exc)
            return
        self.accept()

    def groups(self) -> list[list[int]]:
        text = self.range_edit.text()
        groups = []
        for part in text.split(";"):
            part = part.strip()
            if part:
                groups.append(parse_page_range(part, self._page_count))
        if not groups:
            raise PdfRangeError("请输入拆分范围，例如：1-3;4-6")
        return groups

    def options(self) -> dict:
        return {
            "groups": self.groups(),
            "out_dir": Path(self.dir_edit.text().strip()),
            "base_name": self.name_edit.text().strip() or "split",
        }


# ================= 水印 =================


def _rotate_point(
    point: tuple[float, float], pivot: tuple[float, float], angle_deg: float
) -> tuple[float, float]:
    """绕 pivot 逆时针旋转，与 PyMuPDF 的旋转方向保持一致。"""
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    dx, dy = point[0] - pivot[0], point[1] - pivot[1]
    return (pivot[0] + dx * cos_a - dy * sin_a, pivot[1] + dx * sin_a + dy * cos_a)


class WatermarkPreview(QWidget):
    """对话框内的实时水印预览：直接在页面底图上叠加绘制，不修改 PDF。"""

    def __init__(self, page_size: tuple[float, float], image: Optional[QImage], parent=None) -> None:
        super().__init__(parent)
        self._page_w = max(1.0, float(page_size[0]))
        self._page_h = max(1.0, float(page_size[1]))
        self._base = image
        self._options: Optional[WatermarkOptions] = None
        self._natural: Optional[tuple[int, int]] = None
        self._pixmap: Optional[QPixmap] = None
        self.setMinimumSize(360, 420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_options(
        self,
        options: WatermarkOptions,
        natural: Optional[tuple[int, int]] = None,
        pixmap: Optional[QPixmap] = None,
    ) -> None:
        self._options = options
        self._natural = natural
        if pixmap is not None:
            self._pixmap = pixmap
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#1f2430"))

        area = self.rect().adjusted(12, 12, -12, -12)
        if area.width() <= 0 or area.height() <= 0:
            return
        scale = min(area.width() / self._page_w, area.height() / self._page_h)
        width = self._page_w * scale
        height = self._page_h * scale
        paper = QRectF(
            area.x() + (area.width() - width) / 2,
            area.y() + (area.height() - height) / 2,
            width,
            height,
        )
        painter.fillRect(paper, QColor("#ffffff"))
        if self._base is not None and not self._base.isNull():
            painter.drawImage(paper, self._base)

        options = self._options
        if options is None:
            return
        try:
            layout = build_layout(options, self._page_w, self._page_h, self._natural)
        except Exception:
            return

        painter.save()
        painter.setClipRect(paper)
        opacity = max(0.0, min(1.0, options.opacity))
        if options.is_image:
            self._paint_image(painter, options, layout, paper, scale, opacity)
        else:
            self._paint_text(painter, options, layout, paper, scale, opacity)
        painter.restore()

    @staticmethod
    def _paint_text(painter, options, layout, paper, scale, opacity) -> None:
        angle = float(options.rotation) % 360
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(max(1, int(round(max(5.0, options.font_size * scale)))))
        painter.setFont(font)
        color = QColor.fromRgbF(*options.color)
        color.setAlphaF(opacity)
        painter.setPen(color)
        metrics = QFontMetricsF(font)
        for instance in layout.instances:
            cx, cy = instance.center
            if layout.pivot is not None:
                cx, cy = _rotate_point((cx, cy), layout.pivot, angle)
            painter.save()
            painter.translate(paper.x() + cx * scale, paper.y() + cy * scale)
            painter.rotate(-angle)
            box = QRectF(
                -layout.width * scale / 2,
                -metrics.height() / 2,
                layout.width * scale,
                metrics.height(),
            )
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, options.text)
            painter.restore()

    def _paint_image(self, painter, options, layout, paper, scale, opacity) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        rotate = int(options.rotation) % 360
        rotate -= rotate % 90
        painter.setOpacity(opacity)
        for instance in layout.instances:
            cx, cy = instance.center
            painter.save()
            painter.translate(paper.x() + cx * scale, paper.y() + cy * scale)
            painter.rotate(-rotate)
            target = QRectF(
                -layout.width * scale / 2,
                -layout.height * scale / 2,
                layout.width * scale,
                layout.height * scale,
            )
            painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            painter.restore()
        painter.setOpacity(1.0)


class WatermarkDialog(QDialog):
    def __init__(
        self,
        parent,
        page_count: int,
        current: int,
        selected_count: int,
        default_dir: str,
        page_size: tuple[float, float] = (595.0, 842.0),
        preview_image: Optional[QImage] = None,
    ) -> None:
        super().__init__(parent)
        self._page_count = page_count
        self._current = current
        self._selected_count = selected_count
        self._default_dir = default_dir
        self._image_natural: Optional[tuple[int, int]] = None
        self._image_pixmap: Optional[QPixmap] = None
        self._page_size = page_size
        self.setWindowTitle("添加水印")
        # 预览需要足够大的纸张区域，按屏幕可用空间取一个较大的初始尺寸
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        width = 1080 if available is None else min(1080, max(900, int(available.width() * 0.9)))
        height = 760 if available is None else min(760, max(520, int(available.height() * 0.92)))
        self.resize(width, height)
        self.setMinimumSize(820, 520)

        outer = QVBoxLayout(self)
        body = QHBoxLayout()
        body.setSpacing(18)
        left = QVBoxLayout()
        body.addLayout(left, 5)

        self.preview = WatermarkPreview(page_size, preview_image)
        body.addWidget(self.preview, 4)
        outer.addLayout(body)

        form = QFormLayout()
        self.type_combo = theme.ArrowComboBox()
        self.type_combo.addItems(["文本水印", "图片水印"])
        form.addRow("类型：", self.type_combo)
        left.addLayout(form)

        self.stack = QStackedWidget()
        left.addWidget(self.stack)

        # 文本页
        text_page = QWidget()
        text_form = QFormLayout(text_page)
        self.text_edit = QLineEdit("机密")
        text_form.addRow("文字：", self.text_edit)
        self.font_spin = QDoubleSpinBox()
        self.font_spin.setRange(6, 200)
        self.font_spin.setValue(40)
        self.font_spin.setSuffix(" pt")
        text_form.addRow("字号：", self.font_spin)
        self.color_button = ColorButton(QColor(220, 60, 60))
        text_form.addRow("颜色：", self.color_button)
        self.stack.addWidget(text_page)

        # 图片页
        image_page = QWidget()
        image_form = QFormLayout(image_page)
        img_row = QHBoxLayout()
        self.image_edit = QLineEdit()
        browse = QPushButton("浏览…")
        browse.clicked.connect(self._pick_image)
        img_row.addWidget(self.image_edit)
        img_row.addWidget(browse)
        image_form.addRow("图片：", img_row)
        image_form.addRow(QLabel("图片水印的旋转角度会取 90° 的整数倍。"))
        self.stack.addWidget(image_page)

        common = QFormLayout()
        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.02, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(0.25)
        common.addRow("不透明度：", self.opacity_spin)

        self.rotation_spin = QSpinBox()
        self.rotation_spin.setRange(0, 359)
        self.rotation_spin.setValue(45)
        self.rotation_spin.setSuffix(" °")
        common.addRow("旋转角度：", self.rotation_spin)

        self.mode_combo = theme.ArrowComboBox()
        self.mode_combo.addItem("单个居中", MODE_SINGLE)
        self.mode_combo.addItem("网格排列", MODE_GRID)
        self.mode_combo.addItem("斜向平铺（铺满整页）", MODE_TILE)
        self.mode_combo.setCurrentIndex(2)
        common.addRow("排版方式：", self.mode_combo)

        grid_row = QWidget()
        grid_layout = QHBoxLayout(grid_row)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_spin = QSpinBox()
        self.rows_spin.setRange(1, 8)
        self.rows_spin.setValue(3)
        self.rows_spin.setPrefix("行数 ")
        self.cols_spin = QSpinBox()
        self.cols_spin.setRange(1, 8)
        self.cols_spin.setValue(3)
        self.cols_spin.setPrefix("列数 ")
        grid_layout.addWidget(self.rows_spin)
        grid_layout.addWidget(self.cols_spin)
        grid_layout.addStretch(1)
        self.grid_widget = grid_row
        self.grid_label = QLabel("水印数量：")
        common.addRow(self.grid_label, grid_row)

        tile_row = QWidget()
        tile_layout = QHBoxLayout(tile_row)
        tile_layout.setContentsMargins(0, 0, 0, 0)
        self.spacing_spin = QSpinBox()
        self.spacing_spin.setRange(0, 400)
        self.spacing_spin.setValue(80)
        self.spacing_spin.setSuffix(" pt")
        tile_layout.addWidget(QLabel("间距"))
        tile_layout.addWidget(self.spacing_spin)
        self.count_label = QLabel("")
        self.count_label.setStyleSheet(theme.muted_text_style())
        tile_layout.addWidget(self.count_label)
        tile_layout.addStretch(1)
        self.tile_widget = tile_row
        self.tile_label = QLabel("平铺间距：")
        common.addRow(self.tile_label, tile_row)

        scope_row = QHBoxLayout()
        self.scope_all = QRadioButton("全部页面")
        self.scope_current = QRadioButton("当前页")
        self.scope_selected = QRadioButton(f"选中页面（{selected_count}）")
        self.scope_all.setChecked(True)
        if selected_count == 0:
            self.scope_selected.setEnabled(False)
        else:
            self.scope_selected.setChecked(True)
        scope_row.addWidget(self.scope_all)
        scope_row.addWidget(self.scope_current)
        scope_row.addWidget(self.scope_selected)
        common.addRow("应用范围：", scope_row)
        left.addLayout(common)
        left.addStretch(1)

        hint = QLabel("右侧为实时预览；写入后可用 Ctrl+Z 撤销。保存时建议另存为新文件。")
        hint.setWordWrap(True)
        hint.setStyleSheet(theme.warning_text_style())
        outer.addWidget(hint)

        buttons = _button_box()
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        self.type_combo.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.type_combo.currentIndexChanged.connect(self._refresh_preview)
        self.text_edit.textChanged.connect(self._refresh_preview)
        self.font_spin.valueChanged.connect(self._refresh_preview)
        self.color_button.color_changed.connect(self._refresh_preview)
        self.opacity_spin.valueChanged.connect(self._refresh_preview)
        self.rotation_spin.valueChanged.connect(self._refresh_preview)
        self.mode_combo.currentIndexChanged.connect(self._sync_mode)
        self.rows_spin.valueChanged.connect(self._refresh_preview)
        self.cols_spin.valueChanged.connect(self._refresh_preview)
        self.spacing_spin.valueChanged.connect(self._refresh_preview)
        self.image_edit.textChanged.connect(self._load_preview_image)
        self._sync_mode()

    def _pick_image(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "选择水印图片", self._default_dir, "图片 (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if name:
            self.image_edit.setText(name)

    def _load_preview_image(self) -> None:
        path = self.image_edit.text().strip()
        self._image_natural = None
        self._image_pixmap = None
        if path:
            try:
                self._image_natural = image_natural_size(Path(path))
            except Exception:
                self._image_natural = None
            pixmap = QPixmap(path)
            if not pixmap.isNull():
                self._image_pixmap = pixmap
        self._refresh_preview()

    def _sync_mode(self) -> None:
        mode = self.mode_combo.currentData()
        is_grid = mode == MODE_GRID
        is_tile = mode == MODE_TILE
        self.grid_label.setVisible(is_grid)
        self.grid_widget.setVisible(is_grid)
        self.tile_label.setVisible(is_tile)
        self.tile_widget.setVisible(is_tile)
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        try:
            options = self.options()
        except Exception:
            return
        self.preview.set_options(options, natural=self._image_natural, pixmap=self._image_pixmap)
        if options.mode == MODE_TILE:
            try:
                count = len(build_layout(options, *self._page_size, natural=self._image_natural).instances)
                self.count_label.setText(f"共 {count} 个")
            except Exception:
                self.count_label.setText("")

    def _on_accept(self) -> None:
        if self.type_combo.currentIndex() == 1 and not self.image_edit.text().strip():
            show_warning(self, "请选择水印图片")
            return
        if self.type_combo.currentIndex() == 0 and not self.text_edit.text().strip():
            show_warning(self, "请输入水印文字")
            return
        self.accept()

    def options(self):
        color = self.color_button.color()
        return WatermarkOptions(
            is_image=self.type_combo.currentIndex() == 1,
            text=self.text_edit.text(),
            font_size=self.font_spin.value(),
            color=(color.redF(), color.greenF(), color.blueF()),
            opacity=self.opacity_spin.value(),
            rotation=self.rotation_spin.value(),
            image_path=Path(self.image_edit.text().strip()) if self.image_edit.text().strip() else None,
            mode=self.mode_combo.currentData(),
            rows=self.rows_spin.value(),
            cols=self.cols_spin.value(),
            spacing=float(self.spacing_spin.value()),
        )

    def pages(self, selected_pages: list[int]) -> list[int]:
        if self.scope_selected.isChecked():
            return list(selected_pages)
        if self.scope_current.isChecked():
            return [self._current]
        return list(range(self._page_count))


# ================= 元信息 =================


class MetadataDialog(QDialog):
    def __init__(self, parent, info, page_count: int, file_size: int, path: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("文档元信息")
        self.setMinimumWidth(480)
        form = QFormLayout(self)

        form.addRow("文件：", QLabel(path))
        form.addRow("页数：", QLabel(str(page_count)))
        form.addRow("大小：", QLabel(f"{file_size / 1024 / 1024:.2f} MB"))
        form.addRow("加密：", QLabel("是" if info.encrypted else "否"))
        form.addRow("创建时间：", QLabel(info.created or "未知"))

        self.title_edit = QLineEdit(info.title)
        self.author_edit = QLineEdit(info.author)
        self.subject_edit = QLineEdit(info.subject)
        form.addRow("标题：", self.title_edit)
        form.addRow("作者：", self.author_edit)
        form.addRow("主题：", self.subject_edit)

        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self) -> tuple[str, str, str]:
        return self.title_edit.text(), self.author_edit.text(), self.subject_edit.text()


# ================= 打印范围 =================


class PrintRangeDialog(QDialog):
    def __init__(self, parent, page_count: int, current: int) -> None:
        super().__init__(parent)
        self._page_count = page_count
        self.setWindowTitle("打印范围")
        self.setMinimumWidth(380)
        layout = QVBoxLayout(self)

        self.all_radio = QRadioButton(f"全部页面（{page_count} 页）")
        self.current_radio = QRadioButton(f"当前页（第 {current + 1} 页）")
        self.custom_radio = QRadioButton("自定义范围")
        self.all_radio.setChecked(True)
        layout.addWidget(self.all_radio)
        layout.addWidget(self.current_radio)
        layout.addWidget(self.custom_radio)

        self.range_edit = QLineEdit()
        self.range_edit.setPlaceholderText("例如：1-3,5")
        self.range_edit.setEnabled(False)
        layout.addWidget(self.range_edit)
        self.custom_radio.toggled.connect(self.range_edit.setEnabled)

        buttons = _button_box()
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._current = current

    def _on_accept(self) -> None:
        try:
            self.pages()
        except Exception as exc:
            show_error(self, exc)
            return
        self.accept()

    def pages(self) -> list[int]:
        if self.all_radio.isChecked():
            return list(range(self._page_count))
        if self.current_radio.isChecked():
            return [self._current]
        return parse_page_range(self.range_edit.text(), self._page_count)


# ================= 幻灯片播放设置 =================


class SlideShowSettingsDialog(QDialog):
    """幻灯片播放设置：显示方式、自动播放与切换间隔。

    起始页不再询问：播放总是从当前页开始，播放中也能在顶部工具栏随时修改，
    所以这里只保留会被记住的偏好项。
    """

    def __init__(
        self,
        parent,
        interval: float = 5.0,
        spread: bool = False,
        autoplay: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("幻灯片播放设置")
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.spread_combo = theme.ArrowComboBox()
        self.spread_combo.addItems(["单页", "双页并排"])
        self.spread_combo.setCurrentIndex(1 if spread else 0)
        self.spread_combo.setToolTip(
            "双页并排：像翻书一样同时显示左右两页（第 1-2 页为一对，翻页一次走两页）"
        )
        form.addRow("显示方式：", self.spread_combo)

        self.autoplay_check = QCheckBox("自动播放（每页停留指定时间后自动翻页）")
        self.autoplay_check.setChecked(bool(autoplay))
        form.addRow("", self.autoplay_check)

        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setRange(1.0, 120.0)
        self.interval_spin.setSingleStep(0.5)
        self.interval_spin.setDecimals(1)
        self.interval_spin.setSuffix(" 秒")
        self.interval_spin.setValue(max(1.0, float(interval)))
        self.interval_spin.setEnabled(self.autoplay_check.isChecked())
        self.autoplay_check.toggled.connect(self.interval_spin.setEnabled)
        form.addRow("切换间隔：", self.interval_spin)

        layout.addLayout(form)

        tip = QLabel(
            "播放总是从当前页开始；播放中可用顶部工具栏随时切换单页/双页、"
            "自动播放、切换间隔，并可用画笔批注。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(theme.muted_text_style())
        layout.addWidget(tip)

        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[bool, bool, float]:
        """返回 (是否双页并排, 是否自动播放, 切换间隔秒数)。"""
        return (
            self.spread_combo.currentIndex() == 1,
            self.autoplay_check.isChecked(),
            self.interval_spin.value(),
        )


def ask_slideshow_settings(
    parent, interval: float = 5.0, spread: bool = False, autoplay: bool = False
) -> Optional[tuple[bool, bool, float]]:
    dialog = SlideShowSettingsDialog(parent, interval, spread, autoplay)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.values()
    return None


class CopyPageSettingsDialog(QDialog):
    """右键「复制当前页到剪贴板」的清晰度设置。"""

    def __init__(self, parent, dpi: int = 200, original: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("复制页面设置")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.dpi_radio = QRadioButton("按指定 DPI 渲染")
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 600)
        self.dpi_spin.setSingleStep(10)
        self.dpi_spin.setSuffix(" DPI")
        self.dpi_spin.setValue(max(72, min(600, int(dpi))))
        row = QHBoxLayout()
        row.addWidget(self.dpi_radio)
        row.addWidget(self.dpi_spin)
        row.addStretch(1)
        form.addRow("渲染清晰度：", row)

        self.original_radio = QRadioButton("原图无损（直接使用页面内嵌图片的原始像素）")
        form.addRow("", self.original_radio)
        layout.addLayout(form)

        self.dpi_radio.setChecked(not original)
        self.original_radio.setChecked(bool(original))
        self.dpi_spin.setEnabled(not original)
        self.original_radio.toggled.connect(lambda checked: self.dpi_spin.setEnabled(not checked))

        tip = QLabel(
            "原图无损只对整页扫描图有效：若该页包含矢量文字或多张图片，"
            "会自动回退到上面的 DPI 渲染。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(theme.muted_text_style())
        layout.addWidget(tip)

        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[bool, int]:
        """返回 (是否原图无损, DPI)。"""
        return self.original_radio.isChecked(), self.dpi_spin.value()


def ask_copy_page_settings(
    parent, dpi: int = 200, original: bool = False
) -> Optional[tuple[bool, int]]:
    dialog = CopyPageSettingsDialog(parent, dpi, original)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.values()
    return None


# ================= 添加页码 =================


class PageNumbersDialog(QDialog):
    """页码位置、格式、起始编号与应用范围。"""

    def __init__(self, parent, page_count: int, current: int, selected_count: int) -> None:
        super().__init__(parent)
        self._page_count = page_count
        self._current = current
        self._selected_count = selected_count
        self.setWindowTitle("添加页码")
        self.setMinimumWidth(480)
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.position_combo = theme.ArrowComboBox()
        for value, label in POSITION_OPTIONS:
            self.position_combo.addItem(label, value)
        form.addRow("位置：", self.position_combo)

        self.format_combo = theme.ArrowComboBox()
        self.format_combo.setEditable(True)
        self.format_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for value, label in FORMAT_OPTIONS:
            self.format_combo.addItem(f"{label}", value)
        if self.format_combo.lineEdit() is not None:
            self.format_combo.lineEdit().setPlaceholderText("可输入自定义格式，如：- {n} -")
        form.addRow("格式：", self.format_combo)

        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 9999)
        self.start_spin.setValue(1)
        form.addRow("起始页码：", self.start_spin)

        self.font_spin = QDoubleSpinBox()
        self.font_spin.setRange(6.0, 72.0)
        self.font_spin.setDecimals(1)
        self.font_spin.setValue(10.0)
        self.font_spin.setSuffix(" pt")
        form.addRow("字号：", self.font_spin)

        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.0, 200.0)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setValue(24.0)
        self.margin_spin.setSuffix(" pt")
        self.margin_spin.setToolTip("页码距页面边缘的距离")
        form.addRow("页边距：", self.margin_spin)

        self.color_button = ColorButton(QColor(64, 64, 64))
        form.addRow("颜色：", self.color_button)

        scope_row = QHBoxLayout()
        self.scope_all = QRadioButton("全部页面")
        self.scope_current = QRadioButton("当前页")
        self.scope_selected = QRadioButton(f"选中页面（{selected_count}）")
        self.scope_all.setChecked(True)
        if selected_count == 0:
            self.scope_selected.setEnabled(False)
        scope_row.addWidget(self.scope_all)
        scope_row.addWidget(self.scope_current)
        scope_row.addWidget(self.scope_selected)
        form.addRow("应用范围：", scope_row)

        tip = QLabel(
            "格式里 {n} 表示当前页码，{total} 表示最后一页的页码。"
            "页码会写入页面内容，可用 Ctrl+Z 撤销；保存时建议另存为新文件。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(theme.muted_text_style())
        form.addRow(tip)

        buttons = _button_box()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def options(self) -> PageNumberOptions:
        color = self.color_button.color()
        index = self.format_combo.currentIndex()
        if index >= 0 and self.format_combo.currentText() == self.format_combo.itemText(index):
            number_format = str(self.format_combo.itemData(index) or "{n}")
        else:
            number_format = self.format_combo.currentText().strip() or "{n}"
        return PageNumberOptions(
            position=str(self.position_combo.currentData() or "bottom-center"),
            number_format=number_format,
            start=int(self.start_spin.value()),
            font_size=float(self.font_spin.value()),
            margin=float(self.margin_spin.value()),
            color=(color.redF(), color.greenF(), color.blueF()),
        )

    def pages(self, selected_pages: list[int]) -> list[int]:
        if self.scope_selected.isChecked():
            return list(selected_pages)
        if self.scope_current.isChecked():
            return [self._current]
        return list(range(self._page_count))


# ================= 导出文本 =================


class ExportTextDialog(QDialog):
    """把 PDF 文字层导出为 txt。"""

    def __init__(self, parent, page_count: int, default_path: str) -> None:
        super().__init__(parent)
        self._page_count = page_count
        self.setWindowTitle("导出文本")
        self.setMinimumWidth(560)
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.range_edit = QLineEdit()
        self.range_edit.setPlaceholderText("留空 = 全部页面；例如：1-3,5,8-10")
        form.addRow("页码范围：", self.range_edit)

        path_row = QHBoxLayout()
        self.path_edit = QLineEdit(default_path)
        browse = QPushButton("浏览…")
        browse.clicked.connect(self._pick_path)
        path_row.addWidget(self.path_edit)
        path_row.addWidget(browse)
        form.addRow("输出文件：", path_row)

        self.headings_check = QCheckBox("每页前添加「第 N 页」分隔标题")
        self.headings_check.setChecked(page_count > 1)
        form.addRow("", self.headings_check)

        tip = QLabel("只导出 PDF 自带的文字层；扫描件没有文字层，需要先做 OCR 识别翻译。")
        tip.setWordWrap(True)
        tip.setStyleSheet(theme.muted_text_style())
        form.addRow(tip)

        buttons = _button_box()
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _pick_path(self) -> None:
        name, _ = QFileDialog.getSaveFileName(
            self, "导出文本", self.path_edit.text().strip(), "文本文件 (*.txt)"
        )
        if name:
            if Path(name).suffix.lower() != ".txt":
                name += ".txt"
            self.path_edit.setText(name)

    def _on_accept(self) -> None:
        try:
            parse_page_range(self.range_edit.text(), self._page_count, allow_empty=True)
        except Exception as exc:
            show_error(self, exc)
            return
        if not self.path_edit.text().strip():
            show_warning(self, "请选择输出文件")
            return
        self.accept()

    def options(self) -> dict:
        pages = parse_page_range(self.range_edit.text(), self._page_count, allow_empty=True)
        if not pages:
            pages = list(range(self._page_count))
        return {
            "pages": pages,
            "out_path": Path(self.path_edit.text().strip()),
            "page_headings": self.headings_check.isChecked(),
        }
