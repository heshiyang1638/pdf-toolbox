"""运行日志查看与导出。"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.logging_setup import crash_logs, export_logs, log_dir, log_file, recent_log_text


class LogDialog(QDialog):
    """查看最近日志，可复制、导出，也能直接打开日志目录。"""

    def __init__(self, parent: Optional[QWidget] = None, extra_text: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("运行日志")
        self.setMinimumSize(720, 460)
        screen = QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            self.resize(
                min(960, max(680, int(area.width() * 0.8))),
                min(720, max(440, int(area.height() * 0.75))),
            )
        self._extra_text = extra_text
        self._build_ui()
        self.reload()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        head = QHBoxLayout()
        self.path_label = QLabel(str(log_file()))
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path_label.setStyleSheet("color: palette(windowText); font-size: 12px;")
        head.addWidget(self.path_label, 1)
        open_button = QPushButton("打开目录")
        open_button.clicked.connect(self._open_dir)
        head.addWidget(open_button)
        layout.addLayout(head)

        self.viewer = QPlainTextEdit()
        self.viewer.setReadOnly(True)
        self.viewer.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(9)
        self.viewer.setFont(font)
        layout.addWidget(self.viewer, 1)

        self.crash_label = QLabel("")
        self.crash_label.setWordWrap(True)
        self.crash_label.setStyleSheet("color: palette(windowText); font-size: 12px;")
        layout.addWidget(self.crash_label)

        buttons = QHBoxLayout()
        refresh = QPushButton("刷新")
        refresh.clicked.connect(self.reload)
        buttons.addWidget(refresh)
        copy_all = QPushButton("复制全部")
        copy_all.clicked.connect(self._copy_all)
        buttons.addWidget(copy_all)
        export = QPushButton("导出日志…")
        export.clicked.connect(self._export)
        buttons.addWidget(export)
        buttons.addStretch(1)
        close = QPushButton("关闭")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    # ==================== 操作 ====================

    def reload(self) -> None:
        text = recent_log_text()
        if self._extra_text:
            text = f"{self._extra_text}\n\n{text}"
            self._extra_text = ""
        self.viewer.setPlainText(text)
        bar = self.viewer.verticalScrollBar()
        bar.setValue(bar.maximum())
        crashes = crash_logs(only_crashes=True)
        if crashes:
            self.crash_label.setText(
                f"检测到 {len(crashes)} 个闪退日志（{crashes[0].name}），"
                "导出时会一并打包。"
            )
        else:
            self.crash_label.setText("")

    def _copy_all(self) -> None:
        QGuiApplication.clipboard().setText(self.viewer.toPlainText())
        self.crash_label.setText("日志已复制到剪贴板。")

    def _open_dir(self) -> None:
        try:
            os.startfile(str(log_dir()))  # noqa: S606 - Windows 打开资源管理器
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "提示", f"无法打开日志目录：{exc}")

    def _export(self) -> None:
        default = str(log_dir() / f"PdfTool日志_{datetime.now():%Y%m%d_%H%M%S}.txt")
        name, selected = QFileDialog.getSaveFileName(
            self,
            "导出日志",
            default,
            "文本日志 (*.txt *.log);;压缩包 (*.zip)",
        )
        if not name:
            return
        try:
            path = export_logs(Path(name))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        QMessageBox.information(self, "已导出", f"日志已保存到：\n{path}")


def open_log_dialog(parent: Optional[QWidget] = None, extra_text: str = "") -> None:
    dialog = LogDialog(parent, extra_text)
    dialog.exec()
