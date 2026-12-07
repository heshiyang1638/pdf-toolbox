"""应用入口：创建 QApplication 与主窗口。"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QTimer, QTranslator
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from . import APP_NAME, ORG_NAME
from .core.logging_setup import (
    Timer,
    install_excepthooks,
    install_qt_message_handler,
    setup_logging,
)
from .core.performance import disable_background_throttling
from .core.runtime_deps import activate as activate_runtime_deps
from .core.settings import AppSettings
from .ui.main_window import MainWindow
from .ui.resources import app_icon
from .ui.theme import DEFAULT_THEME_KEY, apply_theme


_TRANSLATORS: list[QTranslator] = []


def _install_translators(app: QApplication) -> None:
    """加载 Qt 自带中文翻译，让标准按钮与内置对话框显示中文。"""
    path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for name in ("qtbase_zh_CN", "qt_zh_CN"):
        translator = QTranslator(app)
        if translator.load(name, path):
            app.installTranslator(translator)
            _TRANSLATORS.append(translator)


def _notify_uncaught(text: str) -> None:
    """未捕获异常：完整的 traceback 交给错误弹窗，可复制或去日志里查看。"""
    from .ui import dialogs

    last = text.strip().splitlines()[-1] if text.strip() else "未知错误"
    dialogs.show_error(
        None,
        "程序遇到未处理的异常",
        f"{last}\n\n完整信息已写入运行日志。",
        full_text=text,
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    # 尽早配置日志与崩溃记录：即使后面初始化失败，也能在 logs 目录里留痕
    setup_logging()
    # 关闭 Windows 11 的后台执行节流：最小化时 OCR/渲染不应变慢
    disable_background_throttling()
    startup_timer = Timer()
    # 按需安装的 ONNX Runtime 在 <应用目录>/deps 里，必须先于任何 onnxruntime 导入
    activate_runtime_deps()
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    _install_translators(app)

    font = QFont("Microsoft YaHei UI", 9)
    app.setFont(font)
    app.setWindowIcon(app_icon())

    settings = AppSettings()
    theme_key = str(settings.value("theme", DEFAULT_THEME_KEY) or DEFAULT_THEME_KEY)
    apply_theme(app, theme_key)

    install_qt_message_handler()
    install_excepthooks(_notify_uncaught)

    window = MainWindow(settings)
    window.show()
    logging.getLogger("pdftool").info(
        "主窗口已显示，启动耗时 %s（含运行库激活）", startup_timer.text()
    )

    if len(argv) > 1:
        candidate = Path(argv[1])
        if candidate.exists() and candidate.suffix.lower() == ".pdf":
            QTimer.singleShot(0, lambda: window.open_path(candidate))

    return app.exec()
