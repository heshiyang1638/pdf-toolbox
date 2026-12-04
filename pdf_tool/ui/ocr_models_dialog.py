"""「模型与依赖」对话框：下载 / 删除离线模型，查看运行环境。"""

from __future__ import annotations

import importlib
import os
from typing import Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core import runtime_deps
from ..core.settings import AppSettings
from ..core.tasks import JobRunner
from ..ocr import (
    CATALOG,
    DOWNLOAD_SOURCES,
    ModelEntry,
    delete_model,
    entry_urls,
    import_model,
    install_model,
    is_installed,
    model_path,
    models_root,
    source_label,
)
from ..ocr import onnx_ocr
from ..ocr.offline_ocr import availability
from . import dialogs
from .theme import ArrowComboBox, current_theme


# 说明文字统一用正文色 + 12px，避免低对比度灰色看不清
NOTE_STYLE = "color: palette(windowText); font-size: 12px;"


def _size_text(entry: ModelEntry) -> str:
    return f"约 {entry.size_mb} MB" if entry.size_mb else "大小未知"


class OcrModelsDialog(QDialog):
    def __init__(
        self,
        settings: AppSettings,
        jobs: JobRunner,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self._jobs = jobs
        self._task = None
        self._running_entry: Optional[ModelEntry] = None
        self._running_action = ""
        self._rows: dict[str, dict] = {}
        self._runtime_buttons: list[QPushButton] = []
        self._runtime_before: set[str] = set()
        self.setWindowTitle("OCR 模型与依赖")
        self.setMinimumWidth(620)
        # 小屏 / 高缩放时不让窗口超出可用区域，否则底部按钮点不到
        screen = QApplication.primaryScreen()
        width, height = 760, 820
        if screen is not None:
            area = screen.availableGeometry()
            width = min(width, max(620, area.width() - 80))
            height = min(height, max(520, area.height() - 80))
        self.resize(width, height)
        self._build_ui()
        self._refresh()

    # ==================== 通用卡片 ====================

    def _card(self, padding: int = 14, spacing: int = 7) -> tuple[QFrame, QVBoxLayout]:
        """统一的圆角卡片：模型条目与运行依赖都用它，避免一屏杂乱的硬边框。"""
        theme = current_theme()
        frame = QFrame()
        frame.setObjectName("card")
        frame.setStyleSheet(
            "QFrame#card {"
            f" background: {theme.surface};"
            f" border: 1px solid {theme.border};"
            " border-radius: 10px; }"
        )
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(padding, padding, padding, padding)
        layout.setSpacing(spacing)
        return frame, layout

    def _section(self, title_text: str, note: str = "") -> QWidget:
        theme = current_theme()
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(2, 8, 2, 0)
        row.setSpacing(8)
        title = QLabel(title_text)
        title.setStyleSheet("font-weight: 600; font-size: 13px;")
        row.addWidget(title)
        if note:
            hint = QLabel(note)
            hint.setWordWrap(True)
            hint.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
            hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            row.addWidget(hint, 1)
        else:
            row.addStretch(1)
        return holder

    def _set_badge(self, label: QLabel, text: str, installed: bool) -> None:
        """状态徽章：已安装用绿色胶囊，未安装用灰色，比一列纯文字更好扫。"""
        theme = current_theme()
        label.setText(text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if installed:
            color = "#56d364" if theme.dark else "#2e8b57"
            label.setStyleSheet(
                f"color: {color}; background: rgba(58, 157, 93, 0.16);"
                " border-radius: 8px; padding: 2px 9px; font-size: 11px; font-weight: 600;"
            )
        else:
            label.setStyleSheet(
                f"color: {theme.text_muted}; background: {theme.surface_alt};"
                " border-radius: 8px; padding: 2px 9px; font-size: 11px;"
            )

    # ==================== 界面 ====================

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)

        title = QLabel(
            "OCR / 翻译模型与按需安装的运行库都存放在应用目录内，删除安装文件夹即可卸载；"
            "本地大模型由 LM Studio / llama.cpp 自己管理，这里只提供下载页和用法说明。"
        )
        title.setWordWrap(True)
        title.setStyleSheet(NOTE_STYLE)
        root.addWidget(title)

        # 存储位置与下载源放在同一张卡片里，不再是一行行散落的控件
        info_card, info_layout = self._card(12, 8)
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        path_caption = QLabel("存放位置")
        path_caption.setStyleSheet("font-weight: 600;")
        path_row.addWidget(path_caption)
        self.path_edit = QLabel(str(models_root()))
        self.path_edit.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path_edit.setStyleSheet(NOTE_STYLE)
        path_row.addWidget(self.path_edit, 1)
        self.open_dir_button = QPushButton("打开目录")
        self.open_dir_button.clicked.connect(self._open_dir)
        path_row.addWidget(self.open_dir_button)
        self.refresh_button = QPushButton("刷新状态")
        self.refresh_button.clicked.connect(self._refresh_clicked)
        path_row.addWidget(self.refresh_button)
        info_layout.addLayout(path_row)

        source_row = QHBoxLayout()
        source_row.setSpacing(8)
        source_caption = QLabel("下载源")
        source_caption.setStyleSheet("font-weight: 600;")
        source_row.addWidget(source_caption)
        self.source_combo = ArrowComboBox()
        for key, label, _endpoint in DOWNLOAD_SOURCES:
            self.source_combo.addItem(label, key)
        self.source_combo.setToolTip(
            "hf-mirror.com 是国内镜像，推荐；huggingface.co 需要能访问外网；"
            "ModelScope 适合单文件 GGUF 模型。"
        )
        source_row.addWidget(self.source_combo, 1)
        source_note = QLabel("下载失败时可换一个源重试")
        source_note.setStyleSheet(NOTE_STYLE)
        source_row.addWidget(source_note)
        info_layout.addLayout(source_row)
        root.addWidget(info_card)
        # 换下载源时同步刷新每行的下载地址
        self.source_combo.currentIndexChanged.connect(self._refresh)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.list_layout = QVBoxLayout(body)
        self.list_layout.setContentsMargins(0, 0, 6, 0)
        self.list_layout.setSpacing(10)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        groups = (
            ("ocr", "OCR 识别模型", "扫描件识别用；PDF 自带文字层时无需下载"),
            ("llm", "本地大模型（外部）", "由 LM Studio 加载，本程序不保存模型文件"),
            ("mt", "离线翻译模型", "没有网络时自动兜底"),
        )
        for kind, group_title, group_note in groups:
            entries = [entry for entry in CATALOG if entry.kind == kind]
            if not entries:
                continue
            self.list_layout.addWidget(self._section(group_title, group_note))
            for entry in entries:
                self.list_layout.addWidget(self._make_row(entry))

        # 运行依赖也放进滚动区，窗口不高时整页一起滚动，不会把按钮挤出屏幕
        self.list_layout.addWidget(self._section("运行依赖", "按需下载，装到应用目录内"))
        self.dep_layout = QVBoxLayout()
        self.dep_layout.setSpacing(8)
        self.list_layout.addLayout(self.dep_layout)
        self.list_layout.addStretch(1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("取消操作")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        buttons.addWidget(self.cancel_button)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.accept)
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

    def _make_row(self, entry: ModelEntry) -> QWidget:
        theme = current_theme()
        frame, layout = self._card(14, 7)

        # 标题与状态徽章同一行，状态一眼可见
        head = QHBoxLayout()
        head.setSpacing(10)
        title = QLabel(entry.label)
        title.setWordWrap(True)
        title.setStyleSheet("font-weight: 600; font-size: 13px;")
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        head.addWidget(title, 1)
        status = QLabel("")
        head.addWidget(status, 0)
        layout.addLayout(head)

        note = QLabel(f"{_size_text(entry)}　·　{entry.note}")
        note.setWordWrap(True)
        note.setTextFormat(Qt.TextFormat.PlainText)
        note.setStyleSheet(f"color: {theme.text_muted}; font-size: 12px;")
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(note)

        if entry.kind == "llm":
            location_text = "存放位置：LM Studio / llama.cpp 的模型目录（本程序不保存模型文件）"
        else:
            location_text = f"存放位置：{model_path(entry)}"
            if entry.runtime:
                location_text += f"　运行方式：{entry.runtime}"
        location = QLabel(location_text)
        location.setWordWrap(True)
        location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        location.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
        location.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(location)

        url_label = QLabel("")
        url_label.setWordWrap(True)
        url_label.setTextFormat(Qt.TextFormat.PlainText)
        url_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        url_label.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
        url_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(url_label)

        if entry.manual_hint:
            hint = QLabel(entry.manual_hint)
            hint.setWordWrap(True)
            hint.setTextFormat(Qt.TextFormat.PlainText)
            hint.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
            hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(hint)

        # 按钮单独一行并靠右，窗口变窄时不会和状态文字互相挤压
        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addStretch(1)

        download_button = QPushButton("打开下载页" if entry.kind == "llm" else "下载")
        download_button.setFixedWidth(96 if entry.kind == "llm" else 84)
        download_button.setStyleSheet("font-weight: 600;")
        if entry.kind == "llm":
            download_button.clicked.connect(
                lambda _checked=False, e=entry: self._open_model_page(e)
            )
        else:
            download_button.clicked.connect(
                lambda _checked=False, e=entry: self._download(e)
            )
        actions.addWidget(download_button)

        import_button = QPushButton("导入本地…")
        import_button.setFixedWidth(96)
        import_button.setToolTip(
            "选择已经下载好的模型文件或目录，程序会复制到上面的存放位置"
        )
        import_button.clicked.connect(lambda _checked=False, e=entry: self._import(e))
        actions.addWidget(import_button)
        # 翻译模型需要转 CTranslate2，导入目录还涉及格式判断，先只给 OCR 开放；
        # 大模型由 LM Studio 管理，不需要导入本程序
        if entry.kind in ("mt", "llm"):
            import_button.setVisible(False)

        delete_button = QPushButton("删除")
        delete_button.setFixedWidth(64)
        delete_button.clicked.connect(lambda _checked=False, e=entry: self._remove(e))
        actions.addWidget(delete_button)
        if entry.kind == "llm":
            delete_button.setVisible(False)
        layout.addLayout(actions)

        self._rows[entry.key] = {
            "entry": entry,
            "status": status,
            "url": url_label,
            "download": download_button,
            "import": import_button,
            "delete": delete_button,
        }
        return frame

    def _build_runtime_row(self) -> QWidget:
        """ONNX Runtime 不随包分发：按需下载到 deps，卸载时删应用目录即可。"""
        theme = current_theme()
        frame, layout = self._card(14, 8)

        head = QHBoxLayout()
        head.setSpacing(10)
        title = QLabel("ONNX Runtime")
        title.setStyleSheet("font-weight: 600; font-size: 13px;")
        head.addWidget(title)
        subtitle = QLabel("PP-OCRv6 运行库，按需下载")
        subtitle.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
        head.addWidget(subtitle, 1)
        status = QLabel("")
        head.addWidget(status, 0)
        layout.addLayout(head)

        # 先按本机显卡 / CUDA 环境给出推荐，再让用户自己选
        env = runtime_deps.detect_cuda()
        recommended = runtime_deps.recommended_key(env)
        installed = runtime_deps.installed_components()
        active = runtime_deps.active_key()
        onnx_ok, onnx_note = onnx_ocr.availability()
        self._set_badge(status, "已启用" if active else "未安装", bool(active))

        machine = QLabel(runtime_deps.cuda_summary(env))
        machine.setWordWrap(True)
        machine.setTextFormat(Qt.TextFormat.PlainText)
        machine.setStyleSheet(NOTE_STYLE)
        machine.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(machine)

        advice = QLabel(runtime_deps.recommendation_note(env))
        advice.setWordWrap(True)
        advice.setStyleSheet(
            f"color: {'#56d364' if theme.dark else '#2e8b57'}; font-size: 12px;"
        )
        advice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(advice)

        if active:
            item = runtime_deps.spec(active)
            version = str((installed.get(active) or {}).get("version") or "")
            state = QLabel(f"当前启用：{item.label if item else active} {version}".strip())
            state.setWordWrap(True)
            state.setStyleSheet(
                f"color: {'#56d364' if theme.dark else '#2e8b57'}; font-size: 12px;"
            )
            state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(state)
            location = QLabel(f"安装位置：{runtime_deps.install_dir(active)}")
            location.setWordWrap(True)
            location.setTextFormat(Qt.TextFormat.PlainText)
            location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            location.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
            location.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(location)
        else:
            state = QLabel(
                "需要 ONNX 引擎时下载下面的运行库；PDF 文字层和 Tesseract 不受影响。"
            )
            state.setWordWrap(True)
            state.setStyleSheet(NOTE_STYLE)
            state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(state)

        warning = runtime_deps.active_warning(active, env)
        if warning:
            warn = QLabel(warning)
            warn.setWordWrap(True)
            warn.setTextFormat(Qt.TextFormat.PlainText)
            warn.setStyleSheet("color: #c0392b; font-size: 12px;")
            warn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(warn)

        if not onnx_ok:
            note = QLabel(onnx_note)
            note.setWordWrap(True)
            note.setTextFormat(Qt.TextFormat.PlainText)
            note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            note.setStyleSheet(NOTE_STYLE)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            layout.addWidget(note)

        for item in runtime_deps.SPECS:
            info = installed.get(item.key) or {}
            # 每个运行库一张浅色子卡片：名称、版本、按钮各归其位
            sub = QFrame()
            sub.setObjectName("subcard")
            sub.setStyleSheet(
                "QFrame#subcard {"
                f" background: {theme.surface_alt};"
                " border-radius: 8px; }"
            )
            sub_layout = QVBoxLayout(sub)
            sub_layout.setContentsMargins(10, 8, 10, 8)
            sub_layout.setSpacing(5)

            top = QHBoxLayout()
            top.setSpacing(8)
            name = QLabel(item.label)
            name.setWordWrap(True)
            name.setStyleSheet("font-weight: 600;")
            name.setToolTip(item.note)
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            top.addWidget(name, 1)
            if item.key == recommended:
                tag = QLabel("推荐")
                tag.setStyleSheet(
                    f"color: {theme.accent}; background: {theme.accent_quiet};"
                    " border-radius: 8px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
                top.addWidget(tag)
            badge = QLabel("")
            self._set_badge(badge, "已安装" if info else "未安装", bool(info))
            top.addWidget(badge)
            sub_layout.addLayout(top)

            details: list[str] = []
            if info:
                version = str(info.get("version") or "")
                if version:
                    details.append(f"版本 {version}")
                size_mb = int(info.get("bytes") or 0) / 1048576
                if size_mb:
                    details.append(f"{size_mb:.0f} MB")
                if not runtime_deps.is_compatible(item.key):
                    details.append("旧版 Python 文件，需重新下载")
            else:
                details.append(item.size_hint)
            if details:
                detail = QLabel("　·　".join(details))
                detail.setWordWrap(True)
                detail.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
                detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                sub_layout.addWidget(detail)

            buttons = QHBoxLayout()
            buttons.setSpacing(8)
            buttons.addStretch(1)

            if info and item.key != active and runtime_deps.is_compatible(item.key):
                switch = QPushButton("设为当前")
                switch.setFixedWidth(84)
                switch.setToolTip("切换后重启程序生效")
                switch.setEnabled(self._task is None)
                switch.clicked.connect(
                    lambda _checked=False, k=item.key: self._switch_runtime(k)
                )
                self._runtime_buttons.append(switch)
                buttons.addWidget(switch)

            download = QPushButton("重新下载" if info else "下载")
            download.setFixedWidth(84)
            download.setToolTip(item.note)
            download.setEnabled(self._task is None)
            download.setStyleSheet("font-weight: 600;")
            download.clicked.connect(
                lambda _checked=False, k=item.key: self._install_runtime(k)
            )
            self._runtime_buttons.append(download)
            buttons.addWidget(download)

            if info:
                delete = QPushButton("删除")
                delete.setFixedWidth(64)
                delete.setEnabled(self._task is None)
                delete.clicked.connect(
                    lambda _checked=False, k=item.key: self._remove_runtime(k)
                )
                self._runtime_buttons.append(delete)
                buttons.addWidget(delete)
            sub_layout.addLayout(buttons)
            layout.addWidget(sub)

        source = QLabel(
            "下载地址（清华镜像）："
            "https://pypi.tuna.tsinghua.edu.cn/simple/onnxruntime/　"
            "https://pypi.tuna.tsinghua.edu.cn/simple/onnxruntime-gpu/"
        )
        source.setWordWrap(True)
        source.setTextFormat(Qt.TextFormat.PlainText)
        source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        source.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
        source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(source)
        return frame

    def _build_dep_rows(self) -> None:
        while self.dep_layout.count():
            item = self.dep_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        deep = availability()
        self._runtime_buttons = []
        self.dep_layout.addWidget(self._build_runtime_row())
        self.dep_layout.addWidget(
            self._section("深度 OCR 依赖", "按需安装 PyTorch 与模型运行库，装在应用目录内")
        )
        theme = current_theme()

        # PyTorch 版本：默认 CPU；检测到合适的 NVIDIA 显卡才允许 GPU
        picker = QFrame()
        picker.setObjectName("depCard")
        picker.setStyleSheet(
            "QFrame#depCard {"
            f" background: {theme.surface};"
            f" border: 1px solid {theme.border};"
            " border-radius: 10px; }"
        )
        picker_layout = QVBoxLayout(picker)
        picker_layout.setContentsMargins(14, 10, 14, 10)
        picker_layout.setSpacing(5)
        row = QHBoxLayout()
        row.setSpacing(8)
        caption = QLabel("PyTorch 版本")
        caption.setStyleSheet("font-weight: 600;")
        row.addWidget(caption)
        self.pytorch_combo = ArrowComboBox()
        self.pytorch_combo.addItem("CPU 版（推荐，约 1.5 GB）", "cpu")
        env = runtime_deps.detect_cuda()
        gpu_ok, gpu_note = runtime_deps.gpu_torch_supported(env)
        self.pytorch_combo.addItem("GPU 版（CUDA 12，约 6 GB）", "gpu")
        if not gpu_ok:
            model = self.pytorch_combo.model()
            item = model.item(1) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(False)
        row.addWidget(self.pytorch_combo, 1)
        picker_layout.addLayout(row)
        gpu_hint = QLabel(gpu_note)
        gpu_hint.setWordWrap(True)
        gpu_hint.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
        gpu_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        picker_layout.addWidget(gpu_hint)
        self.dep_layout.addWidget(picker)

        engines = (
            ("manga_ocr", "manga-ocr（日语漫画）"),
            ("hayai_ocr", "hayai-ocr（日/中/韩）"),
        )
        for key, label in engines:
            ok, command = deep.get(key, (False, ""))
            project, _module, size_hint = runtime_deps.PYTHON_ENGINES[key]
            sub = QFrame()
            sub.setObjectName("depCard")
            sub.setStyleSheet(
                "QFrame#depCard {"
                f" background: {theme.surface};"
                f" border: 1px solid {theme.border};"
                " border-radius: 10px; }"
            )
            row_layout = QVBoxLayout(sub)
            row_layout.setContentsMargins(14, 10, 14, 10)
            row_layout.setSpacing(5)

            top = QHBoxLayout()
            top.setSpacing(8)
            name = QLabel(label)
            name.setWordWrap(True)
            name.setStyleSheet("font-weight: 600;")
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            top.addWidget(name, 1)
            badge = QLabel("")
            self._set_badge(badge, "已安装" if ok else "未安装", ok)
            top.addWidget(badge)
            row_layout.addLayout(top)

            note = QLabel(f"依赖 {project}；{size_hint}")
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {theme.text_muted}; font-size: 11px;")
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            row_layout.addWidget(note)

            actions = QHBoxLayout()
            actions.setSpacing(8)
            actions.addStretch(1)
            install = QPushButton("重新安装" if ok else "一键安装")
            install.setFixedWidth(96)
            install.setToolTip(f"安装到 {runtime_deps.python_deps_dir()}；手动命令：{command}")
            install.setEnabled(self._task is None)
            install.setStyleSheet("font-weight: 600;")
            install.clicked.connect(
                lambda _checked=False, k=key: self._install_py_engine(k)
            )
            self._runtime_buttons.append(install)
            actions.addWidget(install)
            row_layout.addLayout(actions)
            self.dep_layout.addWidget(sub)

        if runtime_deps.python_deps_installed():
            cleanup = QPushButton("删除已安装的深度 OCR 依赖")
            cleanup.setEnabled(self._task is None)
            cleanup.clicked.connect(self._remove_python_deps)
            self._runtime_buttons.append(cleanup)
            self.dep_layout.addWidget(cleanup)

    # ==================== 状态 ====================

    def _refresh(self) -> None:
        # 运行库是程序运行中才装进来的：重新激活一次，新下载的模块才能 import
        importlib.invalidate_caches()
        try:
            runtime_deps.activate()
        except Exception:  # noqa: BLE001
            pass
        source = self.source_combo.currentData() or "hf-mirror"
        for key, row in self._rows.items():
            entry = row["entry"]
            if entry.kind == "llm":
                # 大模型由 LM Studio / llama.cpp 管理，这里只提供下载页和用法说明
                self._set_badge(row["status"], "外部模型", False)
                row["download"].setText("打开下载页")
                row["download"].setEnabled(self._task is None)
                prefix = (
                    "下载地址（固定 ModelScope）："
                    if entry.source == "modelscope"
                    else f"下载地址（{source_label(source)}）："
                )
                row["url"].setText(prefix + "　".join(entry_urls(entry, source)))
                row["url"].setVisible(True)
                continue
            installed = is_installed(entry)
            self._set_badge(
                row["status"], "已下载" if installed else "未下载", installed
            )
            row["download"].setText("重新下载" if installed else "下载")
            row["delete"].setEnabled(installed)
            row["download"].setEnabled(self._task is None)
            row["import"].setEnabled(self._task is None)
            prefix = (
                f"下载地址（固定 ModelScope）："
                if entry.source == "modelscope"
                else f"下载地址（{source_label(source)}）："
            )
            row["url"].setText(prefix + "　".join(entry_urls(entry, source)))
            # 已下载后下载地址只是噪音，先收起来，减少卡片里的文字密度
            row["url"].setVisible(not installed)
        self._build_dep_rows()

    def _refresh_clicked(self) -> None:
        """手动刷新：重新扫描模型与会话，并把结果写进状态栏，点了有反馈。"""
        # 用户可能刚装完 CUDA，这里强制重新检测一次
        env = runtime_deps.detect_cuda(force=True)
        onnx_ocr.reset_cache()
        self._refresh()
        installed = sum(1 for row in self._rows.values() if is_installed(row["entry"]))
        onnx_ok, _note = onnx_ocr.availability()
        runtime = runtime_deps.active_key()
        runtime_text = f"运行库 {runtime} 可用" if runtime else "运行库未安装"
        recommended = runtime_deps.spec(runtime_deps.recommended_key(env))
        advice = f"推荐 {recommended.label}" if recommended else ""
        self.status.setText(
            f"已重新检测：模型 {installed}/{len(self._rows)} 个已下载；{runtime_text}；"
            f"{advice}；ONNX 引擎{'可用' if onnx_ok else '仍缺模型文件（见上方提示）'}。"
        )

    def _set_running(self, running: bool) -> None:
        for row in self._rows.values():
            row["download"].setEnabled(not running)
            row["import"].setEnabled(not running)
            row["delete"].setEnabled(not running and is_installed(row["entry"]))
        for button in self._runtime_buttons:
            button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(not running)
        self.refresh_button.setEnabled(not running)
        self.open_dir_button.setEnabled(not running)
        self.source_combo.setEnabled(not running)
        self.progress.setVisible(running)

    # ==================== 操作 ====================

    def _open_dir(self) -> None:
        path = models_root()
        try:
            os.startfile(str(path))  # noqa: S606 - Windows 打开资源管理器
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, exc)

    def _download(self, entry: ModelEntry) -> None:
        if self._task is not None:
            return
        source = self.source_combo.currentData() or "hf-mirror"
        actual = entry.source or source
        self._running_entry = entry
        self._running_action = "download"
        self.status.setText(f"准备从 {source_label(actual)} 下载：{entry.label}")
        self.progress.setRange(0, 0)
        self._set_running(True)
        self._task = self._jobs.start(install_model, entry, source=source)
        self._task.signals.progress.connect(self._on_progress)
        self._task.signals.finished.connect(self._on_finished)
        self._task.signals.failed.connect(self._on_failed)

    def _open_model_page(self, entry: ModelEntry) -> None:
        """大模型不下载到程序目录：打开浏览器下载页，并说明在 LM Studio 里怎么用。"""
        source = self.source_combo.currentData() or "hf-mirror"
        urls = entry_urls(entry, source)
        url = urls[0] if urls else ""
        if url:
            QDesktopServices.openUrl(QUrl(url))
        box = QMessageBox(self)
        box.setWindowTitle("本地大模型（GGUF）")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("已打开下载页：\n" + (url or "（当前下载源没有可用地址）"))
        box.setInformativeText(
            "下载 .gguf 文件后这样使用：\n"
            "1. 在 LM Studio 里用「My Models → Import」选择该文件，"
            "或直接放进 LM Studio 自己的模型目录；\n"
            "2. 加载模型并启动本地服务器（默认 http://127.0.0.1:1234/v1）；\n"
            "3. 回到「OCR 识别翻译」，翻译服务选「Sakura 轻小说模型」，"
            "服务地址填上面的地址即可。\n\n"
            "不需要把模型放进本程序的 models 目录——程序只通过 HTTP 接口调用，"
            "模型位置由 LM Studio 决定。"
        )
        box.exec()
        self.status.setText("已打开模型下载页；下载后在 LM Studio 里加载即可")

    def _import(self, entry: ModelEntry) -> None:
        if self._task is not None:
            return
        if entry.files:
            # PP-OCRv6 是单个 .onnx 文件，不是目录
            name, _ = QFileDialog.getOpenFileName(
                self,
                f"选择「{entry.label}」的模型文件",
                str(models_root()),
                "ONNX 模型 (*.onnx);;所有文件 (*)",
            )
        else:
            name = QFileDialog.getExistingDirectory(
                self, f"选择「{entry.label}」的模型目录", str(models_root())
            )
        if not name:
            return
        self._running_entry = entry
        self._running_action = "import"
        self.status.setText(f"准备导入：{name}")
        self.progress.setRange(0, 0)
        self._set_running(True)
        self._task = self._jobs.start(import_model, entry, name)
        self._task.signals.progress.connect(self._on_progress)
        self._task.signals.finished.connect(self._on_finished)
        self._task.signals.failed.connect(self._on_failed)

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.progress.setRange(0, 100)
            self.progress.setValue(int(current * 100 / total))
        else:
            self.progress.setRange(0, 0)
        self.status.setText(message)

    def _on_finished(self, result) -> None:
        action = self._running_action
        self._task = None
        self._running_entry = None
        self._running_action = ""
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.progress.setVisible(False)
        self._set_running(False)
        prefix = {
            "import": "导入完成",
            "runtime": "运行库安装完成",
            "pydeps": "深度 OCR 依赖安装完成",
        }.get(action, "下载完成")
        message = f"{prefix}：{result}"
        if action == "runtime" and self._runtime_before:
            # 已经有一个版本在用时，Python 进程里可能已经加载了旧 DLL
            message += "；重启程序后生效"
        self._runtime_before = set()
        self.status.setText(message)
        self._refresh()

    def _on_failed(self, message: str) -> None:
        action = self._running_action
        self._task = None
        self._running_entry = None
        self._running_action = ""
        self._runtime_before = set()
        self.progress.setVisible(False)
        self._set_running(False)
        title = {
            "import": "导入失败",
            "runtime": "运行库安装失败",
            "pydeps": "依赖安装失败",
        }.get(action, "下载失败")
        self.status.setText(title)
        self._refresh()
        cleaned = message.split(": ", 1)[1] if ": " in message else message
        if "取消" in cleaned:
            # 用户主动取消不算失败，不弹错误框
            self.status.setText("已取消操作")
            return
        dialogs.show_error(self, title, cleaned)

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self.status.setText("正在取消…")
            self.cancel_button.setEnabled(False)

    def _remove(self, entry: ModelEntry) -> None:
        if QMessageBox.question(
            self,
            "删除模型",
            f"确定删除「{entry.label}」的本地文件吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_model(entry)
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, exc)
            return
        self._refresh()

    def _install_runtime(self, key: str) -> None:
        if self._task is not None:
            return
        item = runtime_deps.spec(key)
        label = item.label if item else key
        self._runtime_before = set(runtime_deps.installed_components())
        self._running_entry = None
        self._running_action = "runtime"
        self.status.setText(f"准备下载：{label}")
        self.progress.setRange(0, 0)
        self._set_running(True)
        self._task = self._jobs.start(runtime_deps.install_runtime, key)
        self._task.signals.progress.connect(self._on_progress)
        self._task.signals.finished.connect(self._on_finished)
        self._task.signals.failed.connect(self._on_failed)

    def _install_py_engine(self, key: str) -> None:
        if self._task is not None:
            return
        project, _module, _hint = runtime_deps.PYTHON_ENGINES[key]
        use_gpu = str(self.pytorch_combo.currentData() or "cpu") == "gpu"
        self._running_entry = None
        self._running_action = "pydeps"
        self.status.setText(
            f"正在安装 {project} 的依赖（{'GPU' if use_gpu else 'CPU'} 版 PyTorch，"
            "首次下载体积较大，请耐心等待）…"
        )
        self.progress.setRange(0, 0)
        self._set_running(True)
        self._task = self._jobs.start(
            runtime_deps.install_python_engine, key, use_gpu
        )
        self._task.signals.progress.connect(self._on_progress)
        self._task.signals.finished.connect(self._on_finished)
        self._task.signals.failed.connect(self._on_failed)

    def _remove_python_deps(self) -> None:
        if QMessageBox.question(
            self,
            "删除深度 OCR 依赖",
            "确定删除已安装的 PyTorch 与 OCR 依赖吗？\n删除后需要重新安装才能使用 manga-ocr / hayai-ocr。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            path = runtime_deps.remove_python_deps()
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, exc)
            return
        self.status.setText(f"已删除深度 OCR 依赖：{path}")
        self._refresh()

    def _switch_runtime(self, key: str) -> None:
        try:
            runtime_deps.set_active(key)
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, exc)
            return
        item = runtime_deps.spec(key)
        self.status.setText(f"已切换为 {item.label if item else key}，重启程序后生效")
        self._refresh()

    def _remove_runtime(self, key: str) -> None:
        item = runtime_deps.spec(key)
        label = item.label if item else key
        if QMessageBox.question(
            self,
            "删除运行库",
            f"确定删除「{label}」吗？删除后 ONNX 引擎不能再用，直到重新下载。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            runtime_deps.remove_runtime(key)
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, exc)
            return
        self.status.setText(f"已删除：{label}")
        self._refresh()

    def reject(self) -> None:  # noqa: N802
        if self._task is not None:
            QMessageBox.information(self, "正在处理", "请先等下载或导入完成，或点「取消操作」。")
            return
        super().reject()
