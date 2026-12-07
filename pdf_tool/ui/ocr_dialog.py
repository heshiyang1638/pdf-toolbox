"""「OCR 识别翻译」对话框：两套工作流 + 可选 OCR 引擎 + 可选翻译服务。"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.renderer import RenderSource
from ..core.settings import AppSettings, as_bool
from ..core.tasks import JobRunner
from ..ocr import (
    PROVIDERS,
    WORKFLOWS,
    OcrOptions,
    OcrTranslationResult,
    available_engines,
    engine_info,
    engine_summary,
    engine_supports,
    get_workflow,
    local_mt_models,
    mt_model_label,
    provider_label,
    run_ocr_translation,
)
from ..ocr import plan
from ..ocr import prompts as prompt_presets
from ..ocr.engines import EngineField
from ..ocr.models import DOC_MODE_DOCUMENT, DOC_MODE_MANGA
from ..ocr.model_store import models_root
from ..ocr.translate import ONLINE_SERVICES, PROVIDER_ONLINE, Field, resolve_online_service
from ..ocr.online_ocr import vision_default_prompt
from ..ops.page_ops import parse_page_range
from . import dialogs
from .ocr_models_dialog import OcrModelsDialog
from .theme import ArrowComboBox, current_theme


# ==================== 动态参数表单 ====================

# 说明文字统一用正文色 + 12px，避免低对比度灰色看不清
NOTE_STYLE = "color: palette(windowText); font-size: 12px;"

# 日志按类别着色：错误、警告、成功、识别、翻译、拟声词、明细、耗时各用一种颜色，
# 阶段和异常扫一眼就能分开，而不是整屏一个颜色
_LOG_ERROR_WORDS = ("失败", "错误", "异常", "无法", "不可用", "缺少", "未安装")
_LOG_SFX_WORDS = ("拟声词", "音效")
_LOG_WARN_WORDS = ("跳过", "保留原文", "没能翻译", "警告", "超时", "取消", "重试")
_LOG_OK_WORDS = ("完成", "成功", "已保存", "已生成", "已导出", "已导入", "已切换")
_LOG_TRANSLATE_WORDS = ("翻译", "译文")
_LOG_OCR_WORDS = ("识别", "OCR", "检测", "引擎")
_LOG_INFO_WORDS = ("耗时", "统计", "服务：", "处理方式", "块")


def _log_color(message: str) -> str:
    theme = current_theme()
    dark = theme.dark
    text = message.lstrip()
    if any(word in message for word in _LOG_ERROR_WORDS):
        return "#ff7b72" if dark else "#c0392b"
    # 拟声词行也带「保留原文」，放在警告前面，用橙色和真正的警告区分开
    if any(word in message for word in _LOG_SFX_WORDS):
        return "#ffa657" if dark else "#b35c00"
    if any(word in message for word in _LOG_WARN_WORDS):
        return "#e3b341" if dark else "#b26a00"
    if any(word in message for word in _LOG_OK_WORDS):
        return "#56d364" if dark else "#2e8b57"
    if text.startswith("原文"):
        return "#bc8cff" if dark else "#8250df"
    if text.startswith("译文"):
        return "#7ee787" if dark else "#1a7f37"
    if any(word in message for word in _LOG_TRANSLATE_WORDS):
        return "#d2a8ff" if dark else "#8250df"
    if any(word in message for word in _LOG_OCR_WORDS):
        return "#79c0ff" if dark else "#0969da"
    if message.startswith("第 "):
        return "#56d4dd" if dark else "#0f6f74"
    if any(word in message for word in _LOG_INFO_WORDS):
        return "#8b949e" if dark else "#6e7781"
    return theme.text


class DynamicForm(QWidget):
    """按 Field / EngineField 描述自动生成输入行。"""

    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(6)
        self.widgets: dict[str, QWidget] = {}
        self._browse_buttons: list[QPushButton] = []

    def rebuild(
        self,
        fields: tuple[Field | EngineField, ...],
        values: Optional[dict[str, str]] = None,
        choices: Optional[dict[str, list[tuple[str, str]]]] = None,
    ) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        self.widgets = {}
        self._browse_buttons = []
        values = values or {}
        choices = choices or {}
        for field in fields:
            value = values.get(field.key, "")
            if not value:
                value = field.default
            widget = self._make_widget(field, value, choices.get(field.key, []))
            if widget is None:
                continue
            if field.tooltip:
                widget.setToolTip(field.tooltip)
            self.widgets[field.key] = widget
            self.form.addRow(f"{field.label}：", widget)
            self._connect_changed(widget)
        self.setVisible(bool(fields))

    def _connect_changed(self, widget: QWidget) -> None:
        """参数一改，界面上的「当前方案」就跟着刷新。"""
        edit = getattr(widget, "_edit", None)
        if isinstance(edit, QLineEdit):
            edit.textChanged.connect(lambda *_: self.changed.emit())
        elif isinstance(widget, QLineEdit):
            widget.textChanged.connect(lambda *_: self.changed.emit())
        elif isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(lambda *_: self.changed.emit())
        elif isinstance(widget, QPlainTextEdit):
            widget.textChanged.connect(lambda: self.changed.emit())

    def _make_widget(self, field: Field | EngineField, value: str, choices: list[tuple[str, str]]):
        kind = field.kind
        if kind == "combo" or kind == "model":
            combo = ArrowComboBox()
            options = choices if kind == "model" else list(field.options)
            if kind == "model" and not options:
                options = [("（还没有下载本地模型）", "")]
            for item in options:
                # Field/EngineField 的 options 是 (参数值, 显示文字)，
                # 模型列表 choices 是 (显示文字, 路径)，这里统一成
                # addItem(label, data) 需要的顺序
                label, data = item if kind == "model" else (item[1], item[0])
                combo.addItem(label, data)
            index = combo.findData(value)
            if index < 0 and value and kind != "model":
                # 旧版本把显示文字误存成了参数值（例如「CUDA 显卡」），按文字找回正确项
                index = combo.findText(value)
            if index < 0 and value:
                combo.addItem(value, value)
                index = combo.count() - 1
            combo.setCurrentIndex(max(0, index))
            if kind == "model":
                combo.setToolTip("在「模型与依赖」里下载 OPUS-MT / M2M100 / NLLB 后即可离线翻译")
            return combo
        if kind in ("folder", "file"):
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            edit = QLineEdit(value)
            edit.setPlaceholderText(field.placeholder)
            layout.addWidget(edit, 1)
            button = QPushButton("浏览…")
            button.setFixedWidth(70)
            button.clicked.connect(partial(self._browse, edit, kind))
            layout.addWidget(button)
            self._browse_buttons.append(button)
            row.setFocusProxy(edit)
            row._edit = edit  # type: ignore[attr-defined]
            return row
        if kind == "multiline":
            edit = QPlainTextEdit()
            edit.setFixedHeight(56)
            edit.setPlainText(value)
            edit.setPlaceholderText(field.placeholder)
            edit.setTabChangesFocus(True)
            return edit
        edit = QLineEdit(value)
        edit.setPlaceholderText(field.placeholder)
        if kind == "password":
            edit.setEchoMode(QLineEdit.EchoMode.Password)
        return edit

    def _browse(self, edit: QLineEdit, kind: str) -> None:
        current = edit.text().strip()
        if kind == "folder":
            path = QFileDialog.getExistingDirectory(
                self, "选择目录", current or str(models_root())
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择文件", current, "可执行文件 (*.exe);;所有文件 (*)"
            )
        if path:
            edit.setText(path)

    def values(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for key, widget in self.widgets.items():
            row_edit = getattr(widget, "_edit", None)
            if isinstance(row_edit, QLineEdit):
                result[key] = row_edit.text().strip()
            elif isinstance(widget, QLineEdit):
                result[key] = widget.text().strip()
            elif isinstance(widget, QComboBox):
                result[key] = str(widget.currentData() or "").strip()
            elif isinstance(widget, QPlainTextEdit):
                result[key] = widget.toPlainText().strip()
        return result

    def set_editable(self, enabled: bool) -> None:
        for widget in self.widgets.values():
            widget.setEnabled(enabled)
        for button in self._browse_buttons:
            button.setEnabled(enabled)


# ==================== 对话框 ====================


class OcrTranslateDialog(QDialog):
    log_line = Signal(str)

    def __init__(
        self,
        source: Path,
        page_count: int,
        settings: AppSettings,
        jobs: JobRunner,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._source = Path(source)
        self._page_count = page_count
        self._settings = settings
        self._jobs = jobs
        self._task = None
        self._loading = False
        self._active_workflow = get_workflow(
            str(settings.value("ocr/last_workflow", "en") or "en")
        ).key
        self._active_mode = self._active_workflow
        self._active_engine = "auto"
        self._active_provider = "auto"
        self._legacy_online_service = ""
        self._engine_infos: list = []
        self._engine_map: dict = {}
        self._prompt_loading = False
        self._prompt_editable = True
        self._prompt_lang = "en"
        self._imported_prompts: list[dict] = []

        self.setWindowTitle("OCR 识别翻译")
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        # 按可用屏幕区域收缩，避免窗口右侧/底部跑到屏幕或任务栏下面
        self.setMinimumSize(760, 520)
        screen = self.screen()
        area = screen.availableGeometry() if screen is not None else None
        width, height = 1240, 860
        if area is not None:
            width = min(width, max(760, area.width() - 60))
            height = min(height, max(520, area.height() - 60))
        self.resize(width, height)
        if area is not None:
            self.move(area.center() - self.rect().center())
        self._build_ui()
        self._connect_signals()
        self._refresh_engine_list(force=False)
        if str(settings.value("ocr/last_mode", "") or "") == "vision":
            self._load_vision()
        else:
            self._load_workflow(self._active_workflow)
        self._restore_output_paths()

    # ==================== 构建 ====================

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        header.addWidget(QLabel("翻译工作流："))
        self.radio_en = QRadioButton("英译中")
        self.radio_en.setProperty("wf_key", "en")
        self.radio_ja = QRadioButton("日译中")
        self.radio_ja.setProperty("wf_key", "ja")
        self.radio_vision = QRadioButton("AI 视觉整页")
        self.radio_vision.setProperty("wf_key", "vision")
        self.radio_vision.setToolTip(
            "整页交给视觉大模型：一次完成找气泡、识别、理解上下文和翻译"
        )
        self.workflow_group = QButtonGroup(self)
        self.workflow_group.addButton(self.radio_en)
        self.workflow_group.addButton(self.radio_ja)
        self.workflow_group.addButton(self.radio_vision)
        header.addWidget(self.radio_en)
        header.addWidget(self.radio_ja)
        header.addWidget(self.radio_vision)
        header.addStretch(1)
        root.addLayout(header)

        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(NOTE_STYLE)
        root.addWidget(self.hint_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 6, 0)
        body_layout.setSpacing(10)

        file_form = QFormLayout()
        file_form.setSpacing(7)
        source_row = QWidget()
        source_layout = QHBoxLayout(source_row)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.setSpacing(6)
        self.source_edit = QLineEdit(str(self._source))
        source_layout.addWidget(self.source_edit, 1)
        self.source_browse = QPushButton("浏览…")
        self.source_browse.setFixedWidth(70)
        source_layout.addWidget(self.source_browse)
        file_form.addRow("源 PDF：", source_row)

        self.pages_edit = QLineEdit()
        self.pages_edit.setPlaceholderText("留空 = 全部页面；例如 1-5,8,10-12")
        file_form.addRow("页码范围：", self.pages_edit)

        self.doc_mode_combo = ArrowComboBox()
        self.doc_mode_combo.addItem("漫画 / 图文混排", DOC_MODE_MANGA)
        self.doc_mode_combo.addItem("文献 / 纯文字", DOC_MODE_DOCUMENT)
        file_form.addRow("文档类型：", self.doc_mode_combo)

        dpi_row = QWidget()
        dpi_layout = QHBoxLayout(dpi_row)
        dpi_layout.setContentsMargins(0, 0, 0, 0)
        dpi_layout.setSpacing(10)
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(120, 1200)
        self.dpi_spin.setSingleStep(10)
        self.dpi_spin.setSuffix(" DPI")
        self.dpi_spin.setToolTip(
            "扫描件识别前的渲染精度。300 DPI 适合大多数漫画；小字或低清扫描可以提到 "
            "400-600，字更清楚但识别更慢、内存占用更高。"
        )
        dpi_layout.addWidget(self.dpi_spin)
        self.native_dpi_check = QCheckBox("原生（按扫描图原始像素）")
        self.native_dpi_check.setToolTip(
            "勾选后，整页扫描图按它自身的像素尺寸渲染，不再固定 DPI；"
            "原图低于 300 DPI 时自动补到 300，避免小字识别率下降。"
            "矢量页或拼图页仍使用左侧的 DPI。"
        )
        dpi_layout.addWidget(self.native_dpi_check)
        dpi_layout.addStretch(1)
        file_form.addRow("渲染分辨率：", dpi_row)

        self.prefer_text_check = QCheckBox("优先使用 PDF 自带的文字层（数字版文档推荐）")
        file_form.addRow("", self.prefer_text_check)

        self.order_combo = ArrowComboBox()
        self.order_combo.addItem("逐页识别并翻译（默认，边处理边出结果）", 0)
        self.order_combo.addItem("先全部识别，再逐页翻译（上下文更连贯）", 1)
        self.order_combo.setToolTip(
            "逐页处理：每页识别完立即翻译并回填，开始后更快看到结果。\n"
            "先识别全部：等所有页面识别完再统一翻译，AI/DeepL 能拿到整份文档的上下文，"
            "人名和术语更统一，但开始看到结果会更晚。"
        )
        self.order_combo.currentIndexChanged.connect(lambda *_: self._refresh_plan())
        file_form.addRow("处理方式：", self.order_combo)
        body_layout.addLayout(file_form)

        # ---- AI 视觉整页（独立工作流：整页交给视觉大模型）----
        self.vision_box = QGroupBox("AI 视觉整页")
        vision_layout = QVBoxLayout(self.vision_box)
        vision_layout.setSpacing(8)
        vision_note = QLabel(
            "每一页渲染成图片后整页发给视觉大模型，一次完成找气泡、识别文字、"
            "理解上下文和翻译；需要支持图片输入的 OpenAI 兼容接口。"
        )
        vision_note.setWordWrap(True)
        vision_note.setStyleSheet(NOTE_STYLE)
        vision_layout.addWidget(vision_note)

        vision_lang_row = QHBoxLayout()
        vision_lang_row.setSpacing(8)
        vision_lang_row.addWidget(QLabel("原文语言："))
        self.vision_lang = ArrowComboBox()
        self.vision_lang.addItem("英文 → 中文", "en")
        self.vision_lang.addItem("日文 → 中文", "ja")
        self.vision_lang.addItem("其他语言（自动判断）→ 中文", "auto")
        self.vision_lang.currentIndexChanged.connect(self._on_vision_lang_changed)
        vision_lang_row.addWidget(self.vision_lang, 1)
        vision_layout.addLayout(vision_lang_row)

        self._vision_fields = (
            EngineField(
                "api_base",
                "服务地址",
                "http://127.0.0.1:1234/v1",
                default="http://127.0.0.1:1234/v1",
                tooltip="LM Studio / Ollama / vLLM 等 OpenAI 兼容视觉接口",
            ),
            EngineField("model", "模型名", "例如 qwen2.5-vl-7b-instruct"),
            EngineField("api_key", "API Key", "本地服务可留空", kind="password"),
        )
        self.vision_form = DynamicForm()
        self.vision_form.rebuild(self._vision_fields, {})
        self.vision_form.changed.connect(self._refresh_plan)
        vision_layout.addWidget(self.vision_form)

        prompt_head = QHBoxLayout()
        prompt_head.setSpacing(8)
        prompt_head.addWidget(QLabel("提示词模板（可直接修改，需保留 JSON 输出要求）："))
        prompt_head.addStretch(1)
        self.vision_reset_prompt = QPushButton("恢复内置")
        self.vision_reset_prompt.setFixedWidth(84)
        self.vision_reset_prompt.clicked.connect(self._reset_vision_prompt)
        prompt_head.addWidget(self.vision_reset_prompt)
        vision_layout.addLayout(prompt_head)

        self.vision_prompt = QPlainTextEdit()
        self.vision_prompt.setFixedHeight(150)
        self.vision_prompt.setPlainText(vision_default_prompt("en"))
        self.vision_prompt.textChanged.connect(lambda: self._refresh_plan())
        vision_layout.addWidget(self.vision_prompt)

        vision_layout.addWidget(QLabel("补充说明（可留空，会追加在提示词后面）："))
        self.vision_extra = QPlainTextEdit()
        self.vision_extra.setFixedHeight(60)
        self.vision_extra.setPlaceholderText(
            "例如：人名统一为海绵宝宝、派大星；拟声词保留英文；气泡外的招牌也要翻译"
        )
        self.vision_extra.textChanged.connect(lambda: self._refresh_plan())
        vision_layout.addWidget(self.vision_extra)

        vision_hint = QLabel(
            "内置规则：返回每个气泡的原文和中文译文，坐标用 0-1000 归一化；"
            "拟声词保留原文；跳过页码、logo 和水印。每页一次请求，页数多时耗时和费用线性增加。"
        )
        vision_hint.setWordWrap(True)
        vision_hint.setStyleSheet(NOTE_STYLE)
        vision_layout.addWidget(vision_hint)
        body_layout.addWidget(self.vision_box)

        # ---- OCR 引擎 ----
        self.engine_box = QGroupBox("OCR 引擎")
        engine_layout = QVBoxLayout(self.engine_box)
        engine_layout.setSpacing(8)
        engine_row = QHBoxLayout()
        self.engine_combo = ArrowComboBox()
        engine_row.addWidget(self.engine_combo, 1)
        self.engine_refresh = QPushButton("刷新检测")
        self.engine_refresh.setFixedWidth(88)
        engine_row.addWidget(self.engine_refresh)
        self.models_button = QPushButton("模型与依赖…")
        engine_row.addWidget(self.models_button)
        engine_layout.addLayout(engine_row)
        self.engine_form = DynamicForm()
        engine_layout.addWidget(self.engine_form)
        self.engine_status = QLabel("")
        self.engine_status.setWordWrap(True)
        self.engine_status.setStyleSheet(NOTE_STYLE)
        engine_layout.addWidget(self.engine_status)
        body_layout.addWidget(self.engine_box)

        # ---- 翻译服务 ----
        self.provider_box = QGroupBox("翻译服务")
        provider_layout = QVBoxLayout(self.provider_box)
        provider_layout.setSpacing(8)
        provider_row = QHBoxLayout()
        self.provider_combo = ArrowComboBox()
        self._refresh_provider_list()
        provider_row.addWidget(self.provider_combo, 1)
        provider_layout.addLayout(provider_row)
        self.provider_note = QLabel("")
        self.provider_note.setWordWrap(True)
        self.provider_note.setStyleSheet(NOTE_STYLE)
        provider_layout.addWidget(self.provider_note)
        self.provider_form = DynamicForm()
        provider_layout.addWidget(self.provider_form)

        # ---- 提示词（本地大模型 / OpenAI 兼容接口才用得到）----
        self.prompt_box = QGroupBox("提示词")
        prompt_layout = QVBoxLayout(self.prompt_box)
        prompt_layout.setSpacing(6)
        prompt_top = QHBoxLayout()
        prompt_top.setSpacing(6)
        prompt_top.addWidget(QLabel("预设："))
        self.prompt_combo = ArrowComboBox()
        prompt_top.addWidget(self.prompt_combo, 1)
        self.prompt_import = QPushButton("导入…")
        self.prompt_import.setFixedWidth(70)
        self.prompt_import.setToolTip("导入自己的提示词模板（.json）")
        prompt_top.addWidget(self.prompt_import)
        self.prompt_export = QPushButton("导出…")
        self.prompt_export.setFixedWidth(70)
        self.prompt_export.setToolTip("把当前大框里的提示词保存成 .json 模板，下次可以再导入")
        prompt_top.addWidget(self.prompt_export)
        prompt_layout.addLayout(prompt_top)

        prompt_columns = QHBoxLayout()
        prompt_columns.setSpacing(10)
        left_column = QVBoxLayout()
        left_column.setSpacing(4)
        left_column.addWidget(QLabel("系统提示词（可直接修改）："))
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setFixedHeight(150)
        self.prompt_edit.setPlaceholderText("这里显示所选预设的完整提示词，可以直接改；清空则使用内置默认提示词")
        left_column.addWidget(self.prompt_edit)
        prompt_columns.addLayout(left_column, 2)

        right_column = QVBoxLayout()
        right_column.setSpacing(4)
        right_column.addWidget(QLabel("补充说明（可留空）："))
        self.prompt_extra = QPlainTextEdit()
        self.prompt_extra.setFixedHeight(150)
        self.prompt_extra.setPlaceholderText("例如：漫画《海贼王》，路飞、索隆按通用译名；角色说话比较随意")
        right_column.addWidget(self.prompt_extra)
        prompt_columns.addLayout(right_column, 1)
        prompt_layout.addLayout(prompt_columns)

        self.prompt_note = QLabel("")
        self.prompt_note.setWordWrap(True)
        self.prompt_note.setStyleSheet(NOTE_STYLE)
        self.prompt_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        prompt_layout.addWidget(self.prompt_note)
        provider_layout.addWidget(self.prompt_box)
        body_layout.addWidget(self.provider_box)

        # ---- 当前方案（把抽象选项翻译成看得懂的一句话）----
        plan_box = QGroupBox("当前方案（同时写入运行日志）")
        plan_layout = QVBoxLayout(plan_box)
        plan_layout.setSpacing(6)
        self.plan_label = QLabel("")
        self.plan_label.setWordWrap(True)
        self.plan_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.plan_label.setStyleSheet(NOTE_STYLE)
        plan_layout.addWidget(self.plan_label)
        body_layout.addWidget(plan_box)

        # ---- 输出 ----
        output_form = QFormLayout()
        output_form.setSpacing(7)
        pdf_row = QWidget()
        pdf_layout = QHBoxLayout(pdf_row)
        pdf_layout.setContentsMargins(0, 0, 0, 0)
        pdf_layout.setSpacing(6)
        self.output_edit = QLineEdit()
        pdf_layout.addWidget(self.output_edit, 1)
        self.output_browse = QPushButton("另存为…")
        self.output_browse.setFixedWidth(82)
        pdf_layout.addWidget(self.output_browse)
        output_form.addRow("输出 PDF：", pdf_row)

        self.export_text_check = QCheckBox("同时导出对照文本（原文 + 译文）")
        output_form.addRow("", self.export_text_check)

        text_row = QWidget()
        text_layout = QHBoxLayout(text_row)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(6)
        self.text_edit = QLineEdit()
        text_layout.addWidget(self.text_edit, 1)
        self.text_browse = QPushButton("选择…")
        self.text_browse.setFixedWidth(70)
        text_layout.addWidget(self.text_browse)
        output_form.addRow("对照文本：", text_row)
        body_layout.addLayout(output_form)
        body_layout.addStretch(1)

        scroll.setWidget(body)

        # 右侧：状态 + 日志 + 进度，窗口拉宽后互不挤压
        right_panel = QWidget()
        right_panel.setFixedWidth(380)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        self.status_label = QLabel("等待开始")
        self.status_label.setWordWrap(True)
        right_layout.addWidget(self.status_label)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setPlaceholderText("运行日志会显示在这里")
        right_layout.addWidget(self.log_view, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        right_layout.addWidget(self.progress)

        columns = QHBoxLayout()
        columns.setSpacing(14)
        columns.addWidget(scroll, 1)
        columns.addWidget(right_panel)
        root.addLayout(columns, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.start_button = QPushButton("开始识别翻译")
        self.start_button.setDefault(True)
        buttons.addWidget(self.start_button)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.setEnabled(False)
        buttons.addWidget(self.cancel_button)
        self.open_button = QPushButton("打开结果")
        self.open_button.setEnabled(False)
        buttons.addWidget(self.open_button)
        self.close_button = QPushButton("关闭")
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

    # ==================== 信号 ====================

    def _connect_signals(self) -> None:
        self.workflow_group.buttonClicked.connect(self._on_workflow_clicked)
        self.source_browse.clicked.connect(self._browse_source)
        self.source_edit.editingFinished.connect(self._on_source_edited)
        self.output_browse.clicked.connect(self._browse_output)
        self.text_browse.clicked.connect(self._browse_text)
        self.export_text_check.toggled.connect(self.text_edit.setEnabled)
        self.export_text_check.toggled.connect(self.text_browse.setEnabled)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        self.engine_refresh.clicked.connect(self._refresh_engines_clicked)
        self.models_button.clicked.connect(self._open_models)
        self.engine_form.changed.connect(self._refresh_plan)
        self.provider_form.changed.connect(self._refresh_plan)
        self.provider_form.changed.connect(self._update_provider_note)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.prompt_combo.currentIndexChanged.connect(self._on_prompt_preset_changed)
        self.prompt_import.clicked.connect(self._import_prompt)
        self.prompt_export.clicked.connect(self._export_prompt)
        self.prompt_edit.textChanged.connect(self._on_prompt_text_edited)
        self.start_button.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self._cancel)
        self.open_button.clicked.connect(self._open_result)
        self.close_button.clicked.connect(self.reject)
        self.log_line.connect(self._append_log)
        self.text_edit.setEnabled(False)
        self.text_browse.setEnabled(False)

    # ==================== 设置读写 ====================

    def _load_workflow(self, key: str) -> None:
        self._loading = True
        workflow = get_workflow(key)
        self._active_workflow = workflow.key
        self._active_mode = workflow.key
        self.radio_en.setChecked(workflow.key == "en")
        self.radio_ja.setChecked(workflow.key == "ja")
        self.radio_vision.setChecked(False)
        self.hint_label.setText(workflow.hint)
        # 语言变了：日本漫画专用引擎、Sakura 这类只做日译的模式要先隐藏
        self._refresh_engine_list(force=False)
        self._refresh_provider_list()

        prefix = f"ocr/{workflow.key}"
        doc_mode = str(self._settings.value(f"{prefix}/doc_mode", DOC_MODE_DOCUMENT) or "")
        index = self.doc_mode_combo.findData(doc_mode)
        self.doc_mode_combo.setCurrentIndex(max(0, index))
        try:
            dpi = int(self._settings.value(f"{prefix}/dpi", 200) or 200)
        except (TypeError, ValueError):
            dpi = 200
        self.dpi_spin.setValue(max(120, min(1200, dpi)))
        self.native_dpi_check.setChecked(
            as_bool(self._settings.value(f"{prefix}/dpi_native", False))
        )
        self.prefer_text_check.setChecked(
            as_bool(self._settings.value(f"{prefix}/prefer_text_layer", True))
        )
        self.order_combo.setCurrentIndex(
            1 if as_bool(self._settings.value(f"{prefix}/recognize_first", False)) else 0
        )

        engine = str(self._settings.value(f"{prefix}/engine", "auto") or "auto")
        index = self.engine_combo.findData(engine)
        self.engine_combo.setCurrentIndex(max(0, index))
        self._active_engine = str(self.engine_combo.currentData() or "auto")
        self._load_engine_params(self._active_engine)

        provider = str(self._settings.value(f"{prefix}/provider", "auto") or "auto")
        self._legacy_online_service = ""
        if provider in ONLINE_SERVICES:
            # 旧版本把谷歌 / MyMemory / DeepL 当成三个独立方案，现在合并成一个入口
            self._legacy_online_service = provider
            provider = PROVIDER_ONLINE
        if provider not in PROVIDERS:
            provider = "auto"
        index = self.provider_combo.findData(provider)
        self.provider_combo.setCurrentIndex(max(0, index))
        self._active_provider = str(self.provider_combo.currentData() or "auto")
        self._load_provider_params(self._active_provider)
        self._update_prompt_box()
        self._set_ui_mode(False)

        self._loading = False
        self._update_engine_status()
        self._update_provider_note()
        self._refresh_plan()

    def _set_ui_mode(self, vision: bool) -> None:
        """AI 视觉整页模式：隐藏 OCR 引擎与翻译服务，只显示视觉模型配置。"""
        self.vision_box.setVisible(vision)
        self.engine_box.setVisible(not vision)
        self.provider_box.setVisible(not vision)
        self.order_combo.setEnabled(not vision)
        self.prefer_text_check.setEnabled(not vision)

    def _load_vision(self) -> None:
        """加载「AI 视觉整页」模式：先按语言复用通用设置，再切到视觉配置。"""
        lang = str(self._settings.value("ocr/vision/source_lang", "en") or "en")
        if lang not in ("en", "ja", "auto"):
            lang = "en"
        base_lang = lang if lang in ("en", "ja") else "en"
        self._load_workflow(base_lang)
        self._loading = True
        self._active_mode = "vision"
        self.radio_en.setChecked(False)
        self.radio_ja.setChecked(False)
        self.radio_vision.setChecked(True)
        self.hint_label.setText(
            "整页交给视觉大模型：自动找气泡、识别文字、理解上下文并翻译；"
            "适合扫描漫画，每页一次请求。"
        )
        index = self.vision_lang.findData(lang)
        self.vision_lang.setCurrentIndex(max(0, index))
        prefix = "ocr/vision"
        values = {
            field.key: str(self._settings.value(f"{prefix}/{field.key}", "") or "")
            for field in self._vision_fields
        }
        if not values.get("api_base"):
            values["api_base"] = "http://127.0.0.1:1234/v1"
        self.vision_form.rebuild(self._vision_fields, values)
        prompt = str(self._settings.value(f"{prefix}/prompt", "") or "").strip()
        self.vision_prompt.setPlainText(prompt or vision_default_prompt(lang))
        self.vision_extra.setPlainText(
            str(self._settings.value(f"{prefix}/prompt_extra", "") or "")
        )
        self._set_ui_mode(True)
        self._loading = False
        self._refresh_plan()

    def _save_vision_settings(self) -> None:
        prefix = "ocr/vision"
        self._settings.set_value(
            f"{prefix}/source_lang", str(self.vision_lang.currentData() or "en")
        )
        for key, value in self.vision_form.values().items():
            self._settings.set_value(f"{prefix}/{key}", value)
        self._settings.set_value(f"{prefix}/prompt", self.vision_prompt.toPlainText().strip())
        self._settings.set_value(
            f"{prefix}/prompt_extra", self.vision_extra.toPlainText().strip()
        )

    def _on_vision_lang_changed(self) -> None:
        if self._loading:
            return
        lang = str(self.vision_lang.currentData() or "en")
        current = self.vision_prompt.toPlainText().strip()
        defaults = {
            vision_default_prompt(code).strip() for code in ("en", "ja", "auto")
        }
        # 只有用户没改过提示词时，才跟着语言切换内置模板
        if not current or current in defaults:
            self.vision_prompt.setPlainText(vision_default_prompt(lang))
        self._refresh_plan()

    def _reset_vision_prompt(self) -> None:
        lang = str(self.vision_lang.currentData() or "en")
        self.vision_prompt.setPlainText(vision_default_prompt(lang))

    def _refresh_plan(self) -> None:
        """把当前选项整理成「OCR 用什么、翻译用什么」的人话摘要。"""
        if not hasattr(self, "plan_label") or not hasattr(self, "order_combo"):
            return
        if self._loading:
            return
        if self._active_mode == "vision":
            lang = str(self.vision_lang.currentData() or "en")
            workflow = get_workflow(lang if lang in ("en", "ja") else "en")
            params = self.vision_form.values()
            params["source_lang"] = lang
            params["prompt"] = self.vision_prompt.toPlainText().strip()
            params["prompt_extra"] = self.vision_extra.toPlainText().strip()
            text = plan.plan_text(
                "vision_llm",
                workflow.ocr_lang,
                params,
                "auto",
                workflow.source_lang,
                {},
            )
            text += "\n处理方式：每页一次请求，找气泡、识别与翻译一起完成"
            self.plan_label.setText(text)
            return
        workflow = get_workflow(self._active_workflow)
        text = plan.plan_text(
            self._active_engine,
            workflow.ocr_lang,
            self.engine_form.values(),
            self._active_provider,
            workflow.source_lang,
            self.provider_form.values(),
        )
        if self.order_combo.currentIndex() == 1:
            text += "\n处理方式：先识别全部页面，再逐页翻译（AI / DeepL 使用整份文档上下文）"
        else:
            text += "\n处理方式：逐页识别并翻译"
        self.plan_label.setText(text)

    def _load_engine_params(self, engine_key: str) -> None:
        info = self._engine_map.get(engine_key)
        fields = tuple(info.fields) if info else ()
        prefix = f"ocr/{self._active_workflow}/ep/{engine_key}"
        values = {field.key: str(self._settings.value(f"{prefix}/{field.key}", "") or "") for field in fields}
        self.engine_form.rebuild(fields, values)

    def _load_provider_params(self, provider_key: str) -> None:
        provider = PROVIDERS.get(provider_key)
        fields = tuple(provider.fields) if provider else ()
        prefix = f"ocr/{self._active_workflow}/mp/{provider_key}"
        values = {field.key: str(self._settings.value(f"{prefix}/{field.key}", "") or "") for field in fields}
        if provider_key == PROVIDER_ONLINE:
            # 旧版本存的是三个独立方案：把原来选中的服务与 DeepL 密钥带过来
            if not values.get("service"):
                values["service"] = self._legacy_online_service or resolve_online_service("")
            if not values.get("api_key"):
                values["api_key"] = str(
                    self._settings.value(f"ocr/{self._active_workflow}/mp/deepl/api_key", "") or ""
                )

        # 旧版本只有 key / libre_url 两个字段，这里平滑迁移
        legacy_prefix = f"ocr/{self._active_workflow}"
        if "api_key" in values and not values["api_key"]:
            legacy = str(self._settings.value(f"{legacy_prefix}/key", "") or "").strip()
            if legacy:
                values["api_key"] = legacy
        if "api_base" in values and not values["api_base"]:
            legacy = str(self._settings.value(f"{legacy_prefix}/libre_url", "") or "").strip()
            if legacy:
                values["api_base"] = legacy

        choices: dict[str, list[tuple[str, str]]] = {}
        if provider_key == "ct2":
            models = local_mt_models()
            choices["model_dir"] = [(mt_model_label(path, meta), str(path)) for path, meta in models]
        self.provider_form.rebuild(fields, values, choices)

    def _save_current_forms(self) -> None:
        workflow_key = self._active_workflow
        prefix = f"ocr/{workflow_key}"
        self._settings.set_value(f"{prefix}/engine", self._active_engine)
        for key, value in self.engine_form.values().items():
            self._settings.set_value(f"{prefix}/ep/{self._active_engine}/{key}", value)
        self._settings.set_value(f"{prefix}/provider", self._active_provider)
        for key, value in self.provider_form.values().items():
            self._settings.set_value(f"{prefix}/mp/{self._active_provider}/{key}", value)
        self._save_prompt_state()
        self._settings.set_value("ocr/last_workflow", workflow_key)

    def _save_workflow_settings(self) -> None:
        workflow_key = self._active_workflow
        prefix = f"ocr/{workflow_key}"
        self._settings.set_value(f"{prefix}/doc_mode", str(self.doc_mode_combo.currentData() or DOC_MODE_DOCUMENT))
        self._settings.set_value(f"{prefix}/dpi", self.dpi_spin.value())
        self._settings.set_value(
            f"{prefix}/dpi_native", self.native_dpi_check.isChecked()
        )
        self._settings.set_value(f"{prefix}/prefer_text_layer", self.prefer_text_check.isChecked())
        self._settings.set_value(f"{prefix}/recognize_first", self.order_combo.currentIndex() == 1)
        if self._active_mode == "vision":
            self._save_vision_settings()
        else:
            self._save_current_forms()
        self._settings.set_value("ocr/last_mode", self._active_mode)

    # ==================== 引擎 / 服务切换 ====================

    def _on_workflow_clicked(self, button) -> None:
        key = str(button.property("wf_key") or "en")
        if key == self._active_mode:
            return
        self._save_workflow_settings()
        if key == "vision":
            self._load_vision()
            return
        self._load_workflow(key)
        self._save_current_forms()

    def _refresh_engines_clicked(self) -> None:
        self._save_current_forms()
        self._refresh_engine_list(force=True)
        self._update_provider_note()
        self._refresh_plan()
        # 点了要能看到反应：在状态文字前加一行刷新结果
        self.engine_status.setText("已重新检测引擎与模型文件。\n" + self.engine_status.text())

    def _refresh_provider_list(self) -> None:
        """按语言过滤翻译服务：Sakura 只做日译中，英译中时不显示。"""
        lang = get_workflow(self._active_workflow).source_lang
        current = (
            str(self.provider_combo.currentData() or "auto")
            if self.provider_combo.count()
            else "auto"
        )
        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for key, provider in PROVIDERS.items():
            if provider.hidden:
                # 谷歌 / MyMemory / DeepL 已合并进「在线翻译」，不再单独列出
                continue
            if key == "sakura" and lang != "ja":
                continue
            self.provider_combo.addItem(provider.label, key)
        index = self.provider_combo.findData(current)
        self.provider_combo.setCurrentIndex(max(0, index))
        self.provider_combo.blockSignals(False)
        self._active_provider = str(self.provider_combo.currentData() or "auto")

    def _refresh_engine_list(self, force: bool = False) -> None:
        current = self.engine_combo.currentData() if self.engine_combo.count() else None
        self._engine_infos = available_engines(force=force)
        self._engine_map = {info.key: info for info in self._engine_infos}
        ocr_lang = get_workflow(self._active_workflow).ocr_lang
        self.engine_combo.blockSignals(True)
        self.engine_combo.clear()
        self.engine_combo.addItem("自动选择（推荐）", "auto")
        for info in self._engine_infos:
            if info.hidden:
                # AI 视觉整页已作为独立工作流放在顶部，不再重复列进引擎下拉框
                continue
            if not engine_supports(info, ocr_lang):
                # 日语漫画专用引擎在英译中时不显示，反之亦然
                continue
            label = info.label if info.available else f"{info.label}（未安装）"
            self.engine_combo.addItem(label, info.key)
            index = self.engine_combo.count() - 1
            self.engine_combo.setItemData(index, info.note, Qt.ItemDataRole.ToolTipRole)
        target = str(current or self._active_engine or "auto")
        index = self.engine_combo.findData(target)
        self.engine_combo.setCurrentIndex(max(0, index))
        self.engine_combo.blockSignals(False)
        self._active_engine = str(self.engine_combo.currentData() or "auto")
        if force:
            self._load_engine_params(self._active_engine)
            self._update_engine_status()

    def _on_engine_changed(self) -> None:
        if self._loading:
            return
        new_key = str(self.engine_combo.currentData() or "auto")
        if new_key == self._active_engine:
            return
        self._save_current_forms()
        self._active_engine = new_key
        self._load_engine_params(new_key)
        self._update_engine_status()
        self._refresh_plan()
        self._save_current_forms()

    def _update_engine_status(self) -> None:
        workflow = get_workflow(self._active_workflow)
        if self._active_engine == "auto":
            self.engine_status.setText(engine_summary(workflow.ocr_lang))
            self.engine_status.setStyleSheet(NOTE_STYLE)
            return
        info = self._engine_map.get(self._active_engine) or engine_info(self._active_engine)
        if info is None:
            self.engine_status.setText("未知引擎")
            return
        message = info.note
        danger = False
        if not info.available:
            message += f"\n未安装或不可用：{info.hint}"
            danger = True
        elif not engine_supports(info, workflow.ocr_lang):
            message += f"\n该引擎不支持{'日语' if workflow.ocr_lang == 'ja' else '英语'}。"
            danger = True
        self.engine_status.setText(message)
        self.engine_status.setStyleSheet(
            "color: #c0392b; font-size: 12px;" if danger else NOTE_STYLE
        )

    def _on_provider_changed(self) -> None:
        if self._loading:
            return
        new_key = str(self.provider_combo.currentData() or "auto")
        if new_key == self._active_provider:
            return
        self._save_current_forms()
        self._active_provider = new_key
        self._load_provider_params(new_key)
        self._update_prompt_box()
        self._update_provider_note()
        self._refresh_plan()
        self._save_current_forms()

    def _update_provider_note(self) -> None:
        provider = PROVIDERS.get(self._active_provider)
        note = provider.note if provider else ""
        if self._active_provider == "ct2":
            models = local_mt_models()
            if not models:
                note += "　当前还没有下载模型，点上面的「模型与依赖…」下载。"
        if self._active_provider in ("openai", "sakura"):
            note += "　LM Studio：启动本地服务器（默认 1234 端口）后填写模型名即可。"
            note += "　也支持在线 OpenAI 兼容接口（填服务地址和 API Key）。"
            note += (
                "\n温度：0 最稳定、每次结果一致；越大越发散，也越容易漏译或改写。"
                "翻译建议 0.1 ~ 0.3（鼠标停在「温度」上也有说明）。"
            )
        elif self._active_provider == PROVIDER_ONLINE:
            service = resolve_online_service(self.provider_form.values().get("service", ""))
            if service == "deepl":
                note += "　会自动附带整页原文作为上下文；需要 API Key，国内一般要代理才能稳定访问。"
            elif service == "google":
                note += "　谷歌网页版免费端点，免密钥；国内通常无法直接访问，需要代理。"
            else:
                note += "　免密钥，国内一般可直连；匿名额度按天计算，长文档可能被限流。"
            note += (
                "\n这类服务不接受提示词或上下文；要统一人名/术语或加提示词，"
                "请选「AI 大模型 / OpenAI 兼容 API」。"
            )
        elif self._active_provider == "deepl":
            note += "　会自动附带整页原文作为上下文；DeepL 不接受自定义提示词。"
        elif self._active_provider in ("google", "mymemory", "libretranslate"):
            note += (
                "　这类服务不接受提示词或上下文；要统一人名/术语或加提示词，"
                "请选「AI 大模型 / OpenAI 兼容 API」。"
            )
        self.provider_note.setText(note)

    def _open_models(self) -> None:
        dialog = OcrModelsDialog(self._settings, self._jobs, self)
        dialog.exec()
        self._save_current_forms()
        self._refresh_engine_list(force=True)
        self._load_provider_params(self._active_provider)
        self._update_prompt_box()
        self._update_provider_note()
        self._refresh_plan()

    # ==================== 提示词 ====================

    def _prompt_supported(self) -> bool:
        return self._active_provider in ("openai", "sakura")

    def _update_prompt_box(self) -> None:
        """提示词只对对话式模型有意义；Sakura 按空 system 微调，不能喂提示词。"""
        provider = self._active_provider
        visible = provider in ("openai", "sakura")
        self.prompt_box.setVisible(visible)
        if not visible:
            return
        workflow = get_workflow(self._active_workflow)
        self._prompt_lang = workflow.source_lang
        self._refresh_prompt_presets()
        self._load_prompt_state(provider)
        self._prompt_editable = provider != "sakura"
        self._apply_prompt_enabled(self._task is None)

    def _apply_prompt_enabled(self, idle: bool) -> None:
        editable = idle and self._prompt_editable
        for widget in (
            self.prompt_combo,
            self.prompt_import,
            self.prompt_export,
            self.prompt_edit,
            self.prompt_extra,
        ):
            widget.setEnabled(editable)
        if not self._prompt_editable:
            self.prompt_note.setText(
                "Sakura 模型按「空系统提示词 + 单轮对话」微调，喂提示词会被原样复述出来，"
                "所以这里对它不生效；换成其他模型后提示词会照常使用。"
            )
        else:
            self.prompt_note.setText(
                f"提示词文件目录：{prompt_presets.prompts_dir()}\n"
                "选中预设后可以直接改；「导入… / 导出…」都使用同一种 .json 模板。"
                "补充说明会附在提示词后面，用来固定作品名、人名或语气。"
            )

    def _visible_presets(self) -> list[dict]:
        items = prompt_presets.presets_for(self._prompt_lang)
        items += [p for p in self._imported_prompts if p["lang"] in ("", self._prompt_lang)]
        return items

    def _refresh_prompt_presets(self) -> None:
        self.prompt_combo.blockSignals(True)
        self.prompt_combo.clear()
        self.prompt_combo.addItem("（自定义 / 当前内容）", "custom")
        for item in self._visible_presets():
            self.prompt_combo.addItem(item["name"], item["id"])
        self.prompt_combo.blockSignals(False)

    def _load_prompt_state(self, provider_key: str) -> None:
        prefix = f"ocr/{self._active_workflow}/mp/{provider_key}"
        preset_id = str(self._settings.value(f"{prefix}/prompt_preset", "") or "")
        text = str(self._settings.value(f"{prefix}/system_prompt", "") or "")
        extra = str(self._settings.value(f"{prefix}/extra_context", "") or "")
        if not text:
            preset = prompt_presets.find_preset(self._prompt_lang, preset_id) if preset_id else None
            if preset is None:
                preset = next(
                    (item for item in prompt_presets.presets_for(self._prompt_lang) if item["default"]),
                    None,
                )
            text = preset["prompt"] if preset else prompt_presets.default_prompt(self._prompt_lang)
            preset_id = preset["id"] if preset else "custom"
        index = self.prompt_combo.findData(preset_id)
        self.prompt_combo.blockSignals(True)
        self.prompt_combo.setCurrentIndex(max(0, index))
        self.prompt_combo.blockSignals(False)
        self._prompt_loading = True
        self.prompt_edit.setPlainText(text)
        self.prompt_extra.setPlainText(extra)
        self._prompt_loading = False

    def _save_prompt_state(self) -> None:
        if not self._prompt_supported():
            return
        prefix = f"ocr/{self._active_workflow}/mp/{self._active_provider}"
        self._settings.set_value(f"{prefix}/prompt_preset", str(self.prompt_combo.currentData() or "custom"))
        self._settings.set_value(f"{prefix}/system_prompt", self.prompt_edit.toPlainText())
        self._settings.set_value(f"{prefix}/extra_context", self.prompt_extra.toPlainText())

    def _on_prompt_preset_changed(self) -> None:
        if self._loading or self._prompt_loading:
            return
        preset_id = str(self.prompt_combo.currentData() or "custom")
        if preset_id == "custom":
            return
        preset = next((item for item in self._visible_presets() if item["id"] == preset_id), None)
        if preset is None:
            return
        self._prompt_loading = True
        self.prompt_edit.setPlainText(preset["prompt"])
        self._prompt_loading = False

    def _on_prompt_text_edited(self) -> None:
        if self._loading or self._prompt_loading:
            return
        # 手动改过内容就切回「自定义」，避免下拉框显示的还是旧预设名
        if str(self.prompt_combo.currentData() or "") != "custom":
            self.prompt_combo.blockSignals(True)
            self.prompt_combo.setCurrentIndex(0)
            self.prompt_combo.blockSignals(False)

    def _prompt_start_dir(self) -> Path:
        raw = str(self._settings.value("ocr/prompts_last_dir", "") or "")
        if raw and Path(raw).is_dir():
            return Path(raw)
        return prompt_presets.prompts_dir()

    def _import_prompt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "导入提示词模板",
            str(self._prompt_start_dir()),
            "提示词模板 (*.json);;所有文件 (*)",
        )
        if not path:
            return
        try:
            items = prompt_presets.read_import_file(Path(path))
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, "导入失败", str(exc))
            return
        self._settings.set_value("ocr/prompts_last_dir", str(Path(path).parent))
        first_id = ""
        for item in items:
            entry = dict(item)
            entry["id"] = f"import-{len(self._imported_prompts)}"
            entry["name"] = f"{entry['name']}（导入）"
            self._imported_prompts.append(entry)
            first_id = first_id or entry["id"]
        self._refresh_prompt_presets()
        index = self.prompt_combo.findData(first_id)
        if index >= 0:
            self.prompt_combo.setCurrentIndex(index)
        self._append_log(f"已导入提示词：{Path(path).name}")

    def _export_prompt(self) -> None:
        text = self.prompt_edit.toPlainText().strip()
        if not text:
            dialogs.show_warning(self, "提示词是空的", "大框里没有内容，先写或选一套提示词再导出。")
            return
        default_path = self._prompt_start_dir() / "我的提示词.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出提示词模板",
            str(default_path),
            "提示词模板 (*.json)",
        )
        if not path:
            return
        try:
            saved = prompt_presets.save_template(
                Path(path), self._prompt_lang, Path(path).stem, text
            )
        except OSError as exc:
            dialogs.show_error(self, "导出失败", str(exc))
            return
        self._settings.set_value("ocr/prompts_last_dir", str(saved.parent))
        self._append_log(f"已导出提示词模板：{saved}")
        dialogs.show_info(
            self,
            "已导出",
            f"提示词模板已保存到：\n{saved}\n\n"
            f"模板目录：{prompt_presets.prompts_dir()}\n下次用「导入…」即可载入。",
        )

    # ==================== 文件选择 ====================

    def _browse_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 PDF", str(self._source.parent), "PDF 文件 (*.pdf)"
        )
        if not path:
            return
        self.source_edit.setText(path)
        self._on_source_edited()

    def _on_source_edited(self) -> None:
        path = Path(self.source_edit.text().strip())
        if not path.exists() or path.suffix.lower() != ".pdf":
            return
        if path == self._source:
            return
        try:
            from ..core.fitz_backend import fitz

            with fitz.open(str(path)) as document:
                self._page_count = document.page_count
        except Exception:
            return
        self._source = path
        self.pages_edit.clear()
        self._restore_output_paths()

    def _restore_output_paths(self) -> None:
        stem = self._source.stem
        self.output_edit.setText(str(self._source.with_name(f"{stem}_译文.pdf")))
        self.text_edit.setText(str(self._source.with_name(f"{stem}_对照.txt")))

    def _browse_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "保存译文 PDF", self.output_edit.text().strip(), "PDF 文件 (*.pdf)"
        )
        if path:
            self.output_edit.setText(path)

    def _browse_text(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "保存对照文本", self.text_edit.text().strip(), "文本文件 (*.txt)"
        )
        if path:
            self.text_edit.setText(path)

    # ==================== 运行 ====================

    def _collect_options(self) -> Optional[OcrOptions]:
        vision = self._active_mode == "vision"
        if vision:
            lang = str(self.vision_lang.currentData() or "en")
            workflow = get_workflow(lang if lang in ("en", "ja") else "en")
        else:
            workflow = get_workflow(self._active_workflow)
        try:
            pages = parse_page_range(self.pages_edit.text().strip(), self._page_count, allow_empty=True)
        except ValueError as exc:
            dialogs.show_warning(self, "页码范围有误", str(exc))
            return None

        if vision:
            provider_params: dict[str, str] = {}
            engine_params = self.vision_form.values()
            engine_params["source_lang"] = lang
            engine_params["prompt"] = self.vision_prompt.toPlainText().strip()
            engine_params["prompt_extra"] = self.vision_extra.toPlainText().strip()
            if not engine_params.get("api_base") or not engine_params.get("model"):
                dialogs.show_warning(
                    self,
                    "缺少配置",
                    "AI 视觉整页需要填写服务地址和模型名（支持图片输入的 OpenAI 兼容接口）。",
                )
                return None
        else:
            provider_params = self.provider_form.values()
            if self._prompt_supported() and self._active_provider != "sakura":
                system = self.prompt_edit.toPlainText().strip()
                extra = self.prompt_extra.toPlainText().strip()
                if extra:
                    block = (
                        "【作品背景与术语】以下信息仅用于统一译名与语气，"
                        "不要把它翻译或复述进译文：\n" + extra
                    )
                    system = f"{system}\n\n{block}" if system else block
                if system:
                    provider_params["system_prompt"] = system
            engine_params = self.engine_form.values()

            if self._active_engine == "baidu":
                if not engine_params.get("api_key") or not engine_params.get("secret_key"):
                    dialogs.show_warning(self, "缺少密钥", "百度 OCR 需要 API Key 与 Secret Key。")
                    return None
            if self._active_engine == "openai_vision" and not engine_params.get("api_base"):
                dialogs.show_warning(self, "缺少地址", "视觉 OCR 需要填写 OpenAI 兼容接口地址。")
                return None
            if self._active_provider == PROVIDER_ONLINE:
                service = resolve_online_service(provider_params.get("service", ""))
                if service == "deepl" and not provider_params.get("api_key"):
                    dialogs.show_warning(self, "缺少密钥", "选 DeepL 需要填写 API Key。")
                    return None
            if self._active_provider == "deepl" and not provider_params.get("api_key"):
                dialogs.show_warning(self, "缺少密钥", "DeepL 需要 API Key。")
                return None
            if self._active_provider in ("openai", "sakura") and not provider_params.get("api_base"):
                dialogs.show_warning(self, "缺少地址", "本地大模型需要填写服务地址（LM Studio 默认 1234 端口）。")
                return None
            if self._active_provider == "ct2" and not provider_params.get("model_dir"):
                dialogs.show_warning(
                    self,
                    "缺少模型",
                    "请先在「模型与依赖…」下载 OPUS-MT / M2M100 / NLLB 模型，再选择它。",
                )
                return None

        output_pdf = Path(self.output_edit.text().strip() or "")
        if not output_pdf.name:
            dialogs.show_warning(self, "缺少输出路径", "请选择输出 PDF 的保存位置。")
            return None
        source = Path(self.source_edit.text().strip() or self._source)
        if not source.exists():
            dialogs.show_warning(self, "源文件不存在", str(source))
            return None
        try:
            if output_pdf.resolve() == source.resolve():
                dialogs.show_warning(self, "路径冲突", "输出 PDF 不能覆盖源文件，请换一个位置。")
                return None
        except OSError:
            pass
        if not output_pdf.suffix:
            output_pdf = output_pdf.with_suffix(".pdf")

        output_text = None
        if self.export_text_check.isChecked():
            text_path = Path(self.text_edit.text().strip() or "")
            if not text_path.name:
                dialogs.show_warning(self, "缺少文本路径", "请选择对照文本的保存位置。")
                return None
            output_text = text_path if text_path.suffix else text_path.with_suffix(".txt")

        return OcrOptions(
            workflow=workflow.key,
            doc_mode=str(self.doc_mode_combo.currentData() or DOC_MODE_DOCUMENT),
            prefer_text_layer=(not vision) and self.prefer_text_check.isChecked(),
            dpi=self.dpi_spin.value(),
            dpi_native=self.native_dpi_check.isChecked(),
            pages=pages,
            recognize_first=(not vision) and self.order_combo.currentIndex() == 1,
            engine="vision_llm" if vision else self._active_engine,
            engine_params=engine_params,
            provider="auto" if vision else self._active_provider,
            provider_params=provider_params,
            provider_key=provider_params.get("api_key", ""),
            libre_url=provider_params.get("api_base", ""),
            output_pdf=output_pdf,
            output_text=output_text,
        )

    def _start(self) -> None:
        if self._task is not None:
            return
        self._save_workflow_settings()
        options = self._collect_options()
        if options is None:
            return
        self.log_view.clear()
        self.status_label.setText("正在准备…")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_running(True)
        source = Path(self.source_edit.text().strip() or self._source)

        self._task = self._jobs.start(
            run_ocr_translation,
            RenderSource(path=source),
            options,
            log=self.log_line.emit,
        )
        self._task.signals.progress.connect(self._on_progress)
        self._task.signals.finished.connect(self._on_finished)
        self._task.signals.failed.connect(self._on_failed)

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.progress.setRange(0, 100)
            self.progress.setValue(int(min(100.0, current * 100.0 / total)))
        else:
            self.progress.setRange(0, 0)
        if message:
            self.status_label.setText(message)

    def _on_finished(self, result) -> None:
        self._task = None
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self._set_running(False)
        self.open_button.setEnabled(True)
        if isinstance(result, OcrTranslationResult):
            self.status_label.setText(
                f"完成：{result.pages} 页，{result.blocks} 个文本块，"
                f"引擎 {result.engines or '-'}"
            )
            self._append_log(
                f"完成：OCR 页 {result.ocr_pages}，文字层页 {result.text_pages}，"
                f"共 {result.blocks} 块；翻译服务 "
                f"{'AI 视觉大模型（识别+翻译）' if result.provider == 'vision_llm' else provider_label(result.provider)}"
            )
            for detail in result.details:
                self._append_log(
                    f"第 {detail.index + 1} 页：{detail.note or detail.engine or '-'}，"
                    f"{len(detail.blocks)} 个文本块"
                )
        else:
            self.status_label.setText("完成")

    def _on_failed(self, message: str) -> None:
        self._task = None
        self._set_running(False)
        if "操作已取消" in message:
            self.status_label.setText("已取消")
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            return
        cleaned = message.split(": ", 1)[1] if ": " in message else message
        self.status_label.setText("失败：" + cleaned.splitlines()[0])
        self._append_log(cleaned)
        dialogs.show_error(self, "OCR 识别翻译失败", cleaned)

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self.status_label.setText("正在取消…")
            self.cancel_button.setEnabled(False)

    def _open_result(self) -> None:
        path = Path(self.output_edit.text().strip())
        if not path.exists():
            dialogs.show_warning(self, "文件不存在", str(path))
            return
        try:
            os.startfile(str(path))  # noqa: S606
        except Exception as exc:  # noqa: BLE001
            dialogs.show_error(self, exc)

    def _append_log(self, message: str) -> None:
        if not message:
            return
        cursor = self.log_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.log_view.document().isEmpty():
            cursor.insertBlock()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(_log_color(message)))
        # 页完成、总完成、引擎切换是阶段节点，加粗后整份日志的层次更清楚
        if message.startswith("完成：") or "页完成" in message or message.startswith("OCR 引擎"):
            fmt.setFontWeight(QFont.Weight.DemiBold)
        cursor.insertText(message, fmt)
        self.log_view.setTextCursor(cursor)
        self.log_view.ensureCursorVisible()

    def _set_running(self, running: bool) -> None:
        widgets = [
            self.radio_en,
            self.radio_ja,
            self.radio_vision,
            self.source_edit,
            self.source_browse,
            self.pages_edit,
            self.doc_mode_combo,
            self.dpi_spin,
            self.native_dpi_check,
            self.prefer_text_check,
            self.order_combo,
            self.engine_combo,
            self.engine_refresh,
            self.models_button,
            self.provider_combo,
            self.vision_lang,
            self.vision_prompt,
            self.vision_extra,
            self.vision_reset_prompt,
            self.output_edit,
            self.output_browse,
            self.export_text_check,
            self.text_edit,
            self.text_browse,
        ]
        for widget in widgets:
            widget.setEnabled(not running)
        self.engine_form.set_editable(not running)
        self.provider_form.set_editable(not running)
        self.vision_form.set_editable(not running)
        self._apply_prompt_enabled(not running)
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(not running)
        if running:
            self.open_button.setEnabled(False)

    # ==================== 关闭 ====================

    def reject(self) -> None:  # noqa: N802
        if self._task is not None:
            dialogs.show_warning(self, "任务进行中", "请先等待完成，或点击「取消」。")
            return
        self._save_workflow_settings()
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._task is not None:
            dialogs.show_warning(self, "任务进行中", "请先等待完成，或点击「取消」。")
            event.ignore()
            return
        self._save_workflow_settings()
        super().closeEvent(event)
