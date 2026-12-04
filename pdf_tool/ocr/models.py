"""OCR 翻译模块的数据结构与工作流定义。

模块只依赖 PyMuPDF 与标准库：OCR 引擎、翻译服务都由具体实现按需接入，
UI 与核心逻辑分离，便于单独测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from ..core.errors import PdfToolError

WORKFLOW_EN = "en"
WORKFLOW_JA = "ja"

TARGET_LANG = "zh-CN"

DOC_MODE_MANGA = "manga"
DOC_MODE_DOCUMENT = "document"


@dataclass(frozen=True)
class Workflow:
    """一套独立的翻译工作流（源语种 + OCR 语言 + 提示文案）。"""

    key: str
    label: str
    source_lang: str
    ocr_lang: str
    hint: str


WORKFLOWS: dict[str, Workflow] = {
    WORKFLOW_EN: Workflow(
        key=WORKFLOW_EN,
        label="英译中（英文文献 / 漫画）",
        source_lang="en",
        ocr_lang="en",
        hint="适合英文论文、说明书与英文漫画；有文字层的 PDF 会直接读取原文，扫描件才走 OCR。",
    ),
    WORKFLOW_JA: Workflow(
        key=WORKFLOW_JA,
        label="日译中（日文漫画 / 文献）",
        source_lang="ja",
        ocr_lang="ja",
        hint="适合日文漫画与日文书籍扫描件；漫画模式会按气泡区域合并台词后再整体翻译。",
    ),
}


def get_workflow(key: str) -> Workflow:
    return WORKFLOWS.get(key, WORKFLOWS[WORKFLOW_EN])


@dataclass
class OcrLine:
    """一行识别结果（页面坐标，单位 point）。"""

    text: str
    rect: tuple[float, float, float, float]
    confidence: float = 1.0
    vertical: bool = False
    # 引擎自带的段落编号（Tesseract 的 block+par、PDF 文字层的 block 序号），-1 表示没有
    group: int = -1
    # 气泡内圈轮廓（像素坐标），用于漫画模式只盖住气泡内部、不碰描边
    polygon: list[tuple[float, float]] = field(default_factory=list)
    # 文字行倾角（度，逆时针为正）：斜排字行的轴对齐包围盒会虚高，排阅读顺序时要扣掉
    angle: float = 0.0
    # 引擎自带的译文（AI 视觉大模型整页方案）；非空时不再单独调用翻译接口
    translation: str = ""


@dataclass
class OcrBlock:
    """待翻译的文本块（同一气泡 / 同一段落的多行合并）。"""

    rect: tuple[float, float, float, float]
    lines: list[OcrLine] = field(default_factory=list)
    text: str = ""
    translation: str = ""
    origin: str = "ocr"  # ocr / text-layer
    polygon: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class PageResult:
    index: int
    blocks: list[OcrBlock] = field(default_factory=list)
    engine: str = ""
    ocr_used: bool = False
    note: str = ""


@dataclass
class OcrOptions:
    """一次 OCR 翻译任务的完整参数。"""

    workflow: str = WORKFLOW_EN
    doc_mode: str = DOC_MODE_DOCUMENT
    prefer_text_layer: bool = True
    dpi: int = 200
    # True：整页扫描图按原图像素渲染（dpi 仅作为矢量页/拼图页的兜底）
    dpi_native: bool = False
    pages: Sequence[int] = ()
    # False：逐页「识别→翻译→回填」；True：先把所有页识别完，再逐页翻译回填
    recognize_first: bool = False
    # auto / tesseract / manga_ocr / hayai_ocr / onnx / baidu / openai_vision / vision_llm
    engine: str = "auto"
    engine_params: dict[str, str] = field(default_factory=dict)
    # auto / online / google / mymemory / deepl / libretranslate / openai / sakura / ct2
    provider: str = "auto"
    provider_params: dict[str, str] = field(default_factory=dict)
    # 兼容旧配置字段（会被 provider_params 归一化后覆盖）
    provider_key: str = ""
    libre_url: str = ""
    output_pdf: Optional[Path] = None
    output_text: Optional[Path] = None

    def param(self, key: str, default: str = "") -> str:
        value = self.provider_params.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
        if key == "api_key":
            return (self.provider_key or "").strip() or default
        if key in ("api_base", "base_url", "url"):
            return (self.libre_url or "").strip() or default
        return default

    def engine_param(self, key: str, default: str = "") -> str:
        value = self.engine_params.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
        return default


@dataclass
class OcrTranslationResult:
    output_pdf: Path
    output_text: Optional[Path] = None
    pages: int = 0
    blocks: int = 0
    ocr_pages: int = 0
    text_pages: int = 0
    provider: str = ""
    engines: str = ""
    details: list[PageResult] = field(default_factory=list)


class OcrError(PdfToolError):
    """OCR 翻译流程中的可读错误（UI 直接展示 message）。

    继承 PdfToolError 是为了让 `open_source_document` 等文件工具把错误原样抛回，
    不会被包装成「PDF 文件损坏」。
    """

    def __init__(self, message: str = "", detail: str = "") -> None:
        super().__init__("OCR 识别翻译失败", detail or message or "请检查输入后重试。")


class OcrEngineUnavailable(OcrError):
    """当前机器上找不到能识别该语言的引擎。"""


class TranslationFailed(OcrError):
    """在线翻译服务不可用或返回异常。"""
