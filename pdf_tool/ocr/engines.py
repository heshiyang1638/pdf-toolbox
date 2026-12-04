"""OCR 引擎层。

可插拔来源，按可用性自动选择：

1. 内嵌文字层：数字版 PDF 直接读原文，精度最高，也不消耗任何外部依赖。
2. PP-OCRv6（ONNX）：中英日离线，模型统一放在 models/PP-OCRv6。
3. Tesseract 5：内置便携版（vendor/tesseract）或用户自己安装的版本。
4. manga-ocr / hayai-ocr：按需安装的深度学习引擎（在「模型与依赖」里一键安装）。

引擎只负责「图片 → 文本行 + 像素坐标」，坐标换算、分块与排版在 pipeline 里完成。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..core.fitz_backend import fitz
from .models import OcrEngineUnavailable, OcrLine

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

# ==================== 内嵌文字层 ====================


def _clean_text(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\ufeff", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def page_has_text_layer(page) -> bool:
    """判断页面是否有值得使用的中/英文文字层（排除只有页码的情况）。"""
    try:
        raw = page.get_text("text")
    except Exception:
        return False
    compact = re.sub(r"\s", "", raw)
    return len(compact) >= 20


def extract_native_lines(page) -> list[OcrLine]:
    """从 PDF 文字层按行提取文本与包围盒（point 坐标）。"""
    lines: list[OcrLine] = []
    try:
        data = page.get_text("dict")
    except Exception:
        return lines
    for index, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = _clean_text("".join(span.get("text", "") for span in line.get("spans", [])))
            if not text:
                continue
            x0, y0, x1, y1 = (float(v) for v in line.get("bbox", (0, 0, 0, 0)))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            vertical = (y1 - y0) / max(1.0, x1 - x0) > 2.2
            lines.append(
                OcrLine(
                    text=text,
                    rect=(x0, y0, x1, y1),
                    confidence=1.0,
                    vertical=vertical,
                    group=index,
                )
            )
    return lines


# ==================== Tesseract ====================


_tesseract_cache: dict[str, object] = {}


def _tesseract_candidates() -> list[Path]:
    """内置便携版优先，其次环境变量、系统安装、PATH。"""
    candidates: list[Path] = []
    here = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
    candidates.append(here / "vendor" / "tesseract" / "tesseract.exe")
    env = os.environ.get("TESSERACT_CMD", "").strip()
    if env:
        candidates.append(Path(env))
    candidates += [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Tesseract-OCR"
        / "tesseract.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    ]
    which = shutil.which("tesseract")
    if which:
        candidates.append(Path(which))
    return [path for path in candidates if path.exists()]


def _tessdata_args(exe: Path) -> list[str]:
    """便携版把语言包放在 exe 同级的 tessdata，必须显式告诉 Tesseract。"""
    folder = exe.parent / "tessdata"
    if folder.is_dir():
        return ["--tessdata-dir", str(folder)]
    return []


def tesseract_path() -> Optional[Path]:
    cached = _tesseract_cache.get("path")
    if cached is not None:
        return cached if isinstance(cached, Path) else None
    found: Optional[Path] = None
    for path in _tesseract_candidates():
        found = path
        break
    _tesseract_cache["path"] = found if found is not None else False
    return found


def tesseract_languages(path: Optional[Path] = None) -> list[str]:
    exe = path or tesseract_path()
    if exe is None:
        return []
    key = f"langs:{exe}"
    cached = _tesseract_cache.get(key)
    if cached is not None:
        return list(cached)  # type: ignore[arg-type]
    try:
        result = subprocess.run(
            [str(exe), *_tessdata_args(exe), "--list-langs"],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=_CREATE_NO_WINDOW,
        )
        langs = [
            line.strip()
            for line in (result.stdout or "").splitlines()
            if line.strip() and "available languages" not in line.lower()
        ]
    except Exception:
        langs = []
    _tesseract_cache[key] = langs
    return langs


def _tesseract_code(ocr_lang: str) -> str:
    return "jpn" if ocr_lang == "ja" else "eng"


def run_tesseract_ocr(
    image_path: Path, ocr_lang: str, params: dict[str, str] | None = None
) -> tuple[list[OcrLine], str]:
    """调用 Tesseract 输出 TSV，按文本行聚合词级包围盒，并带上段落号。"""
    params = params or {}
    custom = str(params.get("exe_path", "")).strip()
    exe = Path(custom) if custom and Path(custom).exists() else tesseract_path()
    if exe is None:
        raise OcrEngineUnavailable("未找到 Tesseract")
    code = str(params.get("lang", "")).strip() or _tesseract_code(ocr_lang)
    if code not in tesseract_languages(exe):
        raise OcrEngineUnavailable(f"Tesseract 缺少 {code} 语言数据")
    psm = str(params.get("psm", "")).strip() or ("5" if code.endswith("_vert") else "3")
    try:
        result = subprocess.run(
            [str(exe), str(image_path), "stdout", "-l", code, "--psm", psm, *_tessdata_args(exe), "tsv"],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=_CREATE_NO_WINDOW,
        )
    except Exception as exc:
        raise OcrEngineUnavailable(f"Tesseract 调用失败：{exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise OcrEngineUnavailable(detail[-1] if detail else "Tesseract 调用失败")

    lines: dict[tuple[int, int, int], list[list[str]]] = {}
    for row in (result.stdout or "").splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12:
            continue
        try:
            level = int(parts[0])
        except ValueError:
            continue
        if level != 5:
            continue
        text = parts[11].strip()
        if not text:
            continue
        key = (int(parts[2]), int(parts[3]), int(parts[4]))
        lines.setdefault(key, []).append(parts)
    out: list[OcrLine] = []
    for (block_num, par_num, _line_num), rows in lines.items():
        try:
            x0 = min(int(r[6]) for r in rows)
            y0 = min(int(r[7]) for r in rows)
            x1 = max(int(r[6]) + int(r[8]) for r in rows)
            y1 = max(int(r[7]) + int(r[9]) for r in rows)
        except ValueError:
            continue
        text = ("".join(r[11].strip() for r in rows) if code == "jpn" else " ".join(r[11].strip() for r in rows)).strip()
        if not text:
            continue
        try:
            conf = sum(float(r[10]) for r in rows) / len(rows) / 100.0
        except ValueError:
            conf = 1.0
        out.append(
            OcrLine(
                text=text,
                rect=(x0, y0, x1, y1),
                confidence=conf,
                group=block_num * 1000 + par_num,
            )
        )
    return out, f"Tesseract ({code}, psm {psm})"


# ==================== 引擎选择 ====================


@dataclass(frozen=True)
class EngineField:
    """OCR 引擎的可配置项，对话框按这个描述动态生成输入控件。"""

    key: str
    label: str
    placeholder: str = ""
    kind: str = "text"  # text / password / combo / folder / file / multiline
    default: str = ""
    options: tuple[tuple[str, str], ...] = ()
    tooltip: str = ""


_DETECT_FIELD = EngineField(
    "detect_mode",
    "区域检测",
    "auto",
    kind="combo",
    default="auto",
    options=(("auto", "自动（气泡 + 文本块）"), ("bubble", "只找白色气泡"), ("whole", "整页一块")),
    tooltip="manga-ocr / hayai-ocr 本身不做版面分析，先用 OpenCV 找气泡或文本块",
)
_DEVICE_FIELD = EngineField(
    "device",
    "设备",
    "auto",
    kind="combo",
    default="auto",
    options=(("auto", "自动"), ("cpu", "CPU"), ("cuda", "CUDA 显卡")),
)


@dataclass
class EngineInfo:
    key: str
    label: str
    languages: tuple[str, ...]
    note: str = ""
    kind: str = "builtin"  # builtin / offline / online
    fields: tuple[EngineField, ...] = ()
    available: bool = True
    hint: str = ""
    # 只在「翻译工作流」里作为独立模式出现，不再单独列进 OCR 引擎下拉框
    hidden: bool = False


def _engine_specs() -> list[EngineInfo]:
    """所有可选引擎（含不可用的），按「内置优先、效果优先」排序。"""
    specs: list[EngineInfo] = []

    from . import ctd_ocr
    from . import onnx_ocr

    onnx_ready, onnx_note = onnx_ocr.availability()
    specs.append(
        EngineInfo(
            "onnx",
            "PP-OCRv6（ONNX，中英日，离线）",
            ("ja", "en"),
            onnx_note,
            kind="offline",
            fields=(
                EngineField("model_dir", "模型目录", "留空 = models/PP-OCRv6", kind="folder"),
                _DEVICE_FIELD,
                EngineField(
                    "det_limit",
                    "检测分辨率",
                    "960",
                    kind="combo",
                    default="960",
                    options=(("960", "960（快）"), ("1280", "1280（更细）"), ("1600", "1600（最细，慢）")),
                    tooltip="页面缩小到这个高度再做检测；小字多时调大，耗时随之增加",
                ),
            ),
            available=onnx_ready,
            hint="只需 ONNX Runtime + PP-OCRv6 的模型文件；运行库可在「模型与依赖」里下载 CPU / GPU 版，不必安装 Paddle",
        )
    )

    ctd_ready, ctd_note = ctd_ocr.availability()
    specs.append(
        EngineInfo(
            "ctd",
            "CTD 三段式（dmMaze + PP-OCRv6，离线）",
            ("ja", "en"),
            "一次推理给出文字块框、像素掩码和行概率图；直接按行切，气泡归组更稳",
            kind="offline",
            fields=(
                EngineField(
                    "models_dir",
                    "模型根目录",
                    "留空 = models（内含 PP-OCRv6、CTD-dmMaze、Ogkalu-bubble）",
                    kind="folder",
                ),
                _DEVICE_FIELD,
                EngineField(
                    "bubble_group",
                    "气泡归组",
                    "on",
                    kind="combo",
                    default="on",
                    options=(("on", "用气泡框归组（推荐）"), ("off", "不用，按几何位置归组")),
                    tooltip="ogkalu 气泡模型只负责把行按气泡分组，不参与切行；关掉后由几何规则聚类",
                ),
            ),
            available=ctd_ready,
            hint=ctd_note,
        )
    )

    exe = tesseract_path()
    langs = tuple(tesseract_languages(exe)) if exe else ()
    specs.append(
        EngineInfo(
            "tesseract",
            f"Tesseract（{exe.name}，离线）" if exe else "Tesseract",
            langs,
            ("可用语言：" + "、".join(langs)) if langs else "未找到 tesseract.exe",
            kind="offline",
            fields=(
                EngineField("exe_path", "程序路径", str(exe) if exe else "留空 = 自动检测内置版本", kind="file"),
                EngineField(
                    "lang",
                    "语言包",
                    "自动",
                    kind="combo",
                    default="",
                    options=(("", "自动（按工作流）"), ("eng", "eng"), ("jpn", "jpn"), ("jpn_vert", "jpn_vert")),
                ),
                EngineField("psm", "页面分割模式", "自动（排版分析）", kind="combo", default="",
                            options=(("", "自动（排版分析）"), ("3", "3 全自动"), ("5", "5 竖排文本"), ("6", "6 单块文本"))),
            ),
            available=exe is not None,
            hint="内置便携版位于 vendor/tesseract；也可设置 TESSERACT_CMD 指向自装版本",
        )
    )

    deep = _offline_availability()
    specs.append(
        EngineInfo(
            "manga_ocr",
            "manga-ocr（日语漫画，离线）",
            ("ja",),
            "先检测气泡再整块识别，竖排/拟声词效果好",
            kind="offline",
            fields=(
                EngineField("model_dir", "模型目录", "留空 = models/ocr/manga-ocr-base", kind="folder"),
                _DEVICE_FIELD,
                _DETECT_FIELD,
            ),
            available=deep["manga_ocr"][0],
            hint="在「模型与依赖」里一键安装依赖并下载模型（需要 PyTorch，约 1.5 GB）",
        )
    )
    specs.append(
        EngineInfo(
            "hayai_ocr",
            "Hayai OCR v2（日/中/韩，离线）",
            ("ja",),
            "manga-ocr 的加速分支，支持日中韩与竖排",
            kind="offline",
            fields=(
                EngineField("model_dir", "模型目录", "留空 = models/ocr/hayai-ocr-v2", kind="folder"),
                _DEVICE_FIELD,
                _DETECT_FIELD,
            ),
            available=deep["hayai_ocr"][0],
            hint="在「模型与依赖」里一键安装依赖并下载模型（需要 PyTorch，约 1.6 GB）",
        )
    )
    specs.append(
        EngineInfo(
            "baidu",
            "百度 OCR（在线）",
            ("ja", "en"),
            "识别精度稳定，返回逐行位置；需要百度智能云 API Key",
            kind="online",
            fields=(
                EngineField("api_key", "API Key", "百度智能云应用 API Key", kind="password"),
                EngineField("secret_key", "Secret Key", "百度智能云应用 Secret Key", kind="password"),
                EngineField(
                    "language",
                    "语言",
                    "自动",
                    kind="combo",
                    default="",
                    options=(("", "自动（按工作流）"), ("JAP", "JAP"), ("ENG", "ENG"), ("CHN", "CHN")),
                ),
            ),
            available=True,
            hint="在百度智能云「文字识别」创建应用，免费额度足够试用",
        )
    )
    specs.append(
        EngineInfo(
            "openai_vision",
            "视觉大模型 OCR（在线/实验）",
            ("ja", "en"),
            "让多模态模型输出文本行与归一化坐标，版面框为估算值",
            kind="online",
            fields=(
                EngineField(
                    "api_base",
                    "服务地址",
                    "http://127.0.0.1:1234/v1",
                    default="http://127.0.0.1:1234/v1",
                ),
                EngineField("model", "模型名", "例如 qwen2.5-vl-7b"),
                EngineField("api_key", "API Key", "本地服务可留空", kind="password"),
            ),
            available=True,
            hint="需要支持图片输入的 OpenAI 兼容接口",
        )
    )
    specs.append(
        EngineInfo(
            "vision_llm",
            "AI 视觉整页（找气泡 + 识别 + 翻译）",
            ("ja", "en"),
            "整页图片一次性交给视觉大模型，返回气泡框、原文和译文；"
            "不用再选翻译服务，适合扫描漫画",
            kind="online",
            fields=(
                EngineField(
                    "api_base",
                    "服务地址",
                    "http://127.0.0.1:1234/v1",
                    default="http://127.0.0.1:1234/v1",
                    tooltip="LM Studio / Ollama / vLLM 等 OpenAI 兼容视觉接口",
                ),
                EngineField("model", "模型名", "例如 qwen2.5-vl-7b-instruct"),
                EngineField("api_key", "API Key", "在线接口才需要，本地服务可留空", kind="password"),
            ),
            available=True,
            hint="填写支持图片输入的服务地址与模型名；选它时「翻译服务」里的设置会被忽略",
            hidden=True,
        )
    )
    return specs


def _offline_availability() -> dict[str, tuple[bool, str]]:
    try:
        from . import offline_ocr

        return offline_ocr.availability()
    except Exception:
        return {
            "manga_ocr": (False, "pip install manga-ocr"),
            "hayai_ocr": (False, "pip install hayai-ocr"),
        }


def _reset_availability_cache() -> None:
    """重新检测引擎：让刚下载的运行库 / 模型立即可见。"""
    import importlib

    importlib.invalidate_caches()
    try:
        from ..core import runtime_deps

        runtime_deps.activate()
    except Exception:  # noqa: BLE001
        pass
    _tesseract_cache.clear()
    try:
        from . import ctd_ocr

        ctd_ocr.reset_cache()
    except Exception:  # noqa: BLE001
        pass


def available_engines(force: bool = False) -> list[EngineInfo]:
    if force:
        _reset_availability_cache()
    return _engine_specs()


def engine_info(key: str) -> Optional[EngineInfo]:
    for info in _engine_specs():
        if info.key == key:
            return info
    return None


_DEEP_SUPPORT = {
    "manga_ocr": ("ja",),
    "hayai_ocr": ("ja",),
    "onnx": ("ja", "en"),
    "ctd": ("ja", "en"),
}
_ONLINE_SUPPORT = {"baidu": ("ja", "en"), "openai_vision": ("ja", "en"), "vision_llm": ("ja", "en")}


def engine_supports(engine: EngineInfo, ocr_lang: str) -> bool:
    if engine.key in _DEEP_SUPPORT:
        return ocr_lang in _DEEP_SUPPORT[engine.key]
    if engine.key in _ONLINE_SUPPORT:
        return ocr_lang in _ONLINE_SUPPORT[engine.key]
    code = _tesseract_code(ocr_lang)
    if engine.key == "tesseract":
        return code in engine.languages
    return ocr_lang in engine.languages


def engine_summary(ocr_lang: str) -> str:
    """给界面用的一段话：自动会推荐什么、当前还能用什么。"""
    usable = [
        info.label
        for info in _engine_specs()
        if not info.hidden
        and info.available
        and engine_supports(info, ocr_lang)
        and _engine_ready(info, ocr_lang)
    ]
    lang = "日语" if ocr_lang == "ja" else "英语"
    recommended = recommend_engine(ocr_lang)
    head = f"自动推荐：{recommended.label}" if recommended else f"当前没有能识别{lang}的引擎"
    if usable:
        return f"{head}。{lang}可用：{'、'.join(usable)}"
    hints = [
        f"{info.label}（{info.hint}）"
        for info in _engine_specs()
        if not info.hidden and engine_supports(info, ocr_lang)
    ]
    return f"{head}。" + ("可选方案：" + "；".join(hints) if hints else "")


# 日语优先漫画专用的 manga-ocr / hayai-ocr，英语优先内置的 PP-OCRv6；
# Tesseract 作为离线后备，会触发模型下载的方案排在最后。
_AUTO_ORDER = {
    "ja": ("manga_ocr", "hayai_ocr", "ctd", "tesseract", "onnx"),
    "en": ("onnx", "ctd", "tesseract"),
}


def auto_order(ocr_lang: str) -> tuple[str, ...]:
    """「自动」模式的候选顺序（供界面与日志解释推荐结果）。"""
    return _AUTO_ORDER.get(ocr_lang, _AUTO_ORDER["en"])


def _engine_ready(info: EngineInfo, ocr_lang: str) -> bool:
    """本地模型已经下好才算「就绪」，避免自动推荐选中后又要临时下模型。"""
    if info.key not in ("manga_ocr", "hayai_ocr"):
        return True
    from . import offline_ocr

    if info.key == "manga_ocr":
        return offline_ocr.manga_model_dir() is not None
    return offline_ocr.hayai_model_dir() is not None


def engine_ready(info: EngineInfo, ocr_lang: str) -> bool:
    """供界面/日志标注引擎是否已具备本地模型。"""
    return _engine_ready(info, ocr_lang)


def recommend_engine(ocr_lang: str) -> Optional[EngineInfo]:
    """「自动」模式下当前会选的引擎；没有可用引擎时返回 None。"""
    infos = {info.key: info for info in _engine_specs()}
    candidates = [
        infos[key]
        for key in _AUTO_ORDER.get(ocr_lang, _AUTO_ORDER["en"])
        if key in infos and infos[key].available and engine_supports(infos[key], ocr_lang)
    ]
    ready = [info for info in candidates if _engine_ready(info, ocr_lang)]
    return (ready or candidates or [None])[0]


def pick_engine(ocr_lang: str, preferred: str = "auto") -> EngineInfo:
    """按用户选择或自动推荐顺序挑一个引擎。"""
    infos = _engine_specs()
    by_key = {info.key: info for info in infos}
    if preferred and preferred != "auto":
        info = by_key.get(preferred)
        if info is None:
            raise OcrEngineUnavailable(f"未知的 OCR 引擎：{preferred}")
        if not info.available:
            raise OcrEngineUnavailable(f"{info.label} 当前不可用。\n{info.hint}")
        if not engine_supports(info, ocr_lang):
            raise OcrEngineUnavailable(
                f"{info.label} 不支持{'日语' if ocr_lang == 'ja' else '英语'}。"
            )
        return info

    info = recommend_engine(ocr_lang)
    if info is not None:
        return info
    lang = "日语" if ocr_lang == "ja" else "英语"
    raise OcrEngineUnavailable(
        f"当前没有能识别{lang}的 OCR 引擎。\n"
        "可选方案（任选其一）：\n"
        "1. 使用本程序内置的 PP-OCRv6 / Tesseract（如缺失请重新解压完整安装包）；\n"
        "2. 日语漫画推荐 manga-ocr / hayai-ocr：在「模型与依赖」里一键安装依赖并下载模型；\n"
        "3. 在线模式选「百度 OCR」，填写 API Key / Secret Key。"
    )


def recognize_image(
    engine: EngineInfo,
    image_path: Path,
    ocr_lang: str,
    params: dict[str, str] | None = None,
) -> tuple[list[OcrLine], str]:
    params = params or {}
    if engine.key == "tesseract":
        return run_tesseract_ocr(image_path, ocr_lang, params)
    if engine.key == "onnx":
        from . import onnx_ocr

        return onnx_ocr.recognize(image_path, ocr_lang, params)
    if engine.key == "ctd":
        from . import ctd_ocr

        return ctd_ocr.recognize(image_path, ocr_lang, params)
    if engine.kind == "offline":
        from . import offline_ocr

        return offline_ocr.recognize(engine.key, image_path, ocr_lang, params)
    if engine.kind == "online":
        from . import online_ocr

        return online_ocr.recognize(engine.key, image_path, ocr_lang, params)
    raise OcrEngineUnavailable(f"未知的 OCR 引擎：{engine.key}")


def take_bubble_boxes(engine: EngineInfo, image_path: Path):
    """取走引擎识别时顺带产出的气泡框；CTD 与视觉整页会提供。"""
    if engine.key == "ctd":
        from . import ctd_ocr

        return ctd_ocr.take_bubble_boxes(image_path)
    if engine.key == "vision_llm":
        # 视觉识别时通常已经顺带做了气泡检测，直接复用；没做过再补一次
        from . import ctd_ocr, online_ocr

        cached = online_ocr.take_bubble_boxes(image_path)
        if cached is not None:
            return cached
        return ctd_ocr.detect_bubbles(image_path)
    return []


def page_native_quality(page) -> bool:
    return page_has_text_layer(page)
