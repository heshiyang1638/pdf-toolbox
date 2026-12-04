"""文字改写：在片段原位置做局部 redaction，再用尽可能接近原文字体的字体写回。

字体选择顺序：
1. 系统里同族字体（如 SimSun → ``C:\\Windows\\Fonts\\simsun.ttc``），效果最接近；
2. 页面内未被子集化的内嵌字体（系统没装该字体时复用，保证字形一致）；
3. 内置基础字体（china-s / helv 系列）兜底。

限制（与界面提示保持一致）：
- 只处理单行文字片段，不改版面、不自动换行；
- 属于破坏性修改：会删除该片段原有文字，保存时默认另存为新的文件。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..core.document import PdfDocument
from ..core.fitz_backend import fitz

_CJK_PATTERN = re.compile(r"[\u2e80-\u9fff\u3000-\u303f\uff00-\uffef]")
_SUBSET_PREFIX = re.compile(r"^[A-Z]{6}\+")
_FONT_SUFFIX = (
    "bolditalic",
    "boldoblique",
    "semibolditalic",
    "regular",
    "italic",
    "oblique",
    "semibold",
    "bold",
    "psmt",
    "ps",
    "mt",
    "std",
    "cy",
    "greek",
)


@dataclass
class TextSpanInfo:
    text: str
    bbox: tuple[float, float, float, float]
    origin: tuple[float, float]
    size: float
    color: tuple[float, float, float]
    font_name: str
    bold: bool = False
    italic: bool = False
    stroke: float = 0.0  # >0 表示原文字用描边模拟粗体（伪粗体）

    @property
    def is_cjk(self) -> bool:
        return bool(_CJK_PATTERN.search(self.text))


@dataclass
class ResolvedFont:
    """一次改写实际会使用的字体。"""

    font: "fitz.Font"
    label: str
    source: str  # embedded / system / builtin


@dataclass
class ReplaceResult:
    font_label: str = ""
    font_source: str = ""
    hscale: float = 1.0
    overflow: bool = False


def _srgb_to_rgb(value: int) -> tuple[float, float, float]:
    value = int(value)
    return (
        ((value >> 16) & 0xFF) / 255.0,
        ((value >> 8) & 0xFF) / 255.0,
        (value & 0xFF) / 255.0,
    )


# ================= 字体查找 =================

# 常见字体族 → (常规, 粗体, 斜体, 粗斜体) 文件名
_FONT_FILES: dict[str, tuple[str, str, str, str]] = {
    "simsun": ("simsun.ttc", "simsun.ttc", "simsun.ttc", "simsun.ttc"),
    "nsimsun": ("simsun.ttc", "simsun.ttc", "simsun.ttc", "simsun.ttc"),
    "simhei": ("simhei.ttf", "simhei.ttf", "simhei.ttf", "simhei.ttf"),
    "microsoftyahei": ("msyh.ttc", "msyhbd.ttc", "msyh.ttc", "msyhbd.ttc"),
    "microsoftyaheiui": ("msyh.ttc", "msyhbd.ttc", "msyh.ttc", "msyhbd.ttc"),
    "msyh": ("msyh.ttc", "msyhbd.ttc", "msyh.ttc", "msyhbd.ttc"),
    "simkai": ("simkai.ttf", "simkai.ttf", "simkai.ttf", "simkai.ttf"),
    "kaiti": ("simkai.ttf", "simkai.ttf", "simkai.ttf", "simkai.ttf"),
    "simfang": ("simfang.ttf", "simfang.ttf", "simfang.ttf", "simfang.ttf"),
    "fangsong": ("simfang.ttf", "simfang.ttf", "simfang.ttf", "simfang.ttf"),
    "dengxian": ("deng.ttf", "dengb.ttf", "deng.ttf", "dengb.ttf"),
    "stzhongsong": ("STZHONGS.TTF", "STZHONGS.TTF", "STZHONGS.TTF", "STZHONGS.TTF"),
    "arial": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "helvetica": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "helveticaneue": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
    "timesnewroman": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
    "times": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"),
    "couriernew": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
    "courier": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf"),
    "calibri": ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    "cambria": ("cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf"),
    "segoeui": ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"),
    "tahoma": ("tahoma.ttf", "tahomabd.ttf", "tahoma.ttf", "tahomabd.ttf"),
    "verdana": ("verdana.ttf", "verdanab.ttf", "verdanai.ttf", "verdanaz.ttf"),
    "georgia": ("georgia.ttf", "georgiab.ttf", "georgiai.ttf", "georgiaz.ttf"),
    "consolas": ("consola.ttf", "consolab.ttf", "consolai.ttf", "consolaz.ttf"),
    "candara": ("Candara.ttf", "Candarab.ttf", "Candarai.ttf", "Candaraz.ttf"),
    "corbel": ("corbel.ttf", "corbelb.ttf", "corbeli.ttf", "corbelz.ttf"),
    "constantia": ("constan.ttf", "constanb.ttf", "constani.ttf", "constanz.ttf"),
}

# 中文字体名（PDF 里可能直接写中文名）
_ALIASES = {
    "宋体": "simsun",
    "新宋体": "nsimsun",
    "黑体": "simhei",
    "微软雅黑": "microsoftyahei",
    "楷体": "kaiti",
    "楷体gb2312": "kaiti",
    "仿宋": "fangsong",
    "仿宋gb2312": "fangsong",
    "等线": "dengxian",
    "华文中宋": "stzhongsong",
    "simsunandbold": "simsun",
    "simheiitalic": "simhei",
    # 拼音/英文族名：PDF 里常见 SimSun 写成 Heiti、Songti 等
    "heiti": "simhei",
    "songti": "simsun",
    "stkaiti": "kaiti",
    "stxihei": "simhei",
    "stsong": "stzhongsong",
    "stfangsong": "fangsong",
}

_NORMALIZE_STRIP = re.compile(r"[^a-z0-9\u4e00-\u9fff]")
_GENERIC_CJK = ("msyh.ttc", "simsun.ttc", "simhei.ttf", "simkai.ttf")
_GENERIC_LATIN = ("arial.ttf", "segoeui.ttf", "calibri.ttf", "times.ttf")

_FONT_CACHE: dict[str, Optional["fitz.Font"]] = {}
_FONT_FILE_LIST: Optional[list[tuple[str, str]]] = None


def _normalize_font_name(name: str) -> str:
    """把 PDF 里的字体名规整成可用于查表的族名。"""
    text = _SUBSET_PREFIX.sub("", str(name or ""))
    text = text.split(",")[0]
    norm = _NORMALIZE_STRIP.sub("", text.lower())
    changed = True
    while changed and norm:
        changed = False
        for suffix in _FONT_SUFFIX:
            if norm.endswith(suffix) and len(norm) > len(suffix):
                norm = norm[: -len(suffix)]
                changed = True
    return _ALIASES.get(norm, norm)


def _font_dirs() -> list[Path]:
    dirs = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",
        Path.home() / ".fonts",
        Path("/usr/share/fonts"),
        Path("/Library/Fonts"),
    ]
    return [d for d in dirs if str(d) and d.is_dir()]


def _scan_font_files() -> list[tuple[str, str]]:
    """扫描系统字体目录，返回 (规整名, 文件名) 列表（按需缓存）。"""
    global _FONT_FILE_LIST
    if _FONT_FILE_LIST is not None:
        return _FONT_FILE_LIST
    found: list[tuple[str, str]] = []
    for folder in _font_dirs():
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for filename in names:
            if not filename.lower().endswith((".ttf", ".ttc", ".otf")):
                continue
            stem = _normalize_font_name(Path(filename).stem)
            if stem:
                found.append((stem, filename))
    _FONT_FILE_LIST = found
    return found


def _candidate_files(span: "TextSpanInfo") -> list[Path]:
    key = _normalize_font_name(span.font_name)
    filenames: list[str] = []

    def add(name: str) -> None:
        if name and name not in filenames:
            filenames.append(name)

    entry = _FONT_FILES.get(key)
    if entry is not None:
        style = 3 if (span.bold and span.italic) else (1 if span.bold else (2 if span.italic else 0))
        add(entry[style])
        add(entry[0])
    for stem, filename in _scan_font_files():
        if key and (stem == key or stem.startswith(key) or key.startswith(stem)):
            add(filename)
    for filename in _GENERIC_CJK if span.is_cjk else _GENERIC_LATIN:
        add(filename)

    result: list[Path] = []
    for folder in _font_dirs():
        for filename in filenames:
            path = folder / filename
            if path not in result:
                result.append(path)
    return result


def _load_font_file(path: Path) -> Optional["fitz.Font"]:
    key = str(path)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = fitz.Font(fontfile=key)
        except Exception:
            _FONT_CACHE[key] = None
    return _FONT_CACHE[key]


def _supports(font: "fitz.Font", chars: set[str]) -> bool:
    """字体是否能覆盖这些字符（无法判断时按可用处理）。"""
    try:
        for ch in chars:
            if ch.isspace():
                continue
            if not font.has_glyph(ord(ch)):
                return False
    except Exception:
        return True
    return True


def _embedded_font(
    document: PdfDocument, page, span: "TextSpanInfo", chars: set[str]
) -> Optional[ResolvedFont]:
    try:
        entries = page.get_fonts(full=True)
    except Exception:
        return None
    target = _normalize_font_name(span.font_name)
    raw_doc = getattr(document, "_doc", None)
    if raw_doc is None:
        return None
    for entry in entries:
        if len(entry) < 5:
            continue
        xref, basefont = int(entry[0]), str(entry[3] or "")
        if _SUBSET_PREFIX.match(basefont):
            continue  # 子集字体缺少新字形的概率很高
        norm = _normalize_font_name(basefont)
        if target and norm and not (norm == target or norm.startswith(target) or target.startswith(norm)):
            continue
        try:
            base, ext, _subtype, buffer = raw_doc.extract_font(xref)
        except Exception:
            continue
        if not buffer or str(ext).lower() not in ("ttf", "otf", "ttc", "cff"):
            continue
        try:
            font = fitz.Font(fontbuffer=buffer)
        except Exception:
            continue
        if not _supports(font, chars):
            continue
        return ResolvedFont(font, f"原文档内嵌字体 {base or basefont}", "embedded")
    return None


def _builtin_font(span: "TextSpanInfo", chars: set[str]) -> ResolvedFont:
    cjk = bool(_CJK_PATTERN.search("".join(chars))) or span.is_cjk
    if cjk:
        names = ["china-s"]
    elif span.bold and span.italic:
        names = ["hebi"]
    elif span.bold:
        names = ["hebo"]
    elif span.italic:
        names = ["heit"]
    else:
        names = ["helv"]
    names.append("helv")
    for name in names:
        try:
            font = fitz.Font(fontname=name)
        except Exception:
            continue
        return ResolvedFont(font, f"内置近似字体 {name}", "builtin")
    return ResolvedFont(fitz.Font(fontname="helv"), "内置基础字体 helv", "builtin")


def resolve_font(
    document: PdfDocument, page, span: "TextSpanInfo", text: Optional[str] = None
) -> ResolvedFont:
    """挑选用于改写的字体：系统同族字体 → 内嵌字体 → 内置字体。"""
    content = text if text is not None else span.text
    chars = set(content or "")
    for path in _candidate_files(span):
        if not path.exists():
            continue
        font = _load_font_file(path)
        if font is None or not _supports(font, chars):
            continue
        return ResolvedFont(font, f"系统字体 {font.name or path.stem}", "system")
    embedded = _embedded_font(document, page, span, chars)
    if embedded is not None:
        return embedded
    return _builtin_font(span, chars)


# ================= 文字片段 =================


def _span_from_dict(span: dict) -> Optional[TextSpanInfo]:
    text = span.get("text", "")
    if not text.strip():
        return None
    bbox = span.get("bbox") or (0, 0, 0, 0)
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x1 - x0 <= 0.2 or y1 - y0 <= 0.2:
        return None
    flags = int(span.get("flags", 0) or 0)
    origin = span.get("origin") or (x0, y1)
    return TextSpanInfo(
        text=text,
        bbox=(x0, y0, x1, y1),
        origin=(float(origin[0]), float(origin[1])),
        size=float(span.get("size", 12.0) or 12.0),
        color=_srgb_to_rgb(span.get("color", 0)),
        font_name=str(span.get("font", "")),
        bold=bool(flags & 16),
        italic=bool(flags & 2),
    )


def _stroke_map(page) -> list[tuple[tuple[float, float, float, float], float]]:
    """收集页面里以描边方式绘制的文字及其线宽。

    WPS / Word 导出的表头常用 ``Tr 2``（填充 + 描边）+ 细线宽模拟粗体，
    这种伪粗体只在 ``get_texttrace()`` 的 linewidth 字段里可见。
    """
    try:
        traces = page.get_texttrace()
    except Exception:
        return []
    found: list[tuple[tuple[float, float, float, float], float]] = []
    for trace in traces:
        width = trace.get("linewidth")
        if width is None:
            continue
        try:
            width = float(width)
        except (TypeError, ValueError):
            continue
        bbox = trace.get("bbox")
        if width <= 0 or not bbox:
            continue
        found.append(((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])), width))
    return found


def _stroke_for(
    bbox: tuple[float, float, float, float],
    strokes: list[tuple[tuple[float, float, float, float], float]],
) -> float:
    """判断文字片段是否带伪粗体：描边字符的方框中心落在片段内即命中。"""
    if not strokes:
        return 0.0
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    for (x0, y0, x1, y1), width in strokes:
        if x0 - 0.5 <= cx <= x1 + 0.5 and y0 - 0.5 <= cy <= y1 + 0.5:
            return width
    return 0.0


def find_spans(page) -> list[TextSpanInfo]:
    """返回页面内全部可编辑文字片段（用于“编辑内容”模式的方框提示）。"""
    spans: list[TextSpanInfo] = []
    try:
        data = page.get_text("dict")
    except Exception:
        return spans
    for block in data.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for raw in line.get("spans", []):
                info = _span_from_dict(raw)
                if info is not None:
                    spans.append(info)
    strokes = _stroke_map(page)
    if strokes:
        for info in spans:
            info.stroke = _stroke_for(info.bbox, strokes)
    return spans


def text_width(font: "fitz.Font", text: str, size: float) -> float:
    try:
        return float(font.text_length(text, size))
    except Exception:
        cjk = len(_CJK_PATTERN.findall(text))
        return (len(text) - cjk) * size * 0.5 + cjk * size


def _apply_stroke_width(page, width: float) -> None:
    """把刚写入文字的内容流线宽改成原文档使用的值。

    PyMuPDF 在 render_mode != 0 时固定用 字号*0.05 作为描边宽度，
    比原文档的伪粗体（约 0.03 * 字号）粗得多，直接改写内容流才不跑偏。
    """
    raw = page.parent
    try:
        xrefs = page.get_contents()
    except Exception:
        return
    for xref in reversed(xrefs):
        try:
            buf = raw.xref_stream(xref)
        except Exception:
            continue
        if not buf:
            continue
        text = buf.decode("latin-1", "ignore")
        if "Tr" not in text:
            continue
        new_text, count = re.subn(
            r"(?<![\d.])([\d.]+)\s+w(?![a-zA-Z])", f"{width:.5f} w", text, count=1
        )
        if count:
            try:
                raw.update_stream(xref, new_text.encode("latin-1"))
            except Exception:
                pass
        return


def replace_span_text(
    document: PdfDocument, page_index: int, span: TextSpanInfo, new_text: str
) -> ReplaceResult:
    """删除原文字片段并写入新文字；new_text 为空表示只删除。"""
    page = document.load_page(page_index)
    rect = fitz.Rect(span.bbox)
    if rect.is_empty:
        raise ValueError("无法定位这段文字的区域")

    result = ReplaceResult()
    choice: Optional[ResolvedFont] = None
    if new_text:
        choice = resolve_font(document, page, span, new_text)
        result.font_label = choice.label
        result.font_source = choice.source
        original_width = span.bbox[2] - span.bbox[0]
        natural = text_width(choice.font, new_text, span.size)
        if natural > original_width > 0:
            scale = original_width / natural
            # 新文字更长时轻微横向压缩，尽量保持原来的占位；压缩超过 15% 会明显变形，
            # 此时不压缩，交给界面提示用户可能重叠
            if scale >= 0.85:
                result.hscale = scale
            else:
                result.overflow = True

    page.add_redact_annot(rect, fill=None, cross_out=False)
    page.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
    )

    if new_text and choice is not None:
        writer = fitz.TextWriter(page.rect)
        writer.append(fitz.Point(*span.origin), new_text, font=choice.font, fontsize=span.size)
        morph = None
        if result.hscale < 1.0:
            morph = (fitz.Point(*span.origin), fitz.Matrix(result.hscale, 0, 0, 1, 0, 0))
        # 原文字若是伪粗体（描边文字），改写时同样描边，否则笔画会变细、看起来发灰
        stroked = span.stroke > 0
        writer.write_text(page, color=span.color, morph=morph, render_mode=2 if stroked else 0)
        if stroked:
            _apply_stroke_width(page, span.stroke)

    document.mark_page_content_changed(page_index)
    return result
