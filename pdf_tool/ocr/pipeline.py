"""OCR 识别翻译流水线：PDF → 页面 → 文字层 / 图像 OCR → 分块 → 翻译 → 重建 PDF。

流程与 manga-image-translator 的思路一致（检测文本块 → 翻译 → 在原位置回填），
但这里不依赖深度学习模型：优先使用 PDF 自带文字层，扫描件才渲染成图片交给系统 OCR，
因此零额外依赖、离线也能跑识别，只有翻译这一步需要联网。
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ..core.errors import ensure_writable_dir
from ..core.fitz_backend import fitz
from ..core.logging_setup import Timer, format_duration
from ..core.renderer import RenderSource
from ..ops.file_ops import open_source_document, save_document_atomic
from . import engines, plan, text_group
from .models import (
    DOC_MODE_MANGA,
    OcrBlock,
    OcrEngineUnavailable,
    OcrError,
    OcrLine,
    OcrOptions,
    OcrTranslationResult,
    PageResult,
    TranslationFailed,
    get_workflow,
)
from .translate import (
    Translator,
    is_translatable,
    looks_like_meta_reply,
    looks_untranslated,
    normalize_source,
    provider_label,
)

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]
logger = logging.getLogger("pdftool.ocr")

_FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
)

_ASCII_RE = re.compile(r"[\x20-\x7e]")

# 中文排版禁则：这些标点不能出现在行首（放不下时允许挂在本行末尾）
_NO_LINE_START = set("！？。，、；：）」』】…—·%")

# 封面美术字常见的「人名 + 刊名」结构：拆成两行时优先在人名后面断开，
# 不能把「海绵宝宝」拆到两行去
_NAME_PREFIXES = ("海绵宝宝", "派大星", "章鱼哥", "蟹老板", "痞老板", "珊迪")

# 期号、价格、条码这类不需要翻译的内容：标题铺底盖到它们时要按原样补画回去
_KEEP_LINE = re.compile(r"^[\s#$￥€£¥\d.,:+\-–—/×xX%]+$")

# 拟声词/音效词：漫画里这类词本身就是画面的一部分，保留原样比翻成中文更自然
_SFX_WORDS = frozenset(
    """
    splash glug bip beep bzz buzz zzz boom bang crash smash thud wham bam pow
    swoosh whoosh blub gurgle burp cough sigh gasp hmm huh ahem psst oof ouch yikes whee
    ha haha hee ho grr argh ow zap click clack clank ding dong ring rattle rustle slurp
    munch crunch chomp pop fizz hiss sizzle drip plop splat squish squeak creak groan moan
    wail sob sniff snort chuckle giggle snicker mumble mutter whisper shout scream yell roar
    growl bark meow woof quack oink moo baa chirp tweet honk vroom screech skid
    knock tap thump bump slap punch chop bite gulp sip chew shake
    glub haw tee heh bah gah yah yip hoot toot boop bleep clang thwack bonk yow
    bwa bwaa bwah nya nyaa nyeh pfft pff ptui tsk tut mwah smooch
    fin
    """.split()
)


def _known_sfx(word: str) -> bool:
    """音效词或它的重复写法（GLUGGLUG、KNOCKKNOCK、FIZZFIZZ）。"""
    if word in _SFX_WORDS:
        return True
    length = len(word)
    for size in range(2, length // 2 + 1):
        if length % size == 0 and word == word[:size] * (length // size):
            return word[:size] in _SFX_WORDS
    return False

# 台词里最常见的功能词：出现任何一个就说明这是一句话，不是音效
_SFX_STOP_WORDS = frozenset(
    """
    the a an and or but if of to in on at is are was were be been am i you he she it we
    they me my your his her our their them this that these those what who how why when
    where do does did not no yes can could will would should have has had with for from
    as so just now here there all any some more most very too then than out up down off
    over under again one two three
    """.split()
)


def _looks_like_sfx(block: OcrBlock, bubbles) -> bool:
    """判断一段文字是不是拟声词/音效：只认短小的音效，整句台词一律照常翻译。

    音效词通常很短（SPLASH、GLUG GLUG、BWA-HA-HA、KNOCK KNOCK），而气泡外的
    斜排台词也很短，所以字数、功能词、重复字母/重复单词三个条件必须同时收紧，
    否则「H-H-HERE IT COMES!!」这种结巴台词会被误当成音效跳过。
    """
    text = block.text.strip()
    if not text or len(text) > 28:
        return False
    words = re.findall(r"[A-Za-z]+", text)
    if not words or len(words) > 4:
        return False
    lowered = [word.lower() for word in words]
    if any(word in _SFX_STOP_WORDS for word in lowered):
        return False
    # AAAUUUGGGHHH、ZZZZ 这类拉长音
    if re.search(r"([A-Za-z])\1{2,}", text):
        return True
    # KNOCK KNOCK、HA HA、FIZZ FIZZ
    if len(lowered) >= 2 and len(set(lowered)) == 1:
        return True
    # 所有词都是已知音效（SPLASH、GLUG GLUG、BWA-HA-HA），才算音效；
    # 只要混进一个普通词就仍有可能是台词，交给翻译
    return all(_known_sfx(word) for word in lowered)


# ==================== 中文字体与排版 ====================


class _CjkFont:
    """用于回填译文的中文字体（优先黑体，缺失时退回雅黑 / 宋体）。"""

    def __init__(self) -> None:
        self.path: Optional[Path] = None
        self.name = "ocrzh"
        self.font = None
        for candidate in _FONT_CANDIDATES:
            if candidate.exists():
                self.path = candidate
                try:
                    self.font = fitz.Font(fontfile=str(candidate))
                except Exception:
                    self.font = None
                if self.font is not None:
                    break
        if self.font is None:
            # 实在找不到字体就交给 PyMuPDF 内置的简体中文字体
            self.name = "china-s"
            self.path = None

    def measure(self, text: str, size: float) -> float:
        if self.font is not None:
            try:
                return float(self.font.text_length(text, fontsize=size))
            except Exception:
                pass
        return sum(size * (0.5 if _ASCII_RE.match(ch) else 1.0) for ch in text)

    def ascender(self) -> float:
        if self.font is not None:
            try:
                return float(self.font.ascender)
            except Exception:
                pass
        return 0.88

    def insert(self, page, point, text: str, size: float, color=(0, 0, 0), morph=None) -> None:
        kwargs = {"fontname": self.name, "fontsize": size, "color": color}
        if self.path is not None:
            kwargs["fontfile"] = str(self.path)
        if morph is not None:
            # 任意角度的旋转只有 morph 支持（rotate 参数只认 90 度的倍数）
            kwargs["morph"] = morph
        page.insert_text(point, text, **kwargs)


_FONT_SINGLETON: Optional[_CjkFont] = None


def _cjk_font() -> _CjkFont:
    global _FONT_SINGLETON
    if _FONT_SINGLETON is None:
        _FONT_SINGLETON = _CjkFont()
    return _FONT_SINGLETON


def _layout_lines(text: str, size: float, max_width: float, font: _CjkFont) -> list[str]:
    """按实际字宽贪心折行：中文没有空格，不能指望自动换行。"""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        current = ""
        for token in _wrap_tokens(paragraph):
            if not current and token.isspace():
                continue
            if current and font.measure(current + token, size) > max_width:
                if token[0] in _NO_LINE_START:
                    # 标点不放行首：宁可让这一行稍微超宽一点
                    current += token
                    lines.append(current)
                    current = ""
                    continue
                lines.append(current)
                current = ""
                if token.isspace():
                    continue
            if font.measure(token, size) > max_width and not current:
                # 整词比行还宽（长网址）：只能退回逐字切
                for char in token:
                    if current and font.measure(current + char, size) > max_width:
                        lines.append(current)
                        current = ""
                    current += char
                continue
            current += token
        if current:
            lines.append(current)
    return lines


_ASCII_WORD = re.compile(r"[0-9A-Za-z][0-9A-Za-z.,:;%+\-/×'’\"()]*")


def _wrap_tokens(paragraph: str) -> list[str]:
    """把段落切成不可再分的「词」：英文单词、数字、标点各自整体换行。

    逐字折行会把 ``14`` 拆成 ``1`` / ``4``、把 ``CNY 87.62`` 拆成 ``CNY 8`` / ``7.62``，
    排版看起来像掉字；英文和数字必须按整词搬行。
    """
    tokens: list[str] = []
    last = 0
    for match in _ASCII_WORD.finditer(paragraph):
        if match.start() > last:
            tokens.extend(paragraph[last : match.start()])
        tokens.append(match.group(0))
        last = match.end()
    if last < len(paragraph):
        tokens.extend(paragraph[last:])
    # 「CNY 87.62」「£ 400」这类「币种/单位 + 数字」在中间空格处断开也像掉字，绑成一个词
    merged: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if (
            re.fullmatch(r"[A-Za-z]{1,4}", token)
            and index + 2 < len(tokens)
            and tokens[index + 1].isspace()
            and re.fullmatch(r"[\d.,]+", tokens[index + 2])
        ):
            merged.append(token + tokens[index + 1] + tokens[index + 2])
            index += 3
            continue
        merged.append(token)
        index += 1
    return merged


def _draw_block_text(
    page,
    rect,
    text: str,
    hint: float,
    center: bool,
    single: bool = False,
    line_height: Optional[float] = None,
    color=(0, 0, 0),
    obstacles: Optional[list] = None,
    angle: float = 0.0,
) -> bool:
    """在矩形内回填译文：优先保持原字号与原行距，放不下才逐步缩小。"""
    text = text.strip()
    if not text:
        return False
    font = _cjk_font()
    # OCR 的行框是贴着字形画的，单行块（标题、菜单项）按行高当字号会差一点放不下，
    # 上下各留 1/4 字高再排版，标题才不会被自动缩号
    if single and not angle:
        rect = rect + (0.0, -hint * 0.25, 0.0, hint * 0.25)
    rect = rect & fitz.Rect(page.rect)
    if obstacles:
        # 相邻块的文字区只在边缘压进一点点（页脚两段版权行、上下紧贴的气泡）时，
        # 把排字框从压边的一侧让开，比一味缩字号更自然，也不会把小块缩到看不清。
        rect = _trim_obstacles(rect, obstacles, fitz.Rect(page.rect))
    pad = min(3.0, max(1.0, rect.width * 0.02))
    inner_width = max(6.0, rect.width - pad * 2)
    inner_height = max(6.0, rect.height + 0.5)
    size = max(4.5, hint)
    while size > 4.5:
        lines = _layout_lines(text, size, inner_width, font)
        if (
            len(lines) == 2
            and len(lines[1]) <= 2
            and len(text) <= 12
            and "\n" not in text
            and " " not in text
        ):
            # 两行时最后一行只剩一两个字（「海绵宝宝漫 / 画」）比缩号还难看：
            # 在字号不变的前提下把两行拆匀，封面两行美术字也能对上原文的断行
            half = (len(text) + 1) // 2
            while half < len(text) and text[half] in _NO_LINE_START:
                half += 1
            if half < len(text):
                candidate = [text[:half], text[half:]]
                if all(font.measure(part, size) <= inner_width for part in candidate):
                    lines = candidate
        if lines and single and len(lines) > 1:
            # 单行块（标题、日期、导航项）原文就是一行：宁可缩字号也别折成两行，
            # 否则会向上/向下溢出行框，压到相邻内容
            size -= 0.5
            continue
        if lines:
            # 多行块沿用原文行距，译文才能落在原来的行上；缩号时行距按比例跟着缩。
            # 行距最多放到 1.35 倍字号，避免原文行距很松时译文行数变多反而溢出。
            step = line_height * size / hint if line_height and hint > 0 else size * 1.18
            # 行距不能小于字高：OCR 行框互相重叠（美术字、密排气泡）时原文行距
            # 比字还小，照抄会让译文行叠在一起（第 8 页「这下得用 / 非常手段」）。
            step = min(max(step, size * 1.02), size * 1.35)
            total = step * len(lines)
            if total <= inner_height:
                if obstacles:
                    box = _text_bbox(rect, lines, size, step, center, single, pad, font, angle)
                    if _hits_obstacle(box, obstacles):
                        # 译文会压到相邻块的文字：先缩字号，实在放不下才强行写出
                        size -= 0.5
                        continue
                _paint(page, rect, lines, size, step, hint, center, single, pad, font, color, angle)
                return True
        size -= 0.5
    # 缩到最小号仍放不下（中文比英文长很多）：允许折行画出来，宁可稍挤也不丢字
    lines = _layout_lines(text, 4.5, inner_width, font)
    if not lines:
        return False
    step = line_height * 4.5 / hint if line_height and hint > 0 else 4.5 * 1.18
    step = min(max(step, 4.5 * 1.02), 4.5 * 1.35)
    _paint(page, rect, lines, 4.5, step, hint, center, single, pad, font, color, angle)
    return True


def _trim_obstacles(rect: fitz.Rect, obstacles, page_rect: fitz.Rect) -> fitz.Rect:
    """把排字框从相邻文字块压进来的那条边让开（只处理边缘浅重叠）。"""
    for obstacle in obstacles:
        inter = rect & obstacle
        if inter.is_empty:
            continue
        # 深度重叠（标题压住气泡这种）没法靠让边解决，交给缩字号
        if inter.height > 0.4 * rect.height or inter.width < 0.25 * rect.width:
            continue
        center_y = rect.y0 + rect.height / 2.0
        if obstacle.y0 <= center_y:
            # 障碍在上方：上边往下让；让完太矮就整体下移，保留原有行高
            if rect.height - inter.height >= 6.0:
                rect.y0 = inter.y1
            else:
                shift = min(inter.height + 0.5, page_rect.y1 - rect.y1)
                if shift > 0:
                    rect = rect + (0.0, shift, 0.0, shift)
        else:
            if rect.height - inter.height >= 6.0:
                rect.y1 = inter.y0
            else:
                shift = min(inter.height + 0.5, rect.y0 - page_rect.y0)
                if shift > 0:
                    rect = rect - (0.0, shift, 0.0, shift)
    return rect


def _text_bbox(rect, lines, size, step, center, single, pad, font, angle: float = 0.0) -> fitz.Rect:
    """按 _paint 的落点估算译文的实际外接框，用来检查是否压到相邻文字块。"""
    ascender = font.ascender() * size
    total = step * len(lines)
    if center or single:
        top = rect.y0 + (rect.height - total) / 2.0 + ascender
    else:
        top = rect.y0 + pad + ascender
    box = fitz.Rect(rect.x0, top - ascender, rect.x0, top + size * 0.3)
    for index, line in enumerate(lines):
        width = font.measure(line, size)
        x = rect.x0 + (rect.width - width) / 2.0 if center else rect.x0 + pad
        baseline = top + index * step
        box |= fitz.Rect(x, baseline - ascender, x + width, baseline + size * 0.3)
    if abs(angle) >= 0.5:
        # 斜排译文按实际旋转后的四角取外接框，否则障碍检测会误判位置
        rad = math.radians(angle)
        cos_v, sin_v = math.cos(rad), math.sin(rad)
        cx = (rect.x0 + rect.x1) / 2.0
        cy = (rect.y0 + rect.y1) / 2.0
        corners = [fitz.Point(box.x0, box.y0), fitz.Point(box.x1, box.y0),
                   fitz.Point(box.x1, box.y1), fitz.Point(box.x0, box.y1)]
        rotated = [fitz.Point(cx + (p.x - cx) * cos_v - (p.y - cy) * sin_v,
                              cy + (p.x - cx) * sin_v + (p.y - cy) * cos_v)
                   for p in corners]
        box = fitz.Rect(rotated[0], rotated[0])
        for point in rotated[1:]:
            box |= fitz.Rect(point, point)
    return box


def _hits_obstacle(box: fitz.Rect, obstacles) -> bool:
    """译文框是否明显压到别的文字块（少量贴边不算，避免正常相邻气泡互相缩号）。"""
    area = box.get_area()
    if area <= 0:
        return False
    for obstacle in obstacles:
        inter = box & obstacle
        if inter.is_empty:
            continue
        if inter.get_area() >= 0.15 * min(area, obstacle.get_area()):
            return True
    return False


def _paint(page, rect, lines, size, step, hint, center, single, pad, font, color, angle: float = 0.0) -> None:
    ascender = font.ascender() * size
    total = step * len(lines)
    if center or single:
        # 单行块垂直居中，基线才会落在原来那一行上
        top = rect.y0 + (rect.height - total) / 2.0 + ascender
    else:
        top = rect.y0 + pad + ascender
    morph = None
    if abs(angle) >= 0.5:
        # 绕块中心整体旋转，跟原文的倾斜角度对齐（SPLASH 这类斜排拟声词）
        pivot = fitz.Point((rect.x0 + rect.x1) / 2.0, (rect.y0 + rect.y1) / 2.0)
        rad = math.radians(angle)
        morph = (pivot, fitz.Matrix(math.cos(rad), math.sin(rad), -math.sin(rad), math.cos(rad), 0, 0))
    for index, line in enumerate(lines):
        width = font.measure(line, size)
        x = rect.x0 + (rect.width - width) / 2.0 if center else rect.x0 + pad
        font.insert(page, fitz.Point(x, top + index * step), line, size, color, morph)


# ==================== 文本块聚类 ====================


def _rect(line: OcrLine) -> fitz.Rect:
    x0, y0, x1, y1 = line.rect
    return fitz.Rect(x0, y0, x1, y1)


def _single_column_block(block: OcrBlock) -> bool:
    """块内所有行是否都落在同一栏（并集宽度没有明显超出最宽的行）。"""
    if len(block.lines) < 2:
        return True
    widest = max(_rect(line).width for line in block.lines)
    return block.rect.width <= max(1.0, widest) * 1.4


def _group_lines(
    lines: list[OcrLine], page_width: float, page_height: float, manga: bool
) -> list[list[OcrLine]]:
    """按字号、行距、对齐关系把文本行聚成段落块（详见 text_group）。

    与旧实现「逐行成块」不同：同一段落内的多行会先合成一块再送去翻译；
    同时用 MST 拆分避免一行横贯整页时把整页串成一大段。
    """
    return text_group.group_lines(lines, page_width, page_height, manga)


def _split_stacked_groups(
    groups: list[list[OcrLine]], bubbles
) -> list[list[OcrLine]]:
    """把叠放在一起的两行拆成单独的块。

    封面的「SpongeBob」Logo 和下面的「COMiCS」刊名横幅是两个图形元素：
    行框会互相压住，字高也差一倍。合成一块会只用一种底色、一段译文，
    横幅的底色会被 Logo 的白纸色顶掉。行框竖直重叠且字号悬殊时直接拆开。
    """
    result: list[list[OcrLine]] = []
    for group in groups:
        if len(group) < 2:
            result.append(group)
            continue
        rect = _rect(group[0])
        for line in group[1:]:
            rect |= _rect(line)
        if _match_bubble(bubbles, rect) is not None:
            result.append(group)
            continue
        ordered = sorted(group, key=lambda line: line.rect[1])
        current = [ordered[0]]
        for line in ordered[1:]:
            prev = _rect(current[-1])
            box = _rect(line)
            overlap = min(prev.y1, box.y1) - max(prev.y0, box.y0)
            smaller = min(prev.height, box.height)
            taller = max(prev.height, box.height)
            if smaller > 0 and overlap > smaller * 0.10 and taller >= smaller * 1.5:
                result.append(current)
                current = [line]
            else:
                current.append(line)
        result.append(current)
    return result


def _ordered_text(lines: list[OcrLine]) -> str:
    return "\n".join(line.text for line in text_group.reading_order(lines))


def _block_from_lines(lines: list[OcrLine], origin: str) -> OcrBlock:
    rect = _rect(lines[0])
    for line in lines[1:]:
        rect |= _rect(line)
    polygon: list[tuple[float, float]] = []
    # 只有「一整块就是一个气泡」时才沿用检测轮廓；多行合并后单个轮廓会盖错别处
    if len(lines) == 1 and lines[0].polygon and len(lines[0].polygon) >= 3:
        polygon = list(lines[0].polygon)
    block = OcrBlock(rect=rect, lines=list(lines), text=_ordered_text(lines), origin=origin, polygon=polygon)
    # AI 视觉整页方案在识别时就给了译文：按阅读顺序拼起来，主循环不再送去翻译
    translations = [
        line.translation.strip()
        for line in text_group.reading_order(lines)
        if line.translation.strip()
    ]
    if translations:
        block.translation = "\n".join(translations)
    return block


# ==================== 页面处理 ====================


def _page_native_dpi(page) -> Optional[int]:
    """整页扫描图按原图像素反推 DPI；矢量页或碎片图返回 None。

    扫描漫画通常是一张整页图，按 300 DPI 渲染等于二次重采样；
    直接按原图像素渲染，细小的拟声词和边角文字才不会被糊掉。
    """
    try:
        images = page.get_images(full=True)
    except Exception:
        return None
    page_rect = fitz.Rect(page.rect)
    page_area = abs(page_rect)
    if page_area <= 0:
        return None
    doc = page.parent
    best_area = 0.0
    best_dpi = 0
    for item in images:
        try:
            xref = int(item[0])
            rects = page.get_image_rects(xref)
        except Exception:
            continue
        for rect in rects:
            area = abs(rect)
            # 只看占据半页以上的图，避免把角标、图标当成整页原图
            if area < page_area * 0.5 or area <= best_area:
                continue
            if rect.width <= 0 or rect.height <= 0:
                continue
            try:
                info = doc.extract_image(xref)
            except Exception:
                continue
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            if width <= 0 or height <= 0:
                continue
            dpi = int(
                round(max(width * 72.0 / rect.width, height * 72.0 / rect.height))
            )
            if 72 <= dpi <= 1200:
                best_area = area
                best_dpi = dpi
    return best_dpi or None


def _render_page(page, dpi: int, folder: Path, index: int) -> tuple[Path, fitz.Rect, int, int]:
    """把页面渲染成 PNG，返回（路径, 页面矩形, 像素宽, 像素高）。"""
    page_rect = fitz.Rect(page.rect)
    max_side = 9000
    width = page_rect.width * dpi / 72.0
    height = page_rect.height * dpi / 72.0
    if max(width, height) > max_side:
        dpi = max(72, int(dpi * max_side / max(width, height)))
    pixmap = page.get_pixmap(dpi=dpi, alpha=False, colorspace=fitz.csRGB)
    image_path = folder / f"page_{index + 1:04d}.png"
    try:
        pixmap.save(str(image_path))
    except Exception:
        # 系统清理工具可能把 %TEMP% 下的工作目录删掉（实测第 2 页渲染时目录已不存在），
        # 重建目录后改用 Python 直接落盘 PNG，不再依赖 MuPDF 的文件创建
        folder.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(pixmap.tobytes("png"))
    return image_path, page_rect, pixmap.width, pixmap.height


def _scale_bubbles(
    bubbles, pix_width: float, pix_height: float, page_rect: fitz.Rect
) -> list[tuple[float, float, float, float]]:
    """把气泡框从图片像素坐标换算成页面 point 坐标。"""
    if not bubbles:
        return []
    sx = page_rect.width / max(1.0, pix_width)
    sy = page_rect.height / max(1.0, pix_height)
    return [
        (
            page_rect.x0 + x0 * sx,
            page_rect.y0 + y0 * sy,
            page_rect.x0 + x1 * sx,
            page_rect.y0 + y1 * sy,
        )
        for x0, y0, x1, y1 in bubbles
    ]


def _scale_lines(
    lines: list[OcrLine], pix_width: float, pix_height: float, page_rect: fitz.Rect
) -> list[OcrLine]:
    """把 OCR 的像素坐标换算成页面 point 坐标。"""
    sx = page_rect.width / max(1.0, pix_width)
    sy = page_rect.height / max(1.0, pix_height)
    scaled: list[OcrLine] = []
    for line in lines:
        x0, y0, x1, y1 = line.rect
        rect = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
        vertical = (rect[3] - rect[1]) / max(1.0, rect[2] - rect[0]) > 2.2
        scaled.append(
            OcrLine(
                text=line.text,
                rect=rect,
                confidence=line.confidence,
                vertical=line.vertical or vertical,
                group=line.group,
                polygon=[(x * sx, y * sy) for x, y in line.polygon],
                angle=line.angle,
                translation=line.translation,
            )
        )
    return scaled


_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{2,7}\b")
_CONTENT_RE = re.compile(r"[0-9A-Za-z\u00c0-\u024f\u3040-\u30ff\u4e00-\u9fff]")


def _drop_symbol_lines(lines: list[OcrLine], manga: bool) -> list[OcrLine]:
    """丢掉纯符号的「文本行」（截图里的装饰星标、图标轮廓被 OCR 当成文字）。

    这类框没有任何内容可翻译，却会把所在块的矩形撑到图片上，导致译文压住图片；
    漫画里的「！！」「…」本身有语义，因此只在文档模式过滤。
    """
    if manga:
        return lines
    kept = [line for line in lines if _CONTENT_RE.search(line.text)]
    return kept or lines


def _fix_ocr_tokens(lines: list[OcrLine]) -> list[tuple[str, str, int]]:
    """用整页的重复写法纠正字母误认（实测标题里的 CPI 被认成 CPT）。

    只处理全大写缩写：同页出现 3 次以上的写法视为可信；只出现 1 次的写法若与它等长
    且只差一个字符，就按上下文改过来。返回 [(错写法, 正确写法, 处数)]。
    """
    counts: Counter[str] = Counter()
    for line in lines:
        counts.update(_ACRONYM_RE.findall(line.text))
    trusted = {token for token, count in counts.items() if count >= 3}
    if not trusted:
        return []
    fixes: dict[str, str] = {}
    for token, count in counts.items():
        if count != 1 or token in trusted:
            continue
        for candidate in trusted:
            if len(candidate) == len(token) and sum(a != b for a, b in zip(token, candidate)) == 1:
                fixes[token] = candidate
                break
    if not fixes:
        return []
    applied: Counter[str] = Counter()

    def replace(match: re.Match[str]) -> str:
        fixed = fixes.get(match.group(0))
        if fixed is None:
            return match.group(0)
        applied[match.group(0)] += 1
        return fixed

    for line in lines:
        line.text = _ACRONYM_RE.sub(replace, line.text)
    return [(bad, good, applied[bad]) for bad, good in fixes.items() if applied[bad]]


def _redact(page, blocks: list[OcrBlock]) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """文字层页面：把原文从内容流里真正删掉（保留底图），再回填译文。

    颜色必须在这一步采样：原文被抹掉之后再采样，只能在空白底上瞎猜，黑字会变成中灰。
    """
    palettes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for block in blocks:
        # 逐行删除：段落块的并集矩形可能跨栏、跨标签，会误删邻栏内容
        palette = _sample_colors(page, block.rect)
        palettes.append(palette)
        background, _foreground = palette
        for line in block.lines:
            rect = _rect(line) + (-1.0, -1.0, 1.0, 1.0)
            page.add_redact_annot(rect, fill=background)
    try:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
    except TypeError:
        page.apply_redactions()
    except Exception:
        pass
    return palettes


def _line_spacing(block: OcrBlock) -> Optional[float]:
    """块内相邻行的真实行距。

    OCR 会把同一视觉行切成多个框（行首大写、按钮文字等），这些框的 y 只差 1~2pt，
    必须按「至少半行高」过滤掉，否则行距会被算成 1pt。
    """
    heights = sorted(_rect(line).height for line in block.lines)
    if len(heights) < 2:
        return None
    typical = heights[len(heights) // 2]
    tops = sorted(_rect(line).y0 for line in block.lines)
    gaps = [
        second - first
        for first, second in zip(tops, tops[1:])
        if second - first > max(1.0, typical * 0.5)
    ]
    if not gaps:
        return None
    gaps.sort()
    return gaps[len(gaps) // 2]


def _weighted_median(pairs: list[tuple[float, int]]) -> float:
    ordered = sorted(pairs)
    total = sum(weight for _, weight in ordered) or 1
    cumulative = 0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= total / 2:
            return float(value)
    return float(ordered[-1][0])


def _block_font(block: OcrBlock) -> float:
    """由行距 / 行高估算原文这一块的字号。"""
    spacing = _line_spacing(block)
    if spacing:
        # 中文常用 1.4 倍行距：由原文行距反推正文字号
        return spacing / 1.4
    heights = sorted(_rect(line).height for line in block.lines)
    return heights[len(heights) // 2] * 0.95 if heights else 10.0


def _assign_fonts(blocks: list[OcrBlock]) -> list[float]:
    """按正文字号归并每块的字体大小。

    行框贴着字形，同一段正文的行高会浮动 20%，直接用会导致译文 11pt / 15pt 混排。
    多行块优先用「行距 / 1.4」还原字号（行距比行框高度稳定），单行块用行高。
    再以字数加权中位数当正文字号，把接近正文的块统一；明显更小的字保持原字号，
    不再放大到正文大小，否则密集网页里的小字（导航、参数表）会折行压到相邻内容。
    """
    entries: list[tuple[float, int]] = []
    for block in blocks:
        entries.append((_block_font(block), max(1, len(block.text))))
    if not entries:
        return []
    body = _weighted_median(entries)
    fonts: list[float] = []
    for font, _weight in entries:
        if font > body * 1.35:
            fonts.append(font)
        elif font < body * 0.82:
            # 小字只保留原大小，绝不放大；四舍五入到 0.5pt，避免同一区域字号线乱跳
            fonts.append(max(4.5, round(font * 2) / 2))
        else:
            fonts.append(body)
    return fonts


def _sample_colors(page, rect) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """采样文字块附近的底色与文字颜色（0~1 的 RGB），让译文融入原图。

    截图类 PDF 里文字可能压在彩色按钮、色块或浅灰底上，统一铺白、写黑会非常显眼。
    底色取区域内出现最多的颜色；文字色取与底色差异明显的像素的中位数（抗锯齿
    像素会向底色过渡，用中位数比取最暗更接近真实墨色）。
    """
    clip = fitz.Rect(rect) & fitz.Rect(page.rect)
    if clip.is_empty or clip.width < 3 or clip.height < 3:
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
    try:
        import numpy as np

        pix = page.get_pixmap(clip=clip, dpi=150, colorspace=fitz.csRGB, alpha=False)
        if pix.width < 3 or pix.height < 3:
            return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
        pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        pixels = pixels[:, : pix.width * 3].reshape(-1, 3)
        colors, counts = np.unique(pixels, axis=0, return_counts=True)
        background = colors[int(counts.argmax())].astype("float32")
        diff = np.abs(pixels.astype("float32") - background).sum(axis=1)
        ink = pixels[diff > 200]
        if len(ink) < 12:
            ink = pixels[diff > 100]
        if len(ink) >= 6:
            # 抗锯齿像素会向底色过渡，中位数会把黑字稀释成中灰（实测黑字被画成 #797979）。
            # 按亮度只保留离底色最远的那 1/4 像素，才是真正的墨色。
            lum = ink.astype("float32") @ np.array([0.299, 0.587, 0.114], "float32")
            if background.mean() > 128:
                keep = ink[lum <= np.percentile(lum, 25)]
            else:
                keep = ink[lum >= np.percentile(lum, 75)]
            foreground = np.median(keep, axis=0)
        else:
            foreground = np.array([0, 0, 0] if background.mean() > 128 else [255, 255, 255], "float32")
        if float(np.abs(foreground - background).sum()) < 90:
            # 墨色和底色太接近（纯色块、图标）：按亮度取反，保证看得清
            foreground = np.array([0, 0, 0] if background.mean() > 128 else [255, 255, 255], "float32")
        return (
            tuple(float(value) / 255.0 for value in background),
            tuple(float(value) / 255.0 for value in foreground),
        )
    except Exception:
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)


def _block_text_rect(block: OcrBlock) -> fitz.Rect:
    """块内文字行本身的并集矩形：只含字形，不会带到气泡外的画面。"""
    rect = _rect(block.lines[0])
    for line in block.lines[1:]:
        rect |= _rect(line)
    return rect


def _dominant_color(pixels) -> Optional[object]:
    """出现次数最多的颜色（量化到 32 级，扫描件的噪点和抗锯齿过渡色会被合并）。"""
    import numpy as np

    if len(pixels) == 0:
        return None
    quantized = (pixels // 32) * 32 + 16
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    if not len(colors):
        return None
    center = colors[int(counts.argmax())].astype("float32")
    near = pixels[np.abs(pixels.astype("float32") - center).sum(axis=1) < 60]
    return np.median(near if len(near) else pixels, axis=0)


def _relative_luminance(color) -> float:
    channels = []
    for value in color[:3]:
        value = float(value)
        # 采样阶段颜色是 0~255，回填阶段是 0~1；不统一单位的话两者算出来的
        # 亮度都接近 0，对比度恒为 1.0，字色校正会永远误判
        if value > 1.0:
            value /= 255.0
        channels.append(value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(a, b) -> float:
    """WCAG 对比度（1 ~ 21）。黑字压在深色木牌上时，通道差看起来不小，实际根本看不清。"""
    la, lb = _relative_luminance(a), _relative_luminance(b)
    high, low = max(la, lb), min(la, lb)
    return (high + 0.05) / (low + 0.05)


def _vividness(color) -> float:
    """越鲜艳、越亮的颜色越像美术字的填色，而不是描边或背景。"""
    red, green, blue = (float(value) for value in color[:3])
    high, low = max(red, green, blue), min(red, green, blue)
    saturation = 0.0 if high <= 0 else (high - low) / high
    return saturation * (0.35 + 0.65 * high / 255.0)


def _palette(pixels, limit: int = 4) -> list[tuple[object, float]]:
    """把块内像素按主色拆成几组，返回（颜色, 占比）。

    扫描件噪点会把单一颜色打散成很多相近色，所以每组取完主色后把附近像素一起
    扣掉，剩下的再取下一组，避免同一颜色反复占满前几名。
    """
    import numpy as np

    entries: list[tuple[object, float]] = []
    rest = pixels
    for _ in range(limit):
        if len(rest) < 40:
            break
        color = _dominant_color(rest)
        if color is None:
            break
        color = np.asarray(color, "float32")
        distance = np.abs(rest.astype("float32") - color).sum(axis=1)
        entries.append((color, float((distance < 90).mean())))
        rest = rest[distance >= 90]
    return entries


def _sample_manga_colors(
    page, block: OcrBlock
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """漫画页颜色采样：底色跟随原图，字色取块内最醒目的颜色。

    封面这种美术字没有统一的「文字框」：大标题是黄字紫描边、徽标是深蓝底黄字、
    底部标题是橙字深棕描边。旧实现统一铺白写黑，整张封面会被白贴纸盖住。现在的
    判定顺序：
    1. 行间空隙（气泡白底、纯色底板的文字）；
    2. 文字框外一圈，取和块内某个主色最接近的那个颜色（紫描边、木牌底色）；
    3. 都对不上时取块内最深的颜色（徽标、美术字的粗描边）；
    4. 字色取块内剩余颜色里最鲜艳的一个，最后按 WCAG 对比度兜底，保证看得清。
    """
    import numpy as np

    text_rect = _block_text_rect(block) & fitz.Rect(page.rect)
    if text_rect.is_empty or text_rect.width < 3 or text_rect.height < 3:
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
    pad = max(8.0, min(18.0, min(text_rect.width, text_rect.height) * 0.35))
    outer = (text_rect + (-pad, -pad, pad, pad)) & fitz.Rect(page.rect)
    dpi = 120
    try:
        pix = page.get_pixmap(clip=outer, dpi=dpi, colorspace=fitz.csRGB, alpha=False)
        if pix.width < 6 or pix.height < 6:
            return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
        data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
        data = data[:, : pix.width * 3].reshape(pix.height, pix.width, 3)
        scale = dpi / 72.0
        left = max(0, int(round((text_rect.x0 - outer.x0) * scale)))
        top = max(0, int(round((text_rect.y0 - outer.y0) * scale)))
        right = min(pix.width, int(round((text_rect.x1 - outer.x0) * scale)))
        bottom = min(pix.height, int(round((text_rect.y1 - outer.y0) * scale)))
        if right - left < 2 or bottom - top < 2:
            return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
        inside = data[top:bottom, left:right].reshape(-1, 3)
        # 文字框外 0.8 ~ 3pt 的细圈：再宽就会采到离文字很远的画面
        rim = max(1, int(round(0.8 * scale)))
        ring_left = max(0, int(round((text_rect.x0 - 3.0 - outer.x0) * scale)))
        ring_top = max(0, int(round((text_rect.y0 - 3.0 - outer.y0) * scale)))
        ring_right = min(pix.width, int(round((text_rect.x1 + 3.0 - outer.x0) * scale)))
        ring_bottom = min(pix.height, int(round((text_rect.y1 + 3.0 - outer.y0) * scale)))
        ring_mask = np.zeros((pix.height, pix.width), dtype=bool)
        ring_mask[ring_top:ring_bottom, ring_left:ring_right] = True
        ring_mask[max(0, top - rim) : bottom + rim, max(0, left - rim) : right + rim] = False
        ring = data[ring_mask].reshape(-1, 3)
        palette = _palette(inside)

        # 行与行之间的空隙最能代表「底色」：气泡白底、徽标的深蓝底板都只出现在行间
        gap_pixels: list = []
        ordered = sorted(block.lines, key=lambda line: line.rect[1])
        for upper, lower in zip(ordered, ordered[1:]):
            gap_top = int(round((upper.rect[3] - outer.y0) * scale))
            gap_bottom = int(round((lower.rect[1] - outer.y0) * scale))
            if gap_bottom - gap_top < 2:
                continue
            gap_left = int(round((max(block.rect[0], min(upper.rect[0], lower.rect[0])) - outer.x0) * scale))
            gap_right = int(round((min(block.rect[2], max(upper.rect[2], lower.rect[2])) - outer.x0) * scale))
            gap_left, gap_right = max(left, gap_left), min(right, gap_right)
            gap_top, gap_bottom = max(top, gap_top), min(bottom, gap_bottom)
            if gap_right - gap_left >= 2 and gap_bottom - gap_top >= 2:
                gap_pixels.append(data[gap_top:gap_bottom, gap_left:gap_right].reshape(-1, 3))
        gap_color = _dominant_color(np.concatenate(gap_pixels)) if gap_pixels else None
        ring_color = _dominant_color(ring) if len(ring) else None

        source = "gap"
        if gap_color is not None:
            background = np.asarray(gap_color, "float32")
        elif ring_color is not None and palette:
            distances = [float(np.abs(np.asarray(color) - np.asarray(ring_color)).sum()) for color, _ in palette]
            best = int(np.argmin(distances))
            if distances[best] < 110:
                # 外圈颜色就在块内主色里：说明文字自身有描边/底板，用那个颜色
                background = palette[best][0]
                source = "ring"
            else:
                background = min(
                    [color for color, share in palette if share >= 0.05] or [color for color, _ in palette],
                    key=_relative_luminance,
                )
                source = "darkest"
        elif palette:
            background = min([color for color, _ in palette], key=_relative_luminance)
            source = "darkest"
        else:
            background = np.array([255, 255, 255], "float32")
            source = "white"

        # 徽标这类「深色圆牌 + 浅色美术字」：文字框外一圈采到的往往是徽标外沿的亮色
        # 描边，铺出来是亮底深字，和原文的深底亮字正好反过来（联合浮游生物影业）。
        # 块内占比最大的主色是徽标内部，明显更深时用它当底色。
        if source == "ring" and palette:
            dominant, dominant_share = palette[0]
            if (
                dominant_share >= 0.30
                and _relative_luminance(dominant) < _relative_luminance(background) - 0.15
            ):
                background = dominant
                source += "+dominant"

        # 木牌标题这类「黑字 + 浅色底板」：文字框外圈贴着牌子的黑色描边，会被误判成
        # 黑底。若块内占比最大的颜色是浅色且不鲜艳（木板、纸张），它才是真正的底板。
        if source == "darkest" and palette and _relative_luminance(background) < 0.1:
            dominant, dominant_share = palette[0]
            if (
                dominant_share >= 0.25
                and _relative_luminance(dominant) > 0.2
                and _vividness(dominant) < 0.35
            ):
                background = dominant
                source += "+dominant"

        # 字色：块内除底色外最鲜艳的颜色（黄字橙字优先于灰白描边）
        others = [(color, share) for color, share in palette if float(np.abs(color - background).sum()) > 80]
        if others:
            foreground = max(
                others, key=lambda item: _vividness(item[0]) * (0.4 + 0.6 * min(1.0, item[1] * 4))
            )[0]
        else:
            foreground = np.array([0, 0, 0] if _relative_luminance(background) > 0.4 else [255, 255, 255], "float32")

        if _contrast_ratio(foreground, background) < 2.2:
            if _relative_luminance(background) > 0.55:
                # 底色本来就从浅色画面里采到的（拟声词、浅色面板），换字色就够了；
                # 换底色会把整块涂黑，像在画面上贴了张黑纸
                foreground = _readable_foreground(foreground, background)
                source += "+light"
            else:
                # 深棕描边 + 橙字这类组合通道差很大、实际仍然糊成一团：换一个对比最强的底色
                pool = [color for color, _ in palette if float(np.abs(color - foreground).sum()) > 80]
                if pool:
                    background = max(pool, key=lambda color: _contrast_ratio(color, foreground))
                else:
                    background = np.array([0, 0, 0] if _relative_luminance(foreground) > 0.5 else [255, 255, 255], "float32")
                source += "+contrast"

        # 白纸上的文字框会采到抗锯齿后的浅灰，铺出来是一道道灰条；接近白且近乎无彩
        # 的底色直接归到纯白，和纸张融为一体
        if _relative_luminance(background) > 0.80 and _vividness(background) < 0.06:
            background = np.array([255.0, 255.0, 255.0], "float32")
            source += "+white"
        logger.debug(
            "颜色采样：%s → 底色 %s / 字色 %s（%s）",
            _clip(block.text, 30),
            tuple(int(v) for v in background),
            tuple(int(v) for v in foreground),
            source,
        )
        return (
            tuple(float(value) / 255.0 for value in background),
            tuple(float(value) / 255.0 for value in foreground),
        )
    except Exception:
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)


def _polygon_rect(polygon: list[tuple[float, float]]) -> fitz.Rect:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


def _oriented_cover(points, rect=None, along: float = 2.5, normal: float = 3.0):
    """把检测出的文字四边形沿长边和法向各放一点，得到贴着斜排文字的底框。

    返回（四边形顶点, 长边长, 厚度）；轴对齐的矩形框会随倾角迅速变高，
    斜排拟声词 SPLASH 的框就是这样盖掉了旁边半个人物。
    """
    if not points or len(points) != 4:
        return [], 0.0, 0.0
    edges = []
    for index in range(4):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % 4]
        edges.append((math.hypot(x1 - x0, y1 - y0), x1 - x0, y1 - y0))
    length, dx, dy = max(edges)
    if length < 6.0:
        return [], 0.0, 0.0
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    area = 0.0
    for index in range(4):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % 4]
        area += x0 * y1 - x1 * y0
    thickness = abs(area) / 2.0 / length
    cx = sum(point[0] for point in points) / 4.0
    cy = sum(point[1] for point in points) / 4.0
    half_l = length / 2.0
    if rect is not None:
        # 检测四边形常只框住字形主体，首尾字母会露在框外：按整行外接矩形在
        # 长边方向上的投影把框补足，厚度仍按贴合字形的四边形走。
        half_l = max(
            half_l,
            max(
                abs((x - cx) * ux + (y - cy) * uy)
                for x in (rect[0], rect[2])
                for y in (rect[1], rect[3])
            ),
        )
    half_l += along
    half_t = thickness / 2.0 + normal
    quad = [
        (cx - ux * half_l - nx * half_t, cy - uy * half_l - ny * half_t),
        (cx + ux * half_l - nx * half_t, cy + uy * half_l - ny * half_t),
        (cx + ux * half_l + nx * half_t, cy + uy * half_l + ny * half_t),
        (cx - ux * half_l + nx * half_t, cy - uy * half_l + ny * half_t),
    ]
    return quad, half_l * 2.0, thickness + normal * 2.0


def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Andrew 单调链求凸包：把多行文字的角点包成一个贴合的外轮廓。"""
    unique = sorted({(round(x, 2), round(y, 2)) for x, y in points})
    if len(unique) <= 2:
        return unique

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _polygon_area(points) -> float:
    area = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        area += x0 * y1 - x1 * y0
    return abs(area) / 2.0


def _block_cover_shape(
    block: OcrBlock, cover: fitz.Rect, bubble=None, grow: float = 2.4
) -> list[tuple[float, float]]:
    """多行文字的外轮廓：各行框/倾斜四边形取凸包，铺底只盖文字本身，不整块涂白。

    气泡里就是白纸，按整块铺更干净；这里主要给气泡外的拟声词、美术字用，
    行与行错开时能少涂掉一大片画面。凸包接近外接矩形时没有收益，返回空列表。
    """
    points: list[tuple[float, float]] = []
    for line in block.lines:
        if len(line.polygon) == 4:
            points.extend((float(x), float(y)) for x, y in line.polygon)
        else:
            x0, y0, x1, y1 = line.rect
            points.extend(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    if len(points) < 6:
        return []
    hull = _convex_hull(points)
    if len(hull) < 3 or _polygon_area(hull) >= cover.get_area() * 0.92:
        return []
    cx = sum(x for x, _ in hull) / len(hull)
    cy = sum(y for _, y in hull) / len(hull)
    expanded: list[tuple[float, float]] = []
    for x, y in hull:
        dx, dy = x - cx, y - cy
        length = math.hypot(dx, dy) or 1.0
        px = x + dx / length * grow
        py = y + dy / length * grow
        if bubble is not None:
            px = min(max(px, bubble.x0 + 1.5), bubble.x1 - 1.5)
            py = min(max(py, bubble.y0 + 1.5), bubble.y1 - 1.5)
        expanded.append((px, py))
    return expanded


def _raster_cover_shapes(
    page,
    block: OcrBlock,
    cover: fitz.Rect,
    keep_rects: tuple[fitz.Rect, ...] = (),
    grow: float = 3.0,
) -> list[list[tuple[float, float]]]:
    """按渲染像素描出文字笔画轮廓，返回页面坐标下的不规则多边形。

    只靠行框凸包时，拱形 Logo 会被包成一个大的凸多边形，标题带也会把旁边的
    装饰一起涂掉。这里把 cover 附近渲染成位图，逐行框识别「带色或够深」的
    笔画像素（纸张是低饱和的浅色），再做闭运算、膨胀、轮廓简化。像素与页面
    共用同一套裁剪变换，铺底位置不会偏；期号、价格这类不翻译的内容按原样
    保留，不会进入遮罩。
    """
    if page.rotation:
        # 旋转页的 clip 与页面坐标不是同一套变换，宁可不做也不能把遮罩画偏
        return []
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    page_rect = fitz.Rect(page.rect)
    search = (cover + (-8.0, -8.0, 8.0, 8.0)) & page_rect
    if search.is_empty or search.width < 6.0 or search.height < 6.0:
        return []
    dpi = 216
    try:
        pix = page.get_pixmap(clip=search, dpi=dpi, colorspace=fitz.csRGB, alpha=False)
        if pix.width < 16 or pix.height < 16:
            return []
    except Exception:
        return []
    data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    data = data[:, : pix.width * 3].reshape(pix.height, pix.width, 3)
    sx = pix.width / search.width
    sy = pix.height / search.height

    ink = np.zeros((pix.height, pix.width), dtype=np.uint8)
    zone_area = 0.0

    def px(value: float, origin: float, scale: float, limit: int) -> int:
        return min(limit, max(0, int(round((value - origin) * scale))))

    for line in block.lines:
        tight = _rect(line) & search
        if tight.is_empty or tight.width < 2 or tight.height < 2:
            continue
        zone = tight
        zone_area += tight.get_area()
        x0 = px(zone.x0, search.x0, sx, pix.width)
        x1 = px(zone.x1, search.x0, sx, pix.width)
        y0 = px(zone.y0, search.y0, sy, pix.height)
        y1 = px(zone.y1, search.y0, sy, pix.height)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        patch = data[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        # 纸张是低饱和的浅色，笔画要么带色（彩底横幅、紫色描边），要么足够深
        # （黑字）。这里不用「与底色做差」：空心美术字的外描边面积可能比纸面
        # 还大，主色会被误当成字，整行都会被涂成实心块。
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        ink[y0:y1, x0:x1] |= (
            (hsv[:, :, 1] > 48) | (hsv[:, :, 2] < 175)
        ).astype(np.uint8)
    if int(ink.sum()) < 40:
        return []
    # 先把笔画内部的小缝补上，再整体外扩：原字的描边和抗锯齿边不会露在白底外
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    kernel_size = max(3, int(round(grow * sx)) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    ink = cv2.dilate(ink, kernel, iterations=1)
    # 期号、价格这类按原样保留的内容不涂：膨胀可能把遮罩晕进它们的行框，
    # 铺完再补画会留下重影，直接从这里抠掉
    for rect in keep_rects:
        keep = rect & search
        if keep.is_empty:
            continue
        ink[
            px(keep.y0, search.y0, sy, pix.height) : px(keep.y1, search.y0, sy, pix.height),
            px(keep.x0, search.x0, sx, pix.width) : px(keep.x1, search.x0, sx, pix.width),
        ] = 0
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[tuple[float, float]]] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:48]:
        if cv2.contourArea(contour) < 12.0:
            continue
        epsilon = max(0.9, 0.0035 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        polygons.append(
            [
                (
                    search.x0 + float(point[0][0]) / sx,
                    search.y0 + float(point[0][1]) / sy,
                )
                for point in approx
            ]
        )
    if not polygons:
        return []
    # 笔画覆盖率异常（采错底色、整块被当成字）时交给凸包兜底，别把画面涂穿
    painted = sum(_polygon_area(polygon) for polygon in polygons)
    if zone_area <= 0 or painted < zone_area * 0.10 or painted > zone_area * 2.0:
        return []
    return polygons


def _match_bubble(bubbles, rect: fitz.Rect) -> Optional[fitz.Rect]:
    """找包住文本块中心的最小气泡框。"""
    if not bubbles:
        return None
    cx = (rect.x0 + rect.x1) / 2.0
    cy = (rect.y0 + rect.y1) / 2.0
    best: Optional[fitz.Rect] = None
    best_area = 0.0
    for x0, y0, x1, y1 in bubbles:
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if best is None or area < best_area:
            best = fitz.Rect(x0, y0, x1, y1)
            best_area = area
    return best


def _cover_in_bubble(cover: fitz.Rect, rect: fitz.Rect, bubble) -> fitz.Rect:
    """把底色框收进气泡内圈，尽量不压到描边；检框异常时优先保证盖住原文。"""
    if bubble is None:
        return cover
    inset = 1.5
    inner = fitz.Rect(
        bubble.x0 + inset, bubble.y0 + inset, bubble.x1 - inset, bubble.y1 - inset
    )
    if inner.is_empty:
        return cover
    clipped = cover & inner
    if clipped.is_empty:
        return cover
    if clipped.contains(rect):
        return clipped
    # 视觉模型/OCR 合并块可能比气泡大很多：只要气泡完整落在文字块里，
    # 就以气泡为准，不能反过来把整块画面涂白
    if rect.contains(inner):
        return clipped
    # 行框偶尔比气泡高出一截（把上一格的花字/音效也框进来），这时以气泡为准：
    # 只要切完仍盖住大部分文字，就用切完的框，译文才不会跑到气泡外面
    overlap = (clipped & rect).get_area()
    if rect.get_area() > 0 and overlap >= rect.get_area() * 0.7:
        return clipped
    return cover


def _median_line_height(blocks: list[OcrBlock]) -> float:
    heights = sorted(
        max(1.0, float(line.rect[3] - line.rect[1]))
        for block in blocks
        for line in block.lines
    )
    if not heights:
        return 12.0
    return heights[len(heights) // 2]


def _is_display_block(block: OcrBlock, median_height: float, page_height: float) -> bool:
    """标题、Logo、木牌这类美术字：行高明显大于正文，而且通常在页面上部。

    只按字号判断会把中下部的拟声词（SPLASH、WRING）也算进去，铺底会突然
    扩成一大块；标题带则几乎都在页面顶部。
    """
    if not block.lines:
        return False
    if block.rect[1] > page_height * 0.28:
        return False
    tallest = max(float(line.rect[3] - line.rect[1]) for line in block.lines)
    return tallest >= max(24.0, median_height * 1.5)


def _readable_foreground(foreground, background, threshold: float = 3.0):
    """保证字色和铺底色的对比度；标题带换底色后原来的字色可能看不清。"""
    if _contrast_ratio(foreground, background) >= threshold:
        return foreground
    # 采样阶段的底色是 0~255，回填阶段是 0~1：黑白兜底色必须跟它同单位
    scale = 255.0 if max(float(value) for value in background[:3]) > 1.5 else 1.0
    white = (scale, scale, scale)
    black = (0.0, 0.0, 0.0)
    if _contrast_ratio(white, background) >= _contrast_ratio(black, background):
        return white
    return black


def _avoid_side_obstacles(target: fitz.Rect, obstacles) -> fitz.Rect:
    """标题带压到别的气泡时，把排字范围收到障碍物另一侧，避免文字互相覆盖。"""
    for rect in sorted(obstacles, key=lambda item: item.x0):
        inter = target & rect
        if inter.is_empty or inter.width < 1 or inter.height < 1:
            continue
        if inter.width < target.width * 0.12 and inter.height < rect.height * 0.6:
            continue
        # 只在标题带底边压到一点气泡顶时，排字范围不用整块缩掉
        if inter.height < target.height * 0.2:
            continue
        if rect.x0 >= target.x0 + target.width * 0.5:
            new_x1 = rect.x0 - 2.0
            if new_x1 - target.x0 >= max(30.0, target.height * 0.9):
                target = fitz.Rect(target.x0, target.y0, new_x1, target.y1)
        elif rect.x1 <= target.x0 + target.width * 0.5:
            new_x0 = rect.x1 + 2.0
            if target.x1 - new_x0 >= max(30.0, target.height * 0.9):
                target = fitz.Rect(new_x0, target.y0, target.x1, target.y1)
    return target


def _save_mask_debug(page, plans: list[Optional[dict]], path: Path) -> None:
    """把铺好的底色用红色标出来保存（此时还没写译文），检查遮罩形状和位置。"""
    try:
        import io

        from PIL import Image, ImageDraw
    except Exception:
        return
    try:
        pix = page.get_pixmap(dpi=110, colorspace=fitz.csRGB, alpha=False)
        image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGBA")
    except Exception:
        logger.debug("涂抹遮罩调试图渲染失败：%s", path, exc_info=True)
        return
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    scale = image.width / page.rect.width
    for plan in plans:
        if plan is None:
            continue
        if plan["shapes"]:
            for polygon in plan["shapes"]:
                draw.polygon(
                    [(x * scale, y * scale) for x, y in polygon],
                    fill=(235, 45, 45, 150),
                )
        else:
            cover = plan["cover"]
            draw.rectangle(
                [
                    cover.x0 * scale,
                    cover.y0 * scale,
                    cover.x1 * scale,
                    cover.y1 * scale,
                ],
                fill=(235, 45, 45, 150),
            )
    image = Image.alpha_composite(image, overlay)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(path)
    except Exception:
        logger.debug("涂抹遮罩调试图保存失败：%s", path, exc_info=True)


def _draw_blocks(
    page,
    blocks: list[OcrBlock],
    manga: bool,
    whiteout: bool,
    palettes: Optional[list[tuple[tuple[float, float, float], tuple[float, float, float]]]] = None,
    bubbles=None,
    keeps: Optional[list[OcrBlock]] = None,
    protect_rects: tuple[fitz.Rect, ...] = (),
    mask_debug_path: Optional[Path] = None,
) -> int:
    page_rect = fitz.Rect(page.rect)
    block_fonts = [] if manga else _assign_fonts(blocks)
    # 采样必须在铺底色之前完成，否则采到的是自己画的白块；文字层页面由 _redact 提前采好。
    # 漫画页也逐块采样：气泡取白底黑字，彩色标题取画面底色与字色，译文才不会一片白贴纸。
    if palettes is None:
        if manga:
            palettes = [_sample_manga_colors(page, block) for block in blocks]
        else:
            palettes = [_sample_colors(page, block.rect) for block in blocks]
    # 期号/价格这类不翻译的短块不参与排版，但标题铺底可能盖住它们，需要留在
    # 手边按原位置补画，所以单独采样它们的底色和字色。
    keep_palettes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    if keeps:
        if manga:
            keep_palettes = [_sample_manga_colors(page, block) for block in keeps]
        else:
            keep_palettes = [_sample_colors(page, block.rect) for block in keeps]
    # 这些行框不参与涂抹：数字本身没有译文，涂掉再补画容易出现重影；
    # 拟声词、画面噪声同理，保留原图像素最干净
    keep_rects: list[fitz.Rect] = list(protect_rects)
    for block in list(blocks) + list(keeps or []):
        if block.translation or not block.lines or not _KEEP_LINE.match(block.text.strip()):
            continue
        keep_rects.extend(_rect(line) for line in block.lines)

    median_height = _median_line_height(blocks) if manga else 0.0
    plans: list[Optional[dict]] = []
    for index, block in enumerate(blocks):
        if not block.translation:
            plans.append(None)
            continue
        rect = fitz.Rect(block.rect)
        bubble = _match_bubble(bubbles, rect) if manga else None
        cover = (rect + (-2.5, -2.0, 2.5, 2.0)) & page_rect
        cover = _cover_in_bubble(cover, rect, bubble)
        background, foreground = palettes[index]
        if bubble is not None:
            # 气泡内部就是白纸：采样容易碰到描边/黑色文字，算出深底浅字，
            # 铺出来会把一整只气泡涂黑（第 13 页的署名框就是这样）
            background = (1.0, 1.0, 1.0)
            foreground = _readable_foreground(foreground, background)
        # 斜排的单行（拟声词、斜标题）：用检测四边形做贴合字形的底框，
        # 译文也按同一角度旋转，避免轴对齐框连旁边的人物一起涂白
        angle = 0.0
        quad: list[tuple[float, float]] = []
        oriented_size: Optional[tuple[float, float]] = None
        if (
            manga
            and bubble is None
            and len(block.lines) == 1
            and not block.lines[0].vertical
            and abs(block.lines[0].angle) >= 5.0
            and len(block.lines[0].polygon) == 4
        ):
            quad, quad_length, quad_thickness = _oriented_cover(
                block.lines[0].polygon, block.lines[0].rect
            )
            if quad:
                angle = block.lines[0].angle
                oriented_size = (quad_length, quad_thickness)
        # 气泡里的台词不算标题：气泡第一行常常比正文大，按行高会被误判成 display，
        # 扩框随即跑出气泡、盖到页面标题上（第 20 页的「夏日特饮」副标题就是如此）。
        # 斜排文字也不扩：贴合字形的旋转框已经够用，再扩成整条横带又会盖住画面。
        display = (
            manga and bubble is None and not quad
            and _is_display_block(block, median_height, page_rect.height)
        )
        # 气泡外的块按采样到的底色/字色回填，最后统一做一次对比度兜底，
        # 深蓝徽标配黄字这类原图配色才不会变成蓝底浅蓝字
        if manga and bubble is None:
            foreground = _readable_foreground(foreground, background)
        # 封面标题、气泡外的美术字/拟声词：按实际字形铺底，比整块矩形少涂
        # 很多画面（封面的大白块就是这样压住王冠和水母的）。先在渲染像素上
        # 描出笔画轮廓，做不到时退回各行轮廓的凸包；美术字的描边和花体尾巴
        # 靠外扩一点包住，不会露在白底外面。
        shapes: list[list[tuple[float, float]]] = [quad] if quad else []
        if not quad and manga and bubble is None and whiteout:
            shapes = _raster_cover_shapes(page, block, cover, keep_rects=tuple(keep_rects))
            if not shapes and len(block.lines) >= 2:
                hull = _block_cover_shape(block, cover, grow=4.0 if display else 2.4)
                if hull:
                    shapes = [hull]
        target = cover
        if quad and oriented_size is not None:
            # 斜排块按旋转后的长边/厚度排版，译文才会沿着原来那条斜线走
            cx = sum(point[0] for point in quad) / 4.0
            cy = sum(point[1] for point in quad) / 4.0
            half_w = oriented_size[0] / 2.0
            half_h = oriented_size[1] / 2.0
            target = fitz.Rect(cx - half_w, cy - half_h, cx + half_w, cy + half_h) & page_rect
        elif manga and block.polygon and len(block.polygon) >= 3:
            # 气泡是不规则形状：排字范围不能超出气泡外接框，否则文字会压到气泡描边上
            target = target & _polygon_rect(block.polygon)
        if shapes and not quad:
            # 异形底框只盖文字外轮廓，排字范围收进它的外接矩形再留一点边距，
            # 横排译文才不会从斜带的尖角处伸出去压到画面。标题块的轮廓本来就
            # 贴着文字，边距留小一点，译文才能把标题区域填满。
            bounds = _polygon_rect(shapes[0])
            for polygon in shapes[1:]:
                bounds |= _polygon_rect(polygon)
            box = target & bounds
            if box.is_empty:
                box = target
            pad_x = box.width * (0.04 if display else 0.12)
            pad_y = box.height * (0.02 if display else 0.06)
            target = fitz.Rect(
                box.x0 + pad_x, box.y0 + pad_y, box.x1 - pad_x, box.y1 - pad_y
            )
        plans.append(
            {
                "block": block,
                "cover": cover,
                "target": target,
                "background": background,
                "foreground": foreground,
                "display": display,
                "bubble": bubble,
                "angle": angle,
                "quad": quad,
                "shapes": shapes,
            }
        )

    # 并排/上下的两块标题带互相压到时，按各自文字框的中点分界，避免一块盖住另一块
    if manga:
        for left in range(len(plans)):
            if plans[left] is None or not plans[left]["display"]:
                continue
            for right in range(left + 1, len(plans)):
                if plans[right] is None or not plans[right]["display"]:
                    continue
                a, b = plans[left], plans[right]
                if (a["cover"] & b["cover"]).is_empty:
                    continue
                ra, rb = a["block"].rect, b["block"].rect
                if ra[2] <= rb[0]:
                    mid = (ra[2] + rb[0]) / 2.0
                    a["cover"].x1 = min(a["cover"].x1, mid)
                    b["cover"].x0 = max(b["cover"].x0, mid)
                elif rb[2] <= ra[0]:
                    mid = (rb[2] + ra[0]) / 2.0
                    b["cover"].x1 = min(b["cover"].x1, mid)
                    a["cover"].x0 = max(a["cover"].x0, mid)
                elif ra[3] <= rb[1]:
                    mid = (ra[3] + rb[1]) / 2.0
                    a["cover"].y1 = min(a["cover"].y1, mid)
                    b["cover"].y0 = max(b["cover"].y0, mid)
                elif rb[3] <= ra[1]:
                    mid = (rb[3] + ra[1]) / 2.0
                    b["cover"].y1 = min(b["cover"].y1, mid)
                    a["cover"].y0 = max(a["cover"].y0, mid)
                for plan in (a, b):
                    if plan["target"] == plan["cover"]:
                        continue
                    plan["target"] = fitz.Rect(plan["target"]) & plan["cover"]

    # 标题带压到旁边的气泡/署名时，把排字范围收到另一侧；铺底仍按整块走
    if manga:
        for index, plan in enumerate(plans):
            if plan is None or not plan["display"]:
                continue
            obstacles = []
            for other_index, other in enumerate(plans):
                if other_index == index or other is None:
                    continue
                other_bubble = _match_bubble(bubbles, fitz.Rect(other["block"].rect))
                obstacles.append(other_bubble or other["cover"])
            plan["target"] = _avoid_side_obstacles(plan["target"], obstacles)

    # 标题铺底会向下扩到相邻气泡/署名上，排字范围不能跟着整块走：垂直居中后会
    # 落进下方气泡（第 31 页「全面覆盖」压住「我要给派大星打电话」）。排字仍以
    # 原文标题的行为准，只上下留一点余量。
    if manga:
        for plan in plans:
            if plan is None or not plan["display"]:
                continue
            rect = fitz.Rect(plan["block"].rect)
            target = plan["target"]
            plan["target"] = fitz.Rect(
                target.x0,
                max(target.y0, rect.y0 - rect.height * 0.1),
                target.x1,
                min(target.y1, rect.y1 + rect.height * 0.1),
            )

    # 封面标题的铺底会盖到期号、价格（不翻译的纯数字），铺完会按原位置补画；
    # 标题排字范围要避开它们。数字在标题右侧就把排字范围向右收（保留原本的
    # 两行高度），数字在标题下方才把下边界收到数字上方。只避让真正落在铺底
    # 范围内的数字：新版异形遮罩已经抠掉数字，不能因为行框擦边就把标题挤偏。
    if manga and keep_rects:
        for plan in plans:
            if plan is None or not plan["display"]:
                continue
            target = plan["target"]
            if plan["shapes"]:
                paint_bounds = _polygon_rect(plan["shapes"][0])
                for polygon in plan["shapes"][1:]:
                    paint_bounds |= _polygon_rect(polygon)
            else:
                paint_bounds = plan["cover"]
            inside = [
                area
                for area in keep_rects
                if not (area & plan["cover"]).is_empty
                and area.get_area() > 0
                and (area & paint_bounds).get_area() >= area.get_area() * 0.5
                and area.y0 > target.y0 + target.height * 0.45
            ]
            if not inside:
                continue
            nearest = min(inside, key=lambda area: area.y0)
            if nearest.x0 > target.x0 + target.width * 0.55:
                new_x1 = max(target.x0 + 24.0, min(target.x1, nearest.x0 - 2.0))
                plan["target"] = fitz.Rect(target.x0, target.y0, new_x1, target.y1)
            elif nearest.x1 < target.x0 + target.width * 0.45:
                new_x0 = min(target.x1 - 24.0, max(target.x0, nearest.x1 + 2.0))
                plan["target"] = fitz.Rect(new_x0, target.y0, target.x1, target.y1)
            else:
                new_y1 = min(target.y1, max(target.y0 + 18.0, nearest.y0 - 2.0))
                plan["target"] = fitz.Rect(target.x0, target.y0, target.x1, new_y1)

    # 第一遍铺底色：大的先铺，小气泡后铺，气泡描边不会被标题带整块吞掉
    if whiteout:
        # 圆角底色框：比按字形掩码擦除更干净，不会留下半透明的字影
        radius = 0.22 if manga else 0.0
        order = sorted(
            (index for index, plan in enumerate(plans) if plan is not None),
            key=lambda index: -plans[index]["cover"].get_area(),
        )
        for index in order:
            plan = plans[index]
            block = plan["block"]
            background = plan["background"]
            if plan["shapes"]:
                # 斜排文字铺贴合字形的旋转四边形，美术字按逐字笔画铺底：
                # 矩形框会把框外的画面一起涂掉
                for polygon in plan["shapes"]:
                    page.draw_polyline(
                        polygon,
                        color=None,
                        fill=background,
                        width=0,
                        closePath=True,
                        overlay=True,
                    )
            elif manga or _single_column_block(block):
                # 漫画标题/气泡整块铺：逐行铺会留下美术字笔画和描边的缝隙
                page.draw_rect(
                    plan["cover"],
                    color=None,
                    fill=background,
                    width=0,
                    overlay=True,
                    radius=radius,
                )
            else:
                # 跨栏块只能逐行铺：用并集矩形会盖住相邻栏/标签
                for line in block.lines:
                    line_rect = _rect(line)
                    line_cover = (line_rect + (-2.5, -2.0, 2.5, 2.0)) & page_rect
                    line_cover = _cover_in_bubble(line_cover, line_rect, plan["bubble"])
                    page.draw_rect(
                        line_cover,
                        color=None,
                        fill=background,
                        width=0,
                        overlay=True,
                        radius=radius,
                    )

    # 调试图：铺完底色、还没写译文时把遮罩涂红，方便核对形状和位置
    if whiteout and mask_debug_path is not None:
        _save_mask_debug(page, plans, mask_debug_path)

    # 第二遍写译文：所有底色框都铺完再写字，后面的底色框不会盖掉前面的译文
    drawn = 0
    # 每块的原文文字区域：大标题铺底后会扩到相邻气泡上方，译文如果还按整块
    # 居中写就会压住别人的译文（第 3 页标题压署名、第 31 页标题压气泡）。
    # 写每一块时把其余块的文字区域当障碍，放不下就先缩字号。
    text_areas = [
        (fitz.Rect(plan["block"].rect) & page_rect) if plan is not None else None
        for plan in plans
    ]
    for index, plan in enumerate(plans):
        if plan is None:
            continue
        block = plan["block"]
        target = plan["target"]
        obstacles = [
            area
            for other, area in enumerate(text_areas)
            if other != index and area is not None and not area.is_empty
        ]
        text = block.translation
        if manga:
            # 字号用原文自身的「面积 / 字数」估算：封面美术字的检测框常常比字形高，
            # 按行高估会偏大；按行距估（旧实现）又会把 50pt 的标题压到 18pt。
            # 英文平均每个字符约占 0.66 个 em²，反推 em 就接近原文字号。
            glyph_area = max(1.0, target.width * target.height)
            source_chars = max(1, len(re.sub(r"\s+", "", block.text)))
            original = math.sqrt(glyph_area / (0.66 * source_chars))
            # 中文通常比英文短：按面积给足字号让译文把气泡填满，_draw_block_text
            # 会从 hint 往下缩到刚好放得下；斜排块的框是旋转行框的外接矩形，
            # 四角会伸出气泡，这种块不放大，避免文字压到气泡描边外
            area_fit = math.sqrt(glyph_area / max(1, len(block.translation))) * 1.15
            tilted = any(abs(line.angle) > 5.0 for line in block.lines)
            hint = max(6.0, min(96.0, area_fit, original * (1.0 if tilted else 1.25)))
            if (
                plan["display"]
                and "\n" not in text
                and len(block.lines) >= 2
                and len(text) >= 4
            ):
                # 封面标题原文是两行（SpongeBob / COMICS），译文排成两行才能撑满
                # 标题区；优先在固定译名后面断开，避免把人名拆到两行
                half = (len(text) + 1) // 2
                for name in _NAME_PREFIXES:
                    if text.startswith(name) and len(name) < len(text):
                        half = len(name)
                        break
                while half < len(text) and text[half] in _NO_LINE_START:
                    half += 1
                if 0 < half < len(text):
                    text = text[:half] + "\n" + text[half:]
            longest = max(len(part) for part in text.split("\n"))
            if longest <= 8:
                # 短译文优先排成一行（长标题换行会显得更小），宽度不够时让排版循环缩号
                hint = min(hint, max(6.0, target.width / longest * 0.98))
        else:
            # 直接用原文字行高估字号：中文一个字就是一个 em 框，行高≈字号；旧实现用
            # 「块高/行数×0.75」再压到 13pt，28pt 的标题会被缩成 11pt
            hint = max(5.0, min(72.0, block_fonts[index]))
        spacing = None if manga else _line_spacing(block)
        if _draw_block_text(
            page,
            target,
            text,
            hint,
            center=manga,
            single=(spacing is None) and not manga,
            line_height=spacing,
            color=plan["foreground"],
            obstacles=obstacles,
            angle=plan["angle"],
        ):
            drawn += 1

    # 封面标题铺白底时会把期号、价格（不翻译的纯数字）一起盖掉，铺完再按原位置
    # 补画回去；字号取原行高，颜色沿用采样到的字色，保证和白底有对比。
    if manga and whiteout:
        covers = [plan["cover"] for plan in plans if plan is not None and plan["display"]]
        sources = [
            (block, palettes[index] if index < len(palettes) else None)
            for index, block in enumerate(blocks)
        ]
        sources.extend(zip(keeps or [], keep_palettes))
        for block, palette in sources:
            if block.translation or not block.lines or not _KEEP_LINE.match(block.text.strip()):
                continue
            if not any(
                not (_rect(line) & cover).is_empty
                for line in block.lines
                for cover in covers
            ):
                continue
            foreground = palette[1] if palette else (0, 0, 0)
            color = _readable_foreground(foreground, (1.0, 1.0, 1.0))
            for line in block.lines:
                line_rect = _rect(line) & page_rect
                if line_rect.is_empty or not line.text.strip():
                    continue
                _draw_block_text(
                    page,
                    line_rect,
                    line.text,
                    hint=max(4.5, line_rect.height),
                    center=True,
                    single=True,
                    color=color,
                )
    return drawn


def _clip(text: str, limit: int = 160) -> str:
    """把识别文本压成一行，超长时截断，避免日志被大段文字刷屏。"""
    one_line = " ".join(str(text or "").split())
    return one_line if len(one_line) <= limit else one_line[:limit] + "…"


def _page_report(page: PageResult) -> list[str]:
    lines = [f"第 {page.index + 1} 页" + (f"（{page.note}）" if page.note else "")]
    for order, block in enumerate(page.blocks, start=1):
        source = " ".join(block.text.split())
        translation = " ".join(block.translation.split())
        lines.append(f"  [{order}] 原文：{source}")
        lines.append(f"      译文：{translation}")
    if not page.blocks:
        lines.append("  （未识别到可翻译的文字）")
    return lines


# ==================== 对外入口 ====================


@dataclass
class _PageContent:
    """一页的识别结果，供「先全部识别再翻译」复用。"""

    groups: list[list[OcrLine]]
    raw_count: int
    bubbles: list[tuple[float, float, float, float]]
    use_text_layer: bool
    engine: str
    note: str


def _debug_sample_pages(indices: list[int]) -> set[int]:
    """挑 2~5 页生成 OCR 检测效果图：页数少就全出，页数多则等距抽样。"""
    if not indices:
        return set()
    count = min(5, len(indices))
    if count <= 1:
        return {indices[0]}
    step = (len(indices) - 1) / (count - 1)
    return {indices[round(position * step)] for position in range(count)}


def _prepare_page(
    page,
    index: int,
    dpi: int,
    temp_folder: Path,
    engine_holder: list,
    options: OcrOptions,
    workflow,
    manga: bool,
    emit: Callable[[str], None],
    engine_names: list[str],
    debug_path: Optional[Path] = None,
) -> _PageContent:
    """识别一页：文字层直接分组，扫描页渲染后走 OCR。"""
    if (
        options.prefer_text_layer
        and options.engine != "vision_llm"
        and page.rotation == 0
        and engines.page_has_text_layer(page)
    ):
        native = engines.extract_native_lines(page)
        groups = _group_lines(native, page.rect.width, page.rect.height, manga)
        return _PageContent(groups, len(native), [], True, "PDF 文字层", "文字层")

    engine = engine_holder[0]
    if engine is None:
        engine = engines.pick_engine(workflow.ocr_lang, options.engine)
        engine_holder[0] = engine
        if engine.label not in engine_names:
            engine_names.append(engine.label)
        emit(f"OCR 引擎：{engine.label}")
    render_dpi = dpi
    if options.dpi_native:
        native_dpi = _page_native_dpi(page)
        if native_dpi:
            # 原图低于 300 DPI 时按 300 渲染：低清扫描需要适度放大，小字才有足够像素
            render_dpi = max(300, native_dpi)
            if native_dpi >= 300:
                emit(f"第 {index + 1} 页：按原图像素渲染（约 {native_dpi} DPI）")
            else:
                emit(
                    f"第 {index + 1} 页：原图约 {native_dpi} DPI，"
                    f"提高到 {render_dpi} DPI 渲染"
                )
        else:
            emit(f"第 {index + 1} 页：没有整页原图，按 {dpi} DPI 渲染")
    image_path, page_rect, pix_width, pix_height = _render_page(
        page, render_dpi, temp_folder, index
    )
    try:
        engine_params = dict(options.engine_params or {})
        if debug_path is not None:
            engine_params["debug_path"] = str(debug_path)
        if engine.key == "vision_llm":
            # 本地视觉模型一页可能要几十秒到几分钟：先写一行日志，
            # 用户才知道程序是在等模型而不是卡死了
            emit(f"第 {index + 1} 页：正在请求视觉模型（本地模型可能需要 1~3 分钟）…")
        raw_lines, used_lang = engines.recognize_image(
            engine, image_path, workflow.ocr_lang, engine_params
        )
        bubbles_px = engines.take_bubble_boxes(engine, image_path)
    finally:
        try:
            image_path.unlink()
        except OSError:
            pass
    engine_text = f"{engine.label} / {used_lang}"
    note = f"OCR / {engine.label}"
    if not raw_lines:
        emit(f"第 {index + 1} 页：未识别到文字")
        return _PageContent([], 0, [], False, engine_text, note)
    raw_lines = _drop_symbol_lines(raw_lines, manga)
    fixes = _fix_ocr_tokens(raw_lines)
    if fixes:
        emit(
            f"第 {index + 1} 页：按全页重复写法修正 OCR 识别："
            + "、".join(f"{bad}→{good}（{times} 处）" for bad, good, times in fixes)
        )
    text_lines = [_clip(line.text) for line in raw_lines if str(line.text).strip()]
    emit(f"第 {index + 1} 页 OCR 原始文本（{len(text_lines)} 行）：")
    for line_no, text in enumerate(text_lines, start=1):
        emit(f"  [{line_no}] {text}")
    scaled = _scale_lines(raw_lines, pix_width, pix_height, page_rect)
    if engine.key == "vision_llm":
        # 坐标已优先换成 OCR 精确文本块；气泡轮廓来自 Ogkalu 检测，
        # 铺底只盖真实气泡内部，气泡外按原图底色擦除字形
        groups = [[line] for line in scaled if str(line.text).strip()]
        bubbles = _scale_bubbles(bubbles_px, pix_width, pix_height, page_rect)
        return _PageContent(groups, len(scaled), bubbles, False, engine_text, note)
    groups = _group_lines(scaled, page_rect.width, page_rect.height, manga)
    bubbles = _scale_bubbles(bubbles_px, pix_width, pix_height, page_rect)
    if manga:
        # Logo、刊名横幅这类叠放的图形文字拆成独立块，各自采样底色和翻译
        groups = _split_stacked_groups(groups, bubbles)
    return _PageContent(groups, len(scaled), bubbles, False, engine_text, note)


def run_ocr_translation(
    source: RenderSource,
    options: OcrOptions,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
    log: Optional[Callable[[str], None]] = None,
) -> OcrTranslationResult:
    """执行一次完整的「识别 + 翻译 + 重建 PDF」。"""
    timer = Timer()
    completed = False
    workflow = get_workflow(options.workflow)
    manga = options.doc_mode == DOC_MODE_MANGA
    dpi = max(96, min(1200, int(options.dpi or 200)))
    output_pdf = Path(options.output_pdf) if options.output_pdf else None
    if output_pdf is None:
        raise OcrError("没有指定输出 PDF 路径")
    ensure_writable_dir(output_pdf.parent)
    if output_pdf.suffix.lower() != ".pdf":
        output_pdf = output_pdf.with_suffix(".pdf")

    def emit(message: str) -> None:
        if log is not None:
            log(message)
        logger.info("%s", message)

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    translator = Translator(
        provider=options.provider,
        api_key=options.provider_key,
        libre_url=options.libre_url,
        params=options.provider_params,
    )

    temp_folder = Path(tempfile.mkdtemp(prefix="pdftool_ocr_"))
    out_doc = fitz.open()
    page_reports: list[list[str]] = []
    details: list[PageResult] = []
    engine_names: list[str] = []
    block_total = 0
    detected_total = 0
    failed_blocks = 0
    last_translation_error = ""
    ocr_pages = 0
    text_pages = 0
    try:
        with open_source_document(source) as src:
            if options.pages:
                indices = sorted({int(i) for i in options.pages if 0 <= int(i) < src.page_count})
                if not indices:
                    raise OcrError("所选页码范围超出文档页数")
            else:
                indices = list(range(src.page_count))
            debug_dir = output_pdf.parent / "OCR识别测试图"
            debug_pages = _debug_sample_pages(indices)
            # 进度按「每页 1000 份」计：识别 500、逐块翻译 480、收尾 20，
            # 最后再留 100 份给保存，这样单页文档也能看到进度条走动
            page_units = 1000
            total_steps = len(indices) * page_units + 100
            emit(
                f"开始处理：{workflow.label}，共 {len(indices)} 页，"
                f"{'漫画模式' if manga else '文献模式'}，DPI {dpi}"
            )
            # 自动翻译会现场探测服务；提前解析，日志里才能写出实际用的服务
            vision_mode = options.engine == "vision_llm"
            prepare_timer = Timer()
            if vision_mode:
                # 整页视觉方案里翻译是识别的一部分，不需要探测翻译接口
                resolved = "vision_llm"
                emit("翻译服务：由 AI 视觉大模型在识别时一并完成，不再单独调用翻译接口")
            else:
                try:
                    resolved = translator.prepare(workflow.source_lang)
                    logger.info(
                        "翻译服务已就绪：%s，耗时 %s",
                        provider_label(translator.resolved_provider),
                        prepare_timer.text(),
                    )
                except Exception as exc:
                    logger.warning("翻译服务准备失败：%s", exc)
                    for line in plan.log_lines(options, workflow):
                        emit(line)
                    raise
                if options.provider == "auto" and resolved == "ct2":
                    # 自动模式回退到本地模型时，把实际模型路径写进方案，日志才不会显示「未选择」
                    options.provider_params = dict(translator.params)
            for line in plan.log_lines(options, workflow, resolved):
                emit(line)
            engine_holder: list = [None]
            prepared: dict[int, _PageContent] = {}
            vision_failed_pages = 0
            vision_fail_streak = 0

            def prepare_page_safe(page, index: int) -> _PageContent:
                """识别一页；视觉方案单页失败时保留原页继续，不拖垮整本。"""
                nonlocal vision_failed_pages, vision_fail_streak
                debug_path = (
                    debug_dir / f"第{index + 1:03d}页_OCR检测.png"
                    if index in debug_pages
                    else None
                )
                try:
                    content = _prepare_page(
                        page,
                        index,
                        dpi,
                        temp_folder,
                        engine_holder,
                        options,
                        workflow,
                        manga,
                        emit,
                        engine_names,
                        debug_path,
                    )
                except OcrEngineUnavailable as exc:
                    if not vision_mode:
                        raise
                    vision_failed_pages += 1
                    vision_fail_streak += 1
                    emit(
                        f"第 {index + 1} 页：视觉模型处理失败，保留原页继续：{exc}"
                    )
                    if vision_fail_streak >= 3:
                        raise OcrError(
                            f"连续 {vision_fail_streak} 页视觉模型处理失败，已停止：{exc}"
                        ) from exc
                    return _PageContent([], 0, [], False, "AI 视觉整页", "视觉模型失败")
                vision_fail_streak = 0
                return content
            # 「先全部识别」时预识别占每页前 500 份进度，主循环翻译回填占后 500 份
            page_span = 500 if options.recognize_first else 1000
            page_base = len(indices) * (page_units - page_span)
            if options.recognize_first:
                emit("处理方式：先识别全部页面，再逐页翻译")
                for order, index in enumerate(indices, start=1):
                    if cancelled():
                        raise OcrError("操作已取消")
                    if progress:
                        progress(
                            order * page_span,
                            total_steps,
                            f"正在预识别第 {index + 1} 页（{order}/{len(indices)}）…",
                        )
                    prepared[index] = prepare_page_safe(src.load_page(index), index)
                    if progress:
                        progress(
                            order * page_span,
                            total_steps,
                            f"已识别 {order}/{len(indices)} 页，等待翻译…",
                        )
                document_context = "\n".join(
                    line.text.strip()
                    for item in prepared.values()
                    for group in item.groups
                    for line in group
                    if line.text.strip()
                )
            for order, index in enumerate(indices, start=1):
                if cancelled():
                    raise OcrError("操作已取消")
                page_timer = Timer()
                page_result = PageResult(index=index)
                if options.recognize_first:
                    content = prepared[index]
                else:
                    if progress:
                        progress(
                            (order - 1) * page_span,
                            total_steps,
                            f"正在识别第 {index + 1} 页（共 {len(indices)} 页）…",
                        )
                    content = prepare_page_safe(src.load_page(index), index)
                use_text_layer = content.use_text_layer
                groups = content.groups
                raw_count = content.raw_count
                bubbles = content.bubbles
                page_result.ocr_used = not use_text_layer
                page_result.engine = content.engine
                page_result.note = content.note
                if use_text_layer:
                    if "PDF 文字层" not in engine_names:
                        engine_names.append("PDF 文字层")
                    text_pages += 1
                else:
                    ocr_pages += 1

                translate_offset = 0 if options.recognize_first else 500
                if progress:
                    progress(
                        page_base + (order - 1) * page_span + translate_offset,
                        total_steps,
                        f"第 {index + 1} 页：原始 {raw_count} 行，合并为 {len(groups)} 块，正在翻译…",
                    )
                if raw_count:
                    average = raw_count / max(1, len(groups))
                    emit(
                        f"第 {index + 1} 页：原始 {raw_count} 行 → 合并为 {len(groups)} 块"
                        f"（平均 {average:.1f} 行/块）"
                    )
                if options.recognize_first:
                    # 已经全部识别完，用整份文档当上下文，译名和代词更统一
                    context_text = document_context
                else:
                    context_text = "\n".join(
                        line.text.strip()
                        for group in groups
                        for line in group
                        if line.text.strip()
                    )
                translator.set_context(context_text)
                pending: list[tuple[int, OcrBlock]] = []
                kept_blocks: list[OcrBlock] = []
                protect_rects: list[fitz.Rect] = []
                for group_no, group in enumerate(groups, start=1):
                    if cancelled():
                        raise OcrError("操作已取消")
                    block = _block_from_lines(group, "text-layer" if use_text_layer else "ocr")
                    block.text = normalize_source(block.text, workflow.source_lang)
                    if block.translation:
                        # AI 视觉整页方案：识别时就带回了译文，不再送去翻译接口
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段（AI 视觉）"
                            f"{_clip(block.text)} → {_clip(block.translation)}"
                        )
                        page_result.blocks.append(block)
                        block_total += 1
                        continue
                    if vision_mode:
                        # 视觉方案里翻译是识别的一部分（拟声词等本来就该保留原文），
                        # 不能再把空译文送去翻译服务，否则会意外发起在线请求
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段（AI 视觉）没有译文，"
                            f"保留原文：{_clip(block.text)}"
                        )
                        continue
                    if manga and _looks_like_sfx(block, bubbles):
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段判定为拟声词/音效，"
                            f"保留原文：{_clip(block.text)}"
                        )
                        if not use_text_layer:
                            protect_rects.extend(_rect(line) for line in block.lines)
                        continue
                    if (
                        manga
                        and _match_bubble(bubbles, fitz.Rect(block.rect)) is None
                        and len(block.text.strip()) <= 4
                        and len(re.findall(r"[A-Za-z]", block.text)) <= 2
                        and not re.search(r"[a-z]", block.text)
                    ):
                        # 腕带、纹理、阴影被识别成 ET/QQ 这类两三个字母的“文字”，
                        # 翻出来只会给画面糊一块底色，直接当噪声丢掉
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段疑似画面噪声，已跳过："
                            f"{_clip(block.text)}"
                        )
                        if not use_text_layer:
                            protect_rects.extend(_rect(line) for line in block.lines)
                        continue
                    if not is_translatable(block.text):
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段不是可翻译文本，已跳过："
                            f"{_clip(block.text)}"
                        )
                        # 漫画页的期号/价格不翻译，但标题铺底可能盖住它们，留到回填后按原样补画
                        if manga and not use_text_layer:
                            kept_blocks.append(block)
                        continue
                    detected_total += 1
                    pending.append((group_no, block))
                # 一次请求翻译多段：OpenAI 兼容接口的请求数与重复上下文都会大幅减少
                outcomes = translator.translate_batch(
                    [block.text for _, block in pending], workflow.source_lang
                )
                for position, ((group_no, block), (translated, error)) in enumerate(
                    zip(pending, outcomes), start=1
                ):
                    if cancelled():
                        raise OcrError("操作已取消")
                    if error:
                        # 单块失败不拖垮整份文档：保留原图文字，继续下一块
                        failed_blocks += 1
                        last_translation_error = error
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段翻译失败，暂时保留原文"
                            f"（{error}）：{_clip(block.text)}"
                        )
                    elif looks_untranslated(block.text, translated) or looks_like_meta_reply(
                        translated
                    ):
                        emit(
                            f"第 {index + 1} 页：第 {group_no} 段没能翻译，已保留原文："
                            f"{_clip(block.text)}"
                        )
                    else:
                        block.translation = translated
                        page_result.blocks.append(block)
                        block_total += 1
                    if progress and pending:
                        progress(
                            page_base
                            + (order - 1) * page_span
                            + translate_offset
                            + int(480 * position / len(pending)),
                            total_steps,
                            f"第 {index + 1} 页翻译 {position}/{len(pending)}…",
                        )

                out_doc.insert_pdf(src, from_page=index, to_page=index)
                out_page = out_doc.load_page(out_doc.page_count - 1)
                if page_result.blocks:
                    palettes = _redact(out_page, page_result.blocks) if use_text_layer else None
                    _draw_blocks(
                        out_page,
                        page_result.blocks,
                        manga,
                        whiteout=not use_text_layer,
                        palettes=palettes,
                        bubbles=bubbles,
                        keeps=kept_blocks,
                        protect_rects=tuple(protect_rects),
                        mask_debug_path=(
                            debug_dir / f"第{index + 1:03d}页_涂抹遮罩.png"
                            if index in debug_pages
                            else None
                        ),
                    )

                details.append(page_result)
                page_reports.append(_page_report(page_result))
                emit(
                    f"第 {index + 1} 页完成：{len(page_result.blocks)} 个文本块"
                    + ("" if use_text_layer else "（OCR）")
                    + f"，本页耗时 {page_timer.text()}"
                )
                for line in page_reports[-1]:
                    emit(line)
                if progress:
                    progress(
                        page_base + order * page_span,
                        total_steps,
                        f"第 {index + 1} 页完成…",
                    )

        if progress:
            progress(len(indices) * page_units, total_steps, "正在保存结果…")
        if detected_total and not block_total and failed_blocks:
            raise TranslationFailed(last_translation_error or "翻译服务不可用，未生成任何译文。")
        # 中文字体整份约 4.5MB，按实际用到的字形做子集化（2 页文档可降到几十 KB）
        if block_total:
            try:
                out_doc.subset_fonts()
            except Exception:
                pass
        save_document_atomic(out_doc, output_pdf)
        completed = True
    finally:
        if not completed:
            logger.warning("识别翻译中断：已用时 %s", timer.text())
        out_doc.close()
        shutil.rmtree(temp_folder, ignore_errors=True)

    engine_label = " + ".join(engine_names) or "PDF 文字层"
    provider_text = (
        "AI 视觉大模型（识别+翻译一体）"
        if vision_mode
        else provider_label(translator.resolved_provider)
    )
    workflow_label = workflow.label
    if vision_mode and str((options.engine_params or {}).get("source_lang", "")).lower() == "auto":
        # 自动判断语种时不能写成「英译中」，否则报告与实际不符
        workflow_label = "AI 视觉整页（自动判断原文语言）"
    report_lines = [
        "OCR 识别翻译结果",
        f"源文件：{getattr(source, 'path', None) or '（内存文档）'}",
        f"工作流：{workflow_label}",
        f"文档类型：{'漫画' if manga else '外文文献'}",
        f"OCR 引擎：{engine_label}",
        f"翻译服务：{provider_text}",
        f"处理页数：{len(details)}，识别文本块：{block_total}",
        "",
    ]
    for lines in page_reports:
        report_lines.extend(lines)
        report_lines.append("")

    output_text = None
    if options.output_text:
        output_text = Path(options.output_text)
        if output_text.suffix.lower() not in (".txt", ".md"):
            output_text = output_text.with_suffix(".txt")
        ensure_writable_dir(output_text.parent)
        output_text.write_text("\n".join(report_lines), encoding="utf-8")

    summary = (
        f"处理完成：共 {len(details)} 页（OCR {ocr_pages} 页，文字层 {text_pages} 页），"
        f"{block_total} 个文本块；OCR 引擎 {engine_label}；"
        f"翻译服务 {provider_text}"
    )
    if failed_blocks:
        summary += f"；{failed_blocks} 个文本块翻译失败，已保留原文"
    if vision_mode and vision_failed_pages:
        summary += f"；{vision_failed_pages} 页视觉模型处理失败，已保留原页"
    total_seconds = timer.elapsed()
    emit(summary)
    # 总耗时单独一行，长摘要换行后也能一眼看到
    emit(
        f"总耗时：{format_duration(total_seconds)}"
        f"（共 {len(details)} 页，平均每页 {format_duration(total_seconds / max(1, len(details)))}）"
    )
    logger.info(
        "识别翻译耗时统计：总 %s，共 %d 页（OCR %d，文字层 %d），平均每页 %s",
        format_duration(total_seconds),
        len(details),
        ocr_pages,
        text_pages,
        format_duration(total_seconds / max(1, len(details))),
    )

    if progress:
        progress(total_steps, total_steps, "完成")

    return OcrTranslationResult(
        output_pdf=output_pdf,
        output_text=output_text,
        pages=len(details),
        blocks=block_total,
        ocr_pages=ocr_pages,
        text_pages=text_pages,
        provider="vision_llm" if vision_mode else translator.resolved_provider,
        engines=engine_label,
        details=details,
    )
