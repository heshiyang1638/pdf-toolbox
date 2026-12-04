"""文本行 → 段落块的几何聚类。

思路取自 manga-image-translator 的 ``textline_merge``：
1. 按方向、字号、行距、对齐关系判断两行能否合并；
2. 建图取连通分量（并查集）；
3. 用最小生成树的最大边把「过度合并」的分量递归拆开，避免一行横贯整页时
   通过传递关系把整页串成一块；
4. 最后按页面上限（行数/块面积）兜底切分。

这里只做几何判断，不含 OCR 引擎依赖，方便单独测试。
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass
from typing import Optional

from .models import OcrLine

# 句末标点：用来识别「段落结束」，避免把后面的按钮/链接并进同一段
_SENTENCE_END = re.compile(r"[.!?。！？;；]$")
# 参数表的「短键名：值」行，例如「重量：330 g」「ASIN: B0F...」
_LABEL_LINE = re.compile(r"^\s*(?!https?://)[^:：\n]{1,14}[:：]")
# 纯数字/价格/期号（#31、$2.99、2024-03-24）：封面上的期号和价格要和 Logo 分开处理，
# 并进标题后译文会变成「海绵宝宝 漫画 #31 $2.99」横贯整个封面
_NUMERIC_LINE = re.compile(r"^[\s#$￥€£¥\d.,:+\-–—/×xX%]+$")


@dataclass(frozen=True)
class GroupParams:
    """分块阈值。文献排版行距紧，漫画气泡行距松。"""

    max_font_ratio: float = 1.35
    max_font_diff_ratio: float = 0.30
    # 0.75：正文行距一般小于字号（约 0.2~0.5 倍），段间距通常接近或超过一个字高，
    # 阈值放在 0.75 才能切开段落，又不至于把 1.5 倍行距的正文拆散
    max_line_gap: float = 0.75
    min_overlap: float = 0.30
    align_ratio: float = 0.10
    center_ratio: float = 0.08
    max_lines: int = 24
    # 同一视觉行的合并（被 OCR 拆开的单词）在漫画里要更严：封面 Logo 和大标题
    # 常常并排且高度接近，只看「水平间隙小」会把两块不相干的美术字并成一块，
    # 译文随即横跨整个封面。0 表示不启用这个额外限制。
    same_line_ratio: float = 0.0
    # 字号达到页面中位数的多少倍算「大标题」；大标题并排时中线容差要收紧，
    # 否则上排左标题和下排右标题会被当成同一视觉行串成一块。0 表示不区分。
    display_ratio: float = 0.0
    # 漫画里气泡内外是两块内容：署名/旁白紧贴气泡时不能并进气泡一起翻译，
    # 否则铺底会盖到气泡描边，译文也会横跨两个区域。
    split_by_group: bool = False
    # 多行美术字 Logo（封面、标题牌）的行高能差出一倍，字号比例检查会把同一枚
    # Logo 拆成两块，铺底和译文随即叠在一起。低于这个高度（pt）的美术字行
    # 只要宽度接近、水平重叠，就允许跨字号合并。
    logo_height: float = 30.0


DOC_PARAMS = GroupParams()
MANGA_PARAMS = GroupParams(
    max_font_ratio=1.55,
    # 0.62：气泡内行距一般小于 0.5 个字高；相邻两个独立气泡之间的空隙通常接近
    # 一个字高（实测 0.8），旧值 0.9 会把上下两个气泡并成一段，两个人说的话被
    # 合在一起翻译，铺底也会盖到两个气泡之间的画面
    max_line_gap=0.62,
    max_lines=8,
    same_line_ratio=1.3,
    display_ratio=2.2,
    split_by_group=True,
    logo_height=96.0,
)


def _rect(line: OcrLine) -> tuple[float, float, float, float]:
    return tuple(float(v) for v in line.rect)  # type: ignore[return-value]


def _width(rect: tuple[float, float, float, float]) -> float:
    return max(1.0, rect[2] - rect[0])


def _height(rect: tuple[float, float, float, float]) -> float:
    return max(1.0, rect[3] - rect[1])


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """两个区间的重叠长度占较短区间的比例。"""
    overlap = min(a1, b1) - max(a0, b0)
    if overlap <= 0:
        return 0.0
    return overlap / max(1.0, min(a1 - a0, b1 - b0))


def _gap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, max(b0, a0) - min(b1, a1))


def _distance(ra: tuple[float, float, float, float], rb: tuple[float, float, float, float]) -> float:
    dx = max(ra[0] - rb[2], rb[0] - ra[2], 0.0)
    dy = max(ra[1] - rb[3], rb[1] - ra[3], 0.0)
    return math.hypot(dx, dy)


def _median(values: list[float], fallback: float) -> float:
    values = [value for value in values if value > 0]
    if not values:
        return fallback
    return float(statistics.median(values))


def _raw_font(line: OcrLine) -> float:
    rect = _rect(line)
    return max(1.0, _width(rect) if line.vertical else _height(rect))


def _line_font(line: OcrLine, median: float) -> float:
    raw = _raw_font(line)
    low = max(1.0, median * 0.4)
    high = max(low, median * 3.0)
    return max(low, min(high, raw))


def _line_height(line: OcrLine) -> float:
    """行框的有效高度：斜排行框是轴对齐包围盒，比真实行高高出一段斜投影。"""
    rect = _rect(line)
    height = _height(rect)
    angle = abs(line.angle) % 180.0
    if angle > 90.0:
        angle = 180.0 - angle
    if not line.vertical and 0.0 < angle < 60.0:
        height = max(1.0, height - _width(rect) * math.sin(math.radians(angle)))
    return height


def reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """横排从上到下、从左到右；竖排从右到左、从上到下。

    横排不能直接按 (y0, x0) 排：OCR 常把同一视觉行拆成几个框，y0 会差 1~2pt，
    直接排序会把行首的单词挪到句尾（如 ``... a year earlier: consumer``）。
    先按中线把框归成视觉行，再在行内按 x 排。
    """
    if not lines:
        return []
    vertical = sum(1 for line in lines if line.vertical) > len(lines) / 2
    if vertical:
        return sorted(lines, key=lambda line: (-_rect(line)[2], _rect(line)[1]))
    ordered = sorted(lines, key=lambda line: _rect(line)[1])
    heights = sorted(_line_height(line) for line in ordered)
    typical = heights[len(heights) // 2]
    tolerance = max(1.0, typical * 0.6)
    rows: list[tuple[float, list[OcrLine]]] = []
    for line in ordered:
        rect = _rect(line)
        center = (rect[1] + rect[3]) / 2
        if rows and abs(center - rows[-1][0]) <= tolerance:
            rows[-1][1].append(line)
        else:
            rows.append((center, [line]))
    result: list[OcrLine] = []
    for _center, row in rows:
        result.extend(sorted(row, key=lambda line: _rect(line)[0]))
    return result


def _can_merge(
    a: OcrLine,
    b: OcrLine,
    font_a: float,
    font_b: float,
    params: GroupParams,
    page_width: float,
    page_height: float,
    display_size: float = 0.0,
) -> bool:
    if a.vertical != b.vertical:
        return False
    # 期号/价格这类纯数字行不跟标题、正文合并，否则译文会把它们带进标题一起重排
    if bool(_NUMERIC_LINE.match(a.text.strip())) != bool(_NUMERIC_LINE.match(b.text.strip())):
        return False
    # 倾斜的拟声词/斜排标题只和角度接近的行合并：角度差太大时整体旋转的角度
    # 会被平均错，回填的译文跟原文对不上
    if max(abs(a.angle), abs(b.angle)) >= 5.0 and abs(a.angle - b.angle) > 12.0:
        return False
    font = max(font_a, font_b)
    ra, rb = _rect(a), _rect(b)

    # 同一视觉行上的两段（导航栏、被 OCR 拆开的单词）：行框高度受字形影响很大，
    # 纯小写单词（如 consumer）比带升降部的单词矮一半，先做字号比较会把它们判成
    # 两行。这里只按水平间隙判断，间隔够近就合并。
    if not a.vertical and _overlap(ra[1], ra[3], rb[1], rb[3]) >= 0.5:
        horizontal = _gap(ra[0], ra[2], rb[0], rb[2])
        if horizontal > 0.9 * font:
            return False
        if not params.same_line_ratio:
            return True
        # 漫画美术字：高度或中线对不上就是两个独立的标题/Logo，不能并成一行。
        # 这里必须用行框的原始高度：font 会被 _line_font 按页面中位数限幅，
        # 一个 36pt 的 Logo 和一个 51pt 的木牌标题会被限成同样的值，比不出差别。
        raw_a, raw_b = _height(ra), _height(rb)
        ratio = max(raw_a, raw_b) / max(1e-3, min(raw_a, raw_b))
        center_gap = abs((ra[1] + ra[3]) / 2 - (rb[1] + rb[3]) / 2)
        # 大标题并排时中线容差要收紧：木牌标题的上下两行美术字会左右错开，
        # 上一行左半段和下一行右半段的中线只差 10pt，按 0.45 倍行高会并成一行。
        center_limit = 0.45
        if display_size and max(raw_a, raw_b) >= display_size:
            center_limit = 0.18
        if ratio <= params.same_line_ratio and center_gap <= center_limit * max(raw_a, raw_b):
            return True
        # 不成立时不能直接判否：美术字的行框很高，上下两行也会在纵向上重叠。
        # 继续走下面的「上下行」判断，徽标三行这类仍能正常合并。左右并排的
        # 两个标题因为横向没有重叠，会在那里被拒。

    # 气泡内外的行不能跨气泡合并：署名/旁白经常紧贴气泡，按几何间距会被并进
    # 气泡台词，铺底随即盖住气泡描边。同一视觉行上被切开的一小段仍允许拼接。
    if params.split_by_group and (a.group >= 0) != (b.group >= 0):
        same_row = (
            _overlap(ra[1], ra[3], rb[1], rb[3]) >= 0.5
            and _gap(ra[0], ra[2], rb[0], rb[2]) <= 0.3 * font
        )
        if not same_row:
            return False

    if (
        max(font_a, font_b) / min(font_a, font_b) > params.max_font_ratio
        or abs(font_a - font_b) > params.max_font_diff_ratio * font
    ):
        # 徽标这类多行美术字：OCR 框松紧不一，行高能差到一倍，但宽度接近、
        # 水平重叠、上下紧挨，仍应合成一段，否则同一枚徽标会被翻成两三条叠在一起。
        # 必须同时限制字号差和上下间距：封面大标题压着署名行、页眉署名压着正文，
        # 都满足「宽度接近 + 水平重叠」，只放宽字号会把不相干的文字并进标题。
        small = max(_height(ra), _height(rb)) < params.logo_height
        width_ratio = _width(ra) / max(1.0, _width(rb))
        close = _overlap(ra[0], ra[2], rb[0], rb[2]) >= 0.5
        stacked = _gap(ra[1], ra[3], rb[1], rb[3]) <= 0.5 * min(_height(ra), _height(rb))
        # 用原始行框高度比，不能用 _line_font 限幅后的字号：大标题会被压到页面
        # 中位数的 3 倍，和下面的署名行只差两三倍，限幅后看起来「差不多大」，
        # 封面的 KINGSNIGHT 和版权署名就会并成一块
        modest = max(_height(ra), _height(rb)) <= min(_height(ra), _height(rb)) * 3.0
        if not (small and close and stacked and modest and 0.65 <= width_ratio <= 2.6):
            return False

    if a.vertical:
        # 竖排有两种关系：同一列被 OCR 切成多段时上下续行；相邻列之间则看纵向重叠
        col_overlap = _overlap(ra[0], ra[2], rb[0], rb[2])
        col_gap = _gap(ra[1], ra[3], rb[1], rb[3])
        if col_overlap >= params.min_overlap and col_gap <= params.max_line_gap * font:
            return True
        # 列从右往左，先看纵向重叠，再看顶端/中线对齐
        overlap = _overlap(ra[1], ra[3], rb[1], rb[3])
        gap = _gap(ra[0], ra[2], rb[0], rb[2])
        # 对齐容差必须按字号算：按页宽百分比会达到 50~80pt，足以把并排两栏里
        # 完全不相干的两行（左边缘相差半栏）误判成同一段
        align = max(2.0, 0.6 * font)
        top_aligned = abs(ra[1] - rb[1]) <= align
        center_aligned = abs((ra[1] + ra[3]) / 2 - (rb[1] + rb[3]) / 2) <= align
        return gap <= params.max_line_gap * font and (
            overlap >= params.min_overlap or top_aligned or center_aligned
        )

    overlap = _overlap(ra[0], ra[2], rb[0], rb[2])
    gap = _gap(ra[1], ra[3], rb[1], rb[3])
    align = max(2.0, 0.6 * font)
    left_aligned = abs(ra[0] - rb[0]) <= align
    right_aligned = abs(ra[2] - rb[2]) <= align
    center_aligned = abs((ra[0] + ra[2]) / 2 - (rb[0] + rb[2]) / 2) <= align
    if not (left_aligned or right_aligned or center_aligned):
        # 整行页眉/说明下面紧接窄栏文字时（亚马逊截图里很常见），只看「有水平重叠 +
        # 行距小」会把两者并成一段，译文随后按整页宽度重排，变成横贯全页的一长条。
        # 宽度差一倍以上且左右边都不对齐，判为不同段落。
        # 漫画气泡里短句本来就会比上一行窄很多（「OVERBOARD!」），这个规则只用于文档模式；
        # 但封面美术字的检测框常常横贯整页，会把旁边不相干的大写字母/价格一起并进来，
        # 所以漫画模式放宽到 2.5 倍，且必须左右对齐才能继续合并。
        wide = max(_width(ra), _width(rb))
        narrow = min(_width(ra), _width(rb))
        if wide > narrow * 1.9 and (
            not params.same_line_ratio or wide > narrow * 2.5
        ):
            return False
    # 段落最后一句之后紧跟的短居中行，多半是按钮/链接（See Similar Items /
    # 运送到中国）。并进段落会让译文铺到按钮图形上，出现压字。
    upper, lower = (a, b) if ra[1] <= rb[1] else (b, a)
    ru, rl = _rect(upper), _rect(lower)
    if (
        center_aligned
        and not left_aligned
        and not right_aligned
        and gap >= 0.3 * font
        and _width(ru) >= _width(rl) * 1.35
        and _SENTENCE_END.search(upper.text.strip())
    ):
        return False
    # 商品参数表/规格表：连续两行都是「短键名：值」，逐行成块，
    # 否则几行键值对会被合成一段，译文重排后挤在一起
    if (
        gap >= 0.15 * font
        and _LABEL_LINE.match(upper.text.strip())
        and _LABEL_LINE.match(lower.text.strip())
    ):
        return False
    return gap <= params.max_line_gap * font and (
        overlap >= params.min_overlap or left_aligned or right_aligned or center_aligned
    )


def _components(count: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in edges:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def _kruskal(weights: list[list[float]]) -> list[tuple[float, int, int]]:
    count = len(weights)
    edges = sorted(
        (weights[i][j], i, j) for i in range(count) for j in range(i + 1, count)
    )
    parent = list(range(count))
    result: list[tuple[float, int, int]] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for weight, left, right in edges:
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            continue
        parent[root_right] = root_left
        result.append((weight, left, right))
        if len(result) == count - 1:
            break
    return result


def _split_group(
    lines: list[OcrLine],
    indices: list[int],
    fonts: list[float],
    params: GroupParams,
) -> list[list[int]]:
    """MST 拆分：合并得太大的分量按最大间距递归切开。"""
    if len(indices) <= 1:
        return [indices]
    if len(indices) == 2:
        left, right = indices
        font = max(fonts[left], fonts[right])
        if _distance(_rect(lines[left]), _rect(lines[right])) <= 1.5 * font:
            return [indices]
        return [[left], [right]]

    count = len(indices)
    weights = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            weight = _distance(_rect(lines[indices[i]]), _rect(lines[indices[j]]))
            weights[i][j] = weights[j][i] = weight
    mst = _kruskal(weights)
    if not mst:
        return [indices]
    distances = sorted((edge[0] for edge in mst), reverse=True)
    font = sum(fonts[index] for index in indices) / count
    mean = sum(distances) / len(distances)
    std = statistics.pstdev(distances) if len(distances) > 1 else 0.0
    threshold = max(0.55 * font, 2.5)
    largest = distances[0]
    touching = largest <= 1e-6
    if (largest <= mean + 2.0 * std or largest <= 1.5 * font) and (
        std < threshold or touching
    ):
        return [indices]

    # 去掉 MST 里最大的一条边，树被切成两半，分别递归
    cut = max(range(len(mst)), key=lambda index: mst[index][0])
    remaining = [edge for position, edge in enumerate(mst) if position != cut]
    parts = _components(count, [(edge[1], edge[2]) for edge in remaining])
    result: list[list[int]] = []
    for part in parts:
        result.extend(_split_group(lines, [indices[index] for index in part], fonts, params))
    return result


def _bbox(lines: list[OcrLine], indices: list[int]) -> tuple[float, float, float, float]:
    rects = [_rect(lines[index]) for index in indices]
    return (
        min(rect[0] for rect in rects),
        min(rect[1] for rect in rects),
        max(rect[2] for rect in rects),
        max(rect[3] for rect in rects),
    )


def _cap_split(
    lines: list[OcrLine],
    indices: list[int],
    params: GroupParams,
    page_width: float,
    page_height: float,
) -> list[list[int]]:
    """行数 / 块面积上限兜底：按阅读方向上最大的一个间隙切开。"""
    if not indices:
        return []
    ordered = sorted(
        indices,
        key=lambda index: (
            -_rect(lines[index])[2] if lines[index].vertical else _rect(lines[index])[1],
            _rect(lines[index])[1] if lines[index].vertical else _rect(lines[index])[0],
        ),
    )
    rect = _bbox(lines, ordered)
    too_many = len(ordered) > params.max_lines
    too_tall = _height(rect) > page_height * 0.5
    too_wide = _width(rect) > page_width * 0.9
    if not (too_many or too_tall or too_wide) or len(ordered) < 2:
        return [ordered]

    best_gap = -1.0
    best_at = 1
    for index in range(1, len(ordered)):
        previous, current = _rect(lines[ordered[index - 1]]), _rect(lines[ordered[index]])
        if lines[ordered[index]].vertical:
            # 竖排按列从右到左，间隙应取横向
            gap = _gap(previous[0], previous[2], current[0], current[2])
        else:
            gap = _gap(previous[1], previous[3], current[1], current[3])
        if gap >= best_gap:
            best_gap = gap
            best_at = index
    # 行框本身已经重叠（大标题、美术字 Logo 的上下行常见）时不能在这里下刀：
    # 在 0 间距处切开，两块后续各自回填，译文必然叠在一起。宁可整块保留。
    if best_gap <= 1.0:
        return [ordered]
    left = _cap_split(lines, ordered[:best_at], params, page_width, page_height)
    right = _cap_split(lines, ordered[best_at:], params, page_width, page_height)
    return left + right


def _group_partition(
    lines: list[OcrLine],
    indices: list[int],
    fonts: list[float],
    params: GroupParams,
    page_width: float,
    page_height: float,
    reliable_groups: Optional[set[int]] = None,
    display_size: float = 0.0,
) -> list[list[int]]:
    edges: list[tuple[int, int]] = []
    for left in range(len(indices)):
        for right in range(left + 1, len(indices)):
            first, second = lines[indices[left]], lines[indices[right]]
            # 两个「可靠」的引擎段落之间不再跨段合并；单行段落（PDF 有时一行一个
            # block）不可靠，仍然交给几何判断，否则会退回逐行成块。
            if (
                reliable_groups
                and first.group >= 0
                and second.group >= 0
                and first.group != second.group
                and first.group in reliable_groups
                and second.group in reliable_groups
            ):
                continue
            if _can_merge(
                first,
                second,
                fonts[indices[left]],
                fonts[indices[right]],
                params,
                page_width,
                page_height,
                display_size,
            ):
                edges.append((left, right))
    components = _components(len(indices), edges)
    result: list[list[int]] = []
    for component in components:
        for part in _split_group(lines, [indices[index] for index in component], fonts, params):
            result.extend(_cap_split(lines, part, params, page_width, page_height))
    return result


def group_lines(
    lines: list[OcrLine],
    page_width: float,
    page_height: float,
    manga: bool = False,
) -> list[list[OcrLine]]:
    """把页面上的文本行聚成段落块；返回按阅读顺序排好的块列表。"""
    valid = [line for line in lines if _width(_rect(line)) >= 2 and _height(_rect(line)) >= 2]
    if not valid:
        return []
    params = MANGA_PARAMS if manga else DOC_PARAMS
    median = _median([_raw_font(line) for line in valid], 10.0)
    fonts = [_line_font(line, median) for line in valid]
    ordered = reading_order(valid)
    # fonts 与 valid 的顺序对应，重排后再取
    order_map = {id(line): fonts[index] for index, line in enumerate(valid)}
    fonts = [order_map[id(line)] for line in ordered]

    # 引擎自带段落号（PDF 文字层 / Tesseract）作为「可靠分界」：一个 block 里至少
    # 两行才算真正有段落结构。PDF 有时会一行一个 block，这种单行段落不能当边界，
    # 否则又会退回逐行成块。
    buckets: dict[int, list[int]] = {}
    for index, line in enumerate(ordered):
        if line.group >= 0:
            buckets.setdefault(line.group, []).append(index)
    reliable = {group for group, bucket in buckets.items() if len(bucket) >= 2}

    # 页眉页脚（字号明显小于正文）单独成块，避免被拉进正文首段/末段。
    # 漫画页顶部几乎都是分格画面和台词，没有 running header，按 7% 页眉带
    # 切分会把气泡的前两行拆成单行块（第 8 页「THIS CALLS FOR / SOME EXTREME」、
    # 第 13 页的短句），每块各自回填后译文反而叠在一起，所以只对文档模式生效。
    isolated: list[int] = []
    body: list[int] = []
    for index, line in enumerate(ordered):
        rect = _rect(line)
        in_band = rect[3] > page_height * 0.93 or (
            not manga and rect[1] < page_height * 0.07
        )
        if in_band and fonts[index] < median * 0.75:
            isolated.append(index)
        else:
            body.append(index)

    display_size = median * params.display_ratio
    result_indices: list[list[int]] = []
    if isolated:
        # 页脚的版权/发行信息常被 OCR 逐行切开，逐行成块会让每行译文各自
        # 折行、上下压在一起；先在页眉页脚内部聚类，整段一起翻译回填。
        result_indices.extend(
            _group_partition(
                ordered,
                isolated,
                fonts,
                params,
                page_width,
                page_height,
                None,
                display_size,
            )
        )
    result_indices.extend(
        _group_partition(
            ordered, body, fonts, params, page_width, page_height, reliable, display_size
        )
    )

    result = [[ordered[index] for index in part] for part in result_indices if part]
    vertical = sum(1 for line in valid if line.vertical) > len(valid) / 2
    if vertical:
        result.sort(key=lambda group: (-max(_rect(line)[2] for line in group), min(_rect(line)[1] for line in group)))
    else:
        result.sort(key=lambda group: (min(_rect(line)[1] for line in group), min(_rect(line)[0] for line in group)))
    return result
