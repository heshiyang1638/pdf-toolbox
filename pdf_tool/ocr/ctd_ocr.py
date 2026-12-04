"""CTD 三段式 OCR：一个模型同时给出文字块框、像素掩码、行概率图。

模型（统一放在 models 目录下）：
- CTD-dmMaze/ctd-dmMaze_fp32_3head.onnx   dmMaze 的漫画文字检测（1024×1024，三输出）
- Ogkalu-bubble/ogkalu-bubble-v4-s_int8.onnx  气泡检测，只用来给行归组，不参与切行
- PP-OCRv6/PP-OCRv6_rec_medium.onnx      逐行 CTC 识别

切行是这套方案的关键：CTD 的 det 输出是行级概率图，二值化后每个连通域就是
一行；同一连通域里如果上下粘了两行，就按行间空白（投影的低谷）切开。
det 是 DB 的收缩图，比整行墨迹窄约半个字高，所以横排行只拿它当行种子，
真实范围用 seg（像素掩码）量：y 向以相邻行中心的中线为界，x/y 取字形像素的
min/max，首尾字母不会被切掉，行距很小时也不会把上下两行卷进同一个框。
斜排的手写体用最小外接矩形摆正后再识别，直接轴对齐裁会把整行压扁。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..core.logging_setup import Timer
from . import onnx_ocr
from .model_store import models_root
from .models import OcrEngineUnavailable, OcrLine

logger = logging.getLogger("pdftool.ocr")

_CTD_INPUT = 1024
_BUBBLE_INPUT = 640
_LINE_THRESHOLD = 0.3
_LINE_SCORE = 0.6
_SEG_THRESHOLD = 0.3
_SEED_SEARCH_X = 8
_SEED_PAD = 6
_NEIGHBOR_GAP = 12
_MIN_SEG_PIXELS = 8
_TILT_LIMIT = 5.0
_BUBBLE_SCORE = 0.3
_BUBBLE_MIN_AREA = 400

# 最近一次识别得到的气泡框（页面像素坐标），由管线取走用来限制原文擦除范围
_BUBBLE_CACHE: dict[str, list[tuple[float, float, float, float]]] = {}


def take_bubble_boxes(image_path: Path | str):
    """取走该图片的气泡框；没有气泡模型时返回空列表。"""
    return _BUBBLE_CACHE.pop(str(image_path), [])


def detect_bubbles(
    image_path: Path | str, params: dict[str, str] | None = None
) -> list[tuple[float, float, float, float]]:
    """只用 Ogkalu 气泡模型检测气泡框（页面像素坐标）。

    视觉整页方案需要真实的气泡轮廓来限制铺底范围；模型的文本框经常是
    细长竖条，不能直接拿来铺白。这里不跑 CTD/识别，只加载气泡模型。
    """
    params = params or {}
    try:
        import cv2
        import numpy as np
        import onnxruntime  # noqa: F401
    except Exception:  # noqa: BLE001
        return []
    bubble_path: Optional[Path] = None
    for root in _roots(str(params.get("models_dir", ""))):
        _, bubble, _, _ = _probe(root)
        if bubble is not None:
            bubble_path = bubble
            break
    if bubble_path is None:
        return []
    try:
        image = cv2.imdecode(
            np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None:
            return []
        _device, providers = onnx_ocr._device(str(params.get("device", "auto")))
        session, _provider = onnx_ocr._session(bubble_path, providers, "bubble")
        return _bubble_boxes(session, image)
    except Exception:  # noqa: BLE001
        logger.warning("视觉模式气泡检测失败", exc_info=True)
        return []


@dataclass(frozen=True)
class CtdModels:
    ctd: Path
    bubble: Optional[Path]
    rec: Path
    dictionary: Path


def _roots(models_dir: str = "") -> list[Path]:
    if models_dir.strip():
        return [Path(models_dir)]
    folder = models_root()
    # 标准位置是 models 根目录；models/ocr 是旧版本的存放位置，仅做兼容
    return [folder, folder / "ocr"]


def _first_onnx(folder: Path, needles: tuple[str, ...] = ()) -> Optional[Path]:
    if not folder.is_dir():
        return None
    files = [p for p in folder.glob("*.onnx") if p.is_file()]
    for needle in needles:
        for path in files:
            if needle in path.name.lower():
                return path
    return files[0] if len(files) == 1 else None


def _find_in_root(root: Path) -> tuple[Optional[Path], Optional[Path], Optional[Path]]:
    ctd = bubble = rec_dir = None
    if not root.is_dir():
        return None, None, None
    for entry in root.iterdir():
        if entry.is_dir():
            name = entry.name.lower()
            if "ctd" in name and ctd is None:
                ctd = _first_onnx(entry, ("ctd",))
            elif "ogkalu" in name or "bubble" in name:
                if bubble is None:
                    bubble = _first_onnx(entry, ("ogkalu", "bubble"))
            elif name in ("ppocrv6", "pp-ocrv6") and rec_dir is None:
                rec_dir = entry
        elif entry.suffix.lower() == ".onnx":
            name = entry.name.lower()
            if "ctd" in name and ctd is None:
                ctd = entry
            elif ("ogkalu" in name or "bubble" in name) and bubble is None:
                bubble = entry
    return ctd, bubble, rec_dir


def _probe(root: Path):
    """检查一个模型根目录：返回（CTD, 气泡, 识别模型所在目录, PP-OCRv6 模型）。"""
    ctd, bubble, rec_dir = _find_in_root(root)
    found = onnx_ocr.find_models(str(rec_dir if rec_dir is not None else root))
    return ctd, bubble, rec_dir, found


def find_models(models_dir: str = "") -> Optional[CtdModels]:
    for root in _roots(models_dir):
        ctd, bubble, _rec_dir, found = _probe(root)
        if ctd is None or found is None:
            continue
        _, rec, dictionary = found
        return CtdModels(ctd=ctd, bubble=bubble, rec=rec, dictionary=dictionary)
    return None


def availability() -> tuple[bool, str]:
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False, "缺少 ONNX Runtime，请先在「模型与依赖」里下载运行库"
    models = find_models()
    if models is not None:
        bubble = models.bubble.name if models.bubble else "未找到（可选，不影响识别）"
        return True, f"CTD：{models.ctd.name}；气泡：{bubble}；识别：{models.rec.name}"

    # 没找齐时逐项说明缺的是哪一块，避免把「PP-OCRv6 还没下完」误报成「CTD 没找到」
    root = _roots()[0]
    ctd, bubble, rec_dir, _ = _probe(root)
    notes: list[str] = []
    if ctd is not None:
        notes.append(f"已找到 CTD（{ctd.parent.name}）")
    else:
        notes.append("缺少 CTD-dmMaze 检测模型")
    if rec_dir is None:
        notes.append("缺少 PP-OCRv6 识别模型文件夹")
    else:
        absent = onnx_ocr.missing_in(rec_dir)
        if absent:
            notes.append("PP-OCRv6 识别模型未就绪：缺少 " + "、".join(absent))
        else:
            notes.append(f"已找到 PP-OCRv6 识别模型（{rec_dir.name}）")
    if bubble is None:
        notes.append("Ogkalu 气泡模型未找到（可选，不影响识别）")
    return False, "；".join(notes) + f"。模型目录：{models_root()}"


def reset_cache() -> None:
    """丢弃上次识别留下的气泡框与推理会话。"""
    _BUBBLE_CACHE.clear()
    onnx_ocr.reset_cache()


def _letterbox(image, size: int):
    import cv2

    height, width = image.shape[:2]
    ratio = min(size / max(1, height), size / max(1, width))
    resized_h = max(1, int(round(height * ratio)))
    resized_w = max(1, int(round(width * ratio)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_h = size - resized_h
    pad_w = size - resized_w
    top = pad_h // 2
    left = pad_w // 2
    canvas = cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return canvas, ratio, left, top


def _split_outputs(session, outputs):
    """按名字取 blk / seg / det；模型换版本名字变了时按形状兜底。"""
    by_name = {out.name: value for out, value in zip(session.get_outputs(), outputs)}
    blk = by_name.get("blk")
    seg = by_name.get("seg")
    det = by_name.get("det")
    if blk is None or seg is None or det is None:
        rest = list(outputs)
        for value in rest:
            shape = getattr(value, "shape", ())
            if len(shape) == 3 and blk is None:
                blk = value
            elif len(shape) == 4 and shape[1] == 1 and seg is None:
                seg = value
            elif len(shape) == 4 and shape[1] == 2 and det is None:
                det = value
    if blk is None or seg is None or det is None:
        raise OcrEngineUnavailable("CTD 模型输出不是预期的 blk / seg / det 三段")
    return blk, seg, det


def _valley_cuts(counts, min_gap: int) -> list[tuple[int, int]]:
    """把投影曲线切成若干段：在接近 0 的低谷中间下刀。"""
    peak = float(counts.max()) if len(counts) else 0.0
    if peak <= 0:
        return []
    limit = max(1.0, peak * 0.12)
    segments: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(counts)
    while index < length:
        if counts[index] <= limit:
            gap_start = index
            while index < length and counts[index] <= limit:
                index += 1
            gap_end = index
            if gap_start > start and (gap_end - gap_start) >= 1:
                segments.append((start, gap_start))
                start = gap_end
        else:
            index += 1
    if start < length:
        segments.append((start, length))
    return [seg for seg in segments if seg[1] - seg[0] >= min_gap]


def _rect_quad(x: float, y: float, width: float, height: float):
    import numpy as np

    return np.array(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]], dtype="float32"
    )


def _order_quad(quad):
    """四个角点排成 左上、右上、右下、左下。"""
    import numpy as np

    points = np.asarray(quad, dtype="float32")
    ordered = np.zeros((4, 2), dtype="float32")
    sums = points.sum(axis=1)
    ordered[0] = points[int(sums.argmin())]
    ordered[2] = points[int(sums.argmax())]
    diffs = np.diff(points, axis=1).ravel()
    ordered[1] = points[int(diffs.argmin())]
    ordered[3] = points[int(diffs.argmax())]
    return ordered


def _seg_box(seg_binary, x0: int, x1: int, top: int, bottom: int):
    """在 y 带内用 seg 掩码量字形真实范围；量不到返回 None。"""
    import numpy as np

    map_h, map_w = seg_binary.shape[:2]
    x0 = max(0, x0)
    x1 = min(map_w, x1)
    top = max(0, top)
    bottom = min(map_h, bottom)
    if x1 - x0 < 4 or bottom - top < 3:
        return None
    ys, xs = np.where(seg_binary[top:bottom, x0:x1])
    if xs.size < _MIN_SEG_PIXELS:
        return None
    return (
        x0 + int(xs.min()),
        top + int(ys.min()),
        x0 + int(xs.max()) + 1,
        top + int(ys.max()) + 1,
    )


def _seed_band(seed: dict, seeds: list[dict]) -> tuple[int, int]:
    """相邻行中心的中线当 y 带边界；横向隔得太远（别的气泡）的行不算邻居。"""
    cy = seed["cy"]
    above: list[float] = []
    below: list[float] = []
    for other in seeds:
        if other is seed or other["vertical"]:
            continue
        if other["x"] + other["w"] < seed["x"] - _NEIGHBOR_GAP:
            continue
        if other["x"] > seed["x"] + seed["w"] + _NEIGHBOR_GAP:
            continue
        if other["cy"] < cy - 1.0:
            above.append(other["cy"])
        elif other["cy"] > cy + 1.0:
            below.append(other["cy"])
    top = int((max(above) + cy) / 2.0) if above else seed["y"] - _SEED_PAD
    bottom = int((min(below) + cy) / 2.0) if below else seed["y"] + seed["h"] + _SEED_PAD
    top = max(0, min(top, seed["y"] - 2))
    bottom = max(bottom, seed["y"] + seed["h"] + 2)
    return top, bottom


def _rotated_seg_quad(seg_binary, cx, cy, rect_w, rect_h, angle):
    """斜排行的 seg 量框：转到旋转坐标系里量字形沿行、跨行的范围。

    det 框在斜排时同样偏窄，首尾字母会被切掉；但在页面坐标里按轴对齐量
    seg 会把整行斜投影成一个高框，所以先把像素坐标转到 (沿行, 跨行) 再取
    min/max，相邻行靠跨行方向的界限排除。
    """
    import cv2
    import numpy as np

    map_h, map_w = seg_binary.shape[:2]
    corners = cv2.boxPoints(((cx, cy), (rect_w, rect_h), angle))
    x0 = max(0, int(np.floor(corners[:, 0].min())) - 4)
    x1 = min(map_w, int(np.ceil(corners[:, 0].max())) + 5)
    y0 = max(0, int(np.floor(corners[:, 1].min())) - 4)
    y1 = min(map_h, int(np.ceil(corners[:, 1].max())) + 5)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    ys, xs = np.where(seg_binary[y0:y1, x0:x1])
    if xs.size < _MIN_SEG_PIXELS:
        return None
    px = xs + x0 - cx
    py = ys + y0 - cy
    theta = np.radians(angle)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    along_u = px * cos_t + py * sin_t
    across_v = -px * sin_t + py * cos_t
    keep = (np.abs(along_u) <= rect_w / 2.0 + max(8.0, rect_h * 0.8)) & (
        np.abs(across_v) <= rect_h / 2.0 + max(3.0, rect_h * 0.3)
    )
    along_u = along_u[keep]
    across_v = across_v[keep]
    if along_u.size < _MIN_SEG_PIXELS:
        return None
    u0, u1 = float(along_u.min()) - 2.0, float(along_u.max()) + 2.0
    v0, v1 = float(across_v.min()) - 1.0, float(across_v.max()) + 1.0
    base = np.array([cx, cy], dtype="float32")
    along = np.array([cos_t, sin_t], dtype="float32")
    across = np.array([-sin_t, cos_t], dtype="float32")
    return np.array(
        [
            base + along * u0 + across * v0,
            base + along * u1 + across * v0,
            base + along * u1 + across * v1,
            base + along * u0 + across * v1,
        ],
        dtype="float32",
    )


def _line_quads(det_map, seg_map=None):
    """行概率图 → 单行四边形（1024 空间）。返回 [(quad, vertical, score)]。

    det 只当行种子；横排行的真实范围用 seg 掩码量，行距小也能切干净。
    """
    import cv2
    import numpy as np

    binary = (det_map > _LINE_THRESHOLD).astype(np.uint8)
    seg_binary = (seg_map > _SEG_THRESHOLD) if seg_map is not None else None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    seeds: list[dict] = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 16 or width < 4 or height < 3:
            continue
        component = labels[y : y + height, x : x + width] == index
        score = float(det_map[y : y + height, x : x + width][component].mean())
        if score < _LINE_SCORE:
            continue
        seeds.append(
            {
                "x": int(x),
                "y": int(y),
                "w": int(width),
                "h": int(height),
                "score": score,
                "index": int(index),
                "cy": float(y) + height / 2.0,
                "vertical": bool(height > width * 2.2),
            }
        )
    if not seeds:
        return []

    horizontal = [seed["h"] for seed in seeds if not seed["vertical"]]
    median_h = float(np.median(horizontal)) if horizontal else 8.0
    split_limit = max(median_h * 1.7, median_h + 6)
    map_h, map_w = det_map.shape[:2]

    quads = []
    for seed in seeds:
        x, y, width, height = seed["x"], seed["y"], seed["w"], seed["h"]
        score, index = seed["score"], seed["index"]
        mask = labels[y : y + height, x : x + width] == index
        if seed["vertical"]:
            if width > max(median_h * 1.7, median_h + 6):
                cuts = _valley_cuts(mask.sum(axis=0), max(4, int(median_h * 0.6)))
                if len(cuts) > 1:
                    for left, right in cuts:
                        column = mask[:, left:right]
                        rows = np.where(column.any(axis=1))[0]
                        if rows.size == 0:
                            continue
                        quads.append(
                            (
                                _rect_quad(
                                    x + left, y + int(rows[0]), right - left, int(rows[-1] - rows[0]) + 1
                                ),
                                True,
                                score,
                            )
                        )
                    continue
            quads.append((_rect_quad(x, y, width, height), True, score))
            continue
        ys, xs = np.where(mask)
        points = np.column_stack((xs + x, ys + y)).astype("float32")
        (cx, cy), (rect_w, rect_h), angle = cv2.minAreaRect(points)
        if rect_w < rect_h:
            rect_w, rect_h = rect_h, rect_w
            angle += 90
        angle = float(angle) % 180.0
        tilt = angle % 90.0
        if tilt > 45.0:
            tilt = 90.0 - tilt
        # 斜排的一行（手写气泡、特效字）外接矩形是斜的，按轴对齐的行投影去切
        # 会把它拦腰截成好几段；这种情况直接整行摆正后再识别
        if tilt > _TILT_LIMIT:
            quad = None
            if seg_binary is not None:
                quad = _rotated_seg_quad(seg_binary, cx, cy, rect_w, rect_h, angle)
            if quad is None:
                quad = cv2.boxPoints(((cx, cy), (rect_w, rect_h), angle))
            quads.append((quad, False, score))
            continue
        bands: list[tuple[int, int, int, int]] = []
        if height > split_limit:
            cuts = _valley_cuts(mask.sum(axis=1), max(3, int(median_h * 0.6)))
            if len(cuts) > 1:
                for top, bottom in cuts:
                    row = mask[top:bottom]
                    cols = np.where(row.any(axis=0))[0]
                    if cols.size == 0:
                        continue
                    bands.append((y + top, y + bottom, x + int(cols[0]), x + int(cols[-1]) + 1))
        if not bands:
            top, bottom = _seed_band(seed, seeds)
            bands.append((top, bottom, x, x + width))

        for top, bottom, row_left, row_right in bands:
            box = None
            if seg_binary is not None:
                box = _seg_box(
                    seg_binary,
                    row_left - _SEED_SEARCH_X,
                    row_right + _SEED_SEARCH_X,
                    top,
                    bottom,
                )
            if box is None:
                left = max(0, row_left - _SEED_PAD)
                right = min(map_w, row_right + _SEED_PAD)
                box = (left, top, right, bottom)
            else:
                # 掩码边界外留 2-3 像素，抗锯齿的灰边也算进字里
                box = (
                    max(0, box[0] - 2),
                    max(0, box[1] - 2),
                    min(map_w, box[2] + 3),
                    min(map_h, box[3] + 3),
                )
            quads.append(
                (_rect_quad(box[0], box[1], box[2] - box[0], box[3] - box[1]), False, score)
            )
    return quads


def _crop_quad(image, quad, target_height: float = 48.0, pad_ratio: float = 0.5):
    """把斜排的四边形透视校正成水平长条，并直接放大到识别高度。

    检测框只有十几个像素高，若先按原尺寸校正再让识别模型放大，插值两次会糊；
    这里一次就校正到 48 像素高，斜排的手写体也能读出完整单词。
    """
    import cv2
    import numpy as np

    ordered = _order_quad(quad)
    width = max(
        float(np.linalg.norm(ordered[1] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[3])),
    )
    height = max(
        float(np.linalg.norm(ordered[3] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[1])),
    )
    scale = target_height / max(1.0, height)
    width = max(8, int(round(width * scale)))
    height = max(8, int(round(target_height)))
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32"
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    crop = cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    pad_x = max(2, int(round(height * pad_ratio)))
    pad_y = max(1, int(round(height * 0.08)))
    return cv2.copyMakeBorder(
        crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
    )


def _recognize_crops(session, crops, chars: list[str]):
    """批量识别已经裁好的行图，返回 [(text, confidence)]。"""
    import cv2
    import numpy as np

    input_meta = session.get_inputs()[0]
    input_height = int(input_meta.shape[2]) if input_meta.shape[2] else 48
    results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
    prepared: list[tuple[float, int]] = []
    for index, crop in enumerate(crops):
        if crop is None or crop.size == 0:
            continue
        crop_h, crop_w = crop.shape[:2]
        target_w = max(8, min(2400, int(round(crop_w * input_height / max(1, crop_h)))))
        prepared.append((target_w, index))
    # 按宽度排序再组批：一批里长度接近，补零少，识别快好几倍
    prepared.sort(key=lambda item: item[0])
    batches = [prepared[start : start + 8] for start in range(0, len(prepared), 8)]

    for group in batches:
        chunk = [
            cv2.resize(crops[index], (width, input_height), interpolation=cv2.INTER_CUBIC)
            for width, index in group
        ]
        indexes = [index for _width, index in group]
        max_width = max(item.shape[1] for item in chunk)
        tensor = np.zeros((len(chunk), 3, input_height, max_width), dtype="float32")
        for row, crop in enumerate(chunk):
            data = (crop.astype("float32") / 255.0 - 0.5) / 0.5
            tensor[row, :, :, : crop.shape[1]] = data.transpose(2, 0, 1)
        outputs = session.run(None, {input_meta.name: tensor})[0]
        for row, output in enumerate(outputs):
            results[indexes[row]] = onnx_ocr._decode(
                [(item.argmax(), item.max()) for item in output], chars
            )
    return results


def _bubble_boxes(session, image, size: int = _BUBBLE_INPUT):
    """ogkalu 气泡检测：返回页面像素坐标的 (x0, y0, x1, y1)。

    这个模型按训练时的做法把整页直接缩放到 640×640（不保持长宽比、不补灰边），
    orig_target_sizes 要按 (宽, 高) 传，框才是对的。
    """
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    canvas = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    blob = (canvas.astype("float32") / 255.0).transpose(2, 0, 1)[None]
    inputs = session.get_inputs()
    feed = {inputs[0].name: np.ascontiguousarray(blob)}
    if len(inputs) > 1:
        feed[inputs[1].name] = np.array([[width, height]], dtype=np.int64)
    outputs = session.run(None, feed)
    if len(outputs) < 3:
        return []
    labels, boxes, scores = outputs[0], outputs[1], outputs[2]

    def collect(label_id: int):
        found = []
        for label, box, score in zip(labels[0], boxes[0], scores[0]):
            if float(score) < _BUBBLE_SCORE or int(label) != label_id:
                continue
            x0, y0, x1, y1 = [float(value) for value in box[:4]]
            if max(x0, y0, x1, y1) <= 2.0:
                x0, x1 = x0 * width, x1 * width
                y0, y1 = y0 * height, y1 * height
            x0 = max(0.0, min(width, x0))
            x1 = max(0.0, min(width, x1))
            y0 = max(0.0, min(height, y0))
            y1 = max(0.0, min(height, y1))
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            if (x1 - x0) * (y1 - y0) < _BUBBLE_MIN_AREA:
                continue
            found.append((x0, y0, x1, y1))
        return found

    # 0 = bubble（气泡外框），1 = text_bubble（气泡里的文字区）
    bubbles = collect(0)
    return bubbles if bubbles else collect(1)


def _assign_groups(lines: list[OcrLine], bubbles) -> None:
    """按气泡框给行编号：中心点落在框里就算这个气泡的行，重叠时取最小的框。"""
    for line in lines:
        x0, y0, x1, y1 = line.rect
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        best_area = None
        best_index = -1
        for index, (bx0, by0, bx1, by1) in enumerate(bubbles):
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                area = (bx1 - bx0) * (by1 - by0)
                if best_area is None or area < best_area:
                    best_area = area
                    best_index = index
        if best_index >= 0:
            line.group = best_index


def recognize(
    image_path: Path, ocr_lang: str, params: dict[str, str] | None = None
) -> tuple[list[OcrLine], str]:
    params = params or {}
    custom_dir = str(params.get("models_dir", "")).strip()
    models = find_models(custom_dir)
    if models is None:
        _, reason = availability()
        if custom_dir:
            reason = f"在指定目录 {custom_dir} 中未找到完整模型。{reason}"
        raise OcrEngineUnavailable(reason)
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise OcrEngineUnavailable("CTD 识别需要 opencv-python") from exc

    timer = Timer()
    device, providers = onnx_ocr._device(str(params.get("device", "auto")))
    ctd_session, ctd_provider = onnx_ocr._session(models.ctd, providers, "ctd")
    rec_session, rec_provider = onnx_ocr._session(models.rec, providers, "rec")
    if "CUDAExecutionProvider" not in (ctd_provider, rec_provider):
        device = "CPU"
    chars = onnx_ocr._load_chars(
        models.rec, models.dictionary, int(rec_session.get_outputs()[0].shape[-1])
    )

    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OcrEngineUnavailable("无法读取页面图片")
    height, width = image.shape[:2]

    canvas, ratio, pad_left, pad_top = _letterbox(image, _CTD_INPUT)
    blob = np.ascontiguousarray((canvas.astype("float32") / 255.0).transpose(2, 0, 1)[None])
    outputs = ctd_session.run(None, {ctd_session.get_inputs()[0].name: blob})
    _, seg, det = _split_outputs(ctd_session, outputs)
    det_map = det[0, 0] if det.ndim == 4 else det[0]
    seg_map = seg[0, 0] if seg.ndim == 4 else seg[0]

    _BUBBLE_CACHE.clear()

    crops = []
    boxes = []
    for quad, vertical, _score in _line_quads(det_map, seg_map):
        page_quad = np.array(
            [[(qx - pad_left) / ratio, (qy - pad_top) / ratio] for qx, qy in quad],
            dtype="float32",
        )
        x0, y0 = float(page_quad[:, 0].min()), float(page_quad[:, 1].min())
        x1, y1 = float(page_quad[:, 0].max()), float(page_quad[:, 1].max())
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        angle = 0.0
        if vertical:
            pad_y = max(2, int(round((x1 - x0) * 0.5)))
            pad_x = max(1, int(round((x1 - x0) * 0.08)))
            left = max(0, int(x0) - pad_x)
            top = max(0, int(y0) - pad_y)
            right = min(width, int(x1) + pad_x)
            bottom = min(height, int(y1) + pad_y)
            if right <= left or bottom <= top:
                continue
            crop = image[top:bottom, left:right]
        else:
            ordered = _order_quad(page_quad)
            angle = float(
                np.degrees(
                    np.arctan2(ordered[1][1] - ordered[0][1], ordered[1][0] - ordered[0][0])
                )
            )
            if abs(angle) > _TILT_LIMIT:
                # 斜排手写体：摆正后再识别，否则整行会被压扁
                crop = _crop_quad(image, page_quad)
            else:
                # 直排行：框已按 seg 量到字形边界，两侧只留一点余量兜底
                row_h = max(4.0, y1 - y0)
                left = max(0, int(round(x0 - row_h * 0.15)))
                right = min(width, int(round(x1 + row_h * 0.15)))
                top = max(0, int(round(y0 - row_h * 0.08)))
                bottom = min(height, int(round(y1 + row_h * 0.08)))
                if right <= left or bottom <= top:
                    continue
                crop = image[top:bottom, left:right]
        if crop is None or crop.size == 0:
            continue
        crops.append(crop)
        boxes.append((x0, y0, x1, y1, vertical, angle))
    texts = _recognize_crops(rec_session, crops, chars)

    lines: list[OcrLine] = []
    for (left, top, right, bottom, vertical, angle), (text, confidence) in zip(boxes, texts):
        if not text:
            continue
        lines.append(
            OcrLine(
                text=text,
                rect=(float(left), float(top), float(right), float(bottom)),
                confidence=confidence,
                vertical=bool(vertical) or (bottom - top) > (right - left) * 2.2,
                group=-1,
                angle=angle,
            )
        )

    bubble_note = "无气泡模型"
    bubbles: list[tuple[float, float, float, float]] = []
    if models.bubble is not None and str(params.get("bubble_group", "on")).lower() != "off":
        try:
            bubble_session, _ = onnx_ocr._session(models.bubble, providers, "bubble")
            bubbles = _bubble_boxes(bubble_session, image)
            _assign_groups(lines, bubbles)
            bubble_note = f"{len(bubbles)} 个气泡"
        except Exception as exc:  # noqa: BLE001
            logger.warning("气泡归组失败，改为按几何位置归组：%s", exc)
            bubble_note = "气泡模型失败"
    _BUBBLE_CACHE[str(image_path)] = list(bubbles)

    label = f"CTD 三段式 + PP-OCRv6 ({device}，{bubble_note})"
    logger.info(
        "CTD 识别 %s：%d 行，耗时 %s（%s，%s）",
        image_path.name,
        len(lines),
        timer.text(),
        device,
        bubble_note,
    )
    return lines, label
