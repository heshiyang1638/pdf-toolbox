"""离线深度学习 OCR 引擎适配层。

- manga-ocr：日语漫画/竖排文字，端到端识别整块气泡
- hayai-ocr：manga-ocr 的加速分支，支持日/中/韩

manga-ocr / hayai-ocr 只做「图 → 文本」，不带检测框，所以这里补一个轻量的
气泡/文本区域检测（OpenCV），把整页切成气泡块再逐块识别。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

from .models import OcrEngineUnavailable, OcrLine
from .model_store import configure_hf_environment, ocr_models_dir


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _require(name: str, package: str, hint: str = "") -> None:
    if _has_module(name):
        return
    raise OcrEngineUnavailable(
        f"缺少 {name}。\n安装命令：pip install {package}"
        + (f"\n{hint}" if hint else "")
    )


def _device(raw: str) -> str:
    """auto → 有 CUDA 就用 CUDA，否则 CPU。"""
    value = (raw or "auto").strip().lower()
    if value in ("cpu", "cuda"):
        return value
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ==================== 区域检测 ====================


def detect_regions(image_path: Path, mode: str = "auto") -> list[tuple[float, float, float, float]]:
    """检测漫画气泡 / 文本区域，返回原图像素坐标。

    mode: auto（先气泡再文本块） / bubble（只找白色气泡） / whole（整页一块）
    """
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise OcrEngineUnavailable(
            "区域检测需要 opencv 与 numpy。安装命令：pip install opencv-python-headless numpy"
        ) from exc

    # Windows 下 cv2.imread 不支持含中文的路径，改为先按字节读取再解码
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise OcrEngineUnavailable("无法读取页面图片")
    height, width = image.shape[:2]
    if mode == "whole":
        return [(0.0, 0.0, float(width), float(height))]
    scale = min(1.0, 2200.0 / max(1, height, width))
    if scale < 1.0:
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    page_area = float(gray.shape[0] * gray.shape[1])

    def _accept(x: int, y: int, w: int, h: int, min_ratio: float, max_ratio: float) -> bool:
        area = float(w * h)
        if area < page_area * 0.0008 or area > page_area * max_ratio:
            return False
        if w < 12 or h < 12:
            return False
        if w / max(1, h) > 14 or h / max(1, w) > 14:
            return False
        roi = gray[y : y + h, x : x + w]
        dark_ratio = float((roi < 110).mean())
        return min_ratio <= dark_ratio <= 0.75

    def _boxes_from_mask(mask, min_ratio: float, max_ratio: float) -> list[tuple[int, int, int, int]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if _accept(x, y, w, h, min_ratio, max_ratio):
                boxes.append((x, y, w, h))
        return boxes

    def _merge(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        merged: list[tuple[int, int, int, int]] = []
        for box in sorted(boxes, key=lambda b: (b[1], b[0])):
            x, y, w, h = box
            for index, (mx, my, mw, mh) in enumerate(merged):
                if (
                    abs(x - mx) <= max(12, w * 0.6)
                    and abs(y - my) <= max(12, h * 0.6)
                    and abs((x + w) - (mx + mw)) <= max(12, w * 0.6)
                ):
                    nx0, ny0 = min(x, mx), min(y, my)
                    nx1, ny1 = max(x + w, mx + mw), max(y + h, my + mh)
                    merged[index] = (nx0, ny0, nx1 - nx0, ny1 - ny0)
                    break
            else:
                merged.append(box)
        return merged

    boxes: list[tuple[int, int, int, int]] = []

    # 1) 白色气泡：从页面四角做泛洪，被黑色描边围住的白色区域就是气泡内部
    try:
        _, bright = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=2)
        flood = bright.copy()
        mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
        for seed in ((0, 0), (flood.shape[1] - 1, 0), (0, flood.shape[0] - 1)):
            if flood[seed[1], seed[0]] == 255:
                cv2.floodFill(flood, mask, seed, 0)
        bubbles = _boxes_from_mask(flood, 0.015, 0.6)
        boxes.extend(bubbles)
    except Exception:
        pass

    # 2) 文本块：自适应阈值 + 形态学连接笔画，覆盖没有气泡边框的旁白/拟声词
    if mode in ("auto", "text") and len(boxes) < 6:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12
        )
        raw = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        seeds: list[tuple[int, int, int, int]] = []
        for contour in raw:
            x, y, w, h = cv2.boundingRect(contour)
            if _accept(x, y, w, h, 0.01, 0.55):
                seeds.append((x, y, w, h))
        if seeds:
            horizontal = cv2.getStructuringElement(
                cv2.MORPH_RECT, (max(9, int(gray.shape[1] * 0.012)), 3)
            )
            vertical = cv2.getStructuringElement(
                cv2.MORPH_RECT, (3, max(9, int(gray.shape[0] * 0.012)))
            )
            joined = cv2.dilate(binary, horizontal, iterations=2)
            joined = cv2.dilate(joined, vertical, iterations=1)
            text_boxes = _boxes_from_mask(joined, 0.01, 0.55)
            boxes.extend(text_boxes or seeds)

    boxes = _merge(boxes)[:160]
    inv = 1.0 / scale
    return [
        (x * inv, y * inv, (x + w) * inv, (y + h) * inv) for x, y, w, h in boxes
    ]


def _crop(image, box, padding_ratio: float = 0.035):
    x0, y0, x1, y1 = box
    pad_x = max(2.0, (x1 - x0) * padding_ratio)
    pad_y = max(2.0, (y1 - y0) * padding_ratio)
    left = max(0, int(x0 - pad_x))
    top = max(0, int(y0 - pad_y))
    right = min(image.width, int(x1 + pad_x))
    bottom = min(image.height, int(y1 + pad_y))
    return image.crop((left, top, right, bottom)), (left, top)


def _bubble_polygon(crop) -> list[tuple[int, int]]:
    """提取气泡「内圈」轮廓（描边里面的区域），用于漫画模式精确覆盖原文。

    做法：取贴边的大连通域（气泡描边）→ 找它的内部空洞轮廓 → 简化成多边形。
    找不到闭合气泡时返回空列表，调用方回退到矩形覆盖。
    """
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return []
    gray = np.asarray(crop.convert("L"))
    height, width = gray.shape
    if height < 24 or width < 24:
        return []
    mask = (gray < 200).astype("uint8")
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    best = None
    best_area = 0.0
    for index, contour in enumerate(contours):
        parent = int(hierarchy[0][index][3])
        if parent < 0:
            continue  # 外轮廓而非气泡内部的空洞
        area = cv2.contourArea(contour)
        if area < height * width * 0.2:
            continue
        px, py, pw, ph = cv2.boundingRect(contours[parent])
        if pw >= width * 0.7 and ph >= height * 0.7 and area > best_area:
            best = contour
            best_area = area
    if best is None:
        return []
    epsilon = max(1.0, 0.002 * (width + height))
    approx = cv2.approxPolyDP(best, epsilon, True)
    return [(int(point[0][0]), int(point[0][1])) for point in approx]


def _ink_rect(crop) -> Optional[tuple[int, int, int, int]]:
    """在裁片里估算「文字」的像素范围。

    manga-ocr / hayai-ocr 只给文本，气泡框是整个气泡；如果直接拿气泡框当重绘区域，
    白底会把气泡描边一起盖住。这里按连通域筛选：丢掉贴边的大块（气泡边框），
    只保留文字笔画，得到真正该被覆盖的区域。
    """
    try:
        import cv2
        import numpy as np
    except Exception:  # noqa: BLE001
        return None
    gray = np.asarray(crop.convert("L"))
    height, width = gray.shape
    if height < 8 or width < 8:
        return None
    mask = (gray < 200).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    min_area = max(8, int(height * width * 0.0003))
    for index in range(1, count):
        x, y, box_w, box_h, area = stats[index]
        if area < min_area:
            continue
        if x <= 1 or y <= 1 or x + box_w >= width - 1 or y + box_h >= height - 1:
            continue  # 贴边 → 气泡描边或裁切边
        if box_w >= width * 0.7 and box_h >= height * 0.7:
            continue  # 几乎铺满整块 → 封闭气泡轮廓
        keep[labels == index] = 1
    ys, xs = np.nonzero(keep)
    if len(xs) < 12:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# ==================== manga-ocr / hayai-ocr ====================


_manga_cache: dict[tuple[str, str], object] = {}
_hayai_cache: dict[tuple[str, str, str], object] = {}


def manga_model_dir() -> Optional[Path]:
    path = ocr_models_dir() / "manga-ocr-base"
    return path if (path / "config.json").exists() else None


def hayai_model_dir() -> Optional[Path]:
    path = ocr_models_dir() / "hayai-ocr-v2"
    return path if (path / "config.json").exists() else None


def _load_manga(model_path: str, device: str):
    key = (model_path, device)
    cached = _manga_cache.get(key)
    if cached is not None:
        return cached
    _require("manga_ocr", "manga-ocr")
    configure_hf_environment()
    from manga_ocr import MangaOcr

    kwargs: dict = {}
    if model_path:
        kwargs["pretrained_model_name_or_path"] = model_path
    if device == "cpu":
        kwargs["force_cpu"] = True
    try:
        engine = MangaOcr(**kwargs)
    except TypeError:
        engine = MangaOcr()
    _manga_cache[key] = engine
    return engine


def _load_hayai(model_path: str, device: str, quantize: str):
    key = (model_path, device, quantize)
    cached = _hayai_cache.get(key)
    if cached is not None:
        return cached
    _require("hayai_ocr", "hayai-ocr", "若镜像没有该包：pip install hayai-ocr -i https://pypi.org/simple")
    configure_hf_environment()
    from hayai_ocr import HayaiOcr

    # compile=True 会在首次识别时触发 torch.compile，Windows 上很慢，这里关掉。
    kwargs: dict = {"compile": False}
    if model_path:
        kwargs["pretrained_model_name_or_path"] = model_path
    if quantize and quantize != "none":
        kwargs["quantize"] = quantize
    if device == "cpu":
        kwargs["force_cpu"] = True
    try:
        engine = HayaiOcr(**kwargs)
    except TypeError:
        kwargs.pop("compile", None)
        engine = HayaiOcr(**kwargs)
    _hayai_cache[key] = engine
    return engine


def _run_image_model(key: str, image_path: Path, ocr_lang: str, params: dict[str, str]):
    if ocr_lang != "ja":
        raise OcrEngineUnavailable("manga-ocr / hayai-ocr 主要针对日文；英文请选 PP-OCRv6 ONNX 或 Tesseract")
    from PIL import Image

    if key == "manga_ocr":
        model_path = params.get("model_dir", "").strip()
        if not model_path:
            local = manga_model_dir()
            model_path = str(local) if local else ""
        engine = _load_manga(model_path, _device(params.get("device", "auto")))
    else:
        model_path = params.get("model_dir", "").strip()
        local = hayai_model_dir()
        if not model_path and local is not None:
            model_path = str(local)
        engine = _load_hayai(
            model_path,
            _device(params.get("device", "auto")),
            params.get("quantize", "none"),
        )

    mode = params.get("detect_mode", "auto")
    boxes = detect_regions(image_path, mode)
    if not boxes:
        raise OcrEngineUnavailable("没有检测到文字区域；可把「检测方式」改成整页，或换用 PP-OCRv6 ONNX")

    image = Image.open(image_path).convert("RGB")
    lines: list[OcrLine] = []
    for box in boxes:
        crop, (offset_x, offset_y) = _crop(image, box)
        if crop.width < 12 or crop.height < 12:
            continue
        # 整页级别的裁片不做气泡轮廓填充，避免把整页内容盖白。
        page_level = crop.width * crop.height > image.width * image.height * 0.6
        try:
            text = engine(crop)
        except Exception:
            continue
        text = str(text or "").strip()
        if not text:
            continue
        ink = _ink_rect(crop)
        if ink is None:
            rect = box
        else:
            rect = (
                offset_x + ink[0],
                offset_y + ink[1],
                offset_x + ink[2],
                offset_y + ink[3],
            )
        polygon = []
        if not page_level:
            polygon = [(offset_x + x, offset_y + y) for x, y in _bubble_polygon(crop)]
        lines.append(OcrLine(text=text, rect=rect, confidence=0.9, polygon=polygon))
    label = "manga-ocr" if key == "manga_ocr" else "Hayai OCR"
    return lines, label


# ==================== 统一入口 ====================


def recognize(key: str, image_path: Path, ocr_lang: str, params: dict[str, str]) -> tuple[list[OcrLine], str]:
    if key in ("manga_ocr", "hayai_ocr"):
        return _run_image_model(key, image_path, ocr_lang, params)
    raise OcrEngineUnavailable(f"未知的离线 OCR 引擎：{key}")


def availability() -> dict[str, tuple[bool, str]]:
    """不导入重型库，只判断是否安装了依赖。"""
    return {
        "manga_ocr": (_has_module("manga_ocr") and _has_module("torch"), "pip install manga-ocr"),
        "hayai_ocr": (_has_module("hayai_ocr") and _has_module("torch"), "pip install hayai-ocr -i https://pypi.org/simple"),
    }
