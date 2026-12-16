"""PP-OCRv6 ONNX 引擎：只依赖 onnxruntime + opencv，不需要安装 paddleocr。

模型（统一放在 models/PP-OCRv6 文件夹里）：
- PP-OCRv6_det_medium.onnx  文本检测（DB，单通道概率图）
- PP-OCRv6_rec_medium.onnx  文本识别（CTC，48 像素高）
- ppocrv6_dict.txt          识别字典（随安装包内置，模型的 metadata 里也带了一份）

与 PaddleOCR 包相比少装了 paddlepaddle 一整套运行时；设备可选 CPU / CUDA，
装了 onnxruntime-gpu（CUDA 12 或 CUDA 13）且系统有对应 CUDA + cuDNN 9 时自动走显卡。
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Optional

from ..core.logging_setup import Timer
from .model_store import models_root
from .models import OcrEngineUnavailable, OcrLine

logger = logging.getLogger("pdftool.ocr")

_DET_NAME = "PP-OCRv6_det_medium.onnx"
_REC_NAME = "PP-OCRv6_rec_medium.onnx"
_DICT_NAME = "ppocrv6_dict.txt"
_DET_LIMIT = 960
_DET_THRESHOLD = 0.3
_BOX_THRESHOLD = 0.55
_UNCLIP_RATIO = 1.5

_sessions: dict[tuple[str, str, str], object] = {}


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def standard_dir() -> Path:
    """模型的标准存放位置：<应用目录>/models/PP-OCRv6。"""
    return models_root() / "PP-OCRv6"


def candidate_dirs() -> list[Path]:
    dirs = [standard_dir()]
    # 旧版本的存放位置，只做兼容，不再出现在界面提示里
    app = _app_dir()
    dirs += [
        app / "PP-OCRv6",
        app / "models" / "onnx" / "ppocrv6",
        app / "models" / "ocr" / "ppocrv6",
    ]
    return dirs


def find_models(model_dir: str = "") -> Optional[tuple[Path, Path, Path]]:
    """返回（检测模型, 识别模型, 字典）；缺任何一个都返回 None。"""
    folders = [Path(model_dir)] if model_dir.strip() else candidate_dirs()
    for folder in folders:
        det = folder / _DET_NAME
        rec = folder / _REC_NAME
        if det.exists() and rec.exists():
            dictionary = folder / _DICT_NAME
            return det, rec, dictionary
    return None


def missing_in(folder: Path) -> list[str]:
    """列出目录里缺少的模型文件；有 ``.part`` 时注明下载未完成。"""
    missing: list[str] = []
    for name in (_DET_NAME, _REC_NAME):
        path = folder / name
        if path.exists():
            continue
        suffix = "（下载未完成）" if path.with_name(path.name + ".part").exists() else ""
        missing.append(name + suffix)
    return missing


def availability() -> tuple[bool, str]:
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False, "缺少 ONNX Runtime。请在「模型与依赖 → 运行依赖」里按推荐下载 CPU 版或 GPU 版"
    models = find_models()
    if models is None:
        absent = missing_in(standard_dir())
        return False, f"PP-OCRv6 识别模型未就绪：缺少 {'、'.join(absent)}，请放到 {standard_dir()}"
    return True, f"模型目录：{models[0].parent}"


def reset_cache() -> None:
    """清空已加载的推理会话，下次识别时重新读盘上的模型文件。"""
    _sessions.clear()


def _device(requested: str) -> tuple[str, list[str]]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    want = (requested or "auto").strip().lower()
    if want == "cpu":
        return "CPU", ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return "CUDA", ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return "CPU", ["CPUExecutionProvider"]


def _session(path: Path, providers: list[str], key: str) -> tuple[object, str]:
    cache_key = (str(path), providers[0], key)
    cached = _sessions.get(cache_key)
    if cached is not None:
        return cached
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    try:
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    except Exception:
        # 显卡驱动/CUDA 版本不匹配时退回 CPU，至少还能用
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    # 显卡版 onnxruntime 找不到 CUDA/cuDNN 时不会报错，而是静默只用 CPU，
    # 所以实际设备要以 session 真正挂上的 provider 为准
    used = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
    _sessions[cache_key] = (session, used)
    if used == "CUDAExecutionProvider":
        logger.info("ONNX 模型 %s 使用 CUDA 加速", path.name)
    else:
        logger.info("ONNX 模型 %s 使用 CPU 推理", path.name)
        if providers[0] == "CUDAExecutionProvider":
            logger.warning(
                "%s 没能启用 CUDA，已回退 CPU；请检查 CUDA 12/13 与 cuDNN 9 是否与运行库版本匹配",
                path.name,
            )
    return session, used


def _load_chars(rec_path: Path, dict_path: Path, classes: int) -> list[str]:
    lines: list[str] = []
    if dict_path.exists():
        lines = dict_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    chars = ["blank"] + lines + [" "]
    if len(chars) == classes:
        return chars
    # 字典和模型对不上时，用模型 metadata 里的字符表
    try:
        import onnxruntime as ort

        meta = ort.InferenceSession(str(rec_path), providers=["CPUExecutionProvider"])
        raw = meta.get_modelmeta().custom_metadata_map.get("character", "")
        embedded = raw.splitlines()
        candidate = ["blank"] + embedded + [" "]
        if len(candidate) == classes:
            return candidate
    except Exception:
        pass
    return chars


def _oriented_quad(contour, scale_x: float, scale_y: float):
    """检测轮廓的最小外接矩形（缩放回原图像素坐标），并给出长边倾角。

    拟声词 SPLASH、斜排标题的检测框是轴对齐的，框会比字形大很多；有了这个
    四边形，回填时就能只盖住斜着的那一条，而不是连旁边的人物一起涂白。
    """
    import cv2

    (cx, cy), (box_w, box_h), rotation = cv2.minAreaRect(contour)
    if box_w < 6 or box_h < 4:
        return [], 0.0
    points = [
        (float(px) * scale_x, float(py) * scale_y)
        for px, py in cv2.boxPoints(((cx, cy), (box_w, box_h), rotation))
    ]
    # 长边方向就是文字行的方向；角度按图像坐标（y 向下）取，向右下为正值
    edges = []
    for index in range(4):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % 4]
        edges.append((math.hypot(x1 - x0, y1 - y0), x1 - x0, y1 - y0))
    length, dx, dy = max(edges)
    if length < 6:
        return [], 0.0
    angle = math.degrees(math.atan2(dy, dx))
    while angle <= -90.0:
        angle += 180.0
    while angle > 90.0:
        angle -= 180.0
    return points, angle


def _detect(session, image, limit: int):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    ratio = min(1.0, limit / max(height, width))
    resized_h = max(32, int(round(height * ratio / 32) * 32))
    resized_w = max(32, int(round(width * ratio / 32) * 32))
    small = cv2.resize(image, (resized_w, resized_h))
    data = small.astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], "float32")
    std = np.array([0.229, 0.224, 0.225], "float32")
    data = (data - mean) / std
    data = np.ascontiguousarray(data.transpose(2, 0, 1)[None])
    prob = session.run(None, {session.get_inputs()[0].name: data})[0][0][0]

    mask = (prob > _DET_THRESHOLD).astype("uint8")
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scale_x, scale_y = width / resized_w, height / resized_h
    boxes: list[tuple[tuple[int, int, int, int], list[tuple[float, float]], float]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 6:
            continue
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if box_w < 3 or box_h < 2:
            continue
        perimeter = cv2.arcLength(contour, True)
        grow = area * _UNCLIP_RATIO / max(1.0, perimeter)
        x0 = max(0, int((x - grow) * scale_x))
        y0 = max(0, int((y - grow) * scale_y))
        x1 = min(width, int((x + box_w + grow) * scale_x))
        y1 = min(height, int((y + box_h + grow) * scale_y))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        roi = prob[y : y + box_h, x : x + box_w]
        if roi.size and float(roi.mean()) < _BOX_THRESHOLD:
            continue
        quad, angle = _oriented_quad(contour, scale_x, scale_y)
        boxes.append(((x0, y0, x1, y1), quad, angle))
    boxes.sort(key=lambda item: (item[0][1], item[0][0]))
    return boxes


def _decode(sequence, chars: list[str]) -> tuple[str, float]:
    text = ""
    last = -1
    scores: list[float] = []
    for index, score in sequence:
        index = int(index)
        if index != 0 and index != last and index < len(chars):
            text += chars[index]
            scores.append(float(score))
        last = index
    confidence = sum(scores) / len(scores) if scores else 0.0
    return text.strip(), confidence


def _recognize_boxes(session, image, boxes, chars: list[str], batch_size: int = 8):
    import cv2
    import numpy as np

    results: list[tuple[str, float]] = [("", 0.0)] * len(boxes)
    # 按宽度排序再分批：一批里宽度接近，补零少，识别快很多
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][2] - boxes[i][0])
    for start in range(0, len(order), batch_size):
        indexes = order[start : start + batch_size]
        chunk = [boxes[i] for i in indexes]
        arrays = []
        for x0, y0, x1, y1 in chunk:
            crop = image[y0:y1, x0:x1]
            if crop.size == 0:
                arrays.append(None)
                continue
            crop_h, crop_w = crop.shape[:2]
            target_w = max(8, min(2000, int(round(crop_w * 48.0 / max(1, crop_h)))))
            resized = cv2.resize(crop, (target_w, 48), interpolation=cv2.INTER_CUBIC)
            data = (resized.astype("float32") / 255.0 - 0.5) / 0.5
            arrays.append(data.transpose(2, 0, 1))
        valid = [array for array in arrays if array is not None]
        if not valid:
            continue
        max_width = max(array.shape[2] for array in valid)
        batch = np.zeros((len(valid), 3, 48, max_width), "float32")
        for index, array in enumerate(valid):
            batch[index, :, :, : array.shape[2]] = array
        outputs = session.run(None, {session.get_inputs()[0].name: batch})[0]
        decoded = [
            _decode([(row.argmax(), row.max()) for row in output], chars) for output in outputs
        ]
        iterator = iter(decoded)
        for position, array in enumerate(arrays):
            if array is not None:
                results[indexes[position]] = next(iterator)
    return results


def _save_debug(image, found, texts, path: Path) -> None:
    """把检测框和识别文字画在页面图上，方便直接检查 OCR 效果。"""
    try:
        import cv2
        import numpy as np

        path.parent.mkdir(parents=True, exist_ok=True)
        canvas = image.copy()
        height, width = canvas.shape[:2]
        thickness = max(2, width // 700)
        for box, quad, _angle in found:
            corners = quad if len(quad) == 4 else [
                (box[0], box[1]),
                (box[2], box[1]),
                (box[2], box[3]),
                (box[0], box[3]),
            ]
            points = np.array(
                [[int(round(x)), int(round(y))] for x, y in corners], dtype=np.int32
            )
            cv2.polylines(canvas, [points], True, (0, 0, 255), thickness, cv2.LINE_AA)
        # cv2.putText 画不了中文，识别结果用 PIL 叠加；PIL 也负责写盘，
        # 因为 cv2.imwrite 在 Windows 上写不了「OCR识别测试图」这种中文路径
        try:
            from PIL import Image, ImageDraw, ImageFont

            pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            size = max(18, min(44, width // 70))
            try:
                font = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", size)
            except Exception:
                font = ImageFont.load_default()
            for (box, _quad, _angle), (text, confidence) in zip(found, texts):
                if not text:
                    continue
                label = text.replace("\n", " ")[:24]
                if confidence:
                    label = f"{label} {confidence:.2f}"
                draw.text(
                    (box[0], max(0.0, box[1] - size - 2)),
                    label,
                    fill=(0, 140, 0),
                    font=font,
                )
            pil.save(str(path))
        except Exception:
            # 没有 Pillow 时退回 OpenCV：先编码成 PNG，再按字节写盘
            ok, buffer = cv2.imencode(".png", canvas)
            if not ok:
                raise OSError("PNG 编码失败")
            path.write_bytes(buffer.tobytes())
        logger.info("OCR 检测效果图已保存：%s", path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("保存 OCR 检测效果图失败：%s", exc)


def recognize(
    image_path: Path, ocr_lang: str, params: dict[str, str] | None = None
) -> tuple[list[OcrLine], str]:
    params = params or {}
    custom_dir = str(params.get("model_dir", "")).strip()
    models = find_models(custom_dir)
    if models is None:
        folder = Path(custom_dir) if custom_dir else standard_dir()
        raise OcrEngineUnavailable(
            f"PP-OCRv6 识别模型未就绪：缺少 {'、'.join(missing_in(folder))}，目录：{folder}"
        )
    det_path, rec_path, dict_path = models
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        raise OcrEngineUnavailable("ONNX 识别需要 opencv-python") from exc

    timer = Timer()
    device, providers = _device(str(params.get("device", "auto")))
    det, det_provider = _session(det_path, providers, "det")
    rec, rec_provider = _session(rec_path, providers, "rec")
    if "CUDAExecutionProvider" not in (det_provider, rec_provider):
        # 显卡版 onnxruntime 在没装 CUDA/cuDNN 的电脑上会静默退回 CPU，标签要跟着改
        device = "CPU"
    chars = _load_chars(rec_path, dict_path, int(rec.get_outputs()[0].shape[-1]))

    # cv2.imread 在 Windows 上无法读取含中文的路径（临时目录常带中文用户名），
    # 先读出字节再解码，兼容任意路径
    import numpy as np

    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise OcrEngineUnavailable("无法读取页面图片")
    limit = int(params.get("det_limit", "") or _DET_LIMIT)
    found = _detect(det, image, max(320, limit))
    boxes = [item[0] for item in found]
    texts = _recognize_boxes(rec, image, boxes, chars)

    lines: list[OcrLine] = []
    for (box, quad, angle), (text, confidence) in zip(found, texts):
        x0, y0, x1, y1 = box
        if not text:
            continue
        # 封面/版权页边上的竖排数字（条码、价格条）会被检成又窄又高的框，
        # 高度当成字号后阈值大得离谱，会把标题、按钮连成一块；这里按竖排处理，
        # 让聚类时与横排文字分开。
        # 单个字符也一样：封面上被竖排版权字干扰检出的「2」是 7×380 的长条，
        # 按横排参与聚类会把整块标题的区域拉到半页高。
        vertical = (y1 - y0) > (x1 - x0) * (3.0 if len(text) < 2 else 2.2)
        # 只对明显倾斜的横排文字记录四边形与角度：接近水平的框用矩形就够，
        # 而竖排/接近竖排的字不能整体旋转 90 度，否则译文会变成躺着的一列
        tilted = 5.0 <= abs(angle) <= 75.0 and not vertical and len(quad) == 4
        lines.append(
            OcrLine(
                text=text,
                rect=(float(x0), float(y0), float(x1), float(y1)),
                confidence=confidence,
                vertical=vertical,
                group=-1,
                polygon=quad if tilted else [],
                angle=angle if tilted else 0.0,
            )
        )
    label = f"PP-OCRv6 ONNX ({device})"
    debug_path = str(params.get("debug_path", "")).strip()
    if debug_path:
        _save_debug(image, found, texts, Path(debug_path))
    logger.info(
        "PP-OCRv6 识别 %s：%d 行，耗时 %s（%s）",
        image_path.name,
        len(lines),
        timer.text(),
        device,
    )
    return lines, label
