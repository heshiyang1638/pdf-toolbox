"""在线 OCR 适配层。

两种服务：

1. 百度 OCR：识别精度稳定，返回每行文字的位置，适合中日文扫描件与漫画；
   需要 API Key / Secret Key（百度智能云控制台免费领取）。
2. OpenAI 兼容视觉模型：把整页图片发过去，让模型按 JSON 返回文本行与归一化
   坐标。适合已经部署了多模态大模型的用户，版面框是模型估算的，属于实验功能。
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from .models import OcrEngineUnavailable, OcrError, OcrLine
from .translate import USER_AGENT, _http_post, _http_post_json, _openai_endpoint

_BAIDU_TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
_BAIDU_OCR_URL = "https://aip.baidubce.com/rest/2.0/ocr/v1/general_basic"
_BAIDU_LANG = {"ja": "JAP", "en": "ENG", "zh": "CHN"}

_token_cache: dict[str, tuple[str, float]] = {}
logger = logging.getLogger("pdftool.ocr")


# ==================== 图片预处理 ====================


def _open_image(image_path: Path):
    from PIL import Image

    return Image.open(image_path).convert("RGB")


def _encode_image(
    image_path: Path, max_side: int = 4000, max_bytes: int = 3_800_000
) -> tuple[str, float, float]:
    """压到接口允许的大小，返回 base64 与「原图/发送图」的缩放系数。"""
    image = _open_image(image_path)
    original_w, original_h = image.size
    if max(image.size) > max_side:
        ratio = max_side / max(image.size)
        image = image.resize((int(image.width * ratio), int(image.height * ratio)))
    for quality, divisor in ((90, 1), (82, 1), (75, 1), (82, 2)):
        if divisor > 1:
            image = image.resize((max(1, image.width // divisor), max(1, image.height // divisor)))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        data = buffer.getvalue()
        if len(data) <= max_bytes:
            scale_x = original_w / max(1, image.width)
            scale_y = original_h / max(1, image.height)
            return base64.b64encode(data).decode("ascii"), scale_x, scale_y
    raise OcrEngineUnavailable("页面图片过大，无法压缩到接口限制以内")


# ==================== 百度 OCR ====================


def _baidu_token(api_key: str, secret_key: str) -> str:
    cache_key = f"{api_key}:{secret_key}"
    cached = _token_cache.get(cache_key)
    now = time.time()
    if cached and cached[1] > now:
        return cached[0]
    query = urllib.parse.urlencode(
        {
            "grant_type": "client_credentials",
            "client_id": api_key,
            "client_secret": secret_key,
        }
    )
    request = urllib.request.Request(
        f"{_BAIDU_TOKEN_URL}?{query}", headers={"User-Agent": USER_AGENT}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        raise OcrEngineUnavailable(f"百度 OCR 获取 access_token 失败：{exc}") from exc
    token = str(data.get("access_token") or "")
    if not token:
        detail = data.get("error_description") or data.get("error") or "返回结果中没有 access_token"
        raise OcrEngineUnavailable(f"百度 OCR 鉴权失败：{detail}")
    expires = float(data.get("expires_in") or 2592000)
    _token_cache[cache_key] = (token, now + max(60.0, expires - 300.0))
    return token


def run_baidu_ocr(image_path: Path, ocr_lang: str, params: dict[str, str]) -> tuple[list[OcrLine], str]:
    api_key = params.get("api_key", "").strip()
    secret_key = params.get("secret_key", "").strip()
    if not api_key or not secret_key:
        raise OcrEngineUnavailable("百度 OCR 需要 API Key 与 Secret Key（百度智能云 → 文字识别）")
    language = params.get("language", "").strip().upper() or _BAIDU_LANG.get(ocr_lang, "ENG")
    token = _baidu_token(api_key, secret_key)
    encoded, scale_x, scale_y = _encode_image(image_path)
    payload = urllib.parse.urlencode(
        {
            "image": encoded,
            "language_type": language,
            "detect_direction": "true",
            "probability": "true",
        }
    ).encode()
    try:
        raw = _http_post(f"{_BAIDU_OCR_URL}?access_token={token}", payload, 45)
    except Exception as exc:  # noqa: BLE001
        raise OcrEngineUnavailable(f"百度 OCR 请求失败：{exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OcrEngineUnavailable(f"百度 OCR 返回异常：{raw[:200]}") from exc
    if data.get("error_code"):
        message = str(data.get("error_msg") or data.get("error_code"))
        if data.get("error_code") == 17:
            message += "（今日调用量已用完，可在控制台购买或明天再试）"
        raise OcrEngineUnavailable(f"百度 OCR：{message}")

    lines: list[OcrLine] = []
    for item in data.get("words_result") or []:
        if not isinstance(item, dict):
            continue
        text = re.sub(r"[ \t]+", " ", str(item.get("words") or "")).strip()
        location = item.get("location") or {}
        try:
            x = float(location.get("left", 0)) * scale_x
            y = float(location.get("top", 0)) * scale_y
            w = float(location.get("width", 0)) * scale_x
            h = float(location.get("height", 0)) * scale_y
        except (TypeError, ValueError):
            continue
        if not text or w < 2 or h < 2:
            continue
        confidence = 1.0
        probabilities = item.get("probability") or {}
        if isinstance(probabilities, dict):
            try:
                confidence = float(probabilities.get("average", 1.0))
            except (TypeError, ValueError):
                confidence = 1.0
        lines.append(OcrLine(text=text, rect=(x, y, x + w, y + h), confidence=confidence))
    return lines, f"百度 OCR ({language})"


# ==================== OpenAI 兼容视觉模型 ====================


_VISION_PROMPT = (
    "You are an OCR engine. Read all text in the image and return ONLY a JSON object:\n"
    '{"lines":[{"text":"recognized text","box":[x0,y0,x1,y1]}]}\n'
    "box coordinates are normalized to 0-1000 relative to the image width and height. "
    "Keep the original language, do not translate. One entry per text line. "
    "If there is no text, return {\"lines\":[]}."
)


def _keep_first_bubbles(pairs):
    """解析 JSON 对象时保留第一个非空的 bubbles 数组。

    模型常在完整结果后面补一个 ``"bubbles":[]``（重复键），默认解析会取最后
    一个空数组，整页气泡就被清空了。
    """
    result: dict = {}
    for key, value in pairs:
        if key == "bubbles" and isinstance(value, list):
            existing = result.get("bubbles")
            if not isinstance(existing, list) or (not existing and value):
                result[key] = value
            continue
        result[key] = value
    return result


def _json_loads_object(raw: str) -> dict:
    return json.loads(raw, object_pairs_hook=_keep_first_bubbles)


def _salvage_bubble_objects(raw: str) -> list[dict]:
    """从截断/损坏的 JSON 里救回已经完整的气泡对象。

    模型有时输出到一半就停（最后一个对象没闭合，甚至整个 JSON 没有收尾）。
    这里扫描 ``"bubbles"`` 数组，按字符串/转义/括号层级逐段截取完整对象，
    每个对象单独解析，坏的跳过，好的保留。
    """
    key = raw.find('"bubbles"')
    if key < 0:
        return []
    start = raw.find("[", key)
    if start < 0:
        return []
    items: list[dict] = []
    depth = 0
    in_string = False
    escape = False
    obj_start = -1
    for index in range(start + 1, len(raw)):
        char = raw[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                obj_start = index
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start >= 0:
                    chunk = raw[obj_start : index + 1]
                    try:
                        value = json.loads(chunk, object_pairs_hook=_keep_first_bubbles)
                        if isinstance(value, dict):
                            items.append(value)
                    except json.JSONDecodeError:
                        pass
                    obj_start = -1
        elif char == "]" and depth == 0:
            break
    return items


def _extract_json(raw: str) -> dict:
    raw = str(raw or "").strip()
    raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        value = _json_loads_object(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        pass
    # 模型偶尔会连续输出多个 JSON 对象（{"bubbles":[...]}{"bubbles":[...]}），
    # 或者先写一句解释。raw_decode 只取第一个完整对象，忽略后面的重复内容。
    start = raw.find("{")
    if start >= 0:
        try:
            decoder = json.JSONDecoder(object_pairs_hook=_keep_first_bubbles)
            value, _end = decoder.raw_decode(raw[start:])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            value = _json_loads_object(match.group(0))
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            pass
    salvaged = _salvage_bubble_objects(raw)
    if salvaged:
        logger.warning("视觉模型输出不完整，已恢复 %d 个完整气泡", len(salvaged))
        return {"bubbles": salvaged}
    return {}


def _vision_model_warning(base: str, model: str) -> str:
    """本地 LM Studio 时检查模型是不是视觉模型，返回给用户看的提示。"""
    if not model:
        return ""
    try:
        parts = urllib.parse.urlsplit(base)
        if (parts.hostname or "").lower() not in ("127.0.0.1", "localhost"):
            return ""
        endpoint = f"{parts.scheme}://{parts.netloc}/api/v0/models"
        with urllib.request.urlopen(endpoint, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return ""
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return ""
    entry = next(
        (item for item in entries if str(item.get("id", "")).lower() == model.lower()),
        None,
    )
    if entry is None:
        return ""
    state = str(entry.get("state") or "")
    kind = str(entry.get("type") or "")
    if state and state != "loaded":
        return f"模型 {model} 当前未加载，请先在 LM Studio 里加载一个视觉模型再重试"
    if kind == "llm":
        return (
            f"模型 {model} 是纯文本模型，不能接收整页图片。"
            "「AI 视觉整页」请换用视觉模型（如 qwen2.5-vl-7b-instruct、"
            "google/gemma-4-e4b、qwen/qwen3.5-9b）；"
            "如果只想做文本翻译，请改用「英译中」工作流，OCR 选 PP-OCRv6/CTD，"
            "翻译服务选 OpenAI 兼容并填这个模型。"
        )
    if kind and kind not in ("vlm", "vision"):
        return f"模型 {model} 的类型是 {kind}，不是视觉模型，无法处理整页图片"
    return ""


def _http_post_json_stream(
    url: str, payload: dict, timeout: float, headers: dict[str, str]
) -> tuple[str, bool]:
    """POST 并增量读取 SSE，返回（拼接后的内容, 是否真的走了流式）。

    模型生成一页漫画的 JSON 可能要几分钟：非流式请求要等全部生成完才有数据，
    很容易撞上 socket 超时；流式读取每收到一段就重置等待，慢模型也能正常返回。
    服务端忽略 stream 直接回普通 JSON 时，返回完整响应体并把 streamed 置 False。
    """
    merged = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    merged.update(headers)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=merged, method="POST")
    pieces: list[str] = []
    plain: list[str] = []
    error = ""
    streamed = False
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            raw = exc.read(8192).decode("utf-8", "replace")
            try:
                obj = json.loads(raw)
                err = obj.get("error") if isinstance(obj, dict) else None
                if isinstance(err, dict):
                    detail = str(err.get("message") or err)
                else:
                    detail = str(err or (obj.get("message") if isinstance(obj, dict) else "") or raw)
            except json.JSONDecodeError:
                detail = raw
        except Exception:  # noqa: BLE001
            pass
        detail = re.sub(r"\s+", " ", detail).strip()[:300]
        raise OcrEngineUnavailable(
            f"HTTP {exc.code} {exc.reason}：{detail or '服务端没有返回错误详情'}"
        ) from exc
    with response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line:
                continue
            if not line.startswith("data:"):
                plain.append(line)
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            streamed = True
            if isinstance(chunk.get("error"), dict):
                error = str(chunk["error"].get("message") or chunk["error"])
                continue
            choices = chunk.get("choices") or []
            if not isinstance(choices, list) or not choices:
                continue
            first = choices[0] if isinstance(choices[0], dict) else {}
            delta = first.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            part = delta.get("content")
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, list):
                pieces.extend(
                    str(item.get("text", ""))
                    for item in part
                    if isinstance(item, dict)
                )
    if streamed:
        content = "".join(pieces)
        if not content and error:
            raise OcrEngineUnavailable(error)
        return content, True
    return "\n".join(plain), False


def _extract_json_list(raw: str) -> list:
    """从模型回复里取出 JSON 数组（兼容代码围栏、前后解释和重复输出）。"""
    raw = str(raw or "").strip()
    raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        value = json.loads(raw)
        if isinstance(value, list):
            return value
    except json.JSONDecodeError:
        pass
    start = raw.find("[")
    if start >= 0:
        try:
            value, _end = json.JSONDecoder().raw_decode(raw[start:])
            if isinstance(value, list):
                return value
        except json.JSONDecodeError:
            pass
    match = re.search(r"\[[\s\S]*\]", raw)
    if match:
        try:
            value = json.loads(match.group(0))
            if isinstance(value, list):
                return value
        except json.JSONDecodeError:
            pass
    return []


def _normalized_text(text: str) -> str:
    return re.sub(r"[^\w]+", "", text or "").lower()


def _likely_dialogue(text: str) -> bool:
    """粗略判断一行像台词还是音效：单个全大写短词不补翻译，保留原图。"""
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*", text or "")
    if len(words) >= 2:
        return True
    return any(char.islower() for char in text or "") and len(text or "") > 6


def _fill_missing_translations(
    lines: list[OcrLine], base: str, model: str, api_key: str
) -> None:
    """视觉模型只识别不翻译时，用同一个模型补一次纯文本翻译。

    qwen2.5-vl 在「找气泡 + 长段识别 + 输出 JSON」同时进行时，经常把
    translation 写成空字符串。这里把整页文本按顺序发一次纯文本请求，
    只补像台词的条目；拟声词等短词继续保留原文。
    """
    wanted = [
        not line.translation.strip() and _likely_dialogue(line.text) for line in lines
    ]
    if not any(wanted):
        return
    texts = [line.text for line in lines]
    prompt = (
        "Translate each line of this comic page into Simplified Chinese. "
        "Keep character names consistent across lines. "
        "Sound effects / onomatopoeia (SPLASH, BANG, WHOOSH, KNOCK KNOCK, HA HA) "
        "must be returned unchanged. "
        "Return ONLY a JSON array of strings in the same order, no markdown, "
        f"with exactly {len(texts)} items:\n" + json.dumps(texts, ensure_ascii=False)
    )
    payload: dict = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": min(4096, 200 + 120 * len(texts)),
        "frequency_penalty": 0.2,
        "stream": True,
    }
    if model:
        payload["model"] = model
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        raw, streamed = _http_post_json_stream(_openai_endpoint(base), payload, 180, headers)
    except Exception:  # noqa: BLE001
        return
    if streamed:
        content = raw
    else:
        try:
            obj = json.loads(raw)
            choices = obj.get("choices") or []
            content = (choices[0].get("message") or {}).get("content") if choices else ""
        except (json.JSONDecodeError, AttributeError):
            content = ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
    translations = _extract_json_list(str(content or ""))
    for line, value, want in zip(lines, translations, wanted):
        if not want or not isinstance(value, str):
            continue
        value = value.strip()
        if not value or _normalized_text(value) == _normalized_text(line.text):
            # 空字符串或拟声词原样返回：保持空译文，流水线会保留原图文字
            continue
        line.translation = value


_VISION_BUBBLES: dict[str, list[tuple[float, float, float, float]]] = {}


def take_bubble_boxes(image_path: Path | str):
    """取走视觉页面识别时检测到的气泡框；没跑过气泡检测时返回 None。"""
    return _VISION_BUBBLES.pop(str(image_path), None)


def _merge_lines(lines: list[OcrLine], group: int) -> Optional[OcrLine]:
    from . import text_group

    ordered = [line for line in text_group.reading_order(lines) if line.text.strip()]
    if not ordered:
        return None
    rect = (
        min(line.rect[0] for line in ordered),
        min(line.rect[1] for line in ordered),
        max(line.rect[2] for line in ordered),
        max(line.rect[3] for line in ordered),
    )
    return OcrLine(
        text="\n".join(line.text.strip() for line in ordered),
        rect=rect,
        confidence=min(line.confidence for line in ordered),
        vertical=ordered[0].vertical,
        group=group,
        polygon=list(ordered[0].polygon) if len(ordered) == 1 else [],
        angle=ordered[0].angle,
    )


def _ocr_blocks(
    image_path: Path, ocr_lang: str
) -> tuple[list[OcrLine], list[tuple[float, float, float, float]]]:
    """PP-OCRv6 识别并按「真实气泡 > 几何关系」分块。

    返回（文本块, 气泡框），坐标都是图像像素。气泡框会缓存给管线，
    回填时只铺气泡内部，避免拿视觉模型的错误框整块涂白。
    """
    try:
        from . import onnx_ocr, text_group
    except Exception:  # noqa: BLE001
        return [], []
    try:
        ready, _note = onnx_ocr.availability()
        if not ready:
            return [], []
        raw, _label = onnx_ocr.recognize(image_path, ocr_lang, {})
    except Exception:  # noqa: BLE001
        logger.warning("PP-OCRv6 识别失败", exc_info=True)
        return [], []
    if not raw:
        return [], []
    bubbles: list[tuple[float, float, float, float]] = []
    try:
        from . import ctd_ocr

        bubbles = ctd_ocr.detect_bubbles(image_path)
    except Exception:  # noqa: BLE001
        logger.warning("气泡检测失败，改按几何位置分块", exc_info=True)
    _VISION_BUBBLES[str(image_path)] = list(bubbles)
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
    except Exception:  # noqa: BLE001
        return [], bubbles

    blocks: list[OcrLine] = []
    if bubbles:
        assigned: dict[int, list[OcrLine]] = {}
        outside: list[OcrLine] = []
        for line in raw:
            cx = (line.rect[0] + line.rect[2]) / 2.0
            cy = (line.rect[1] + line.rect[3]) / 2.0
            best = -1
            best_area = float("inf")
            for bubble_index, (x0, y0, x1, y1) in enumerate(bubbles):
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    area = max(1.0, (x1 - x0) * (y1 - y0))
                    if area < best_area:
                        best, best_area = bubble_index, area
            if best >= 0:
                assigned.setdefault(best, []).append(line)
            else:
                outside.append(line)
        for bubble_index in sorted(assigned):
            block = _merge_lines(assigned[bubble_index], bubble_index)
            if block is not None:
                blocks.append(block)
        start = len(blocks)
        for group_index, group in enumerate(
            text_group.group_lines(outside, float(width), float(height), True),
            start=start,
        ):
            block = _merge_lines(group, group_index)
            if block is not None:
                blocks.append(block)
    else:
        for group_index, group in enumerate(
            text_group.group_lines(raw, float(width), float(height), True)
        ):
            block = _merge_lines(group, group_index)
            if block is not None:
                blocks.append(block)
    blocks.sort(key=lambda item: (round(item.rect[1]), item.rect[0]))
    return blocks, bubbles


def _ocr_fallback_lines(image_path: Path, ocr_lang: str) -> list[OcrLine]:
    """视觉模型没给出结果时的本地 OCR 兜底。"""
    blocks, _bubbles = _ocr_blocks(image_path, ocr_lang)
    if blocks:
        logger.warning(
            "视觉模型未返回气泡，已改用 PP-OCRv6 兜底（%d 块）", len(blocks)
        )
    return blocks


def _precise_layout(
    image_path: Path, ocr_lang: str, vision_lines: list[OcrLine]
) -> list[OcrLine]:
    """用本地 OCR + 气泡的精确布局替换视觉模型坐标。

    视觉模型给出的框经常是细长竖条或覆盖整页；这里按真实气泡把 OCR 行分组，
    再用文本相似度把模型译文匹配回来，匹配不上的块由纯文本翻译补译。
    """
    if not vision_lines:
        return []
    blocks, _bubbles = _ocr_blocks(image_path, ocr_lang)
    if not blocks:
        return []
    import difflib

    used: set[int] = set()
    result: list[OcrLine] = []
    for block in blocks:
        normalized = _normalized_text(block.text)
        best_index = -1
        best_score = 0.0
        for index, vision in enumerate(vision_lines):
            if index in used:
                continue
            candidate = _normalized_text(vision.text)
            if not candidate:
                continue
            score = difflib.SequenceMatcher(None, normalized, candidate).ratio()
            if candidate in normalized or normalized in candidate:
                score = max(score, 0.75)
            if score > best_score:
                best_score, best_index = score, index
        if best_index >= 0 and best_score >= 0.42:
            translation = vision_lines[best_index].translation.strip()
            if translation:
                block.translation = translation
                used.add(best_index)
        result.append(block)

    try:
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
    except Exception:  # noqa: BLE001
        return result
    page_area = float(width * height)
    for index, vision in enumerate(vision_lines):
        if index in used or not vision.translation.strip():
            continue
        # 视觉模型多出来的块：只有边框形状合理时才保留，避免竖条/大面积涂白
        box_w = vision.rect[2] - vision.rect[0]
        box_h = vision.rect[3] - vision.rect[1]
        if box_w < 4 or box_h < 4:
            continue
        if box_h > box_w * 3.0 or box_w > box_h * 8.0:
            continue
        if box_w * box_h > page_area * 0.25:
            continue
        normalized = _normalized_text(vision.text)
        if any(
            normalized and normalized in _normalized_text(item.text) for item in result
        ):
            continue
        result.append(vision)
    return result


def run_vision_ocr(image_path: Path, ocr_lang: str, params: dict[str, str]) -> tuple[list[OcrLine], str]:
    base = params.get("api_base", "").strip()
    model = params.get("model", "").strip()
    api_key = params.get("api_key", "").strip()
    if not base:
        raise OcrEngineUnavailable("视觉 OCR 需要填写 OpenAI 兼容接口地址")
    data, _, _ = _encode_image(image_path, max_side=2600, max_bytes=3_500_000)
    prompt = _VISION_PROMPT + (" The text is mainly Japanese." if ocr_lang == "ja" else "")
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{data}", "detail": "high"},
                    },
                ],
            }
        ],
        "temperature": 0.1,
        "stream": False,
    }
    if model:
        payload["model"] = model
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        raw = _http_post_json(_openai_endpoint(base), payload, 90, headers)
    except Exception as exc:  # noqa: BLE001
        raise OcrEngineUnavailable(f"视觉 OCR 请求失败：{exc}") from exc
    try:
        data_obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OcrEngineUnavailable(f"视觉 OCR 返回异常：{raw[:200]}") from exc
    if isinstance(data_obj.get("error"), dict):
        raise OcrEngineUnavailable(str(data_obj["error"].get("message") or data_obj["error"]))
    choices = data_obj.get("choices") or []
    if not choices:
        raise OcrEngineUnavailable("视觉 OCR 没有返回 choices")
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    parsed = _extract_json(str(content or ""))
    items = parsed.get("lines") if isinstance(parsed, dict) else None
    if not isinstance(items, list):
        raise OcrEngineUnavailable("视觉模型没有按约定返回 JSON，可换用百度 OCR 或 PP-OCRv6")

    from PIL import Image

    image = _open_image(image_path)
    width, height = image.size
    lines: list[OcrLine] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        box = item.get("box") or item.get("bbox") or []
        if not text or not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in box[:4])
        except (TypeError, ValueError):
            continue
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
            x0, y0, x1, y1 = x0 * width, y0 * height, x1 * width, y1 * height
        else:
            x0, y0, x1, y1 = x0 * width / 1000, y0 * height / 1000, x1 * width / 1000, y1 * height / 1000
        x0, x1 = sorted((max(0.0, x0), min(float(width), x1)))
        y0, y1 = sorted((max(0.0, y0), min(float(height), y1)))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        lines.append(OcrLine(text=text, rect=(x0, y0, x1, y1), confidence=0.85))
    return lines, "视觉大模型 OCR"


# ==================== AI 视觉整页翻译（找气泡 + 识别 + 翻译） ====================


_VISION_TRANSLATE_PROMPT = (
    "You are a comic/manga translation engine. Look at the whole page image and:\n"
    "1) find every speech bubble, caption box, sign or text block;\n"
    "2) transcribe the original text exactly;\n"
    "3) translate it into Simplified Chinese, using the whole page as context and keeping "
    "character names consistent.\n"
    "Return ONLY a JSON object, no markdown and no explanation:\n"
    '{"bubbles":[{"box":[x0,y0,x1,y1],"polygon":[[x,y],...],'
    '"text":"original text","translation":"中文译文","vertical":false}]}\n'
    "- one entry per bubble/text block (not per line), in reading order;\n"
    "- box / polygon coordinates are normalized to 0-1000 relative to the image;\n"
    "- if the text is vertical (Japanese manga), set vertical to true;\n"
    "- sound effects / onomatopoeia: keep the original text and set translation to \"\";\n"
    "- skip page numbers, logos and watermarks;\n"
    "- if there is no text, return {\"bubbles\":[]}."
)

# 整页视觉方案支持的语言提示；auto 交给模型自己判断原文语言
_VISION_HINTS = {
    "ja": "The text is mainly Japanese.",
    "en": "The text is mainly English.",
    "auto": "Detect the source language automatically; the text may be in any language.",
}


def vision_default_prompt(source_lang: str = "en") -> str:
    """界面里预填的完整提示词（用户可以直接改）。"""
    hint = _VISION_HINTS.get((source_lang or "auto").lower(), _VISION_HINTS["auto"])
    return f"{_VISION_TRANSLATE_PROMPT} {hint}"


def run_vision_translate(
    image_path: Path, ocr_lang: str, params: dict[str, str]
) -> tuple[list[OcrLine], str]:
    """整页图片发给视觉大模型：一次完成找气泡、识别文字、翻译。

    模型按 0-1000 归一化坐标返回气泡框和译文，这里换算回页面像素坐标；
    译文挂在 OcrLine.translation 上，流水线会跳过单独的翻译请求。
    """
    base = params.get("api_base", "").strip()
    model = params.get("model", "").strip()
    api_key = params.get("api_key", "").strip()
    if not base:
        raise OcrEngineUnavailable("AI 视觉整页翻译需要填写 OpenAI 兼容接口地址")
    warning = _vision_model_warning(base, model)
    if warning:
        # 模型类型/加载状态属于配置错误：直接中止，不按单页故障重试
        raise OcrError(warning)

    data, _, _ = _encode_image(image_path, max_side=2000, max_bytes=4_000_000)
    source = str(params.get("source_lang") or ocr_lang or "auto").lower()
    if source not in _VISION_HINTS:
        source = "auto"
    custom_prompt = str(params.get("prompt", "")).strip()
    base_prompt = custom_prompt or vision_default_prompt(source)
    extra_prompt = str(params.get("prompt_extra", "")).strip()
    if extra_prompt:
        base_prompt += "\nAdditional requirements (follow them when translating):\n" + extra_prompt
    # 固定追加，用户自定义提示词时也生效：qwen2.5-vl 曾在同一气泡上循环输出，
    # 明确要求「每个气泡只列一次」能明显降低重复概率
    base_prompt += "\nEach bubble must appear exactly once; never repeat the same bubble or JSON entry."

    from PIL import Image

    image = _open_image(image_path)
    width, height = image.size

    def _to_pixels(values) -> tuple[float, float]:
        try:
            x, y = float(values[0]), float(values[1])
        except (TypeError, ValueError, IndexError):
            return 0.0, 0.0
        if max(abs(x), abs(y)) <= 1.0:
            return x * width, y * height
        return x * width / 1000.0, y * height / 1000.0

    def _ask(extra: str = "") -> tuple[list, bool]:
        """返回（气泡列表, 是否拿到约定的 JSON）。

        空数组是合法结果（封面、纯图页没有文字），不能当成模型失败；
        只有连 JSON 都解析不出来时才需要重试。
        """
        payload: dict = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{base_prompt}{extra}"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{data}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
            # 本地视觉模型偶尔会在同一个气泡上反复输出（实测 DIRECT EDITION
            # 被循环了上千个 token），加一点重复惩罚；服务端不支持时会忽略。
            "frequency_penalty": 0.4,
            "presence_penalty": 0.2,
            "stream": True,
        }
        if model:
            payload["model"] = model
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            raw, streamed = _http_post_json_stream(
                _openai_endpoint(base), payload, 300, headers
            )
        except OcrEngineUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            reason = str(exc)
            if "timed out" in reason.lower() or isinstance(exc, TimeoutError):
                raise OcrEngineUnavailable(
                    "AI 视觉模型响应超时：本地模型推理过慢，或输出陷入重复。"
                    "可以换更小的视觉模型、降低渲染 DPI，或在 LM Studio 重新加载模型后重试"
                ) from exc
            raise OcrEngineUnavailable(f"AI 视觉整页翻译请求失败：{reason}") from exc
        if streamed:
            # 流式读取拼出来的就是模型正文，不需要再套一层 choices
            content = raw
        else:
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise OcrEngineUnavailable(f"AI 视觉整页翻译返回异常：{raw[:200]}") from exc
            if isinstance(obj.get("error"), dict):
                raise OcrEngineUnavailable(str(obj["error"].get("message") or obj["error"]))
            choices = obj.get("choices") or []
            if not choices:
                raise OcrEngineUnavailable("AI 视觉整页翻译没有返回 choices")
            content = (choices[0].get("message") or {}).get("content")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
        parsed = _extract_json(str(content or ""))
        items = parsed.get("bubbles") if isinstance(parsed, dict) else None
        if isinstance(items, list):
            return items, True
        return [], False

    items, valid = _ask()
    if not valid:
        # 模型偶尔会带一句解释或代码围栏；再要求一次纯 JSON
        items, valid = _ask("\nOutput the JSON object only. Do not wrap it in markdown.")
    if not valid or not items:
        # 视觉模型没给出可用气泡时，用本地 PP-OCRv6 补一次；
        # 只有 OCR 也找不到文字，才按空白页处理或报错
        fallback = _ocr_fallback_lines(image_path, ocr_lang)
        if fallback:
            _fill_missing_translations(fallback, base, model, api_key)
            return fallback, "PP-OCRv6 兜底（视觉无结果）"
    if not valid:
        raise OcrEngineUnavailable(
            "AI 视觉整页翻译没有返回可解析的气泡 JSON，PP-OCRv6 兜底也没有识别到文字；"
            "可换用 CTD，或换个视觉模型重试"
        )
    if not items:
        # 封面、纯图页确实可能没有文字：按正常空结果处理，流水线会跳过本页
        return [], "AI 视觉整页（识别+翻译）"

    lines: list[OcrLine] = []
    seen: set[tuple[str, int, int, int, int]] = set()
    # 模型陷入重复时会连续输出同一个气泡：按「文本 + 粗略位置」去重，
    # 顺带限制单页条目数，避免把几百个重叠块带进排版阶段
    for index, item in enumerate(items[:160]):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        box = item.get("box") or item.get("bbox") or []
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            raw_box = [float(v) for v in box[:4]]
        except (TypeError, ValueError):
            continue
        if max(abs(v) for v in raw_box) <= 1.0:
            x0, y0, x1, y1 = (
                raw_box[0] * width,
                raw_box[1] * height,
                raw_box[2] * width,
                raw_box[3] * height,
            )
        else:
            x0, y0, x1, y1 = (
                raw_box[0] * width / 1000.0,
                raw_box[1] * height / 1000.0,
                raw_box[2] * width / 1000.0,
                raw_box[3] * height / 1000.0,
            )
        x0, x1 = sorted((max(0.0, x0), min(float(width), x1)))
        y0, y1 = sorted((max(0.0, y0), min(float(height), y1)))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        dedupe_key = (
            re.sub(r"\s+", " ", text).strip().lower(),
            round(x0 / 10),
            round(y0 / 10),
            round(x1 / 10),
            round(y1 / 10),
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        polygon: list[tuple[float, float]] = []
        raw_polygon = item.get("polygon") or item.get("points") or []
        if isinstance(raw_polygon, list) and len(raw_polygon) >= 3:
            for point in raw_polygon:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    polygon.append(_to_pixels(point[:2]))
        translation = str(item.get("translation") or "").strip()
        translation = re.sub(r"^(译文|翻译)\s*[:：]\s*", "", translation)
        line = OcrLine(
            text=text,
            rect=(x0, y0, x1, y1),
            confidence=0.85,
            vertical=bool(item.get("vertical")),
            group=index,
            polygon=polygon,
        )
        line.translation = translation
        lines.append(line)
    # 视觉模型给的框经常不可靠（细长竖条、覆盖整页）：用本地 OCR 的精确
    # 文本块替换坐标，视觉模型只保留译文
    precise = _precise_layout(image_path, ocr_lang, lines)
    if precise:
        lines = precise
    if lines:
        # 整页视觉请求有时只肯识别、不肯翻译：用同一个模型补一次纯文本翻译
        _fill_missing_translations(lines, base, model, api_key)
    if not lines:
        fallback = _ocr_fallback_lines(image_path, ocr_lang)
        if fallback:
            _fill_missing_translations(fallback, base, model, api_key)
            return fallback, "PP-OCRv6 兜底（视觉无结果）"
        raise OcrEngineUnavailable("AI 视觉整页翻译返回的气泡框都无效，请换一个模型重试")
    label = "AI 视觉整页（识别+翻译，OCR 定位）" if precise else "AI 视觉整页（识别+翻译）"
    return lines, label


def recognize(key: str, image_path: Path, ocr_lang: str, params: dict[str, str]) -> tuple[list[OcrLine], str]:
    if key == "baidu":
        return run_baidu_ocr(image_path, ocr_lang, params)
    if key == "openai_vision":
        return run_vision_ocr(image_path, ocr_lang, params)
    if key == "vision_llm":
        return run_vision_translate(image_path, ocr_lang, params)
    raise OcrEngineUnavailable(f"未知的在线 OCR 引擎：{key}")
