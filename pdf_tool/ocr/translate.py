"""翻译层：在线服务 + 本地大模型 + 本地 CTranslate2 模型。

在线部分只用标准库 urllib，不引入额外依赖：
- mymemory：免费、免密钥，本机实测可用。单次请求有长度限制，必须分块。
- google：谷歌网页版免费端点，免密钥；部分网络环境下不可达。
- deepl：质量最好，但需要 API Key（免费版端点 api-free.deepl.com）。
- libretranslate：开源自建服务，可以填自己的地址与 API Key。

本地部分按需加载：
- openai / sakura：任何 OpenAI 兼容接口（LM Studio、Ollama、vLLM、one-api…）。
  Sakura 只是预设了提示词与默认地址，仍然走同一个实现。
- ct2：CTranslate2 加载 OPUS-MT / M2M100 / NLLB，完全离线。
"""

from __future__ import annotations

import html
import json
import logging
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from ..core.logging_setup import Timer
from . import prompts as prompt_presets
from .models import TranslationFailed

logger = logging.getLogger("pdftool.ocr")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

PROVIDER_AUTO = "auto"
PROVIDER_ONLINE = "online"
ONLINE_SERVICES = ("google", "mymemory", "deepl")
PROVIDER_ONLINE_DEFAULT = "mymemory"


def resolve_online_service(service: str) -> str:
    """「在线翻译」下选的子服务；非法值退回默认的 MyMemory。"""
    value = (service or "").strip().lower()
    return value if value in ONLINE_SERVICES else PROVIDER_ONLINE_DEFAULT


@dataclass(frozen=True)
class Field:
    """翻译服务的可配置项，UI 按这个描述自动生成输入控件。"""

    key: str
    label: str
    placeholder: str = ""
    kind: str = "text"  # text / password / combo / folder / int / float / multiline / model
    default: str = ""
    options: tuple[tuple[str, str], ...] = ()
    tooltip: str = ""


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    note: str
    fields: tuple[Field, ...] = ()
    needs_key: bool = False
    needs_url: bool = False
    kind: str = "remote"  # remote / local
    hidden: bool = False  # 只作为「在线翻译」的下级选项，不单独出现在下拉框里


_LLM_FIELDS: tuple[Field, ...] = (
    Field(
        "api_base",
        "服务地址",
        "http://127.0.0.1:1234/v1",
        default="http://127.0.0.1:1234/v1",
        tooltip="LM Studio 默认 http://127.0.0.1:1234/v1；Ollama 默认 http://127.0.0.1:11434/v1",
    ),
    Field("model", "模型名", "留空则由服务端选择", tooltip="例如 qwen2.5-7b-instruct、sakura-7b"),
    Field("api_key", "API Key", "本地服务通常可留空", kind="password"),
    Field(
        "temperature",
        "温度",
        "0.2",
        kind="float",
        default="0.2",
        tooltip=(
            "控制输出的随机性：0 = 每次结果最稳定、可复现；数值越大越发散、越有创造性，"
            "也更容易漏译、改写或加戏。翻译建议 0.1 ~ 0.3，0 最保险。"
        ),
    ),
)

PROVIDERS: dict[str, Provider] = {
    PROVIDER_AUTO: Provider(
        "auto",
        "自动选择（推荐）",
        "先试谷歌，不通就换 MyMemory；在线都不通时自动改用本地模型（离线可用）",
    ),
    PROVIDER_ONLINE: Provider(
        PROVIDER_ONLINE,
        "在线翻译（谷歌 / MyMemory / DeepL）",
        "三个在线机器翻译服务合在一处，先选「具体服务」再填参数；"
        "谷歌、MyMemory 免密钥，DeepL 译文质量最好但需要 API Key。",
        fields=(
            Field(
                "service",
                "具体服务",
                "mymemory",
                kind="combo",
                default=PROVIDER_ONLINE_DEFAULT,
                options=(
                    ("google", "谷歌翻译（免密钥）"),
                    ("mymemory", "MyMemory（免密钥）"),
                    ("deepl", "DeepL（需密钥）"),
                ),
                tooltip="谷歌质量稳定但部分网络不可达；MyMemory 国内一般可直连；DeepL 需要 API Key",
            ),
            Field(
                "api_key",
                "DeepL API Key",
                "只在选 DeepL 时填写",
                kind="password",
            ),
        ),
    ),
    "google": Provider("google", "谷歌翻译（免密钥）", "质量稳定，但部分网络环境下无法访问", hidden=True),
    "mymemory": Provider(
        "mymemory", "MyMemory（免密钥）", "免费公共接口，长文本自动分块，适合国情网络", hidden=True
    ),
    "deepl": Provider(
        "deepl",
        "DeepL（需密钥）",
        "译文质量最好，需要填写 DeepL API Key",
        fields=(Field("api_key", "API Key", "DeepL API Key", kind="password"),),
        needs_key=True,
        hidden=True,
    ),
    "libretranslate": Provider(
        "libretranslate",
        "LibreTranslate（可自建）",
        "开源服务，可填自己的地址；公共实例多半要密钥",
        fields=(
            Field("api_base", "服务地址", "https://libretranslate.com", kind="text"),
            Field("api_key", "API Key", "可留空", kind="password"),
        ),
        needs_url=True,
    ),
    "openai": Provider(
        "openai",
        "AI 大模型 / OpenAI 兼容 API（可在线）",
        "LM Studio、Ollama、vLLM、one-api 或在线 OpenAI 兼容接口；支持提示词和整页上下文",
        fields=_LLM_FIELDS,
        kind="local",
    ),
    "sakura": Provider(
        "sakura",
        "Sakura 轻小说模型（日→中）",
        "专为日系 ACG 文本微调；默认连 LM Studio 的本地服务，提示词已内置",
        fields=_LLM_FIELDS,
        kind="local",
    ),
    "ct2": Provider(
        "ct2",
        "CTranslate2 本地模型（离线）",
        "加载已下载的 OPUS-MT / M2M100 / NLLB，完全离线",
        fields=(
            Field("model_dir", "本地模型", "选择已下载的模型", kind="model"),
            Field(
                "device",
                "设备",
                "cpu",
                kind="combo",
                default="cpu",
                options=(("cpu", "CPU"), ("cuda", "CUDA 显卡")),
            ),
            Field(
                "compute_type",
                "计算精度",
                "int8",
                kind="combo",
                default="int8",
                options=(("int8", "int8（最快）"), ("int8_float32", "int8_float32"), ("float32", "float32")),
            ),
            Field("threads", "线程数", "0 = 自动", kind="int", default="0"),
        ),
        kind="local",
    ),
}


def provider_label(key: str) -> str:
    provider = PROVIDERS.get(key)
    return provider.label if provider else key


# 每个服务的单次请求安全长度（字符）
_CHUNK_LIMIT = {
    "mymemory": 450,
    "google": 1600,
    "deepl": 4000,
    "libretranslate": 1600,
    "openai": 1200,
    "sakura": 1000,
    "ct2": 400,
}

_SENTENCE_RE = re.compile(r"(?<=[.!?。！？；;])\s+|[\r\n]+")
_LETTER_RE = re.compile(r"[A-Za-z\u00c0-\u024f\u3040-\u30ff\u4e00-\u9fff]")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_source_to_pair = {"en": "en", "ja": "ja"}
_source_to_deepl = {"en": "EN", "ja": "JA"}
_source_to_libre = {"en": "en", "ja": "ja"}

_MARIAN = {"en": "Helsinki-NLP/opus-mt-en-zh", "ja": "Helsinki-NLP/opus-mt-ja-zh"}
_NLLB_SRC = {"en": "eng_Latn", "ja": "jpn_Jpan"}
_NLLB_TGT = "zho_Hans"


def _system_prompt(source_lang: str) -> str:
    """内置提示词放在 prompts.json 里，方便查看和修改。"""
    return prompt_presets.default_prompt(source_lang)


# ==================== 分块 ====================


def _split_long(piece: str, limit: int) -> list[str]:
    """把超长片段按空格（没有空格就硬切）拆到 limit 以内。"""
    out: list[str] = []
    while len(piece) > limit:
        cut = piece.rfind(" ", 0, limit)
        if cut <= limit // 3:
            cut = limit
        out.append(piece[:cut])
        piece = piece[cut:]
    if piece:
        out.append(piece)
    return out


def split_text(text: str, limit: int) -> list[str]:
    """按段落 / 句子切块，保证每块不超过 limit 个字符。"""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    for paragraph in paragraphs or [text.strip()]:
        if len(paragraph) <= limit:
            chunks.append(paragraph)
            continue
        current = ""
        for piece in _SENTENCE_RE.split(paragraph):
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) > limit:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long(piece, limit))
                continue
            if len(current) + len(piece) + 1 > limit:
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
        if current:
            chunks.append(current)
    return [c for c in chunks if c]


def normalize_source(text: str, source_lang: str) -> str:
    """漫画气泡里经常是硬换行：日文直接连成一句，英文用空格连接。

    英文行尾的连字符是断词（``inter-\\nnet``），拼回去时去掉连字符；
    其余换行按空格连接。
    """
    text = text.replace("\u00ad", "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if source_lang == "ja":
        return "".join(lines)
    merged: list[str] = []
    for line in lines:
        if merged and merged[-1].endswith("-") and len(merged[-1]) > 1:
            merged[-1] = merged[-1][:-1] + line
        else:
            merged.append(line)
    return " ".join(merged)


_MARK_ONLY = re.compile(r"^(?:TM|\(TM\)|R|C|®|©|™|\(R\)|\(C\))$", re.IGNORECASE)


def is_translatable(text: str) -> bool:
    # 纯网址、页码这类内容去掉网址后就没有正文了，送去翻译只会换来模型的一句
    # 「Please provide the text…」
    stripped = _URL_RE.sub(" ", text).strip()
    # 商标/版权符号（版权页角标 TM、®）不是正文，送去翻译会被换成一条莫名的中文
    if _MARK_ONLY.match(stripped):
        return False
    return len(_LETTER_RE.findall(stripped)) >= 2


def looks_untranslated(source: str, translation: str) -> bool:
    """服务商偶尔把原文原样吐回来（OCR 乱码、生僻短句），此时保留原图更诚实。"""
    def norm(value: str) -> str:
        return re.sub(r"[^\w\u4e00-\u9fff]+", "", value).lower()

    return bool(norm(source)) and norm(source) == norm(translation)


_META_REPLY = re.compile(
    r"(?:请(?:提供|补充|给出)(?:我)?(?:更多|更详细|完整|清晰)?的?[^。！？\n]{0,12}"
    r"(?:信息|内容|上下文|文本|句子|段落|问题)|"
    r"(?:文本|内容|句子|段落)[^。！？\n]{0,8}不完整|"
    r"提供(?:更|更多|更多一些)?的?[^。！？\n]{0,8}(?:上下文|信息|内容|文本)|"
    r"不太明白这句话|请再试一次[^。！？\n]{0,12}(?:提供|给出|补充)|"
    r"这句话[^。！？\n]{0,10}(?:清楚|明白|完整)|"
    r"请检查[^。！？\n]{0,16}(?:是否)?正确|"
    r"以便我(?:进行)?翻译|"
    r"请提供(?:需要|要)?翻译(?:的)?(?:文本|内容|文字)|"
    r"请把(?:需要|要)翻译的(?:文本|内容|文字)|"
    r"作为(?:一个)?(?:AI|人工智能|语言模型)|"
    r"无法(?:翻译|理解)(?:这段|该|此|您)|"
    r"please provide (?:me )?the (?:text|content)|"
    r"provide the (?:source )?text|"
    r"i(?:'d| would) be (?:happy|glad) to (?:help|translate)|"
    r"please provide (?:more|the) (?:text|context|information)|"
    r"as an AI|I (?:can'?t|cannot) (?:translate|help))",
    re.IGNORECASE,
)


def looks_like_meta_reply(translation: str) -> bool:
    """模型没翻原文，回了一句「请提供更多信息」这类助手话术，画到画面上就是灾难。"""
    text = (translation or "").strip()
    return bool(text) and bool(_META_REPLY.search(text))


_BILINGUAL_RE = re.compile(
    r"^(.*?)\s*[（(]\s*([^（）()]*[\u4e00-\u9fff][^（）()]*)\s*[)）]\s*$"
)


def _unwrap_bilingual(source: str, translation: str) -> str:
    """MyMemory 遇到专有名词会返回「原文（译文）」，回填到画面上会中英各占一半。

    只有当括号外那部分确实就是原文时才取括号内的译文，避免误删正常的补充说明。
    """
    match = _BILINGUAL_RE.match(translation.strip())
    if not match:
        return translation
    prefix, inside = match.group(1).strip(), match.group(2).strip()
    if not prefix:
        return inside
    abc_prefix = re.sub(r"[^A-Za-z]", "", prefix).lower()
    abc_source = re.sub(r"[^A-Za-z]", "", source).lower()
    if abc_prefix and abc_prefix == abc_source:
        return inside
    return translation


def _collapse_repeat(text: str) -> str:
    """把整句重复两遍的译文收成一句。

    实测 ``2 offers from CNY20550`` 被本地模型译成「来自 CNY20550 的 2 个优惠
    来自 CNY20550 的 2 个优惠」，回填后同一句话在页面上出现两次。
    """
    stripped = text.strip()
    half = len(stripped) // 2
    if half < 6:
        return text
    if stripped[:half].strip() and stripped[:half].strip() == stripped[half:].strip():
        return stripped[:half].strip()
    return text


_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:pct|percent)\b", re.IGNORECASE)
_PERCENTAGE_POINTS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*percentage\s+points?", re.IGNORECASE
)


def _fix_percent_units(source: str, translation: str) -> str:
    """pct / percent 是百分比，不是百分点。

    模型会把 ``0.7 pct`` 译成「0.7 个百分点」，含义就从「上涨 0.7%」变成了「上升
    0.7 个百分点」（实测 gemma-4-e4b 在标题和正文里都犯过）。这里按原文数值精确
    纠正，只有原文确实写 percentage points 的才保留「个百分点」。
    """
    points = {match.group(1) for match in _PERCENTAGE_POINTS_RE.finditer(source)}
    values = {match.group(1) for match in _PERCENT_RE.finditer(source)} - points
    for value in values:
        translation = re.sub(rf"({re.escape(value)}\s*)个百分点", r"\1%", translation)
    return translation


_MASTHEAD_RE = re.compile(r"\s*com[i1l]cs?\s*", re.IGNORECASE)


def _localize_masthead_words(source: str, translation: str) -> str:
    """刊头 COMICS 是普通名词，模型常当成品牌名原样留下（海绵宝宝COMiCS）。

    只有原文里确实出现 comics 时才替换，避免误改真正的品牌名。
    """
    if not _MASTHEAD_RE.search(source) or not _MASTHEAD_RE.search(translation):
        return translation
    return _MASTHEAD_RE.sub("漫画", translation).strip()


# ==================== HTTP ====================


def _http_get(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _http_post(url: str, data: bytes, timeout: float, headers: dict[str, str] | None = None) -> str:
    merged = {"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"}
    if headers:
        merged.update(headers)
    request = urllib.request.Request(url, data=data, headers=merged, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _http_post_json(url: str, payload: dict, timeout: float, headers: dict[str, str] | None = None) -> str:
    merged = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    if headers:
        merged.update(headers)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=merged, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


# ==================== 在线实现 ====================


def _translate_google(text: str, source_lang: str, timeout: float, params: dict) -> str:
    query = urllib.parse.urlencode(
        {
            "client": "gtx",
            "sl": _source_to_pair[source_lang],
            "tl": "zh-CN",
            "dt": "t",
            "q": text,
        }
    )
    raw = _http_get(f"https://translate.googleapis.com/translate_a/single?{query}", timeout)
    data = json.loads(raw)
    segments = data[0] if isinstance(data, list) and data else []
    translated = "".join(str(part[0]) for part in segments if part and part[0])
    if not translated:
        raise TranslationFailed("谷歌翻译返回空结果")
    return html.unescape(translated)


def _translate_mymemory(text: str, source_lang: str, timeout: float, params: dict) -> str:
    pair = f"{_source_to_pair[source_lang]}|zh-CN"
    query = urllib.parse.urlencode({"q": text, "langpair": pair})
    raw = _http_get(f"https://api.mymemory.translated.net/get?{query}", timeout)
    data = json.loads(raw)
    status = data.get("responseStatus")
    if status not in (200, "200", None):
        detail = data.get("responseDetails") or f"HTTP {status}"
        raise TranslationFailed(f"MyMemory：{detail}")
    translated = str((data.get("responseData") or {}).get("translatedText", "")).strip()
    if not translated:
        raise TranslationFailed("MyMemory 返回空结果")
    # 接口偶尔会把配额提示当作译文塞回来
    if translated.lower().startswith("mymemory warning"):
        raise TranslationFailed(translated)
    return html.unescape(translated)


def _translate_deepl(text: str, source_lang: str, timeout: float, params: dict) -> str:
    api_key = str(params.get("api_key", "")).strip()
    if not api_key:
        raise TranslationFailed("DeepL 需要 API Key")
    fields = {
        "auth_key": api_key,
        "text": text,
        "source_lang": _source_to_deepl[source_lang],
        "target_lang": "ZH-HANS",
    }
    context = str(params.get("context", "")).strip()
    if context:
        # DeepL 的 context 只用于理解上下文，不会出现在译文里，能改善代词和人名译法
        fields["context"] = context[:4000]
    payload = urllib.parse.urlencode(fields).encode()
    raw = _http_post("https://api-free.deepl.com/v2/translate", payload, timeout)
    data = json.loads(raw)
    translations = data.get("translations") or []
    if not translations:
        raise TranslationFailed("DeepL 返回空结果")
    return html.unescape(str(translations[0].get("text", "")).strip())


def _translate_libre(text: str, source_lang: str, timeout: float, params: dict) -> str:
    base = (str(params.get("api_base", "")).strip() or "https://libretranslate.com").rstrip("/")
    payload = urllib.parse.urlencode(
        {
            "q": text,
            "source": _source_to_libre[source_lang],
            "target": "zh",
            "format": "text",
            "api_key": str(params.get("api_key", "")).strip(),
        }
    ).encode()
    raw = _http_post(f"{base}/translate", payload, timeout)
    data = json.loads(raw)
    translated = str(data.get("translatedText", "")).strip()
    if not translated:
        raise TranslationFailed("LibreTranslate 返回空结果")
    return html.unescape(translated)


# ==================== OpenAI 兼容 / 本地大模型 ====================


def _openai_endpoint(base: str) -> str:
    base = (base or "").strip() or "http://127.0.0.1:1234/v1"
    if not re.match(r"^https?://", base, re.IGNORECASE):
        base = "http://" + base
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _clean_llm_output(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^(译文|翻译|中文译文|Translation)\s*[：:]\s*", "", text, flags=re.IGNORECASE)
    if len(text) >= 2 and text[0] in "“\"'" and text[-1] in "”\"'":
        text = text[1:-1].strip()
    return text.strip()


def _looks_like_prompt(translation: str, system: str) -> bool:
    """模型把系统提示词当成待翻译内容原样吐回来（Sakura 系列尤其明显）。"""
    if not system:
        return False

    def norm(value: str) -> str:
        return re.sub(r"[^\w\u4e00-\u9fff]+", "", value).lower()

    out = norm(translation)
    prompt = norm(system)
    if not out or not prompt:
        return False
    # 提示词开头 12 个字符原样出现在译文里，基本可以断定是在复述指令
    return prompt[:12] in out


def _disable_thinking(payload: dict, model: str) -> None:
    """Qwen3 系列默认先输出一大段思考，翻译这种短任务会被思考占满 token。

    ``chat_template_kwargs`` 是 Qwen 官方关闭思考的开关；其他模型加这个字段
    可能被服务端拒绝，所以只在模型名匹配时下发。
    """
    if "qwen3" in model.lower():
        payload["chat_template_kwargs"] = {"enable_thinking": False}


def _translate_openai(
    text: str,
    source_lang: str,
    timeout: float,
    params: dict,
    *,
    system: Optional[str] = None,
    allow_retry: bool = True,
    budget: Optional[int] = None,
) -> str:
    base = str(params.get("api_base", "")).strip()
    model = str(params.get("model", "")).strip()
    api_key = str(params.get("api_key", "")).strip()
    if system is None:
        requested = str(params.get("system_prompt", "")).strip()
        # Sakura 是按「空 system + 单轮 user」微调的：一旦给它系统提示词，
        # 它会把提示词本身当成原文复述出来，所以按模型名强制留空。
        if "sakura" in model.lower():
            system = ""
        else:
            system = requested or _system_prompt(source_lang)
    try:
        temperature = float(str(params.get("temperature", "0.2")) or 0.2)
    except ValueError:
        temperature = 0.2
    if budget is None:
        estimate = int(len(text) * 2.2) + 64
        # 推理型模型（Gemma / Qwen 等）会先花几百 token 思考，预算不够时额度全被思考
        # 吃掉、正式回答为空字符串（实测 gemma-4-e4b 对整段新闻返回空）。给足下限。
        # Sakura 不走这条路：它会顺着短词续写小说，预算越小越安全。
        budget = min(2048, estimate if "sakura" in model.lower() else max(1024, estimate))
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    context = str(params.get("context", "")).strip()
    if context and "sakura" not in model.lower():
        user_text = (
            "以下是整页原文，只用来理解上下文和统一译名，不要翻译这部分：\n"
            f"{context[:4000]}\n\n"
            "只翻译下面这一段，直接输出译文：\n"
            f"{text}"
        )
    else:
        user_text = text
    messages.append({"role": "user", "content": user_text})
    payload: dict = {
        "messages": messages,
        "temperature": max(0.0, min(2.0, temperature)),
        "stream": False,
        # 本地模型不设上限时会一直生成下去（实测 Sakura 空提示词时直接跑到超时）
        "max_tokens": max(64, min(4096, budget)),
    }
    if model:
        payload["model"] = model
        _disable_thinking(payload, model)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    raw = _http_post_json(_openai_endpoint(base), payload, timeout, headers)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TranslationFailed(f"模型接口返回的不是 JSON：{raw[:200]}") from exc
    if isinstance(data.get("error"), dict):
        raise TranslationFailed(str(data["error"].get("message") or data["error"]))
    choices = data.get("choices") or []
    if not choices:
        raise TranslationFailed("模型接口没有返回 choices")
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    translated = _clean_llm_output(str(content or ""))
    if not translated:
        finish = str(choices[0].get("finish_reason") or "")
        message = choices[0].get("message") or {}
        logger.warning(
            "模型返回空结果：finish_reason=%s，消息字段=%s，原文长度=%d",
            finish or "无",
            ",".join(sorted(message)) or "无",
            len(text),
        )
        if finish == "length" and allow_retry and budget < 4096:
            # 输出被 max_tokens 截断且没留下正文：多半是思考占满了额度，加预算再试一次
            logger.info("提高 token 上限到 4096 重试：%s", text[:40])
            return _translate_openai(
                text,
                source_lang,
                timeout,
                params,
                system=system,
                allow_retry=False,
                budget=4096,
            )
        raise TranslationFailed(f"模型返回空结果（finish_reason={finish or '无'}）")
    if system and _looks_like_prompt(translated, system):
        if allow_retry:
            logger.info("模型把系统提示词当成原文输出，去掉提示词重试一次：%s", text[:40])
            return _translate_openai(
                text, source_lang, timeout, params, system="", allow_retry=False
            )
        raise TranslationFailed("模型返回了提示词而不是译文，已跳过这一段")
    return translated


# 合并请求的规模上限：一次带 20 段、3000 字符左右，译文才不会撞到输出上限
_BATCH_MAX_ITEMS = 20
_BATCH_MAX_CHARS = 3000
_BATCH_MARK_RE = re.compile(r"^\s*#\s*(\d+)\s*#\s*(.*)$")


def _parse_batch_output(raw: str, count: int) -> Optional[list[str]]:
    """兼容模型常见的两种批量输出：JSON 数组，或「#编号# 译文」逐行。"""
    text = raw.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None
    if isinstance(data, list) and len(data) == count:
        items: list[str] = []
        for item in data:
            if isinstance(item, dict):
                item = item.get("text") or item.get("translation") or item.get("译文") or ""
            items.append(_clean_llm_output(str(item)))
        if all(items):
            return items
    result = [""] * count
    current = -1
    for line in text.splitlines():
        match = _BATCH_MARK_RE.match(line)
        if match:
            current = int(match.group(1)) - 1
            if 0 <= current < count:
                result[current] = match.group(2).strip().lstrip("：: ")
            else:
                current = -1
        elif current >= 0 and line.strip():
            # 模型偶尔把一句译文折成多行，续行并回上一个编号
            result[current] = f"{result[current]} {line.strip()}".strip()
    items = [_clean_llm_output(item) for item in result]
    if all(items):
        return items
    return None


def _translate_openai_batch(
    texts: list[str], source_lang: str, timeout: float, params: dict
) -> list[str]:
    """一次请求翻译多段文本，省掉每段重复的提示词和整页上下文。"""
    base = str(params.get("api_base", "")).strip()
    model = str(params.get("model", "")).strip()
    api_key = str(params.get("api_key", "")).strip()
    system = str(params.get("system_prompt", "")).strip() or _system_prompt(source_lang)
    try:
        temperature = float(str(params.get("temperature", "0.2")) or 0.2)
    except ValueError:
        temperature = 0.2
    numbered = "\n".join(f"#{index}# {text}" for index, text in enumerate(texts, start=1))
    instruction = (
        f"下面有 {len(texts)} 段编号文本（来自同一页漫画，可能被 OCR 断行或认错字），"
        "请逐段翻译成简体中文。\n"
        f"必须输出且只输出 {len(texts)} 行：每行以相同的 #编号# 开头，编号和顺序与输入完全一致；"
        "一行只对应一段，禁止合并、拆分、遗漏或重复。\n"
        "每一段都独立翻译：即使某段只是半句话（被 OCR 断成两块），也只翻这半句，"
        "不要用其他编号或整页原文里的内容补全它；译文里也不要出现编号。\n"
        "英文结巴（W-W-WELL、D-D-DO）译成自然的中文重复（我、我、我……），不要保留英文字母。\n"
        "译文要口语化、简短，符合气泡空间；人名用约定俗成的中文名（SpongeBob 海绵宝宝、"
        "Patrick 派大星），其他专名、品牌、数字保持不变；拟声词保留英文原样。\n"
        "不要解释、不要询问上下文、不要输出原文、拼音、引号、代码块或思考过程。"
        "某段实在无法理解就原样返回该段，不要编造或跳过。"
    )
    # 批量请求不再附整页原文：小模型看到相邻段落的完整内容后，容易把下一段的
    # 内容并进上一段，或者把编号整体错位；每段独立翻译反而更稳，也省 token。
    user_text = f"{instruction}\n{numbered}"
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_text})
    payload: dict = {
        "messages": messages,
        "temperature": max(0.0, min(2.0, temperature)),
        "stream": False,
        "max_tokens": max(1024, min(4096, int(sum(len(t) for t in texts) * 2.2) + 256)),
    }
    if model:
        payload["model"] = model
        _disable_thinking(payload, model)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    raw = _http_post_json(_openai_endpoint(base), payload, timeout, headers)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TranslationFailed(f"模型接口返回的不是 JSON：{raw[:200]}") from exc
    if isinstance(data.get("error"), dict):
        raise TranslationFailed(str(data["error"].get("message") or data["error"]))
    choices = data.get("choices") or []
    if not choices:
        raise TranslationFailed("模型接口没有返回 choices")
    content = (choices[0].get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    parsed = _parse_batch_output(str(content or ""), len(texts))
    if parsed is None:
        raise TranslationFailed("模型批量返回的格式无法解析")
    if system and any(_looks_like_prompt(item, system) for item in parsed):
        raise TranslationFailed("模型批量返回了提示词而不是译文")
    return parsed


def _translate_sakura(text: str, source_lang: str, timeout: float, params: dict) -> str:
    merged = dict(params)
    if not str(merged.get("api_base", "")).strip():
        merged["api_base"] = "http://127.0.0.1:1234/v1"
    # Sakura 只认「空 system + 单轮 user」，带提示词会把提示词复述回来
    return _translate_openai(text, source_lang, timeout, merged, system="")


# ==================== CTranslate2 本地模型 ====================


_ct2_cache: dict[tuple[str, str, str, int], tuple[object, object, dict]] = {}
# 本机 CUDA 运行库缺失时，CT2 能在 GPU 上建实例但一翻译就报错；
# 记录这些模型，后续直接走 CPU，避免每段都白试一次。
_ct2_cuda_broken: set[str] = set()


class _MarianSpTokenizer:
    """没有 transformers 时，用 sentencepiece + vocab.json 复刻 Marian 分词器。

    便携版不内置 transformers（它会连带 numpy 等一百多 MB 依赖），但 OPUS-MT
    这类 Marian 模型只需要 source.spm / target.spm / vocab.json 三个文件，
    自己实现 encode / decode 就能完全离线翻译。
    """

    def __init__(self, folder: Path) -> None:
        try:
            import sentencepiece as spm
        except Exception as exc:  # noqa: BLE001
            raise TranslationFailed(
                "缺少 sentencepiece，无法加载本地翻译模型。"
            ) from exc
        folder = Path(folder)
        needed = ("source.spm", "target.spm", "vocab.json")
        missing = [name for name in needed if not (folder / name).exists()]
        if missing:
            raise TranslationFailed(
                f"缺少分词器文件（{', '.join(missing)}），无法加载这个本地模型：{folder}"
            )
        self._source = spm.SentencePieceProcessor(model_file=str(folder / "source.spm"))
        self._target = spm.SentencePieceProcessor(model_file=str(folder / "target.spm"))
        vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self._vocab: dict[str, int] = {str(key): int(value) for key, value in vocab.items()}
        self._ids: dict[int, str] = {value: key for key, value in self._vocab.items()}
        self._unk_id = self._vocab.get("<unk>", 0)
        self._eos_id = self._vocab.get("</s>", 0)
        # 与 HF 分词器保持同名属性，NLLB / M2M100 分支会设置它（这里只是占位）
        self.src_lang = ""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        pieces = self._source.encode(text, out_type=str)
        ids = [self._vocab.get(piece, self._unk_id) for piece in pieces]
        if add_special_tokens:
            # Marian 依赖句末 </s> 作为解码终止信号
            ids.append(self._eos_id)
        return ids

    def convert_ids_to_tokens(self, ids) -> list[str]:
        return [self._ids.get(int(item), "<unk>") for item in ids]

    def convert_tokens_to_ids(self, tokens) -> list[int]:
        return [self._vocab.get(str(token), self._unk_id) for token in tokens]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        tokens = self.convert_ids_to_tokens(ids)
        if skip_special_tokens:
            tokens = [token for token in tokens if not (token.startswith("<") and token.endswith(">"))]
        if not tokens:
            return ""
        # 与 HF MarianTokenizer 一致：先 decode_pieces，再把 ▁ 还原成空格
        return str(self._target.decode_pieces(tokens)).replace("▁", " ").strip()


def _resolve_model_dir(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.exists():
        raise TranslationFailed(f"本地模型目录不存在：{path}")
    if (path / "model.bin").exists():
        return path
    if (path / "ct2" / "model.bin").exists():
        return path / "ct2"
    raise TranslationFailed(f"{path} 不是 CTranslate2 模型目录（缺少 model.bin）")


def _load_ct2(model_dir: Path, device: str, compute_type: str, threads: int):
    key = (str(model_dir), device, compute_type, threads)
    cached = _ct2_cache.get(key)
    if cached is not None:
        return cached
    timer = Timer()
    try:
        import ctranslate2
    except Exception as exc:  # noqa: BLE001
        raise TranslationFailed(
            "缺少 ctranslate2。请在「模型与依赖」里安装，或运行：pip install ctranslate2"
        ) from exc

    from .model_store import configure_hf_environment, read_model_metadata

    configure_hf_environment()
    meta = read_model_metadata(model_dir.parent if model_dir.name == "ct2" else model_dir)
    tokenizer_dir = model_dir.parent / "hf" if (model_dir.parent / "hf").exists() else model_dir
    try:
        from transformers import AutoTokenizer
    except Exception:  # noqa: BLE001 - 便携版刻意不带 transformers
        if _mt_kind(meta, tokenizer_dir) != "marian":
            raise TranslationFailed(
                "这个本地模型需要 transformers 分词器；便携版未内置，请改用内置的 OPUS 英→中模型。"
            )
        # Marian 模型用 sentencepiece 就够了，不必为分词器装整套 transformers
        tokenizer = _MarianSpTokenizer(tokenizer_dir)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        except Exception:
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
            except Exception as exc:  # noqa: BLE001
                raise TranslationFailed(f"加载分词器失败：{exc}") from exc
    kwargs: dict = {}
    if threads > 0:
        kwargs["intra_threads"] = threads
    try:
        engine = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute_type, **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise TranslationFailed(f"加载 CTranslate2 模型失败：{exc}") from exc
    _ct2_cache[key] = (engine, tokenizer, meta)
    logger.info(
        "翻译模型已加载：%s，设备 %s（%s），耗时 %s",
        model_dir.name,
        "CUDA" if device == "cuda" else "CPU",
        compute_type,
        timer.text(),
    )
    return engine, tokenizer, meta


def _mt_kind(meta: dict, tokenizer_dir: Path) -> str:
    kind = str(meta.get("mt_kind", "")).strip()
    if kind:
        return kind
    repo = str(meta.get("repo", "")).lower()
    if "m2m100" in repo:
        return "m2m100"
    if "nllb" in repo:
        return "nllb"
    return "marian"


def _translate_ct2(text: str, source_lang: str, timeout: float, params: dict) -> str:
    raw_dir = str(params.get("model_dir", "")).strip()
    if not raw_dir:
        raise TranslationFailed("请先选择或下载一个本地翻译模型")
    model_dir = _resolve_model_dir(raw_dir)
    device = (str(params.get("device", "cpu")) or "cpu").strip().lower()
    compute_type = (str(params.get("compute_type", "int8")) or "int8").strip()
    try:
        threads = int(str(params.get("threads", "0")) or 0)
    except ValueError:
        threads = 0
    if device == "cuda" and str(model_dir) in _ct2_cuda_broken:
        device = "cpu"
        compute_type = "int8"
    try:
        engine, tokenizer, meta = _load_ct2(model_dir, device, compute_type, threads)
    except TranslationFailed as exc:
        msg = str(exc).lower()
        cuda_issue = any(
            key in msg for key in ("cuda", "gpu", "device", "cublas", "cudnn", "library")
        )
        if device == "cpu" or not cuda_issue:
            raise
        logger.warning("CTranslate2 用 CUDA 加载失败，自动改用 CPU：%s", exc)
        _ct2_cuda_broken.add(str(model_dir))
        device = "cpu"
        compute_type = "int8"
        engine, tokenizer, meta = _load_ct2(model_dir, device, compute_type, threads)
    kind = _mt_kind(meta, model_dir)

    if kind == "nllb":
        try:
            tokenizer.src_lang = _NLLB_SRC[source_lang]
        except Exception:
            pass
    elif kind == "m2m100":
        try:
            tokenizer.src_lang = _source_to_pair[source_lang]
        except Exception:
            pass
    # Marian / NLLB / M2M100 都依赖句末的 </s> 作为解码终止信号，
    # 这里必须保留特殊符号，否则解码器会一直重复到长度上限。
    try:
        token_ids = tokenizer.encode(text)
    except TypeError:
        token_ids = tokenizer.encode(text, add_special_tokens=True)
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    target_prefix = None
    # target_prefix 必须是「token 字符串」而不是 id（CT2 的 list[list[str]] 约定）。
    if kind == "m2m100":
        target_prefix = [["__zh__"]]
    elif kind == "nllb":
        target_prefix = [[_NLLB_TGT]]
    max_length = max(32, min(512, len(tokens) * 2 + 16))
    try:
        results = engine.translate_batch(
            [tokens],
            target_prefix=target_prefix,
            beam_size=4,
            max_decoding_length=max_length,
            repetition_penalty=1.05,
        )
    except Exception as exc:  # noqa: BLE001
        if device == "cpu":
            raise TranslationFailed(f"本地模型翻译失败：{exc}") from exc
        # 常见于显卡选项选对了、但缺少 cublas64_12.dll / cuDNN：改 CPU 重试
        logger.warning("CTranslate2 在 CUDA 上翻译失败，自动改用 CPU：%s", exc)
        _ct2_cuda_broken.add(str(model_dir))
        device = "cpu"
        engine, tokenizer, meta = _load_ct2(model_dir, "cpu", "int8", threads)
        try:
            results = engine.translate_batch(
                [tokens],
                target_prefix=target_prefix,
                beam_size=4,
                max_decoding_length=max_length,
                repetition_penalty=1.05,
            )
        except Exception as cpu_exc:  # noqa: BLE001
            raise TranslationFailed(
                f"本地模型翻译失败（CUDA 报错：{exc}；改用 CPU 也失败：{cpu_exc}）"
            ) from cpu_exc
    hypotheses = results[0].hypotheses[0] if results else []
    translated = tokenizer.decode(
        tokenizer.convert_tokens_to_ids(hypotheses), skip_special_tokens=True
    ).strip()
    if not translated:
        raise TranslationFailed("本地模型返回空结果")
    return translated


_IMPLEMENTATIONS: dict[str, Callable[[str, str, float, dict], str]] = {
    "google": _translate_google,
    "mymemory": _translate_mymemory,
    "deepl": _translate_deepl,
    "libretranslate": _translate_libre,
    "openai": _translate_openai,
    "sakura": _translate_sakura,
    "ct2": _translate_ct2,
}

# auto 探测结果：服务 key 或 False（都不可用）
_auto_choice: Optional[str] = None
_auto_error = ""
_PROBE_TEXT = {"en": "hello", "ja": "こんにちは"}


def _auto_provider(source_lang: str, timeout: float) -> str:
    global _auto_choice, _auto_error
    if _auto_choice:
        return _auto_choice
    errors: list[str] = []
    for key in ("google", "mymemory"):
        try:
            _IMPLEMENTATIONS[key](_PROBE_TEXT[source_lang], source_lang, min(timeout, 4.0), {})
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{provider_label(key)}：{exc}")
            continue
        _auto_choice = key
        return key
    _auto_error = "；".join(errors)
    raise TranslationFailed(f"没有可用的在线翻译服务。{_auto_error}")


def reset_auto_cache() -> None:
    """用户改了网络设置 / 重试时清掉探测缓存。"""
    global _auto_choice, _auto_error
    _auto_choice = None
    _auto_error = ""


def _local_mt_model(source_lang: str) -> Optional[Path]:
    """auto 在线服务都不可用时，找已下载的本地模型做离线兜底。"""
    try:
        from .model_store import local_mt_models

        models = local_mt_models()
    except Exception:  # noqa: BLE001
        return None
    wildcard: Optional[Path] = None
    for path, meta in models:
        model_lang = str(meta.get("source_lang") or "").strip().lower()
        if model_lang == source_lang:
            return path
        if not model_lang and wildcard is None:
            # 多语种模型（NLLB / M2M100）兜底，但优先用与源语言完全匹配的小模型
            wildcard = path
    return wildcard


# ==================== 对外接口 ====================


class Translator:
    """带缓存的翻译器：同一段文字在原页重复出现（拟声词、页眉）只请求一次。"""

    def __init__(
        self,
        provider: str = PROVIDER_AUTO,
        api_key: str = "",
        libre_url: str = "",
        timeout: float = 10.0,
        params: Optional[dict[str, str]] = None,
    ) -> None:
        self.requested = provider or PROVIDER_AUTO
        self.provider = self.requested
        merged: dict[str, str] = dict(params or {})
        if api_key and not merged.get("api_key"):
            merged["api_key"] = api_key
        if libre_url and not merged.get("api_base"):
            merged["api_base"] = libre_url
        if self.provider == PROVIDER_ONLINE:
            # 合并后的「在线翻译」只是一个入口，真正请求的是下面选中的服务
            merged["service"] = resolve_online_service(merged.get("service", ""))
            self.provider = merged["service"]
        self.params = merged
        self.timeout = max(3.0, timeout)
        self._cache: dict[tuple[str, str, int], str] = {}
        self._requests = 0
        self._last_request = 0.0
        self._context = ""
        self.last_error = ""

    def set_context(self, text: str) -> None:
        """给支持提示词/上下文的服务提供整页原文，帮助统一译名和代词。"""
        self._context = (text or "").strip()[:4000]

    @property
    def resolved_provider(self) -> str:
        return self.provider

    @property
    def requests(self) -> int:
        return self._requests

    def _resolve(self, source_lang: str) -> str:
        if self.provider != PROVIDER_AUTO:
            return self.provider
        try:
            key = _auto_provider(source_lang, self.timeout)
        except TranslationFailed:
            model = _local_mt_model(source_lang)
            if model is None:
                raise
            # 既没网也没本地模型时才真正失败；有本地模型就静默切过去
            if not str(self.params.get("model_dir", "")).strip():
                self.params["model_dir"] = str(model)
            self.params.setdefault("device", "cpu")
            self.params.setdefault("compute_type", "int8")
            logger.info("在线翻译不可用，自动改用本地模型：%s", model)
            self.provider = "ct2"
            return "ct2"
        self.provider = key
        return key

    def prepare(self, source_lang: str) -> str:
        """提前确定实际服务（auto 会现场探测），方便日志记录与尽早报错。"""
        return self._resolve(source_lang)

    def _call(self, text: str, source_lang: str, provider: str) -> str:
        # MyMemory 免费接口对频率敏感，块与块之间稍微让一下
        if provider == "mymemory":
            gap = time.monotonic() - self._last_request
            if gap < 0.35:
                time.sleep(0.35 - gap)
        self._last_request = time.monotonic()
        self._requests += 1
        # 本地大模型是逐字生成的，一段稍长的商品描述常常要几十秒；
        # 沿用在线接口的 10 秒超时会大面积超时失败（实测整页一半的块被放弃）
        timeout = max(self.timeout, 180.0) if provider in ("openai", "sakura") else self.timeout
        params = self.params
        if self._context and provider in ("deepl", "openai", "sakura"):
            params = dict(params)
            params["context"] = self._context
        return _IMPLEMENTATIONS[provider](text, source_lang, timeout, params)

    def translate(self, text: str, source_lang: str) -> str:
        text = (text or "").strip()
        if not text or not is_translatable(text):
            return text
        provider = self._resolve(source_lang)
        cache_key = (provider, text, hash(self._context))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        translated = self._translate_pieces(text, source_lang, provider)
        self._cache[cache_key] = translated
        return translated

    def translate_batch(self, texts: list[str], source_lang: str) -> list[tuple[str, str]]:
        """批量翻译，返回与输入等长的 (译文, 错误信息)；失败项译文为空。

        OpenAI 兼容接口支持一次请求翻译多段：省掉每段重复的系统提示词和整页上下文，
        请求数与输入 token 都会成倍下降；其余服务仍按单条处理。
        """
        if not texts:
            return []
        cleaned = [(text or "").strip() for text in texts]
        provider = self._resolve(source_lang)
        outcomes: list[tuple[str, str]] = [("", "") for _ in cleaned]
        batched: list[int] = []
        singles: list[int] = []
        limit = _CHUNK_LIMIT.get(provider, 1000)
        is_sakura = "sakura" in str(self.params.get("model", "")).lower()
        for index, text in enumerate(cleaned):
            if not text or not is_translatable(text):
                outcomes[index] = (text, "")
                continue
            cache_key = (provider, text, hash(self._context))
            cached = self._cache.get(cache_key)
            if cached is not None:
                outcomes[index] = (cached, "")
                continue
            # Sakura 是按单段微调的，合并请求反而容易串段；超长文本也走单条分块
            if provider == "openai" and not is_sakura and len(text) <= limit:
                batched.append(index)
            else:
                singles.append(index)
        for start in range(0, len(batched), _BATCH_MAX_ITEMS):
            window = batched[start : start + _BATCH_MAX_ITEMS]
            group: list[int] = []
            total = 0
            for index in window:
                size = len(cleaned[index])
                if group and total + size > _BATCH_MAX_CHARS:
                    self._translate_group(cleaned, group, source_lang, provider, outcomes)
                    group, total = [], 0
                group.append(index)
                total += size
            if group:
                self._translate_group(cleaned, group, source_lang, provider, outcomes)
        for index in singles:
            outcomes[index] = self._translate_single(cleaned[index], source_lang)
        return outcomes

    def _translate_single(self, text: str, source_lang: str) -> tuple[str, str]:
        try:
            return (self.translate(text, source_lang), "")
        except TranslationFailed as exc:
            self.last_error = str(exc)
            return ("", str(exc))

    def _translate_group(
        self,
        texts: list[str],
        indices: list[int],
        source_lang: str,
        provider: str,
        outcomes: list[tuple[str, str]],
    ) -> None:
        if len(indices) == 1:
            outcomes[indices[0]] = self._translate_single(texts[indices[0]], source_lang)
            return
        params = self.params
        if self._context:
            params = dict(params)
            params["context"] = self._context
        self._last_request = time.monotonic()
        self._requests += 1
        try:
            results = _translate_openai_batch(
                [texts[index] for index in indices],
                source_lang,
                max(self.timeout, 180.0),
                params,
            )
        except Exception as exc:  # noqa: BLE001
            # 合并请求失败（格式不合规、输出被截断等）退回逐段请求，保证能翻出来
            logger.info("批量翻译未成功，改为逐段请求：%s", exc)
            for index in indices:
                outcomes[index] = self._translate_single(texts[index], source_lang)
            return
        for index, result in zip(indices, results):
            try:
                translated = self._finalize(texts[index], result, source_lang)
            except TranslationFailed as exc:
                self.last_error = str(exc)
                outcomes[index] = ("", str(exc))
                continue
            # 批量请求里个别短句会被模型原样吐回（封面标题、拟声词），
            # 单条再问一次通常就好了；只对失败项补请求，不会增加正常情况下的调用量
            if looks_untranslated(texts[index], translated) or looks_like_meta_reply(
                translated
            ):
                retry, error = self._translate_single(texts[index], source_lang)
                if retry and not error and not looks_untranslated(texts[index], retry):
                    translated = retry
                else:
                    outcomes[index] = ("", error or "模型没有翻译这一段")
                    continue
            self._cache[(provider, texts[index], hash(self._context))] = translated
            outcomes[index] = (translated, "")

    def _translate_pieces(self, text: str, source_lang: str, provider: str) -> str:
        # 本地模型单次调用很贵，块尽量别切太碎
        limit = _CHUNK_LIMIT.get(provider, 1000)
        chunks = split_text(text, limit) if len(text) > limit else [text]
        pieces: list[str] = []
        for chunk in chunks:
            result = ""
            last_error: Optional[Exception] = None
            for attempt in range(2):
                try:
                    result = self._call(chunk, source_lang, provider)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if attempt == 0:
                        time.sleep(0.8)
            if not result:
                self.last_error = f"{provider_label(provider)}：{last_error}"
                raise TranslationFailed(self.last_error) from last_error
            # 小模型偶尔会把短句当成「缺上下文」而回一句助手话术，原样再请求一次
            if looks_like_meta_reply(result) and not looks_like_meta_reply(chunk):
                try:
                    retry = self._call(chunk, source_lang, provider)
                except Exception:  # noqa: BLE001
                    retry = ""
                if retry and not looks_like_meta_reply(retry):
                    result = retry
            pieces.append(result)
        joiner = "" if source_lang == "ja" else " "
        translated = joiner.join(p for p in pieces if p).strip()
        return self._finalize(text, translated, source_lang)

    @staticmethod
    def _finalize(text: str, translated: str, source_lang: str) -> str:
        translated = _unwrap_bilingual(text, translated)
        if source_lang == "en":
            translated = _fix_percent_units(text, translated)
            translated = _localize_masthead_words(text, translated)
        if looks_like_meta_reply(translated) and not looks_like_meta_reply(text):
            raise TranslationFailed("模型在索要原文而不是翻译，已跳过这一段")
        translated = _collapse_repeat(translated)
        # 短词被小模型当成小说片段续写时会吐出几十倍长度的内容（Sakura 尤其明显），
        # 这种「译文」比不翻还糟，直接判失败、保留原图文字
        if len(text) < 200 and len(translated) > max(60, len(text) * 3):
            raise TranslationFailed("译文长度异常（模型在续写而不是翻译），已跳过这一段")
        # 误检出来的两三个字母（ET、TE、QQ）本来就没内容可翻，模型会把相邻段的
        # 译文拼进来当成它的答案；这类长度明显不合理的直接跳过，保留原图
        if len(text) <= 4 and len(translated) > 12:
            raise TranslationFailed("短原文译文过长（模型在续写而不是翻译），已跳过这一段")
        return translated
