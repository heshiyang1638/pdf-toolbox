"""把 OCR / 翻译方案整理成可读的文字，供界面和日志使用。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import engines, translate
from .model_store import (
    CATALOG,
    is_installed,
    local_mt_models,
    model_path,
    mt_model_label,
    read_model_metadata,
)

_MODEL_KEYS = {"manga_ocr": "manga_ocr_base", "hayai_ocr": "hayai_ocr_v2"}

# 视觉整页方案里翻译随识别一起完成，界面与日志都用这段说明代替「翻译服务」
_VISION_TRANSLATION = (
    "AI 视觉大模型（识别时一并翻译）",
    [
        "找气泡、识别文字、理解上下文和翻译都在同一次请求里完成，不再调用翻译服务。",
        "模型返回的气泡框用于铺底和排版，译文直接回填到原位置。",
    ],
)

_DEVICE = {"auto": "自动（有 CUDA 用显卡，否则 CPU）", "cpu": "CPU", "cuda": "CUDA 显卡"}
_DETECT = {
    "auto": "自动（气泡 + 文本块）",
    "bubble": "只找白色气泡",
    "whole": "整页当作一块",
}
_COMPUTE = {"int8": "int8（最快）", "int8_float32": "int8_float32", "float32": "float32"}


def _mask(value: str) -> str:
    return "已填写" if str(value or "").strip() else "未填写"


def _device(value: str) -> str:
    return _DEVICE.get(str(value or "auto"), str(value))


def _model_entry(key: str) -> Optional[object]:
    model_key = _MODEL_KEYS.get(key)
    return next((entry for entry in CATALOG if entry.key == model_key), None)


def _local_ocr_model(key: str, params: dict[str, str]) -> str:
    custom = str(params.get("model_dir", "")).strip()
    if custom:
        return f"{custom}（自定义目录）"
    entry = _model_entry(key)
    if entry is None:
        return "未指定"
    path = model_path(entry)
    state = "已下载" if is_installed(entry) else "未下载，首次运行会尝试自动下载"
    return f"{path}（{state}）"


def engine_plan(
    engine_key: str, ocr_lang: str, params: dict[str, str] | None = None
) -> tuple[str, list[str]]:
    """返回 (标题, 明细行)。engine_key 为 auto 时给出当前实际推荐。"""
    params = params or {}
    lang_name = "日语" if ocr_lang == "ja" else "英语"
    if engine_key == "auto":
        info = engines.recommend_engine(ocr_lang)
        specs = {spec.key: spec for spec in engines.available_engines()}
        def _mark(key: str) -> str:
            spec = specs[key]
            if not spec.available:
                return f"{spec.label}（未安装）"
            if not engines.engine_ready(spec, ocr_lang):
                return f"{spec.label}（模型未下载）"
            return spec.label

        order = " → ".join(_mark(key) for key in engines.auto_order(ocr_lang) if key in specs)
        if info is None:
            return "自动（暂无可用引擎）", [
                f"自动顺序（{lang_name}）：{order}",
                "当前没有已安装且支持该语言的引擎，扫描页会报错；可先安装 manga-ocr / Tesseract，"
                "或在「模型与依赖」下载模型。",
            ]
        title, details = engine_plan(info.key, ocr_lang, params)
        return f"自动 → {title}", [
            f"自动顺序（{lang_name}）：{order}",
            "优先选择已下载本地模型的引擎；数字版页面若优先文字层，则不会调用 OCR。",
            *details,
        ]

    info = engines.engine_info(engine_key)
    if info is None:
        return f"未知引擎：{engine_key}", []
    details: list[str] = []
    if info.note:
        details.append(info.note)
    if info.key in ("manga_ocr", "hayai_ocr"):
        details.append(f"本地模型：{_local_ocr_model(info.key, params)}")
        details.append(
            f"设备：{_device(params.get('device', 'auto'))}；区域检测："
            f"{_DETECT.get(params.get('detect_mode', 'auto'), params.get('detect_mode', 'auto'))}"
        )
    elif info.key == "tesseract":
        details.append(f"语言包：{params.get('lang', '').strip() or '自动'}；程序：{info.label}")
    elif info.key == "vision_llm":
        source = str(params.get("source_lang") or ocr_lang or "auto").lower()
        details.append(
            "原文语言：" + {"ja": "日文", "en": "英文"}.get(source, "其他语言（自动判断）")
        )
        details.append(f"服务地址：{params.get('api_base', '').strip() or '未填写'}")
        details.append(
            f"模型名：{params.get('model', '').strip() or '未填写'}；"
            f"API Key：{_mask(params.get('api_key', ''))}"
        )
        details.append(
            "提示词：" + ("已自定义" if str(params.get("prompt", "")).strip() else "使用内置")
        )
        details.append(
            "整页图片一次请求：同时返回气泡框、原文和中文译文，不用再配置翻译服务。"
        )
        details.append("每页一次请求；页数多时耗时和调用费用会线性增加。")
    elif info.kind == "online":
        details.append(f"在线服务：{info.label}")
        details.append(
            f"API Key：{_mask(params.get('api_key', ''))}；"
            f"Secret：{_mask(params.get('secret_key', ''))}"
        )
        if info.key == "openai_vision":
            details.append(
                f"地址：{params.get('api_base', '').strip() or '未填写'}；"
                f"模型：{params.get('model', '').strip() or '未填写'}"
            )
    if not info.available:
        details.append(f"当前不可用：{info.hint}")
    return info.label, details


def provider_plan(
    provider_key: str,
    source_lang: str = "ja",
    params: dict[str, str] | None = None,
    resolved: str = "",
) -> tuple[str, list[str]]:
    """返回 (标题, 明细行)；resolved 为 auto 实际探测到的服务。"""
    params = params or {}
    if provider_key == translate.PROVIDER_ONLINE:
        service = translate.resolve_online_service(params.get("service", ""))
        label, details = provider_plan(service, source_lang, params)
        return f"在线翻译 · {label}", details
    if provider_key == "auto":
        if resolved:
            label, details = provider_plan(resolved, source_lang, params)
            return f"自动 → {label}", ["自动探测完成，实际使用上面的服务。", *details]
        details = ["顺序：谷歌翻译 → MyMemory，两个都免密钥；任务开始时探测，日志会记录实际选中的服务。"]
        models = local_mt_models()
        chosen = next(
            ((path, meta) for path, meta in models
             if str(meta.get("source_lang") or "").strip().lower() == source_lang),
            None,
        ) or next(
            ((path, meta) for path, meta in models
             if not str(meta.get("source_lang") or "").strip()),
            None,
        )
        if chosen:
            path, meta = chosen
            details.append(
                f"离线兜底：在线都不可用时改用本地模型 {mt_model_label(path, meta)}（{path}）"
            )
        else:
            details.append("离线兜底：没有可用本地模型，断网时翻译会失败")
        return "自动（在线探测，可回退本地）", details

    provider = translate.PROVIDERS.get(provider_key)
    if provider is None:
        return f"未知翻译服务：{provider_key}", []
    details: list[str] = []
    if provider.note:
        details.append(provider.note)

    if provider_key == "ct2":
        model_dir = str(params.get("model_dir", "")).strip()
        if model_dir:
            path = Path(model_dir)
            target = path / "ct2" if (path / "ct2" / "model.bin").exists() else path
            meta = read_model_metadata(target.parent if target.name == "ct2" else target)
            name = str(meta.get("label") or "").strip() or target.parent.name
            ready = (target / "model.bin").exists()
            details.append(f"本地模型：{name}")
            details.append(
                f"模型目录：{target}（{'文件完整，可直接离线翻译' if ready else '缺少 model.bin，无法使用'}）"
            )
        else:
            details.append("本地模型：未选择（请在下拉框选择已下载的模型）")
        threads = str(params.get("threads", "0") or "0").strip()
        details.append(
            f"设备：{_device(params.get('device', 'cpu'))}；精度："
            f"{_COMPUTE.get(params.get('compute_type', 'int8'), params.get('compute_type', 'int8'))}；"
            f"线程：{threads if threads not in ('', '0') else '0（自动，用 CTranslate2 默认线程数）'}"
        )
        details.append("完全离线，不访问网络，也不依赖 LM Studio。")
    elif provider_key in ("openai", "sakura"):
        base = params.get("api_base", "").strip() or "http://127.0.0.1:1234/v1"
        raw_model = params.get("model", "").strip()
        model = raw_model or "由服务端当前加载的模型决定"
        is_sakura = provider_key == "sakura" or "sakura" in raw_model.lower()
        details.append(f"服务地址：{base}")
        details.append(f"实际请求：{translate._openai_endpoint(base)}")
        details.append(f"模型名：{model}；API Key：{_mask(params.get('api_key', ''))}")
        if is_sakura:
            # Sakura 只认「空 system + 单轮 user」，带提示词时会把提示词本身复述回来
            system_note = "不使用（Sakura 会把提示词当成原文复述，已自动留空）"
        else:
            system_note = "已自定义" if params.get("system_prompt", "").strip() else "使用内置"
        details.append(f"温度：{params.get('temperature', '0.2') or '0.2'}；系统提示词：{system_note}")
        if is_sakura and source_lang == "en":
            details.append(
                "提示：Sakura 是日译中模型，翻英文正文可用；很短的英文词条它可能续写小说片段，"
                "这类结果会被丢弃并保留原文。英文文档建议改用通用模型（如 Qwen / Gemma）。"
            )
        details.append(
            "这是 HTTP 接口方案，不会直接读取 models\\llm 里的 GGUF；"
            "需要先在 LM Studio / llama.cpp 里加载模型并启动本地服务。"
        )
    elif provider_key == "deepl":
        details.append("接口：https://api-free.deepl.com/v2/translate（DeepL 免费版，需密钥）")
        details.append(f"在线服务：DeepL；API Key：{_mask(params.get('api_key', ''))}")
        details.append("国内一般需要代理才能稳定访问。")
    elif provider_key == "google":
        details.append("接口：https://translate.googleapis.com/translate_a/single（谷歌网页版免费端点，免密钥）")
        details.append("国内通常无法直接访问，需要代理。")
    elif provider_key == "mymemory":
        details.append("接口：https://api.mymemory.translated.net/get（免费公共接口，免密钥）")
        details.append("国内一般可直连；匿名额度按天计算，长文档可能被限流。")
    elif provider_key == "libretranslate":
        base = params.get("api_base", "").strip() or "https://libretranslate.com"
        details.append(f"接口：{base.rstrip('/')}/translate（自建或公共实例）")
        details.append(
            f"服务地址：{params.get('api_base', '').strip() or '未填写'}；"
            f"API Key：{_mask(params.get('api_key', ''))}"
        )
        details.append("公共实例常限流或要密钥；国内稳定使用建议自建。")
    return provider.label, details


def plan_text(
    engine_key: str,
    ocr_lang: str,
    engine_params: dict[str, str] | None,
    provider_key: str,
    source_lang: str,
    provider_params: dict[str, str] | None,
    resolved_provider: str = "",
) -> str:
    """界面「当前方案」框使用的多行文字。"""
    engine_title, engine_details = engine_plan(engine_key, ocr_lang, engine_params)
    if engine_key == "vision_llm":
        provider_title, provider_details = _VISION_TRANSLATION
    else:
        provider_title, provider_details = provider_plan(
            provider_key, source_lang, provider_params, resolved_provider
        )
    lines = [f"OCR：{engine_title}"]
    lines.extend(f"　· {item}" for item in engine_details[:6])
    lines.append(f"翻译：{provider_title}")
    lines.extend(f"　· {item}" for item in provider_details[:6])
    return "\n".join(lines)


_DOC_MODE = {"document": "文档（保留排版）", "manga": "漫画（气泡排版）"}


def log_lines(
    options,
    workflow,
    resolved_provider: str = "",
) -> list[str]:
    """任务开始时写入日志的完整方案（含参数）。"""
    engine_title, engine_details = engine_plan(
        options.engine, workflow.ocr_lang, options.engine_params
    )
    if options.engine == "vision_llm":
        provider_title, provider_details = _VISION_TRANSLATION
    else:
        provider_title, provider_details = provider_plan(
            options.provider, workflow.source_lang, options.provider_params, resolved_provider
        )
    pages_text = "全部页面" if not options.pages else "、".join(
        str(int(page) + 1) for page in options.pages
    )
    if options.engine == "vision_llm":
        source = str((options.engine_params or {}).get("source_lang", "")).lower()
        auto_lang = source == "auto"
        workflow_text = "AI 视觉整页" + ("（自动判断原文语言）" if auto_lang else "")
        lang_text = "自动判断" if auto_lang else ("日语" if workflow.ocr_lang == "ja" else "英语")
    else:
        workflow_text = workflow.label
        lang_text = "日语" if workflow.ocr_lang == "ja" else "英语"
    lines = [
        f"工作流：{workflow_text}；识别语言：{lang_text}"
        f" → 译文：中文；文档模式：{_DOC_MODE.get(options.doc_mode, options.doc_mode)}",
        f"OCR 方案：{engine_title}",
        *[f"  OCR · {item}" for item in engine_details],
        f"翻译方案：{provider_title}",
        *[f"  翻译 · {item}" for item in provider_details],
        f"输出参数：{'原生分辨率（按原图像素）' if options.dpi_native else f'DPI {options.dpi}'}；"
        f"优先文字层 {'是' if options.prefer_text_layer else '否'}；"
        f"页面：{pages_text}",
    ]
    return lines
