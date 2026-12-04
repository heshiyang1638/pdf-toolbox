"""翻译提示词预设。

内置提示词放在同目录的 prompts.json 里，方便直接查看和修改；程序运行时会按
「exe 同目录的 prompts.json → 安装包内置的 prompts.json → 源码目录」的顺序查找。
界面上可以选预设，也可以导入/导出自己的 .json 模板。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# prompts.json 缺失时的兜底（正常安装包里一定带了这个文件）
_FALLBACK = {
    "en": (
        "You are a professional English-to-Simplified-Chinese translator.\n"
        "The text may come from OCR and contain minor character errors; fix them from context.\n"
        "Translate into fluent Simplified Chinese, keep numbers and proper nouns unchanged.\n"
        "Output only the translation."
    ),
    "ja": (
        "你负责把日文翻译成简体中文。\n"
        "只输出译文，不解释、不加注；保持人物语气，专有名词前后统一；"
        "拟声词能译则译，不能译时保留。"
    ),
}


def prompts_dir() -> Path:
    """提示词模板所在目录：打包后是 exe 同级，源码运行时是 pdf_tool/ocr。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _files() -> list[Path]:
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        # 用户可直接改 exe 旁边的 prompts.json，不用动安装目录里的文件
        candidates.append(prompts_dir() / "prompts.json")
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(Path(meipass) / "pdf_tool" / "ocr" / "prompts.json")
    else:
        candidates.append(prompts_dir() / "prompts.json")
    return candidates


def _read(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = data.get("presets") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    presets: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "") or "").strip()
        if not prompt:
            continue
        presets.append(
            {
                "id": str(item.get("id", "") or name_of(item)).strip(),
                "lang": str(item.get("lang", "") or "").strip().lower(),
                "name": name_of(item),
                "default": bool(item.get("default")),
                "prompt": prompt,
            }
        )
    return presets


def name_of(item: dict) -> str:
    name = str(item.get("name", "") or "").strip()
    if name:
        return name
    prompt = str(item.get("prompt", "") or "").strip().splitlines()
    return (prompt[0][:24] if prompt else "未命名提示词")


def load_presets() -> list[dict]:
    """按优先级读第一份可用的 prompts.json。"""
    for path in _files():
        if path.is_file():
            presets = _read(path)
            if presets:
                return presets
    return _builtin_fallback()


def _builtin_fallback() -> list[dict]:
    return [
        {"id": f"{lang}-default", "lang": lang, "name": "默认", "default": True, "prompt": text}
        for lang, text in _FALLBACK.items()
    ]


def presets_for(lang: str) -> list[dict]:
    return [item for item in load_presets() if item["lang"] in ("", lang)]


def default_prompt(lang: str) -> str:
    items = presets_for(lang)
    for item in items:
        if item["default"]:
            return item["prompt"]
    if items:
        return items[0]["prompt"]
    return _FALLBACK.get(lang, _FALLBACK["en"])


def find_preset(lang: str, preset_id: str) -> Optional[dict]:
    for item in presets_for(lang):
        if item["id"] == preset_id:
            return item
    return None


def read_import_file(path: Path) -> list[dict]:
    """导入 .json 提示词模板（presets 列表或单个带 prompt 的对象）。"""
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("提示词模板只支持 .json 文件（在界面里点「导出…」可以生成一份模板）")
    presets = _read(path)
    if presets:
        return presets
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"不是有效的 JSON：{exc}") from exc
    if isinstance(data, dict) and str(data.get("prompt", "")).strip():
        return [
            {
                "id": "custom",
                "lang": "",
                "name": name_of(data),
                "default": False,
                "prompt": str(data["prompt"]).strip(),
            }
        ]
    raise ValueError("JSON 里没有找到提示词（需要 presets 列表或带 prompt 字段的对象）")


def save_template(path: Path, lang: str, name: str, prompt: str) -> Path:
    """把当前提示词导出成一份可直接再导入的 .json 模板。"""
    path = Path(path)
    if path.suffix.lower() != ".json":
        path = path.with_suffix(".json")
    data = {
        "_comment": (
            "PdfTool 翻译提示词模板。lang 填 en 或 ja，留空表示两种语言都显示；"
            "default 为 true 时作为该语言的默认提示词。"
        ),
        "presets": [
            {
                "id": f"user-{datetime.now():%Y%m%d%H%M%S}",
                "lang": lang,
                "name": name,
                "default": False,
                "prompt": prompt,
            }
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
