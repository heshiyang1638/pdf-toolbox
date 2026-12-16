"""模型仓库：离线 OCR / 翻译模型统一存放、下载与转换。

设计要点：

- 模型目录只放模型文件（权重、GGUF），OCR / 翻译用的 Python 库装在运行环境里，
  不往 ``models`` 里塞，方便整目录备份和迁移。
- 默认目录：源码运行时是项目根 ``models``，打包版是 exe 旁边的 ``models``；
  ``PDFTOOL_MODELS_DIR`` 可以覆盖。
- 下载源可选 hf-mirror.com（推荐）、huggingface.co、ModelScope 魔搭，全部只用
  标准库实现，不额外依赖。
- 单文件模型（如 Sakura 7B 的 GGUF）直接下到 ``models/llm/<key>/``，也支持用户
  把已经下载好的文件「导入」进来。
- CTranslate2 模型由 transformers 模型转换而来，转换后的目录带一个
  ``pdftool_model.json`` 描述文件，运行时不猜模型类型。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ..core.logging_setup import Timer

HF_ENDPOINT = os.environ.get("PDFTOOL_HF_ENDPOINT", "https://hf-mirror.com").strip() or "https://hf-mirror.com"

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]

logger = logging.getLogger("pdftool.models")

# ==================== 下载源 ====================


DOWNLOAD_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("hf-mirror", "hf-mirror.com（国内镜像，推荐）", "https://hf-mirror.com"),
    ("huggingface", "huggingface.co（官方，需能访问外网）", "https://huggingface.co"),
    ("modelscope", "ModelScope 魔搭（国内社区）", "https://modelscope.cn"),
)


def download_source(key: str) -> tuple[str, str, str]:
    for item in DOWNLOAD_SOURCES:
        if item[0] == key:
            return item
    return DOWNLOAD_SOURCES[0]


def source_endpoint(key: str) -> str:
    return download_source(key)[2]


def source_label(key: str) -> str:
    return download_source(key)[1]



# ==================== 目录 ====================


def models_root() -> Path:
    """模型根目录：环境变量 > 打包版 exe 同级 > 源码项目根目录。"""
    env = os.environ.get("PDFTOOL_MODELS_DIR", "").strip()
    if env:
        root = Path(env)
    elif getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent / "models"
    else:
        root = Path(__file__).resolve().parents[2] / "models"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return root


def hf_home() -> Path:
    path = models_root() / "hf"
    path.mkdir(parents=True, exist_ok=True)
    return path


def translate_dir() -> Path:
    path = models_root() / "translate"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ocr_models_dir() -> Path:
    path = models_root() / "ocr"
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_hf_environment() -> None:
    """在导入 transformers / huggingface_hub 之前把缓存指到模型目录。"""
    os.environ.setdefault("HF_HOME", str(hf_home()))
    os.environ.setdefault("HF_HUB_CACHE", str(hf_home() / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home() / "hub"))
    os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)
    # 国内网络下镜像优先；用户也可以用 PDFTOOL_HF_ENDPOINT 覆盖
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def read_model_metadata(path: Path) -> dict:
    meta = Path(path) / "pdftool_model.json"
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_model_metadata(path: Path, data: dict) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)
    (Path(path) / "pdftool_model.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def is_ct2_model(path: Path) -> bool:
    return (Path(path) / "model.bin").exists() and (Path(path) / "config.json").exists()


# ==================== 模型目录清单 ====================


@dataclass(frozen=True)
class ModelEntry:
    """可下载的模型条目。"""

    key: str
    label: str
    kind: str  # ocr / mt / llm
    repo: str
    size_mb: int
    note: str = ""
    source_lang: str = ""
    # mt 模型转换后写入的描述（kind: marian / m2m100 / nllb）
    mt_kind: str = ""
    quantize: bool = True
    folder: str = ""  # ocr 模型解包到 models/ocr/<folder>；root_level=True 时解到 models/<folder>
    root_level: bool = False
    fields: tuple[str, ...] = field(default_factory=tuple)
    # 单文件模型（GGUF 等）明确列出文件名；为空表示整仓库多文件下载
    files: tuple[str, ...] = field(default_factory=tuple)
    # 下载后怎么用 / 手动导入时文件该放哪，显示在模型行里
    runtime: str = ""
    manual_hint: str = ""
    # 固定下载源（留空 = 跟随界面上的下载源）；PP-OCRv6 的 onnx 只在 ModelScope 有
    source: str = ""


CATALOG: tuple[ModelEntry, ...] = (
    ModelEntry(
        key="manga_ocr_base",
        label="manga-ocr 日语漫画模型",
        kind="ocr",
        repo="kha-white/manga-ocr-base",
        size_mb=400,
        note="日语漫画/竖排文字专用；识别整块气泡，配合气泡检测使用",
        folder="manga-ocr-base",
        fields=("ja",),
    ),
    ModelEntry(
        key="hayai_ocr_v2",
        label="Hayai OCR v2（日/中/韩）",
        kind="ocr",
        repo="JustANormalTinkerer/hayai-ocr-v2",
        size_mb=450,
        note="manga-ocr 的加速分支，支持日中韩，竖排横排都能认",
        folder="hayai-ocr-v2",
        fields=("ja",),
    ),
    ModelEntry(
        key="opus_en_zh",
        label="OPUS-MT 英→中（离线，约 300 MB）",
        kind="mt",
        repo="Helsinki-NLP/opus-mt-en-zh",
        size_mb=310,
        note="轻量本地翻译模型，适合英译中；下载后自动转 CTranslate2 int8",
        source_lang="en",
        mt_kind="marian",
    ),
    ModelEntry(
        key="m2m100_418m",
        label="M2M100 418M 多语种（约 1.8 GB）",
        kind="mt",
        repo="facebook/m2m100_418M",
        size_mb=1800,
        note="支持 100 种语言，日→中可用；体积和速度介于 OPUS 与 NLLB 之间",
        source_lang="",
        mt_kind="m2m100",
    ),
    ModelEntry(
        key="nllb_600m",
        label="NLLB-200 600M 多语种（约 2.4 GB，推荐日译中）",
        kind="mt",
        repo="facebook/nllb-200-distilled-600M",
        size_mb=2400,
        note="Meta 多语种模型，日→中/英→中效果均衡，是目前离线日译中的首选",
        source_lang="",
        mt_kind="nllb",
    ),
    ModelEntry(
        key="sakura_7b",
        label="Sakura-GalTransl 7B v3.7（日→中，GGUF 单文件）",
        kind="llm",
        repo="SakuraLLM/Sakura-GalTransl-7B-v3.7",
        files=("Sakura-Galtransl-7B-v3.7.gguf",),
        size_mb=5964,
        note="日系 ACG / 轻小说文本专用微调模型，口语、敬语和梗的处理比通用模型自然；"
        "下载的是 GGUF 单文件，可用 LM Studio 或 llama.cpp 加载",
        runtime="LM Studio / llama.cpp",
        manual_hint="导入后在 LM Studio 里加载该 .gguf 并启动本地服务（默认地址 "
        "http://127.0.0.1:1234/v1），再回到「OCR 识别翻译」的翻译服务里选"
        "「Sakura 轻小说模型」。",
    ),
    ModelEntry(
        key="ppocrv6_det",
        label="PP-OCRv6 文本检测 det medium（约 62 MB）",
        kind="ocr",
        repo="RapidAI/RapidOCR",
        size_mb=62,
        note="PP-OCRv6 的第一步：在页面/气泡里找出每一行文字的外框。"
        "和下面的识别模型配套使用，两个都下载后 ONNX 引擎才可用",
        folder="PP-OCRv6",
        root_level=True,
        fields=("en", "zh", "ja"),
        files=("onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx",),
        source="modelscope",
        runtime="ONNX Runtime",
        manual_hint="手动下载：https://modelscope.cn/models/RapidAI/RapidOCR/tree/master/onnx/PP-OCRv6/det"
        "（文件名 PP-OCRv6_det_medium.onnx，放到上面的存放位置）",
    ),
    ModelEntry(
        key="ppocrv6_rec",
        label="PP-OCRv6 文字识别 rec medium（约 77 MB）",
        kind="ocr",
        repo="RapidAI/RapidOCR",
        size_mb=77,
        note="PP-OCRv6 的第二步：把检测到的每一行外框裁出来识别成文字。"
        "和上面的检测模型配套使用，两个都下载后 ONNX 引擎才可用",
        folder="PP-OCRv6",
        root_level=True,
        fields=("en", "zh", "ja"),
        files=("onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx",),
        source="modelscope",
        runtime="ONNX Runtime",
        manual_hint="手动下载：https://modelscope.cn/models/RapidAI/RapidOCR/tree/master/onnx/PP-OCRv6/rec"
        "（文件名 PP-OCRv6_rec_medium.onnx，放到上面的存放位置）",
    ),
)


def entry_urls(entry: ModelEntry, source: str = "hf-mirror") -> list[str]:
    """模型行里显示的下载地址；单文件条目给直链，整仓库条目给仓库页。"""
    chosen = entry.source or source
    if entry.files:
        return [file_url(entry.repo, name, chosen) for name in entry.files]
    key, _label, endpoint = download_source(chosen)
    endpoint = endpoint.rstrip("/")
    if key == "modelscope":
        return [f"{endpoint}/models/{entry.repo}"]
    return [f"{endpoint}/{entry.repo}/tree/main"]


def get_entry(key: str) -> Optional[ModelEntry]:
    for entry in CATALOG:
        if entry.key == key:
            return entry
    return None


def model_path(entry: ModelEntry) -> Path:
    if entry.kind == "llm":
        # 大模型由 LM Studio / llama.cpp 自己的模型目录管理，本程序不保存文件
        raise RuntimeError("大模型不在本程序目录，请用 LM Studio 加载")
    if entry.kind == "ocr":
        if entry.root_level:
            return models_root() / (entry.folder or entry.key)
        return ocr_models_dir() / (entry.folder or entry.key)
    return translate_dir() / entry.key


def is_installed(entry: ModelEntry) -> bool:
    """OCR 模型看目录是否有权重；翻译模型看 ct2 转换结果；外部大模型恒为未下载。"""
    if entry.kind == "llm":
        return False
    path = model_path(entry)
    if entry.kind == "ocr":
        if not path.exists():
            return False
        if entry.files:
            # PP-OCRv6 这种单文件条目：只看清单里的文件名，det / rec 可以分开下载
            return all((path / Path(name).name).exists() for name in entry.files)
        return (path / "config.json").exists() or (path / "model.safetensors").exists()
    return is_ct2_model(path / "ct2")


def local_mt_models() -> list[tuple[Path, dict]]:
    """已可用的本地翻译模型（CTranslate2 目录 + 元数据）。"""
    found: list[tuple[Path, dict]] = []
    root = translate_dir()
    if not root.exists():
        return found
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not is_ct2_model(folder / "ct2"):
            continue
        meta = read_model_metadata(folder)
        if not meta:
            meta = {"label": folder.name, "kind": "marian"}
        found.append((folder / "ct2", meta))
    return found


def mt_model_label(path: Path, meta: dict) -> str:
    label = str(meta.get("label") or "").strip()
    if label:
        return label
    entry = get_entry(path.parent.name)
    return entry.label if entry else path.parent.name


# ==================== HTTP 下载 ====================


# 同一个仓库里通常同时放 pytorch / tf / flax / rust 四份权重，只下 pytorch 那份，
# 下载量能从 1.4 GB 降到 300 MB 左右。
_SKIP_NAMES = {
    ".gitattributes",
    ".gitignore",
    "readme.md",
    "metadata.json",
    "training_args.bin",
}
_SKIP_SUFFIXES = (".h5", ".msgpack", ".ot", ".onnx", ".ckpt", ".pth", ".gguf")


def _wanted_file(name: str) -> bool:
    lower = name.lower()
    # 仓库返回的文件名不可信：拒绝绝对路径、盘符和 ..，防止写到目标目录之外
    if name.startswith(("/", "\\")) or ":" in name or ".." in Path(name).parts:
        return False
    if lower.startswith(".") or lower in _SKIP_NAMES:
        return False
    if "tf_model" in lower or "flax_model" in lower or "rust_model" in lower:
        return False
    if "onnx" in lower.split("/")[0].lower():
        return False
    return not lower.endswith(_SKIP_SUFFIXES)


def file_url(repo: str, filename: str, source: str = "hf-mirror") -> str:
    """按下载源拼出单个文件的直链（不是网页 blob 地址）。"""
    _key, _label, endpoint = download_source(source)
    endpoint = endpoint.rstrip("/")
    quoted = urllib.parse.quote(filename)
    if _key == "modelscope":
        # ModelScope 的仓库文件直链使用 /models/<repo>/resolve/master/<file>
        return f"{endpoint}/models/{repo}/resolve/master/{quoted}"
    return f"{endpoint}/{repo}/resolve/main/{quoted}?download=true"


def _auth_headers(token: str) -> dict[str, str]:
    headers = {"User-Agent": "PdfTool/1.0"}
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def list_repo_files(repo: str, endpoint: str = HF_ENDPOINT, token: str = "") -> list[tuple[str, int]]:
    """列出仓库文件与大小（拿不到大小就给 0，进度条退化成按文件计数）。"""
    url = f"{endpoint.rstrip('/')}/api/models/{repo}?blobs=true"
    request = urllib.request.Request(url, headers=_auth_headers(token))
    with urllib.request.urlopen(request, timeout=45) as response:
        data = json.loads(response.read().decode("utf-8", "replace"))
    siblings = data.get("siblings") or []
    files: list[tuple[str, int]] = []
    for item in siblings:
        if not isinstance(item, dict):
            continue
        name = str(item.get("rfilename") or "").strip()
        if not name or name.endswith("/") or name in (".gitattributes", ".gitignore"):
            continue
        size = item.get("size")
        try:
            size_int = int(size) if size else 0
        except (TypeError, ValueError):
            size_int = 0
        files.append((name, size_int))
    return files


def _stream_download(
    url: str,
    dest: Path,
    token: str,
    progress: Optional[ProgressFn],
    is_cancelled: Optional[CancelFn],
    done_before: int,
    total: int,
    label: str,
) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".part")
    last_error: Optional[Exception] = None
    for attempt in range(3):
        # 断点续传：.part 已有内容时带 Range 只下剩下的部分；服务端不支持 Range
        # 就退回从头下载。
        resume_from = temp.stat().st_size if temp.exists() else 0
        headers = _auth_headers(token)
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"
        request = urllib.request.Request(url, headers=headers)
        done = 0
        expected = 0
        try:
            with urllib.request.urlopen(request, timeout=90) as response, open(
                temp, "ab" if resume_from else "wb"
            ) as handle:
                status = getattr(response, "status", 200)
                if resume_from and status != 206:
                    # 服务端忽略了 Range，返回的是完整文件，必须清空重写
                    resume_from = 0
                    handle.close()
                    with open(temp, "wb") as overwrite:
                        overwrite.close()
                    raise ConnectionError("服务端不支持断点续传，重新下载")
                length = int(response.headers.get("Content-Length") or 0)
                expected = resume_from + length if length > 0 else 0
                progress_total = total if total > 0 else expected
                while True:
                    if is_cancelled and is_cancelled():
                        raise RuntimeError("操作已取消")
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if progress:
                        current = done_before + resume_from + done
                        shown = f"{label} · {current / 1024 / 1024:.1f} MB"
                        if progress_total > 0:
                            shown += f" / {progress_total / 1024 / 1024:.1f} MB"
                        progress(current, progress_total, shown)
            if expected and resume_from + done != expected:
                raise ConnectionError("下载不完整，将从断点继续")
        except RuntimeError:
            raise
        except urllib.error.HTTPError as exc:
            # 镜像站偶尔限流（429）或返回 5xx，退避后重试，避免大文件下到一半失败。
            if exc.code == 429 or 500 <= exc.code < 600:
                last_error = exc
                time.sleep(4 + attempt * 8)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            time.sleep(4 + attempt * 8)
            continue
        temp.replace(dest)
        return resume_from + done
    if temp.exists():
        try:
            temp.unlink()
        except OSError:
            pass
    raise RuntimeError(f"下载失败：{last_error}")


def download_repo(
    entry_or_repo,
    target: Optional[Path] = None,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
    token: str = "",
    source: str = "hf-mirror",
) -> Path:
    """把 HF 仓库完整下载到 target 目录（默认按清单目录）。"""
    if isinstance(entry_or_repo, ModelEntry):
        entry = entry_or_repo
        repo = entry.repo
        target = target or (model_path(entry) / "hf" if entry.kind == "mt" else model_path(entry))
        if entry.files:
            return download_files(entry, target, progress, is_cancelled, token=token, source=source)
    else:
        entry = None
        repo = str(entry_or_repo)
        target = target or (translate_dir() / repo.replace("/", "_"))
    if download_source(source)[0] == "modelscope":
        raise RuntimeError(
            "ModelScope 暂不支持整仓库列举下载，请改用 hf-mirror.com 或 huggingface.co；"
            "单文件模型（如 Sakura GGUF）可以选 ModelScope。"
        )
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    endpoint = source_endpoint(source)
    try:
        listing = list_repo_files(repo, endpoint=endpoint, token=token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"{source_label(source)} 上找不到仓库 {repo}，请换一个下载源试试。"
            ) from exc
        raise RuntimeError(f"查询仓库失败（HTTP {exc.code}）：{repo}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"无法连接 {source_label(source)}：{exc}") from exc
    files = [(name, size) for name, size in listing if _wanted_file(name)]
    if not files:
        raise RuntimeError(f"仓库 {repo} 没有可下载的文件")
    total = sum(size for _, size in files)
    done = 0
    for index, (name, size) in enumerate(files, start=1):
        if is_cancelled and is_cancelled():
            raise RuntimeError("操作已取消")
        local_file = target / name
        # 上次下载中断（比如镜像限流）时，已经完整的文件直接跳过，不重复下 2 GB 权重。
        if size and local_file.exists() and local_file.stat().st_size == size:
            done += size
            if progress:
                progress(done, total, f"已存在（{index}/{len(files)}）：{name}")
            continue
        label = f"下载 {repo}（{index}/{len(files)}）：{name}"
        if progress:
            progress(done, total, label)
        before = done
        written = _stream_download(
            file_url(repo, name, source),
            target / name,
            token,
            progress,
            is_cancelled,
            done_before=done,
            total=total,
            label=label,
        )
        done = before + written
    if progress:
        progress(total or done, total or done, f"{repo} 下载完成")
    return target


def download_files(
    entry: ModelEntry,
    target: Optional[Path] = None,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
    token: str = "",
    source: str = "hf-mirror",
) -> Path:
    """下载清单里明确列出的单文件模型（GGUF 等），目标目录由条目决定。"""
    if not entry.files:
        raise RuntimeError(f"{entry.label} 没有配置可下载的文件")
    target = Path(target or model_path(entry))
    target.mkdir(parents=True, exist_ok=True)
    total = len(entry.files)
    chosen = entry.source or source
    for index, name in enumerate(entry.files, start=1):
        if is_cancelled and is_cancelled():
            raise RuntimeError("操作已取消")
        # 仓库里的路径可能带子目录（onnx/PP-OCRv6/det/...），本地只保留文件名
        short = Path(name).name
        dest = target / short
        if dest.exists() and dest.stat().st_size > 0:
            if progress:
                progress(index, total, f"已存在：{short}")
            continue
        label = f"下载 {entry.label}（{index}/{total}）：{short}"
        if progress:
            progress(index - 1, total, label)
        try:
            _stream_download(
                file_url(entry.repo, name, chosen),
                dest,
                token,
                progress,
                is_cancelled,
                done_before=0,
                total=0,
                label=label,
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError(
                    f"{source_label(chosen)} 上找不到文件 {name}（仓库 {entry.repo}），"
                    "请换一个下载源重试。"
                ) from exc
            raise
        if progress:
            progress(index, total, f"已下载：{short}")
    if progress:
        progress(total, total, f"{entry.label} 下载完成")
    return target


def import_model(
    entry: ModelEntry,
    source_path,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> Path:
    """把用户已有的模型文件 / 目录复制进模型仓库，返回目标目录。"""
    source = Path(source_path).expanduser()
    if not source.exists():
        raise RuntimeError(f"选择的路径不存在：{source}")
    dest_root = model_path(entry)
    dest_root.mkdir(parents=True, exist_ok=True)

    if source.is_file():
        dest = dest_root / source.name
        if progress:
            progress(0, 1, f"导入模型：{source.name}")
        if source.resolve() != dest.resolve():
            shutil.copy2(source, dest)
        copied = [dest.name]
    else:
        # 用户可能选到上一级目录（里面只有一个模型子目录），自动往下找一层
        if entry.kind == "ocr":
            for candidate in [source, *[p for p in source.iterdir() if p.is_dir()]]:
                if (candidate / "config.json").exists() and (
                    (candidate / "model.safetensors").exists()
                    or (candidate / "pytorch_model.bin").exists()
                ):
                    source = candidate
                    break
        items = [path for path in source.rglob("*") if path.is_file()]
        if not items:
            raise RuntimeError(f"目录里没有文件：{source}")
        copied = []
        for index, path in enumerate(items, start=1):
            if is_cancelled and is_cancelled():
                raise RuntimeError("操作已取消")
            relative = path.relative_to(source)
            dest = dest_root / relative
            if progress:
                progress(index - 1, len(items), f"导入 {relative}（{index}/{len(items)}）")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.resolve() != dest.resolve():
                shutil.copy2(path, dest)
            copied.append(relative.as_posix())
        if progress:
            progress(len(items), len(items), "导入完成")

    write_model_metadata(
        dest_root,
        {
            "key": entry.key,
            "label": entry.label,
            "repo": entry.repo,
            "kind": entry.kind,
            "imported": True,
            "files": copied,
        },
    )
    logger.info("已导入模型 %s：%s", entry.key, source)
    return dest_root


# ==================== CTranslate2 转换 ====================


def convert_to_ct2(
    hf_dir: Path,
    out_dir: Path,
    quantization: str = "int8",
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> Path:
    """用 ctranslate2 自带的转换器把 transformers 模型转成 CT2 目录。"""
    try:
        from ctranslate2.converters import TransformersConverter
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "转换模型需要 ctranslate2 与 transformers，请先在依赖管理中安装。\n"
            f"原始错误：{exc}"
        ) from exc
    if progress:
        progress(0, 0, f"正在转换模型（{quantization}）…")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    converter = TransformersConverter(str(hf_dir))
    converter.convert(str(out_dir), quantization=quantization, force=True)
    if is_cancelled and is_cancelled():
        raise RuntimeError("操作已取消")
    if progress:
        progress(1, 1, "模型转换完成")
    return out_dir


def install_model(
    entry: ModelEntry,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
    token: str = "",
    quantization: str = "int8",
    source: str = "hf-mirror",
) -> Path:
    """下载 +（翻译模型）转换，返回最终可用目录。"""
    if entry.kind == "llm":
        raise RuntimeError("大模型由 LM Studio 管理，请在界面上用「打开下载页」获取")
    root = model_path(entry)
    timer = Timer()
    logger.info("开始下载模型 %s（源：%s）", entry.key, source_label(source))
    if entry.kind == "ocr":
        if entry.files:
            # PP-OCRv6 这类只在仓库子目录里放单文件的模型，直接按清单下载
            download_files(entry, root, progress, is_cancelled, token=token, source=source)
            write_model_metadata(root, {"key": entry.key, "repo": entry.repo, "kind": "ocr"})
        else:
            download_repo(entry, root, progress, is_cancelled, token=token, source=source)
            write_model_metadata(root, {"key": entry.key, "repo": entry.repo, "kind": "ocr"})
        logger.info("模型安装完成：%s → %s，耗时 %s", entry.key, root, timer.text())
        return root

    hf_dir = download_repo(entry, root / "hf", progress, is_cancelled, token=token, source=source)
    ct2_dir = root / "ct2"
    if not is_ct2_model(ct2_dir):
        convert_to_ct2(hf_dir, ct2_dir, quantization=quantization, progress=progress, is_cancelled=is_cancelled)
    write_model_metadata(
        root,
        {
            "key": entry.key,
            "label": entry.label,
            "repo": entry.repo,
            "kind": "mt",
            "mt_kind": entry.mt_kind or "marian",
            "source_lang": entry.source_lang,
            "quantization": quantization,
        },
    )
    logger.info("模型安装完成：%s → %s，耗时 %s", entry.key, ct2_dir, timer.text())
    return ct2_dir


def delete_model(entry: ModelEntry) -> None:
    path = model_path(entry)
    if entry.files and path.exists():
        # det / rec 共用一个目录，只删自己清单里的文件，另一个还能继续用
        for name in entry.files:
            item = path / Path(name).name
            if item.exists():
                item.unlink()
        # det / rec 都删掉后，目录里只剩安装时写的元数据，一并清掉
        if not any(item.suffix.lower() == ".onnx" for item in path.iterdir()):
            meta = path / "pdftool_model.json"
            if meta.exists():
                meta.unlink()
        if not any(path.iterdir()):
            path.rmdir()
        return
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def model_size_mb(path: Path) -> int:
    total = 0
    try:
        for file in Path(path).rglob("*"):
            if file.is_file():
                total += file.stat().st_size
    except OSError:
        pass
    return int(total / 1024 / 1024)
