"""按需安装运行库：从 PyPI 镜像下载 wheel，解压到应用目录的 deps 里。

打包后的程序没有 pip，也没有 python.exe，所以不走 ``pip install``：
wheel 本身就是 zip，解压后把目录加入 ``sys.path`` 即可。

所有文件都在 ``<应用目录>/deps`` 下：

- ``deps/onnxruntime-cpu/onnxruntime/...``
- ``deps/onnxruntime-gpu/onnxruntime/...``（CUDA 12）
- ``deps/onnxruntime-gpu-cu13/onnxruntime/...``（CUDA 13）
- ``deps/installed.json`` 记录版本与当前启用项
- ``deps/_downloads`` 临时下载目录，安装成功后自动删除 wheel

卸载时删掉应用文件夹即可，不会往系统目录或用户目录写任何东西。
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .logging_setup import Timer

logger = logging.getLogger("pdftool.runtime")

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]

_USER_AGENT = "PdfTool/1.0"
_DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
_FALLBACK_JSON = "https://pypi.org/pypi"
_PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"

# os.add_dll_directory 返回的句柄必须一直持有，否则目录会重新从搜索路径移除
_DLL_HANDLES: list[object] = []
_ACTIVATED: set[str] = set()
# 已经前插到 PATH 的 CUDA 目录，重复 activate 时不再叠加
_PATH_ADDED: set[str] = set()


@dataclass(frozen=True)
class RuntimeSpec:
    key: str
    label: str
    project: str
    version: str
    size_hint: str
    note: str


SPECS: tuple[RuntimeSpec, ...] = (
    RuntimeSpec(
        key="onnxruntime-cpu",
        label="ONNX Runtime CPU 版",
        project="onnxruntime",
        version="1.23.2",
        size_hint="约 13 MB 下载 / 约 40 MB 安装",
        note="所有电脑都能用；比 GPU 版慢一些，但不需要显卡驱动。",
    ),
    RuntimeSpec(
        key="onnxruntime-gpu",
        label="ONNX Runtime GPU 版（CUDA 12）",
        project="onnxruntime-gpu",
        version="1.23.2",
        size_hint="约 233 MB 下载 / 约 390 MB 安装",
        note="需要 CUDA 12 + cuDNN 9；缺运行库时自动退回 CPU。",
    ),
    RuntimeSpec(
        key="onnxruntime-gpu-cu13",
        label="ONNX Runtime GPU 版（CUDA 13）",
        project="onnxruntime-gpu",
        version="1.32.0",
        size_hint="约 151 MB 下载 / 约 226 MB 安装",
        note="需要 CUDA 13 + cuDNN 9、驱动 580 以上；缺运行库时自动退回 CPU。",
    ),
)

# 三个可选运行库：CPU、GPU（CUDA 12）、GPU（CUDA 13）
GPU_KEYS = {"onnxruntime-gpu": 12, "onnxruntime-gpu-cu13": 13}

_REQUIRED_DIR = "onnxruntime"
_REQUIRED_CAPI = Path("onnxruntime") / "capi"


def spec(key: str) -> Optional[RuntimeSpec]:
    for item in SPECS:
        if item.key == key:
            return item
    return None


# ==================== 本机显卡 / CUDA 环境 ====================

# ONNX Runtime 的 CUDA 版启动时要加载这几个 DLL，缺一个就用不了显卡
_CUDA_DLLS: dict[int, tuple[str, ...]] = {
    12: ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"),
    13: ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"),
}
_CUDNN_DLL = "cudnn64_9.dll"
_CUDA13_MIN_DRIVER = 580


@dataclass(frozen=True)
class CudaEnv:
    """本机显卡与 CUDA 运行库的检测结果。"""

    gpu: str = ""
    driver: str = ""
    cuda12: str = ""
    cuda13: str = ""
    cudnn: tuple[str, ...] = ()

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpu)

    @property
    def driver_major(self) -> int:
        match = re.match(r"(\d+)", self.driver or "")
        return int(match.group(1)) if match else 0

    def cuda_dir(self, major: int) -> str:
        if major == 12:
            return self.cuda12
        if major == 13:
            return self.cuda13
        return ""

    @property
    def cudnn_ok(self) -> bool:
        return bool(self.cudnn)


def _dedup_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for path in paths:
        key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _search_bins() -> list[Path]:
    """可能放着 CUDA / cuDNN DLL 的目录：安装目录、CUDA_PATH*、PATH。"""
    folders: list[Path] = []
    for base in (
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramFiles(x86)"),
        r"C:\Program Files",
        r"D:\Program Files",
    ):
        if not base:
            continue
        root = Path(base) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir() and (child / "bin").is_dir():
                folders.append(child / "bin")
    for name, value in os.environ.items():
        if name.upper().startswith("CUDA_PATH") and value.strip():
            bin_dir = Path(value.strip()) / "bin"
            if bin_dir.is_dir():
                folders.append(bin_dir)
    for part in os.environ.get("PATH", "").split(os.pathsep):
        if part.strip() and Path(part.strip()).is_dir():
            folders.append(Path(part.strip()))
    return _dedup_paths(folders)


def _query_nvidia_smi() -> tuple[str, str]:
    if os.name != "nt":
        return "", ""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return "", ""
    if completed.returncode != 0:
        return "", ""
    lines = [line for line in (completed.stdout or "").splitlines() if line.strip()]
    if not lines:
        return "", ""
    name, _sep, driver = lines[0].partition(",")
    return name.strip(), driver.strip()


_CUDA_CACHE: Optional[CudaEnv] = None


def detect_cuda(force: bool = False) -> CudaEnv:
    """检测显卡（nvidia-smi）与 CUDA 12/13、cuDNN 9 的 DLL；结果会缓存。"""
    global _CUDA_CACHE
    if _CUDA_CACHE is not None and not force:
        return _CUDA_CACHE
    gpu, driver = _query_nvidia_smi()
    cuda12 = ""
    cuda13 = ""
    cudnn: list[str] = []
    for folder in _search_bins():
        if not cuda12 and all((folder / name).is_file() for name in _CUDA_DLLS[12]):
            cuda12 = str(folder)
        if not cuda13 and all((folder / name).is_file() for name in _CUDA_DLLS[13]):
            cuda13 = str(folder)
        if (folder / _CUDNN_DLL).is_file() and str(folder) not in cudnn:
            cudnn.append(str(folder))
    _CUDA_CACHE = CudaEnv(
        gpu=gpu, driver=driver, cuda12=cuda12, cuda13=cuda13, cudnn=tuple(cudnn)
    )
    return _CUDA_CACHE


def recommended_key(env: Optional[CudaEnv] = None) -> str:
    """按本机环境给出推荐项：有对应 CUDA 就用 GPU 版，否则 CPU 版。"""
    info = env or detect_cuda()
    if not info.has_gpu:
        return "onnxruntime-cpu"
    driver_ok = not info.driver_major or info.driver_major >= _CUDA13_MIN_DRIVER
    if info.cudnn_ok and info.cuda13 and driver_ok:
        return "onnxruntime-gpu-cu13"
    if info.cudnn_ok and info.cuda12:
        return "onnxruntime-gpu"
    return "onnxruntime-cpu"


def cuda_summary(env: Optional[CudaEnv] = None) -> str:
    """给界面看的本机环境摘要。"""
    info = env or detect_cuda()
    if not info.has_gpu:
        return "本机环境：未检测到 NVIDIA 显卡（或显卡驱动未安装）。"
    driver = f"，驱动 {info.driver}" if info.driver else ""
    return (
        f"本机显卡：{info.gpu}{driver}\n"
        f"CUDA 12 运行库：{'已检测到' if info.cuda12 else '未检测到'}　"
        f"CUDA 13 运行库：{'已检测到' if info.cuda13 else '未检测到'}　"
        f"cuDNN 9：{'已检测到' if info.cudnn_ok else '未检测到'}"
    )


def recommendation_note(env: Optional[CudaEnv] = None) -> str:
    info = env or detect_cuda()
    key = recommended_key(info)
    if key == "onnxruntime-gpu-cu13":
        return "推荐：GPU 版（CUDA 13）——本机已有 CUDA 13 + cuDNN 9，可用显卡加速。"
    if key == "onnxruntime-gpu":
        return "推荐：GPU 版（CUDA 12）——本机已有 CUDA 12 + cuDNN 9，可用显卡加速。"
    if not info.has_gpu:
        return "推荐：CPU 版——没有检测到 NVIDIA 显卡。"
    if not info.cudnn_ok and not (info.cuda12 or info.cuda13):
        return (
            "推荐：CPU 版——检测到 NVIDIA 显卡，但未检测到 CUDA 12/13 运行库和 cuDNN 9；"
            "补齐后可改用 GPU 版。"
        )
    if not info.cudnn_ok:
        return "推荐：CPU 版——缺少 cuDNN 9（cudnn64_9.dll）；补齐后可改用 GPU 版。"
    if info.cuda13 and info.driver_major and info.driver_major < _CUDA13_MIN_DRIVER:
        return "推荐：CPU 版——CUDA 13 需要 580 以上驱动，当前驱动偏旧。"
    return "推荐：CPU 版——未检测到 CUDA 12/13 运行库，补齐后可改用 GPU 版。"


def active_warning(key: str = "", env: Optional[CudaEnv] = None) -> str:
    """当前启用 GPU 版但本机缺运行库时，给出提示；正常返回空字符串。"""
    info = env or detect_cuda()
    key = key or active_key()
    major = GPU_KEYS.get(key, 0)
    if not major:
        return ""
    label = f"CUDA {major}"
    missing: list[str] = []
    if not info.cuda_dir(major):
        missing.append(f"{label} 运行库")
    if not info.cudnn_ok:
        missing.append("cuDNN 9")
    if not missing:
        return ""
    return (
        f"当前启用的是 GPU 版（{label}），但本机未检测到 " + "、".join(missing) +
        "，ONNX 会退回 CPU 运行；装好后重启程序即可启用显卡加速。"
    )


# ==================== 目录与清单 ====================


def deps_root() -> Path:
    """运行库目录：环境变量 > 打包版 exe 同级 > 源码项目根目录。"""
    env = os.environ.get("PDFTOOL_DEPS_DIR", "").strip()
    if env:
        root = Path(env)
    elif getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent / "deps"
    else:
        root = Path(__file__).resolve().parents[2] / "deps"
    root.mkdir(parents=True, exist_ok=True)
    return root


def install_dir(key: str) -> Path:
    return deps_root() / key


def _downloads_dir() -> Path:
    path = deps_root() / "_downloads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _manifest_path() -> Path:
    return deps_root() / "installed.json"


def read_manifest() -> dict:
    path = _manifest_path()
    if not path.exists():
        return {"version": 1, "active": "", "components": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "active": "", "components": {}}
    if not isinstance(data, dict):
        return {"version": 1, "active": "", "components": {}}
    data.setdefault("version", 1)
    data.setdefault("active", "")
    data.setdefault("components", {})
    return data


def _write_manifest(data: dict) -> None:
    path = _manifest_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def installed_components() -> dict[str, dict]:
    """已安装的组件（以清单为准，同时要求目录真的存在）。"""
    data = read_manifest()
    result: dict[str, dict] = {}
    for key, info in (data.get("components") or {}).items():
        if isinstance(info, dict) and install_dir(key).is_dir():
            result[key] = info
    return result


_TAG_CACHE: dict[str, tuple[float, int, frozenset[str]]] = {}


def python_tags(key: str) -> set[str]:
    """读出运行库扩展模块链接的 Python 版本，如 cp312。

    onnxruntime 的 pyd 文件名没有 ABI 后缀（onnxruntime_pybind11_state.pyd），
    只能从文件里引用的 python3XX.dll 判断。
    """
    tags: set[str] = set()
    capi = install_dir(key) / _REQUIRED_CAPI
    if not capi.is_dir():
        return tags
    for item in capi.glob("*.pyd"):
        try:
            stat = item.stat()
        except OSError:
            continue
        cached = _TAG_CACHE.get(str(item))
        if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
            tags.update(cached[2])
            continue
        found = {
            part
            for part in item.stem.split(".")
            if len(part) == 5 and part.startswith("cp") and part[2:].isdigit()
        }
        if not found:
            try:
                found = {
                    f"cp3{match.group(1).decode()}"
                    for match in re.finditer(rb"python3(\d{1,2})\.dll", item.read_bytes())
                }
            except OSError:
                pass
        _TAG_CACHE[str(item)] = (stat.st_mtime, stat.st_size, frozenset(found))
        tags.update(found)
    return tags


def is_compatible(key: str) -> bool:
    """旧版 Python 下载的运行库（如 cp310）在当前解释器里 import 不了。"""
    tags = python_tags(key)
    return not tags or _PY_TAG in tags


def active_key() -> str:
    data = read_manifest()
    components = installed_components()
    active = str(data.get("active") or "")
    if active in components and is_compatible(active):
        return active
    for key in components:
        if is_compatible(key):
            return key
    return ""


def set_active(key: str) -> None:
    if key not in installed_components():
        raise RuntimeError(f"{key} 还没有安装")
    if not is_compatible(key):
        raise RuntimeError(f"{key} 是用旧版 Python 下载的，请重新下载")
    data = read_manifest()
    data["active"] = key
    _write_manifest(data)
    activate()


def _add_dll_dir(folder: str) -> None:
    if not folder or not hasattr(os, "add_dll_directory"):
        return
    if folder in _ACTIVATED or not Path(folder).is_dir():
        return
    try:
        _DLL_HANDLES.append(os.add_dll_directory(folder))
        _ACTIVATED.add(folder)
    except OSError as exc:
        logger.warning("注册 DLL 目录失败 %s：%s", folder, exc)


def _activate_cuda(key: str) -> None:
    """按启用的 GPU 版本，把对应的 CUDA / cuDNN 目录加入 DLL 搜索路径。"""
    major = GPU_KEYS.get(key, 0)
    if not major:
        return
    info = detect_cuda()
    folders = [info.cuda_dir(major), *info.cudnn]
    for folder in folders:
        _add_dll_dir(folder)
    fresh = [folder for folder in folders if folder and folder not in _PATH_ADDED]
    if fresh:
        os.environ["PATH"] = os.pathsep.join(fresh) + os.pathsep + os.environ.get("PATH", "")
        _PATH_ADDED.update(fresh)


_LAST_ACTIVE_LOG: Optional[str] = None


def activate() -> str:
    """把当前组件加入 sys.path 与 DLL 搜索目录；可重复调用。"""
    global _LAST_ACTIVE_LOG
    activate_python_deps()
    key = active_key()
    if not key:
        if _LAST_ACTIVE_LOG is None:
            logger.info(
                "未启用内置 ONNX Runtime（deps 为空或与当前 Python 不匹配），"
                "将尝试系统环境或其它 OCR 引擎"
            )
        _LAST_ACTIVE_LOG = ""
        return ""
    base = install_dir(key)
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    _add_dll_dir(str(base))
    _add_dll_dir(str(base / _REQUIRED_CAPI))
    _activate_cuda(key)
    if key != _LAST_ACTIVE_LOG:
        major = GPU_KEYS.get(key, 0)
        if major:
            env = detect_cuda()
            logger.info(
                "启用 ONNX Runtime：%s（CUDA %d）；本机环境：%s",
                key,
                major,
                cuda_summary(env),
            )
            if not env.cuda_dir(major) or not env.cudnn_ok:
                logger.warning(
                    "未检测到 CUDA %d 或 cuDNN 9，GPU 版运行库会回退到 CPU", major
                )
        else:
            logger.info("启用 ONNX Runtime：%s（CPU 推理，不使用 CUDA）", key)
        _LAST_ACTIVE_LOG = key
    return key


# ==================== 深度 OCR 的 Python 依赖（pip 安装到 deps/py） ====================

# 这两个引擎依赖 PyTorch，体积大且版本随 Python 版本变化，所以不随包分发，
# 用户点「安装」时用内置的 pip 下载到 deps/py；删掉应用文件夹即全部卸载。
PYTHON_ENGINES: dict[str, tuple[str, str, str]] = {
    "manga_ocr": ("manga-ocr", "manga_ocr", "约 1.5 GB（含 PyTorch CPU 版）"),
    "hayai_ocr": ("hayai-ocr", "hayai_ocr", "约 1.6 GB（含 PyTorch CPU 版）"),
}
_PYTORCH_CU121 = "https://download.pytorch.org/whl/cu121"
_PIP_FALLBACK_INDEX = "https://pypi.org/simple"
_MIN_GPU_DRIVER = 527


def python_deps_dir() -> Path:
    return deps_root() / "py"


def python_deps_installed() -> bool:
    base = python_deps_dir()
    return base.is_dir() and any(base.iterdir())


def activate_python_deps() -> None:
    """把 deps/py 追加到 sys.path，并注册 PyTorch 的 DLL 目录；可重复调用。

    追加在末尾而不是最前面：torch/transformers 从 deps 里找，
    numpy / Pillow 等继续用程序内置的版本，避免盖掉打包时的组合。
    """
    base = python_deps_dir()
    if not base.is_dir():
        return
    if str(base) not in sys.path:
        sys.path.append(str(base))
    for extra in (base / "torch" / "lib", base / "torchvision"):
        _add_dll_dir(str(extra))


def gpu_torch_supported(env: Optional[CudaEnv] = None) -> tuple[bool, str]:
    """GPU 版 PyTorch（cu121）是否可用：需要 NVIDIA 显卡 + 足够新的驱动。"""
    info = env or detect_cuda()
    if not info.has_gpu:
        return False, "未检测到 NVIDIA 显卡，只能安装 CPU 版"
    if info.driver_major and info.driver_major < _MIN_GPU_DRIVER:
        return False, (
            f"显卡驱动 {info.driver} 太旧（GPU 版需要 {_MIN_GPU_DRIVER} 以上），建议用 CPU 版"
        )
    return True, f"检测到 {info.gpu}，驱动 {info.driver or '未知'}，可安装 GPU 版"


class _EmptyFinder:
    """distlib 会枚举自己的 .exe 启动器；冻结环境里给个空实现。"""

    def iterator(self, *_args, **_kwargs):
        return iter(())


def _prepare_pip() -> None:
    """打包版没有 python.exe / pip 命令行，distlib 也找不到自己的 loader。

    在进程内调用 pip 前打两个补丁：空资源查找器 + 跳过 .exe 启动器生成。
    依赖只需要能被 import，不需要命令行脚本。
    """
    if not getattr(sys, "frozen", False):
        return
    try:
        import pip._vendor.distlib.resources as resources

        resources.finder = lambda _package: _EmptyFinder()
        import pip._vendor.distlib.scripts as scripts

        class _NoScripts:
            def __init__(self, *args, **kwargs):
                pass

            def make(self, *args, **kwargs):
                return []

            def make_multiple(self, *args, **kwargs):
                return []

        scripts.ScriptMaker = _NoScripts
    except Exception:  # noqa: BLE001
        logger.debug("pip 兼容补丁失败", exc_info=True)


class _PipOutput:
    """把 pip 输出的每一行转成状态栏文字。"""

    def __init__(self, report: Callable[[int, int, str], None]) -> None:
        self._report = report
        self._buffer = ""
        self._last = ""

    def write(self, text: str) -> int:
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(text)

    def _emit(self, line: str) -> None:
        line = line.strip()
        if not line or line == self._last:
            return
        self._last = line
        self._report(0, 0, line[:120])

    def flush(self) -> None:
        self._emit(self._buffer)
        self._buffer = ""


def _run_pip(args: list[str], report: Callable[[int, int, str], None]) -> int:
    _prepare_pip()
    import contextlib

    from pip._internal.cli.main import main as pip_main

    output = _PipOutput(report)
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            return int(pip_main(args) or 0)
    except SystemExit as exc:
        return int(exc.code or 0)


def _installed_version(name: str) -> str:
    """读 deps/py 里已装包的版本（用于把 GPU 版 torch 钉住，防止被镜像升级成 CPU 版）。"""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return ""


def install_python_engine(
    key: str,
    use_gpu: bool = False,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> str:
    """用内置 pip 把引擎及 PyTorch 安装到 deps/py，返回安装目录。"""
    info = PYTHON_ENGINES.get(key)
    if info is None:
        raise RuntimeError(f"未知的深度 OCR 依赖：{key}")
    project, module, _hint = info
    if os.name != "nt":
        raise RuntimeError("目前只支持 Windows")
    cancelled = is_cancelled or (lambda: False)
    timer = Timer()
    target = python_deps_dir()
    target.mkdir(parents=True, exist_ok=True)

    def report(current: int, total: int, message: str) -> None:
        if progress:
            progress(current, total, message)

    index = os.environ.get("PDFTOOL_PYPI_INDEX", "").strip() or _DEFAULT_INDEX
    common = [
        "--target",
        str(target),
        "--upgrade",
        "--no-cache-dir",
        "--no-input",
        "--disable-pip-version-check",
        "--no-warn-script-location",
        "--progress-bar",
        "off",
    ]
    if use_gpu:
        ok, reason = gpu_torch_supported()
        if not ok:
            raise RuntimeError(reason)
        report(0, 0, "正在安装 GPU 版 PyTorch（cu121，下载约 2.5 GB）…")
        code = _run_pip(
            [
                "install",
                *common,
                "--ignore-installed",
                "torch",
                "torchvision",
                "--index-url",
                _PYTORCH_CU121,
            ],
            report,
        )
        if code != 0:
            raise RuntimeError(
                "GPU 版 PyTorch 安装失败（可能是网络问题）。\n可以改用 CPU 版，或稍后重试。"
            )
        # 让下一轮 pip 能识别刚装好的 torch，避免再从镜像装一份 CPU 版
        activate_python_deps()
    if cancelled():
        raise RuntimeError("操作已取消")
    report(0, 0, f"正在安装 {project} 及依赖…")
    args = ["install", *common]
    if not use_gpu:
        args.append("--ignore-installed")
    args.append(project)
    if use_gpu:
        # 镜像里的 torch 可能比 cu121 版更新；钉住已装版本，避免被 --upgrade 换成 CPU 版
        for name in ("torch", "torchvision"):
            version = _installed_version(name)
            if version:
                args.append(f"{name}=={version}")
    code = _run_pip([*args, "-i", index], report)
    if cancelled():
        raise RuntimeError("操作已取消")
    if code != 0 and index != _PIP_FALLBACK_INDEX:
        report(0, 0, "镜像安装失败，改用官方 PyPI 重试…")
        code = _run_pip([*args, "-i", _PIP_FALLBACK_INDEX], report)
        if cancelled():
            raise RuntimeError("操作已取消")
    if code != 0:
        raise RuntimeError(
            f"{project} 安装失败（pip 返回 {code}）。\n"
            "可以换一个网络环境重试，或手动执行：\n"
            f'pip install --target "{target}" {project}'
        )
    activate_python_deps()
    importlib.invalidate_caches()
    try:
        importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"安装完成，但导入 {module} 失败：{exc}") from exc
    logger.info("深度 OCR 依赖安装完成：%s → %s，总耗时 %s", project, target, timer.text())
    report(0, 0, f"安装完成：{project}")
    return str(target)


def remove_python_deps() -> str:
    """删除 deps/py 里的全部 Python 依赖。"""
    target = python_deps_dir()
    if target.exists():
        try:
            shutil.rmtree(target)
        except OSError as exc:
            raise RuntimeError(
                "删除失败：可能还有依赖被占用。\n请关闭程序后手动删除：\n"
                f"{target}"
            ) from exc
    return str(target)


# ==================== 下载 ====================


def _index_url() -> str:
    return (
        os.environ.get("PDFTOOL_PYPI_INDEX", "").strip().rstrip("/")
        or _DEFAULT_INDEX
    )


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def _pick_wheel(version: str, links: list[tuple[str, str]]) -> Optional[tuple[str, str]]:
    """从 [(url, sha256)] 里挑当前 Python + win_amd64 的 wheel。"""
    pattern = re.compile(
        rf"-{re.escape(version)}-{_PY_TAG}-{_PY_TAG}-win_amd64\.whl$", re.IGNORECASE
    )
    for url, digest in links:
        name = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
        if pattern.search(name):
            return url, digest
    return None


def _wheel_from_simple(spec_: RuntimeSpec) -> Optional[tuple[str, str]]:
    index = f"{_index_url()}/{spec_.project}/"
    try:
        html = _fetch(index).decode("utf-8", "ignore")
    except Exception as exc:  # noqa: BLE001
        logger.info("镜像索引不可用：%s（%s）", index, exc)
        return None
    links: list[tuple[str, str]] = []
    for href in re.findall(r'href="([^"]+)"', html):
        digest = ""
        if "#sha256=" in href:
            href, digest = href.split("#sha256=", 1)
            digest = digest.split("&", 1)[0]
        links.append((urllib.parse.urljoin(index, href), digest))
    return _pick_wheel(spec_.version, links)


def _wheel_from_pypi(spec_: RuntimeSpec) -> Optional[tuple[str, str]]:
    url = f"{_FALLBACK_JSON}/{spec_.project}/{spec_.version}/json"
    try:
        data = json.loads(_fetch(url).decode("utf-8", "ignore"))
    except Exception as exc:  # noqa: BLE001
        logger.info("PyPI JSON 不可用：%s（%s）", url, exc)
        return None
    links: list[tuple[str, str]] = []
    for item in data.get("urls", []):
        filename = str(item.get("filename", ""))
        if item.get("packagetype") != "bdist_wheel":
            continue
        if _PY_TAG not in filename or "win_amd64" not in filename:
            continue
        links.append((str(item.get("url", "")), str((item.get("digests") or {}).get("sha256", ""))))
    return _pick_wheel(spec_.version, links)


def wheel_source(spec_: RuntimeSpec) -> tuple[str, str]:
    """返回（下载直链, sha256）。界面也可以用它显示地址。"""
    found = _wheel_from_simple(spec_) or _wheel_from_pypi(spec_)
    if found is None:
        raise RuntimeError(
            f"没有找到 {spec_.label} {spec_.version} 的 Windows x64 安装包。\n"
            f"可以手动打开 {_index_url()}/{spec_.project}/ 下载，"
            f"再解压到 {install_dir(spec_.key)}"
        )
    return found


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(
    url: str,
    dest: Path,
    expected_sha: str,
    progress: Optional[ProgressFn],
    cancelled: Callable[[], bool],
) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        part.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    digest = hashlib.sha256()
    done = 0
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        while True:
            if cancelled():
                handle.close()
                part.unlink(missing_ok=True)
                raise RuntimeError("操作已取消")
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total, f"正在下载… {done / 1048576:.1f} MB")
    if expected_sha and digest.hexdigest().lower() != expected_sha.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError("安装包校验失败（sha256 不一致），请重试")
    os.replace(part, dest)


def _extract(
    wheel: Path,
    target: Path,
    progress: Optional[ProgressFn],
    cancelled: Callable[[], bool],
) -> None:
    temp = target.with_name(target.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as archive:
        members = archive.infolist()
        total = len(members)
        for index, member in enumerate(members, start=1):
            if cancelled():
                shutil.rmtree(temp, ignore_errors=True)
                raise RuntimeError("操作已取消")
            archive.extract(member, temp)
            if progress and (index == total or index % 40 == 0):
                progress(index, total, f"正在解压… {index}/{total}")
    if not (temp / _REQUIRED_DIR).is_dir():
        shutil.rmtree(temp, ignore_errors=True)
        raise RuntimeError("安装包里没有找到 onnxruntime 目录，文件可能已损坏")
    try:
        if target.exists():
            shutil.rmtree(target)
        os.replace(temp, target)
    except OSError as exc:
        shutil.rmtree(temp, ignore_errors=True)
        raise RuntimeError(
            f"替换旧版本失败，可能有程序正在使用这些文件。\n"
            f"请关闭程序后重试，或手动删除 {target}"
        ) from exc


def _dir_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


# ==================== 对外操作 ====================


def install_runtime(
    key: str,
    progress: Optional[ProgressFn] = None,
    is_cancelled: Optional[CancelFn] = None,
) -> str:
    """下载并安装一个运行库，返回安装目录。"""
    spec_ = spec(key)
    if spec_ is None:
        raise RuntimeError(f"未知的运行库：{key}")
    if os.name != "nt":
        raise RuntimeError("目前只支持 Windows 安装包")
    cancelled = is_cancelled or (lambda: False)
    timer = Timer()

    def report(current: int, total: int, message: str) -> None:
        if progress:
            progress(current, total, message)

    logger.info("开始安装运行库：%s %s", spec_.label, spec_.version)
    report(0, 0, f"正在查找 {spec_.label} 的安装包…")
    url, sha = wheel_source(spec_)
    filename = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
    wheel = _downloads_dir() / filename
    if wheel.exists() and sha and _sha256(wheel).lower() == sha.lower():
        report(0, 0, "已找到下载好的安装包，跳过下载")
        logger.info("使用已下载的安装包：%s，跳过下载", filename)
    else:
        report(0, 0, f"正在从 {urllib.parse.urlparse(url).netloc} 下载 {filename}…")
        download_timer = Timer()
        try:
            _download(url, wheel, sha, progress, cancelled)
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"下载失败：{exc}\n"
                f"可以手动打开 {url} 下载，再用压缩软件解压到 {install_dir(key)}"
            ) from exc
        size_mb = wheel.stat().st_size / 1048576 if wheel.exists() else 0
        logger.info(
            "运行库下载完成：%s（%.1f MB），耗时 %s",
            filename,
            size_mb,
            download_timer.text(),
        )

    target = install_dir(key)
    report(0, 0, f"正在解压到 {target}…")
    extract_timer = Timer()
    _extract(wheel, target, progress, cancelled)
    logger.info(
        "运行库解压完成：%s（%.1f MB），耗时 %s",
        target,
        _dir_size(target) / 1048576,
        extract_timer.text(),
    )
    try:
        wheel.unlink()
    except OSError:
        pass

    data = read_manifest()
    components = data.setdefault("components", {})
    components[key] = {
        "version": spec_.version,
        "py_tag": _PY_TAG,
        "installed": time.strftime("%Y-%m-%d %H:%M:%S"),
        "url": url,
        "bytes": _dir_size(target),
    }
    data["active"] = key
    _write_manifest(data)
    activate()
    logger.info(
        "运行库安装完成：%s → %s，总耗时 %s",
        key,
        target,
        timer.text(),
    )
    return str(target)


def remove_runtime(key: str) -> str:
    """删除一个运行库；如果删的是当前项，自动切到另一个已安装项。"""
    target = install_dir(key)
    if target.exists():
        try:
            shutil.rmtree(target)
        except OSError as exc:
            raise RuntimeError(f"删除失败，可能有程序正在使用这些文件：{exc}") from exc
    data = read_manifest()
    components = data.setdefault("components", {})
    components.pop(key, None)
    if data.get("active") == key:
        usable = [item for item in components if is_compatible(item)]
        data["active"] = usable[0] if usable else ""
    _write_manifest(data)
    return str(target)
