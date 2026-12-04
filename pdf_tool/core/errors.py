"""异常类型与友好提示文案。

所有面向用户的错误都收敛成 PdfToolError，UI 层只需要展示 title / detail。
"""

from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path


class PdfToolError(Exception):
    """带友好标题的业务异常。"""

    def __init__(self, title: str, detail: str = "") -> None:
        super().__init__(detail or title)
        self.title = title
        self.detail = detail


class PdfPasswordRequired(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("该 PDF 已加密", detail or "需要输入打开密码后才能继续。")


class PdfPasswordInvalid(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("密码错误", detail or "密码不正确，请重新输入。")


class PdfCorruptError(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("PDF 文件损坏或格式不受支持", detail)


class PdfAccessError(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("无法访问文件", detail)


class PdfRangeError(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("页码范围无效", detail)


class ExportError(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("导出失败", detail)


class DiskSpaceError(PdfToolError):
    def __init__(self, detail: str = "") -> None:
        super().__init__("磁盘空间不足", detail)


def ensure_writable_dir(directory: Path) -> None:
    """确认输出目录存在且可写。"""
    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PdfAccessError(f"无法创建目录：{directory}\n{exc}") from exc
    # 不再写探针文件：本机删除钩子会把任何被删文件送进回收站，
    # 每次保存都会在回收站里留下一个 .pdftool_write_test
    if not os.access(directory, os.W_OK):
        raise PdfAccessError(f"目录不可写（可能是权限不足）：{directory}")


def ensure_free_space(directory: Path, needed_bytes: int) -> None:
    """写入前检查磁盘剩余空间（needed_bytes 为保守估计）。"""
    try:
        usage = shutil.disk_usage(str(Path(directory)))
    except OSError:
        return
    if needed_bytes > 0 and usage.free < needed_bytes:
        raise DiskSpaceError(
            f"目标磁盘剩余 {usage.free / 1024 / 1024:.1f} MB，"
            f"预计需要 {needed_bytes / 1024 / 1024:.1f} MB。"
        )


def describe_exception(exc: BaseException) -> tuple[str, str]:
    """把任意异常翻译成 (标题, 详情)。"""
    if isinstance(exc, PdfToolError):
        return exc.title, exc.detail

    if isinstance(exc, PermissionError):
        return "文件权限不足", "目标文件可能被其他程序占用，或当前用户没有写权限。\n请关闭占用文件的程序后重试。"

    if isinstance(exc, OSError):
        if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112:
            return "磁盘空间不足", "写入过程中磁盘已满，请清理空间后重试。"
        return "文件操作失败", str(exc)

    if isinstance(exc, MemoryError):
        return "内存不足", "文档过大或缓存占用过多，请开启“内存节省模式”后重试。"

    return "操作失败", f"{type(exc).__name__}: {exc}"
