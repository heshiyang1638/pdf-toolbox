"""应用配置（最近文件、窗口状态、内存节省模式），统一走 QSettings。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

from .. import APP_NAME, ORG_NAME

RECENT_LIMIT = 10


def as_bool(value, default: bool = False) -> bool:
    """把 QSettings 里读到的值转成 bool。

    Windows 注册表里 QSettings 存布尔值可能是字符串 ``"true"`` / ``"false"``，
    直接 ``bool("false")`` 会得到 True —— 这里统一按文本解析一次。
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


class AppSettings:
    def __init__(self) -> None:
        self._s = QSettings(ORG_NAME, ORG_NAME)

    # ---------------- 最近文件 ----------------

    def recent_files(self) -> list[str]:
        raw = self._s.value("recent_files", [])
        if isinstance(raw, str):
            raw = [raw]
        result: list[str] = []
        for item in raw or []:
            path = Path(str(item))
            if path.exists():
                result.append(str(path))
        return result

    def add_recent(self, path: Path) -> None:
        path_str = str(Path(path).resolve())
        files = [f for f in self.recent_files() if f != path_str]
        files.insert(0, path_str)
        self._s.setValue("recent_files", files[:RECENT_LIMIT])

    def clear_recent(self) -> None:
        self._s.remove("recent_files")

    # ---------------- 通用 ----------------

    def value(self, key: str, default=None):
        return self._s.value(key, default)

    def set_value(self, key: str, value) -> None:
        self._s.setValue(key, value)

    @property
    def memory_saver(self) -> bool:
        return as_bool(self.value("memory_saver", False))

    @memory_saver.setter
    def memory_saver(self, enabled: bool) -> None:
        self.set_value("memory_saver", bool(enabled))

    @property
    def last_directory(self) -> str:
        return str(self.value("last_directory", str(Path.home())))

    @last_directory.setter
    def last_directory(self, directory: str) -> None:
        self.set_value("last_directory", str(directory))

    def save_geometry(self, geometry) -> None:
        self.set_value("window_geometry", geometry)

    def restore_geometry(self):
        return self.value("window_geometry", None)
