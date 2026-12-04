"""LRU 缓存：同时受“条目数量”和“字节占用”双上限约束。

设计要点：
- 只在 GUI 主线程使用，无需加锁。
- 支持 on_evict 回调：缩略图模型不持有 QImage，图片只存在缓存里，
  淘汰时内存才能真正释放（回调用 dataChanged 让界面回到占位态）。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Iterable, Optional

from PySide6.QtGui import QImage

DEFAULT_MAX_BYTES = 256 * 1024 * 1024


def image_bytes(image: QImage) -> int:
    """按 32bit/像素 估算 QImage 占用。"""
    if image is None or image.isNull():
        return 0
    return int(image.sizeInBytes()) if hasattr(image, "sizeInBytes") else int(image.width() * image.height() * 4)


class LRUCache:
    """双上限 LRU 缓存。"""

    def __init__(
        self,
        max_items: int = 300,
        max_bytes: int = DEFAULT_MAX_BYTES,
        on_evict: Optional[Callable[[Any, Any], None]] = None,
    ) -> None:
        self._data: "OrderedDict[Any, tuple[Any, int]]" = OrderedDict()
        self._max_items = max(1, int(max_items))
        self._max_bytes = max(0, int(max_bytes))
        self._bytes = 0
        self._on_evict = on_evict

    # ---------------- 配置 ----------------

    def set_limits(self, max_items: Optional[int] = None, max_bytes: Optional[int] = None) -> None:
        if max_items is not None:
            self._max_items = max(1, int(max_items))
        if max_bytes is not None:
            self._max_bytes = max(0, int(max_bytes))
        self._evict()

    @property
    def max_items(self) -> int:
        return self._max_items

    @property
    def total_bytes(self) -> int:
        return self._bytes

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: Any) -> bool:
        return key in self._data

    def keys(self) -> list[Any]:
        return list(self._data.keys())

    # ---------------- 读写 ----------------

    def get(self, key: Any, default: Any = None) -> Any:
        item = self._data.get(key)
        if item is None:
            return default
        self._data.move_to_end(key)
        return item[0]

    def put(self, key: Any, value: Any, size: Optional[int] = None) -> None:
        if size is None:
            size = image_bytes(value) if isinstance(value, QImage) else 1
        size = max(0, int(size))
        old = self._data.pop(key, None)
        if old is not None:
            self._bytes -= old[1]
        self._data[key] = (value, size)
        self._data.move_to_end(key)
        self._bytes += size
        self._evict()

    def pop(self, key: Any) -> Any:
        item = self._data.pop(key, None)
        if item is None:
            return None
        self._bytes -= item[1]
        if self._on_evict:
            self._on_evict(key, item[0])
        return item[0]

    def discard_where(self, predicate: Callable[[Any], bool]) -> int:
        """删除满足条件的条目，返回删除数量（用于缩放后清理旧分辨率位图）。"""
        removed = 0
        for key in list(self._data.keys()):
            if predicate(key):
                self.pop(key)
                removed += 1
        return removed

    def retain_where(self, predicate: Callable[[Any], bool]) -> None:
        """只保留满足条件的条目（内存节省模式：离开视口即释放）。"""
        for key in list(self._data.keys()):
            if not predicate(key):
                self.pop(key)

    def clear(self) -> None:
        for key in list(self._data.keys()):
            self.pop(key)
        self._data.clear()
        self._bytes = 0

    def iter_values(self) -> Iterable[Any]:
        for value, _size in self._data.values():
            yield value

    # ---------------- 淘汰 ----------------

    def _evict(self) -> None:
        while self._data and (len(self._data) > self._max_items or self._bytes > self._max_bytes):
            key = next(iter(self._data))
            self.pop(key)
