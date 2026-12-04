"""静态资源（图标等）。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ICON_PNG = ASSETS_DIR / "pdf_Icon.png"
ICON_ICO = ASSETS_DIR / "pdf_Icon.ico"


def app_icon() -> QIcon:
    """窗口 / 任务栏图标。

    优先用多尺寸 .ico（Windows 任务栏与标题栏会各取所需尺寸，不会糊），
    png 作为补充，两者都在就一起交给 Qt 挑。
    """
    icon = QIcon()
    if ICON_ICO.exists():
        icon.addFile(str(ICON_ICO))
    if ICON_PNG.exists():
        icon.addFile(str(ICON_PNG))
    return icon


# 自绘的铅笔 / 橡皮形：同一份图形同时用作工具栏图标与鼠标指针。
# 图形按 32×32 设计，可等比缩放到任意尺寸（图标 16px、指针 32px）。
_OUTLINE = QColor(27, 36, 48)
_ICON_SIZES = (16, 20, 24, 32, 48, 64)
_cursor_cache: dict[str, QCursor] = {}
_icon_cache: dict[str, QIcon] = {}


def pen_pixmap(size: int = 32) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(size / 32.0, size / 32.0)

    tip = QPointF(3.0, 29.0)
    base = QPointF(9.0, 23.0)
    far = QPointF(24.0, 8.0)
    perp = QPointF(2.4, 2.4)

    # 笔杆（黄色，深色描边，浅色和深色背景上都看得清）
    painter.setPen(QPen(_OUTLINE, 1.4))
    painter.setBrush(QColor(255, 200, 61))
    painter.drawPolygon(QPolygonF([base + perp, far + perp, far - perp, base - perp]))

    # 笔尖
    painter.setBrush(QColor(47, 57, 72))
    painter.drawPolygon(QPolygonF([tip, base + perp, base - perp]))

    # 笔杆尾端的金属箍
    direction = far - base
    band_start = base + direction * 0.70
    band_end = base + direction * 0.84
    painter.setBrush(QColor(199, 210, 224))
    painter.drawPolygon(
        QPolygonF(
            [
                band_start + perp,
                band_end + perp,
                band_end - perp,
                band_start - perp,
            ]
        )
    )

    # 笔杆上的一道高光
    painter.setPen(QPen(QColor(255, 255, 255, 180), 1.0))
    painter.drawLine(base + QPointF(0.6, 0.6), far - QPointF(1.8, 1.8))
    painter.end()
    return pixmap


def eraser_pixmap(size: int = 32) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(size / 32.0, size / 32.0)

    # 斜放的橡皮：前半块粉色、后半块白色，深色描边
    a = QPointF(4.0, 19.0)
    b = QPointF(19.0, 4.0)
    c = QPointF(28.0, 13.0)
    d = QPointF(13.0, 28.0)
    mid_bc = QPointF((b.x() + c.x()) / 2.0, (b.y() + c.y()) / 2.0)
    mid_ad = QPointF((a.x() + d.x()) / 2.0, (a.y() + d.y()) / 2.0)

    painter.setPen(QPen(_OUTLINE, 1.5))
    painter.setBrush(QColor(255, 143, 171))
    painter.drawPolygon(QPolygonF([a, b, mid_bc, mid_ad]))
    painter.setBrush(QColor(245, 247, 250))
    painter.drawPolygon(QPolygonF([mid_ad, mid_bc, c, d]))

    # 右下角画两道短的“擦除”小线条，强调这是橡皮而不是橡皮块
    painter.setPen(
        QPen(QColor(120, 134, 152), 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    )
    painter.drawLine(QPointF(22.0, 23.0), QPointF(27.0, 23.0))
    painter.drawLine(QPointF(19.0, 27.0), QPointF(25.0, 27.0))
    painter.end()
    return pixmap


def pen_cursor() -> QCursor:
    """铅笔指针：热点对准笔尖，落笔位置与鼠标尖端一致。"""
    cursor = _cursor_cache.get("pen")
    if cursor is None:
        cursor = QCursor(pen_pixmap(), 3, 29)
        _cursor_cache["pen"] = cursor
    return cursor


def eraser_cursor() -> QCursor:
    cursor = _cursor_cache.get("eraser")
    if cursor is None:
        cursor = QCursor(eraser_pixmap(), 16, 16)
        _cursor_cache["eraser"] = cursor
    return cursor


def _multi_size_icon(name: str, factory) -> QIcon:
    icon = _icon_cache.get(name)
    if icon is None:
        icon = QIcon()
        for size in _ICON_SIZES:
            icon.addPixmap(factory(size))
        _icon_cache[name] = icon
    return icon


def pen_icon() -> QIcon:
    return _multi_size_icon("pen", pen_pixmap)


def eraser_icon() -> QIcon:
    return _multi_size_icon("eraser", eraser_pixmap)
