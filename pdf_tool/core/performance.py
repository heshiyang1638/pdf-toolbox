"""Windows 后台任务性能设置。

Windows 11 会把最小化/后台应用的 CPU 降到效率模式（EcoQoS），
OCR 的图像编码、本地 OCR、页面渲染子进程都会明显变慢。这里在启动时
关闭当前进程的执行速度节流，并把优先级提到普通以上。
"""

from __future__ import annotations

import ctypes
import logging
import sys

logger = logging.getLogger("pdftool.performance")

_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
_ProcessPowerThrottling = 4
_ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000


class _PowerThrottlingState(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_ulong),
        ("ControlMask", ctypes.c_ulong),
        ("StateMask", ctypes.c_ulong),
    ]


def disable_background_throttling() -> None:
    """关闭 Windows 对当前进程的后台执行节流；非 Windows 直接返回。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes.wintypes as wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL

        handle = kernel32.GetCurrentProcess()
        # StateMask = 0：关闭 PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        state = _PowerThrottlingState(
            _PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            _PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            0,
        )
        if not kernel32.SetProcessInformation(
            handle,
            _ProcessPowerThrottling,
            ctypes.byref(state),
            ctypes.sizeof(state),
        ):
            logger.debug(
                "关闭后台节流失败：WinError %s", ctypes.get_last_error()
            )
        kernel32.SetPriorityClass(handle, _ABOVE_NORMAL_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001
        logger.debug("设置后台任务性能失败", exc_info=True)
