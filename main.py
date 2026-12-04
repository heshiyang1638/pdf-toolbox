"""项目启动脚本。

用法：
    conda activate pdftool
    python main.py            # 在项目根目录运行
    python main.py 某文件.pdf  # 直接打开指定文件
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_tool.app import main  # noqa: E402

if __name__ == "__main__":
    # 渲染在独立子进程里完成（见 pdf_tool/core/render_worker.py）。
    # PyInstaller 打包后，子进程是通过重新执行本 exe 启动的，必须先调用
    # freeze_support() 才能正确接管 --multiprocessing-fork 参数。
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
