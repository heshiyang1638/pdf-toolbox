# PDF 工具箱

一个基于 PySide6 的 Windows 桌面 PDF 阅读、编辑与 OCR 翻译工具。PDF 阅读、批注、页面处理都在本地完成；OCR 和翻译可以选本地引擎，也可以接在线服务。

## 功能

- 阅读：单页、连续滚动、双页、幻灯片、缩略图、缩放、跳页、全文搜索（Ctrl+F，高亮与上下跳转）
- 编辑：高亮/下划线/删除线/便签等批注、文字编辑、撤销重做
- 页面：删除、旋转、插入空白页/PDF、提取、合并、拆分、添加页码、导出图片、导出文本、打印
- OCR：内嵌文字层、PP-OCRv6、CTD 三段式、Tesseract、在线 OCR、视觉大模型整页
- 翻译：本地 CTranslate2 模型、OpenAI 兼容接口、DeepL、Google、LibreTranslate、Sakura 等
- 漫画模式：气泡检测、段落合并、按气泡回填译文、拟声词保留原文

## 界面预览

| 阅读与批注 | 双页模式 |
| --- | --- |
| <img src="docs/images/main-window.png" alt="主界面" width="430"> | <img src="docs/images/two-page.png" alt="双页模式" width="430"> |

| OCR 识别翻译 | AI 视觉整页 |
| --- | --- |
| <img src="docs/images/ocr-dialog.png" alt="OCR 识别翻译" width="430"> | <img src="docs/images/vision-dialog.png" alt="AI 视觉整页" width="430"> |

> 截图使用自动生成的示例 PDF，已隐藏本机路径和密钥信息。

## 环境要求

- Windows 10/11
- Python 3.12（开发和打包环境）
- 首次安装依赖需要联网

## 快速开始

```powershell
git clone git@github.com:heshiyang1638/pdf-toolbox.git
cd pdf-toolbox
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
pip install -r requirements.txt
python main.py
```

也可以直接打开指定文件：

```powershell
python main.py "D:\books\example.pdf"
```

## OCR 模型与运行依赖

仓库不包含模型和运行时，因为它们体积大、且需要按机器选择 CPU/GPU。首次使用 OCR 时，在「OCR 识别翻译」窗口里打开「模型与依赖」按需下载：

- ONNX Runtime：CPU 版或 CUDA 版
- PP-OCRv6：中英日检测/识别模型
- CTD-dmMaze + Ogkalu-bubble：漫画气泡检测
- PyTorch 引擎（manga-ocr / hayai-ocr）：可选

Tesseract 可选。需要便携版时运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch_tesseract.ps1
```

本地大模型不随项目分发。可以用 LM Studio、llama.cpp 等提供 OpenAI 兼容接口，默认地址通常是 `http://127.0.0.1:1234/v1`。

## 打包免安装版

在已安装 PyInstaller 的环境中：

```powershell
conda activate pdftool
.\build_exe.ps1
```

输出：

- `dist\PdfTool\PdfTool.exe`
- `PDF工具箱_1.1.0_免安装版.zip`

构建时会复制 `models\` 里的内置 OCR/翻译模型和 `vendor\tesseract`（如果存在）。ONNX Runtime 不随包附带，需要在「模型与依赖」里按机器单独下载。

## 目录结构

```text
main.py                  启动入口
pdf_tool/core/           文档、渲染、缓存、配置、运行库
pdf_tool/ocr/            OCR、翻译、提示词、排版与回填流水线
pdf_tool/ops/            页面、批注、水印、打印等操作
pdf_tool/ui/             主窗口、对话框、画布、幻灯片
scripts/                 辅助脚本（如 Tesseract 便携版下载）
docs/                    实现说明文档
build_exe.ps1            免安装版打包脚本
```

## 数据与隐私

- 程序没有遥测，不会主动上传 PDF。
- 只有当你选择在线 OCR / 在线翻译时，对应页面的图片或文字才会发送到所选服务。
- API Key 保存在本机 QSettings 中，不写入仓库。请不要把密钥、PDF、模型或日志提交到 Git。
- `.gitignore` 已排除 PDF、模型、依赖、日志、打包产物和本地配置。

## 许可证

本项目使用 [GNU Affero General Public License v3.0](LICENSE)。

简单说：可以自由使用、修改和分发；分发修改版时必须继续使用 AGPL 并提供源码；如果作为网络服务提供，也要让用户能获得对应源码。闭源商用需要单独授权。

第三方依赖遵循各自许可证，其中 PyMuPDF 为 AGPL-3.0 或 Artifex 商业授权双许可；分发时请同时遵守它们的条款。
