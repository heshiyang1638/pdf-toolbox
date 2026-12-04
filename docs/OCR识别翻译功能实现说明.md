# OCR 识别翻译功能：分步实现说明

> 项目：PDF 工具箱（PySide6 + PyMuPDF）
> 功能：针对 PDF 的 OCR 识别 + 翻译，内置「英译中」「日译中」两套独立工作流
> 完成日期：2026-11-03

---

## 1. 需求拆解与验收标准

| 需求 | 落地方式 | 验收结果 |
| --- | --- | --- |
| 两套独立工作流，可切换 | 对话框顶部「英译中 / 日译中」单选；两套参数分别持久化到 QSettings | 切换后 DPI、文档类型、翻译服务互不影响 |
| PDF 上传解析 | 默认使用当前打开的文档，也可在对话框内另选 PDF；用 `read_page_count` 预检 | 当前文档与本机任意 PDF 均可作为源 |
| 页面内容提取 | 有文字层直接 `page.get_text("dict")`；扫描页渲染 PNG 后 OCR | 文字层 2 页 / 5 块；扫描页 1 页 / 3 块 |
| 图像区域 OCR | PP-OCRv6（ONNX，离线，随包内置）+ 内置 Tesseract 5 | 扫描页可离线识别，段落整块送去翻译 |
| 对应语种翻译 | MyMemory（默认回退）、Google、DeepL、LibreTranslate | en→zh、ja→zh 均实测返回中文 |
| 结果整合输出 | 生成中文回填 PDF + 原文/译文对照 TXT；字体子集化控制体积 | 2 页示例 19KB（未子集化 4.95MB） |
| 漫画图文混排 | 气泡行聚类、居中回填、白底覆盖、竖排右→左排序 | 模拟日文漫画两气泡合并为 2 块并正确翻译 |
| 文献识别精度 | 优先文字层、段落聚类、左对齐、DPI 可调（120–300） | 数字版 PDF 原文零 OCR 误差；扫描件可调精度 |
| 不破坏原有功能 | 只新增 `pdf_tool/ocr` 包与一个菜单入口，未改动既有业务模块 | 原菜单、渲染、批注、导出等功能冒烟正常 |
| 清晰入口与指引 | 工具菜单第一项「OCR 识别翻译…」+ 文末使用指引 | 截图与菜单冒烟验证通过 |

---

## 2. 技术调研与选型

### 2.1 参考项目：manga-image-translator

`manga-image-translator` 的核心流水线是：

```
检测文本区域 → OCR → 翻译 → 擦除原文（inpaint）→ 回填译文
```

它依赖深度学习模型（检测/OCR/inpaint）与 GPU 推理。本项目是**纯本地桌面工具**，
且当前环境无法安装新依赖（PyPI、清华镜像均连接超时，本机无 onnxruntime / numpy /
opencv / tesseract / node），因此只借鉴其**流水线结构**，识别与回填改用轻量方案：

- 文本区域：PDF 文字层自带 bbox，或 OCR 引擎返回的行级 bbox；
- 擦除：文字层用 redaction（真正删除文本），图片页用白底矩形覆盖；
- 回填：PyMuPDF 插入中文字体文本（没有做图像 inpaint）。

### 2.2 OCR 引擎对比

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| PDF 文字层 | 原文零误差，不消耗算力 | 只有数字版 PDF 才有 | **最高优先级** |
| PP-OCRv6（ONNX Runtime） | 中英日识别稳定，自带检测框，离线、随包内置 | 需 onnxruntime；模型约 130 MB | **默认**，中英文扫描件首选 |
| Tesseract 5 | 语言包全（eng / jpn / jpn_vert），可输出段落号 | 对漫画字体、复杂版式效果一般 | **内置便携版**，日文与兜底 |
| manga-ocr / hayai-ocr | 日文漫画气泡识别效果好 | 依赖 torch，模型 400–600 MB | 源码环境可选，日语自动顺序优先 |
| EasyOCR | 多语种备选 | 安装体积大、模型需另外下载 | 可选 |
| 云 OCR | 精度高 | 需联网、需密钥、有隐私成本 | 未默认采用 |

> 变更：2026-11 已彻底移除 Windows OCR（WinRT + PowerShell 桥接）。它只会按行输出，
> 无法给出段落结构，语言又取决于系统语言包，识别质量不稳定；用户实测「翻译不流畅」
> 的主要原因正是每行单独成块，而不是整段送翻译。

因此引擎层设计为「可插拔 + 明确引导」：

- `pick_engine(lang)` 的自动顺序：
  - 英语：PP-OCRv6（ONNX）→ Tesseract → EasyOCR；
  - 日语：manga-ocr → Hayai OCR → Tesseract（jpn）→ PP-OCRv6（ONNX）→ EasyOCR；
- 日语无可用引擎时抛出 `OcrEngineUnavailable`，并给出可操作的办法（安装 Tesseract 5 +
  jpn 训练数据 / 下载 manga-ocr 模型 / 补齐 PP-OCRv6 模型）；
- 界面提前显示「当前可用引擎」与缺引擎原因，避免用户等到失败才发现。

### 2.3 翻译服务对比

| 服务 | 密钥 | 本机连通性 | 用途 |
| --- | --- | --- | --- |
| Google 网页端点 | 不需要 | 超时，不可达 | `auto` 先探测，失败即回退 |
| MyMemory | 不需要 | **可用**（en→zh-CN、ja→zh-CN 实测） | 默认回退，免费公共接口 |
| DeepL | 需要 | 未验证（无密钥） | 追求质量时可选 |
| LibreTranslate | 可选 | 未验证 | 支持自建/内网部署 |

`auto` 模式只在任务开始时探测一次（谷歌 4 秒超时），结果进程内缓存，不会让每个
文本块都白等一次超时。

### 2.4 PDF 重建方案

- **文字层页**：`add_redact_annot` + `apply_redactions(images=PDF_REDACT_IMAGE_NONE)`，
  只删文字、保留底图；再插入中文。
- **图片页（扫描/漫画）**：白底矩形覆盖原文字区域，再插入中文。漫画模式文字居中，
  文献模式左对齐。
- **字体**：优先 `C:\Windows\Fonts\simhei.ttf`，其次 `msyh.ttc` / `simsun.ttc`，
  都找不到时退回 PyMuPDF 内置 `china-s`。保存前调用 `subset_fonts()`，
  把 4.5MB 的字体裁剪到实际用到的字形（实测 4.95MB → 19KB）。

---

## 3. 模块拆分

```
pdf_tool/
├── ocr/                         # OCR 识别翻译内核（与 UI 完全解耦）
│   ├── __init__.py              # 对外 API 汇总
│   ├── models.py                # 工作流、数据结构、异常
│   ├── engines.py               # 引擎注册表：文字层 / PP-OCRv6 / Tesseract / 深度学习引擎
│   ├── onnx_ocr.py              # PP-OCRv6（onnxruntime）适配
│   ├── text_group.py            # 文本行 → 段落块的几何聚类（MST 拆分）
│   ├── plan.py                  # 方案说明（当前引擎/翻译的明细行）
│   ├── translate.py             # 在线翻译、分块、缓存、重试、回退
│   └── pipeline.py              # 页面循环、分块、回填、输出
└── ui/
    ├── ocr_dialog.py            # OCR 识别翻译对话框
    └── main_window.py           # 菜单动作 + 入口方法
```

### 3.1 数据结构（models.py）

- `WORKFLOWS`：两套工作流定义，关键字段 `source_lang`、`ocr_lang`、`hint`；
- `OcrLine`：行文本 + 页面坐标 bbox + 置信度 + 是否竖排 + 引擎段落号 `group`（无则 -1）；
- `OcrBlock`：合并后的待翻译块（bbox、行列表、原文、译文、来源 `ocr` / `text-layer`）；
- `PageResult`：单页结果（文本块、引擎、是否 OCR、备注）；
- `OcrOptions`：一次任务的全部参数（工作流、文档类型、DPI、页码、服务商、输出路径）；
- `OcrTranslationResult`：输出文件、页数、块数、OCR 页数、文字层页数、服务商、明细；
- 异常：`OcrError`（继承 `PdfToolError`，可被文件工具原样透传）、
  `OcrEngineUnavailable`、`TranslationFailed`。

`OcrError` 继承 `PdfToolError` 是一个关键决策：`open_source_document()` 会把非
`PdfToolError` 的异常包装成「PDF 损坏」，继承后 OCR 的可读错误不会被误包装。

### 3.2 两套工作流配置

| 工作流 | 源语言 | OCR 语言 | 默认文档类型 | 特点 |
| --- | --- | --- | --- | --- |
| `en` 英译中 | en | en | 外文文献 | 优先文字层；气泡/段落两种聚类 |
| `ja` 日译中 | ja | ja | 漫画扫描件 | 气泡合并；竖排按右→左阅读顺序 |

每套工作流独立持久化：

```
ocr/en/doc_mode, ocr/en/dpi, ocr/en/provider, ocr/en/key,
ocr/en/libre_url, ocr/en/prefer_text_layer
ocr/ja/...（同名一组）
ocr/last_workflow
```

切换单选时：先保存当前工作流的控件值，再载入目标工作流的值。

---

## 4. 分步实现

### 第 1 步：定义工作流与数据模型

- 新建 `models.py`，把「两套工作流」做成冻结数据类，避免界面层散落语言常量；
- 页面坐标统一用 PDF point（72dpi 逻辑坐标），OCR 像素坐标在流水线里换算；
- `OcrOptions.pages` 使用 0 基索引，与项目现有 `parse_page_range` 保持一致。

### 第 2 步：OCR 引擎层

1. **PP-OCRv6**（`onnx_ocr.py`）
   - 直接加载 `PP-OCRv6` 目录里的 det / rec ONNX 模型与字典，不依赖 Paddle 运行时；
   - 有 CUDA 12 + cuDNN 9 时自动用 GPU，否则 CPU；中英日共用一套模型；
   - 输出每行 bbox + 置信度；高宽比 > 2.2 的行标记为竖排候选。

2. **Tesseract 5**
   - 查找顺序：打包目录 `vendor/tesseract`（内置便携版优先）→ `TESSERACT_CMD` →
     Program Files → LocalAppData → `shutil.which`；
   - 便携版的 `tessdata` 在 exe 同级，调用时统一加 `--tessdata-dir`；
   - `--list-langs` 检查 `eng` / `jpn` / `jpn_vert`；
   - 用 `tsv` 输出，按 `(block, paragraph, line)` 聚合词级 bbox；日文行内不加空格；
     段落号 `block_num*1000 + par_num` 直接交给分组算法。

3. **文字层提取**
   - `page_has_text_layer(page)`：去空白后字符数 ≥ 20；
   - `extract_native_lines(page)`：`get_text("dict")` 的 block type 0，取 line bbox，
     并把 PyMuPDF 的 block 序号写入 `group`；
   - 高宽比 > 2.2 视为竖排候选。

4. **引擎选择与提示**
   - `engine_supports`：PP-OCRv6 支持中英日；Tesseract 必须含对应 `eng` / `jpn`；
   - `available_engines(force)` 探测结果按引擎缓存，重新检测会先清空缓存；
   - `pick_engine` 负责实际选择或抛出可操作的错误文案；`engine_plan` 把模型路径、
     语言包、页面分割模式等写进界面与日志。

### 第 3 步：翻译层

`translate.py` 只依赖标准库 `urllib`，包含：

- 四个服务实现：Google、MyMemory、DeepL、LibreTranslate；
- `auto`：谷歌（4 秒探测）→ MyMemory，结果进程内缓存；
- 分块：按段落/句子切分，MyMemory 单块 ≤ 450 字符；日文无空格时硬切；
- 缓存：同一段文字（拟声词、页眉）只请求一次；
- 重试：每块最多 2 次，失败抛出 `TranslationFailed`；
- 归一化：漫画硬换行在日文下直接拼接、英文用空格拼接；
- 回声检测：服务商把原文原样返回时（OCR 乱码常见），`looks_untranslated`
  判定为「未翻译」，保留原图文字而不重绘。

### 第 4 步：主流水线（pipeline.py）

单页处理顺序：

```
load_page
  ├─ page.rotation == 0 且文字层字符 ≥ 20 且允许优先文字层
  │    → extract_native_lines（point 坐标，无需换算）
  └─ 否则
       → render PNG（DPI 120–300，最大边 9000px）
       → PP-OCRv6 / Tesseract（像素坐标）
       → _scale_lines：sx = page.rect.width / pix.width，sy 同理
  → text_group.group_lines（几何聚类 + MST 拆分）
  → _block_from_lines（阅读顺序排序 + 拼文本）
  → normalize_source + Translator.translate
  → 复制源页到输出文档
  → 文字层块：_redact；图片块：白底覆盖
  → _draw_block_text（按实际字宽折行 + 缩字号 + 标点禁则）
```

关键细节：

- **坐标换算**：渲染后的像素尺寸与 `page.rect` 按比例映射；旋转页的文字层
  坐标不可靠，因此旋转页强制走 OCR；
- **段落聚类**（借鉴 manga-image-translator 的 `textline_merge`）：
  1. 轻量合并谓词：方向一致、字号比 ≤ 1.35（漫画 1.55）、行距 ≤ 1 倍字号，
     且横向/纵向重叠或左/右/居中对齐；
  2. 建图后用并查集取连通分量；
  3. 对过大的分量用最小生成树（Kruskal）递归切分：最大边距 > 均值 + 2σ
     且 > 1.5 倍字号时，去掉最大边再递归，避免一行横贯整页时把整页串成一块；
  4. 兜底上限：最多 24 行（漫画 8 行）、块高 ≤ 半页、块宽 ≤ 0.9 页，超限按
     阅读方向最大间隙再切；
  5. 引擎段落号（Tesseract block+par、PyMuPDF block）只把「至少两行」的块当作
     可靠分界；单行块（部分 PDF 一行一个 block）仍交给几何判断，避免退回逐行成块；
  6. 页眉页脚（位于上下 7% 且字号 < 正文 0.75）单独成块。
- **阅读顺序**：竖排按 `x` 降序（右→左），横排按 `y` 升序、`x` 升序；
- **回填排版**：中文没有空格，`insert_textbox` 不能可靠换行，改为用
  `fitz.Font.text_length` 逐字测宽、贪心折行；标点不能出现在行首（禁则），
  放不下时允许挂在本行末尾；
- **字号**：从按面积/行高估算的 hint 开始，每次减 0.5pt，直到文字放得下；
- **不丢原图**：OCR 页只覆盖文字 bbox（+2~2.5pt），不做全页处理；
- **进度/取消**：每页、每块都检查 `is_cancelled`；任务用现有 `JobRunner`
  在线程池执行，`progress` 信号驱动界面进度条；
- **容错**：单块翻译失败只记录日志并保留原文；如果所有块都失败，则抛出最后
  一个错误，不生成「看似完成」的空结果；
- **输出**：`save_document_atomic` 原子写入；同时生成原文/译文对照文本；
- **体积**：保存前 `subset_fonts()`，避免每份输出都带完整 4.5MB 字体。

### 第 5 步：界面与入口

- 新增 `pdf_tool/ui/ocr_dialog.py`：
  - 顶部工作流单选 + 说明；
  - 表单：源 PDF（可另选）、页码范围、文档类型、DPI、优先文字层、翻译服务、
    密钥/服务地址、输出 PDF、对照文本；
  - 引擎状态行（可用时灰色、不可用时红色 + 解决办法）与「重新检测」；
  - 日志区、进度条、状态行；
  - 按钮：开始 / 取消 / 打开结果 PDF / 关闭；
  - 任务使用主窗口的 `JobRunner`，信号连回对话框；运行中禁止关闭。
- 修改 `main_window.py`：
  - 新增动作 `act_ocr_translate`，放在「工具」菜单第一项；
  - 新增 `ocr_translate()`：校验文档已打开，取 `self.doc.render_source()`、
    `self.doc.page_count`，打开模态对话框。

> 兼容性说明：只新增了导入、一个动作、一个菜单项和一个方法；原有
> `core / ops / ui` 的其他逻辑未改动，因此不影响既有功能。

### 第 6 步：联调与测试

见下一章。

---

## 5. 联调测试记录

测试环境：Windows，`pdftool` conda 环境，PyMuPDF 1.28.2，PySide6。

| # | 用例 | 操作 | 结果 |
| --- | --- | --- | --- |
| 1 | 文字层英译中（文献） | 2 页英文 PDF，MyMemory，文献模式 | 2 页 / 5 块；输出中文 106 字；19KB |
| 2 | 扫描件英译中 | 将用例 1 渲染成纯图片 PDF，DPI 200，Windows OCR | 1 页 / 3 块；正文正确翻译；标题因服务商回声而保留原图英文（清晰） |
| 3 | 日译中漫画 | 注入模拟日文 OCR 行（两组气泡），漫画模式 | 4 行合并成 2 个气泡块；译文「你好，世界！今天是」「天气不错，不是吗？这是一个卡通测试。」；9KB |
| 4 | 日语引擎缺失 | 日语 + 扫描件 + 禁用文字层 | 抛出 `OcrEngineUnavailable`，文案含三条安装指引；界面失败后按钮复位 |
| 5 | 两套配置独立 | 英译中改 260DPI + DeepL；切日译中再改；切回 | 英译中恢复 260DPI + DeepL，日译中参数不受影响 |
| 6 | 服务商字段联动 | 依次选 DeepL / LibreTranslate | DeepL 只显示 Key；Libre 同时显示 Key 与地址 |
| 7 | 取消任务 | 任务开始 1.2 秒后点取消 | 状态「已取消」；没有生成输出文件；按钮复位 |
| 8 | 空白页 | 2 页空白 PDF | 2 页均判定 OCR、0 文本块；输出 PDF 正常复制页面 |
| 9 | 主窗口入口 | 打开 PDF → 工具菜单 | 第一项为「OCR 识别翻译…」；点击可打开对话框 |
| 10 | 输出体积 | 保存前字体子集化 | 4950KB → 19KB，中文仍可正常选中/复制（`get_text` 读回中文） |

测试中确认的边界行为：

- 旋转页不走文字层（避免坐标错位），直接 OCR；
- 单块翻译失败不中断整份文档；全部失败才报错；
- 输出路径等于源文件时，界面直接阻止，避免覆盖原文件；
- 引擎检测结果缓存，重复打开对话框不会反复探测 Tesseract / PP-OCRv6。

---

## 6. 使用指引

1. 打开任意 PDF（或直接在对话框里点「选择…」另选文件）。
2. 菜单：**工具 → OCR 识别翻译…**
3. 选择工作流：
   - **英译中**：英文论文、说明书、英文漫画；
   - **日译中**：日文漫画、日文书籍扫描件。
4. 设置：
   - 页码范围留空 = 全部；
   - 漫画选「漫画扫描件（按气泡合并台词）」，文献选「外文文献（按段落合并文本）」；
   - 扫描件 DPI 建议 200，字太小可调到 250–300；
   - 数字版 PDF 保持「有文字层时直接读取原文」勾选，识别零误差且更快；
   - 翻译服务默认「自动选择」；需要更高质量可选 DeepL（填 Key）。
5. 选择输出 PDF 与对照文本路径，点「开始识别翻译」。
6. 完成后可点「打开结果 PDF」直接查看。

输出物：

- `原名_中文.pdf`：原文被替换为中文（保留版式与插图）；
- `原名_对照.txt`：按页列出每个文本块的原文与译文，便于校对。

日语流程首次使用前，请准备日文 OCR 之一：

- 便携包已内置 Tesseract 与 `jpn` / `jpn_vert` 训练数据（`vendor\tesseract`），开箱可用；
- 或下载 manga-ocr / Hayai 模型（日文漫画效果更好）；
- 或补齐安装包里的 PP-OCRv6 模型目录；
- 界面的红色提示会直接告诉当前缺什么。

---

## 7. 已知限制与后续可改进项

1. **漫画擦除是白底覆盖，没有图像修复（inpaint）**：复杂彩色背景上会看到白色块。
   后续可接入轻量 inpaint 模型或 OpenCV 修复。
2. **气泡检测是几何启发式**：非常密集的台词、跨气泡文字可能合并错误；可在界面上
   提供「合并/拆分块」的预览编辑。
3. **日文识别依赖语言包/模型**：Tesseract 需要 `jpn`（竖排用 `jpn_vert`）；PP-OCRv6
   自带日中英模型；manga-ocr 需要下载模型。
4. **MyMemory 免费额度与译文质量**：长文档可能触发限流；可在界面切 DeepL /
   自建 LibreTranslate。
5. **在线翻译的隐私**：识别出的文字会发送到所选服务商；涉密文档建议使用
   LibreTranslate 内网部署或 DeepL 企业版。
6. **竖排日文回填为横排中文**：阅读方向符合中文习惯，但原气泡的竖排排版不会保留。
7. **扫描件 DPI 上限 300 / 最大边 9000px**：防止识别与渲染内存暴涨。

---

## 8. 关键决策点汇总

| 决策 | 备选 | 选择理由 |
| --- | --- | --- |
| OCR 内置 PP-OCRv6 + 便携 Tesseract | 系统 WinRT OCR / RapidOCR | PP-OCRv6 模型更新、中英日一套模型；Tesseract 补齐日文与兜底；WinRT 只能逐行输出，已移除 |
| 段落级几何聚类（MST 拆分） | 逐行成块 | 整段送去翻译，译文连贯；MST 拆分避免跨栏误合并 |
| 优先 PDF 文字层 | 一律 OCR | 数字版 PDF 直接取原文，精度与速度都最好 |
| 两套显式工作流 | 自动语种检测 | 用户明确要求两套独立配置；显式选择可控、可分别记忆参数 |
| 翻译 auto → MyMemory | 只用 Google | 本机 Google 不可达，MyMemory 实测可用且免密钥 |
| 文字层 redaction / 图片白底 | 统一白底 | redaction 真正删字、保留底图，文献版面更干净 |
| 自绘折行 + 字号自适应 | `insert_textbox` | 中文无空格，内置换行不可靠；自绘能精确控制字号与标点禁则 |
| 字体子集化 | 直接嵌入完整字体 | 体积从 4.95MB 降到几十 KB |
| `OcrError` 继承 `PdfToolError` | 普通 Exception | 避免被 `open_source_document` 包装成「PDF 损坏」 |

---

## 9. 涉及文件清单

新增：

- `pdf_tool/ocr/__init__.py`
- `pdf_tool/ocr/models.py`
- `pdf_tool/ocr/engines.py`
- `pdf_tool/ocr/translate.py`
- `pdf_tool/ocr/pipeline.py`
- `pdf_tool/ocr/model_store.py`（第二阶段新增）
- `pdf_tool/ocr/offline_ocr.py`（第二阶段新增）
- `pdf_tool/ocr/online_ocr.py`（第二阶段新增）
- `pdf_tool/ui/ocr_dialog.py`
- `pdf_tool/ui/ocr_models_dialog.py`（第二阶段新增）
- `docs/OCR识别翻译功能实现说明.md`（本文档）

修改：

- `pdf_tool/ui/main_window.py`：新增 `act_ocr_translate`、工具菜单入口、
  `ocr_translate()` 方法、`OcrTranslateDialog` 导入。

未改动：`pdf_tool/core/*`、`pdf_tool/ops/*` 以及其余界面模块。

---

## 10. 第二阶段：可插拔 OCR 引擎、在线 OCR 与本地模型

> 本节记录本轮扩展：把原来「Windows OCR / Tesseract」的固定链路，升级成
> **下拉选择引擎 + 动态参数**，并新增离线模型仓库、在线 OCR、CTranslate2 /
> Transformers 本地翻译。第 2、8 节里的旧结论已被本节替代。

### 10.1 设计目标

1. OCR 引擎、翻译服务全部注册表化（`EngineInfo` / `Provider`），界面按元数据
   自动生成参数控件，不写死任何一种引擎；
2. 缺少依赖时不禁用功能，而是显示「安装指引」，点开就能复制命令；
3. 模型统一放在 `models/` 下，由程序从 HF 镜像下载、转换、管理；
4. 在线 OCR / 在线翻译都提供可填写的 API 参数（地址、Key、模型名）；
5. 两套工作流的引擎参数、服务参数分别持久化，互不覆盖。

### 10.2 OCR 引擎矩阵

| key | 名称 | 类型 | 依赖 | 坐标来源 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `auto` | 自动选择 | 混合 | — | — | 英语：onnx → tesseract → easy；日语：manga → hayai → tesseract → onnx → easy；**绝不自动走在线** |
| `onnx` | PP-OCRv6（ONNX） | 离线模型 | onnxruntime（CUDA 可选） | 自带检测框 | 内置 det/rec 模型，中英日；N 卡有 CUDA12+cuDNN9 时自动加速 |
| `tesseract` | Tesseract 5 | 本地程序 | 内置 `vendor/tesseract` 或自装 | TSV 行框 + 段落号 | 可填 exe 路径、语言包与页面分割模式 |
| `manga_ocr` | manga-ocr | 离线模型 | torch + manga-ocr | OpenCV 气泡/文本块 → 估算文字墨迹框 | 日文漫画首选，只输出文本 |
| `hayai_ocr` | Hayai OCR v2 | 离线模型 | torch + hayai-ocr | 同上 | 日/中/韩，实测识别更完整 |
| `easyocr` | EasyOCR | 离线库 | easyocr + torch | 自带检测框 | 多语种备选；首次需从 GitHub 下模型 |
| `baidu` | 百度 OCR | 在线 | — | 自带 location | 通用/高精度接口，中英日 |
| `openai_vision` | 视觉大模型 OCR | 在线/实验 | — | 模型返回 0–1000 归一化 JSON | 任意 OpenAI 兼容视觉接口 |

离线模型引擎（manga-ocr / hayai-ocr）不提供检测框，因此补了一套 OpenCV 区域检测：

1. 灰度阈值 200 + 闭运算 → 从四角 floodFill 去掉外部白底 → 轮廓按尺寸/黑像素占比过滤；
2. 不足 6 块时改用 adaptiveThreshold + 横向/纵向膨胀找文本块；
3. 每个气泡裁剪后送模型识别，再用连通域估算「文字墨迹框」（见 10.6）；
4. 检测到闭合气泡时同时提取「气泡内圈多边形」，用于精确擦除原文。

### 10.3 在线 OCR 参数

| 引擎 | 必填字段 | 默认值 | 备注 |
| --- | --- | --- | --- |
| 百度 OCR | `api_key`、`secret_key` | 空 | `language_type` 自动按工作流选 JAP/ENG/CHN；错误码 17 会提示配额 |
| 视觉大模型 | `api_base`、`model`、`api_key` | `http://127.0.0.1:1234/v1` | 要求模型返回 `{"lines":[{"text","box":[x0,y0,x1,y1]}]}`，坐标 0–1000 |

图片会先压到 `max_side` / `max_bytes` 以内再上传；百度返回的坐标会乘回原图比例，
避免图片被压缩后译文整体偏移。

### 10.4 翻译服务矩阵

| key | 名称 | 输入字段 | 说明 |
| --- | --- | --- | --- |
| `auto` | 自动 | — | 先探 google（超时 `min(timeout,4s)`），失败转 MyMemory，结果缓存 |
| `google` | 谷歌 | — | 免密钥 |
| `mymemory` | MyMemory | — | 免密钥，单块 ≤450 字符、请求间隔 0.35s |
| `deepl` | DeepL | `api_key` | 需密钥 |
| `libretranslate` | LibreTranslate | `api_base`、`api_key` | 可自建内网 |
| `openai` | 本地大模型 / OpenAI 兼容 | `api_base`、`model`、`api_key`、`temperature`、`system_prompt` | 默认 `http://127.0.0.1:1234/v1`（LM Studio）；也适用 Ollama `/v1` |
| `sakura` | Sakura 轻小说模型 | 同上（地址默认 LM Studio） | 内置日中 ACG 提示词，适合漫画台词 |
| `ct2` | CTranslate2 | `model_dir`、`device`、`compute_type`、`threads` | OPUS-MT / M2M100 / NLLB 本地推理 |
| `transformers` | 本地 Transformers | `model_dir`、`device`、`quantization`、`max_new_tokens`、`temperature` | 实验性；`4bit/8bit` 需 CUDA + bitsandbytes |

`api_base` 会自动补 `http://` 与 `/v1/chat/completions`；Sakura / 本地 LLM 两种走
同一套 OpenAI 协议，因此「LM Studio 本机 API」与「远程兼容服务」用同一个下拉项。

### 10.5 模型仓库

目录约定（`PDFTOOL_MODELS_DIR` 可整体迁移）：

```
models/
├── hf/                       # HuggingFace 缓存（镜像下载的 tokenizer / processor）
├── ocr/
│   ├── manga-ocr-base/       # kha-white/manga-ocr-base（约 424 MB）
│   └── hayai-ocr-v2/         # JustANormalTinkerer/hayai-ocr-v2（约 594 MB）
├── translate/
│   ├── opus_en_zh/           # hf/ 原始权重 + ct2/ 转换产物 + pdftool_model.json
│   └── nllb_600m/
└── llm/
    └── sakura_7b/            # Sakura-Galtransl-7B-v3.7.gguf（单文件 GGUF）
```

注意：`models/` 只放模型权重，不存放 Python 库。OCR/翻译所需的
`torch / transformers / manga-ocr / easyocr / ctranslate2` 等库安装在运行环境
（conda 的 `pdftool` 环境）里，模型管理对话框的「运行依赖」区只负责检测和
给出安装命令。

下载实现要点：

- 走 `https://hf-mirror.com`（`HF_ENDPOINT`、`HF_HOME` 一并设置，transformers
  加载时也走镜像）；可用界面或环境变量改成官方域名；
- 先用 `/api/models/{repo}?blobs=true` 拿文件清单，再逐文件
  `/resolve/main/{file}?download=true` 流式下载；
- **自动跳过 tf / flax / rust / onnx 权重**：OPUS-MT 仓库原始 1.4 GB，过滤后
  只下 300 MB 的 `pytorch_model.bin`；
- `.part` 临时文件 + 已存在且大小一致的文件直接跳过，中断后可续传；
- 429/5xx 与网络异常退避重试 3 次（镜像大文件常见限流）；
- 翻译模型下载完自动用 `ctranslate2.converters.TransformersConverter` 转
  `int8`，并写 `pdftool_model.json` 记录 `kind`（marian / m2m100 / nllb）。

### 10.6 漫画擦除改进（本轮）

原先直接把「气泡外框」整块涂白，会把气泡描边一起盖掉。现在：

1. `_ink_rect()` 用连通域找出文字笔画，排除贴边的大块（描边）与几乎铺满的轮廓；
2. `_bubble_polygon()` 取描边的**内圈空洞轮廓**并简化成多边形；
3. 重绘时优先用多边形填白（只盖气泡内部，描边完整保留），否则回退到圆角矩形；
4. 多行合并阈值从 `0.85×行高` 放宽到 `1.6×平均行高`，避免同一句台词被拆成
   多个翻译块（英/日漫画模式均生效）。

### 10.7 Python 版本决策

当前 `pdftool` 环境为 **Python 3.10.20（Anaconda）**。逐项核对官方要求：

| 库 | 要求 | 3.10 是否满足 |
| --- | --- | --- |
| torch 2.7.1 / torchvision 0.22.1 | ≥3.9 | ✅（已装 CPU 版） |
| transformers 4.57.x | ≥3.9 | ✅ |
| ctranslate2 4.8.5 | ≥3.9 | ✅ |
| manga-ocr 0.1.x | ≥3.8 | ✅ |
| hayai-ocr 2.3.0 | ≥3.10 | ✅（Tsinghua 镜像暂无，需走 pypi.org） |
| easyocr 1.7.x | ≥3.8 | ✅ |

结论：**不迁移到 3.12/3.13**。迁移需要重装 PySide6、PyMuPDF 与整套 GUI 依赖，
收益为零；3.10 已满足全部目标库。若以后确实要升，建议新建 conda 环境后
`pip install -r requirements.txt` 再整体切换，而不是原地升级。

### 10.8 已安装依赖与命令

```powershell
# 轻量核心（已装）
pip install "transformers>=4.45,<5" ctranslate2 sentencepiece huggingface_hub `
            numpy opencv-python-headless -i https://pypi.tuna.tsinghua.edu.cn/simple

# 离线 OCR / 本地翻译（已装）
pip install torch==2.7.1 torchvision==0.22.1 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install --no-build-isolation easyocr manga-ocr fugashi unidic-lite `
            -i https://pypi.tuna.tsinghua.edu.cn/simple

# Hayai（Tsinghua 镜像没有，必须走官方源）
pip install hayai-ocr -i https://pypi.org/simple
```

注意：
- `hayai-ocr` 会拉 `torchao`，当前 torchao 0.18 要求 torch ≥ 2.11，装上会让
  `transformers` 导入直接失败；本环境已卸掉 torchao。若误装，执行
  `pip uninstall torchao` 即可；
- `--no-build-isolation` 用于跳过 `unidic-lite` 的 setuptools 构建环境（该包
  解压后有 179 MB 词典，首次安装较慢属正常）。

### 10.9 实测记录（本轮）

| # | 用例 | 结果 |
| --- | --- | --- |
| 1 | `model_store.download_repo` 走 hf-mirror | 小模型 11 MB 正常；NLLB 2.37 GB 中途遇 429，重试+续传后成功 |
| 2 | manga-ocr 识别合成日文气泡 | CPU 49.7 s（含加载）；文本「おはよう、今日もいい天気だね。」正确 |
| 3 | Hayai OCR v2 识别同一页面 | CPU 131 s（含首次下载 siglip2 processor + 593 MB 权重）；识别更完整 |
| 4 | CTranslate2 + NLLB-600M 日→中 | 「您好,世界.今天天气很好.」；短句质量中等，可读 |
| 5 | CTranslate2 + OPUS-MT en→zh | 「你好，那里的天气今天真不错。」等；英译中稳定 |
| 6 | 端到端日漫：manga-ocr + NLLB | 2 个气泡块；气泡描边保留，原文清除干净，译文位于气泡内 |
| 7 | 端到端英文：Windows OCR + OPUS en-zh | 2 块；「那里的天气今天真不错。」/「这是漫画中的一句话。」 |
| 8 | OpenAI 兼容服务（本机 mock） | 请求为 `/v1/chat/completions`，含 system+user、model、temperature；解析正常 |
| 9 | Transformers provider（tiny 模型） | 本地目录加载 + 生成成功（输出为随机权重，仅验证链路） |
| 10 | 界面冒烟（offscreen） | 9 个引擎项、9 个翻译服务；manga/hayai 3 字段、ct2 4 字段、sakura 5 字段；工作流切换与参数持久化正常 |

未完成实测（受网络/体积限制，见 10.10）：
- EasyOCR 的模型下载与识别；
- Sakura-7B/13B 真实权重（14 GB 级，建议用 LM Studio 本机加载）；
- 百度 OCR 真实账号（无密钥）。

### 10.10 已知限制（本轮新增）

1. **EasyOCR 模型走 GitHub Releases**：本机 GitHub 下载约 0.2%/45 min，等于不可用。
   若网络可达，选中该引擎首次会自动下载；否则请手动把
   `craft_mlt_25k.pth`、`english_g2.pth`/`japanese_g2.pth` 放到
   `models/ocr/easyocr/`，并在引擎参数里填该目录。
2. **离线翻译质量**：NLLB-600M 对短台词一般，OPUS-MT 日→中社区权重质量不稳定，
   已从模型清单移除；追求漫画语气请用 `sakura` 或 `openai` 接 LM Studio /
   Ollama 跑 Sakura-7B/13B。
3. **transformers 量化**：`4bit/8bit` 依赖 bitsandbytes + CUDA，本机 CPU 环境
   只能选 `none`；GPTQ/AWQ 权重需另装 `auto-gptq`/`auto-awq`（transformer 会自动识别）。
4. **模型体积**：NLLB 原始 2.4 GB + 转换后约 640 MB；`models/` 请预留 ≥6 GB。
5. **镜像限流**：大文件下载建议一次只下一个；管理对话框支持取消，失败后重试会
   自动跳过已完成的文件。

### 10.11 界面操作（本轮）

1. 打开 **工具 → OCR 识别翻译…**；
2. 「OCR 引擎」下拉选择引擎（未安装的会带「（未安装）」后缀）；
3. 点「模型与依赖…」查看/下载模型、复制安装命令；可选下载源，也支持「导入本地…」；
4. 引擎参数随选择动态变化（模型目录、设备、检测模式 / 百度双密钥 / 视觉 API）；
5. 「翻译服务」下拉选择：在线填 Key/地址，本地填模型目录（`models/translate/.../ct2`）；
6. 参数按 `工作流 + 引擎/服务` 独立保存，下次打开自动恢复；
7. 点「刷新引擎状态」可重新探测新装的依赖（会先保存当前输入）。

### 10.12 便携版打包（本轮）

- 脚本：`build_exe.ps1`（PyInstaller onedir，输出 `dist\PdfTool\PdfTool.exe`）；
- 交付物：`PDF工具箱_1.0.0_免安装版.zip`（解压后双击 `PdfTool\PdfTool.exe`）；
- 本版已把 `pdf_tool.ocr` 全部模块（`engines / offline_ocr / online_ocr /
  translate / pipeline / model_store`）编入 PYZ，界面与入口可用；
- `build_exe.ps1` 用 `--exclude-module` 排除了 `torch / transformers / easyocr /
  manga_ocr / hayai_ocr` 等重型可选依赖；内置的 `onnxruntime` 与 PP-OCRv6 模型会随包打入，
  `vendor\tesseract` 也会复制到 exe 同级；
- 未安装的可选引擎在下拉框显示「（未安装）」并给出安装命令；内置 PP-OCRv6 与
  便携 Tesseract 开箱即用，在线 OCR / 在线翻译不受影响；
- 模型目录：打包版为 `PdfTool.exe` 同级的 `models\`（首次点「模型与依赖…」
  会自动创建，也可用环境变量 `PDFTOOL_MODELS_DIR` 指定）；源码运行仍是项目根的
  `models\`。
- 运行日志：打包版为 `PdfTool.exe` 同级的 `logs\`，可用 `PDFTOOL_LOG_DIR` 指定。

## 11. 第三阶段：模型目录重构与运行日志

### 11.1 模型与库分离

- `models/` 只存放模型文件：OCR 权重、CTranslate2 模型、GGUF 大模型；
- OCR/翻译的 Python 库不再和模型混在一起，统一装在 `pdftool` conda 环境中；
- 「模型与依赖」对话框顶部直接显示当前的模型根目录，并说明这里不包含库。

### 11.2 多下载源与单文件模型

下载源在对话框顶部下拉选择，默认 `hf-mirror.com`：

| 下载源 | 适用场景 | 地址 |
| --- | --- | --- |
| hf-mirror.com | 国内网络，推荐 | https://hf-mirror.com |
| huggingface.co | 能访问外网时用官方源 | https://huggingface.co |
| ModelScope 魔搭 | 单文件 GGUF 模型 | https://modelscope.cn |

- 多文件仓库（OCR / CTranslate2）走 `/api/models/{repo}` 列目录后逐文件下载；
- 单文件模型（`files` 字段）直接使用 `/resolve/main/{file}` 直链，不列目录；
- 下载中显示已下载 MB 数；`.part` 临时文件 + 已完成文件跳过，支持失败续传；
- 新增 `sakura_7b` 条目：
  - 仓库 `SakuraLLM/Sakura-GalTransl-7B-v3.7`
  - 文件 `Sakura-Galtransl-7B-v3.7.gguf`（约 6.25 GB）
  - 下载到 `models/llm/sakura_7b/`，用 LM Studio 或 llama.cpp 加载；
- ModelScope 目前只支持单文件模型；选它下载多文件仓库会提示换源。

### 11.3 导入本地模型

每行模型都有「导入本地…」按钮（翻译模型因需要 CTranslate2 转换暂不开放）：

- 大模型：选择已下载的 `.gguf` 文件，程序复制到 `models/llm/<key>/`；
- OCR 模型：选择已下载的模型目录，程序复制到 `models/ocr/<folder>/`；
- 也可以不用按钮，手动把文件放到「存放位置」一行显示的目录里，再点「刷新状态」；
- Sakura 的完整用法写在模型行提示里：导入 → LM Studio 加载并启动本地服务
  （默认 `http://127.0.0.1:1234/v1`）→ OCR 对话框翻译服务选「Sakura 轻小说模型」。

### 11.4 运行日志与闪退记录

新增 `pdf_tool/core/logging_setup.py`：

- 主日志 `logs/pdftool.log`：`RotatingFileHandler`，单文件 2 MB，保留 5 份；
- 记录启动信息（版本、Python、是否打包、日志目录）、后台任务异常、Qt 警告/错误；
- `sys.excepthook` 与 `threading.excepthook` 接管未捕获异常，先落盘再提示；
- `faulthandler` 捕获段错误等解释器级崩溃，写入 `logs/crash-时间-进程号.log`；
  正常退出时会删除只有表头的空 crash 文件，真正闪退的文件保留；
- 错误弹窗新增「复制错误信息」「查看日志」按钮；
- 「帮助 → 运行日志…」可查看最近日志、复制全部、导出日志（`.txt` 合并导出，
  或 `.zip` 打包主日志 + 闪退日志）、直接打开日志目录。

### 11.5 验证记录

| # | 用例 | 结果 |
| --- | --- | --- |
| 1 | 导入假 GGUF 到临时模型目录 | 复制成功，状态变「已下载」，删除后恢复「未下载」 |
| 2 | 日志导出 zip | 文件生成，含主日志 |
| 3 | 子进程模拟段错误 | `crash-*.log` 正常生成，含 `Fatal Python error: Segmentation fault` 与线程栈 |
| 4 | offscreen 界面冒烟 | 6 个模型行、3 个下载源；Sakura 行有「下载 / 导入本地… / 删除」，翻译模型行隐藏导入按钮 |
| 5 | 对话框截图检查 | 780×900 下各行状态、说明、存放位置与按钮完整显示，不重叠 |
| 6 | hf-mirror 断点续传 | 先写入 50 字节 `.part` 再续传，最终内容与原文件一致，`.part` 被清理 |
| 7 | Sakura GGUF 直链 | HEAD 返回 200，`Content-Length` 6254196608（约 6.25 GB） |
| 8 | 便携版解压启动 | `PDF工具箱_1.0.0_免安装版.zip` 解压后进程存活，exe 同级自动生成 `logs\pdftool.log` |

## 12. 第四阶段：方案透明化（当前方案 + 运行日志）

### 12.1 OCR 引擎说明

| 引擎 | 在线/离线 | 适合场景 | 需要准备 | 说明 |
| --- | --- | --- | --- | --- |
| PDF 文字层 | 离线 | 数字版 PDF、电子书 | 无 | 直接读原文，精度最高；有文字层时不会调用 OCR |
| PP-OCRv6（ONNX） | 离线 | 中英日扫描件、漫画 | 随包内置 | 默认引擎；N 卡有 CUDA12 + cuDNN9 时自动用 GPU，否则 CPU |
| Tesseract 5 | 离线 | 多语种兜底 | `vendor\tesseract`（随包内置） | 便携版直接随包分发，支持 `eng` / `jpn` / `jpn_vert`；比 PP-OCRv6 慢，作为后备 |
| manga-ocr | 离线 | 日文漫画气泡、竖排台词 | `models/ocr/manga-ocr-base` | 日语「自动」首选；模型已下载时优先使用 |
| Hayai OCR v2 | 离线 | 日文漫画、整页快速识别 | `models/ocr/hayai-ocr-v2` | 速度比 manga-ocr 快，自动顺序排第二 |
| EasyOCR | 离线 | 兜底识别 | `pip install easyocr` + 模型文件（默认 `models/ocr/easyocr`） | 首次使用需从 GitHub 下载检测/识别模型；网络不通会初始化失败，自动模式会避开未下载模型的 EasyOCR |
| 百度 OCR | 在线 | 中文/日文扫描件 | API Key + Secret Key | 需要联网并填写密钥 |
| 视觉模型 OCR | 在线/本地 HTTP | 复杂版式、手写体 | OpenAI 兼容视觉服务 | 走视觉接口，速度与费用取决于服务 |

「自动」的候选顺序：

- 日语：manga-ocr → Hayai OCR → Tesseract → PP-OCRv6（ONNX）→ EasyOCR；
- 英语：PP-OCRv6（ONNX）→ Tesseract → EasyOCR；
- 已下载本地模型的引擎会排在前面；有文字层的页面仍然优先文字层。

### 12.2 翻译服务说明

| 服务 | 在线/离线 | 需要准备 | 说明 |
| --- | --- | --- | --- |
| 自动 | 在线 | 无 | 启动任务时现场探测：谷歌 → MyMemory，谁通就用谁；日志会写出实际选中的服务 |
| 谷歌翻译 | 在线 | 无 | 免密钥网页端点，部分网络不可达 |
| MyMemory | 在线 | 无 | 免密钥，单次长度有限，程序会自动分块 |
| DeepL | 在线 | API Key | 质量好，免费版用 `api-free.deepl.com` |
| LibreTranslate | 在线/自建 | 服务地址、可选 Key | 可填自己的服务器，适合内网部署 |
| OpenAI 兼容接口 | 本地 HTTP 或在线 | 服务地址 + 模型名 | 适用于 LM Studio / Ollama / vLLM；**不会直接读取 models\llm 里的 GGUF**，要先把 GGUF 加载进服务 |
| Sakura 轻小说模型 | 本地 HTTP | GGUF 文件 + LM Studio/llama.cpp | 本质仍是 OpenAI 兼容接口，只是预设了日译中提示词与默认地址 |
| CTranslate2 | 完全离线 | `models/translate/<key>/ct2` | OPUS / M2M100 / NLLB，CPU 可用 int8，不访问网络 |
| Transformers | 完全离线 | 本地 HF 模型目录 | 实验性，支持 4bit/8bit 量化，加载较慢 |

### 12.3 界面「当前方案」框

OCR 对话框新增「当前方案（同时写入运行日志）」区块，选择引擎、翻译服务、模型或修改参数后即时刷新：

- 自动引擎会显示「自动 → 实际推荐引擎」以及完整候选顺序；
- 本地 OCR 模型显示模型目录与是否已下载；
- CTranslate2 显示模型名称、`model.bin` 所在目录、设备/精度/线程；
- OpenAI 兼容接口显示服务地址、实际请求地址、模型名与 Key 是否填写；
- 自动翻译显示探测顺序，任务开始后日志会追加实际选中的服务。

### 12.4 运行日志字段

任务开始时按以下顺序写入日志（同时显示在对话框日志区）：

```text
工作流：日译中（日文漫画 / 文献）；识别语言：日语 → 译文：中文；文档模式：漫画
OCR 方案：自动 → manga-ocr（日文离线 OCR，模型已下载）
  OCR · 自动顺序（日语）：manga-ocr → Hayai OCR → Tesseract → PP-OCRv6（ONNX）...
  OCR · 优先选择已下载本地模型的引擎；数字版页面若优先文字层，则不会调用 OCR。
  OCR · 本地模型：D:\...\models\ocr\manga-ocr-base（已下载）
翻译方案：CTranslate2 本地模型（完全离线）
  翻译 · 本地模型：NLLB-200 600M 多语种（约 2.4 GB）
  翻译 · 模型目录：D:\...\models\translate\nllb_600m\ct2（文件完整，可直接离线翻译）
  翻译 · 设备：CPU；精度：int8；线程：0
  翻译 · 完全离线，不访问网络，也不依赖 LM Studio。
输出参数：DPI 200；优先文字层 否；页面：全部页面
```

自动翻译任务会先探测服务，再写出「翻译方案：自动 → 谷歌翻译（免密钥）」；处理结束再追加汇总：

```text
处理完成：共 1 页（OCR 1 页，文字层 0 页），2 个文本块；OCR 引擎 Hayai OCR v2；翻译服务 CTranslate2 本地模型（完全离线）
```

如果自动探测全部失败，日志仍会先写出候选方案，再抛出可读错误，避免只看到「自动」两个字。

### 12.5 离线模型实测

| 模型 | 位置 | 实测结果 |
| --- | --- | --- |
| manga-ocr-base | `models/ocr/manga-ocr-base` | 识别「こんにちは、世界！」成功；CPU 首次加载约 99 秒 |
| hayai-ocr-v2 | `models/ocr/hayai-ocr-v2` | 识别「こんにちは、世界!」成功；约 17.6 秒 |
| OPUS en→zh | `models/translate/opus_en_zh/ct2` | `Hello world, this is a test.` → `你好世界,这是个测试`，0.45 秒 |
| NLLB-200 600M | `models/translate/nllb_600m/ct2` | 英→中 `你好,这是一个测试.`；日→中 `这就是世界,这是一个测试.`；首次加载约 41 秒，之后 0.31 秒 |
| M2M100 418M | 未下载 | 需要时在「模型与依赖」里下载 |
| Sakura 7B GGUF | 未下载 | 需要 LM Studio / llama.cpp 加载，不能直接被 CTranslate2 使用 |
| 端到端：扫描日文 → Hayai OCR → NLLB | 生成的单页扫描 PDF | 输出 PDF 43 KB，1 个文本块「世界!你好,这是一个翻译测试.」；日志含模型路径、设备、精度、线程 |
| 端到端：OCR 对话框（文字层） | 英文文字层 PDF | 自动 → PDF 文字层；CT2 NLLB 翻译；状态「完成：1 页，1 个文本块」，逐页日志正常 |

### 12.6 本轮界面与缺陷修复

- 说明文字从低对比度 `palette(mid)` 改为正文色 `palette(windowText)`，字号统一 12px；
  「模型与依赖」对话框的存放位置、提示、状态同样调整；
- OCR 对话框结果摘要修复了把 `engines` 字符串逐字符拼接的问题；
- OCR 对话框启动任务时改为传入 `RenderSource`，修复了「'WindowsPath' object has no attribute 'data'」错误；
- 完成后的逐页日志改为输出「第 N 页：文字层 / OCR，M 个文本块」，修复了把 `PageResult`
  对象直接塞给文本框导致的类型错误；
- 「运行日志」对话框的日志路径与闪退提示同步改为正文色 12px；
- EasyOCR 初始化失败（典型是首次下载模型时 GitHub 连接被断开）不再被包装成「PDF 文件损坏」，
  改为明确的「EasyOCR 识别模型未就绪」提示，列出缺失文件和模型目录，并建议改用
  PP-OCRv6 / Tesseract / manga-ocr；自动模式也不会再推荐模型未下载的 EasyOCR。
- EasyOCR 模型默认目录由 `C:\Users\<用户>\.EasyOCR\model` 改为项目/打包版旁边的
  `models/ocr/easyocr`，不再占用 C 盘；检测模型 `craft_mlt_25k.pth`、英文识别模型
  `english_g2.pth` 已移动到该目录，日语还需 `japanese_g2.pth`。
- 修复下拉框选项顺序错误：参数值曾被存成显示文字（如 `CUDA 显卡`、`int8（最快）`），
  CTranslate2 因此报 `unsupported device cuda 显卡`。现在下拉框按「显示文字 / 参数值」
  正确区分，并会自动把旧设置里的显示文字迁移回参数值。
- CTranslate2 选了 CUDA 但本机缺少 cuBLAS/cuDNN 运行库时，会自动回退 CPU 并在日志
  写明原因，不再让整份文档翻译失败；「线程数 0」表示自动使用 CTranslate2 默认线程数。

## 13. 第五阶段：移除 Windows OCR、段落级分块与内置离线引擎

### 13.1 为什么要移除 Windows OCR

旧实现用 PowerShell 桥接 Windows.Media.Ocr。实测暴露两个问题：

1. 只按行输出，行的切分受系统排版分析影响，段落信息丢失；
2. 虚线/气泡/多栏页面上识别质量不稳定，语言又取决于系统 OCR 语言包。

用户反馈「翻译不流畅」的主要原因不是翻译服务，而是**每一行都单独成块送去翻译**。
2026-11 起删除全部 WinRT / PowerShell 代码与界面项，扫描页改用 RapidOCR / Tesseract。

### 13.2 段落级分块（text_group.py）

移植 manga-image-translator 的 `textline_merge` 思路：

- 合并谓词参考 `quadrilateral_can_merge_region`：字号比、行距、重叠、对齐；
- 连通分量用并查集；
- 再用 MST 的「均值 + 2σ」与「1.5 倍字号」双阈值递归拆分过大的分量；
- 新增引擎段落号（Tesseract `block+par`、PyMuPDF block）与页面上限兜底；
- 页眉页脚隔离；
- 原文擦除与白底覆盖改成逐行矩形，避免合并块的并集矩形误删邻栏。

实测：两段 5 行 → 2 块；双栏 4 行 → 2 块；散标签 3 行 → 3 块；
标题+正文 3 行 → 2 块；横贯整页标题 + 双栏 5 行 → 3 块；
数字版 PDF（部分行被拆成单行 block）11 行 → 3 块；
漫画扫描页（RapidOCR）29 行 → 9 块，8 个气泡各自成块、1 条独立标题。

### 13.3 内置离线 OCR

| 引擎 | 内置内容 | 说明 |
| --- | --- | --- |
| PP-OCRv6 | `PP-OCRv6/` 三个 ONNX 模型 + onnxruntime | 默认引擎，中英日离线可用 |
| Tesseract 5 | `vendor/tesseract` + `eng` / `jpn` / `jpn_vert` | 便携版优先探测，显式 `--tessdata-dir` |

- Tesseract 新增页面分割模式（`--psm 3/5/6`），竖排语言自动用 `psm 5`；
- 引擎探测结果按 exe 路径缓存，重新检测会清空缓存；
- 翻译前的 `normalize_source` 会把日文行直接拼接、英文断词连字符还原，避免逐行翻译的割裂感。

### 13.4 打包变化

- `requirements.txt` 增加 `rapidocr_onnxruntime` 与 `onnxruntime`；
- `build_exe.ps1` 不再排除 `numpy` / `cv2`，改为 `--collect-all rapidocr_onnxruntime`
  与 `--collect-binaries onnxruntime`（只收运行库，避免把 onnxruntime 的训练工具和
  scipy 一起打进包），并复制 `vendor\tesseract` 到 `dist\PdfTool`；
- 压缩包版本号改为 `1.1.0`。
