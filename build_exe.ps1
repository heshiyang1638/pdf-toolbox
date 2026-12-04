# Build the portable (no-install) edition: PyInstaller onedir + a slim offline model, zipped.
# Run (Python 3.12, PyInstaller installed in the active environment):
#   conda activate pdftool
#   .\build_exe.ps1
# Output:
#   dist\PdfTool\PdfTool.exe                                  run directly
#   PDF工具箱_1.1.0_免安装版.zip                               unzip and use
#
# Bundled: PySide6 / PyMuPDF / CTranslate2 / sentencepiece / OPUS-MT en->zh (int8)
#          Tesseract portable (vendor\tesseract, with tessdata)
#          prompts.json (built-in translation prompts; a copy next to the exe overrides it)
#          OCR models under models\ next to the exe: PP-OCRv6 dictionary (small),
#          CTD-dmMaze (~90 MB) and Ogkalu-bubble (~11 MB) detectors
# Not bundled: ONNX Runtime (CPU ~40 MB / GPU CUDA 12 ~390 MB / GPU CUDA 13 ~226 MB),
#              PP-OCRv6 det / rec onnx (~139 MB),
#              torch, transformers, EasyOCR, manga-ocr, Sakura (too large)
#              (download them from the "OCR models" dialog into deps\ / models\PP-OCRv6 next to the exe)
#
# NOTE: keep this file ASCII-only. Windows PowerShell 5.x reads BOM-less UTF-8 as ANSI,
# so non-ASCII literals would turn into mojibake in output paths. The zip name below is
# assembled from code points for that reason (PDF + 工具箱 + _1.1.0_ + 免安装版 + .zip).

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

# conda keeps OpenSSL / libffi / liblzma / expat under <env>\Library\bin, which
# PyInstaller does not search. Without them the frozen app loses HTTPS downloads
# (_ssl / _hashlib) and ctypes.
$pyRoot = Split-Path -Parent (Split-Path -Parent (Get-Command pyinstaller).Path)
if (-not $pyRoot) { throw "Cannot locate the Python environment (pyinstaller not on PATH)." }
$condaBin = Join-Path $pyRoot "Library\bin"
$extraDlls = @()
foreach ($name in @("libssl-3-x64.dll", "libcrypto-3-x64.dll", "ffi.dll",
                    "liblzma.dll", "libexpat.dll", "LIBBZ2.dll")) {
  $file = Join-Path $condaBin $name
  if (Test-Path -LiteralPath $file) {
    $extraDlls += @("--add-binary", ($file + ";."))
  } else {
    Write-Host ("WARN: " + $name + " not found under " + $condaBin)
  }
}
Write-Host ("Extra DLLs: " + $extraDlls.Count / 2)

# PyInstaller writes progress/warnings to stderr; with ErrorActionPreference=Stop
# Windows PowerShell 5 turns the first stderr line into a terminating error.
$buildPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
pyinstaller `
  $extraDlls `
  --noconfirm `
  --clean `
  --windowed `
  --onedir `
  --name PdfTool `
  --icon "pdf_tool\ui\assets\pdf_Icon.ico" `
  --paths . `
  --add-data "pdf_tool/ui/assets;pdf_tool/ui/assets" `
  --add-data "pdf_tool/ocr/prompts.json;pdf_tool/ocr" `
  --collect-all pymupdf `
  --collect-data ctranslate2 `
  --collect-binaries ctranslate2 `
  --collect-all sentencepiece `
  --collect-all pip `
  --exclude-module scipy `
  --exclude-module tkinter `
  --exclude-module torch `
  --exclude-module torchvision `
  --exclude-module transformers `
  --exclude-module huggingface_hub `
  --exclude-module tokenizers `
  --exclude-module safetensors `
  --exclude-module easyocr `
  --exclude-module manga_ocr `
  --exclude-module hayai_ocr `
  --exclude-module onnxruntime `
  main.py
$buildCode = $LASTEXITCODE
$ErrorActionPreference = $buildPref
if ($buildCode -ne 0) { throw ("PyInstaller failed with exit code " + $buildCode) }

# ---------- 内置离线翻译模型：只带 ct2 权重 + 分词文件，不带 300 MB 的原始 HF 权重 ----------
$modelSrc = Join-Path $root "models\translate\opus_en_zh"
$modelDst = Join-Path $root "dist\PdfTool\models\translate\opus_en_zh"
if (Test-Path $modelDst) { Remove-Item -LiteralPath $modelDst -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $modelDst "ct2") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $modelDst "hf") | Out-Null
Copy-Item -Path (Join-Path $modelSrc "ct2\*") -Destination (Join-Path $modelDst "ct2") -Recurse -Force
Copy-Item -Path (Join-Path $modelSrc "pdftool_model.json") -Destination $modelDst -Force
foreach ($name in @("source.spm", "target.spm", "vocab.json", "tokenizer_config.json")) {
  $file = Join-Path $modelSrc ("hf\" + $name)
  if (Test-Path $file) { Copy-Item -Path $file -Destination (Join-Path $modelDst "hf") -Force }
}

# ---------- bundled OCR models: PP-OCRv6 dictionary + CTD / bubble detectors ----------
$distModels = Join-Path $root "dist\PdfTool\models"
$ppocrDst = Join-Path $distModels "PP-OCRv6"
New-Item -ItemType Directory -Force -Path $ppocrDst | Out-Null
$dictSrc = Join-Path $root "models\PP-OCRv6\ppocrv6_dict.txt"
if (Test-Path $dictSrc) {
  Copy-Item -Path $dictSrc -Destination $ppocrDst -Force
} else {
  Write-Host "WARN: models\PP-OCRv6\ppocrv6_dict.txt not found"
}
foreach ($name in @("CTD-dmMaze", "Ogkalu-bubble")) {
  $src = Join-Path $root ("models\" + $name)
  $dst = Join-Path $distModels $name
  if (-not (Test-Path $src)) {
    Write-Host "WARN: models\$name not found"
    continue
  }
  if (Test-Path $dst) { Remove-Item -LiteralPath $dst -Recurse -Force }
  Copy-Item -Path $src -Destination $dst -Recurse -Force
}

# 大模型由 LM Studio 管理，安装目录不再保留 models\llm
$llmDir = Join-Path $distModels "llm"
if (Test-Path $llmDir) { Remove-Item -LiteralPath $llmDir -Recurse -Force }

# ---------- bundled Tesseract portable ----------
$tessSrc = Join-Path $root "vendor\tesseract"
$vendorDst = Join-Path $root "dist\PdfTool\vendor"
New-Item -ItemType Directory -Force -Path $vendorDst | Out-Null
if (Test-Path $tessSrc) {
  if (Test-Path (Join-Path $vendorDst "tesseract")) {
    Remove-Item -LiteralPath (Join-Path $vendorDst "tesseract") -Recurse -Force
  }
  Copy-Item -Path $tessSrc -Destination $vendorDst -Recurse -Force
} else {
  Write-Host "WARN: vendor\tesseract not found; Tesseract will fall back to a system install"
}

# Zip name built from code points: PDF + 工具箱 + _1.1.0_ + 免安装版 + .zip
$zipName = "PDF" + [char]0x5DE5 + [char]0x5177 + [char]0x7BB1 + "_1.1.0_" +
  [char]0x514D + [char]0x5B89 + [char]0x88C5 + [char]0x7248 + ".zip"
$zip = Join-Path $root $zipName
if (Test-Path $zip) { Remove-Item -LiteralPath $zip -Force }
Compress-Archive -Path "dist\PdfTool" -DestinationPath $zip -CompressionLevel Optimal

Write-Host "Done: dist\PdfTool\PdfTool.exe"
Write-Host "Zip:  $zipName"
