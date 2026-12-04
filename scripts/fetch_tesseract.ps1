# Fetch a portable Tesseract 5 into vendor\tesseract (tesseract.exe + DLLs + tessdata).
# Run:
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_tesseract.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_tesseract.ps1 -Force
#
# Sources, in order:
#   1. an already installed Tesseract (Program Files / LocalAppData) is copied as-is;
#   2. otherwise the UB Mannheim installer is downloaded and unpacked with 7-Zip.
# GitHub downloads go through https://ghfast.top when the direct host fails.
# Keep this file ASCII-only (Windows PowerShell 5.x reads BOM-less UTF-8 as ANSI).

param([switch]$Force)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$target = Join-Path $root "vendor\tesseract"
$exe = Join-Path $target "tesseract.exe"
$installerName = "tesseract-ocr-w64-setup-5.4.0.20240606.exe"
$installerPath = Join-Path $env:TEMP $installerName
$extractPath = Join-Path $env:TEMP "pdftool_tesseract_extract"
$mirrors = @("https://ghfast.top/", "")
$dataBase = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/"

function Find-SevenZip {
  $paths = @(
    (Join-Path $env:ProgramFiles "7-Zip\7z.exe"),
    (Join-Path ${env:ProgramFiles(x86)} "7-Zip\7z.exe")
  )
  foreach ($path in $paths) {
    if ($path -and (Test-Path $path)) { return $path }
  }
  $cmd = Get-Command 7z -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  return $null
}

function Download-File($url, $dest) {
  Write-Host "Downloading $url"
  $client = New-Object System.Net.WebClient
  $client.Headers.Add("User-Agent", "pdftool")
  $client.DownloadFile($url, $dest)
  $client.Dispose()
}

function Download-WithMirrors($relativeUrl, $dest) {
  $errors = @()
  foreach ($base in $mirrors) {
    try {
      Download-File ($base + $relativeUrl) $dest
      return
    } catch {
      $errors += "$base -> $($_.Exception.Message)"
    }
  }
  throw ("All download sources failed:`n" + ($errors -join "`n"))
}

function Ensure-Language($tessdata, $code) {
  $file = Join-Path $tessdata ($code + ".traineddata")
  if (Test-Path $file) { return }
  New-Item -ItemType Directory -Force -Path $tessdata | Out-Null
  Download-WithMirrors ($dataBase + $code + ".traineddata") $file
}

function Copy-Runtime($source) {
  if (-not (Test-Path (Join-Path $source "tesseract.exe"))) {
    throw "tesseract.exe is missing in $source"
  }
  if (Test-Path $target) { Remove-Item -LiteralPath $target -Recurse -Force }
  New-Item -ItemType Directory -Force -Path $target | Out-Null
  Copy-Item -LiteralPath (Join-Path $source "tesseract.exe") -Destination $target -Force
  Get-ChildItem -LiteralPath $source -Filter "*.dll" -File | Copy-Item -Destination $target -Force
  $dataSrc = Join-Path $source "tessdata"
  if (Test-Path $dataSrc) {
    $dataDst = Join-Path $target "tessdata"
    New-Item -ItemType Directory -Force -Path $dataDst | Out-Null
    foreach ($code in @("eng", "osd", "jpn", "jpn_vert")) {
      $file = Join-Path $dataSrc ($code + ".traineddata")
      if (Test-Path $file) { Copy-Item -LiteralPath $file -Destination $dataDst -Force }
    }
    # tsv/hocr/pdf 等输出格式由 tessdata\configs 下的配置文件定义，缺了会退化成纯文本
    $configSrc = Join-Path $dataSrc "configs"
    if (Test-Path $configSrc) {
      Copy-Item -LiteralPath $configSrc -Destination (Join-Path $dataDst "configs") -Recurse -Force
    }
  }
  Ensure-Language (Join-Path $target "tessdata") "eng"
  Ensure-Language (Join-Path $target "tessdata") "osd"
  Ensure-Language (Join-Path $target "tessdata") "jpn"
  Ensure-Language (Join-Path $target "tessdata") "jpn_vert"
}

function Verify-Tesseract($path) {
  Write-Host "Version:"
  & $path --version | Select-Object -First 1
  Write-Host "Languages:"
  & $path --list-langs --tessdata-dir (Join-Path (Split-Path -Parent $path) "tessdata")
}

if ((Test-Path $exe) -and -not $Force) {
  Write-Host "Already present: $exe"
  Ensure-Language (Join-Path $target "tessdata") "eng"
  Ensure-Language (Join-Path $target "tessdata") "osd"
  Ensure-Language (Join-Path $target "tessdata") "jpn"
  Ensure-Language (Join-Path $target "tessdata") "jpn_vert"
  Verify-Tesseract $exe
  exit 0
}

Write-Host "Fetching Tesseract 5 into $target"

# 1) Copy an installed Tesseract when available.
$installed = $null
$candidates = @(
  (Join-Path $env:ProgramFiles "Tesseract-OCR"),
  (Join-Path ${env:ProgramFiles(x86)} "Tesseract-OCR"),
  (Join-Path $env:LOCALAPPDATA "Programs\Tesseract-OCR")
)
foreach ($dir in $candidates) {
  if ($dir -and (Test-Path (Join-Path $dir "tesseract.exe"))) { $installed = $dir; break }
}
if ($installed) {
  Write-Host "Copying installed Tesseract: $installed"
  Copy-Runtime $installed
  Verify-Tesseract $exe
  exit 0
}

# 2) Download and unpack the UB Mannheim installer.
$seven = Find-SevenZip
if (-not $seven) {
  throw "7-Zip (7z.exe) is required to unpack the Tesseract installer. Install 7-Zip or copy an installed Tesseract to vendor\tesseract manually."
}
if (-not (Test-Path $installerPath)) {
  Download-WithMirrors ("https://github.com/UB-Mannheim/tesseract/releases/download/v5.4.0.20240606/" + $installerName) $installerPath
}
if (Test-Path $extractPath) { Remove-Item -LiteralPath $extractPath -Recurse -Force }
New-Item -ItemType Directory -Force -Path $extractPath | Out-Null
& $seven x $installerPath ("-o" + $extractPath) -y | Out-Null
if ($LASTEXITCODE -ne 0) { throw "7-Zip extraction failed with exit code $LASTEXITCODE" }

$found = Get-ChildItem -Path $extractPath -Filter "tesseract.exe" -Recurse | Select-Object -First 1
if (-not $found) { throw "tesseract.exe was not found in the extracted installer" }
Copy-Runtime (Split-Path -Parent $found.FullName)
Verify-Tesseract $exe

Remove-Item -LiteralPath $extractPath -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "Done: $exe (about $([math]::Round((Get-ChildItem $target -Recurse | Measure-Object Length -Sum).Sum / 1MB, 1)) MB)"
