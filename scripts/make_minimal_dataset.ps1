# =====================================================================
# 生成 DiffSinger 最小合法合成训练数据集（py 与本 ps1 同目录）
# 用法：pwsh -File make_minimal_dataset.ps1
# =====================================================================
$ErrorActionPreference = 'Continue'
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:http_proxy=''; $env:https_proxy=''; $env:NO_PROXY='*'
$Root  = if ($env:DS_ROOT) { $env:DS_ROOT } else { 'D:\diffsinger' }
$XpuPy = Join-Path $Root 'venv_xpu\Scripts\python.exe'
$Py    = Join-Path $PSScriptRoot 'make_minimal_dataset.py'
if (-not (Test-Path -LiteralPath $XpuPy)) { Write-Host "FATAL: $XpuPy 不存在" -ForegroundColor Red; Read-Host '回车退出'; exit 1 }
& $XpuPy $Py
Write-Host "exit=$LASTEXITCODE"
Read-Host '按回车退出'
