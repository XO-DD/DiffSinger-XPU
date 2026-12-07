# =====================================================================
# 应用 DiffSinger 主分支 XPU 训练适配补丁（幂等、可回滚）
# py 与本 ps1 同目录：D:\diffsinger\setup\
# 用法：pwsh -File D:\diffsinger\setup\patch_xpu_training.ps1
# 回滚：把 setup\xpu_patch_backup\training_utils.py.orig 复制回 utils\training_utils.py
# =====================================================================
$ErrorActionPreference = 'Continue'
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:http_proxy=''; $env:https_proxy=''; $env:NO_PROXY='*'

$Root  = if ($env:DS_ROOT) { $env:DS_ROOT } else { 'D:\diffsinger' }
$XpuPy = Join-Path $Root 'venv_xpu\Scripts\python.exe'
$Py    = Join-Path $Root 'setup\patch_xpu_training.py'

if (-not (Test-Path -LiteralPath $XpuPy)) { Write-Host "FATAL: $XpuPy 不存在"; Read-Host '回车退出'; exit 1 }
if (-not (Test-Path -LiteralPath $Py))    { Write-Host "FATAL: $Py 不存在"; Read-Host '回车退出'; exit 1 }

& $XpuPy $Py
$code = $LASTEXITCODE
Write-Host "patch exit code = $code"
Read-Host '按回车退出'
