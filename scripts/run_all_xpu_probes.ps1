# =====================================================================
# 顺序运行 DiffSinger XPU 全部验证探针（py 与本 ps1 同目录）
# 前置：已运行 rebuild_venv_xpu.ps1 与 patch_xpu_training.ps1
# 用法：pwsh -File run_all_xpu_probes.ps1
# =====================================================================
$ErrorActionPreference = 'Continue'
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:http_proxy=''; $env:https_proxy=''; $env:NO_PROXY='*'

$Here  = $PSScriptRoot
$Root  = if ($env:DS_ROOT) { $env:DS_ROOT } else { 'D:\diffsinger' }
$XpuPy = Join-Path $Root 'venv_xpu\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $XpuPy)) {
    Write-Host "未找到 $XpuPy，请先运行 rebuild_venv_xpu.ps1" -ForegroundColor Red
    Read-Host '回车退出'; exit 1
}

$probes = @(
    'probe_ds_xpu_model.py',
    'probe_ds_xpu_lightning_trainer.py',
    'verify_xpu_patch.py',
    'probe_acoustic_task_xpu_train.py'
)

$i = 0
foreach ($p in $probes) {
    $i++
    $path = Join-Path $Here $p
    Write-Host "`n=== 探针 $i/$($probes.Count): $p ===" -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath $path)) { Write-Host "  [skip] 缺少 $p" -ForegroundColor Yellow; continue }
    & $XpuPy $path
    if ($LASTEXITCODE -ne 0) { Write-Host "探针 $p 失败（exit $LASTEXITCODE），停止。" -ForegroundColor Red; Read-Host '回车退出'; exit 1 }
}

Write-Host "`n全部 XPU 探针通过。" -ForegroundColor Green
Read-Host '按回车退出'
