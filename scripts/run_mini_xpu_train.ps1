# =====================================================================
# 一键跑通 DiffSinger 主分支 XPU 最小合成数据全链路：
#   生成合成数据 -> scripts/binarize.py -> scripts/train.py(XPU) -> checkpoint
# py 与本 ps1 同目录：D:\diffsinger\setup\
# 用法：pwsh -File run_mini_xpu_train.ps1   （Windows PowerShell 5.1 也可直接运行）
# 说明：mini 是合成数据，只验证管线与 checkpoint 落盘，模型学不到真实歌声；
#       真实歌手训练请把 configs/mini_xpu_acoustic.yaml 的 datasets/binary_data_dir
#       替换为 Opencpop 或自备录音数据集。
# =====================================================================
$ErrorActionPreference = 'Continue'
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:http_proxy=''; $env:https_proxy=''; $env:NO_PROXY='*'

$Root  = if ($env:DS_ROOT) { $env:DS_ROOT } else { 'D:\diffsinger' }
$Py    = Join-Path $Root 'venv_xpu\Scripts\python.exe'
$Cfg   = 'configs/mini_xpu_acoustic.yaml'
$Maker = Join-Path $PSScriptRoot 'make_minimal_dataset.py'
$RawCsv = Join-Path $Root 'data\mini\raw\transcriptions.csv'

if (-not (Test-Path -LiteralPath $Py)) {
    Write-Host "FATAL: $Py 不存在（先跑 rebuild_venv_xpu.ps1）" -ForegroundColor Red
    Read-Host '按回车退出'; exit 1
}
if (-not (Test-Path -LiteralPath (Join-Path $Root $Cfg))) {
    Write-Host "FATAL: 缺少 $Cfg（把发布包 configs/mini_xpu_acoustic.yaml 复制到 $Root\configs\）" -ForegroundColor Red
    Read-Host '按回车退出'; exit 1
}

Push-Location $Root
try {
    if (-not (Test-Path -LiteralPath $RawCsv)) {
        Write-Host '== [1/3] 生成最小合成数据集 ==' -ForegroundColor Cyan
        & $Py $Maker
        if ($LASTEXITCODE -ne 0) { Write-Host '生成数据失败' -ForegroundColor Red; Read-Host '按回车退出'; exit 1 }
    } else {
        Write-Host '== [1/3] data/mini/raw 已存在，跳过生成 ==' -ForegroundColor DarkGray
    }

    Write-Host '== [2/3] binarize（raw -> train/valid.meta + data）==' -ForegroundColor Cyan
    & $Py scripts\binarize.py --config $Cfg
    if ($LASTEXITCODE -ne 0) { Write-Host 'binarize 失败' -ForegroundColor Red; Read-Host '按回车退出'; exit 1 }

    Write-Host '== [3/3] XPU 训练（mini 配置：20 步流程验证）==' -ForegroundColor Cyan
    & $Py scripts\train.py --config $Cfg --exp_name mini_xpu --reset
    if ($LASTEXITCODE -ne 0) { Write-Host 'train 失败' -ForegroundColor Red; Read-Host '按回车退出'; exit 1 }

    Write-Host 'MINI_XPU_TRAIN_OK' -ForegroundColor Green
    Write-Host "checkpoint 目录：$Root\checkpoints\mini_xpu\"
}
finally {
    Pop-Location
}
Read-Host '按回车退出'
