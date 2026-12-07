# =====================================================================
# 重建 DiffSinger XPU 虚拟环境 venv_xpu（Windows / Intel Arc，PowerShell 7）
# 目标：D:\diffsinger\venv_xpu  (Python 3.11, torch 2.15.0+xpu, lightning 2.3.3)
# 关键版本约束（实测，勿随意升级）：
#   - torch==2.15.0+xpu  来自 https://download.pytorch.org/whl/xpu
#   - lightning==2.3.3 + pytorch-lightning==2.3.3（主分支 v2.5.1 按 2.3.x 编写；
#     2.6.x 移除了 accelerator_connector._register_external_accelerators_and_strategies）
#   - numpy==1.26.4
# 用法：pwsh -File rebuild_venv_xpu.ps1
# =====================================================================
$ErrorActionPreference = 'Continue'
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:http_proxy=''; $env:https_proxy=''; $env:NO_PROXY='*'

$Root      = if ($env:DS_ROOT) { $env:DS_ROOT } else { 'D:\diffsinger' }
$Py311     = 'D:\Python311\python.exe'
$VenvDir   = Join-Path $Root 'venv_xpu'
$VenvPy    = Join-Path $VenvDir 'Scripts\python.exe'
$Tsinhua   = 'https://pypi.tuna.tsinghua.edu.cn/simple'
$TorchXpu  = 'https://download.pytorch.org/whl/xpu'

Write-Host "=== 重建 venv_xpu ===" -ForegroundColor Cyan
if (-not (Test-Path -LiteralPath $Py311)) { Write-Host "FATAL: 未找到 $Py311（请先装 Python 3.11 到 D:\Python311）" -ForegroundColor Red; Read-Host '回车退出'; exit 1 }

if (Test-Path -LiteralPath $VenvDir) {
    $bak = "$VenvDir.bak_$(Get-Date -Format yyyyMMdd_HHmmss)"
    Write-Host "发现旧 venv_xpu，改名备份为 $bak"
    Rename-Item -LiteralPath $VenvDir -NewName (Split-Path $bak -Leaf)
}

Write-Host "[1/6] 创建 venv ..."
& $Py311 -m venv $VenvDir
if (-not (Test-Path -LiteralPath $VenvPy)) { Write-Host "FATAL: venv 创建失败" -ForegroundColor Red; Read-Host '回车退出'; exit 1 }

Write-Host "[2/6] 升级 pip ..."
& $VenvPy -m pip install -U pip -i $Tsinhua

Write-Host "[3/6] 安装 torch 2.15.0+xpu（download.pytorch.org）..."
& $VenvPy -m pip install "torch==2.15.0+xpu" --index-url $TorchXpu
if ($LASTEXITCODE -ne 0) { Write-Host "FATAL: torch xpu 安装失败，检查网络/代理" -ForegroundColor Red; Read-Host '回车退出'; exit 1 }

Write-Host "[4/6] 安装 numpy 1.26.4 + lightning 2.3.3 ..."
& $VenvPy -m pip install "numpy==1.26.4" "lightning==2.3.3" "pytorch-lightning==2.3.3" -i $Tsinhua
if ($LASTEXITCODE -ne 0) { Write-Host "FATAL: lightning 安装失败" -ForegroundColor Red; Read-Host '回车退出'; exit 1 }

Write-Host "[5/6] 安装主分支训练依赖（清华源，排除 torch/lightning/numpy）..."
$req = Join-Path $Root 'requirements.txt'
if (Test-Path -LiteralPath $req) {
    $exclude = '^(torch|torchvision|torchaudio|lightning|pytorch-lightning|numpy)([<>=!~].*)?$'
    $filtered = Join-Path $env:TEMP "ds_req_xpu_$(Get-Random).txt"
    Get-Content $req | Where-Object { $_ -and ($_ -notmatch $exclude) } | Set-Content -LiteralPath $filtered -Encoding utf8
    & $VenvPy -m pip install -r $filtered -i $Tsinhua
    Remove-Item -LiteralPath $filtered -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "  [warn] 未找到 $req，跳过（探针仅需 torch/lightning/numpy）" -ForegroundColor Yellow
}

Write-Host "[6/6] 版本复验 ..." -ForegroundColor Green
& $VenvPy -c "import torch;print('torch',torch.__version__,'xpu',torch.xpu.is_available(),torch.xpu.get_device_name(0) if torch.xpu.is_available() else '-')"
& $VenvPy -c "import lightning,pytorch_lightning;print('lightning',lightning.__version__,'| pl',pytorch_lightning.__version__)"
& $VenvPy -c "import numpy;print('numpy',numpy.__version__)"
Write-Host "重建完成。下一步：1) patch_xpu_training.ps1  2) run_all_xpu_probes.ps1" -ForegroundColor Green
Read-Host '按回车退出'
