# run_mini_xpu_infer.ps1
# 主分支 v2.5.1 mini_xpu 模型在 Intel Arc XPU 上的端到端推理（acoustic + PC-NSF-HiFiGAN 声码器 -> wav）。
# 前置：
#   1) 已跑通 run_mini_xpu_train.ps1，存在 checkpoints\mini_xpu\model_ckpt_steps_20.ckpt 与 config.yaml；
#   2) 已部署声码器 checkpoints\pc_nsf_hifigan_44.1k_hop512_128bin_2025.02\model.ckpt；
#   3) 推理输入 data\mini\mini_infer.ds（ph_seq/ph_dur/f0_seq/f0_timestep，见 README「XPU 推理」）。
$ErrorActionPreference = 'Stop'

$env:HTTP_PROXY = ''
$env:HTTPS_PROXY = ''
$env:http_proxy = ''
$env:https_proxy = ''
$env:NO_PROXY = '*'

$root = 'D:\diffsinger'
$py = Join-Path $root 'venv_xpu\Scripts\python.exe'
$ds = Join-Path $root 'data\mini\mini_infer.ds'
$out = Join-Path $root 'data\mini\infer_wav'

New-Item -ItemType Directory -Force -Path $out | Out-Null

# 不加 --mel：加载声码器直接出 wav；加 --mel 则只存 mel.pt（跳过声码器）。
& $py (Join-Path $root 'scripts\infer.py') acoustic $ds --exp mini_xpu --out $out --title mini_xpu_xpu
Write-Host "EXIT=$LASTEXITCODE"
Read-Host '按回车退出'
