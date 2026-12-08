# run_v140_full_xpu.ps1
# 在 Intel Arc 140T (XPU) 上用 venv_xpu 跑旧版 v1.4.0 Opencpop 官方完整示例（长句歌声）。
# 全 XPU 实验路径：diffusion.py 的 XPU PATCH 强制走标准 p_sample（默认 stride=1 完整 DDPM）；
# 人耳试听为噪音（旧模型原生 DPM 与强制 DDPM 不匹配），仅用于排障/复现 error39。
# 正式出歌请改用 run_v140_hybrid_cpu_dpm_xpu_voc.ps1（CPU-DPM 声学 + XPU 声码器，已验收）。
$ErrorActionPreference = 'Stop'

$env:HTTP_PROXY = ''
$env:HTTPS_PROXY = ''
$env:http_proxy = ''
$env:https_proxy = ''
$env:NO_PROXY = '*'

$py = 'D:\diffsinger\venv_xpu\Scripts\python.exe'
$script = 'D:\diffsinger\setup\run_v140_full_xpu.py'

& $py $script
Write-Host "EXIT=$LASTEXITCODE"
Read-Host '按回车退出'
