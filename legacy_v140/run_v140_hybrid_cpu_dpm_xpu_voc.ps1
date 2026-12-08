# run_v140_hybrid_cpu_dpm_xpu_voc.ps1
# 推荐的旧版 v1.4.0 Opencpop 在 Intel Arc XPU 上出歌方案（已人耳验收正常）：
#   声学模型在 CPU 走原生 DPM-Solver 100 步（与 12-06 确认正常的 CPU 基线同采样路径），
#   NSF-HiFiGAN 声码器单独搬到 XPU 合成（隔离实验证明 XPU/CPU 声码器数值等价 corr≈0.999965）。
# 为什么不全 XPU：旧 DPM-Solver 在 XPU 第一个标量同步点报 level_zero error39
#   (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)；XPU 被迫改走标准 DDPM 1000 步，而该旧模型原生
#   配套 DPM/PNDM 快速采样，强制 DDPM 的输出人耳判为噪音（stride=1 完整步仍噪）。
# 用法：
#   pwsh -File run_v140_hybrid_cpu_dpm_xpu_voc.ps1          # 最小“你好”（约 7s）
#   pwsh -File run_v140_hybrid_cpu_dpm_xpu_voc.ps1 -Full    # 官方完整《哥哥》（约 60s）
param([switch]$Full)
$ErrorActionPreference = 'Stop'

$env:HTTP_PROXY = ''
$env:HTTPS_PROXY = ''
$env:http_proxy = ''
$env:https_proxy = ''
$env:NO_PROXY = '*'

$py = 'D:\diffsinger\venv_xpu\Scripts\python.exe'
$script = 'D:\diffsinger\setup\run_v140_hybrid_cpu_dpm_xpu_voc.py'

if ($Full) {
    & $py $script --full
} else {
    & $py $script
}
Write-Host "EXIT=$LASTEXITCODE"
Read-Host '按回车退出'
