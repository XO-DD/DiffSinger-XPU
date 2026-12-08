# run_v140_infer_xpu.ps1
# 在 Intel Arc 140T (XPU) 上用 venv_xpu 跑旧版 v1.4.0 Opencpop 歌手最小推理（你好）。
# 依赖：D:\diffsinger_v140（v1.4.0 worktree）、D:\diffsinger\venv_xpu、checkpoints\1215_opencpop_ds1000_fix_label_nomidi
$ErrorActionPreference = 'Stop'

$env:HTTP_PROXY = ''
$env:HTTPS_PROXY = ''
$env:http_proxy = ''
$env:https_proxy = ''
$env:NO_PROXY = '*'

$py = 'D:\diffsinger\venv_xpu\Scripts\python.exe'
$script = 'D:\diffsinger\setup\run_v140_infer_xpu.py'

& $py $script
Write-Host "EXIT=$LASTEXITCODE"
Read-Host '按回车退出'
