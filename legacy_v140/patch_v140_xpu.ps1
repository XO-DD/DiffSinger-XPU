# patch_v140_xpu.ps1
# 给旧版 v1.4.0 Opencpop 推理（D:\diffsinger_v140）打 Intel Arc XPU 兼容补丁。
# 幂等、可回滚；首次运行自动备份到 D:\diffsinger\setup\xpu_patch_backup\。
$ErrorActionPreference = 'Stop'

$env:HTTP_PROXY = ''
$env:HTTPS_PROXY = ''
$env:http_proxy = ''
$env:https_proxy = ''
$env:NO_PROXY = '*'

$py = 'D:\diffsinger\venv_xpu\Scripts\python.exe'
$script = 'D:\diffsinger\setup\patch_v140_xpu.py'

& $py $script
Write-Host "EXIT=$LASTEXITCODE"
Read-Host '按回车退出'
