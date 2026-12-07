# DiffSinger-XPU

在 **Intel Arc 核显（原生 `torch.xpu`，无需 IPEX）** 上打通 [openvpi/DiffSinger](https://github.com/openvpi/DiffSinger) 主分支 v2.5.1 训练链路的补丁与验证脚本集合。

> 上游协议：**Apache License 2.0**，允许二次发布/修改/商用，但必须保留 LICENSE、NOTICE 与修改说明。详见 [NOTICE](NOTICE)。本仓库是第三方适配，**不是** openvpi 官方项目。
>
> 仓库地址：<https://github.com/xotorchox/DiffSinger-XPU>

## 这是什么

- 一个**幂等补丁器** `scripts/patch_xpu_training.py`：
  - 给主分支 `utils/training_utils.py` 注册 XPU 加速器、加 `xpu:0` 设备分支与短路逻辑；
  - 给 `modules/pe/__init__.py` 把 RMVPE 改为惰性导入（XPU 版 torch 无配套 torchaudio）；
  - 生成 `configs/xpu_acoustic.yaml`。
- 一组**验证探针**（py + 配套 ps1 同目录），从底层到真实训练任务逐级验证：
  1. `probe_ds_xpu_model.py` — 真实 `DiffSingerAcoustic`（约 69M 参数）XPU 前向+反向+优化器 step。
  2. `probe_ds_xpu_lightning_trainer.py` — Lightning Trainer 级 XPU `fit`。
  3. `verify_xpu_patch.py` — 验证补丁后 `get_strategy(accelerator="xpu")` 返回 `xpu:0` 策略。
  4. `probe_acoustic_task_xpu_train.py` — **真实 `AcousticTask`**（含损失/优化器）在 XPU 上跑 2 个训练 step，打印 `param_device=xpu:0` 与 loss 下降。
- 一套**最小合成数据全链路**（已端到端跑通，关键指标见下文）：
  - `scripts/make_minimal_dataset.py/.ps1` — 不依赖下载，生成 8 条带稳定基频的合成歌唱 wav + `transcriptions.csv`；
  - `configs/mini_xpu_acoustic.yaml` + `dictionaries/mini.txt` — 绑定该数据的 XPU 训练配置；
  - `scripts/run_mini_xpu_train.ps1` — 一键 `生成数据 → binarize → train(XPU) → checkpoint`。

已在 **Intel Arc 140T（128 EU / 32GB 共享内存）+ Windows + Python 3.11.9 + torch 2.15.0+xpu + Lightning 2.3.3** 验证通过。

探针末步输出：

```
[probe step 1] loss=2.2135 param_device=xpu:0 xpu_mem=1125.9MB
[probe step 2] loss=1.8152 param_device=xpu:0 xpu_mem=1125.5MB
ACOUSTIC_TASK_XPU_FIT_OK
```

mini 全链路（真实入口 `scripts/binarize.py` + `scripts/train.py`，20 步）：

```
[XPU PATCH] get_strategy -> SingleDeviceStrategy(device=xpu:0)
pl_trainer_accelerator: xpu
mel_loss ~1.06 -> 1.040, aux_mel_loss 0.17455 -> 0.11178, val_loss 1.42404 -> 1.28861
checkpoints/mini_xpu/model_ckpt_steps_10.ckpt / model_ckpt_steps_20.ckpt 落盘
EXIT=0
```

## 适用范围与重要限制

- 本包验证的是**训练链路/流程打通**（合成数据、20 步、checkpoint 落盘），**不是**完整歌手模型训练。mini 合成数据学不到真实歌声，也无法被 ASR 识别成歌词。
- 完整训练还需要：Opencpop 数据集（约 5GB，需申请）或自备演唱录音+音素时长标注、主分支配套音素词典、RMVPE（`checkpoints/rmvpe/model.pt`，可选，parselmouth 已够用）、主分支新版 NSF-HiFiGAN（`checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt`，与旧 v1.4.0 声码器不通用）。
- Arc 核显为共享内存、算力有限，适合小样本/流程验证；大规模训练出成品建议用云 GPU。
- 仅在上述软件版本组合验证；其他 Arc 型号/驱动/版本可能需要调整。

## 快速开始（Windows + PowerShell 7 / 5.1）

### 0. 前置

- 已 clone 主分支到 `D:\diffsinger`（HEAD `17d8140`，v2.5.1）。
- 已装 Python 3.11（示例路径 `D:\Python311\python.exe`）。
- Intel 显卡驱动为较新版本（支持 Level Zero / oneAPI，`torch.xpu.is_available()` 为 True）。

### 1. 重建 XPU 虚拟环境

```powershell
pwsh -File scripts\rebuild_venv_xpu.ps1
```

脚本会创建 `D:\diffsinger\venv_xpu`，安装 `torch==2.15.0+xpu`（download.pytorch.org/whl/xpu）、`numpy==1.26.4`、`lightning==2.3.3`、`pytorch-lightning==2.3.3` 及主分支训练依赖（自动排除被固定的 torch/lightning/numpy）。

> 若你已手动建好 `venv_xpu`，可跳过本步，但务必保证 **lightning 是 2.3.3**（2.6.x 会因移除 `_register_external_accelerators_and_strategies` 而报错）。

### 2. 应用补丁

把本包 `scripts\` 下的文件复制到 `D:\diffsinger\setup\`（py 与 ps1 同目录），`configs\`、`dictionaries\` 下的文件复制到 `D:\diffsinger\configs\`、`D:\diffsinger\dictionaries\`，然后：

```powershell
pwsh -File D:\diffsinger\setup\patch_xpu_training.ps1
```

- 首次运行自动备份原始 `utils/training_utils.py`、`modules/pe/__init__.py` 到 `D:\diffsinger\setup\xpu_patch_backup\`。
- 幂等，可重复运行；支持 `$env:DS_ROOT` 或 `python patch_xpu_training.py --root <路径>` 指定非默认安装目录。
- 生成 `D:\diffsinger\configs\xpu_acoustic.yaml`。

### 3. 一键跑全部探针

```powershell
pwsh -File D:\diffsinger\setup\run_all_xpu_probes.ps1
```

或单独运行某个探针：

```powershell
& D:\diffsinger\venv_xpu\Scripts\python.exe D:\diffsinger\setup\probe_acoustic_task_xpu_train.py
```

### 4. 跑通 mini 合成数据全链路（已验证）

```powershell
pwsh -File D:\diffsinger\setup\run_mini_xpu_train.ps1
```

该脚本依次执行：生成 `data/mini/raw`（8 条 wav + `transcriptions.csv`）→ `scripts/binarize.py` 产出 `data/mini/binary` → `scripts/train.py --config configs/mini_xpu_acoustic.yaml --exp_name mini_xpu --reset`。产物在 `D:\diffsinger\checkpoints\mini_xpu\`。

也可手动分步：

```powershell
cd D:\diffsinger
& .\venv_xpu\Scripts\python.exe setup\make_minimal_dataset.py
& .\venv_xpu\Scripts\python.exe scripts\binarize.py --config configs/mini_xpu_acoustic.yaml
& .\venv_xpu\Scripts\python.exe scripts\train.py --config configs/mini_xpu_acoustic.yaml --exp_name mini_xpu --reset
```

### 5. 接入真实歌手训练

准备好数据集（`wavs/*.wav` + `transcriptions.csv`，必含 `name,ph_seq,ph_dur`，音素须能被词典编码、`ph_dur` 与音素数等长、wav 存在、f0 不能全清音）、词典、RMVPE/声码器后，复制并改写 `configs/mini_xpu_acoustic.yaml`：

- `datasets[].raw_data_dir` / `binary_data_dir` 指向真实数据；
- `dictionaries.zh` 指向主分支完整词典（如 `dictionaries/opencpop-extension.txt`）；
- 按 Arc 共享内存调整 `max_batch_frames / max_batch_size / max_updates / val_check_interval`；
- 需要声码器验证时设 `val_with_vocoder: true` 并放好新版 NSF-HiFiGAN；
- 优化器默认 AdamW（Muon 在 XPU 上有 `_foreach_lerp_` OOM 风险）。

```powershell
& D:\diffsinger\venv_xpu\Scripts\python.exe scripts\train.py --config configs\<你的配置>.yaml --exp_name <实验名> --reset
```

> 真实训练前务必先跑 `scripts/binarize.py`；`test_prefixes` 指定 valid 集，其余为 train，两者都必须非空。

## 关键踩坑记录（排障用）

1. **Lightning 版本必须 2.3.3**：主分支 v2.5.1 按 2.3.x 编写；2.6.6 移除了 `accelerator_connector._register_external_accelerators_and_strategies`，补丁器/`get_strategy` 会直接 `AttributeError`。
2. **不能用 `accelerator="cpu"` + `SingleDeviceStrategy(device=xpu)`**：CPUAccelerator.setup_device 会强制校验拒绝。必须注册自定义 XPUAccelerator。
3. **`torch.xpu.set_device("xpu")` 报错**：必须传 `xpu:0` 或整数索引（`device.index if not None else 0`）。
4. **Trainer 必须显式传 `strategy=get_strategy(...)`**：直接 `pl.Trainer(accelerator="xpu")` 会被 Lightning 自带 connector 回退成 cpu，导致 `root_device=cpu` 被 XPUAccelerator 拒绝。
5. **Muon_AdamW 在 XPU 上报 `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`**（`torch._foreach_lerp_`）：流程验证改用标准 `torch.optim.AdamW`，且 `optimizer_args` 要写成扁平参数（`build_optimizer` 会把整个 dict `**` 传入，不能带嵌套 `muon_args/adamw_args`）。
6. **`AcousticTask` 默认加载声码器**：`val_with_vocoder: true` 会在 `__init__` 加载主分支新版 NSF-HiFiGAN；合成探针/mini 配置设 `false` 跳过。
7. **`trainer.fit` 会触发 `setup()` 构造数据集与 `val_dataloader`**：合成探针用 monkeypatch 置空 `task.setup`、`task.val_dataloader=lambda: []`，并给 Trainer 一个真实 logger（`logger=False` 会让 `training_step` 里 `self.logger.log_metrics` 报 NoneType）。
8. **XPU 版 torch 2.15 没有配套 torchaudio wheel**（XPU 索引最高 2.11.1），而 `modules/pe/__init__.py` 顶层 `from .rmvpe import RMVPE` 会强制 import torchaudio。补丁器把它改成 try/except 惰性导入；用 `pe: parselmouth`（或 harvest）即可绕过，仅在 `pe: rmvpe` 且缺 torchaudio 时抛清晰错误。
9. **`ds_workers=0` 时 DataLoader 不允许设置 `prefetch_factor` / `persistent_workers`**：mini 配置用 `ds_workers: 2` + `dataloader_prefetch_factor: 2`；若坚持 0 worker，需删掉这两个预取键。
10. **`base_config` 必须写完整相对路径** `configs/acoustic.yaml`（不能只写 `acoustic.yaml`），否则按配置文件所在目录解析会 FileNotFoundError。
11. **`check_coverage` 要求词典全部音素（含保留音素 AP/SP）都在数据中出现**：小样本用精简词典 `dictionaries/mini.txt`（仅 a/i/u/e），或在 `ph_seq` 首尾补 `SP`、末尾补 `AP` 并同步 `ph_dur`；否则 binarize 阶段报缺音素。
12. **Windows 多 worker DataLoader 与 torch tensor pickle**：上游 `modules/pe/__init__.py` 注释提到 worker 进程走共享内存，mini 配置已用 `ds_workers: 2` 验证；若遇 worker 异常可降到 0 并移除预取键。

## 目录结构

```
DiffSinger-XPU/
├── LICENSE                         # 上游 Apache-2.0 全文（必须保留）
├── NOTICE                          # 上游署名、修改文件清单、额外使用限制
├── README.md
├── configs/
│   ├── xpu_acoustic.yaml           # 补丁器生成的配置模板（合成探针用）
│   └── mini_xpu_acoustic.yaml      # 绑定 data/mini 的全链路训练配置（已验证）
├── dictionaries/
│   └── mini.txt                    # 精简词典（a/i/u/e，供 mini 数据通过覆盖检查）
└── scripts/
    ├── patch_xpu_training.py       # 幂等补丁器（核心：training_utils + pe 惰性导入）
    ├── patch_xpu_training.ps1       # 配套 PowerShell（支持 DS_ROOT）
    ├── rebuild_venv_xpu.ps1         # 一键重建 venv_xpu（torch+xpu / lightning2.3.3）
    ├── run_all_xpu_probes.ps1       # 顺序跑全部探针
    ├── run_mini_xpu_train.ps1       # 一键 mini 全链路（生成数据→binarize→train）
    ├── make_minimal_dataset.py     # 合成最小数据集生成器
    ├── make_minimal_dataset.ps1     # 配套 PowerShell
    ├── verify_xpu_patch.py
    ├── probe_ds_xpu_model.py
    ├── probe_ds_xpu_lightning_trainer.py
    └── probe_acoustic_task_xpu_train.py
```

## 发布到 GitHub 的合规清单

- [x] 保留上游 `LICENSE`（Apache-2.0 全文）。
- [x] 新增 `NOTICE` 注明上游出处、修改文件与 Apache-2.0 第 4 条修改说明。
- [x] README 注明“第三方适配、非官方”，并保留上游声音伦理使用限制。
- [x] 署名与仓库地址已填写：<https://github.com/xotorchox/DiffSinger-XPU>。
- [x] 已用 `.gitignore` 排除 `venv_xpu`、模型权重、数据集与训练产物；用 `rebuild_venv_xpu.ps1` 复现环境。

## 许可

本适配脚本与文档以 **Apache License 2.0** 发布（与上游一致）；上游 DiffSinger 版权归 openvpi contributors 所有。
