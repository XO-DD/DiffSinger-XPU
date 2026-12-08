# -*- coding: utf-8 -*-
"""
DiffSinger 主分支 AcousticTask 真实训练 step 的 XPU 端到端探针（合成数据，不依赖数据集/声码器）
- 加载 configs/xpu_acoustic.yaml（已关 val_with_vocoder、accelerator=xpu、32-true）
- 实例化 AcousticTask（真实 69M 模型 + 损失 + 优化器）
- 用 Lightning Trainer(xpu 策略) + 合成 DataLoader 跑 2 个 training step
在 YING: D:\\diffsinger\\venv_xpu\\Scripts\\python.exe
"""
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(r"D:\diffsinger")
os.chdir(str(ROOT)); sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import lightning.pytorch as pl  # noqa: E402

from utils.hparams import set_hparams, hparams  # noqa: E402
set_hparams(config="configs/xpu_acoustic.yaml", exp_name="", hparams_str="",
            print_hparams=False, global_hparams=True)

print("accelerator =", hparams.get("pl_trainer_accelerator"),
      "| precision =", hparams.get("pl_trainer_precision"),
      "| vocoder =", hparams.get("val_with_vocoder"))

from training.acoustic_task import AcousticTask  # noqa: E402

# 1) 实例化真实任务（不调 setup，避免数据集）
task = AcousticTask()
print("AcousticTask ready; model params =",
      sum(p.numel() for p in task.model.parameters()) / 1e6, "M")

# 绕过真实数据集：BaseTask.setup 会构造 AcousticDataset 读 data/opencpop/binary/*.meta
# 合成探针不依赖数据集，把 setup 置空；trainer.fit 仍使用下面传入的合成 DataLoader。
task.setup = lambda stage=None: print("[probe] skip task.setup() dataset construction")
# fit 仍会请求 val_dataloader；合成探针无验证集，返回空列表跳过。
task.val_dataloader = lambda: []
# 同时跳过 on_train_start 里可能依赖数据集/声码器的逻辑（若有）
for _hook in ("on_train_start", "on_validation_start"):
    if hasattr(task, _hook):
        setattr(task, _hook, lambda *a, **k: None)

# 2) 合成 batch：字段对齐 AcousticDataset.collater / run_model
VOCAB = len(task.phoneme_dictionary) if hasattr(task, "phoneme_dictionary") else 64
M = int(hparams["audio_num_mel_bins"])
B, T_PH, T_S = 2, 24, 120


def make_sample():
    tokens = torch.randint(0, VOCAB, (T_PH,))
    mel2ph = torch.zeros(T_S, dtype=torch.long)
    for t in range(T_S):
        mel2ph[t] = min(T_PH - 1, int(t * T_PH / T_S)) + 1
    f0 = torch.rand(T_S) * 200 + 100
    mel = torch.randn(T_S, M) * 0.1
    sample = {"tokens": tokens, "mel2ph": mel2ph, "f0": f0, "mel": mel, "size": B}
    # 按配置开关补 variance 键（默认全关，这里保险起见不主动加，run_model 只取 required_variances）
    return sample


class SynthDs(torch.utils.data.Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return make_sample()


def collate(samples):
    # 简化 collate：堆叠成 B 维
    out = {}
    for k in ["tokens", "mel2ph", "f0", "mel"]:
        out[k] = torch.stack([s[k] for s in samples], dim=0)
    out["size"] = sum(s["size"] for s in samples)
    return out


# 3) Trainer：必须显式传入补丁后的 get_strategy()（与 base_task.py 真实路径一致），
#    否则 Lightning 自带 connector 会把未知 xpu 回退成 cpu。
from utils.training_utils import get_strategy  # noqa: E402
xpu_strategy = get_strategy(
    devices=1, num_nodes=1, accelerator="xpu",
    strategy={"name": "auto", "process_group_backend": "gloo"},
    precision="32-true",
)
print("using strategy =", type(xpu_strategy).__name__, "| root =", xpu_strategy.root_device)

try:
    from lightning.pytorch.loggers import TensorBoardLogger

    class _StepPrint(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            try:
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs
                dev = next(pl_module.model.parameters()).device
                print(f"[probe step {trainer.global_step}] loss={float(loss):.4f} "
                      f"param_device={dev} xpu_mem={torch.xpu.memory_allocated()/1e6:.1f}MB", flush=True)
            except Exception as _e:
                print("[probe step print skipped]", repr(_e), flush=True)

    trainer = pl.Trainer(
        accelerator="xpu",
        strategy=xpu_strategy,
        devices=1,
        precision="32-true",
        max_steps=2,
        enable_progress_bar=False,
        logger=TensorBoardLogger(save_dir=str(ROOT / "setup" / "probe_tb"), name="xpu_acoustic"),
        enable_model_summary=False,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        callbacks=[_StepPrint()],
    )
    print("trainer accelerator =", type(trainer.accelerator).__name__,
          "| root_device =", trainer.strategy.root_device)

    dl = torch.utils.data.DataLoader(SynthDs(), batch_size=B, collate_fn=collate, num_workers=0)
    trainer.fit(task, train_dataloaders=dl)
    torch.xpu.synchronize()
    print("ACOUSTIC_TASK_XPU_FIT_OK")
except Exception:
    print("ACOUSTIC_TASK_XPU_FIT_FAIL")
    traceback.print_exc()
    sys.exit(1)

print("DONE")
