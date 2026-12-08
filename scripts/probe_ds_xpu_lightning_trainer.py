# -*- coding: utf-8 -*-
"""
DiffSinger 主分支 v2.5.1 —— Lightning Trainer 级 XPU 集成探针 (v2: 注册自定义 XPUAccelerator)
方案：
  1) 向 Lightning AcceleratorRegistry 注册 "xpu"（setup_device 不做 cpu 校验）；
  2) Trainer(accelerator="xpu", devices=1, precision="32-true",
            strategy=SingleDeviceStrategy(device=torch.device("xpu")))；
  3) 真实 DiffSingerAcoustic 挂进 LightningModule，trainer.fit 跑合成 batch。
不依赖数据集/词典/声码器。YING: D:\\diffsinger\\venv_xpu\\Scripts\\python.exe
"""
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(r"D:\diffsinger")
if not Path(ROOT, "scripts", "train.py").exists():
    print("FATAL: 未找到 D:\\diffsinger 主分支"); sys.exit(2)
os.chdir(str(ROOT)); sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import lightning.pytorch as pl  # noqa: E402
from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry  # noqa: E402
from lightning.pytorch.strategies import SingleDeviceStrategy  # noqa: E402
from lightning.fabric.utilities.types import _DEVICE  # noqa: E402

print("torch", torch.__version__, "xpu=", torch.xpu.is_available())
if not torch.xpu.is_available():
    print("XPU_UNAVAILABLE"); sys.exit(3)
XPU = torch.device("xpu")
print("device:", torch.xpu.get_device_name(0))


# ---------- 1) 注册自定义 XPU Accelerator ----------
class XPUAccelerator(Accelerator):
    @staticmethod
    def setup_device(device: torch.device) -> None:
        # 不做 cpu 强制校验；确保 xpu 上下文初始化
        if device.type != "xpu":
            raise RuntimeError(f"XPUAccelerator expects xpu device, got {device}")
        idx = device.index if device.index is not None else 0
        torch.xpu.set_device(idx)

    def get_device_stats(self, device: _DEVICE):
        try:
            return {"xpu_memory_allocated": torch.xpu.memory_allocated(device)}
        except Exception:
            return {}

    def teardown(self) -> None:
        pass

    @staticmethod
    def parse_devices(devices):
        if devices is None or devices == "auto":
            return 1
        if isinstance(devices, int):
            return devices
        if isinstance(devices, (list, tuple)):
            return len(devices)
        return 1

    @staticmethod
    def get_parallel_devices(devices):
        n = devices if isinstance(devices, int) else 1
        return [torch.device("xpu", i) for i in range(n)]

    @staticmethod
    def auto_device_count():
        try:
            return torch.xpu.device_count()
        except Exception:
            return 1

    @staticmethod
    def is_available():
        try:
            return torch.xpu.is_available()
        except Exception:
            return False

    @staticmethod
    def name():
        return "xpu"

    @classmethod
    def register_accelerators(cls, registry):
        registry.register(cls.name(), cls, description="Intel XPU (Arc) accelerator", override=True)


XPUAccelerator.register_accelerators(AcceleratorRegistry)
print("registered accelerators:", list(AcceleratorRegistry.keys()))

# ---------- 2) 加载主分支配置 + 真实模型 ----------
from utils.hparams import set_hparams, hparams  # noqa: E402
set_hparams(config="configs/acoustic.yaml", exp_name="", hparams_str="",
            print_hparams=False, global_hparams=True)
print("hparams:", hparams.get("task_cls"), hparams.get("diffusion_type"))

from modules.toplevel import DiffSingerAcoustic  # noqa: E402
VOCAB = 64
M = int(hparams["audio_num_mel_bins"])
model = DiffSingerAcoustic(vocab_size=VOCAB, out_dims=M)
print(f"model {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")


class DsXpuModule(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self._step = 0

    def training_step(self, batch, batch_idx):
        tokens, mel2ph, f0, mel = batch
        tokens = tokens.to(self.device); mel2ph = mel2ph.to(self.device)
        f0 = f0.to(self.device); mel = mel.to(self.device)
        out = self.model(tokens, mel2ph=mel2ph, f0=f0, gt_mel=mel, infer=False)

        def mean(t):
            if torch.is_tensor(t):
                return t.float().mean()
            if isinstance(t, (tuple, list)):
                ts = [mean(v) for v in t if torch.is_tensor(v)]
                return sum(ts) if ts else None
            return None

        loss = mean(out.diff_out)
        if loss is None:
            loss = mean(out.aux_out)
        if loss is None:
            loss = sum(v.float().mean() for v in vars(out).values() if torch.is_tensor(v))
        self._step += 1
        print(f"  [trainer step {self._step}] device={self.device} loss={loss.item():.4f}")
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=1e-4)


def make_batch():
    B, T_ph, T_s = 2, 24, 120
    tokens = torch.randint(0, VOCAB, (B, T_ph))
    mel2ph = torch.zeros(B, T_s, dtype=torch.long)
    for b in range(B):
        for t in range(T_s):
            mel2ph[b, t] = min(T_ph - 1, int(t * T_ph / T_s)) + 1
    f0 = torch.rand(B, T_s) * 200 + 100
    mel = torch.randn(B, T_s, M) * 0.1
    return tokens, mel2ph, f0, mel


class SynthDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 6
    def __getitem__(self, i):
        return make_batch()


def collate(batch):
    return batch[0]


try:
    module = DsXpuModule(model)
    strategy = SingleDeviceStrategy(device=XPU)
    trainer = pl.Trainer(
        accelerator="xpu",
        devices=1,
        strategy=strategy,
        precision="32-true",
        max_steps=3,
        enable_progress_bar=False,
        logger=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
    )
    print("trainer accelerator =", type(trainer.accelerator).__name__,
          "| root_device =", trainer.strategy.root_device)
    dl = torch.utils.data.DataLoader(SynthDataset(), batch_size=1, collate_fn=collate)
    t0 = time.time()
    trainer.fit(module, train_dataloaders=dl)
    torch.xpu.synchronize()
    print(f"FIT_OK in {time.time()-t0:.2f}s; model device = {next(module.model.parameters()).device}")
    print("DS_LIGHTNING_XPU_FIT_OK")
except Exception:
    print("DS_LIGHTNING_XPU_FIT_FAIL")
    traceback.print_exc()
    sys.exit(6)

print("DONE")
#（注：内容由AI生成）
