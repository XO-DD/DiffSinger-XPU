# -*- coding: utf-8 -*-
"""
DiffSinger 主分支 v2.5.1 XPU 训练适配补丁（幂等、可回滚）
- 备份 utils/training_utils.py、modules/pe/__init__.py 到 setup/xpu_patch_backup/
- 1) 注册自定义 XPUAccelerator 到 Lightning AcceleratorRegistry
- 2) get_strategy 的 SingleDevice 分支在 accelerator=xpu 时选 xpu:0
- 3) get_strategy 开头 xpu 短路，绕过 Lightning 2.3.3 对未知 xpu 的 auto->cpu 回退
- 4) 生成 configs/xpu_acoustic.yaml（accelerator=xpu / precision=32-true / 关 fused）
- 5) modules/pe/__init__.py 的 RMVPE 改为惰性导入（XPU torch 2.15 无配套 torchaudio）

ROOT 解析优先级：--root PATH  >  环境变量 DS_ROOT  >  默认 D:\\diffsinger
配套 PowerShell：patch_xpu_training.ps1（同目录）
在 YING 上用 D:\\diffsinger\\venv_xpu\\Scripts\\python.exe 运行。
"""
import os
import shutil
import sys
from pathlib import Path


def resolve_root() -> Path:
    if "--root" in sys.argv:
        i = sys.argv.index("--root")
        if i + 1 < len(sys.argv):
            return Path(sys.argv[i + 1])
    env = os.environ.get("DS_ROOT")
    if env:
        return Path(env)
    return Path(r"D:\diffsinger")


ROOT = resolve_root()
TU = ROOT / "utils" / "training_utils.py"
PE_INIT = ROOT / "modules" / "pe" / "__init__.py"
CFG = ROOT / "configs" / "xpu_acoustic.yaml"
BACKUP_DIR = ROOT / "setup" / "xpu_patch_backup"

MARK_BEGIN = "# === XPU PATCH BEGIN ==="
MARK_END = "# === XPU PATCH END ==="

XPU_BLOCK = '''# === XPU PATCH BEGIN ===
# Intel Arc XPU support for Lightning 2.3.x (no native xpu accelerator).
def _register_xpu_accelerator():
    try:
        import torch
        from lightning.pytorch.accelerators import Accelerator, AcceleratorRegistry
        from lightning.fabric.utilities.types import _DEVICE

        class XPUAccelerator(Accelerator):
            @staticmethod
            def setup_device(device):
                if device.type != "xpu":
                    raise RuntimeError(f"XPUAccelerator expects xpu device, got {device}")
                idx = device.index if device.index is not None else 0
                torch.xpu.set_device(idx)

            def get_device_stats(self, device):
                try:
                    return {"xpu_memory_allocated": torch.xpu.memory_allocated(device)}
                except Exception:
                    return {}

            def teardown(self):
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
    except Exception as _e:
        # 注册失败不应阻断 CPU 路径
        print("[XPU PATCH] register skipped:", repr(_e))

_register_xpu_accelerator()
# === XPU PATCH END ===

'''

# 设备选择分支：在 cuda/gpu/mps 判定后、else cpu 前插入 xpu 分支
OLD_BRANCH = '''                    elif data["strategy"] is SingleDeviceStrategy:
                        if isinstance(self._accelerator_flag, (CUDAAccelerator, MPSAccelerator)) or (
                            isinstance(self._accelerator_flag, str) and self._accelerator_flag in ("cuda", "gpu", "mps")
                        ):
                            params = {"device": _determine_root_gpu_device(self._parallel_devices)}
                        else:
                            params = {"device": "cpu"}'''

NEW_BRANCH = '''                    elif data["strategy"] is SingleDeviceStrategy:
                        if isinstance(self._accelerator_flag, (CUDAAccelerator, MPSAccelerator)) or (
                            isinstance(self._accelerator_flag, str) and self._accelerator_flag in ("cuda", "gpu", "mps")
                        ):
                            params = {"device": _determine_root_gpu_device(self._parallel_devices)}
                        elif isinstance(self._accelerator_flag, str) and self._accelerator_flag == "xpu":
                            params = {"device": torch.device("xpu:0")}
                        else:
                            params = {"device": "cpu"}'''

# 短路：get_strategy 开头若 accelerator=xpu，直接返回 xpu:0 的 SingleDeviceStrategy，
# 绕过 Lightning 2.3.3 connector 对未知 accelerator 的 auto->cpu 回退。
SHORT_MARK = "# === XPU SHORT-CIRCUIT BEGIN ==="
SHORT_BLOCK = '''    # === XPU SHORT-CIRCUIT BEGIN ===
    if isinstance(accelerator, str) and accelerator.lower() == "xpu":
        import torch as _torch
        from lightning.pytorch.strategies import SingleDeviceStrategy as _SDS
        _dev = _torch.device("xpu:0")
        print("[XPU PATCH] get_strategy -> SingleDeviceStrategy(device=xpu:0)")
        return _SDS(device=_dev)
    # === XPU SHORT-CIRCUIT END ===
'''
# 插入锚点：get_strategy 内第一个 import 行之后
SHORT_ANCHOR = "    from lightning.pytorch.utilities.rank_zero import rank_zero_warn\n"
SHORT_OLD = SHORT_ANCHOR
SHORT_NEW = SHORT_ANCHOR + SHORT_BLOCK

# ---- modules/pe/__init__.py：RMVPE 惰性导入 ----
PE_IMPORT_OLD = "from .rmvpe import RMVPE\n"
PE_IMPORT_NEW = '''# === XPU PE PATCH BEGIN ===
# RMVPE 依赖 torchaudio；XPU 版 torch 2.15 无配套 torchaudio wheel（XPU 索引最高 2.11.1）。
# parselmouth/harvest 路径不需要 RMVPE，改为惰性导入，缺失时不阻断 binarize/训练。
try:
    from .rmvpe import RMVPE
except Exception as _rmvpe_import_err:
    RMVPE = None
    _RMVPE_IMPORT_ERROR = _rmvpe_import_err
# === XPU PE PATCH END ===
'''
PE_CALL_OLD = "        return RMVPE(pe_ckpt, device=device)\n"
PE_CALL_NEW = '''        if RMVPE is None:
            raise ImportError(
                "RMVPE unavailable (torchaudio missing). Use pe: parselmouth/harvest, "
                "or install a matching torchaudio. Original import error: "
                f"{_RMVPE_IMPORT_ERROR!r}"
            )
        return RMVPE(pe_ckpt, device=device)
'''

XPU_YAML = '''# DiffSinger 主分支 v2.5.1 —— Intel Arc XPU 训练配置（由 patch_xpu_training.py 生成）
# 用法：
#   D:\\diffsinger\\venv_xpu\\Scripts\\python.exe scripts\\train.py --config configs/xpu_acoustic.yaml
# 注意：完整训练还需数据集/词典/RMVPE/声码器；本配置先用于合成数据/小样本流程验证。
# 若已用 make_minimal_dataset.py 生成 data/mini，可改用 configs/mini_xpu_acoustic.yaml 直接训练。
base_config:
  - configs/acoustic.yaml

task_cls: training.acoustic_task.AcousticTask

# ---- XPU / Lightning ----
pl_trainer_accelerator: 'xpu'
pl_trainer_devices: 1
pl_trainer_precision: '32-true'      # Arc 140T 无 bf16 转换，先用 fp32 验证
pl_trainer_num_nodes: 1
pl_trainer_strategy:
  name: auto
  process_group_backend: gloo        # XPU 单卡不用 nccl
  find_unused_parameters: false
nccl_p2p: false

# Arc 核显不支持官方 Triton fused kernels（仅 CUDA），必须关闭
use_fused_kernels: false

# 合成数据/流程验证不加载声码器（本地仅有 v1.4.0 旧声码器，与主分支不兼容）
val_with_vocoder: false

# Arc XPU 上 Muon_AdamW 的 torch._foreach_lerp_ 触发 level_zero OOM/算子兼容问题，
# 流程验证先用标准 AdamW（扁平参数，build_optimizer 会整体 ** 传入，不能带嵌套 muon_args）
optimizer_args:
  optimizer_cls: torch.optim.AdamW
  lr: 0.0006
  weight_decay: 0.0
  betas: [0.9, 0.999]

# 小样本/流程验证用的保守训练参数（正式训练按数据集调整）
max_updates: 20
val_check_interval: 10
num_sanity_val_steps: 0
max_batch_frames: 20000
max_batch_size: 8
# 注意：ds_workers=0 时 DataLoader 不允许设置 prefetch_factor/persistent_workers；
# 要开预取就把 ds_workers 设为 >=1（Windows 建议 2）。
ds_workers: 2
dataloader_prefetch_factor: 2
'''


def patch_training_utils():
    if not TU.exists():
        print("FATAL: 找不到", TU)
        sys.exit(1)

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    src = TU.read_text(encoding="utf-8")
    original = src

    # 1) 备份（仅首次，避免覆盖原始备份）
    bak = BACKUP_DIR / "training_utils.py.orig"
    if not bak.exists():
        shutil.copy2(TU, bak)
        print("[backup]", bak)
    else:
        print("[backup] 已存在，保留首次备份:", bak)

    # 2) 插入 XPU 注册块（幂等）
    if MARK_BEGIN not in src:
        anchor = "def get_strategy("
        idx = src.find(anchor)
        if idx < 0:
            print("FATAL: 未找到 get_strategy 锚点")
            sys.exit(2)
        src = src[:idx] + XPU_BLOCK + src[idx:]
        print("[patch] 已插入 XPUAccelerator 注册块")
    else:
        print("[patch] XPU 注册块已存在，跳过")

    # 3) 设备选择分支（幂等）
    if 'self._accelerator_flag == "xpu"' not in src:
        if OLD_BRANCH not in src:
            print("FATAL: 未匹配到 SingleDevice 设备分支原文，需手工补丁")
            sys.exit(3)
        src = src.replace(OLD_BRANCH, NEW_BRANCH, 1)
        print("[patch] 已加入 xpu:0 设备分支")
    else:
        print("[patch] xpu 设备分支已存在，跳过")

    # 3b) get_strategy 开头 xpu 短路（幂等）
    if SHORT_MARK not in src:
        if SHORT_OLD not in src:
            print("FATAL: 未匹配到 get_strategy import 锚点，无法插入短路")
            sys.exit(4)
        src = src.replace(SHORT_OLD, SHORT_NEW, 1)
        print("[patch] 已插入 get_strategy xpu 短路")
    else:
        print("[patch] xpu 短路已存在，跳过")

    if src != original:
        TU.write_text(src, encoding="utf-8")
        print("[write]", TU)
    else:
        print("[write] 无变化")


def patch_pe_init():
    """modules/pe/__init__.py：RMVPE 惰性导入（兼容已手工打过补丁的文件）。"""
    if not PE_INIT.exists():
        print("[skip] 找不到", PE_INIT, "（可能不是主分支布局）")
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    src = PE_INIT.read_text(encoding="utf-8")

    # 已补丁判定：补丁器生成的标记，或 YING 早期手工版的特征变量
    if "RMVPE = None" in src and "_RMVPE_IMPORT_ERROR" in src:
        print("[patch] pe/__init__.py RMVPE 惰性导入已存在，跳过")
        return

    bak = BACKUP_DIR / "pe___init__.py.orig"
    if not bak.exists():
        shutil.copy2(PE_INIT, bak)
        print("[backup]", bak)
    else:
        print("[backup] 已存在，保留首次备份:", bak)

    if PE_IMPORT_OLD not in src:
        print("FATAL: pe/__init__.py 未匹配到顶层 'from .rmvpe import RMVPE'，需手工补丁")
        sys.exit(5)
    src = src.replace(PE_IMPORT_OLD, PE_IMPORT_NEW, 1)

    if PE_CALL_OLD in src:
        src = src.replace(PE_CALL_OLD, PE_CALL_NEW, 1)
        print("[patch] 已加入 RMVPE is None 运行时检查")
    else:
        print("[patch] 未发现 RMVPE 直接调用行（可能上游已改），仅替换导入")

    PE_INIT.write_text(src, encoding="utf-8")
    print("[write]", PE_INIT)


def write_xpu_yaml():
    CFG.write_text(XPU_YAML, encoding="utf-8")
    print("[write]", CFG)


def patch_infer_base():
    """basics/base_svs_infer.py：推理默认设备 XPU 优先（主分支 v2.5.1 推理侧适配，已用 mini_xpu 端到端出 wav 验证）。"""
    infer_base = ROOT / "basics" / "base_svs_infer.py"
    if not infer_base.exists():
        print("[skip] 找不到", infer_base, "（可能不是主分支布局）")
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    src = infer_base.read_text(encoding="utf-8")

    # 幂等：已打补丁（含标记与 xpu:0）则跳过
    if "XPU PATCH BEGIN" in src and "xpu:0" in src:
        print("[patch] base_svs_infer.py 推理 XPU 补丁已存在，跳过")
        return

    bak = BACKUP_DIR / "base_svs_infer.py.orig"
    if not bak.exists():
        shutil.copy2(infer_base, bak)
        print("[backup]", bak)
    else:
        print("[backup] 已存在，保留首次备份:", bak)

    infer_old = "            device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
    infer_new = '''            # === XPU PATCH BEGIN ===
            _xpu = getattr(torch, 'xpu', None)
            if _xpu is not None and _xpu.is_available():
                device = 'xpu:0'
            elif torch.cuda.is_available():
                device = 'cuda'
            else:
                device = 'cpu'
            # === XPU PATCH END ===
'''
    if infer_old not in src:
        print("FATAL: base_svs_infer.py 未匹配到原始 device 行，需手工补丁")
        sys.exit(6)
    src = src.replace(infer_old, infer_new, 1)
    infer_base.write_text(src, encoding="utf-8")
    print("[write]", infer_base)


def main():
    print("[root]", ROOT)
    patch_training_utils()
    patch_pe_init()
    patch_infer_base()
    write_xpu_yaml()
    print("PATCH_DONE")


if __name__ == "__main__":
    main()
