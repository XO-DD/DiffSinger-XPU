# -*- coding: utf-8 -*-
"""
DiffSinger 主分支(v2.5.1) 真实模型 XPU 前向/反向探针
- 不依赖数据集、不启动 Lightning Trainer
- 用主分支 configs/acoustic.yaml 加载全局 hparams，构造 DiffSingerAcoustic
- 模型与合成 batch 手动搬到 xpu，跑 forward + backward + optimizer step
在 YING 上用 D:\\diffsinger\\venv_xpu\\Scripts\\python.exe 运行。
"""
import os
import sys
import time
import traceback
from pathlib import Path

# ---- 定位主分支仓库根目录（脚本可放在 setup 或任意目录）----
CANDIDATES = [
    r"D:\diffsinger",
    r"D:\diffsinger_v140",  # 兜底（旧版，结构不同，会在导入处报错并提示）
]
ROOT = None
for c in CANDIDATES:
    if Path(c, "scripts", "train.py").exists() and Path(c, "modules", "toplevel.py").exists():
        ROOT = Path(c)
        break
if ROOT is None:
    print("FATAL: 未找到主分支仓库（需要含 scripts/train.py 与 modules/toplevel.py 的 D:\\diffsinger）")
    sys.exit(2)
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))
print("ROOT =", ROOT)

import torch  # noqa: E402
print("torch", torch.__version__, "xpu_available =", torch.xpu.is_available())
if not torch.xpu.is_available():
    print("XPU_UNAVAILABLE")
    sys.exit(3)
DEV = torch.device("xpu")
print("device =", torch.xpu.get_device_name(0))

# ---- 1) 加载主分支配置（不经过 argparse，直接 set_hparams）----
try:
    from utils.hparams import set_hparams, hparams
    # configs/acoustic.yaml 内部 base_config 会合并 configs/base.yaml
    set_hparams(config="configs/acoustic.yaml", exp_name="", hparams_str="",
                print_hparams=False, global_hparams=True)
    print("hparams loaded. task_cls =", hparams.get("task_cls"),
          "| diffusion_type =", hparams.get("diffusion_type"),
          "| hidden =", hparams.get("hidden_size"))
except Exception:
    print("HPARAMS_LOAD_FAIL")
    traceback.print_exc()
    sys.exit(4)

# ---- 2) 构造真实声学模型（探针不加载词典/数据集，vocab 用 64 合成）----
try:
    from utils.hparams import hparams as H
    vocab_size = 64
    print("probe vocab_size =", vocab_size, "(合成，不加载词典)")

    from modules.toplevel import DiffSingerAcoustic
    model = DiffSingerAcoustic(vocab_size=vocab_size, out_dims=int(H["audio_num_mel_bins"]))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model built: {n_params/1e6:.2f}M params")
except Exception:
    print("MODEL_BUILD_FAIL")
    traceback.print_exc()
    sys.exit(5)

# ---- 3) 搬到 XPU，构造合成 batch，跑前向+反向 ----
try:
    model.to(DEV)
    model.train()

    B = 2
    T_ph = 24          # 音素帧数
    T_s = 120          # 声学/mel 帧数（hop 对齐，约 120 帧）
    M = int(H["audio_num_mel_bins"])
    tokens = torch.randint(0, vocab_size, (B, T_ph), device=DEV)
    mel2ph = torch.zeros(B, T_s, dtype=torch.long, device=DEV)
    # 让 mel2ph 单调映射到音素，避免全 0
    for b in range(B):
        for t in range(T_s):
            mel2ph[b, t] = min(T_ph - 1, int(t * T_ph / T_s)) + 1
    f0 = torch.rand(B, T_s, device=DEV) * 200 + 100
    mel = torch.randn(B, T_s, M, device=DEV) * 0.1

    # 组装 variances（按配置开关，默认全关则为空）
    variances = {}
    if H.get("use_energy_embed"):
        variances["energy"] = torch.rand(B, T_s, device=DEV)
    if H.get("use_breathiness_embed"):
        variances["breathiness"] = torch.rand(B, T_s, device=DEV)
    if H.get("use_voicing_embed"):
        variances["voicing"] = torch.rand(B, T_s, device=DEV)
    if H.get("use_tension_embed"):
        variances["tension"] = torch.rand(B, T_s, device=DEV)

    key_shift = None
    speed = None
    spk_id = None
    lang_id = None

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def _tensor_mean(x):
        if torch.is_tensor(x):
            return x.float().mean()
        if isinstance(x, (tuple, list)):
            ts = [_tensor_mean(v) for v in x if torch.is_tensor(v)]
            return sum(ts) if ts else None
        return None

    def run_once(step):
        opt.zero_grad()
        out = model(
            tokens, mel2ph=mel2ph, f0=f0, **variances,
            key_shift=key_shift, speed=speed,
            spk_embed_id=spk_id, languages=lang_id,
            gt_mel=mel, infer=False,
        )
        # 训练模式(infer=False)：diff_out 通常是张量(或 tuple)，aux_out 也是张量
        loss = None
        if getattr(out, "diff_out", None) is not None:
            loss = _tensor_mean(out.diff_out)
        if loss is None and getattr(out, "aux_out", None) is not None:
            loss = _tensor_mean(out.aux_out)
        if loss is None:
            vals = [_tensor_mean(v) for v in vars(out).values()]
            vals = [v for v in vals if v is not None]
            loss = sum(vals) if vals else None
        if loss is None:
            raise RuntimeError("模型输出中找不到可反传张量: %r" % (out,))
        loss.backward()
        opt.step()
        torch.xpu.synchronize()
        print(f"step{step}: loss={loss.item():.4f}")
        return loss

    # 预热 1 步（触发 kernel 编译/分配）
    t0 = time.time()
    run_once(0)
    torch.xpu.synchronize()
    t1 = time.time()
    print(f"warmup step {t1-t0:.2f}s")
    # 计时 3 步
    t0 = time.time()
    for i in range(1, 4):
        run_once(i)
    torch.xpu.synchronize()
    dt = time.time() - t0
    print(f"3 train steps {dt:.2f}s ({dt/3:.2f}s/step)")
    print("DS_XPU_MODEL_TRAIN_STEP_OK")
except Exception:
    print("DS_XPU_MODEL_TRAIN_STEP_FAIL")
    traceback.print_exc()
    sys.exit(6)

print("DONE")
#（注：内容由AI生成）
