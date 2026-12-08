# -*- coding: utf-8 -*-
"""
isolate_v140_xpu_vocoder.py
交叉隔离 v140 XPU "仅 XPU 噪、CPU 基线正常" 的根因。

思路：
  1) 复用 run_v140_full_xpu.py 的全部初始化（chdir / sys.path / numpy 兼容 /
     stub / src.diffsinger_task 注入 / sys.argv --exp_name），但不 runpy；
  2) 用 XPU 声学模型跑官方完整 inp，return_mel=True 拿到 mel_out + f0_denorm（CPU 张量）并落盘；
  3) 同一份 mel/f0 分别喂给：
       A. infer.vocoder（XPU 声码器，模型已在 xpu:0）  -> isolate_xpu_voc.wav
       B. 新建 NsfHifiGAN(device='cpu')（CPU 声码器）   -> isolate_cpu_voc.wav
  4) 打印 mel/f0 统计与两个 wav 的 rms/peak。

判定：
  - CPU 声码器版正常、XPU 声码器版噪  => XPU NSF-HiFiGAN 算子/数值问题（声码器强制 CPU 修复）；
  - 两个都噪                            => XPU 声学 mel/f0 输出问题（DDPM 采样 / f0_denorm）；
  - 两个都正常                          => 原 runpy 保存/播放缓存等流程问题。

自动化诊断脚本，末尾不加 input（避免被工具调用挂起）。
配套 .ps1 仅在人工双击时加 Read-Host。
"""
import os
import sys
import types
import time
import importlib.machinery
from unittest.mock import MagicMock

V140 = r"D:\diffsinger_v140"
DS_ROOT = r"D:\diffsinger"
OUT = r"D:\diffsinger\setup"

os.chdir(V140)
sys.path.insert(0, V140)
sys.path = [
    p for p in sys.path
    if os.path.normcase(os.path.abspath(p or V140)) != os.path.normcase(DS_ROOT)
]

import torch
import numpy as np

for _n, _v in [("float", float), ("int", int), ("bool", bool),
               ("object", object), ("str", str)]:
    if not hasattr(np, _n):
        setattr(np, _n, _v)


def safe_stub(name):
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    mod.__path__ = []
    sys.modules[name] = mod
    return mod


for name in ["webrtcvad", "torchcrf", "torchcrepe", "onnxruntime", "resemblyzer",
             "tensorflow", "tensorflow.contrib", "apex", "apex.amp", "gradio"]:
    safe_stub(name)

for name in ["webrtcvad", "torchcrf", "torchcrepe", "onnxruntime",
             "resemblyzer", "tensorflow", "apex", "gradio"]:
    def _getattr(attr, _n=name):
        return MagicMock(name=f"{_n}.{attr}")
    sys.modules[name].__getattr__ = _getattr

from src.diff.net import DiffNet
from src.diff.candidate_decoder import FFT

task_stub = types.ModuleType("src.diffsinger_task")
task_stub.__spec__ = importlib.machinery.ModuleSpec("src.diffsinger_task", loader=None)
task_stub.DIFF_DECODERS = {
    "wavenet": lambda hp: DiffNet(hp["audio_num_mel_bins"]),
    "fft": lambda hp: FFT(
        hp["hidden_size"], hp["dec_layers"], hp["dec_ffn_kernel_size"], hp["num_heads"]),
}
sys.modules["src.diffsinger_task"] = task_stub

sys.argv = ["ds_cascade.py", "--exp_name", "1215_opencpop_ds1000_fix_label_nomidi"]

from utils.hparams import hparams, set_hparams
set_hparams(print_hparams=False)

import runpy
from basics.base_svs_infer import BaseSVSInfer
from src.vocoders.nsf_hifigan import NsfHifiGAN
from utils.audio import save_wav

SR = hparams["audio_sample_rate"]


def stat(t, name):
    t = t.detach()
    tf = t.float()
    print(
        f"[STAT] {name}: shape={tuple(t.shape)} dtype={t.dtype} dev={t.device} "
        f"min={float(tf.min()):.4f} max={float(tf.max()):.4f} mean={float(tf.mean()):.4f} "
        f"std={float(tf.std()):.4f} nan={int(torch.isnan(t).sum())} inf={int(torch.isinf(t).sum())}",
        flush=True,
    )


def wav_stat(wav_np, name):
    rms = float(np.sqrt((wav_np.astype(np.float64) ** 2).mean()))
    peak = float(np.abs(wav_np).max())
    print(f"[WAV] {name}: samples={len(wav_np)} dur={len(wav_np)/SR:.3f}s rms={rms:.4f} peak={peak:.4f}", flush=True)


# 拦截官方 example_run，runpy 执行 ds_cascade 以拿到 __main__ 块内的官方 inp（不跑真实推理）
_captured = {}


def _capture_example_run(cls, inp, target=None):
    _captured["inp"] = inp
    print("[CAPTURE] official inp captured, keys=", list(inp.keys()), flush=True)
    return None


BaseSVSInfer.example_run = classmethod(_capture_example_run)

print("=== runpy ds_cascade to capture official inp (example_run intercepted) ===", flush=True)
_ns = runpy.run_path(os.path.join(V140, "inference", "ds_cascade.py"), run_name="__main__")
inp = _captured.get("inp") or _ns.get("inp")
assert inp is not None, "failed to capture official inp from ds_cascade"
DiffSingerCascadeInfer = _ns["DiffSingerCascadeInfer"]

print("=== build XPU infer (acoustic + xpu vocoder) ===", flush=True)
t0 = time.time()
infer = DiffSingerCascadeInfer(hparams)
print(f"infer built in {time.time()-t0:.1f}s, infer.device={infer.device}", flush=True)

print("=== XPU acoustic forward (return_mel=True) ===", flush=True)
t0 = time.time()
mel_cpu, f0_cpu = infer.infer_once(inp, return_mel=True)
print(f"acoustic forward done in {time.time()-t0:.1f}s", flush=True)

stat(mel_cpu, "mel_out")
stat(f0_cpu, "f0_denorm")
f0f = f0_cpu.float()
_pos = f0f[f0f > 0]
print(
    f"[STAT] f0 nonzero ratio={float((f0f > 0).float().mean()):.4f} "
    f"f0>0 min={float(_pos.min()):.3f} max={float(_pos.max()):.3f}" if _pos.numel() > 0
    else "[STAT] f0 ALL <= 0 (!!)",
    flush=True,
)

torch.save({"mel": mel_cpu.cpu(), "f0": f0_cpu.cpu()}, os.path.join(OUT, "isolate_mel_f0.pt"))
print("saved isolate_mel_f0.pt", flush=True)

# ---- A. XPU 声码器（复现原 XPU 链路）----
print("=== A. XPU vocoder synth ===", flush=True)
mel_x = mel_cpu.to(infer.device)
f0_x = f0_cpu.to(infer.device)
t0 = time.time()
with torch.no_grad():
    wav_x = infer.vocoder.spec2wav_torch(mel_x, f0=f0_x)
wav_x_np = wav_x.detach().cpu().numpy().astype("float32")
print(f"xpu voc synth in {time.time()-t0:.1f}s", flush=True)
wav_stat(wav_x_np, "isolate_xpu_voc.wav")
save_wav(wav_x_np, os.path.join(OUT, "isolate_xpu_voc.wav"), SR)

# ---- B. CPU 声码器（隔离设备变量，同一份 mel/f0）----
print("=== B. CPU vocoder synth (isolation) ===", flush=True)
voc_cpu = NsfHifiGAN(device="cpu")
t0 = time.time()
with torch.no_grad():
    wav_c = voc_cpu.spec2wav_torch(mel_cpu, f0=f0_cpu)
wav_c_np = wav_c.detach().cpu().numpy().astype("float32")
print(f"cpu voc synth in {time.time()-t0:.1f}s", flush=True)
wav_stat(wav_c_np, "isolate_cpu_voc.wav")
save_wav(wav_c_np, os.path.join(OUT, "isolate_cpu_voc.wav"), SR)

print("ISOLATE_DONE", flush=True)
