# -*- coding: utf-8 -*-
"""
run_v140_infer_xpu.py
在 Intel Arc 140T (XPU) 上用 venv_xpu 跑旧版 v1.4.0 Opencpop 歌手模型最小推理。
复用早期 CPU 验证过的 stub / 输入构造，仅切换解释器与 XPU 设备补丁。
配套 PowerShell: run_v140_infer_xpu.ps1
"""
import os
import sys
import types
import time
import traceback
import importlib.machinery
from unittest.mock import MagicMock

V140 = r"D:\diffsinger_v140"
DS_ROOT = r"D:\diffsinger"

os.chdir(V140)
sys.path.insert(0, V140)
# 避免主分支 D:\diffsinger 根的 modules 常规包抢占 v140 命名空间包
sys.path = [
    p for p in sys.path
    if os.path.normcase(os.path.abspath(p or V140)) != os.path.normcase(DS_ROOT)
]

import torch
print("torch", torch.__version__, "| xpu_available =", torch.xpu.is_available(), flush=True)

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

from utils.hparams import set_hparams, hparams
set_hparams(print_hparams=False)

# === XPU PATCH: 旧 DPM-Solver 在 XPU 上于 .item() 同步处报 error 39，
# diffusion.py 已用运行时判断在 XPU 下强制标准 p_sample；这里显式 stride=1 走完整 DDPM 步。
# 注意：stride>1 直接跳步但 p_sample 仍按单步 beta 调度，会发散成高频噪声，勿用于正式输出。
hparams['pndm_speedup'] = 1
hparams['xpu_sample_stride'] = 1
print("XPU override: pndm_speedup=1, xpu_sample_stride=1 (full DDPM steps)", flush=True)

from inference.ds_cascade import DiffSingerCascadeInfer

# ---- 最小合法 phoneme 输入：SP n i h ao SP（你好）----
ph_seq = "SP n i h ao SP"
phs = ph_seq.split()
n_ph = len(phs)
ph_dur = [0.12, 0.22, 0.22, 0.22, 0.34, 0.12]
note_seq = ["rest", "A3", "A3", "A3", "A3", "rest"]
note_dur = [f"{d:.4f}" for d in ph_dur]
is_slur = ["0"] * n_ph

total = sum(ph_dur)
f0_ts = 0.005
n_f0 = int(total / f0_ts) + 1
t = np.arange(n_f0) * f0_ts
f0 = 220.0 + 6.0 * np.sin(2 * np.pi * 2.0 * t)
f0_seq = " ".join(f"{x:.2f}" for x in f0)

inp = {
    "text": "SP 你 好 SP",
    "ph_seq": ph_seq,
    "note_seq": " ".join(note_seq),
    "note_dur_seq": " ".join(note_dur),
    "is_slur_seq": " ".join(is_slur),
    "ph_dur": " ".join(f"{d:.4f}" for d in ph_dur),
    "f0_timestep": f"{f0_ts}",
    "f0_seq": f0_seq,
    "input_type": "phoneme",
}

out_wav = r"D:\diffsinger\setup\v140_minimal_xpu.wav"
print("=== 开始最小推理（XPU）===", flush=True)
print("ph_count =", n_ph, "| total_dur = %.2fs" % total, "| f0_points =", n_f0, flush=True)
t0 = time.time()
try:
    out = DiffSingerCascadeInfer.example_run(inp, target=out_wav)
    print("INFER_DONE elapsed=%.1fs" % (time.time() - t0), flush=True)
    if os.path.exists(out_wav):
        print("WAV_SIZE = %.1f KB" % (os.path.getsize(out_wav) / 1024), flush=True)
    print("INFER_TEST_DONE", flush=True)
except Exception:
    traceback.print_exc()
    print("INFER_TEST_FAIL", flush=True)
