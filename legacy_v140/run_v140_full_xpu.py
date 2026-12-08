# -*- coding: utf-8 -*-
"""
run_v140_full_xpu.py
在 Intel Arc 140T (XPU) 上用 venv_xpu 跑旧版 v1.4.0 Opencpop 官方完整示例（《哥哥》类长句）。
复用早期 CPU 验证过的 stub / sys.argv，采样器由 diffusion.py 的 XPU PATCH 强制走标准 p_sample。
配套 PowerShell: run_v140_full_xpu.ps1
"""
import os
import sys
import types
import time
import shutil
import runpy
import traceback
import importlib.machinery
from unittest.mock import MagicMock

V140 = r"D:\diffsinger_v140"
DS_ROOT = r"D:\diffsinger"

os.chdir(V140)
sys.path.insert(0, V140)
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

print("=== 官方完整示例推理开始（XPU）===", flush=True)
t0 = time.time()
try:
    runpy.run_path(os.path.join(V140, "inference", "ds_cascade.py"), run_name="__main__")
    print("FULL_INFER_DONE elapsed=%.1fs" % (time.time() - t0), flush=True)
    src_wav = os.path.join(V140, "infer_out", "example_out.wav")
    dst_wav = r"D:\diffsinger\setup\v140_full_xpu.wav"
    if os.path.exists(src_wav):
        shutil.copyfile(src_wav, dst_wav)
        print("COPIED_TO", dst_wav, os.path.getsize(dst_wav), "bytes", flush=True)
    else:
        print("WARN: source wav not found:", src_wav, flush=True)
except Exception:
    traceback.print_exc()
    print("FULL_INFER_FAIL elapsed=%.1fs" % (time.time() - t0), flush=True)
