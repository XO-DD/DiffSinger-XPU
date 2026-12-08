# -*- coding: utf-8 -*-
"""
test_v140_dpm_xpu.py
在 XPU 上临时让 GaussianDiffusion.forward 走原生 DPM-Solver（与 CPU 正常基线一致），
验证当初的 error39 是否仍存在并定位具体行。

不修改 diffusion.py 源码：
  1) 先在 XPU 正常实例化 infer（device=xpu:0，模型/声码器已搬上 XPU）；
  2) 实例化后 monkeypatch torch.xpu.is_available = lambda: False，
     使 diffusion.forward 内 `_xpu_force_ddpm=False`；
  3) hparams['pndm_speedup']=10 命中 DPM 分支（steps=1000//10=100, order=3）。

自动化诊断脚本，末尾不加 input。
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

from utils.hparams import set_hparams, hparams
set_hparams(print_hparams=False)
hparams["pndm_speedup"] = 10
hparams["xpu_sample_stride"] = 1

from inference.ds_cascade import DiffSingerCascadeInfer
from utils.audio import save_wav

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

print("=== build infer on XPU ===", flush=True)
infer = DiffSingerCascadeInfer(hparams)
print("infer.device =", infer.device, flush=True)

print("=== patch torch.xpu.is_available -> False (force DPM branch) ===", flush=True)
try:
    torch.xpu.is_available = lambda: False
    print("patch OK; forward will see _xpu_force_ddpm=False", flush=True)
except Exception as e:
    print("patch FAILED:", repr(e), flush=True)

out_wav = r"D:\diffsinger\setup\test_dpm_xpu.wav"
t0 = time.time()
try:
    out = infer.infer_once(inp)
    print(f"DPM_INFER_DONE elapsed={time.time()-t0:.1f}s", flush=True)
    save_wav(out, out_wav, hparams["audio_sample_rate"])
    print("SAVED", out_wav, os.path.getsize(out_wav), "bytes", flush=True)
    print("DPM_TEST_OK", flush=True)
except Exception:
    traceback.print_exc()
    print(f"DPM_TEST_FAIL elapsed={time.time()-t0:.1f}s", flush=True)
