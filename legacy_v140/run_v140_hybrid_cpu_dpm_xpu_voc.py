# -*- coding: utf-8 -*-
"""
run_v140_hybrid_cpu_dpm_xpu_voc.py
v140 旧版在 Intel Arc XPU 上的“混合”推理保底方案：
  - 声学模型（DiffSinger + 旧 DPM-Solver）在 CPU 上跑原生 DPM-Solver 100 步，
    与 12-06 用户试听确认正常的 CPU 基线走同一采样路径，规避 XPU 驱动 error39；
  - NSF-HiFiGAN 声码器搬到 XPU 合成（隔离实验已证明 XPU/CPU 声码器数值等价，
    同一份 mel/f0 输出 corr=0.999965）。

设备分离做法：
  1) 显式 device="cpu" 构建 infer（声学 + 声码器都在 CPU，保证 DPM 调度设备一致）；
  2) 把 infer.vocoder.model 单独 .to("xpu:0")；
  3) 推理前 monkeypatch torch.xpu.is_available -> False，使 diffusion.forward 的
     _xpu_force_ddpm=False，且 hparams['pndm_speedup']=10 命中原生 DPM 分支；
  4) infer_once(return_mel=True) 只拿 CPU 上的 mel/f0，再手动搬 XPU 过声码器。

用法：
  python run_v140_hybrid_cpu_dpm_xpu_voc.py            # 最小“你好”
  python run_v140_hybrid_cpu_dpm_xpu_voc.py --full     # 官方完整《哥哥》

自动化诊断/交付脚本，末尾不加 input（避免被工具调用挂起）；人工双击请走配套 .ps1。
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
FULL = "--full" in sys.argv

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
# 命中 diffusion.forward 的原生 DPM-Solver 分支：steps = K_step(1000) // 10 = 100
hparams["pndm_speedup"] = 10

from basics.base_svs_infer import BaseSVSInfer
from utils.audio import save_wav

SR = hparams["audio_sample_rate"]


def stat(t, name):
    t = t.detach().float()
    print(
        f"[STAT] {name}: shape={tuple(t.shape)} dev={t.device} "
        f"min={float(t.min()):.4f} max={float(t.max()):.4f} mean={float(t.mean()):.4f} "
        f"std={float(t.std()):.4f} nan={int(torch.isnan(t).sum())} inf={int(torch.isinf(t).sum())}",
        flush=True,
    )


def wav_stat(wav_np, name):
    rms = float(np.sqrt((wav_np.astype(np.float64) ** 2).mean()))
    peak = float(np.abs(wav_np).max())
    print(f"[WAV] {name}: samples={len(wav_np)} dur={len(wav_np)/SR:.3f}s rms={rms:.4f} peak={peak:.4f}", flush=True)


# ---------------- 构造输入 ----------------
if FULL:
    import runpy
    _captured = {}

    def _capture_example_run(cls, inp, target=None):
        _captured["inp"] = inp
        print("[CAPTURE] official full inp captured, keys=", list(inp.keys()), flush=True)
        return None

    BaseSVSInfer.example_run = classmethod(_capture_example_run)
    _ns = runpy.run_path(os.path.join(V140, "inference", "ds_cascade.py"), run_name="__main__")
    inp = _captured.get("inp") or _ns.get("inp")
    assert inp is not None, "failed to capture official full inp"
    DiffSingerCascadeInfer = _ns["DiffSingerCascadeInfer"]
    tag = "full"
else:
    from inference.ds_cascade import DiffSingerCascadeInfer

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
    tag = "minimal"

# ---------------- 构建：声学 CPU，声码器随后搬 XPU ----------------
print("=== build infer on CPU (acoustic DPM) ===", flush=True)
t0 = time.time()
infer = DiffSingerCascadeInfer(hparams, device="cpu")
print(f"infer built in {time.time()-t0:.1f}s, infer.device={infer.device}", flush=True)

voc_dev = "cpu"
if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
    infer.vocoder.model.to("xpu:0")
    voc_dev = "xpu:0"
    print("vocoder moved to xpu:0", flush=True)
else:
    print("XPU unavailable; vocoder stays on cpu", flush=True)

# 骗过 diffusion.forward 的 XPU 强制 DDPM 开关，让 CPU 声学走原生 DPM-Solver
torch.xpu.is_available = lambda: False
print("patched torch.xpu.is_available -> False (acoustic will use native DPM-Solver)", flush=True)

# ---------------- 声学：CPU DPM，只取 mel/f0 ----------------
print("=== acoustic CPU DPM forward (return_mel=True) ===", flush=True)
t0 = time.time()
mel_cpu, f0_cpu = infer.infer_once(inp, return_mel=True)
print(f"acoustic forward done in {time.time()-t0:.1f}s", flush=True)
stat(mel_cpu, "mel_out")
stat(f0_cpu, "f0_denorm")

# ---------------- 声码器：XPU（或 CPU 兜底） ----------------
print(f"=== vocoder synth on {voc_dev} ===", flush=True)
mel_v = mel_cpu.to(voc_dev)
f0_v = f0_cpu.to(voc_dev)
t0 = time.time()
with torch.no_grad():
    wav = infer.vocoder.spec2wav_torch(mel_v, f0=f0_v)
wav_np = wav.detach().cpu().numpy().astype("float32")
print(f"vocoder synth done in {time.time()-t0:.1f}s", flush=True)
wav_stat(wav_np, f"v140_hybrid_{tag}.wav")

out_wav = os.path.join(OUT, f"v140_hybrid_{tag}.wav")
save_wav(wav_np, out_wav, SR)
print("SAVED", out_wav, os.path.getsize(out_wav), "bytes", flush=True)
print("HYBRID_DONE", flush=True)
