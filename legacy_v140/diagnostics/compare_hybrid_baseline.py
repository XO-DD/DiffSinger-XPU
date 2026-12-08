# -*- coding: utf-8 -*-
"""
compare_hybrid_baseline.py
客观对比 v140 混合方案（CPU DPM 声学 + XPU 声码器）与：
  1) CPU 正常基线（12-06，用户试听确认正常）；
  2) 旧 XPU 强制 DDPM stride1 版（用户判噪音）。
逐样本相关性 / 平均绝对差 / 最大绝对差，辅助人耳验收（不替代试听）。

自动化脚本，末尾不加 input。
"""
import wave
import numpy as np

SETUP = r"D:\diffsinger\setup"


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sampwidth {sw}")
    if ch == 2:
        x = x.reshape(-1, 2).mean(axis=1)
    return sr, x


def compare(name_a, path_a, name_b, path_b):
    sr_a, a = read_wav(path_a)
    sr_b, b = read_wav(path_b)
    n = min(len(a), len(b))
    x, y = a[:n], b[:n]
    corr = float(np.corrcoef(x, y)[0, 1])
    mad = float(np.mean(np.abs(x - y)))
    maxd = float(np.max(np.abs(x - y)))
    rms_a = float(np.sqrt((x ** 2).mean()))
    rms_b = float(np.sqrt((y ** 2).mean()))
    print(
        f"[{name_a} vs {name_b}] sr={sr_a}/{sr_b} n={n} "
        f"corr={corr:.6f} mean_abs_diff={mad:.6f} max_abs_diff={maxd:.6f} "
        f"rms={rms_a:.4f}/{rms_b:.4f}",
        flush=True,
    )


print("=== FULL song (27.7s) ===", flush=True)
compare("CPU基线(正常)", SETUP + r"\v140_full_example.wav",
        "混合(CPU-DPM+XPU声码)", SETUP + r"\v140_hybrid_full.wav")
compare("混合(CPU-DPM+XPU声码)", SETUP + r"\v140_hybrid_full.wav",
        "旧XPU-DDPM(噪音)", SETUP + r"\v140_full_xpu.wav")
compare("CPU基线(正常)", SETUP + r"\v140_full_example.wav",
        "旧XPU-DDPM(噪音)", SETUP + r"\v140_full_xpu.wav")

print("=== MINIMAL (1.24s) ===", flush=True)
compare("CPU最小基线", SETUP + r"\v140_minimal_test.wav",
        "混合最小", SETUP + r"\v140_hybrid_minimal.wav")

print("COMPARE_DONE", flush=True)
