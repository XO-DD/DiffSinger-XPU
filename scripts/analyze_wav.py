# -*- coding: utf-8 -*-
"""
诊断 DiffSinger 输出 wav 是歌声还是噪声（自动化调用，不加 input 暂停）。
指标：rms/peak、谱平坦度、谱质心、pyin 基频中位数与有声率、高频能量占比、自相关兜底 f0。
用法: python analyze_wav.py [wav1 wav2 ...]  ；不传参则自动扫描 setup 与 infer_out。
"""
import sys, os, glob
import numpy as np

# librosa 0.9.2 在 numpy>=1.24 下仍可能引用已移除的 np.float/np.int/np.bool
for _n, _v in (("float", float), ("int", int), ("bool", bool), ("complex", complex)):
    if not hasattr(np, _n):
        setattr(np, _n, _v)

try:
    import librosa
except Exception as e:
    print("NO_LIBROSA", repr(e))
    sys.exit(1)

paths = list(sys.argv[1:])
if not paths:
    seeds = [
        r"D:\diffsinger\setup\v140_minimal_xpu.wav",
        r"D:\diffsinger\setup\v140_full_xpu.wav",
        r"D:\diffsinger\setup\v140_full_example.wav",
        r"D:\diffsinger\setup\v140_minimal_test.wav",
        r"D:\diffsinger\setup\mini_xpu_xpu.wav",
    ]
    paths = [p for p in seeds if os.path.exists(p)]
    for pat in [
        r"D:\diffsinger\setup\*.wav",
        r"D:\diffsinger_v140\infer_out\**\*.wav",
        r"D:\diffsinger\setup\infer_out\**\*.wav",
        r"D:\diffsinger\data\mini\infer_wav\**\*.wav",
    ]:
        for p in glob.glob(pat, recursive=True):
            if p not in paths:
                paths.append(p)


def autocorr_f0(y, sr, fmin=60, fmax=500):
    """整段分帧自相关估基频（不依赖 pyin），返回中位 f0 与有声帧比例。"""
    y = np.asarray(y, dtype=np.float64)
    y = y - np.mean(y)
    fl = int(0.04 * sr)
    hop = int(0.02 * sr)
    if len(y) < fl:
        return None, 0.0
    f0s, voiced = [], 0
    for start in range(0, len(y) - fl, hop):
        frame = y[start:start + fl]
        if np.sqrt(np.mean(frame ** 2)) < 0.01:
            continue
        frame = frame * np.hanning(fl)
        ac = np.correlate(frame, frame, "full")[fl - 1:]
        lo = int(sr / fmax)
        hi = int(sr / fmin)
        if hi >= len(ac):
            hi = len(ac) - 1
        if lo >= hi:
            continue
        seg = ac[lo:hi]
        if len(seg) == 0 or ac[0] <= 0:
            continue
        pk = int(np.argmax(seg)) + lo
        if ac[pk] > 0.3 * ac[0]:
            f0s.append(sr / pk)
            voiced += 1
    if not f0s:
        return None, 0.0
    return float(np.median(f0s)), voiced / max(1, (len(y) - fl) // hop)


def analyze(p):
    try:
        y, sr = librosa.load(p, sr=None, mono=True)
    except Exception as e:
        print(f"[ERR] {p}: {e}")
        return
    dur = len(y) / sr
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))
    clip = float(np.mean(np.abs(y) >= 0.999))
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) + 1e-10
    flat = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    cent = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = float(np.sum(S[freqs < 1000] ** 2))
    high = float(np.sum(S[freqs > 4000] ** 2))
    tot = float(np.sum(S ** 2)) + 1e-12
    high_ratio = high / tot

    f0med, vratio, pyin_err = None, -1.0, ""
    try:
        pyin_out = librosa.pyin(y, fmin=60, fmax=500, sr=sr, frame_length=2048)
        f0v = pyin_out[0]
        voiced = int(np.sum(~np.isnan(f0v)))
        vratio = voiced / len(f0v)
        if voiced > 0:
            f0med = float(np.nanmedian(f0v))
    except Exception as e:
        pyin_err = repr(e)[:120]

    ac_f0, ac_v = autocorr_f0(y, sr)
    f0_show = f0med if f0med is not None else ac_f0
    src = "pyin" if f0med is not None else ("ac" if ac_f0 is not None else "none")

    if flat > 0.25 or high_ratio > 0.25:
        verdict = "LIKE_NOISE"
    elif (f0_show is not None and (vratio > 0.15 or ac_v > 0.15)) or flat < 0.12:
        verdict = "LIKE_VOICE/TONE"
    else:
        verdict = "AMBIGUOUS"

    print(f"{os.path.basename(p):34s} sr={sr:5d} dur={dur:6.2f} rms={rms:.4f} "
          f"peak={peak:.3f} clip={clip:.4f} flat={flat:.4f} cent={cent:7.1f} "
          f"f0={None if f0_show is None else round(f0_show,1)}({src}) "
          f"voiced={vratio:.2f} acv={ac_v:.2f} hi={high_ratio:.3f} -> {verdict}  "
          f"({os.path.getsize(p)}B)")
    if pyin_err:
        print(f"    pyin_err: {pyin_err}")


print("=== WAV DIAGNOSTIC ===")
for p in sorted(paths):
    if os.path.exists(p):
        analyze(p)
    else:
        print(f"[MISS] {p}")
print("ANALYZE_DONE")
