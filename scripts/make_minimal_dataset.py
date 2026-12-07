# -*- coding: utf-8 -*-
"""
生成 DiffSinger 主分支【最小合法声学训练数据集】（合成音频，不依赖 Opencpop/下载）。
目的：在没有真实歌手数据时，跑通  raw -> scripts/binarize.py -> scripts/train.py(XPU) 全链路。

产物（默认 D:\\diffsinger\\data\\mini\\raw）：
  wavs\\mini_000.wav ... mini_007.wav   44.1kHz 单声道，带稳定基频的“歌唱式”合成音
  transcriptions.csv                    name,ph_seq,ph_dur（ph_seq 用词典中存在的音素）
  其中 mini_006 / mini_007 作为 test_prefixes（valid），其余 train。

注意：这是流程验证数据，模型学不到真实歌声；真实训练请替换为 Opencpop/自备录音。
配套 ps1：make_minimal_dataset.ps1（同目录）。
"""
import csv
import os
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile

ROOT = Path(os.environ.get("DS_ROOT", r"D:\diffsinger"))
RAW = ROOT / "data" / "mini" / "raw"
WAVS = RAW / "wavs"
SR = 44100
N_ITEMS = 8
# 每个样本用 4 个元音音素（都在 opencpop-extension.txt 中：a i u e o）
PHONES = ["a", "i", "u", "e"]
# 每个音素时长（秒），总和即音频时长；略微变化避免完全雷同
DUR_PATTERNS = [
    [0.55, 0.50, 0.60, 0.55],
    [0.60, 0.55, 0.50, 0.60],
    [0.50, 0.60, 0.55, 0.55],
    [0.55, 0.55, 0.60, 0.50],
    [0.60, 0.50, 0.55, 0.60],
    [0.50, 0.55, 0.60, 0.55],
    [0.55, 0.60, 0.50, 0.55],
    [0.60, 0.55, 0.55, 0.50],
]
# 每个样本一个基频（Hz），保证 parselmouth 能检出浊音（非全清音，否则 binarizer 跳过）
F0_BASE = [220.0, 246.94, 261.63, 293.66, 329.63, 349.23, 392.0, 440.0]


def synth_phone(f0, dur, sr=SR):
    """合成一段带谐波+轻微颤音的元音，能量稳定，便于 F0/mel 提取。"""
    n = int(dur * sr)
    t = np.arange(n) / sr
    vibrato = 1.0 + 0.006 * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * f0 * np.cumsum(vibrato) / sr
    # 基频 + 2/3/4 次谐波，模拟浊音
    sig = (0.55 * np.sin(phase)
           + 0.28 * np.sin(2 * phase)
           + 0.16 * np.sin(3 * phase)
           + 0.08 * np.sin(4 * phase))
    # 简单 ADSR 包络，避免爆音
    a = int(0.03 * sr); r = int(0.05 * sr)
    env = np.ones(n)
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if r > 0:
        env[-r:] = np.linspace(1, 0, r)
    return sig * env


def main():
    WAVS.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(N_ITEMS):
        durs = DUR_PATTERNS[i]
        f0 = F0_BASE[i]
        chunks = []
        for j, (ph, d) in enumerate(zip(PHONES, durs)):
            # 每个音素基频做轻微旋律起伏（±半音），仍保持浊音
            f = f0 * (2 ** ((j - 1.5) / 12.0))
            chunks.append(synth_phone(f, d))
        audio = np.concatenate(chunks)
        # 归一化到 int16，留余量
        audio = audio / np.max(np.abs(audio)) * 0.8
        audio_i16 = (audio * 32767).astype(np.int16)
        name = f"mini_{i:03d}"
        wavfile.write(WAVS / f"{name}.wav", SR, audio_i16)
        # 首尾加 SP（停顿）、末尾加 AP（送气），满足主分支 check_coverage 对保留音素的覆盖要求
        ph_seq = "SP " + " ".join(PHONES) + " SP AP"
        # 保留音素分配短时长（mel2ph 会按总帧数自动补齐/截断，无需精确）
        ph_dur = "0.120 " + " ".join(f"{d:.3f}" for d in durs) + " 0.120 0.080"
        rows.append({"name": name, "ph_seq": ph_seq, "ph_dur": ph_dur})
        print(f"[wav] {name}.wav  {len(audio)/SR:.2f}s  f0~{f0:.1f}Hz  ph={ph_seq}")

    csv_path = RAW / "transcriptions.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "ph_seq", "ph_dur"])
        w.writeheader()
        w.writerows(rows)
    print(f"[csv] {csv_path}  ({len(rows)} rows)")
    print("MAKE_MINIMAL_DATASET_OK")


if __name__ == "__main__":
    main()
