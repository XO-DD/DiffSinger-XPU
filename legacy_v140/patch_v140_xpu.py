# -*- coding: utf-8 -*-
"""
DiffSinger v1.4.0（旧版 Opencpop 歌手模型）Intel Arc XPU 推理适配补丁（幂等、可回滚）

适用：D:\\diffsinger_v140  worktree（detached v1.4.0, 3d758c1）
改动 3 个文件（首次运行备份到 D:\\diffsinger\\setup\\xpu_patch_backup\\）：
  1) basics/base_svs_infer.py
     - 推理默认设备由 'cuda if available else cpu' 改为 XPU 优先（xpu:0），CPU 构建也不崩。
  2) utils/pitch_utils.py
     - f0_to_coarse 的 torch 分支：布尔索引赋值在 Intel XPU 触发 level_zero error 40，
       改为 elementwise torch.where + torch.clamp（数值等价）。
  3) src/diff/diffusion.py
     - 旧 DPM-Solver 在 XPU 上于 t_T_inner.item() 同步处报 error 39，
       XPU 可用时强制走标准 p_sample 分支；默认 stride=1 完整采样（正确 DDPM 调度）。
       注意：stride>1 跳步但 p_sample 仍按单步 beta 调度，会发散成高频噪声，勿用于正式输出。

ROOT 解析：--root PATH > 环境变量 DS_V140_ROOT > 默认 D:\\diffsinger_v140
备份目录：--backup-dir PATH > 默认 D:\\diffsinger\\setup\\xpu_patch_backup
配套 PowerShell：patch_v140_xpu.ps1（同目录）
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
    env = os.environ.get("DS_V140_ROOT")
    if env:
        return Path(env)
    return Path(r"D:\diffsinger_v140")


def resolve_backup_dir() -> Path:
    if "--backup-dir" in sys.argv:
        i = sys.argv.index("--backup-dir")
        if i + 1 < len(sys.argv):
            return Path(sys.argv[i + 1])
    return Path(r"D:\diffsinger\setup\xpu_patch_backup")


ROOT = resolve_root()
BACKUP_DIR = resolve_backup_dir()

# ---- 1) basics/base_svs_infer.py：推理设备 XPU 优先 ----
BASE_INFER_REL = Path("basics") / "base_svs_infer.py"
BASE_INFER_MARK = "xpu:0"
BASE_INFER_OLD = "            device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
BASE_INFER_NEW = '''            # === XPU PATCH BEGIN ===
            _xpu = getattr(torch, 'xpu', None)
            if _xpu is not None and _xpu.is_available():
                device = 'xpu:0'
            elif torch.cuda.is_available():
                device = 'cuda'
            else:
                device = 'cpu'
            # === XPU PATCH END ===
'''

# ---- 2) utils/pitch_utils.py：f0_to_coarse torch 分支 elementwise 化 ----
PITCH_REL = Path("utils") / "pitch_utils.py"
PITCH_MARK = "torch.where(f0_mel > 0"
PITCH_OLD = '''    f0_mel = 1127 * (1 + f0 / 700).log() if is_torch else 1127 * np.log(1 + f0 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1

    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > f0_bin - 1] = f0_bin - 1
    f0_coarse = (f0_mel + 0.5).long() if is_torch else np.rint(f0_mel).astype(np.int)
'''
PITCH_NEW = '''    if is_torch:
        f0_mel = 1127 * (1 + f0 / 700).log()
        # === XPU PATCH BEGIN: 布尔索引赋值在 Intel XPU 触发 level_zero error 40，改用 elementwise where/clamp（数值等价）===
        mapped = (f0_mel - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1
        f0_mel = torch.where(f0_mel > 0, mapped, f0_mel)
        f0_mel = torch.clamp(f0_mel, min=1.0, max=float(f0_bin - 1))
        # === XPU PATCH END ===
        f0_coarse = (f0_mel + 0.5).long()
    else:
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > f0_bin - 1] = f0_bin - 1
        f0_coarse = np.rint(f0_mel).astype(np.int)
'''

# ---- 3) src/diff/diffusion.py：XPU 强制标准 p_sample + stride ----
DIFF_REL = Path("src") / "diff" / "diffusion.py"
DIFF_COND_MARK = "_xpu_force_ddpm"
DIFF_COND_OLD = "            if hparams.get('pndm_speedup') and hparams['pndm_speedup'] > 1:\n"
DIFF_COND_NEW = '''            # === XPU PATCH BEGIN: 旧 DPM-Solver 在 XPU 上于 .item() 同步处报 error 39，XPU 下强制走标准 p_sample 分支（不依赖 hparams，避免被 example_run 重载覆盖）===
            _xpu_force_ddpm = getattr(torch, 'xpu', None) is not None and torch.xpu.is_available()
            if (not _xpu_force_ddpm) and hparams.get('pndm_speedup') and hparams['pndm_speedup'] > 1:
            # === XPU PATCH END ===
'''
DIFF_ELSE_MARK = "_step_ids"
DIFF_ELSE_OLD = '''            else:
                for i in tqdm(reversed(range(0, t)), desc='sample time step', total=t):
                    x = self.p_sample(x, torch.full((b,), i, device=device, dtype=torch.long), cond)
'''
DIFF_ELSE_NEW = '''            else:
                # === XPU PATCH BEGIN: XPU 下强制标准 DDPM p_sample（旧 DPM-Solver 在 XPU 报 error39）。
                # 默认 stride=1 走完整 K_step 步（正确 DDPM 调度）；stride>1 直接跳步但 p_sample 仍按单步
                # beta/alpha 调度，时间索引与噪声水平错位，会发散成高频噪声，仅在显式设置 xpu_sample_stride
                # 时用于实验，不保证音质。
                _stride = int(hparams.get('xpu_sample_stride', 1))
                _step_ids = list(range(0, t, _stride))
                for i in tqdm(reversed(_step_ids), desc='sample time step', total=len(_step_ids)):
                    x = self.p_sample(x, torch.full((b,), i, device=device, dtype=torch.long), cond)
                # === XPU PATCH END ===
'''


def _backup_once(target: Path, bak_name: str):
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bak = BACKUP_DIR / bak_name
    if not bak.exists():
        shutil.copy2(target, bak)
        print("[backup]", bak)
    else:
        print("[backup] 已存在，保留首次备份:", bak)


def apply_replace(rel: Path, bak_name: str, marker: str, old: str, new: str, label: str):
    target = ROOT / rel
    if not target.exists():
        print("[skip] 找不到", target, "（", label, "）")
        return
    src = target.read_text(encoding="utf-8")
    if marker in src:
        print("[patch]", label, "已存在，跳过")
        return
    _backup_once(target, bak_name)
    if old not in src:
        print("FATAL:", label, "未匹配到原始锚点，需手工补丁 ->", target)
        sys.exit(6)
    src = src.replace(old, new, 1)
    target.write_text(src, encoding="utf-8")
    print("[write]", target, "（", label, "）")


def patch_diffusion():
    """diffusion.py 同一文件两处补丁，备份只做一次。"""
    target = ROOT / DIFF_REL
    if not target.exists():
        print("[skip] 找不到", target, "（diffusion.py）")
        return
    src = target.read_text(encoding="utf-8")
    changed = False

    if DIFF_COND_MARK not in src:
        _backup_once(target, "v140_diffusion.py.orig")
        if DIFF_COND_OLD not in src:
            print("FATAL: diffusion.py 未匹配到 pndm_speedup 条件行，需手工补丁")
            sys.exit(7)
        src = src.replace(DIFF_COND_OLD, DIFF_COND_NEW, 1)
        changed = True
        print("[patch] diffusion.py 已加入 XPU 强制 p_sample 条件")
    else:
        print("[patch] diffusion.py 强制条件已存在，跳过")

    if DIFF_ELSE_MARK not in src:
        if not (BACKUP_DIR / "v140_diffusion.py.orig").exists():
            _backup_once(target, "v140_diffusion.py.orig")
        if DIFF_ELSE_OLD not in src:
            print("FATAL: diffusion.py 未匹配到 else p_sample 循环，需手工补丁")
            sys.exit(8)
        src = src.replace(DIFF_ELSE_OLD, DIFF_ELSE_NEW, 1)
        changed = True
        print("[patch] diffusion.py 已加入 stride 跳步")
    else:
        print("[patch] diffusion.py stride 分支已存在，跳过")

    if changed:
        target.write_text(src, encoding="utf-8")
        print("[write]", target)


def main():
    print("[root]", ROOT)
    print("[backup-dir]", BACKUP_DIR)
    apply_replace(BASE_INFER_REL, "v140_base_svs_infer.py.orig",
                  BASE_INFER_MARK, BASE_INFER_OLD, BASE_INFER_NEW, "推理设备 XPU 优先")
    apply_replace(PITCH_REL, "v140_pitch_utils.py.orig",
                  PITCH_MARK, PITCH_OLD, PITCH_NEW, "f0_to_coarse XPU 兼容")
    patch_diffusion()
    print("PATCH_V140_DONE")


if __name__ == "__main__":
    main()
