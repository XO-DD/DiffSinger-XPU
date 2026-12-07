import sys, os
sys.path.insert(0, r"D:\diffsinger"); os.chdir(r"D:\diffsinger")
import torch
from lightning.pytorch.accelerators import AcceleratorRegistry
import utils.training_utils as tu
print("registered:", list(AcceleratorRegistry.keys()))
# 直接构造 xpu 策略（不经过 Trainer）
strat = tu.get_strategy(devices=1, num_nodes=1, accelerator="xpu",
                         strategy={"name":"auto","process_group_backend":"gloo"}, precision="32-true")
print("strategy:", type(strat).__name__, "root_device:", strat.root_device)
assert str(strat.root_device) == "xpu:0", strat.root_device
print("GET_STRATEGY_XPU_OK")
