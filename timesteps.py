"""四种时间步分布策略 —— 本实验的唯一自变量。

模型训练时总扩散步数 T = 1000，采样只用 N 步（N 远小于 T）。
本模块把区间 [0, T-1] 上的 N 个时间点按不同形状摆放，返回降序列表
（采样从高噪声 t=T-1 走到低噪声 t=0）。

四种策略：
    uniform  : 线性等距            —— 基线（标准 DDIM）
    cosine   : 两端密、中间疏       —— 余弦形状
    power05  : 高噪声端更密（p=0.5）
    power2   : 低噪声端更密（p=2）
"""

import torch

STRATEGIES = ["uniform", "cosine", "power05", "power2"]


def get_timesteps(num_steps: int, strategy: str, T: int = 1000) -> torch.Tensor:
    """返回长度为 num_steps 的严格递减时间步 tensor（dtype long）。"""
    s = torch.linspace(0.0, 1.0, num_steps)

    if strategy == "uniform":
        frac = 1.0 - s
    elif strategy == "cosine":
        frac = torch.cos(s * torch.pi / 2.0) ** 2
    elif strategy == "power05":
        frac = (1.0 - s) ** 0.5
    elif strategy == "power2":
        frac = (1.0 - s) ** 2
    else:
        raise ValueError(f"未知策略: {strategy}，可选 {STRATEGIES}")

    ts = torch.round(frac * (T - 1)).long()

    # 强制严格递减：从后往前，保证 ts[i] >= ts[i+1]+1（避免取整后重复）
    for i in range(num_steps - 2, -1, -1):
        ts[i] = max(ts[i], ts[i + 1] + 1)
    ts[0] = T - 1  # 起点固定为最大噪声时刻
    return ts
