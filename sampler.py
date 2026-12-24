"""手写 DDIM 采样器（不使用 diffusers 的 pipeline.step）。

DDIM 更新公式（eta=0，确定性采样）：
    x_{t_prev} = sqrt(a_prev) * x0_pred + sqrt(1 - a_prev) * eps_pred
    x0_pred   = (x_t - sqrt(1 - a_t) * eps_pred) / sqrt(a_t)
其中 eps_pred 是网络对噪声的预测，a_t = alpha_cumprod[t]。

这个文件就是作业要求的"算法实现"部分 —— 采样循环由你自己掌控。
"""

import torch


@torch.no_grad()
def ddim_sample(model, alphas_cumprod, timesteps, batch_size, device, noise=None):
    """从纯噪声出发，沿给定时间步序列去噪，返回 [0,1] 范围的图像。

    noise: 可选的初始噪声 [batch,3,32,32]。传入时复用同一批噪声，
           用于"固定噪声、只改时间步"的配对定性对比；默认仍随机生成。
    """
    x = (torch.randn(batch_size, 3, 32, 32, device=device)
         if noise is None else noise)
    alphas_cumprod = alphas_cumprod.to(device)
    timesteps = [int(t) for t in timesteps]

    for i, t in enumerate(timesteps):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
        eps_pred = model(x, t_batch).sample

        a_t = alphas_cumprod[t]
        x0_pred = (x - torch.sqrt(1 - a_t) * eps_pred) / torch.sqrt(a_t)

        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0
        a_prev = alphas_cumprod[t_prev]
        x = torch.sqrt(a_prev) * x0_pred + torch.sqrt(1 - a_prev) * eps_pred

    # 模型输出约定在 [-1,1]，映射到 [0,1] 便于保存和评价
    return (x.clamp(-1, 1) + 1) / 2
