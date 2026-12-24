"""论文定性对比图：固定同一批 16 个初始噪声，只改时间步策略。

与 16 宫格的区别：这里的 4 组用的是完全相同的 16 个噪声向量，
生成图的差异纯粹来自时间步分布 —— 这才是严格对照，适合放论文。

用法：python make_paired_figure.py
产出：outputs/paired_same_noise_nfe5.png
"""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from diffusers import DDPMScheduler, UNet2DModel
from torchvision.utils import save_image
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sampler import ddim_sample
from timesteps import STRATEGIES, get_timesteps

torch.manual_seed(2026)
device = torch.device("cpu")

print("加载模型...")
model = UNet2DModel.from_pretrained("google/ddpm-cifar10-32").to(device).eval()
scheduler = DDPMScheduler.from_pretrained("google/ddpm-cifar10-32")
alphas = scheduler.alphas_cumprod

N = 16
noise = torch.randn(N, 3, 32, 32, device=device)  # 唯一一批噪声，4 组共用

titles = {"uniform": "Uniform", "cosine": "Cosine", "power05": "Front-dense", "power2": "Back-dense"}
imgs_by_strategy = {}
for st in STRATEGIES:
    ts = get_timesteps(5, st)
    imgs = ddim_sample(model, alphas, ts, N, device, noise=noise)  # 复用同一批噪声
    imgs_by_strategy[st] = imgs
    save_image(imgs, f"outputs/paired_{st}.png", nrow=4)
    print(f"  完成 {st}")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
for ax, st in zip(axes, STRATEGIES):
    grid = Image.open(f"outputs/paired_{st}.png")
    ax.imshow(grid)
    ax.set_title(f"{titles[st]} ({st})", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Same initial noise, different timestep strategies (NFE=5)", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.93])
path = "outputs/paired_same_noise_nfe5.png"
fig.savefig(path, dpi=120)
print("saved", path)
