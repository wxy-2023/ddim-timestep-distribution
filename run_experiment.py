"""主实验脚本：少步数采样中时间步分布对生成质量的影响。

模型固定（google/ddpm-cifar10-32，权重冻结，全程零训练），
只改变采样时的时间步分布，对比生成质量。

用法（在仓库根目录）：
    python run_experiment.py --quick           # 冒烟测试：少量图，先确认能跑通
    python run_experiment.py                   # 完整实验（4 档 NFE × 4 策略 × 200 张）
可选参数：
    --nfe 5 10 20       指定采样步数
    --num-images 100    每组生成的图片数（越多指标越稳，但越慢）
"""

import argparse
import json
import os
import sys
import time

# 必须在导入 diffusers / torchvision 之前设置镜像，否则下载 HF 模型会超时
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from torchvision.utils import save_image

from sampler import ddim_sample
from timesteps import STRATEGIES, get_timesteps


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_model(device):
    """下载（若本地没有）并加载预训练模型；权重冻结，不进入训练模式。"""
    print("[1/4] 加载预训练模型 google/ddpm-cifar10-32（首次会下载，约 500MB）...")
    model = UNet2DModel.from_pretrained("google/ddpm-cifar10-32").to(device)
    model.eval()  # 冻结权重： eval + 后面的 no_grad 保证零训练
    scheduler = DDPMScheduler.from_pretrained("google/ddpm-cifar10-32")
    print(f"      模型已加载，总扩散步数 T={scheduler.config.num_train_timesteps}")
    return model, scheduler.alphas_cumprod


def compute_is(images, inception, splits=10):
    """Inception Score：CIFAR-10 上成熟的生成质量指标（越高越好）。

    注意：每个 split 至少要 5 张图，否则"该组平均分布"退化为单张图自身，
    KL 恒为 0，IS 会假性变成 1.00。这里按样本数自适应减少 splits。
    """
    import torch.nn.functional as F
    probs = []
    with torch.no_grad():
        for i in range(0, len(images), 64):
            logits = inception(images[i:i + 64])
            probs.append(F.softmax(logits, dim=1).cpu())
    probs = torch.cat(probs).numpy()
    splits = max(1, min(splits, len(probs) // 5))
    k = len(probs) // splits
    scores = []
    for j in range(splits):
        part = probs[j * k:(j + 1) * k]
        kl = part * (np.log(part) - np.log(np.mean(part, axis=0, keepdims=True)))
        scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="冒烟测试模式")
    parser.add_argument("--nfe", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.quick:
        args.nfe = [5, 10]
        args.num_images = 16
        print(">>> 冒烟测试模式：2 种步数 × 4 种策略 × 16 张图")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[信息] 设备: {device}（CPU 也能跑，只是慢一些）")

    model, alphas = load_model(device)

    print("[2/4] 加载 Inception v3 用于计算 Inception Score（首次约 100MB）...")
    from torchvision import transforms
    from torchvision.models import Inception_V3_Weights, inception_v3
    weights = Inception_V3_Weights.IMAGENET1K_V1
    inception = inception_v3(weights=weights, transform_input=False).to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((299, 299), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    os.makedirs("outputs", exist_ok=True)
    results = []
    total = len(args.nfe) * len(STRATEGIES)
    done = 0

    print(f"[3/4] 开始采样：{len(args.nfe)} 种步数 × {len(STRATEGIES)} 种策略 = {total} 组")
    for nfe in args.nfe:
        for strategy in STRATEGIES:
            done += 1
            ts = get_timesteps(nfe, strategy)
            t0 = time.time()
            imgs = []
            with torch.no_grad():
                for start in range(0, args.num_images, 32):
                    b = min(32, args.num_images - start)
                    imgs.append(ddim_sample(model, alphas, ts, b, device))
            imgs = torch.cat(imgs, dim=0)
            elapsed = time.time() - t0

            # 评价：Inception Score
            mean, std = compute_is(preprocess(imgs), inception)
            rec = {
                "nfe": nfe, "strategy": strategy,
                "is_mean": round(mean, 3), "is_std": round(std, 3),
                "seconds": round(elapsed, 1), "num_images": args.num_images,
                "timesteps": ts.tolist(),
            }
            results.append(rec)
            print(f"  [{done:2d}/{total}] NFE={nfe:3d} {strategy:8s}  "
                  f"IS={mean:.2f}±{std:.2f}  耗时 {elapsed:.0f}s")

            # 每组存一张 4×4 samples 图，方便肉眼对比
            if not args.quick or strategy == "uniform":
                save_image(imgs[:16], f"outputs/samples_nfe{nfe}_{strategy}.png", nrow=4)

    with open("outputs/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("[4/4] 完成！结果已保存到 outputs/results.json")
    print("\n=== 汇总表 ===")
    print(f"{'NFE':>5} {'策略':<10} {'IS(↑)':>12} {'耗时(s)':>8}")
    for r in results:
        print(f"{r['nfe']:>5} {r['strategy']:<10} "
              f"{r['is_mean']:>7.2f}±{r['is_std']:<4.2f} {r['seconds']:>8.0f}")


if __name__ == "__main__":
    main()
