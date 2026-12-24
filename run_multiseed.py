"""关键配置的多种子重复实验（固定同一批初始噪声）。

配置：
    NFE=5   : power05（前期加密） vs power2（后期加密）
    NFE=20  : uniform（均匀）   vs power2（后期加密）

每个种子下，同一 NFE 的两种策略共用同一批初始噪声，以分离种子与噪声的影响。
结果写入 outputs/multiseed_key_results.json。
"""

import argparse
import json
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

from run_experiment import compute_is, set_seed
from sampler import ddim_sample
from timesteps import get_timesteps

CONFIGS = [
    (5, ["power05", "power2"]),
    (20, ["uniform", "power2"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44, 45])
    parser.add_argument("--num-images", type=int, default=200)
    parser.add_argument("--out", default="outputs/multiseed_key_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, seeds={args.seeds}, num_images={args.num_images}", flush=True)

    model = UNet2DModel.from_pretrained("google/ddpm-cifar10-32").to(device).eval()
    scheduler = DDPMScheduler.from_pretrained("google/ddpm-cifar10-32")
    alphas = scheduler.alphas_cumprod

    weights = Inception_V3_Weights.IMAGENET1K_V1
    inception = inception_v3(weights=weights, transform_input=False).to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((299, 299), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    records = []
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            records = json.load(f)
        print(f"resume: 已有 {len(records)} 条记录，将跳过已完成配置", flush=True)
    done = {(r["seed"], r["nfe"], r["strategy"]) for r in records}

    for seed in args.seeds:
        # 该种子下所有 NFE 的初始噪声都来自同一随机流；同一 NFE 的两种策略共用同一批噪声
        set_seed(seed)
        noise = torch.randn(args.num_images, 3, 32, 32)

        for nfe, strategies in CONFIGS:
            ts_by_strategy = {st: get_timesteps(nfe, st) for st in strategies}
            for st in strategies:
                if (seed, nfe, st) in done:
                    print(f"[seed {seed}] NFE={nfe:2d} {st:8s} 已完成，跳过", flush=True)
                    continue
                ts = ts_by_strategy[st]
                t0 = time.time()
                imgs = []
                with torch.no_grad():
                    for start in range(0, args.num_images, 32):
                        b = min(32, args.num_images - start)
                        imgs.append(
                            ddim_sample(model, alphas, ts, b, device,
                                        noise=noise[start:start + b].to(device))
                        )
                imgs = torch.cat(imgs, dim=0)
                elapsed = time.time() - t0
                mean, std = compute_is(preprocess(imgs), inception)
                rec = {
                    "seed": seed,
                    "nfe": nfe,
                    "strategy": st,
                    "is_mean": round(mean, 4),
                    "is_std": round(std, 4),
                    "seconds": round(elapsed, 1),
                    "num_images": args.num_images,
                    "timesteps": ts.tolist(),
                }
                records.append(rec)
                print(f"[seed {seed}] NFE={nfe:2d} {st:8s} IS={mean:.3f}±{std:.3f} ({elapsed:.0f}s)", flush=True)

                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                with open(args.out, "w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False, indent=2)

    print("\n=== 多种子汇总 ===", flush=True)
    for nfe, strategies in CONFIGS:
        print(f"NFE={nfe}", flush=True)
        for st in strategies:
            vals = [r["is_mean"] for r in records if r["nfe"] == nfe and r["strategy"] == st]
            arr = np.array(vals)
            print(f"  {st:8s} seeds={args.seeds} IS={vals} mean={arr.mean():.3f} sd={arr.std(ddof=1):.3f}", flush=True)


if __name__ == "__main__":
    main()
