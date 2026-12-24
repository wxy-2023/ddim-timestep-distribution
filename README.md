# 少步数采样中时间步分布对生成质量的影响 —— 基于 DDIM 的对照实验

> *Effect of Timestep Distribution on Few-Step Sampling Quality: A Controlled Study with DDIM*

本仓库是课程论文《少步数采样中时间步分布对生成质量的影响——基于 DDIM 的对照实验》的配套实验代码与数据。

实验**全程零训练**：固定预训练扩散模型 `google/ddpm-cifar10-32` 的权重，自行实现 η=0 的 DDIM 采样器，只改变"采样时使用哪些时间步"这一个变量，观察少步数生成质量（Inception Score）的变化。

## 研究问题

1. 在模型权重固定、不额外训练、总调用次数（NFE）相同的前提下，N 个采样时间步在 `[0, T−1]` 上的**分布形状**是否影响少步数生成质量？
2. 当采样预算 NFE 变化时（5 / 10 / 20 / 50 步），是否存在一致最优的时间步分布？

## 实验设计

| 项目 | 设置 |
|---|---|
| 数据集 | CIFAR-10（32×32，使用预训练模型，不重新训练） |
| 模型 | `google/ddpm-cifar10-32`（UNet2DModel，T=1000），权重冻结、`eval()` + `no_grad()` |
| 模型来源 | Hugging Face：<https://huggingface.co/google/ddpm-cifar10-32> |
| 采样器 | `sampler.py` 自行实现的 η=0 DDIM 更新，不调用 diffusers 的现成 pipeline |
| 总扩散步数 | T = 1000 |
| 自变量 | 时间步分布策略 × 采样步数（4 × 4 = 16 组） |
| 采样步数 NFE | 5, 10, 20, 50 |
| 每组生成数量 | 200 张（16 组共 3200 张） |
| 评价指标 | Inception Score（ImageNet 预训练 Inception v3；每组均分 10 个子集，报告均值±标准差） |
| 随机种子 | 主实验 42（程序开头设置一次，16 组依次抽取新的初始噪声）；配对定性实验 2026 |
| 定性对比 | 固定同一批 16 个初始噪声（种子 2026），NFE=5 下四种策略各采样一次 |
| 多种子复查 | 种子 43/44/45；NFE=5 比 power05 与 power2，NFE=20 比 uniform 与 power2；每个 NFE 下两策略共用同一批 200 个初始噪声 |
| 软件环境 | Python 3.13.8、PyTorch 2.13.0+cpu、torchvision 0.28.0+cpu、diffusers 0.43.0、numpy 2.5.5、Pillow 13.0.0、matplotlib 3.10.7 |
| 运行环境 | Windows，CPU（无 GPU），16 组完整实验约 1 小时 |

### 四种时间步分布策略

对 N 个采样步，令 `s_i = i/(N−1)`，`t_i = round(f(s_i)·(T−1))`，取整后强制严格递减，并固定 `t_0 = 999`、`t_{N−1} = 0`：

| 策略 | f(s) | 时间步特征 | NFE=5 时的序列 |
|---|---|---|---|
| `uniform` | 1 − s | 线性等距（标准 DDIM 基线） | 999, 749, 500, 250, 0 |
| `cosine` | cos²(πs/2) | 两端密、中间疏 | 999, 853, 499, 146, 0 |
| `power05` | (1 − s)^0.5 | 高噪声端（采样前期）加密 | 999, 865, 706, 500, 0 |
| `power2` | (1 − s)^2 | 低噪声端（采样后期）加密 | 999, 562, 250, 62, 0 |

## 实验结果

16 组实验的 Inception Score（均值±标准差，↑ 越好）：

| NFE | uniform | cosine | power05 | power2 | 本档最优 |
|---:|---:|---:|---:|---:|:---:|
| 5 | 2.66±0.27 | 2.48±0.25 | 1.84±0.12 | **2.86±0.21** | power2 |
| 10 | **4.41±0.51** | 4.16±0.55 | 2.92±0.47 | 4.18±0.53 | uniform |
| 20 | 4.64±0.81 | 4.64±0.70 | 3.82±0.50 | **5.04±0.49** | power2 |
| 50 | **5.00±0.81** | 4.64±0.45 | 4.27±0.52 | 4.61±0.62 | uniform |

![IS vs NFE](outputs/is_vs_nfe.png)

**主要观察**

- **IS 随 NFE 上升但边际递减**：四策略平均 IS 为 2.46 → 3.92 → 4.54 → 4.63（相邻增幅 +1.46、+0.62、+0.09），5→10 步是质量跃升的主要区间。
- **power05 在四档预算下全部垫底**：把时间步堆在高噪声端导致低噪声端的细节精修几乎被跳过（NFE=5 时末步由 500 直跳 0）。
- **不存在全局最优分布**：NFE=5 时 power2 居首，NFE=10 与 50 时 uniform 居首，NFE=20 时 power2 与 uniform 接近（见下方多种子复查）；cosine 从未居首。
- **少步数效率线索仅属初步**：power2@20 步单轮 IS 为 5.04，接近 uniform@50 步的 5.00，但重复实验中其 20 步均值降至 4.90，且相对 20 步 uniform 的优势不稳定，不足以支持效率结论。

### 多种子关键配置复查

对两组关键对比另取种子 43、44、45 重复，每组仍生成 200 张；同一 NFE 下两策略共用同一批初始噪声（配对）。Inception Score 如下（差值 = 右列策略 − 左列策略）：

| 种子 | NFE=5 power05 | NFE=5 power2 | 差值 | NFE=20 uniform | NFE=20 power2 | 差值 |
|---:|---:|---:|---:|---:|---:|---:|
| 43 | 1.801 | 3.142 | +1.340 | 4.870 | 5.021 | +0.152 |
| 44 | 1.710 | 2.833 | +1.122 | 4.721 | 4.951 | +0.230 |
| 45 | 1.819 | 3.109 | +1.290 | 4.730 | 4.728 | −0.002 |
| 均值 | 1.777 | 3.028 | +1.251 | 4.774 | 4.900 | +0.126 |

- 5 步时 power2 相对 power05 的优势在三个种子下方向一致、幅度稳定（+1.12 至 +1.34），支持"前期加密垫底"的负面结果。
- 20 步时 power2 相对 uniform 的优势不稳定（种子 45 基本持平），不能把单轮的 5.04 对 4.64 视为稳健结论。

固定同一批初始噪声（种子 2026）、NFE=5 时的定性对比（四列依次为 uniform、cosine、power05、power2）：

![paired same noise](outputs/paired_same_noise_nfe5.png)

全部 16 组样本的 4×4 总览（行 = NFE，列 = 策略）：

![samples gallery](outputs/samples_gallery.png)

## 仓库结构

```
.
├── timesteps.py            # 四种时间步分布策略（唯一自变量）
├── sampler.py              # 自行实现的 η=0 DDIM 采样器
├── run_experiment.py       # 主实验：16 组采样 + Inception Score 评价 → outputs/results.json
├── run_multiseed.py        # 多种子关键配置复查（支持断点续跑）→ outputs/multiseed_key_results.json
├── plot_results.py         # 画 IS vs NFE 折线图 → outputs/is_vs_nfe.png
├── make_paired_figure.py   # 固定同一批噪声的配对定性实验 → outputs/paired_same_noise_nfe5.png
├── make_gallery.py         # 把 16 组样本图拼成 4×4 总览 → outputs/samples_gallery.png
├── requirements.txt
├── .gitignore
└── outputs/
    ├── results.json        # 16 组完整记录（IS 均值/标准差、耗时、时间步序列等）
    ├── multiseed_key_results.json  # 3 个种子 × 2 组关键配置的重复结果
    ├── is_vs_nfe.png
    ├── paired_same_noise_nfe5.png
    ├── samples_gallery.png
    ├── samples_nfe{5,10,20,50}_{strategy}.png   # 每组 16 张样本
    └── paired_{strategy}.png                    # 配对实验中每种策略的 16 张样本
```

## 安装与运行

环境：Python ≥ 3.10（实测 Python 3.13，CPU 即可运行，无需 GPU）。

```bash
# 1) 安装依赖（CPU 环境建议先装 CPU 版 torch / torchvision）
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2) 冒烟测试（2 档 NFE × 4 策略 × 16 张，确认能跑通）
python run_experiment.py --quick

# 3) 完整实验（4 档 NFE × 4 策略 × 200 张，CPU 约 1 小时）
python run_experiment.py

# 4) 出图
python plot_results.py
python make_gallery.py
python make_paired_figure.py

# 5) 多种子关键配置复查（可选，CPU 约 20 分钟；已存在记录会自动跳过）
python run_multiseed.py --seeds 43 44 45 --num-images 200
```

常用参数：`--nfe 5 10 20 50`（指定采样步数）、`--num-images 200`（每组图片数）、`--seed 42`（随机种子）。脚本在工作目录下读写 `outputs/`，请在仓库根目录运行。

首次运行会自动下载模型与 Inception v3 权重（`google/ddpm-cifar10-32` 约 500 MB，Inception v3 约 100 MB）。代码中默认设置了 `HF_ENDPOINT=https://hf-mirror.com` 镜像，如可直连 Hugging Face 可自行移除。

## 复现说明与局限

- 主实验的随机种子 42 只在程序开头设置一次，16 组各自使用独立采样的初始噪声；因此组间差异同时包含策略与噪声的影响，这正是补充"固定同一批初始噪声"配对定性实验（种子 2026）的原因。
- 每组仅 200 张图像，IS 标准差在 0.1–0.8 之间，相邻策略的部分差异落在误差范围内；所有数值比较均为描述性统计，未做显著性检验，文中只作趋势性表述。
- 结论仅基于 CIFAR-10 32×32 的单一预训练模型；IS 绝对值偏低（约 5）与样本规模及 32×32 上采样至 299×299 的输入方式有关，仅比较同一设置下的相对差异。
- 固定初始噪声的配对定性对比只在 NFE=5 下进行；多种子重复也仅覆盖 5 步与 20 步的两组关键对比（3 个种子、每种子每组 200 张），其余配置仍为单轮结果。
- `outputs/results.json` 与 `outputs/multiseed_key_results.json` 保留了各组的 `seconds` 字段，但受运行环境负载影响，不用于效率结论。

## 参考

- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.
- Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021.
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021.
- 预训练模型：[`google/ddpm-cifar10-32`](https://huggingface.co/google/ddpm-cifar10-32)
