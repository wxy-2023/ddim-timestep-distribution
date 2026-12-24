"""把 16 张样本图拼成一张对比大图：行=采样步数 NFE，列=时间步策略。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
lookup = {(r["nfe"], r["strategy"]): r["is_mean"] for r in results}

nfes = [5, 10, 20, 50]
strategies = ["uniform", "cosine", "power05", "power2"]
title_cn = {"uniform": "Uniform", "cosine": "Cosine", "power05": "Front-dense", "power2": "Back-dense"}

fig, axes = plt.subplots(4, 4, figsize=(12, 12))
for i, nfe in enumerate(nfes):
    for j, st in enumerate(strategies):
        ax = axes[i, j]
        img = Image.open(OUT / f"samples_nfe{nfe}_{st}.png")
        ax.imshow(img)
        score = lookup[(nfe, st)]
        ax.set_title(f"{title_cn[st]}  IS={score:.2f}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        if i == 0:
            ax.set_xlabel(f"{st}", fontsize=10)
        if j == 0:
            ax.set_ylabel(f"NFE={nfe}", fontsize=11)

fig.suptitle("Generated samples: rows = sampling steps (NFE), columns = timestep strategy (higher IS = sharper)", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.97])
path = OUT / "samples_gallery.png"
fig.savefig(path, dpi=110)
print("saved", path)
