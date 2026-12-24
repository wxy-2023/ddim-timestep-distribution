"""根据 outputs/results.json 画论文配图：IS 随采样步数的变化曲线。"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

STRATEGIES = ["uniform", "cosine", "power05", "power2"]
LABELS = {"uniform": "Uniform (baseline)", "cosine": "Cosine",
          "power05": "Power p=0.5", "power2": "Power p=2"}
MARKERS = {"uniform": "o", "cosine": "s", "power05": "^", "power2": "D"}


def main():
    with open("outputs/results.json", encoding="utf-8") as f:
        results = json.load(f)

    plt.figure(figsize=(7, 5))
    for strategy in STRATEGIES:
        subset = sorted([r for r in results if r["strategy"] == strategy],
                        key=lambda r: r["nfe"])
        if not subset:
            continue
        x = [r["nfe"] for r in subset]
        y = [r["is_mean"] for r in subset]
        err = [r["is_std"] for r in subset]
        plt.errorbar(x, y, yerr=err, marker=MARKERS[strategy], capsize=3,
                     label=LABELS[strategy], linewidth=1.5)

    plt.xlabel("Number of function evaluations (NFE)")
    plt.ylabel("Inception Score (higher is better)")
    plt.title("Sampling quality vs. timestep distribution")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/is_vs_nfe.png", dpi=150)
    print("图已保存: outputs/is_vs_nfe.png")


if __name__ == "__main__":
    main()
