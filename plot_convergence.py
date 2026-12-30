"""
plot_convergence.py  -  convergence graphs from the training logs in results/train_log_<tag>.csv

    python plot_convergence.py

Creates (in figures/)
    fig_convergence_main.pdf/png    training and validation curves of attention, no-bias and MLP policies
    fig_convergence_sweeps.pdf/png  validation curves for the hyper-parameter sweeps of the attention policy
Values are ratios to the nearest-next heuristic on the same instances (1.0 = as good as that heuristic, lower is better).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(tag):
    p = f"results/train_log_{tag}.csv"
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else None


def main():
    os.makedirs("figures", exist_ok=True)
    main_runs = [("attn_log", "Attention policy", "tab:blue"), ("nobias_log", "Attention, no precedence bias", "tab:green"),
                 ("mlp_log", "MLP policy", "tab:purple")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for tag, label, color in main_runs:
        d = read(tag)
        if d is None:
            print("missing results/train_log_%s.csv" % tag)
            continue
        axes[0].plot(d["iter"], d["train_ratio"], color=color, label=label)
        axes[1].plot(d["iter"], d["val_mean"], color=color, label=label)
        if tag == "attn_log":
            for key, ls, lab in (("val_n10", "-", "N = 10"), ("val_n20", "--", "N = 20"), ("val_n30", ":", "N = 30")):
                axes[2].plot(d["iter"], d[key], ls, color="tab:blue", label=lab)
    titles = ["Training: sampled orders (mean over last 50 iterations)", "Validation: greedy decoding (mean over N = 10, 20, 30)",
              "Validation by size, attention policy"]
    for ax, t in zip(axes, titles):
        ax.axhline(1.0, color="gray", ls="--", lw=1, label="nearest-next heuristic")
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel("Training iteration")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Cost / nearest-next cost  (lower is better)")
    axes[0].legend(fontsize=8)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/fig_convergence_main.pdf")
    fig.savefig("figures/fig_convergence_main.png", dpi=200)
    plt.close(fig)
    print("saved figures/fig_convergence_main.pdf/png")

    panels = [
        ("Learning rate", [("sw_attn_lr1e-4", "1e-4"), ("attn_log", "3e-4 (default)"), ("sw_attn_lr1e-3", "1e-3")]),
        ("Samples per instance K", [("sw_attn_K2", "2"), ("sw_attn_K4", "4"), ("attn_log", "8 (default)")]),
        ("Embedding size d", [("sw_attn_d64", "64"), ("attn_log", "128 (default)"), ("sw_attn_d256", "256")]),
        ("Encoder layers", [("sw_attn_L1", "1"), ("sw_attn_L2", "2"), ("attn_log", "3 (default)")]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7))
    for ax, (title, runs) in zip(axes.ravel(), panels):
        for tag, label in runs:
            d = read(tag)
            if d is not None:
                ax.plot(d["iter"], d["val_mean"], label=label, lw=2 if "default" in label else 1.4)
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel("Validation cost / nearest-next")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Validation convergence for different hyper-parameter values (attention policy)")
    fig.tight_layout()
    fig.savefig("figures/fig_convergence_sweeps.pdf")
    fig.savefig("figures/fig_convergence_sweeps.png", dpi=200)
    plt.close(fig)
    print("saved figures/fig_convergence_sweeps.pdf/png")


if __name__ == "__main__":
    main()
