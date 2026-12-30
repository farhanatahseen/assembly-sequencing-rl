"""
make_figures.py  -  paper figures from results/*.csv (run aggregate.py's inputs first).

    pip install matplotlib
    python make_figures.py

Creates (in figures/):
    fig1_gap_vs_size_euclid.png   gap vs number of blocks, multi and random_dag (Env A, mean±std over seeds)
    fig2_ablation_euclid.png      attention vs MLP vs no-precedence-bias (Env A, hard kinds, mean±std over seeds)
    fig3_gap_vs_size_kinematic.png   same as fig1 for Env B (only if results exist)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aggregate import load

HARD = ["multi", "random_dag"]
TITLES = {"multi": "multi (2–4 structures)", "random_dag": "random precedence DAG"}


def stats(gaps, fam, dec, kind, n):
    seeds = sorted(s for (f, d, s) in gaps if f == fam and d == dec)
    v = [gaps[(fam, dec, s)][(kind, n)] for s in seeds if (kind, n) in gaps[(fam, dec, s)]]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0) if v else (np.nan, 0.0)


def fig_gap_vs_size(cost, main_fam, ablation_fams, out):
    gaps, ref = load(cost)
    decs = sorted({d for (_, d, _) in gaps if d.startswith("best")})
    best = decs[0] if decs else None
    sizes = sorted({n for (_, n) in ref["greedy"]})
    fig, axes = plt.subplots(1, len(HARD), figsize=(10, 3.8), sharey=True)
    for ax, kind in zip(axes, HARD):
        ax.plot(sizes, [ref["random"][(kind, n)] for n in sizes], "o:", color="gray", label="Random order")
        ax.plot(sizes, [ref["greedy"][(kind, n)] for n in sizes], "s--", color="tab:orange", label="Greedy heuristic")
        for fam, label, color in ablation_fams:
            m, s = zip(*[stats(gaps, fam, "greedy", kind, n) for n in sizes])
            ax.errorbar(sizes, m, yerr=s, fmt="^-", color=color, capsize=3, label=f"{label} (greedy decode)")
        m, s = zip(*[stats(gaps, main_fam, "greedy", kind, n) for n in sizes])
        ax.errorbar(sizes, m, yerr=s, fmt="o-", color="tab:blue", capsize=3, label="Attention policy (greedy decode)")
        if best:
            m, s = zip(*[stats(gaps, main_fam, best, kind, n) for n in sizes])
            ax.errorbar(sizes, m, yerr=s, fmt="D-", color="tab:green", capsize=3,
                        label=f"Attention policy ({best.replace('best', 'best of ')})")
        ax.set_title(TITLES[kind])
        ax.set_xlabel("Number of blocks")
        ax.set_xticks(sizes)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Gap vs SA (%)  ↓ better")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Assembly time gap vs best known (SA), {'Euclidean' if cost == 'euclid' else 'kinematic'} cost")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".png", ".pdf"))
    plt.close(fig)
    print("saved", out)


def fig_ablation(cost, out):
    gaps, ref = load(cost)
    sizes = sorted({n for (_, n) in ref["greedy"]})
    cells = [(k, n) for k in HARD for n in sizes]
    fams = [("attn", "Attention\n(full)"), ("nobias", "Attention,\nno precedence bias"), ("mlp", "MLP encoder\n(no attention)")]
    decs = ["greedy"] + sorted({d for (_, d, _) in gaps if d.startswith("best")})[:1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    width = 0.38
    for j, dec in enumerate(decs):
        means, errs = [], []
        for fam, _ in fams:
            per_seed = [np.mean([gaps[(fam, dec, s)][c] for c in cells])
                        for (f, d, s) in gaps if f == fam and d == dec and all(c in gaps[(f, d, s)] for c in cells)]
            means.append(np.mean(per_seed))
            errs.append(np.std(per_seed, ddof=1) if len(per_seed) > 1 else 0)
        x = np.arange(len(fams)) + (j - 0.5) * width
        ax.bar(x, means, width, yerr=errs, capsize=3,
               label="Greedy decode" if dec == "greedy" else dec.replace("best", "Best of "))
    g = np.mean([ref["greedy"][c] for c in cells])
    ax.axhline(g, color="dimgray", ls="--", label=f"Greedy heuristic ({g:.1f}%)")
    ax.set_xticks(np.arange(len(fams)))
    ax.set_xticklabels([f for _, f in fams], fontsize=9)
    ax.set_ylabel("Gap vs SA (%)  ↓ better")
    ax.set_title("Ablation (multi + random DAG, all sizes; mean±std over seeds)", fontsize=10)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    fig.savefig(out.replace(".png", ".pdf"))
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    fig_gap_vs_size("euclid", "attn", [("mlp", "MLP policy", "tab:purple")], "figures/fig1_gap_vs_size_euclid.png")
    fig_ablation("euclid", "figures/fig2_ablation_euclid.png")
    if os.path.exists("results/baselines_kinematic.csv"):
        try:
            fig_gap_vs_size("kinematic", "attn_kin", [], "figures/fig3_gap_vs_size_kinematic.png")
        except Exception as e:  # keep going if Env B results are incomplete
            print("skipped Env B figure:", e)
