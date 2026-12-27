"""
sweep_tables.py  -  LaTeX tables for the hyper-parameter experiments  ->  sweep_tables.tex

    python sweep_tables.py

Table 1: learned policies (attention, MLP) with several values of each hyper-parameter (one training seed).
Table 2: simulated annealing and random baseline with several parameter values.
All numbers are measured on the test instances of the multi-site and random-DAG structure types,
averaged over the sizes found in the files.
"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

from attention_policy import Policy

HARD = ("multi", "random_dag")
COST = "euclid"

# (model, hyper-parameter, [(value label, result tag, log tag, d, layers, encoder)])
D, L = 128, 3
SPEC = [
    ("Attention", "Embedding size $d$", [("64", "sw_attn_d64", "sw_attn_d64", 64, 3, "attention"),
                                         ("128 (default)", "attn", "attn_log", 128, 3, "attention"),
                                         ("256", "sw_attn_d256", "sw_attn_d256", 256, 3, "attention")]),
    ("Attention", "Encoder layers", [("1", "sw_attn_L1", "sw_attn_L1", 128, 1, "attention"),
                                     ("2", "sw_attn_L2", "sw_attn_L2", 128, 2, "attention"),
                                     ("3 (default)", "attn", "attn_log", 128, 3, "attention")]),
    ("Attention", "Learning rate", [("$10^{-4}$", "sw_attn_lr1e-4", "sw_attn_lr1e-4", 128, 3, "attention"),
                                    ("$3\\times10^{-4}$ (default)", "attn", "attn_log", 128, 3, "attention"),
                                    ("$10^{-3}$", "sw_attn_lr1e-3", "sw_attn_lr1e-3", 128, 3, "attention")]),
    ("Attention", "Samples per instance $K$", [("2", "sw_attn_K2", "sw_attn_K2", 128, 3, "attention"),
                                               ("4", "sw_attn_K4", "sw_attn_K4", 128, 3, "attention"),
                                               ("8 (default)", "attn", "attn_log", 128, 3, "attention")]),
    ("MLP", "Embedding size $d$", [("64", "sw_mlp_d64", "sw_mlp_d64", 64, 3, "mlp"),
                                   ("128 (default)", "mlp", "mlp_log", 128, 3, "mlp"),
                                   ("256", "sw_mlp_d256", "sw_mlp_d256", 256, 3, "mlp")]),
    ("MLP", "Learning rate", [("$10^{-4}$", "sw_mlp_lr1e-4", "sw_mlp_lr1e-4", 128, 3, "mlp"),
                              ("$3\\times10^{-4}$ (default)", "mlp", "mlp_log", 128, 3, "mlp"),
                              ("$10^{-3}$", "sw_mlp_lr1e-3", "sw_mlp_lr1e-3", 128, 3, "mlp")]),
]


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else None


def sa_reference():
    rows = read(f"results/baselines_{COST}.csv")
    ref, rt = {}, {}
    for r in rows or []:
        if r["method"] == "sa":
            ref[(r["kind"], int(r["n"]), int(r["idx"]))] = float(r["time"])
    return ref


def gaps_for(tag, ref):
    rows = read(f"results/attention_{tag}_{COST}.csv")
    if rows is None:
        return None
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        m = re.match(r"^(.*)_(greedy|best\d+)$", r["method"])
        k = (r["kind"], int(r["n"]), int(r["idx"]))
        if m and r["kind"] in HARD and k in ref:
            cells[m.group(2)][(r["kind"], int(r["n"]))].append(100 * (float(r["time"]) / ref[k] - 1))
    out = {}
    for dec, c in cells.items():
        out[dec] = float(np.mean([np.mean(v) for v in c.values()]))
    return out


def log_info(tag):
    rows = read(f"results/train_log_{tag}.csv")
    if not rows:
        return None, None
    return float(rows[-1]["elapsed_s"]) / 60.0, min(float(r["val_mean"]) for r in rows)


def fmt(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def table_learned():
    ref = sa_reference()
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Hyper-parameter study of the learned policies. Gap to the best known solution (\%), averaged over the "
             r"multi-site and random-DAG test instances of all sizes (one training run per setting; lower is better). "
             r"Validation: best validation ratio to the nearest-next heuristic.}",
             r"\label{tab:hyper_results}", r"\footnotesize",
             r"\begin{tabular}{llrrrrr}", r"\hline",
             r"\textbf{Model} & \textbf{Setting} & \textbf{Params (k)} & \textbf{Gap greedy} & \textbf{Gap best-of-32} & "
             r"\textbf{Validation} & \textbf{Train time (min)} \\", r"\hline"]
    for model, hp, values in SPEC:
        first = True
        for label, rtag, ltag, d, layers, enc in values:
            g = gaps_for(rtag, ref)
            n_par = sum(p.numel() for p in Policy(d, 8, layers, enc, True).parameters()) / 1000.0
            tmin, val = log_info(ltag)
            best_key = next((k for k in (g or {}) if k.startswith("best")), None)
            lines.append(f"{model if first else ''} & {hp}: {label} & {n_par:.0f} & {fmt(g and g.get('greedy'))} & "
                         f"{fmt(g and best_key and g[best_key])} & {fmt(val, 3)} & {fmt(tmin, 1)} \\\\")
            first = False
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def table_baselines():
    ref = sa_reference()
    base = read(f"results/baselines_{COST}.csv") or []

    def collect(path_or_rows, method):
        rows = path_or_rows
        d = {}
        for r in rows:
            if r["method"] == method and r["kind"] in HARD:
                d[(r["kind"], int(r["n"]), int(r["idx"]))] = (float(r["time"]), float(r["runtime_s"]))
        return d
    settings = [
        ("Simulated annealing", "Iterations 2\\,000", "sa_it2000"),
        ("", "Iterations 10\\,000", "sa_it10000"),
        ("", "Iterations 40\\,000", "sa_it40000"),
        ("", "Iterations 200\\,000", "sa_it200000"),
        ("", "Start temperature 0.05~s", "sa_t0_005"),
        ("", "Start temperature 0.5~s (default)", "sa_it40000"),
        ("", "Start temperature 5~s", "sa_t0_5"),
        ("Random order", "1 sample per instance", "rand_1"),
        ("", "10 samples (default)", "rand_10"),
        ("", "100 samples", "rand_100"),
    ]
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Parameter study of the non-learning methods on 20 multi-site and 20 random-DAG instances per size. "
             r"Change: mean difference of the assembly time to the default simulated annealing of the main experiments "
             r"(positive = worse). Greedy heuristic and exact DP have no parameters.}",
             r"\label{tab:hyper_baselines_results}", r"\footnotesize", r"\begin{tabular}{llrr}", r"\hline",
             r"\textbf{Method} & \textbf{Setting} & \textbf{Change vs default SA (\%)} & \textbf{Solve time (s)} \\", r"\hline"]
    for method, label, tag in settings:
        found = None
        for path in glob.glob("results/sweep_*.csv"):
            rows = read(path)
            d = collect(rows, tag)
            if d:
                found = d
                break
        if found is None:
            lines.append(f"{method} & {label} & -- & -- \\\\")
            continue
        ch = [100 * (t / ref[k] - 1) for k, (t, _) in found.items() if k in ref]
        rt = [r for _, r in found.values()]
        lines.append(f"{method} & {label} & {np.mean(ch):.2f} & {np.mean(rt):.3f} \\\\")
        if tag in ("sa_t0_5", "rand_100"):
            lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def fit(table):
    """Scale a wide table to the text width."""
    return table.replace("\\begin{tabular}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")


if __name__ == "__main__":
    out = fit(table_learned()) + "\n" + table_baselines()
    open("sweep_tables.tex", "w").write(out)
    print(out)
    print("saved sweep_tables.tex")
