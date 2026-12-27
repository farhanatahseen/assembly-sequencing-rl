"""
make_result_tables.py  -  LaTeX tables for the Experimental Analysis  ->  results_tables.tex

    python make_result_tables.py

Tables: main comparison (Env A), detailed comparison, ablation study, Env B comparison, solve times.
Needs the files in results/ produced by baselines.py and attention_policy.py eval.
"""
import csv
import os
import re
from collections import defaultdict

import numpy as np

from aggregate import load
from assembly_env import KINDS
from attention_policy import Policy

SIZES = [10, 20, 30, 50]
HARD = ["multi", "random_dag"]
NAMES = {"tower": "Tower", "wall": "Wall", "pyramid": "Pyramid", "random_dag": "Random DAG", "multi": "Multi-site"}


def per_seed(gaps, fam, dec, cells):
    seeds = sorted(s for (f, d, s) in gaps if f == fam and d == dec)
    return [np.mean([gaps[(fam, dec, s)][c] for c in cells]) for s in seeds
            if all(c in gaps[(fam, dec, s)] for c in cells)]


def num(x, nd=2):
    t = f"{x:.{nd}f}"
    return t[1:] if t.startswith("-0.") and float(t) == 0 else t  # avoid "-0.00"


def fmt(v, nd=2):
    if not v:
        return "--"
    return f"{num(np.mean(v), nd)}$\\pm${np.std(v, ddof=1):.{nd}f}" if len(v) > 1 else num(v[0], nd)


def fit(table):
    """Scale a wide table to the text width."""
    return table.replace("\\begin{tabular}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")


def mean_ref(ref, name, cells):
    return float(np.mean([ref[name][c] for c in cells]))


def best_dec(gaps):
    return sorted({d for (_, d, _) in gaps if d.startswith("best")})[0]


def table_main(cost="euclid"):
    gaps, ref = load(cost)
    bd = best_dec(gaps)
    fams = ["mlp", "nobias", "attn"]
    head = "Random & Greedy & MLP & No bias & Attention & MLP & No bias & Attention"
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Comparison of all methods on the test sets (Env~A). Gap to the best known solution (\%), mean over the four "
         r"sizes; for the learned policies mean$\pm$std over three training seeds. Lower is better.}",
         r"\label{tab:res_summary}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{lrrrrrrrr}", r"\hline",
         r" & & & \multicolumn{3}{c}{Greedy decoding} & \multicolumn{3}{c}{Best of 32} \\",
         r"\textbf{Structure} & \textbf{Random} & \textbf{Greedy} & \textbf{MLP} & \textbf{No bias} & \textbf{Attention} & "
         r"\textbf{MLP} & \textbf{No bias} & \textbf{Attention} \\", r"\hline"]
    groups = [(NAMES[k], [(k, n) for n in SIZES]) for k in KINDS] + [("Multi-site + random DAG", [(k, n) for k in HARD for n in SIZES])]
    for i, (name, cells) in enumerate(groups):
        if i == len(groups) - 1:
            L.append(r"\hline")
        row = [name, f"{mean_ref(ref, 'random', cells):.2f}", f"{mean_ref(ref, 'greedy', cells):.2f}"]
        row += [fmt(per_seed(gaps, f, "greedy", cells)) for f in fams] + [fmt(per_seed(gaps, f, bd, cells)) for f in fams]
        L.append(" & ".join(row) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def table_detailed(cost="euclid"):
    gaps, ref = load(cost)
    bd = best_dec(gaps)
    fams = ["mlp", "nobias", "attn"]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Detailed comparison per structure type and number of blocks $N$ (Env~A). Gap to the best known solution (\%); "
         r"mean$\pm$std over three training seeds for the learned policies.}",
         r"\label{tab:res_detailed}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{llrrrrrrrr}", r"\hline",
         r" & & & & \multicolumn{3}{c}{Greedy decoding} & \multicolumn{3}{c}{Best of 32} \\",
         r"\textbf{Structure} & $N$ & \textbf{Random} & \textbf{Greedy} & \textbf{MLP} & \textbf{No bias} & \textbf{Attn.} & "
         r"\textbf{MLP} & \textbf{No bias} & \textbf{Attn.} \\", r"\hline"]
    for k in KINDS:
        for j, n in enumerate(SIZES):
            c = [(k, n)]
            row = [NAMES[k] if j == 0 else "", str(n), f"{mean_ref(ref, 'random', c):.2f}", f"{mean_ref(ref, 'greedy', c):.2f}"]
            row += [fmt(per_seed(gaps, f, "greedy", c)) for f in fams] + [fmt(per_seed(gaps, f, bd, c)) for f in fams]
            L.append(" & ".join(row) + r" \\")
        L.append(r"\hline")
    L += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def table_ablation(cost="euclid"):
    gaps, ref = load(cost)
    bd = best_dec(gaps)
    cells = [(k, n) for k in HARD for n in SIZES]
    params = {"attn": sum(p.numel() for p in Policy(128, 8, 3, "attention", True).parameters()),
              "nobias": sum(p.numel() for p in Policy(128, 8, 3, "attention", False).parameters()),
              "mlp": sum(p.numel() for p in Policy(128, 8, 3, "mlp", True).parameters())}
    names = {"attn": "Full attention policy", "nobias": "Attention without precedence bias", "mlp": "MLP encoder (no attention)"}

    def paired(f, dec):
        out = []
        for s in sorted(s for (ff, d, s) in gaps if ff == f and d == dec):
            if (("attn", dec, s) in gaps) and all(c in gaps[(f, dec, s)] and c in gaps[("attn", dec, s)] for c in cells):
                out.append(np.mean([gaps[(f, dec, s)][c] - gaps[("attn", dec, s)][c] for c in cells]))
        return out
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Ablation study (Env~A, multi-site and random-DAG instances, all sizes). Gap to the best known solution (\%), "
         r"mean$\pm$std over three training seeds. The difference column is the gap of the variant minus the gap of the full model "
         r"for the same seed, in percentage points (positive = the full model is better).}",
         r"\label{tab:res_ablation}", r"\footnotesize",
         r"\begin{tabular}{lrrrrr}", r"\hline",
         r"\textbf{Model} & \textbf{Params} & \textbf{Greedy} & \textbf{Best of 32} & \textbf{Diff. greedy} & \textbf{Diff. best of 32} \\", r"\hline"]
    for f in ["attn", "nobias", "mlp"]:
        d1, d2 = ("--", "--") if f == "attn" else (fmt(paired(f, "greedy")), fmt(paired(f, bd)))
        L.append(f"{names[f]} & {params[f]:,} & {fmt(per_seed(gaps, f, 'greedy', cells))} & {fmt(per_seed(gaps, f, bd, cells))} & {d1} & {d2} \\\\".replace(",", "{,}"))
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def table_envb():
    gaps, ref = load("kinematic")
    bd = best_dec(gaps)
    fam = sorted({f for (f, _, _) in gaps})[0]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Comparison in Env~B (kinematic cost model). Gap to the best known solution (\%), mean over the four sizes; "
         r"one training run of the attention policy.}",
         r"\label{tab:res_envb}", r"\footnotesize", r"\begin{tabular}{lrrrr}", r"\hline",
         r"\textbf{Structure} & \textbf{Random} & \textbf{Greedy} & \textbf{Attention (greedy)} & \textbf{Attention (best of 32)} \\", r"\hline"]
    groups = [(NAMES[k], [(k, n) for n in SIZES]) for k in KINDS] + [("Multi-site + random DAG", [(k, n) for k in HARD for n in SIZES])]
    for i, (name, cells) in enumerate(groups):
        if i == len(groups) - 1:
            L.append(r"\hline")
        L.append(f"{name} & {mean_ref(ref, 'random', cells):.2f} & {mean_ref(ref, 'greedy', cells):.2f} & "
                 f"{fmt(per_seed(gaps, fam, 'greedy', cells))} & {fmt(per_seed(gaps, fam, bd, cells))} \\\\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def table_time(cost="euclid"):
    def rt(path, method):
        d = defaultdict(list)
        for r in csv.DictReader(open(path)):
            if r["method"] == method and r["kind"] in HARD:
                d[int(r["n"])].append(float(r["runtime_s"]))
        return {n: 1000 * np.mean(v) for n, v in d.items()}
    base = f"results/baselines_{cost}.csv"
    att = f"results/attention_attn_{cost}.csv"
    methods = {r["method"] for r in csv.DictReader(open(att))}
    best_m = next(m for m in sorted(methods) if m.startswith("attn_best"))
    cols = [("Greedy heuristic", rt(base, "greedy")), ("Simulated annealing", rt(base, "sa")),
            ("Attention (greedy decoding)", rt(att, "attn_greedy")), ("Attention (best of 32)", rt(att, best_m))]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Mean solve time per instance in milliseconds (multi-site and random-DAG test instances). The learned policy "
         r"processes 20 instances per batch, the other methods one instance at a time.}",
         r"\label{tab:res_time}", r"\footnotesize", r"\begin{tabular}{lrrrr}", r"\hline",
         r"$N$ & " + " & ".join(f"\\textbf{{{c}}}" for c, _ in cols) + r" \\", r"\hline"]
    for n in SIZES:
        L.append(f"{n} & " + " & ".join(f"{d.get(n, float('nan')):.1f}" for _, d in cols) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    parts = [fit(table_main()), fit(table_detailed()), table_ablation()]
    if os.path.exists("results/baselines_kinematic.csv"):
        try:
            parts.append(table_envb())
        except Exception as e:
            print("skipped Env B table:", e)
    parts.append(table_time())
    out = "\n".join(parts)
    open("results_tables.tex", "w").write(out)
    print(out)
    print("saved results_tables.tex")
