# -*- coding: utf-8 -*-
"""E10 replay-budget ablation curve: base-F1 (retention) + macro vs mu/sigma replay budget."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("per_seed_ReplayBudget_Exp3.csv")
d["dir"] = d["experiment"].astype(str).str.extract(r"(CIC_to_TON|TON_to_CIC)")
dirs = ["CIC_to_TON", "TON_to_CIC"]
budgets = sorted(d["budget"].unique())

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
for ax, dr in zip(axes, dirs):
    g = d[d["dir"] == dr]
    for col, lab, color, fmt in [("base_f1", "base-F1 (retention)", "#3a9a4f", "--s"),
                                 ("macro_f1", "Macro-F1", "#1f5fb4", "-o"),
                                 ("novel_f1", "novel-F1", "#e07b00", ":^")]:
        m = [g[g["budget"] == b][col].mean() for b in budgets]
        e = [g[g["budget"] == b][col].std(ddof=1) for b in budgets]
        ax.errorbar(budgets, m, yerr=e, fmt=fmt, color=color, linewidth=2.2, capsize=4, label=lab)
    ax.axvline(96, color="#999", ls=":", lw=1.4)
    ax.text(96, ax.get_ylim()[0] + 0.01, " default (96)", fontsize=10, color="#666")
    ax.set_xscale("log", base=2); ax.set_xticks(budgets); ax.set_xticklabels(budgets)
    ax.set_xlabel("Replay budget  (synthetic μ/σ features per old class)", fontsize=12)
    ax.set_title(dr.replace("_", " "), fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.set_axisbelow(True); ax.legend(fontsize=10, loc="lower right")
axes[0].set_ylabel("F1", fontsize=12)
fig.suptitle("E10 — Replay-budget ablation (C2): retention rises then saturates; budget=0 = Fine-tune collapse",
             fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig("chart_replay_budget.png", dpi=190, bbox_inches="tight")
print("saved chart_replay_budget.png")
