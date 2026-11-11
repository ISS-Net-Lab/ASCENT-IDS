# -*- coding: utf-8 -*-
"""
Multi-session FSCIL forgetting curve.
Reads multisession_BASE-multisession_Exp3.csv (saved by E6_multisession_exp3.ipynb):
    cols: exp_tag, experiment, seed, session, n_novel_seen, macro_f1, base_f1, novel_f1
Plots Macro-F1 and base-F1 (retention) vs incremental session, per direction,
mean +/- std over seeds. Output: chart_forgetting_curve.png
"""
import os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = "multisession_BASE-multisession_Exp3.csv"
if not os.path.exists(csv):
    raise SystemExit("MISSING " + csv + " -> run E6_multisession_exp3.ipynb first.")
d = pd.read_csv(csv)
d["dir"] = d["experiment"].astype(str).str.extract(r"(CIC_to_TON|TON_to_CIC)")
dirs = [x for x in ["CIC_to_TON", "TON_to_CIC"] if x in set(d["dir"].dropna())]
if not dirs:
    dirs = sorted(d["dir"].dropna().unique())

fig, axes = plt.subplots(1, len(dirs), figsize=(6.2 * len(dirs), 5.0), sharey=True)
if len(dirs) == 1:
    axes = [axes]
for ax, dr in zip(axes, dirs):
    g = d[d["dir"] == dr]
    sess = sorted(g["session"].unique())
    for col, lab, color, fmt in [("macro_f1", "Macro-F1 (all seen)", "#1f5fb4", "-o"),
                                 ("base_f1", "base-F1 (retention)", "#3a9a4f", "--s"),
                                 ("novel_f1", "novel-F1 (new)", "#d17b0f", ":^")]:
        m = [g[g["session"] == s][col].mean() for s in sess]
        e = [g[g["session"] == s][col].std(ddof=1) for s in sess]
        ax.errorbar(sess, m, yerr=e, fmt=fmt, color=color, linewidth=2.2, capsize=4, label=lab)
    ax.set_xticks(sess)
    ax.set_xlabel("Incremental session (each adds new novel classes)", fontsize=11)
    ax.set_title(dr.replace("_", " "), fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.set_axisbelow(True); ax.legend(fontsize=10, loc="lower left")
axes[0].set_ylabel("F1", fontsize=12)
fig.suptitle("Multi-session FSCIL: performance across incremental sessions", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig("chart_forgetting_curve.png", dpi=170, bbox_inches="tight")
print("saved chart_forgetting_curve.png")
