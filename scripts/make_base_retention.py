# -*- coding: utf-8 -*-
"""Base-class retention: base-F1 BEFORE vs AFTER learning all new attacks."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("per_seed_BaseRetention_Exp3.csv")
dirs = ["CIC_to_TON", "TON_to_CIC"]
DLAB = {"CIC_to_TON": "CIC → ToN", "TON_to_CIC": "ToN → CIC"}
BEF, AFT = "#9ec5e8", "#1f5fb4"

fig, ax = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(dirs)); w = 0.34
for k, (col, color, lab) in enumerate([("base_f1_before", BEF, "BEFORE new attacks (base only)"),
                                       ("base_f1_after", AFT, "AFTER all new attacks integrated")]):
    m = [d[d.experiment == dr][col].mean() for dr in dirs]
    e = [d[d.experiment == dr][col].std(ddof=1) for dr in dirs]
    bars = ax.bar(x + (k - 0.5) * w, m, w, yerr=e, capsize=5, color=color, label=lab)
    for b, v in zip(bars, m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=12, fontweight="bold")

# retention % annotation between the two bars
for i, dr in enumerate(dirs):
    g = d[d.experiment == dr]
    ret = g.retention_pct.mean()
    ax.annotate(f"retains {ret:.1f}%", xy=(x[i], 0.45), ha="center", fontsize=13,
                fontweight="bold", color="#2E7D32",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2E7D32", alpha=0.9))

ax.set_xticks(x); ax.set_xticklabels([DLAB[dr] for dr in dirs], fontsize=13)
ax.set_ylabel("base-class Macro-F1", fontsize=13)
ax.set_ylim(0, 1.22)
ax.set_title("Base-class retention: before vs after learning all new attacks  (8 seeds)",
             fontsize=13.5, fontweight="bold", pad=28)
ax.legend(fontsize=11, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.10), frameon=False)
ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("chart_base_retention.png", dpi=190, bbox_inches="tight")
print("saved chart_base_retention.png")
