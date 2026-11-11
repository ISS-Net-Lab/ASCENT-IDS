# -*- coding: utf-8 -*-
"""
Corrected E4 encoder-plasticity figure (fixes prof's comment: x-axis is now a
single clean variable = number of unfrozen encoder blocks; ANIL/MAML are the
endpoints, noted in the title/caption, NOT mixed onto the axis).

Reads the summary CSV saved by E4_Base_exp3.ipynb:
    E4_Base_exp3_K<K>_results.csv
    cols: direction, plasticity_N, base_f1, base_f1_std, novel_f1, novel_f1_std, HM, HM_std
Usage: python make_e4_plasticity.py 10   (and 500)
"""
import sys, os
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = sys.argv[1] if len(sys.argv) > 1 else "10"
csv = "E4_Base_exp3_K%s_results.csv" % K
if not os.path.exists(csv):
    raise SystemExit("MISSING " + csv)
d = pd.read_csv(csv)
d["plasticity_N"] = d["plasticity_N"].astype(str)
order = [o for o in ["0", "1", "2", "all"] if o in set(d["plasticity_N"])]
xlab = ["0\n(frozen)" if o == "0" else o for o in order]
xi = list(range(len(order)))
dirs = sorted(d["direction"].unique())

metrics = [("base_f1", "base_f1_std", "Base-F1 (retention)", "#1f5fb4", "-o"),
           ("novel_f1", "novel_f1_std", "Novel-F1", "#3a9a4f", "-s"),
           ("HM", "HM_std", "Harmonic mean", "#d17b0f", "--^")]
fig, axes = plt.subplots(1, len(dirs), figsize=(6.3 * len(dirs), 5.0), sharey=True)
if len(dirs) == 1:
    axes = [axes]
for ax, dr in zip(axes, dirs):
    sub = d[d["direction"] == dr].set_index("plasticity_N")
    for mcol, scol, lab, color, fmt in metrics:
        m = [sub.loc[o, mcol] for o in order]
        s = [sub.loc[o, scol] for o in order]
        ax.errorbar(xi, m, yerr=s, fmt=fmt, color=color, linewidth=2.2, capsize=4, label=lab)
    ax.set_xticks(xi); ax.set_xticklabels(xlab, fontsize=11)
    ax.set_xlabel("Number of unfrozen encoder blocks", fontsize=12)
    ax.set_title(dr.replace("_", " "), fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.set_axisbelow(True); ax.legend(fontsize=10, loc="lower left")
axes[0].set_ylabel("Macro-F1", fontsize=12)
fig.suptitle("E4  Encoder-plasticity sweep  (%s-shot)     0 unfrozen = ANIL (frozen)  →  all = MAML (full fine-tune)"
             % K, fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout()
out = "chart_e4_plasticity_K%s.png" % K
fig.savefig(out, dpi=170, bbox_inches="tight")
print("saved", out)
