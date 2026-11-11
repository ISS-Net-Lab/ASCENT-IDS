# -*- coding: utf-8 -*-
"""E8b — adaptation time & peak memory vs K (per novel class). Reads E8b_timing_vs_K.csv."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("E8b_timing_vs_K.csv")
Ks = sorted(d["K"].unique())
styles = {"ANIL (head only)": ("#1f5fb4", "-o"),
          "MAML (encoder+head)": ("#888888", "--s"),
          "RFS (LogReg refit)": ("#e07b00", ":^")}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# left: per-novel-class adaptation time (GPU methods only — RFS runs on CPU, not comparable)
for name, (col, fmt) in styles.items():
    if name.startswith("RFS"):
        continue
    g = d[d["method"] == name].sort_values("K")
    ax1.errorbar(g["K"], g["time_per_novel_class_s"] * 1000,
                 yerr=g["adapt_time_std"] / g["n_novel"] * 1000,
                 fmt=fmt, color=col, linewidth=2.2, capsize=4, label=name)
ax1.set_xticks(Ks); ax1.set_xlabel("K  (labeled shots per novel class)", fontsize=12)
ax1.set_ylabel("Adaptation time per novel class  (ms)", fontsize=12)
ax1.set_title("Adaptation time vs K", fontsize=13, fontweight="bold")
ax1.grid(True, alpha=0.3); ax1.set_axisbelow(True); ax1.legend(fontsize=10)

# right: peak GPU memory (ANIL / MAML)
for name, (col, fmt) in styles.items():
    g = d[d["method"] == name].sort_values("K")
    if g["peak_mem_MB"].notna().any():
        ax2.plot(g["K"], g["peak_mem_MB"], fmt, color=col, linewidth=2.2, label=name)
ax2.set_xticks(Ks); ax2.set_xlabel("K  (labeled shots per novel class)", fontsize=12)
ax2.set_ylabel("Peak GPU memory  (MB)", fontsize=12)
ax2.set_title("Peak memory vs K", fontsize=13, fontweight="bold")
ax2.grid(True, alpha=0.3); ax2.set_axisbelow(True); ax2.legend(fontsize=10)
fig.suptitle("E8 — Adaptation cost vs K (10 novel classes, 30 steps, 8 reps)",
             fontsize=14, fontweight="bold", y=1.02)
fig.text(0.5, -0.02, "RFS omitted: its classifier is a CPU logistic-regression refit — not comparable to GPU time / memory.",
         ha="center", fontsize=9.5, color="#666", style="italic")
fig.tight_layout()
fig.savefig("chart_e8b_timing.png", dpi=190, bbox_inches="tight")
print("saved chart_e8b_timing.png")
