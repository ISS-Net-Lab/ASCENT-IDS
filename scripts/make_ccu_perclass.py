# -*- coding: utf-8 -*-
"""CCU third-domain per-class F1 (CIC->ToN->CCU: retain ToN base, few-shot CCU novel)."""
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_C, NOVEL_C = "#1f5fb4", "#e07b00"
d = pd.read_csv("metrics_CCU-3dom_Exp.csv")
s = d[d["experiment"] == "CIC_ToN_to_CCU_proto_replay"]
pc = s.groupby(["class", "group"])["f1"].mean().reset_index()
# base first (desc), then novel (desc) so groups are visually separated
pc = pd.concat([pc[pc.group == "base"].sort_values("f1", ascending=True),
                pc[pc.group == "novel"].sort_values("f1", ascending=True)])
labels = [c.replace("CCU-", "") for c in pc["class"]]
colors = [BASE_C if g == "base" else NOVEL_C for g in pc["group"]]

fig, ax = plt.subplots(figsize=(10, 7))
y = np.arange(len(pc))
ax.barh(y, pc["f1"], color=colors)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=13)
for i, v in enumerate(pc["f1"]):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=11)
ax.set_xlim(0, 1.05); ax.set_xlabel("F1", fontsize=14)
ax.set_title("CCU third domain — per-class F1\n(CIC pretrain -> ToN base retained -> CCU novel few-shot, 8 seeds)",
             fontsize=14, fontweight="bold")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BASE_C, label="ToN base (retained)"),
                   Patch(color=NOVEL_C, label="CCU novel (K=10 few-shot)")],
          loc="lower right", fontsize=12, frameon=True)
ax.grid(axis="x", alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("chart_ccu_perclass_f1.png", dpi=200, bbox_inches="tight")
print("saved chart_ccu_perclass_f1.png")
