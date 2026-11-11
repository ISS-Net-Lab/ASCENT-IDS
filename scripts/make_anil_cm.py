# -*- coding: utf-8 -*-
"""ANIL confusion matrices (both directions), 300 DPI. Row-% in EVERY cell.
Axis tick labels colored by base (blue) vs novel (orange)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix

z = np.load("preds_BASE_Exp3.npz", allow_pickle=True)
met = pd.read_csv("metrics_BASE_Exp3.csv")
BASE_C = "#1f5fb4"   # base-class axis label color
NOVEL_C = "#e07b00"  # novel-class axis label color

def group_map(direction):
    sub = met[met["direction"] == direction][["class", "group"]].drop_duplicates()
    return {str(c): g for c, g in zip(sub["class"], sub["group"])}

def data_for(direction):
    base = [k.rsplit("__", 1)[0] for k in z.files if k.endswith("__ytrue") and direction in k]
    ref = [str(c) for c in z[base[0] + "__classes"]]
    yts, prs = [], []
    for b in base:
        if [str(c) for c in z[b + "__classes"]] == ref:
            yts.append(z[b + "__ytrue"]); prs.append(z[b + "__preds"])
    yt = np.concatenate(yts); pr = np.concatenate(prs)
    cm = confusion_matrix(yt, pr, labels=list(range(len(ref))))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    return ref, cmn, len(yt)

for direction, short in [("CIC_to_TON", "cic_to_ton"), ("TON_to_CIC", "ton_to_cic")]:
    ref, cmn, n = data_for(direction)
    gm = group_map(direction)
    colors = [BASE_C if gm.get(c) == "base" else NOVEL_C for c in ref]

    fig, ax = plt.subplots(figsize=(13.5, 12))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ref))); ax.set_yticks(range(len(ref)))
    ax.set_xticklabels(ref, rotation=45, ha="right", fontsize=16)
    ax.set_yticklabels(ref, fontsize=16)
    for tick, c in zip(ax.get_xticklabels(), colors):
        tick.set_color(c); tick.set_fontweight("bold")
    for tick, c in zip(ax.get_yticklabels(), colors):
        tick.set_color(c); tick.set_fontweight("bold")
    # row-% in EVERY cell
    for i in range(len(ref)):
        for j in range(len(ref)):
            col = "white" if cmn[i, j] > 0.5 else ("#222222" if cmn[i, j] > 0.005 else "#b0b0b0")
            ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", fontsize=11, color=col)
    ax.set_xlabel("Predicted", fontsize=20)
    ax.set_ylabel("True", fontsize=20)
    ax.set_title(f"ANIL confusion matrix ({direction.replace('_', ' ')}, 8 seeds; cells = row-normalized %)",
                 fontsize=18, fontweight="bold", pad=16)
    ax.legend(handles=[Patch(color=BASE_C, label="base class (retained)"),
                       Patch(color=NOVEL_C, label="novel class (few-shot)")],
              loc="upper left", bbox_to_anchor=(1.18, 1.0), fontsize=14, frameon=True)
    cb = fig.colorbar(im, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=15)
    fig.tight_layout()
    out = f"cm_anil_{short}_300dpi.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved {out}  ({len(ref)} classes, {n} samples)")
