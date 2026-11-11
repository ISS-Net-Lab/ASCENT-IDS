# -*- coding: utf-8 -*-
"""Which base classes are most affected after learning all new attacks (base-class F1 after)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

z = np.load("preds_BASE_Exp3.npz", allow_pickle=True)
BASE = {"CIC_to_TON": ["botnet", "bruteforce-ftp", "bruteforce-ssh", "ddos-hoic", "ddos-loic-http",
                       "dos-goldeneye", "dos-hulk", "dos-slowloris", "webattack"],
        "TON_to_CIC": ["Backdoor", "DDoS", "DoS", "Injection", "Ransomware", "Scanning", "XSS"]}
DLAB = {"CIC_to_TON": "CIC → ToN  (base = CIC classes)", "TON_to_CIC": "ToN → CIC  (base = ToN classes)"}

def per_class(direction):
    base = [k.rsplit("__", 1)[0] for k in z.files if k.endswith("__ytrue") and direction in k]
    ref = [str(c) for c in z[base[0] + "__classes"]]
    yts, prs = [], []
    for b in base:
        if [str(c) for c in z[b + "__classes"]] == ref:
            yts.append(z[b + "__ytrue"]); prs.append(z[b + "__preds"])
    yt = np.concatenate(yts); pr = np.concatenate(prs)
    pf = f1_score(yt, pr, labels=list(range(len(ref))), average=None, zero_division=0)
    bs = set(BASE[direction])
    return sorted([(ref[i], pf[i]) for i in range(len(ref)) if ref[i] in bs], key=lambda x: x[1])

def color(f):
    return "#c0392b" if f < 0.75 else ("#e07b00" if f < 0.9 else "#3a9a4f")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
for ax, dr in zip(axes, ["CIC_to_TON", "TON_to_CIC"]):
    rows = per_class(dr)
    names = [c for c, _ in rows]; vals = [f for _, f in rows]
    y = np.arange(len(names))
    ax.barh(y, vals, color=[color(f) for f in vals])
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=12)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=11, fontweight="bold")
    ax.axvline(0.9, color="#999", ls=":", lw=1.2)
    ax.set_xlim(0, 1.08); ax.set_xlabel("base-class F1 (after all new attacks)", fontsize=12)
    ax.set_title(DLAB[dr], fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3); ax.set_axisbelow(True)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#3a9a4f", label="retained (>0.90)"),
                    Patch(color="#e07b00", label="partly affected (0.75–0.90)"),
                    Patch(color="#c0392b", label="most affected (<0.75)")],
           loc="lower center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Which base classes are affected by learning new attacks (8 seeds)\n"
             "Degradation concentrates in the DoS / DDoS / web-attack / injection family that overlaps with new attacks",
             fontsize=13, fontweight="bold", y=1.04)
fig.tight_layout(rect=[0, 0.04, 1, 1])
fig.savefig("chart_perclass_retention.png", dpi=190, bbox_inches="tight")
print("saved chart_perclass_retention.png")
