# -*- coding: utf-8 -*-
"""Why are some base classes affected? F1 vs support, colored by sibling-confusion.
Two mechanisms: (1) similar-sibling confusion (independent of support), (2) small support."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score

z = np.load("preds_BASE_Exp3.npz", allow_pickle=True)
BASE = {"CIC_to_TON": ["botnet", "bruteforce-ftp", "bruteforce-ssh", "ddos-hoic", "ddos-loic-http",
                       "dos-goldeneye", "dos-hulk", "dos-slowloris", "webattack"],
        "TON_to_CIC": ["Backdoor", "DDoS", "DoS", "Injection", "Ransomware", "Scanning", "XSS"]}
DLAB = {"CIC_to_TON": "CIC → ToN", "TON_to_CIC": "ToN → CIC"}

def stats(direction):
    base = [k.rsplit("__", 1)[0] for k in z.files if k.endswith("__ytrue") and direction in k]
    ref = [str(c) for c in z[base[0] + "__classes"]]
    yts, prs, ns = [], [], 0
    for b in base:
        if [str(c) for c in z[b + "__classes"]] == ref:
            yts.append(z[b + "__ytrue"]); prs.append(z[b + "__preds"]); ns += 1
    yt = np.concatenate(yts); pr = np.concatenate(prs)
    cm = confusion_matrix(yt, pr, labels=list(range(len(ref))))
    pf = f1_score(yt, pr, labels=list(range(len(ref))), average=None, zero_division=0)
    rows = []
    for c in BASE[direction]:
        i = ref.index(c); row = cm[i]; tot = row.sum()
        off = max([(j, row[j]) for j in range(len(ref)) if j != i], key=lambda x: x[1])
        rows.append((c, pf[i], tot / ns, 100 * off[1] / tot))  # name, F1, support, max-sibling-confusion%
    return rows

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, dr in zip(axes, ["CIC_to_TON", "TON_to_CIC"]):
    rows = stats(dr)
    for name, f, sup, conf in rows:
        col = "#c0392b" if conf >= 8 else ("#e07b00" if (conf >= 3 or sup < 1000) else "#3a9a4f")
        ax.scatter(sup, f, s=140, color=col, edgecolor="black", linewidth=0.6, zorder=3)
        ax.annotate(name, (sup, f), textcoords="offset points", xytext=(7, 5), fontsize=10)
    ax.set_xscale("log")
    ax.axhline(0.9, color="#999", ls=":", lw=1.2)
    ax.set_xlabel("class support  (test samples per seed, log)", fontsize=12)
    ax.set_ylabel("base-class F1 (after all new attacks)", fontsize=12)
    ax.set_ylim(0.55, 1.03)
    ax.set_title(DLAB[dr], fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.set_axisbelow(True)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#3a9a4f", label="retained (distinct + well-sampled)"),
                    Patch(color="#e07b00", label="small support (data-scarce, e.g. webattack 85)"),
                    Patch(color="#c0392b", label="sibling confusion (similar attacks, even with big support)")],
           loc="lower center", ncol=3, fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("Why some base classes are affected: two mechanisms, not one\n"
             "Sibling confusion (DoS↔DDoS↔Injection, dos-goldeneye↔hulk) is independent of support; "
             "webattack is just data-scarce",
             fontsize=12.5, fontweight="bold", y=1.05)
fig.tight_layout(rect=[0, 0.03, 1, 1])
fig.savefig("chart_forgetting_mechanism.png", dpi=190, bbox_inches="tight")
print("saved chart_forgetting_mechanism.png")
