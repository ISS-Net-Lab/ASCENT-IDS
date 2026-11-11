# -*- coding: utf-8 -*-
"""
t-SNE of the frozen encoder's embeddings (E9 qualitative).
Reads tsne_emb.npz saved by E6_Base_exp3.ipynb (SAVE_TSNE_EMB=True):
    emb (N, ENC_DIM), y (N,), class_order (list)
Output: chart_tsne.png
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

if not os.path.exists("tsne_emb.npz"):
    raise SystemExit("MISSING tsne_emb.npz -> run E6_Base_exp3.ipynb with SAVE_TSNE_EMB=True, bring the file back.")

d = np.load("tsne_emb.npz", allow_pickle=True)
emb, y = d["emb"], d["y"]
classes = list(d["class_order"])
print("embeddings:", emb.shape, "| classes:", len(classes))

Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(emb)

present = sorted(set(int(v) for v in y))
cmap = plt.get_cmap("tab20", max(len(present), 1))
fig, ax = plt.subplots(figsize=(10, 8))
for k, ci in enumerate(present):
    m = (y == ci)
    name = classes[ci] if ci < len(classes) else str(ci)
    ax.scatter(Z[m, 0], Z[m, 1], s=8, color=cmap(k), label=name, alpha=0.6, linewidths=0)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title("t-SNE of frozen-encoder embeddings (test set)", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, markerscale=2, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.tight_layout()
fig.savefig("chart_tsne.png", dpi=170, bbox_inches="tight")
print("saved chart_tsne.png")
