# -*- coding: utf-8 -*-
"""Per-direction aggregate full metrics for the 7 main-comparison methods."""
import pandas as pd, numpy as np

METHODS = [("ANIL  (ours)", "metrics_BASE_Exp3.csv"),
           ("ProtoNet / iCaRL", "metrics_ProtoNet-iCaRL_Exp3.csv"),
           ("MAML", "metrics_MAML_Exp3.csv"),
           ("RFS (BFS-NID)", "metrics_RFS_Exp3.csv"),
           ("EWC", "metrics_EWC_Exp3.csv"),
           ("LwF", "metrics_LwF_Exp3.csv"),
           ("Fine-tune", "metrics_FineTune_Exp3.csv")]

def fmt(v):
    v = float(v)
    if v >= 1e6: return f"{v/1e6:.2f}M"
    if v >= 1e3: return f"{v/1e3:.0f}K"
    return f"{v:.0f}"

def agg(d):
    # macro P/R/F1: per (seed) mean over classes, then mean over seeds
    per_seed = d.groupby("seed")[["precision", "recall", "f1"]].mean()
    P, R, F = per_seed["precision"].mean(), per_seed["recall"].mean(), per_seed["f1"].mean()
    TP, FP, FN, TN = d["TP"].sum(), d["FP"].sum(), d["FN"].sum(), d["TN"].sum()
    return P, R, F, TP, FP, FN, TN

rows = []
for name, f in METHODS:
    d = pd.read_csv(f)
    for dr in ["CIC_to_TON", "TON_to_CIC"]:
        sub = d[d["direction"] == dr]
        P, R, F, TP, FP, FN, TN = agg(sub)
        rows.append((name, dr, P, R, F, TP, FP, FN, TN))

out = pd.DataFrame(rows, columns=["method", "direction", "P", "R", "F1", "TP", "FP", "FN", "TN"])
out.to_csv("full_metrics_by_direction.csv", index=False)

# sanity: pooled BASE
db = pd.read_csv("metrics_BASE_Exp3.csv")
P, R, F, TP, FP, FN, TN = agg(db)
print("POOLED BASE check: P=%.3f R=%.3f F=%.3f TP=%s FP=%s TN=%s" % (P, R, F, fmt(TP), fmt(FP), fmt(TN)))
print()
for _, r in out.iterrows():
    print("%-18s %-11s P=%.3f R=%.3f F1=%.3f TP=%6s FP=%6s FN=%6s TN=%7s" %
          (r["method"], r["direction"], r["P"], r["R"], r["F1"],
           fmt(r["TP"]), fmt(r["FP"]), fmt(r["FN"]), fmt(r["TN"])))
