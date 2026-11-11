# -*- coding: utf-8 -*-
import pandas as pd
DIRS = ["CIC_to_TON", "TON_to_CIC"]
DLAB = {"CIC_to_TON": "CIC → ToN", "TON_to_CIC": "ToN → CIC"}

def per_dir(csv):
    d = pd.read_csv(csv)
    g = d.groupby("experiment")[["base_f1", "novel_f1", "macro_f1"]].mean()
    return {dr: (g.loc[dr, "base_f1"], g.loc[dr, "novel_f1"], g.loc[dr, "macro_f1"]) for dr in DIRS}

E2 = [("ANIL  (ours)", "per_seed_BASE_Exp3.csv"),
      ("ProtoNet / iCaRL-NME", "per_seed_ProtoNet-iCaRL_Exp3.csv"),
      ("EWC", "per_seed_EWC_Exp3.csv"),
      ("LwF", "per_seed_LwF_Exp3.csv"),
      ("Fine-tune", "per_seed_FineTune_Exp3.csv")]

E3 = [("Full method  (ANIL)", "per_seed_BASE_Exp3.csv"),
      ("− replay  (C2)", "per_seed_FineTune_Exp3.csv"),
      ("− cosine head  (C4)", "per_seed_Abl-noCosine_Exp3.csv"),
      ("− benign-merge  (C3)", "per_seed_Abl-noMerge_Exp3.csv")]

print("=== E2 per-direction (base / novel / macro) ===")
for name, f in E2:
    pd_ = per_dir(f)
    pooled = tuple((pd_[DIRS[0]][k] + pd_[DIRS[1]][k]) / 2 for k in range(3))
    print("%-22s pooled b%.3f n%.3f m%.3f" % (name, *pooled))
    for dr in DIRS:
        print("      %-11s b%.3f n%.3f m%.3f" % (DLAB[dr], *pd_[dr]))

print("\n=== E3 per-direction ===")
full = per_dir("per_seed_BASE_Exp3.csv")
for name, f in E3:
    pd_ = per_dir(f)
    for dr in DIRS:
        b, n, m = pd_[dr]
        dm = m - full[dr][2]
        dtxt = "—" if "Full" in name else "%+.3f" % dm
        print("%-20s %-11s b%.3f n%.3f m%.3f dMacro %s" % (name, DLAB[dr], b, n, m, dtxt))
