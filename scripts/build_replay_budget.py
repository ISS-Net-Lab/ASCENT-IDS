# -*- coding: utf-8 -*-
"""E10 replay-budget ablation: sweep REPLAY_SYNTH_PER_CLASS (mu/sigma proto_replay), K fixed=10.
Built from E6_Base_exp3.ipynb."""
import json

nb = json.load(open("E6_Base_exp3.ipynb", encoding="utf-8"))

reps = [
    ("E6_KS = [10]",
     "E6_KS = [10]\nREPLAY_BUDGET_LIST = [8, 16, 32, 64, 96, 128, 192]  # synthetic replay features / old class (K fixed=10)"),
    ("E6_BASE_TAG = EXP_TAG",
     "E6_BASE_TAG = 'ReplayBudget | Exp3'  # override -> per_seed_ReplayBudget_Exp3.csv"),
    ("global K_SHOT, TARGET_SUPPORT_PER_CLASS, E6_K, EXP_TAG",
     "global K_SHOT, TARGET_SUPPORT_PER_CLASS, E6_K, EXP_TAG, REPLAY_SYNTH_PER_CLASS, GAUSS_REPLAY_PER_CLASS"),
    ("for K in E6_KS:", "for B in REPLAY_BUDGET_LIST:"),
    ("K_SHOT = K\n        TARGET_SUPPORT_PER_CLASS = K\n        E6_K = K",
     "REPLAY_SYNTH_PER_CLASS = B\n        GAUSS_REPLAY_PER_CLASS = B\n        K_SHOT = 10"),
    ("EXP_TAG = E6_BASE_TAG + ' K=' + str(K)", "EXP_TAG = E6_BASE_TAG + ' B=' + str(B)"),
    ("print('###  K = ' + str(K) + '-shot')", "print('###  replay budget B = ' + str(B) + ' synth/class')"),
    ("results[direction + '_K' + str(K) + '_S' + str(seed)] = res",
     "results[direction + '_B' + str(B) + '_S' + str(seed)] = res"),
    ("rest.rsplit('_K', 1)", "rest.rsplit('_B', 1)"),
    ("_rest.rsplit('_K', 1)", "_rest.rsplit('_B', 1)"),
    ("'K': int(_kpart)", "'budget': int(_kpart)"),
    ("'K': int(_kp)", "'budget': int(_kp)"),
    ("'direction': d, 'K': K,", "'direction': d, 'budget': K,"),
]

counts = {a: 0 for a, _ in reps}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    for a, b in reps:
        n = s.count(a)
        if n:
            s = s.replace(a, b)
            counts[a] += n
    c["source"] = [s]

json.dump(nb, open("E10_replay_budget_exp3.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote E10_replay_budget_exp3.ipynb")
for a, n in counts.items():
    print("  [%s] x%d  %r" % ("OK" if n else "!! NOT FOUND", n, a[:45]))
