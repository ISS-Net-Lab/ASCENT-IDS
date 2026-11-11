# -*- coding: utf-8 -*-
"""Patch E6_multisession_exp3.ipynb: CHUNK=1 (max sessions) + save per-class-per-session F1."""
import json

nb = json.load(open("E6_multisession_exp3.ipynb", encoding="utf-8"))

A_OLD = "MULTISESSION_CHUNK = 2   # novel classes added per incremental session"
A_NEW = "MULTISESSION_CHUNK = 1   # novel classes added per incremental session (1 = max sessions, standard FSCIL)"

B_OLD = "_msrows = []\n    for _key, _m in results.items():"
B_NEW = "_msrows = []; _mspc = []\n    for _key, _m in results.items():"

C_OLD = ("'novel_f1': float(np.mean([_pf[i] for i in _ni])) if _ni else float('nan')})\n"
         "    pd.DataFrame(_msrows).to_csv('multisession_' + _tagf + '.csv', index=False)")
C_NEW = ("'novel_f1': float(np.mean([_pf[i] for i in _ni])) if _ni else float('nan')})\n"
         "            for _ci, _cname in enumerate(_co):\n"
         "                if _ci in _pres:\n"
         "                    _mspc.append({'exp_tag': EXP_TAG, 'experiment': _expname, 'seed': _seed,\n"
         "                                  'session': _sr['session'], 'n_novel_seen': _sr['n_novel_seen'],\n"
         "                                  'class': _cname, 'group': ('novel' if _cname in _nov else 'base'),\n"
         "                                  'f1': round(float(_pf[_ci]), 4)})\n"
         "    pd.DataFrame(_msrows).to_csv('multisession_' + _tagf + '.csv', index=False)\n"
         "    pd.DataFrame(_mspc).to_csv('multisession_perclass_' + _tagf + '.csv', index=False)")

reps = [A_OLD, A_NEW, B_OLD, B_NEW, C_OLD, C_NEW]
counts = {}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    for old, new in [(A_OLD, A_NEW), (B_OLD, B_NEW), (C_OLD, C_NEW)]:
        if old in s:
            s = s.replace(old, new)
            counts[old[:30]] = counts.get(old[:30], 0) + 1
    c["source"] = [s]

json.dump(nb, open("E6_multisession_exp3.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched E6_multisession_exp3.ipynb")
for k in [A_OLD, B_OLD, C_OLD]:
    print("  [%s] %s" % ("OK" if counts.get(k[:30]) else "!! NOT FOUND", k[:45]))
