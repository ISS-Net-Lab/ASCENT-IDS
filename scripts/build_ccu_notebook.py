# -*- coding: utf-8 -*-
"""Create CCU_3domain_exp.ipynb from NB15_3domain_exp.ipynb (swap NB15 -> CCU testbed)."""
import json

nb = json.load(open("NB15_3domain_exp.ipynb", encoding="utf-8"))

LOAD_CCU = '''
def load_ccu(exclude=None):
    """CCU self-generated testbed: per-class <name>.npy + <name>_label.npy in CCU_DIR.
    Same 480-dim uint8 flow-byte format as CIC/ToN/NB15."""
    if exclude is None:
        exclude = []
    exclude_lower = [e.lower() for e in exclude]
    xs, ys = [], []
    for fp in sorted(glob.glob(os.path.join(CCU_DIR, '*.npy'))):
        fname = os.path.basename(fp)
        low = fname.lower()
        if low in ('data.npy', 'label.npy'):
            continue
        if '_label' in low or low.endswith('label.npy'):
            continue
        label = fname[:-4]  # strip .npy
        if is_excluded_label(label, exclude_lower):
            continue
        label = canonical_label(label)
        x = np.load(fp).astype(np.float32)
        xs.append(x)
        ys.append(np.full(len(x), label))
    X, y = _stack_or_fail(xs, ys, 'CCU')
    print(f'CCU: {X.shape} classes={sorted(set(y))}')
    return X, y


'''

reps = [
    # ---- config ----
    ("NB15_DIR = '/mlsteam/data/New Data/NB15/feature_out_5/_MERGED_ALL_NPY'",
     "NB15_DIR = '/mlsteam/data/New Data/NB15/feature_out_5/_MERGED_ALL_NPY'\n"
     "# CCU self-generated testbed (CCU/NCKU). <<< SET THIS to the server path of the extracted testbed folder\n"
     "# (the folder that directly contains benign.npy, dnsFlood.npy, ... e.g. .../testbed/120_5_flows_delall)\n"
     "CCU_DIR = '/mlsteam/data/New Data/CCU_testbed/120_5_flows_delall'"),
    ("NB15_EXCLUDE = ['DoS', 'Analysis', 'Backdoor', 'Worms', 'Generic']",
     "NB15_EXCLUDE = ['DoS', 'Analysis', 'Backdoor', 'Worms', 'Generic']\n"
     "# CCU testbed is clean self-generated data -> keep all attack classes by default.\n"
     "CCU_EXCLUDE = []"),
    ("EXP_TAG = 'NB15-3dom | Exp'", "EXP_TAG = 'CCU-3dom | Exp'"),
    # inject load_ccu right before the loaders-OK print
    ("print('Data loaders OK.')", LOAD_CCU + "print('Data loaders OK.')"),
    # ---- main() ----
    ("X_nb, y_nb = load_nb15(exclude=NB15_EXCLUDE)", "X_nb, y_nb = load_ccu(exclude=CCU_EXCLUDE)"),
    ("y_nb_atk = np.array(['NB15-' + str(c) for c in y_nb_atk])",
     "y_nb_atk = np.array(['CCU-' + str(c) for c in y_nb_atk])"),
    ("tag='NB15 attack split'", "tag='CCU attack split'"),
    ("'CIC_ToN_to_NB15'", "'CIC_ToN_to_CCU'"),
    ("'CIC_NB15_to_ToN'", "'CIC_CCU_to_ToN'"),
    ("# NB15 = third domain (novel classes). Exclude DoS (overlaps Exploits, flow-based); prefix to avoid clash with ToN 'Backdoor'.",
     "# CCU testbed = third domain (novel classes). Prefixed 'CCU-' to avoid label clash with CIC/ToN."),
    ("# dir 1 (prof): meta ToN (base) -> few-shot NB15 (novel, DoS excluded)",
     "# dir 1 (prof): meta ToN (base) -> few-shot CCU (novel)"),
    ("# dir 2 (reverse): meta NB15 (base) -> few-shot ToN (novel)",
     "# dir 2 (reverse): meta CCU (base) -> few-shot ToN (novel)"),
]

applied = {a: 0 for a, _ in reps}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    for a, b in reps:
        if a in src:
            src = src.replace(a, b)
            applied[a] += 1
    c["source"] = [src]

json.dump(nb, open("CCU_3domain_exp.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("wrote CCU_3domain_exp.ipynb")
for a, n in applied.items():
    flag = "OK" if n else "!! NOT FOUND"
    print(f"  [{flag}] x{n}  {a[:60]}")
