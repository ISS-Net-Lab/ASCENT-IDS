# -*- coding: utf-8 -*-
"""
E7 - Paired significance test (ANIL vs MAML, ANIL vs RFS), Exp3, K=10.

Reads the per-seed CSVs saved by the patched notebooks:
    per_seed_BASE_Exp3.csv   (ANIL, ours)
    per_seed_MAML_Exp3.csv
    per_seed_RFS_Exp3.csv
Each has columns: exp_tag, experiment, seed, macro_f1

For each direction it pairs the three methods by seed and runs:
  - paired t-test  (scipy.stats.ttest_rel)
  - Wilcoxon signed-rank (scipy.stats.wilcoxon)  [more robust for n=5]
Outputs a table to stdout and saves E7_significance.csv.

Run AFTER re-running Base_exp3 / MAML_exp3 / RFS_exp3 (they now save the CSVs).
"""
import re
import numpy as np
import pandas as pd

try:
    from scipy.stats import ttest_rel, wilcoxon
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

FILES = {
    'ANIL': 'per_seed_BASE_Exp3.csv',
    'MAML': 'per_seed_MAML_Exp3.csv',
    'RFS':  'per_seed_RFS_Exp3.csv',
}


def direction_of(exp):
    m = re.search(r'(CIC_to_TON|TON_to_CIC)', str(exp))
    return m.group(1) if m else str(exp)


def load(path):
    df = pd.read_csv(path)
    df['direction'] = df['experiment'].map(direction_of)
    df['seed'] = df['seed'].astype(str)
    return df


def main():
    data = {}
    for name, path in FILES.items():
        try:
            data[name] = load(path)
        except FileNotFoundError:
            print('MISSING: ' + path + '  -> re-run the corresponding notebook first.')
            return

    directions = sorted(set(data['ANIL']['direction']))
    rows = []
    for d in directions:
        # seed -> macro_f1 map per method, on this direction
        maps = {}
        for name in FILES:
            sub = data[name][data[name]['direction'] == d]
            maps[name] = dict(zip(sub['seed'], sub['macro_f1'].astype(float)))

        for base in ['MAML', 'RFS']:
            seeds = sorted(set(maps['ANIL']) & set(maps[base]))
            if len(seeds) < 2:
                print('  [' + d + '] ANIL vs ' + base + ': only ' + str(len(seeds))
                      + ' paired seeds, skipping.')
                continue
            a = np.array([maps['ANIL'][s] for s in seeds], dtype=float)
            b = np.array([maps[base][s] for s in seeds], dtype=float)
            diff = a - b
            row = {
                'direction': d,
                'comparison': 'ANIL vs ' + base,
                'n_seeds': len(seeds),
                'ANIL_mean': round(float(a.mean()), 4),
                (base + '_mean'): round(float(b.mean()), 4),
                'mean_diff': round(float(diff.mean()), 4),
            }
            if HAVE_SCIPY:
                t_stat, t_p = ttest_rel(a, b)
                # wilcoxon needs non-zero diffs; guard
                try:
                    w_stat, w_p = wilcoxon(a, b)
                except ValueError:
                    w_stat, w_p = float('nan'), float('nan')
                row['t_p'] = round(float(t_p), 4)
                row['wilcoxon_p'] = round(float(w_p), 4)
                row['sig_0.05'] = 'YES' if (t_p < 0.05) else 'no'
            else:
                # fallback: report Cohen's d only
                sd = diff.std(ddof=1) if len(diff) > 1 else 0.0
                row['cohens_d'] = round(float(diff.mean() / sd), 3) if sd > 0 else float('inf')
                row['note'] = 'install scipy for p-values'
            rows.append(row)

    out = pd.DataFrame(rows)
    print('\n' + '=' * 70)
    print('E7  PAIRED SIGNIFICANCE  (Exp3, K=10, per-seed)')
    print('=' * 70)
    print(out.to_string(index=False))
    out.to_csv('E7_significance.csv', index=False)
    print('\n[SAVED] E7_significance.csv')


if __name__ == '__main__':
    main()
