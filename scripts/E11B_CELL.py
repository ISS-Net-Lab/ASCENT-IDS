# ============ E11b: Base-class retention — BEFORE vs AFTER learning new attacks ============
# BEFORE = base-F1 right after benign pretrain + base meta-training (0 novel classes added).
# AFTER  = base-F1 after integrating ALL novel attacks (our reported retention).
# Also saves PER-CLASS before/after F1 -> shows WHICH base classes degrade (not uniform).
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score as _f1s

RETENTION_TAG = 'BaseRetention | Exp3'


def main_retention():
    print('\n' + '=' * 60)
    print('[' + RETENTION_TAG + '] base-class retention: BEFORE vs AFTER (both directions, '
          + str(len(SEEDS)) + ' seeds)')
    print('=' * 60)
    X_ton, y_ton = load_ton()
    X_cic, y_cic = load_cic(splits=('train', 'test'))
    X_ton_ben, X_ton_atk, y_ton_atk = split_benign_attack(X_ton, y_ton)
    X_cic_ben, X_cic_atk, y_cic_atk = split_benign_attack(X_cic, y_cic)
    X_ton_atk_tr, X_ton_atk_te, y_ton_atk_tr, y_ton_atk_te = safe_stratified_train_test_split(
        X_ton_atk, y_ton_atk, test_size=0.2, seed=42, tag='TON attack split')
    X_cic_atk_tr, X_cic_atk_te, y_cic_atk_tr, y_cic_atk_te = safe_stratified_train_test_split(
        X_cic_atk, y_cic_atk, test_size=0.2, seed=42, tag='CIC attack split')

    experiments = [
        ('CIC_to_TON', X_cic_ben, X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te,
         X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te),
        ('TON_to_CIC', X_ton_ben, X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te,
         X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te),
    ]

    rows, pcrows = [], []
    for seed in SEEDS:
        for exp in experiments:
            direction = exp[0]
            res = run_exp1_direction(*exp, seed=seed, replay_mode='proto_replay')
            meta = list(res.get('meta_classes') or [])
            nov = set(res.get('novel_classes') or [])
            # ---- AFTER: per-class F1 in full (base+novel) label space ----
            co = list(res['class_order'])
            yt = np.asarray(res['y_true']); pr = np.asarray(res['preds'])
            pf_after = _f1s(yt, pr, labels=list(range(len(co))), average=None, zero_division=0)
            present_after = set(np.unique(yt).tolist())
            base_idx = [i for i, c in enumerate(co) if c not in nov and i in present_after]
            base_after = float(np.mean([pf_after[i] for i in base_idx])) if base_idx else float('nan')
            base_before = float(res['base_f1_before'])
            rows.append({'exp_tag': RETENTION_TAG, 'experiment': direction, 'seed': seed,
                         'base_f1_before': round(base_before, 4), 'base_f1_after': round(base_after, 4),
                         'retention_pct': round(100.0 * base_after / base_before, 1) if base_before > 0 else float('nan'),
                         'drop': round(base_before - base_after, 4)})
            # ---- BEFORE: per-class F1 in base-only label space ----
            by = np.asarray(res['before_ytrue']); bp = np.asarray(res['before_preds'])
            bco = list(res['before_classes'])
            pf_before = _f1s(by, bp, labels=list(range(len(bco))), average=None, zero_division=0)
            present_before = set(np.unique(by).tolist())
            for c in meta:  # each base class: before vs after
                fb = float(pf_before[bco.index(c)]) if (c in bco and bco.index(c) in present_before) else float('nan')
                fa = float(pf_after[co.index(c)]) if (c in co and co.index(c) in present_after) else float('nan')
                pcrows.append({'exp_tag': RETENTION_TAG, 'experiment': direction, 'seed': seed, 'class': c,
                               'f1_before': round(fb, 4), 'f1_after': round(fa, 4), 'drop': round(fb - fa, 4)})
            print(f'  {direction}  S{seed}:  BEFORE {base_before:.4f}  ->  AFTER {base_after:.4f}  '
                  f'(retention {100.0 * base_after / base_before:.1f}%)')

    df = pd.DataFrame(rows)
    df.to_csv('per_seed_BaseRetention_Exp3.csv', index=False)
    pcdf = pd.DataFrame(pcrows)
    pcdf.to_csv('metrics_BaseRetention_perclass_Exp3.csv', index=False)

    print('\n===== OVERALL (mean over seeds) =====')
    for d in ['CIC_to_TON', 'TON_to_CIC']:
        g = df[df.experiment == d]
        print(f'  {d}:  BEFORE {g.base_f1_before.mean():.3f}  ->  AFTER {g.base_f1_after.mean():.3f}   '
              f'retention {g.retention_pct.mean():.1f}%   drop {g["drop"].mean():.3f}')

    print('\n===== WHICH CLASS DROPS MOST (mean over seeds, per direction) =====')
    for d in ['CIC_to_TON', 'TON_to_CIC']:
        g = pcdf[pcdf.experiment == d].groupby('class')[['f1_before', 'f1_after', 'drop']].mean()
        g = g.sort_values('drop', ascending=False)
        print(f'\n  --- {d} (base classes, biggest drop first) ---')
        for c, r in g.iterrows():
            print(f'    {c:20s} before {r.f1_before:.3f}  after {r.f1_after:.3f}  drop {r["drop"]:+.3f}')
    print('\n[SAVED] per_seed_BaseRetention_Exp3.csv  +  metrics_BaseRetention_perclass_Exp3.csv')


main_retention()
