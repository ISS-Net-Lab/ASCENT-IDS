# Fair few-shot comparison: ANIL (Base_exp3) vs RFS, Macro-F1 vs K, both directions.
# Novel classes capped at K, old classes keep memory (matched budget).
import numpy as np
import matplotlib.pyplot as plt

K = [1, 5, 10, 15, 20]

ANIL = {
    'CIC_to_TON': ([0.6666, 0.8331, 0.8806, 0.8893, 0.8954], [0.0392, 0.0214, 0.0206, 0.0185, 0.0155]),
    'TON_to_CIC': ([0.6615, 0.8490, 0.8856, 0.9015, 0.9115], [0.0746, 0.0168, 0.0087, 0.0086, 0.0048]),
}
RFS = {
    'CIC_to_TON': ([0.6281, 0.7634, 0.7876, 0.7946, 0.8036], [0.0175, 0.0259, 0.0291, 0.0247, 0.0321]),
    'TON_to_CIC': ([0.6802, 0.8585, 0.8808, 0.8887, 0.8969], [0.0702, 0.0247, 0.0135, 0.0182, 0.0176]),
}
TITLES = {'CIC_to_TON': 'CIC → TON', 'TON_to_CIC': 'TON → CIC'}
C_ANIL, C_RFS = '#1f5fb4', '#3a9a4f'

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
for ax, d in zip(axes, ['CIC_to_TON', 'TON_to_CIC']):
    am, asd = ANIL[d]
    rm, rsd = RFS[d]
    ax.errorbar(K, am, yerr=asd, marker='o', linewidth=2.4, capsize=4, color=C_ANIL, label='ANIL (ours)')
    ax.errorbar(K, rm, yerr=rsd, marker='s', linewidth=2.4, capsize=4, linestyle='--', color=C_RFS, label='RFS (baseline)')
    # shade where ANIL >= RFS
    am_a, rm_a = np.array(am), np.array(rm)
    ax.fill_between(K, rm_a, am_a, where=(am_a >= rm_a), color=C_ANIL, alpha=0.10, interpolate=True)
    ax.axhline(0.90, color='gray', linestyle=':', alpha=0.6)
    ax.text(1.1, 0.905, '90%', color='gray', fontsize=9)
    ax.set_title(TITLES[d], fontsize=14, fontweight='bold')
    ax.set_xlabel('K  (labeled shots per novel class)', fontsize=12)
    ax.set_xticks(K)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=11, loc='lower right')
axes[0].set_ylabel('Macro-F1', fontsize=13)
fig.suptitle('Fair few-shot comparison (Exp3):  ANIL vs RFS  —  novel classes capped at K',
             fontsize=16, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig('chart_fewshot_anil_vs_rfs.png', dpi=160, bbox_inches='tight')
print('saved chart_fewshot_anil_vs_rfs.png')

# delta table print
print('\nANIL - RFS (Macro-F1):')
for d in ['CIC_to_TON', 'TON_to_CIC']:
    am, rm = np.array(ANIL[d][0]), np.array(RFS[d][0])
    print(' ', TITLES[d], ['%+.3f' % x for x in (am - rm)])
