# ANIL vs RFS at the standard 10-shot budget (Exp3, fair few-shot: novel classes capped at K=10).
import numpy as np
import matplotlib.pyplot as plt

DIRS = ['CIC → TON', 'TON → CIC']
ANIL_M = [0.8806, 0.8856]; ANIL_S = [0.0206, 0.0087]
RFS_M = [0.7876, 0.8808];  RFS_S = [0.0291, 0.0135]
C_ANIL, C_RFS = '#1f5fb4', '#3a9a4f'

x = np.arange(len(DIRS)); w = 0.34
fig, ax = plt.subplots(figsize=(8.4, 5.6))
b1 = ax.bar(x - w/2, ANIL_M, w, yerr=ANIL_S, capsize=5, color=C_ANIL, edgecolor='black', linewidth=0.6, label='ANIL (ours)')
b2 = ax.bar(x + w/2, RFS_M, w, yerr=RFS_S, capsize=5, color=C_RFS, edgecolor='black', linewidth=0.6, label='RFS (baseline)')
for bars, ms in [(b1, ANIL_M), (b2, RFS_M)]:
    for b, v in zip(bars, ms):
        ax.text(b.get_x()+b.get_width()/2, v+0.012, f'{v:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
# win-margin annotations
for i in range(len(DIRS)):
    d = ANIL_M[i] - RFS_M[i]
    ax.text(x[i], max(ANIL_M[i], RFS_M[i]) + 0.055, f'ANIL +{d:.3f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#2e7d32')
ax.axhline(0.90, color='gray', linestyle=':', alpha=0.7)
ax.text(-0.45, 0.905, '90%', color='gray', fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(DIRS, fontsize=13)
ax.set_ylim(0.70, 0.97)
ax.set_ylabel('Macro-F1', fontsize=13)
ax.set_title('ANIL vs RFS at 10-shot  (Exp3, fair few-shot)', fontsize=15, fontweight='bold', pad=12)
ax.legend(fontsize=12, loc='lower right')
ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('chart_k10_anil_vs_rfs.png', dpi=170, bbox_inches='tight')
print('saved chart_k10_anil_vs_rfs.png')
