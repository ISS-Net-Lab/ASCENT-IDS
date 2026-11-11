# ANIL vs MAML vs RFS at 10-shot (Exp3), both directions - overall Macro-F1 (E6 protocol).
import numpy as np
import matplotlib.pyplot as plt

DIRS = ['CIC → TON', 'TON → CIC']
M = {  # overall Macro-F1 at K=10, mean / std
    'ANIL (ours)': ([0.8806, 0.8856], [0.0206, 0.0087]),
    'MAML':        ([0.7876, 0.8278], [0.0324, 0.0114]),
    'RFS':         ([0.6244, 0.7620], [0.0294, 0.0721]),
}
COL = {'ANIL (ours)': '#1f5fb4', 'MAML': '#9aa5b1', 'RFS': '#c8ced6'}

x = np.arange(len(DIRS)); w = 0.26
fig, ax = plt.subplots(figsize=(9.2, 5.8))
for i, (name, (mu, sd)) in enumerate(M.items()):
    off = (i - 1) * w
    b = ax.bar(x + off, mu, w, yerr=sd, capsize=5, color=COL[name],
               edgecolor='black', linewidth=0.6, label=name)
    for r, v in zip(b, mu):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.018, f'{v:.3f}',
                ha='center', va='bottom', fontsize=13, fontweight='bold')

# gap vs best baseline, placed above the ANIL bar (no arrows -> no label collisions)
for j in range(len(DIRS)):
    anil = M['ANIL (ours)'][0][j]
    best_base = max(M['MAML'][0][j], M['RFS'][0][j])
    ax.text(x[j] - w, anil + 0.050, f'+{anil - best_base:.3f} vs best baseline',
            ha='center', va='bottom', fontsize=12, fontweight='bold', color='#2e7d32')

ax.set_xticks(x); ax.set_xticklabels(DIRS, fontsize=15)
ax.set_ylim(0.55, 1.00)
ax.set_ylabel('Macro-F1', fontsize=14)
ax.set_title('ANIL vs MAML vs RFS  —  10-shot (Exp3)', fontsize=17, fontweight='bold', pad=14)
ax.legend(fontsize=13, loc='upper right')
ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('chart_k10_3way_bar.png', dpi=170, bbox_inches='tight')
print('saved chart_k10_3way_bar.png')
