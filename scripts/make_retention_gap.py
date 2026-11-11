# Retention gap (base-F1) between ANIL (frozen encoder) and MAML (full plasticity),
# at 10-shot vs 500-shot. Shows encoder drift / forgetting grows with adaptation data.
import numpy as np
import matplotlib.pyplot as plt

G = ['10-shot\nCIC → TON', '10-shot\nTON → CIC', '500-shot\nCIC → TON', '500-shot\nTON → CIC']
ANIL = ([0.8901, 0.9043, 0.9142, 0.9080], [0.0275, 0.0179, 0.0092, 0.0163])
MAML = ([0.8807, 0.8891, 0.7721, 0.7364], [0.0363, 0.0184, 0.0529, 0.0754])

x = np.arange(len(G)); w = 0.34
fig, ax = plt.subplots(figsize=(11.5, 5.8))
b1 = ax.bar(x - w/2, ANIL[0], w, yerr=ANIL[1], capsize=5, color='#1f5fb4',
            edgecolor='black', linewidth=0.6, label='ANIL (frozen encoder)')
b2 = ax.bar(x + w/2, MAML[0], w, yerr=MAML[1], capsize=5, color='#9aa5b1',
            edgecolor='black', linewidth=0.6, label='MAML (full plasticity)')
for bars, vals in [(b1, ANIL[0]), (b2, MAML[0])]:
    for r, v in zip(bars, vals):
        ax.text(r.get_x() + r.get_width()/2, v + 0.012, f'{v:.3f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

for i in range(len(G)):
    gap = ANIL[0][i] - MAML[0][i]
    big = gap > 0.05
    ax.text(x[i], max(ANIL[0][i], MAML[0][i]) + 0.045, f'gap +{gap:.3f}',
            ha='center', va='bottom', fontsize=13 if big else 11,
            fontweight='bold', color='#c0392b' if big else '#7f8c8d')

ax.axvline(1.5, color='gray', linestyle='--', alpha=0.6)
ax.text(0.5, 1.055, 'few data → no drift → tie', ha='center', fontsize=13, color='#5b5b5b')
ax.text(2.5, 1.055, 'more data → MAML forgets', ha='center', fontsize=13,
        color='#c0392b', fontweight='bold')

ax.set_xticks(x); ax.set_xticklabels(G, fontsize=12.5)
ax.set_ylim(0.55, 1.12)
ax.set_ylabel('base-F1  (old-class retention)', fontsize=13)
ax.set_title('Encoder drift grows with adaptation data  (Exp3)', fontsize=17, fontweight='bold', pad=14)
ax.legend(fontsize=13, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
ax.grid(axis='y', alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('chart_retention_gap.png', dpi=170, bbox_inches='tight')
print('saved chart_retention_gap.png')
for i, g in enumerate(G):
    print(' ', g.replace('\n', ' '), 'gap = +%.3f' % (ANIL[0][i] - MAML[0][i]))
