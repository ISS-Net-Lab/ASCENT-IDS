# 3-way few-shot comparison (Exp3): ANIL vs MAML vs RFS, Macro-F1 vs K, both directions.
# RFS is under BFS-NID's own protocol (K samples per old class); ANIL is source-data-free.
import numpy as np
import matplotlib.pyplot as plt

K = [1, 5, 10, 15, 20]
DATA = {
    'CIC to TON': {
        'ANIL (ours)': ([0.6666, 0.8331, 0.8806, 0.8893, 0.8954], [0.0392, 0.0214, 0.0206, 0.0185, 0.0155]),
        'MAML':        ([0.6281, 0.7223, 0.7876, 0.8080, 0.8222], [0.0375, 0.0319, 0.0324, 0.0313, 0.0215]),
        'RFS':         ([0.5843, 0.5796, 0.6244, 0.6571, 0.6763], [0.0295, 0.0269, 0.0294, 0.0310, 0.0339]),
    },
    'TON to CIC': {
        'ANIL (ours)': ([0.6615, 0.8490, 0.8856, 0.9015, 0.9115], [0.0746, 0.0168, 0.0087, 0.0086, 0.0048]),
        'MAML':        ([0.6437, 0.7901, 0.8278, 0.8388, 0.8690], [0.0283, 0.0235, 0.0114, 0.0126, 0.0256]),
        'RFS':         ([0.6196, 0.7026, 0.7620, 0.7893, 0.8122], [0.0959, 0.0787, 0.0721, 0.0587, 0.0448]),
    },
}
STYLE = {'ANIL (ours)': ('#1f5fb4', 'o', '-'), 'MAML': ('#8c96a0', 's', '--'), 'RFS': ('#bcc3cb', '^', '--')}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
for ax, (d, series) in zip(axes, DATA.items()):
    for name, (m, s) in series.items():
        col, mk, ls = STYLE[name]
        lw = 3.2 if name.startswith('ANIL') else 2.0
        z = 3 if name.startswith('ANIL') else 2
        ax.errorbar(K, m, yerr=s, marker=mk, linestyle=ls, color=col, linewidth=lw,
                    capsize=4, label=name, zorder=z, markersize=7 if z==3 else 5)
    ax.axhline(0.90, color='red', linestyle=':', linewidth=1.4)
    ax.text(1.1, 0.905, '90%', color='red', fontsize=10)
    ax.set_title(d, fontsize=15, fontweight='bold')
    ax.set_xlabel('K  (labeled shots per novel class)', fontsize=12)
    ax.set_xticks(K)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=12, loc='lower right')
axes[0].set_ylabel('Macro-F1', fontsize=13)
fig.suptitle('Few-shot comparison (Exp3):  ANIL vs MAML vs RFS', fontsize=17, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig('chart_3way_fewshot.png', dpi=170, bbox_inches='tight')
print('saved chart_3way_fewshot.png')

# K=10 slice for the deck table
print('\nK=10 Macro-F1:')
for d, series in DATA.items():
    print(' ', d, {n: round(v[0][2], 3) for n, v in series.items()})
