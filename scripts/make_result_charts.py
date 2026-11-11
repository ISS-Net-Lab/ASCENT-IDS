# Method-comparison chart + master table for the FSCIL results (Macro-F1, mean +/- std, n=5).
# Numbers transcribed from the progress.pdf summary tables. RFS Exp3 == RFS Exp1 by
# construction (RFS uses no benign pretraining, so the exp3 benign-merge has no effect).
import numpy as np
import matplotlib.pyplot as plt

SETTINGS = ['Exp1\nCIC→TON', 'Exp1\nTON→CIC', 'Exp2\nMerged', 'Exp3\nCIC→TON', 'Exp3\nTON→CIC']
METHODS = ['BASE (ANIL)', 'MAML', 'RFS']
COLORS = {'BASE (ANIL)': '#1f5fb4', 'MAML': '#e08a1e', 'RFS': '#3a9a4f'}

MEAN = {
    'BASE (ANIL)': [0.909698, 0.899554, 0.947043, 0.913751, 0.919970],
    'MAML':        [0.826206, 0.884101, 0.940788, 0.835022, 0.890069],
    'RFS':         [0.849470, 0.932122, 0.988725, 0.849470, 0.932122],
}
STD = {
    'BASE (ANIL)': [0.007856, 0.007793, 0.004002, 0.004991, 0.005454],
    'MAML':        [0.024862, 0.026336, 0.013047, 0.023987, 0.013398],
    'RFS':         [0.025894, 0.005676, 0.001551, 0.025894, 0.005676],
}

# ---------- 1) grouped bar chart ----------
x = np.arange(len(SETTINGS))
w = 0.26
best_idx = [max(range(len(METHODS)), key=lambda i: MEAN[METHODS[i]][j]) for j in range(len(SETTINGS))]
fig, ax = plt.subplots(figsize=(13, 6.2))
for i, m in enumerate(METHODS):
    off = (i - 1) * w
    edgecols = ['#d4a017' if best_idx[j] == i else 'black' for j in range(len(SETTINGS))]
    lws = [2.6 if best_idx[j] == i else 0.6 for j in range(len(SETTINGS))]
    bars = ax.bar(x + off, MEAN[m], w, yerr=STD[m], capsize=4,
                  label=m, color=COLORS[m], edgecolor=edgecols, linewidth=lws)
    for b, v, s in zip(bars, MEAN[m], STD[m]):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.006, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(SETTINGS, fontsize=11)
ax.set_ylim(0.80, 1.02)
ax.set_ylabel('Macro-F1', fontsize=13)
ax.set_title('Macro-F1 by Method and Experiment  (mean ± std, n=5)   '
             '— gold edge = best per setting',
             fontsize=14.5, fontweight='bold', pad=12)
ax.legend(fontsize=12, loc='lower right', framealpha=0.95)
ax.grid(axis='y', alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig('chart_method_comparison.png', dpi=160, bbox_inches='tight')
print('saved chart_method_comparison.png')

# ---------- 2) master table ----------
col_labels = ['Method', 'Exp1 CIC→TON', 'Exp1 TON→CIC', 'Exp2 Merged', 'Exp3 CIC→TON', 'Exp3 TON→CIC']
best_per_col = [max(METHODS, key=lambda m: MEAN[m][j]) for j in range(len(SETTINGS))]

cell_text, cell_colours = [], []
for m in METHODS:
    row = [m]
    crow = ['#eaf1fb' if m == 'BASE (ANIL)' else 'white']
    for j in range(len(SETTINGS)):
        txt = f'{MEAN[m][j]:.4f} ± {STD[m][j]:.4f}'
        if best_per_col[j] == m:
            txt += '  ★'
        row.append(txt)
        crow.append('#fff4d6' if best_per_col[j] == m else ('#f3f7fd' if m == 'BASE (ANIL)' else 'white'))
    cell_text.append(row)
    cell_colours.append(crow)

figt, axt = plt.subplots(figsize=(13, 2.4))
axt.axis('off')
tbl = axt.table(cellText=cell_text, colLabels=col_labels, cellColours=cell_colours,
                cellLoc='center', loc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 1.9)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_text_props(fontweight='bold', color='white')
        cell.set_facecolor('#34495e')
    if c == 0 and r > 0:
        cell.set_text_props(fontweight='bold')
axt.set_title('Macro-F1 (mean ± std, n=5)   ★ = best per column',
              fontsize=14, fontweight='bold', pad=10)
figt.tight_layout()
figt.savefig('table_method_comparison.png', dpi=160, bbox_inches='tight')
print('saved table_method_comparison.png')

# ---------- 3) merge-benign ablation: Exp1 (source benign) vs Exp3 (merged benign) ----------
# Exp1 col index 0 = CIC->TON, 1 = TON->CIC ; Exp3 col index 3 = CIC->TON, 4 = TON->CIC
PAIRS = [('BASE (ANIL)', 'CIC→TON', 0, 3), ('BASE (ANIL)', 'TON→CIC', 1, 4),
         ('MAML', 'CIC→TON', 0, 3), ('MAML', 'TON→CIC', 1, 4),
         ('RFS', 'CIC→TON', 0, 3), ('RFS', 'TON→CIC', 1, 4)]
glabels = [f'{m.split()[0]}\n{d}' for (m, d, a, b) in PAIRS]
e1_m = [MEAN[m][a] for (m, d, a, b) in PAIRS]
e3_m = [MEAN[m][b] for (m, d, a, b) in PAIRS]
e1_s = [STD[m][a] for (m, d, a, b) in PAIRS]
e3_s = [STD[m][b] for (m, d, a, b) in PAIRS]

xp = np.arange(len(PAIRS))
wp = 0.38
fig2, ax2 = plt.subplots(figsize=(12.5, 6.2))
b1 = ax2.bar(xp - wp / 2, e1_m, wp, yerr=e1_s, capsize=4, label='Exp1 (source benign)',
             color='#b9c7da', edgecolor='black', linewidth=0.6)
b3 = ax2.bar(xp + wp / 2, e3_m, wp, yerr=e3_s, capsize=4, label='Exp3 (merged benign)',
             color='#1f5fb4', edgecolor='black', linewidth=0.6)
for i in range(len(PAIRS)):
    ax2.text(xp[i] - wp / 2, e1_m[i] + e1_s[i] + 0.006, f'{e1_m[i]:.3f}', ha='center', va='bottom', fontsize=8.5)
    ax2.text(xp[i] + wp / 2, e3_m[i] + e3_s[i] + 0.006, f'{e3_m[i]:.3f}', ha='center', va='bottom', fontsize=8.5)
    d = e3_m[i] - e1_m[i]
    top = max(e1_m[i] + e1_s[i], e3_m[i] + e3_s[i])
    if abs(d) < 1e-4:
        ax2.text(xp[i], top + 0.028, 'Δ 0\n(no benign\npretrain)', ha='center', va='bottom',
                 fontsize=8, color='gray')
    else:
        ax2.text(xp[i], top + 0.028, f'Δ +{d:.3f}', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color='#2e7d32')

ax2.set_xticks(xp)
ax2.set_xticklabels(glabels, fontsize=10.5)
ax2.set_ylim(0.80, 1.0)
ax2.set_ylabel('Macro-F1', fontsize=13)
ax2.set_title('Effect of Merging Benign for Pretraining  (Exp1 → Exp3)   Macro-F1, mean ± std, n=5',
              fontsize=14, fontweight='bold', pad=12)
ax2.legend(fontsize=11, loc='lower right', framealpha=0.95)
ax2.grid(axis='y', alpha=0.3)
ax2.set_axisbelow(True)
fig2.tight_layout()
fig2.savefig('chart_exp1_vs_exp3_benign.png', dpi=160, bbox_inches='tight')
print('saved chart_exp1_vs_exp3_benign.png')
