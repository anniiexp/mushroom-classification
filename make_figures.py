import json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
R = json.load(open(f'{OUT}/results.json'))
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#bbbbbb',
                     'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.titlesize': 11,
                     'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})

def grid(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)

# Fig 1 pipeline
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
def box(x, y, w, h, title, sub, fc='#eef4fc', ec=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.2))
    ax.text(x + w/2, y + h*0.66, title, ha='center', va='center', fontsize=9.5, weight='bold', color=TXT)
    ax.text(x + w/2, y + h*0.30, sub, ha='center', va='center', fontsize=7.8, color=TXT2)
def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#888888', lw=1.2))
w, h, y = 1.55, 0.95, 1.9
xs = [0.05, 2.0, 3.95]
box(xs[0], y, w, h, 'Raw UCI data', '8,124 rows\n22 traits')
box(xs[1], y-0.05, w, h+0.1, 'Clean', 'drop veil-type\nstalk-root "?" kept as\n"missing" category')
box(xs[2], y, w, h, 'Split 70/30', 'stratified, seed 42')
arrow(xs[0]+w, y+h/2, xs[1], y+h/2); arrow(xs[1]+w, y+h/2, xs[2], y+h/2)
box(5.95, 2.1, 1.9, 0.9, 'Training set (5,686)', 'one-hot encode (116 cols)\n5-fold CV grid search')
box(5.95, 0.35, 1.9, 0.9, 'Test set (2,438)', 'held out, used once', fc='#fff3ec', ec=ORANGE)
arrow(xs[2]+w, y+h*0.65, 5.95, 2.55); arrow(xs[2]+w, y+h*0.35, 5.95, 0.8)
box(8.25, 2.1, 1.7, 0.9, 'Fit best models', 'Baseline, LR,\nlinear SVM, RBF SVM')
arrow(7.85, 2.55, 8.25, 2.55)
box(8.25, 0.35, 1.7, 0.9, 'Evaluate', 'accuracy, precision,\nrecall, F1, importance')
arrow(9.1, 2.1, 9.1, 1.25); arrow(7.85, 0.8, 8.25, 0.8)
ax.text(5.0, 0.15, 'Repeated for: all features  |  without odor  |  without odor and spore-print-color', ha='center', fontsize=8.3, color=TXT2, style='italic')
fig.savefig(f'{OUT}/fig1_pipeline.png'); plt.close(fig)

# Fig 2 odor
ct = pd.DataFrame(R['odor_crosstab']).T[['edible', 'poisonous']]
ct = ct.loc[ct.sum(1).sort_values().index]
fig, ax = plt.subplots(figsize=(7, 3.6))
yy = np.arange(len(ct))
ax.barh(yy, ct.edible, color=BLUE, height=0.62, label='Edible', edgecolor='white', lw=1)
ax.barh(yy, ct.poisonous, left=ct.edible, color=ORANGE, height=0.62, label='Poisonous', edgecolor='white', lw=1)
for i, (e, p) in enumerate(zip(ct.edible, ct.poisonous)):
    lab = f'{e:,} edible' if p == 0 else (f'{p:,} poisonous' if e == 0 else f'{e:,} edible / {p:,} poisonous')
    ax.text(e + p + 40, i, lab, va='center', fontsize=8.3, color=TXT)
ax.set_yticks(yy, ct.index); ax.set_xlabel('Number of mushrooms'); ax.set_xlim(0, 4900)
grid(ax); ax.legend(frameon=False, loc='lower right'); ax.set_title('Odor vs. class', loc='left')
fig.savefig(f'{OUT}/fig2_odor.png'); plt.close(fig)

# Fig 3 MI
mi = pd.Series(R['mutual_info_bits']).sort_values()
fig, ax = plt.subplots(figsize=(7, 5.2))
ax.barh(mi.index, mi.values, color=BLUE, height=0.62)
for i, v in enumerate(mi.values):
    ax.text(v + 0.008, i, f'{v:.3f}', va='center', fontsize=8, color=TXT)
ax.axvline(R['class_entropy_bits'], color=TXT2, ls='--', lw=1)
ax.text(R['class_entropy_bits'] - 0.01, 1, 'class entropy\n0.999 bits', ha='right', va='center', fontsize=8, color=TXT2)
ax.set_xlim(0, 1.05); ax.set_xlabel('Mutual information with class (bits)'); grid(ax)
ax.set_title('Information each trait carries about edibility', loc='left')
fig.savefig(f'{OUT}/fig3_mutual_info.png'); plt.close(fig)

# Fig 4 PCA
p = pd.read_csv(f'{OUT}/pca.csv'); rng = np.random.RandomState(0)
fig, ax = plt.subplots(figsize=(6.5, 5))
for c, col, lab in [(0, BLUE, 'Edible'), (1, ORANGE, 'Poisonous')]:
    s = p[p.cls == c]
    ax.scatter(s.pc1 + rng.normal(0, 0.03, len(s)), s.pc2 + rng.normal(0, 0.03, len(s)), s=8, alpha=0.35, color=col, label=lab, lw=0)
ax.set_xlabel(f'PC1 ({R["pca_var"][0]*100:.1f}% of variance)'); ax.set_ylabel(f'PC2 ({R["pca_var"][1]*100:.1f}% of variance)')
leg = ax.legend(frameon=False, markerscale=2.5)
for lh in leg.legend_handles: lh.set_alpha(1)
grid(ax, 'both'); ax.set_title('One-hot data projected on two principal components', loc='left')
fig.savefig(f'{OUT}/fig4_pca.png'); plt.close(fig)

# Fig 5 LR coefs
def coef_panel(ax, path, title):
    s = pd.read_csv(path, index_col=0).iloc[:, 0].sort_values()
    s = pd.concat([s.head(8), s.tail(8)])
    names = [n.replace('_', ' = ') for n in s.index]
    cols = [ORANGE if v > 0 else BLUE for v in s.values]
    ax.barh(range(len(s)), s.values, color=cols, height=0.62)
    ax.set_yticks(range(len(s)), names, fontsize=8.3); ax.axvline(0, color='#999999', lw=0.8)
    for i, v in enumerate(s.values):
        ax.text(v + (0.15 if v > 0 else -0.15), i, f'{v:+.2f}', va='center', ha='left' if v > 0 else 'right', fontsize=7.5, color=TXT)
    lim = max(abs(s.values)) * 1.3; ax.set_xlim(-lim, lim); grid(ax); ax.set_title(title, loc='left')
    ax.set_xlabel('Coefficient (change in log-odds of poisonous)')
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
coef_panel(axs[0], f'{OUT}/lr_coef_with_odor.csv', 'All features')
coef_panel(axs[1], f'{OUT}/lr_coef_without_odor.csv', 'Without odor')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=ORANGE, label='Toward poisonous'), Patch(color=BLUE, label='Toward edible')], loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f'{OUT}/fig5_lr_coefficients.png'); plt.close(fig)

# Fig 6 permutation importance LR
a = {k: v[0] for k, v in R['perm_with_Logistic Regression'].items()}
b = {k: v[0] for k, v in R['perm_without_Logistic Regression'].items()}
ea = {k: v[1] for k, v in R['perm_with_Logistic Regression'].items()}; eb = {k: v[1] for k, v in R['perm_without_Logistic Regression'].items()}
feats = sorted(set(a) | set(b), key=lambda f: max(a.get(f, 0), b.get(f, 0)), reverse=True)[:10][::-1]
fig, ax = plt.subplots(figsize=(7.5, 5))
yy = np.arange(len(feats)); hh = 0.36
va = [a.get(f, 0) * 100 for f in feats]; vb = [b.get(f, np.nan) * 100 if f != 'odor' else np.nan for f in feats]
ax.barh(yy + hh/2, va, height=hh, color=BLUE, label='All features', xerr=[ea.get(f, 0)*100 for f in feats], error_kw=dict(lw=0.8, ecolor='#555555'))
ax.barh(yy - hh/2, vb, height=hh, color=AQUA, label='Without odor', xerr=[eb.get(f, 0)*100 for f in feats], error_kw=dict(lw=0.8, ecolor='#555555'))
ax.text(0.3, yy[feats.index('odor')] - hh/2, 'removed', va='center', fontsize=7.5, color=TXT2, style='italic')
ax.set_yticks(yy, feats); ax.set_xlabel('Drop in test accuracy when shuffled (percentage points)'); grid(ax)
ax.legend(frameon=False, loc='lower right'); ax.set_title('Permutation importance, logistic regression', loc='left')
fig.savefig(f'{OUT}/fig6_permutation.png'); plt.close(fig)

# Fig 7 learning curves
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, key, title in [(axs[0], 'learning_curve', 'All features'), (axs[1], 'learning_curve_no_odor', 'Without odor')]:
    for m, col, mk, off in [('Logistic Regression', BLUE, 'o', 0.97), ('Linear SVM', ORANGE, 's', 1.0), ('RBF SVM', AQUA, '^', 1.03)]:
        d = R[key][m]; n = np.array([int(k) for k in d]); mu = np.array([v[0] for v in d.values()]) * 100; sd = np.array([v[1] for v in d.values()]) * 100
        ax.errorbar(n * off, mu, yerr=sd, color=col, marker=mk, ms=6, lw=2, capsize=3, label=m.replace('Logistic Regression', 'Logistic regression'))
    ax.set_xscale('log'); ax.set_xticks([20, 50, 100, 200, 500, 1000], ['20', '50', '100', '200', '500', '1,000'])
    ax.set_xlabel('Training mushrooms (log scale)'); ax.set_title(title, loc='left'); grid(ax, 'both'); ax.set_ylim(84, 100.5)
axs[0].set_ylabel('Test accuracy (%)'); axs[0].legend(frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig7_learning_curves.png'); plt.close(fig)
print('ok')
