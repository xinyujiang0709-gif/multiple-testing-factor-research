"""Stage 3: the figures that carry the result."""
import warnings, pickle
warnings.filterwarnings('ignore')
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r = pickle.load(open('mt_results.pkl', 'rb'))
r2 = pickle.load(open('mt_results2.pkl', 'rb'))
sr_a, names, null = r['sr_a'], r['names'], r['max_sr_null']
best, naive, rej = r['best'], r['naive'], r['rejected']
ev, lam_plus, be, gross_sr = r2['ev'], r2['lam_plus'], r2['be'], r2['gross_sr']
N = len(sr_a)

fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.4))

# --- 1: null distribution of best-of-N Sharpe ---
a = ax[0]
a.hist(null, bins=60, color='#b7c9e2', edgecolor='white', linewidth=.4)
a.axvline(null.mean(), color='#1f4e79', lw=2, ls='--',
          label=f'E[max SR | no skill] = {null.mean():.2f}')
a.axvline(np.percentile(null, 95), color='#7a9cc6', lw=1.6, ls=':',
          label=f'95th pct = {np.percentile(null,95):.2f}')
a.axvline(sr_a[best], color='#c0392b', lw=2.4, label=f'observed best = {sr_a[best]:.2f}')
a.set_xlabel('annualised Sharpe of the best of 91 factors')
a.set_ylabel('bootstrap frequency')
a.set_title('Selection alone manufactures SR 0.50', fontsize=11, weight='bold')
a.legend(fontsize=8, frameon=False)
a.spines[['top', 'right']].set_visible(False)

# --- 2: discovery funnel ---
a = ax[1]
vals = [N, naive, int(rej.sum())]
bars = a.bar(['all\ncandidates', 'naive t-test\np<0.05', 'Romano-Wolf\nFWER 5%'], vals,
             color=['#d5dce6', '#7a9cc6', '#c0392b'], width=.6)
for b_, v in zip(bars, vals):
    a.text(b_.get_x() + b_.get_width() / 2, v + 1.5, str(v), ha='center', fontsize=12, weight='bold')
a.set_ylabel('number of factors')
a.set_title('22 "discoveries" collapse to 3', fontsize=11, weight='bold')
a.set_ylim(0, N * 1.15)
a.spines[['top', 'right']].set_visible(False)

# --- 3: strategy correlation spectrum vs MP bound ---
a = ax[2]
n_sig = int((ev > lam_plus).sum())
cols = ['#c0392b' if e > lam_plus else '#b7c9e2' for e in ev]
a.bar(range(1, len(ev) + 1), ev, color=cols, width=1.0)
a.axhline(lam_plus, color='#1f4e79', lw=1.8, ls='--',
          label=f'Marchenko-Pastur bound = {lam_plus:.2f}')
a.set_yscale('log')
a.set_xlabel('eigenvalue rank of the 91x91 strategy correlation matrix')
a.set_ylabel('eigenvalue (log scale)')
a.set_title(f'91 tests, only {n_sig} independent directions', fontsize=11, weight='bold')
a.legend(fontsize=8, frameon=False)
a.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('multiple_testing_result.png', dpi=160, bbox_inches='tight')
print('saved multiple_testing_result.png')

# --- second figure: cost sensitivity ---
fig2, a = plt.subplots(figsize=(7.2, 4.4))
top = np.argsort(-gross_sr)[:12]
y = np.arange(len(top))
a.barh(y, np.clip(be[top], 0, 350), color=['#c0392b' if b < 20 else '#7a9cc6' for b in be[top]])
a.set_yticks(y); a.set_yticklabels(names[top], fontsize=8)
a.invert_yaxis()
a.axvline(10, color='#1f4e79', lw=1.6, ls='--', label='10 bps round-trip')
a.set_xlabel('break-even transaction cost (bps round-trip)')
a.set_title('Gross rank is not net rank: several top factors die below 10 bps',
            fontsize=11, weight='bold')
a.legend(fontsize=8, frameon=False)
a.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('cost_sensitivity.png', dpi=160, bbox_inches='tight')
print('saved cost_sensitivity.png')
print(f'funnel {N} -> {naive} -> {int(rej.sum())}; MP signal directions {n_sig}')
