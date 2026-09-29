"""
Stage 2: selection bias quantification + multiple-testing corrections.
  (a) Reality-Check style block bootstrap of the best-of-N Sharpe under the null
  (b) Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
  (c) Romano-Wolf stepdown controlling family-wise error rate
"""
import warnings, pickle
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats

rng = np.random.default_rng(7)
ANN = 252
B = 2000          # bootstrap replications
BLOCK = 21        # circular block length (days)
ALPHA = 0.05

d = pickle.load(open('mt_data.pkl', 'rb'))
R, IC = d['R'], d['IC']
X = R.values
T, N = X.shape
names = np.array(R.columns)
print(f'{T} days x {N} candidate strategies, {R.index[0].date()} to {R.index[-1].date()}')

# ---------- observed performance ----------
mu, sd = X.mean(0), X.std(0, ddof=1)
sr_d = mu / sd                      # per-day Sharpe
sr_a = sr_d * np.sqrt(ANN)          # annualised
tstat = sr_d * np.sqrt(T)

best = int(np.argmax(sr_a))
print(f'\nbest factor      : {names[best]}')
print(f'  annualised SR  : {sr_a[best]:.3f}')
print(f'  mean rank IC   : {IC[names[best]].mean():.4f}')
print(f'  t-statistic    : {tstat[best]:.2f}   (naive p = {1 - stats.norm.cdf(tstat[best]):.2e})')
print(f'\nSR distribution across {N} candidates:')
print(f'  max {sr_a.max():.3f} | 95th {np.percentile(sr_a,95):.3f} | median {np.median(sr_a):.3f} | min {sr_a.min():.3f}')
print(f'  candidates with naive p<0.05 (one-sided): {(tstat > stats.norm.ppf(0.95)).sum()} of {N}')

# ---------- circular block bootstrap under the null ----------
Xc = X - mu                          # impose H0: zero mean, keep covariance structure
n_blocks = int(np.ceil(T / BLOCK))
max_sr_null = np.empty(B)
boot_t = np.empty((B, N))

for b in range(B):
    starts = rng.integers(0, T, n_blocks)
    idx = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:T] % T
    Xb = Xc[idx]
    m, s = Xb.mean(0), Xb.std(0, ddof=1)
    srb = m / s
    max_sr_null[b] = (srb * np.sqrt(ANN)).max()
    boot_t[b] = srb * np.sqrt(T)

p_rc = (max_sr_null >= sr_a[best]).mean()
print(f'\n--- Selection bias: null distribution of best-of-{N} annualised SR ---')
print(f'  E[max SR | no skill]  : {max_sr_null.mean():.3f}')
print(f'  95th pct              : {np.percentile(max_sr_null, 95):.3f}')
print(f'  observed best SR      : {sr_a[best]:.3f}')
print(f'  Reality Check p-value : {p_rc:.3f}')

single = 1 - stats.norm.cdf(tstat[best])
print(f'  naive single-test p   : {single:.2e}  ->  inflation factor {p_rc/max(single,1e-12):.0f}x')

# ---------- Deflated Sharpe Ratio ----------
V = sr_d.var(ddof=1)
gamma = 0.5772156649
z1 = stats.norm.ppf(1 - 1.0 / N)
z2 = stats.norm.ppf(1 - 1.0 / (N * np.e))
sr0 = np.sqrt(V) * ((1 - gamma) * z1 + gamma * z2)

rb = X[:, best]
sk = stats.skew(rb)
ku = stats.kurtosis(rb, fisher=False)
num = (sr_d[best] - sr0) * np.sqrt(T - 1)
den = np.sqrt(1 - sk * sr_d[best] + (ku - 1) / 4 * sr_d[best] ** 2)
dsr = stats.norm.cdf(num / den)

print(f'\n--- Deflated Sharpe Ratio (Bailey & Lopez de Prado) ---')
print(f'  benchmark SR0 (daily) : {sr0:.5f}   -> annualised {sr0*np.sqrt(ANN):.3f}')
print(f'  best SR (daily)       : {sr_d[best]:.5f}  -> annualised {sr_a[best]:.3f}')
print(f'  return skew / kurt    : {sk:.2f} / {ku:.2f}')
print(f'  DSR                   : {dsr:.4f}   ({"PASSES" if dsr > 0.95 else "FAILS"} at 95%)')

# ---------- Romano-Wolf stepdown (one-sided, FWER control) ----------
boot_tc = boot_t                      # already centred (built from demeaned data)
active = np.ones(N, bool)
rejected = np.zeros(N, bool)
order = np.argsort(-tstat)
steps = 0

while True:
    if not active.any():
        break
    crit = np.percentile(boot_tc[:, active].max(axis=1), 100 * (1 - ALPHA))
    new = active & (tstat > crit)
    if not new.any():
        break
    rejected |= new
    active &= ~new
    steps += 1

print(f'\n--- Romano-Wolf stepdown, FWER controlled at {ALPHA:.0%} ---')
print(f'  final critical value  : {crit:.3f}')
print(f'  stepdown iterations   : {steps}')
print(f'  SURVIVORS             : {rejected.sum()} of {N}')
if rejected.any():
    for i in np.argsort(-tstat)[:rejected.sum()]:
        print(f'      {names[i]:<16} SR={sr_a[i]:.3f}  t={tstat[i]:.2f}')

naive = int((tstat > stats.norm.ppf(0.95)).sum())
print(f'\n=== HEADLINE ===')
print(f'  {naive} of {N} candidates look significant on a naive one-sided t-test at 5%')
print(f'  {rejected.sum()} of {N} survive Romano-Wolf FWER control at 5%')
print(f'  best-of-N SR of {sr_a[best]:.2f} vs {max_sr_null.mean():.2f} expected from pure selection bias')

pickle.dump({'sr_a': sr_a, 'tstat': tstat, 'names': names, 'max_sr_null': max_sr_null,
             'best': best, 'dsr': dsr, 'sr0': sr0, 'p_rc': p_rc,
             'rejected': rejected, 'naive': naive, 'crit': crit}, open('mt_results.pkl', 'wb'))
