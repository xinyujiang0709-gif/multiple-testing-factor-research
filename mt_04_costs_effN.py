"""
Stage 4: two robustness extensions.
  (a) transaction-cost sensitivity and break-even cost per strategy
  (b) effective number of independent tests from the strategy correlation
      spectrum (Marchenko-Pastur bound + participation ratio), fed back into DSR
"""
import warnings, pickle
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats

rng = np.random.default_rng(7)
ANN, B, BLOCK, ALPHA = 252, 2000, 21, 0.05

d = pickle.load(open('mt_data.pkl', 'rb'))
R, TO = d['R'], d['TO'].fillna(0.0)
X, U = R.values, TO.values
T, N = X.shape
names = np.array(R.columns)


def romano_wolf(Xmat):
    """one-sided studentised stepdown, FWER at ALPHA. returns (n_rejected, names, crit)"""
    mu, sd = Xmat.mean(0), Xmat.std(0, ddof=1)
    t = mu / sd * np.sqrt(T)
    Xc = Xmat - mu
    nb = int(np.ceil(T / BLOCK))
    bt = np.empty((B, Xmat.shape[1]))
    for b in range(B):
        st = rng.integers(0, T, nb)
        idx = (st[:, None] + np.arange(BLOCK)[None, :]).ravel()[:T] % T
        Xb = Xc[idx]
        bt[b] = Xb.mean(0) / Xb.std(0, ddof=1) * np.sqrt(T)
    active = np.ones(Xmat.shape[1], bool)
    rej = np.zeros(Xmat.shape[1], bool)
    crit = np.nan
    while active.any():
        crit = np.percentile(bt[:, active].max(axis=1), 100 * (1 - ALPHA))
        new = active & (t > crit)
        if not new.any():
            break
        rej |= new
        active &= ~new
    return rej, crit, t


# ---------------- (a) transaction costs ----------------
print(f'turnover: median {np.median(U.mean(0)):.1%}/day, '
      f'implied holding period {1/np.median(U.mean(0)):.1f} days')

print('\n--- Cost sensitivity: annualised Sharpe of the gross-best factor ---')
gross_sr = X.mean(0) / X.std(0, ddof=1) * np.sqrt(ANN)
best_g = int(np.argmax(gross_sr))
print(f'{"cost (bps)":>11} | {"SR of "+names[best_g]:>22} | {"best SR overall":>15} | {"RW survivors":>12}')
surv_by_cost = {}
for bps in [0, 2, 5, 10, 20]:
    Xn = X - U * bps / 1e4
    sr = Xn.mean(0) / Xn.std(0, ddof=1) * np.sqrt(ANN)
    rej, _, _ = romano_wolf(Xn)
    surv_by_cost[bps] = (int(rej.sum()), list(names[rej]))
    print(f'{bps:>11} | {sr[best_g]:>22.3f} | {sr.max():>15.3f} | {int(rej.sum()):>12}')

# break-even cost per strategy: bps at which net Sharpe hits zero
# net mean = gross mean - turnover*bps/1e4  ->  bps* = mean/turnover * 1e4
mean_to = U.mean(0)
be = np.where(mean_to > 0, X.mean(0) / np.maximum(mean_to, 1e-12) * 1e4, np.nan)
print(f'\nbreak-even cost of gross-best ({names[best_g]}): {be[best_g]:.1f} bps round-trip')
top5 = np.argsort(-gross_sr)[:5]
print('break-even for the five best gross factors:')
for i in top5:
    print(f'   {names[i]:<16} gross SR {gross_sr[i]:5.2f}   break-even {be[i]:6.1f} bps')

# ---------------- (b) effective number of independent tests ----------------
C = np.corrcoef(X, rowvar=False)
ev = np.linalg.eigvalsh(C)[::-1]
alpha = N / T
lam_plus = (1 + np.sqrt(alpha)) ** 2
n_signal = int((ev > lam_plus).sum())
part_ratio = ev.sum() ** 2 / (ev ** 2).sum()

print(f'\n--- Effective number of independent tests ---')
print(f'  nominal tests N           : {N}')
print(f'  alpha = N/T               : {alpha:.4f}')
print(f'  Marchenko-Pastur bound    : {lam_plus:.3f}')
print(f'  eigenvalues above bound   : {n_signal}   <- independent directions of variation')
print(f'  participation ratio       : {part_ratio:.1f}')
print(f'  largest eigenvalue        : {ev[0]:.1f}  ({ev[0]/N:.0%} of total variance)')

# DSR recomputed with the effective, rather than nominal, trial count
gamma = 0.5772156649
sr_d = X.mean(0) / X.std(0, ddof=1)
V = sr_d.var(ddof=1)
rb = X[:, best_g]
sk, ku = stats.skew(rb), stats.kurtosis(rb, fisher=False)

print(f'\n  DSR under different assumed trial counts:')
for label, n_tr in [('nominal N', N), ('MP signal count', max(n_signal, 2)),
                    ('participation ratio', max(int(round(part_ratio)), 2))]:
    z1 = stats.norm.ppf(1 - 1.0 / n_tr)
    z2 = stats.norm.ppf(1 - 1.0 / (n_tr * np.e))
    sr0 = np.sqrt(V) * ((1 - gamma) * z1 + gamma * z2)
    num = (sr_d[best_g] - sr0) * np.sqrt(T - 1)
    den = np.sqrt(1 - sk * sr_d[best_g] + (ku - 1) / 4 * sr_d[best_g] ** 2)
    dsr = stats.norm.cdf(num / den)
    print(f'    {label:<22} N={n_tr:>3}  SR0={sr0*np.sqrt(ANN):5.2f}  DSR={dsr:.3f}'
          f'  {"PASS" if dsr > .95 else "fail"}')

pickle.dump({'surv_by_cost': surv_by_cost, 'be': be, 'gross_sr': gross_sr,
             'ev': ev, 'lam_plus': lam_plus, 'n_signal': n_signal,
             'part_ratio': part_ratio, 'names': names, 'best_g': best_g},
            open('mt_results2.pkl', 'wb'))
print('\nsaved mt_results2.pkl')
