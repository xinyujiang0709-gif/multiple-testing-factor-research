"""
Core computations for the multiple-testing study, kept separate from the
scripts that download data and print results so that they can be tested.

mt_01_factors.py and mt_02_tests.py import from here; nothing in this module
touches the network or the filesystem.
"""
import numpy as np
import pandas as pd
from scipy import stats

ANN = 252
EULER_GAMMA = 0.5772156649


# ------------------------------------------------------------------ strategy
def decile_long_short(factor, fwd, decile=0.1, min_valid=50):
    """
    Trade one factor as an equal-weighted decile long/short book, rebalanced
    daily, against next-day returns.

    factor : DataFrame, dates x stocks, known at the close of t
    fwd    : DataFrame, dates x stocks, return realised over t -> t+1

    Returns (strategy_return, one_way_turnover, rank_ic), each a Series indexed
    by the dates on which at least `min_valid` stocks had a factor value.
    """
    f = factor.where(np.isfinite(factor))
    valid = f.notna().sum(axis=1) >= min_valid
    fv = f[valid]
    fw = fwd.reindex(fv.index)

    rk = fv.rank(axis=1, pct=True)
    long_w = (rk >= 1 - decile).astype(float)
    short_w = (rk <= decile).astype(float)
    long_w = long_w.div(long_w.sum(axis=1).replace(0, np.nan), axis=0)
    short_w = short_w.div(short_w.sum(axis=1).replace(0, np.nan), axis=0)

    r = (long_w * fw).sum(axis=1, min_count=1) - (short_w * fw).sum(axis=1, min_count=1)

    net_w = long_w.fillna(0) - short_w.fillna(0)
    turnover = net_w.diff().abs().sum(axis=1) / 2.0

    ic = fv.corrwith(fw, axis=1, method='spearman')
    return r, turnover, ic


# --------------------------------------------------------------- performance
def sharpe_stats(X, ann=ANN):
    """
    Per-column Sharpe ratios for a T x N matrix of strategy returns.
    Returns (daily_sharpe, annualised_sharpe, t_statistic).
    """
    X = np.asarray(X, dtype=float)
    T = X.shape[0]
    sr_d = X.mean(0) / X.std(0, ddof=1)
    return sr_d, sr_d * np.sqrt(ann), sr_d * np.sqrt(T)


# ----------------------------------------------------------------- bootstrap
def circular_block_indices(T, block, rng):
    """
    Index set for one circular block bootstrap draw of length T. Blocks start
    anywhere and wrap past the end of the sample, so every observation has the
    same chance of being picked and serial dependence inside a block survives.
    """
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, n_blocks)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T


def bootstrap_null(X, B, block, rng, ann=ANN):
    """
    Resample the strategy panel with its mean removed, so the null of no skill
    holds by construction while the cross-sectional covariance is preserved.

    Returns (max_annualised_sharpe_per_draw, t_statistics_per_draw).
    """
    X = np.asarray(X, dtype=float)
    T, N = X.shape
    Xc = X - X.mean(0)
    max_sr = np.empty(B)
    boot_t = np.empty((B, N))
    for b in range(B):
        Xb = Xc[circular_block_indices(T, block, rng)]
        srb = Xb.mean(0) / Xb.std(0, ddof=1)
        max_sr[b] = (srb * np.sqrt(ann)).max()
        boot_t[b] = srb * np.sqrt(T)
    return max_sr, boot_t


# ------------------------------------------------------ deflated Sharpe ratio
def dsr_benchmark(sr_daily_all, n_trials):
    """
    Expected maximum daily Sharpe under the null given n_trials independent
    attempts (Bailey & Lopez de Prado). This is the bar the winner must clear.
    """
    V = np.var(np.asarray(sr_daily_all, dtype=float), ddof=1)
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    return np.sqrt(V) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe(returns, sr_daily, sr0, T):
    """Probability that the observed Sharpe exceeds sr0 once skew, kurtosis and
    sample length are accounted for."""
    r = np.asarray(returns, dtype=float)
    sk = stats.skew(r)
    ku = stats.kurtosis(r, fisher=False)
    num = (sr_daily - sr0) * np.sqrt(T - 1)
    den = np.sqrt(1 - sk * sr_daily + (ku - 1) / 4 * sr_daily ** 2)
    return stats.norm.cdf(num / den)


# ------------------------------------------------------------- Romano - Wolf
def romano_wolf(tstat, boot_t, alpha=0.05):
    """
    One-sided Romano-Wolf stepdown controlling the family-wise error rate.

    At each step the critical value is the (1-alpha) quantile of the maximum
    bootstrap t over the hypotheses still under test, so rejecting one does not
    spend the error budget of the rest.

    Returns (rejected_mask, final_critical_value, n_steps).
    """
    tstat = np.asarray(tstat, dtype=float)
    boot_t = np.asarray(boot_t, dtype=float)
    N = tstat.size
    active = np.ones(N, bool)
    rejected = np.zeros(N, bool)
    crit = np.nan
    steps = 0
    while active.any():
        crit = np.percentile(boot_t[:, active].max(axis=1), 100 * (1 - alpha))
        new = active & (tstat > crit)
        if not new.any():
            break
        rejected |= new
        active &= ~new
        steps += 1
    return rejected, crit, steps
