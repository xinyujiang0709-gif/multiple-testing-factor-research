"""
Tests for the multiple-testing machinery.

Synthetic data only: no network, no market data, runs in seconds. The tests
that matter are the ones aimed at the project's own claim, namely that the
corrections refuse to pick anything out of data with no signal in it.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mt_core import (ANN, bootstrap_null, circular_block_indices,
                     decile_long_short, deflated_sharpe, dsr_benchmark,
                     romano_wolf, sharpe_stats)


def _panel(T=300, N=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2020-01-01', periods=T)
    cols = [f's{i:03d}' for i in range(N)]
    return dates, cols, rng


# ------------------------------------------------------- decile long / short
def test_a_perfect_signal_makes_money():
    """If the factor is literally next day's return, the book must profit."""
    dates, cols, rng = _panel()
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    r, _, ic = decile_long_short(fwd.copy(), fwd, min_valid=10)
    assert r.mean() > 0
    assert ic.mean() > 0.9


def test_an_inverted_signal_loses_money():
    dates, cols, rng = _panel()
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    r, _, ic = decile_long_short(-fwd, fwd, min_valid=10)
    assert r.mean() < 0
    assert ic.mean() < -0.9


def test_a_random_factor_earns_nothing_on_average():
    dates, cols, rng = _panel(T=500, N=80, seed=4)
    factor = pd.DataFrame(rng.standard_normal((len(dates), len(cols))),
                          index=dates, columns=cols)
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    _, _, ic = decile_long_short(factor, fwd, min_valid=10)
    assert abs(ic.mean()) < 0.05


def test_yesterdays_factor_cannot_see_todays_return():
    """
    No look-ahead: the factor is ranked at t and paid the t -> t+1 return. Feed
    it the *previous* day's return as a signal and it must earn nothing.
    """
    dates, cols, rng = _panel(T=400, N=60, seed=9)
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    stale = fwd.shift(1)
    _, _, ic = decile_long_short(stale, fwd, min_valid=10)
    assert abs(ic.mean()) < 0.05


def test_a_frozen_factor_does_not_trade():
    """Turnover is only paid when the book actually changes."""
    dates, cols, rng = _panel(T=120, N=40, seed=2)
    row = rng.standard_normal(len(cols))
    factor = pd.DataFrame(np.tile(row, (len(dates), 1)), index=dates, columns=cols)
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    _, turnover, _ = decile_long_short(factor, fwd, min_valid=10)
    assert turnover.iloc[1:].abs().max() < 1e-12


def test_days_with_too_few_names_are_dropped():
    dates, cols, rng = _panel(T=50, N=30, seed=1)
    factor = pd.DataFrame(rng.standard_normal((len(dates), len(cols))),
                          index=dates, columns=cols)
    factor.iloc[:10, :] = np.nan              # thin the first ten days
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    r, _, _ = decile_long_short(factor, fwd, min_valid=20)
    assert len(r) == len(dates) - 10


def test_infinities_are_treated_as_missing():
    dates, cols, rng = _panel(T=40, N=30, seed=6)
    factor = pd.DataFrame(rng.standard_normal((len(dates), len(cols))),
                          index=dates, columns=cols)
    factor.iloc[:, 0] = np.inf
    fwd = pd.DataFrame(rng.standard_normal((len(dates), len(cols))) * 0.01,
                       index=dates, columns=cols)
    r, _, _ = decile_long_short(factor, fwd, min_valid=10)
    assert np.isfinite(r.dropna()).all()


# ---------------------------------------------------------------- Sharpe
def test_sharpe_matches_the_hand_computation():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((250, 5))
    sr_d, sr_a, t = sharpe_stats(X)
    np.testing.assert_allclose(sr_d, X.mean(0) / X.std(0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(sr_a, sr_d * np.sqrt(ANN), rtol=1e-12)
    np.testing.assert_allclose(t, sr_d * np.sqrt(250), rtol=1e-12)


def test_scaling_every_return_leaves_the_sharpe_alone():
    rng = np.random.default_rng(8)
    X = rng.standard_normal((200, 4))
    a, _, _ = sharpe_stats(X)
    b, _, _ = sharpe_stats(X * 37.0)
    np.testing.assert_allclose(a, b, rtol=1e-10)


# ------------------------------------------------------------- bootstrap
def test_block_draw_has_the_right_length_and_stays_in_range():
    rng = np.random.default_rng(0)
    idx = circular_block_indices(T=257, block=21, rng=rng)
    assert idx.shape == (257,)
    assert idx.min() >= 0 and idx.max() < 257


def test_blocks_wrap_around_the_end_of_the_sample():
    """
    Circular, not truncated: a block starting near the end must continue at the
    beginning, otherwise early observations are oversampled.
    """
    rng = np.random.default_rng(0)
    seen_wrap = False
    for _ in range(200):
        idx = circular_block_indices(T=100, block=21, rng=rng)
        d = np.diff(idx)
        if (d < -50).any():
            seen_wrap = True
            break
    assert seen_wrap


def test_blocks_keep_consecutive_days_together():
    rng = np.random.default_rng(1)
    idx = circular_block_indices(T=500, block=21, rng=rng)
    first = idx[:21]
    np.testing.assert_array_equal(first, (first[0] + np.arange(21)) % 500)


def test_the_bootstrap_null_really_has_no_skill_in_it():
    """The resampled panel is demeaned first, so the average t must sit at zero."""
    rng = np.random.default_rng(12)
    X = rng.standard_normal((400, 20)) * 0.01 + 0.002     # genuine positive drift
    _, boot_t = bootstrap_null(X, B=300, block=21, rng=rng)
    assert abs(boot_t.mean()) < 0.15


def test_selection_bias_exists_at_all():
    """
    The headline of the project: with no skill anywhere, the best of N still
    posts a visibly positive Sharpe purely because it was chosen.
    """
    rng = np.random.default_rng(21)
    X = rng.standard_normal((500, 50)) * 0.01
    max_sr, _ = bootstrap_null(X, B=300, block=21, rng=rng)
    assert max_sr.mean() > 0.3


def test_more_candidates_means_more_selection_bias():
    rng = np.random.default_rng(22)
    base = rng.standard_normal((500, 100)) * 0.01
    few, _ = bootstrap_null(base[:, :10], B=200, block=21,
                            rng=np.random.default_rng(1))
    many, _ = bootstrap_null(base, B=200, block=21,
                             rng=np.random.default_rng(1))
    assert many.mean() > few.mean()


# --------------------------------------------------- deflated Sharpe ratio
def test_the_bar_rises_as_you_test_more_ideas():
    """The whole point of the deflation: more trials, higher hurdle."""
    rng = np.random.default_rng(14)
    sr = rng.standard_normal(200) * 0.02
    bars = [dsr_benchmark(sr, n) for n in (5, 20, 100, 500)]
    assert all(b < c for b, c in zip(bars, bars[1:]))


def test_a_sharpe_sitting_exactly_on_the_bar_is_a_coin_flip():
    rng = np.random.default_rng(15)
    r = rng.standard_normal(1000) * 0.01
    sr0 = 0.05
    assert deflated_sharpe(r, sr0, sr0, len(r)) == pytest.approx(0.5, abs=1e-9)


def test_clearing_the_bar_by_more_scores_higher():
    rng = np.random.default_rng(16)
    r = rng.standard_normal(1000) * 0.01
    sr0 = 0.02
    assert deflated_sharpe(r, 0.10, sr0, len(r)) > deflated_sharpe(r, 0.04, sr0, len(r))


def test_a_longer_track_record_is_more_convincing():
    rng = np.random.default_rng(17)
    r = rng.standard_normal(4000) * 0.01
    short = deflated_sharpe(r[:250], 0.06, 0.02, 250)
    long = deflated_sharpe(r, 0.06, 0.02, 4000)
    assert long > short


# ------------------------------------------------------------ Romano - Wolf
def test_false_positive_rate_is_held_near_the_nominal_five_percent():
    """
    This is the test the project exists for, and it has to be run as a rate,
    not as a single draw: family-wise error is controlled *at* 5%, so one noise
    panel throwing up one discovery is the procedure working as designed.

    Across repeated panels of pure noise the Romano-Wolf rejection rate should
    sit near 5%, while the naive one-sided t-test at the same level finds
    something almost every time. That gap is the entire point of the study.
    """
    from scipy import stats as st
    n_rep = 60
    rw_hits = 0
    naive_hits = 0
    for s in range(n_rep):
        rng = np.random.default_rng(1000 + s)
        X = rng.standard_normal((300, 30)) * 0.01          # no signal anywhere
        _, _, tstat = sharpe_stats(X)
        _, boot_t = bootstrap_null(X, B=200, block=21,
                                   rng=np.random.default_rng(5000 + s))
        rejected, _, _ = romano_wolf(tstat, boot_t, alpha=0.05)
        rw_hits += bool(rejected.any())
        naive_hits += bool((tstat > st.norm.ppf(0.95)).any())

    assert rw_hits / n_rep <= 0.15, 'Romano-Wolf is letting noise through'
    assert naive_hits / n_rep > 0.50, 'the naive test should be fooled constantly'


def test_it_does_find_a_signal_that_is_genuinely_there():
    """The converse: a procedure that never rejects would also pass the above."""
    rng = np.random.default_rng(102)
    X = rng.standard_normal((600, 60)) * 0.01
    X[:, 7] += 0.004                       # one real edge, roughly 0.4 daily SR
    _, _, tstat = sharpe_stats(X)
    _, boot_t = bootstrap_null(X, B=500, block=21, rng=np.random.default_rng(103))
    rejected, _, _ = romano_wolf(tstat, boot_t, alpha=0.05)
    assert rejected[7]
    assert rejected.sum() == 1


def test_it_never_rejects_more_than_the_naive_test_would():
    """The correction can only ever take discoveries away, never add them."""
    from scipy import stats as st
    rng = np.random.default_rng(104)
    X = rng.standard_normal((400, 40)) * 0.01
    X[:, :3] += 0.003
    _, _, tstat = sharpe_stats(X)
    _, boot_t = bootstrap_null(X, B=300, block=21, rng=np.random.default_rng(105))
    rejected, _, _ = romano_wolf(tstat, boot_t, alpha=0.05)
    naive = tstat > st.norm.ppf(0.95)
    assert np.all(rejected <= naive)


def test_a_stricter_alpha_cannot_reject_more():
    rng = np.random.default_rng(106)
    X = rng.standard_normal((400, 40)) * 0.01
    X[:, :4] += 0.004
    _, _, tstat = sharpe_stats(X)
    _, boot_t = bootstrap_null(X, B=300, block=21, rng=np.random.default_rng(107))
    loose, _, _ = romano_wolf(tstat, boot_t, alpha=0.10)
    tight, _, _ = romano_wolf(tstat, boot_t, alpha=0.01)
    assert tight.sum() <= loose.sum()
    assert np.all(tight <= loose)
