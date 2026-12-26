# Multiple Testing and Backtest Overfitting in Factor Research

When you test many factors and keep the best one, its performance is biased upward by
the *selection* itself. This project measures how large that bias is, and applies two
corrections to ask how many apparent discoveries survive.

## Run

```bash
pip install -r requirements.txt
python mt_01_factors.py       # data + factor library + strategy returns  (~3 min)
python mt_02_tests.py         # bootstrap + DSR + Romano-Wolf             (~1 min)
python mt_04_costs_effN.py    # transaction costs + effective trial count (~5 min)
python mt_03_figure.py        # figures
```

The computations live in `mt_core.py`; the numbered scripts handle data, printing and
figures. Nothing in `mt_core.py` touches the network or the filesystem, which is what
makes it testable.

## Tests

```bash
pytest
```

23 tests, synthetic data only, no network, under two seconds. The one that matters is
`test_false_positive_rate_is_held_near_the_nominal_five_percent`: across 60 panels of
pure noise, Romano-Wolf flags something in **3%** of them while the naive one-sided
t-test flags something in **80%**. That gap is the result this project is about,
restated as an assertion that fails if the correction ever stops working.

The rest cover the backtest mechanics (a perfect signal must make money, last
week's return must not predict anything, a book that never changes must pay no
turnover) and the deflation (the bar rises with the number of trials, a Sharpe sitting
exactly on the bar scores 0.5).

## Design

**Universe** 170 S&P 500 constituents with full history, daily, 2011-01-03 to 2025-12-29
(3,770 trading days).

**Factor library** 91 candidates, built only from OHLCV by sweeping lookback windows over
momentum (with skip), short-horizon reversal, realised volatility, Amihud illiquidity,
dollar-volume trend, Parkinson range volatility, skewness, kurtosis, MAX effect,
price-to-moving-average, vol-of-vol, and market beta — each in both signs where the sign
is not theoretically pinned down. This mimics the real situation: a researcher generating
many plausible variants of a few ideas.

**Evaluation** Each factor is ranked cross-sectionally each day and traded as an
equal-weighted decile long/short portfolio against next-day returns (factor known at t,
return realised t+1, so no look-ahead).

## Results

| | |
|---|---|
| Best factor | `amihud_126` (126-day Amihud illiquidity) |
| Its annualised Sharpe | **0.84** |
| Its mean rank IC | 0.0056 |
| Naive one-sided p-value | 0.0006 |
| Candidates significant on a naive t-test | **22 of 91** |

**Selection bias.** A circular block bootstrap (21-day blocks, 2,000 replications) resamples
the *demeaned* return panel — imposing zero skill while preserving both autocorrelation and
the cross-correlation between strategies. The best of 91 zero-skill strategies still produces:

- `E[max Sharpe | no skill] = 0.50`
- 95th percentile = 0.72
- observed best = 0.84 → **Reality Check p = 0.011**, versus a naive 0.0006

So roughly 60% of the headline Sharpe is manufactured by the search itself.

**Deflated Sharpe Ratio** (Bailey & López de Prado 2014), which adjusts for the number of
trials, the dispersion of Sharpes across trials, and non-normal returns (skew 0.29,
kurtosis 5.71):

- benchmark `SR0` = 1.07 annualised — *above* the observed 0.84
- **DSR = 0.18** → the top factor **fails** at the 95% level

**Romano–Wolf stepdown** (one-sided, studentised, bootstrap max-t, FWER at 5%):

- critical value 2.77
- **3 of 91 survive**: `amihud_126`, `amihud_63`, `amihud_21`

**Transaction costs.** Daily rebalancing gives a median one-way turnover of 14.7%, an
implied holding period of 6.8 days. Charging costs against turnover reorders the ranking:

| factor | gross SR | break-even cost |
|---|---|---|
| `amihud_126` | 0.85 | 311 bps |
| `amihud_63` | 0.82 | 147 bps |
| `amihud_21` | 0.75 | 52 bps |
| `rev_3` | 0.71 | **5.4 bps** |
| `rev_10` | 0.65 | **9.2 bps** |

The short-horizon reversal factors look competitive gross and are economically dead net —
they are the highest-turnover signals in the library. Romano–Wolf survivors fall from 3 at
zero cost to 2 at 10 bps and 1 at 20 bps. Gross rank is not net rank.

**How many tests were really run?** The 91 candidates are heavily correlated by
construction, so treating them as 91 independent trials over-penalises. Applying the same
Marchenko–Pastur logic used on stock correlation matrices to the 91×91 *strategy*
correlation matrix (α = 91/3770, λ₊ = 1.33):

- **9 eigenvalues** sit above the noise bound → ~9 independent directions of variation
- participation ratio = 4.7
- the largest eigenvalue alone is 37.1, i.e. **41% of total variance** — one dominant
  common factor runs through the whole library

Recomputing the Deflated Sharpe Ratio with the effective rather than nominal trial count:

| assumed trials | SR₀ (annualised) | DSR |
|---|---|---|
| 91 (nominal) | 1.07 | 0.19 |
| 9 (MP signal count) | 0.65 | 0.78 |
| 5 (participation ratio) | 0.51 | 0.90 |

The top factor fails at 95% under *every* assumption about the trial count, which makes
the conclusion robust rather than an artefact of over-counting tests.

## Reading the result

The three survivors are the same signal at three lookbacks, so this is **one** discovery,
not three — a correlated cluster, not independent evidence. Romano–Wolf is what makes
this visible: it bootstraps the joint distribution of the test statistics, so correlated
factors do not each get charged the full multiple-testing penalty the way Bonferroni
would charge them.

DSR and Romano–Wolf disagree, and the disagreement is informative. DSR asks "is this
single Sharpe, chosen from 91 tries, better than what selection alone would give?" and
says no. Romano–Wolf asks "which hypotheses can I reject while holding the family-wise
error at 5%?" and keeps three. DSR is the harsher test here because the dispersion of
Sharpes across candidates is wide, which raises `SR0`, and because fat tails (kurtosis
5.71) inflate the variance of the Sharpe estimator.

## Known limitations

- **Survivorship bias.** The universe is *current* S&P 500 membership, so firms that
  delisted or were removed never enter. This biases returns upward.
- **Costs are modelled as a flat bps charge on turnover.** Real costs are
  state-dependent and scale with size; the illiquidity factor trades exactly the names
  where slippage is worst, so a flat charge probably flatters it.
- Equal-weighted deciles, no sector or beta neutralisation.
- Only the *number* of tests is corrected for, not the fact that the library itself was
  designed by a human who already knows which anomalies are published.

## References

- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio*, J. Portfolio Management
- Romano & Wolf (2005), *Stepwise Multiple Testing as Formalized Data Snooping*, Econometrica
- White (2000), *A Reality Check for Data Snooping*, Econometrica
- Politis & Romano (1994), *The Stationary Bootstrap*, JASA
- Amihud (2002), *Illiquidity and Stock Returns*, J. Financial Markets
