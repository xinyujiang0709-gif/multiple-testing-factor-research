"""
Stage 1: universe, data, factor library, long-short strategy returns.
Multiple Testing and Backtest Overfitting in Factor Research.
"""
import warnings, pickle
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, yfinance as yf, requests, io

START, END = '2010-01-01', '2025-12-31'
N_STOCKS = 200

# ---------- universe ----------
# NOTE: current S&P 500 membership -> survivorship bias. Documented as a known limitation.
hdr = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}
resp = requests.get('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies', headers=hdr, timeout=30)
tbl = pd.read_html(io.StringIO(resp.text))[0]
tickers = sorted(t.replace('.', '-') for t in tbl['Symbol'].tolist())[:N_STOCKS]
print(f'universe: {len(tickers)} tickers')

px = yf.download(tickers, start=START, end=END, progress=False, auto_adjust=True)
close = px['Close'].dropna(axis=1, thresh=int(0.95 * len(px)))
volume = px['Volume'][close.columns]
high, low = px['High'][close.columns], px['Low'][close.columns]
close = close.ffill()
print(f'panel: {close.shape[0]} days x {close.shape[1]} stocks, {close.index[0].date()} to {close.index[-1].date()}')

ret = close.pct_change()
dollar_vol = close * volume

# ---------- factor library ----------
factors = {}

def add(name, df):
    factors[name] = df

# momentum: cumulative return over k days, skipping most recent s
for k in [21, 42, 63, 126, 189, 252]:
    for s in [0, 5, 10, 21]:
        if s >= k:
            continue
        add(f'mom_{k}_{s}', close.shift(s) / close.shift(k) - 1)

# short-horizon reversal
for k in [1, 2, 3, 5, 10, 21]:
    add(f'rev_{k}', -(close / close.shift(k) - 1))

# realised volatility, both signs
for k in [10, 21, 42, 63, 126, 252]:
    v = ret.rolling(k).std()
    add(f'vol_{k}', v)
    add(f'ivol_{k}', -v)

# Amihud illiquidity
for k in [21, 63, 126]:
    a = (ret.abs() / dollar_vol.replace(0, np.nan)).rolling(k).mean()
    add(f'amihud_{k}', a)
    add(f'liq_{k}', -a)

# dollar-volume trend
for k in [21, 63, 126]:
    dv = dollar_vol.rolling(k).mean() / dollar_vol.rolling(252).mean()
    add(f'dvtrend_{k}', dv)
    add(f'dvtrend_neg_{k}', -dv)

# Parkinson high-low range volatility
hl = np.log(high / low) ** 2
for k in [21, 63, 126]:
    p = np.sqrt(hl.rolling(k).mean() / (4 * np.log(2)))
    add(f'park_{k}', p)
    add(f'park_neg_{k}', -p)

# return skewness / kurtosis
for k in [21, 63, 126]:
    sk = ret.rolling(k).skew()
    add(f'skew_{k}', sk)
    add(f'skew_neg_{k}', -sk)

for k in [21, 63]:
    ku = ret.rolling(k).kurt()
    add(f'kurt_{k}', ku)
    add(f'kurt_neg_{k}', -ku)

# MAX effect: largest daily return in window
for k in [21, 63]:
    mx = ret.rolling(k).max()
    add(f'max_{k}', mx)
    add(f'max_neg_{k}', -mx)

# price relative to moving average
for k in [21, 63, 126, 252]:
    pm = close / close.rolling(k).mean() - 1
    add(f'pma_{k}', pm)
    add(f'pma_neg_{k}', -pm)

# vol-of-vol
for k in [63, 126]:
    vv = ret.rolling(21).std().rolling(k).std()
    add(f'volvol_{k}', vv)
    add(f'volvol_neg_{k}', -vv)

# beta to equal-weighted market
mkt = ret.mean(axis=1)
for k in [63, 126, 252]:
    cov = ret.rolling(k).cov(mkt)
    beta = cov.div(mkt.rolling(k).var(), axis=0)
    add(f'beta_{k}', beta)
    add(f'beta_neg_{k}', -beta)

print(f'factor library: {len(factors)} candidates')

# ---------- strategy returns: decile long-short, daily rebalance ----------
fwd = ret.shift(-1)          # next-day return, no look-ahead in factor
DECILE = 0.1

strat_rets, ics, turns = {}, {}, {}
for name, f in factors.items():
    f = f.where(np.isfinite(f))
    valid = f.notna().sum(axis=1) >= 50
    fv = f[valid]
    fw = fwd.reindex(fv.index)

    rk = fv.rank(axis=1, pct=True)
    long_w = (rk >= 1 - DECILE).astype(float)
    short_w = (rk <= DECILE).astype(float)
    long_w = long_w.div(long_w.sum(axis=1).replace(0, np.nan), axis=0)
    short_w = short_w.div(short_w.sum(axis=1).replace(0, np.nan), axis=0)

    r = (long_w * fw).sum(axis=1, min_count=1) - (short_w * fw).sum(axis=1, min_count=1)
    strat_rets[name] = r

    # one-way turnover of the combined long/short book, per rebalance
    net_w = long_w.fillna(0) - short_w.fillna(0)
    turns[name] = net_w.diff().abs().sum(axis=1) / 2.0

    ic = fv.corrwith(fw, axis=1, method='spearman')
    ics[name] = ic

R = pd.DataFrame(strat_rets).dropna(how='all')
R = R.loc[R.index >= R.dropna().index[0]].dropna()
IC = pd.DataFrame(ics).reindex(R.index)
TO = pd.DataFrame(turns).reindex(R.index)

print(f'strategy return panel: {R.shape[0]} days x {R.shape[1]} strategies')
print(f'date range: {R.index[0].date()} to {R.index[-1].date()}')
print(f'median daily one-way turnover across strategies: {TO.mean().median():.1%}')

with open('mt_data.pkl', 'wb') as fh:
    pickle.dump({'R': R, 'IC': IC, 'TO': TO}, fh)
print('saved mt_data.pkl')
