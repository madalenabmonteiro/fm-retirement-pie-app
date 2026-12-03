"""Checks that backtest.py gives exactly the same numbers as the notebook's code.

The notebook cells (sections 4-9) are copied below verbatim and run on the same price
and rate data; the app's engine must match them. Run:  python -m pytest -q tests
Without internet it uses synthetic prices; with internet set LIVE=1 to use Yahoo/ECB.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest as bt  # noqa: E402


def synthetic():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-12-03", "2025-12-31")
    cols = ["VWRL.AS", "EUNA.DE", "XEON.DE", "V40A.DE", "V60A.DE"]
    mu = [0.0004, 0.0001, 0.00008, 0.0002, 0.0003]
    sd = [0.010, 0.003, 0.0002, 0.005, 0.007]
    px = pd.DataFrame({c: 100 * np.exp(np.cumsum(rng.normal(m, s, len(idx)))) for c, m, s in zip(cols, mu, sd)}, index=idx)
    px.loc[px.index < "2020-12-10", ["V40A.DE", "V60A.DE"]] = np.nan
    drop = rng.choice(len(idx), 60, replace=False)          # holidays on one exchange only
    px.iloc[drop[:30], 0] = np.nan
    px.iloc[drop[30:], 1] = np.nan
    rate = pd.Series(np.r_[np.full(300, -0.45), np.linspace(-0.55, 3.9, len(idx) - 300)],
                     index=idx)
    return px, rate


def notebook(prices, rate):
    BACKTEST_START, COMPARE_START, END = "2019-01-01", "2021-01-01", "2026-01-01"
    WEIGHTS = {"equity": 0.40, "bonds": 0.50, "cash": 0.10}
    TRADING_COST, DAYS_PER_YEAR = 0.0010, 252
    # ---- section 4
    prices = prices.rename(columns={'VWRL.AS': 'equity', 'EUNA.DE': 'bonds', 'XEON.DE': 'cash',
                                    'V40A.DE': 'V40A', 'V60A.DE': 'V60A'})
    prices_port = prices[['equity', 'bonds', 'cash']].dropna()
    prices_all = prices.dropna()
    # ---- section 5
    returns_port = (np.log(prices_port) - np.log(prices_port.shift(1))).loc[BACKTEST_START:]
    returns_all = (np.log(prices_all) - np.log(prices_all.shift(1))).loc[COMPARE_START:]
    # ---- section 6
    rf_port = rate.reindex(returns_port.index, method='ffill') / 100 / DAYS_PER_YEAR
    rf_all = rate.reindex(returns_all.index, method='ffill') / 100 / DAYS_PER_YEAR
    # ---- section 7
    df = returns_port[['equity', 'bonds', 'cash']].copy()
    simple = np.exp(df) - 1
    w_target = np.array([WEIGHTS['equity'], WEIGHTS['bonds'], WEIGHTS['cash']])
    dates = df.index.to_series()
    rebal_dates = dates.groupby([dates.index.year, dates.index.quarter]).max().values
    w = w_target.copy(); weights = []; turnover = []
    for i in range(len(df)):
        weights.append(w.copy())
        r = simple.iloc[i].values
        w = w * (1 + r) / np.dot(w, 1 + r)
        if df.index[i] in rebal_dates:
            turnover.append(np.abs(w_target - w).sum()); w = w_target.copy()
        else:
            turnover.append(0.0)
    df[['w_equity', 'w_bonds', 'w_cash']] = np.array(weights)
    df['turnover'] = turnover
    # ---- section 8
    df['strategy_rtn'] = np.log(1 + (df[['w_equity', 'w_bonds', 'w_cash']].values * simple.values).sum(axis=1))
    df['strategy_rtn_cum'] = df['strategy_rtn'].cumsum().apply(np.exp)
    growth = df[['equity', 'bonds', 'cash']].cumsum().apply(np.exp)
    df['bh_rtn_cum'] = np.dot(growth, w_target)
    df['tc'] = df['turnover'] * TRADING_COST
    df['strategy_rtn_cum_tc'] = (df['strategy_rtn'] - df['tc']).cumsum().apply(np.exp)
    start_port = prices_port.index[prices_port.index < BACKTEST_START][-1]
    cum = df[['bh_rtn_cum', 'strategy_rtn_cum', 'strategy_rtn_cum_tc']].copy()
    cum.loc[start_port] = 1.0
    cum = cum.sort_index()
    # ---- section 9
    ex_full = {
        'Strategy net': df['strategy_rtn'] - df['tc'],
        'Strategy gross': df['strategy_rtn'],
        'Buy-and-hold': np.log(cum['bh_rtn_cum']).diff().dropna(),
    }
    table_full = pd.DataFrame(index=['Ann. return', 'Ann. volatility', 'Sharpe ratio'], dtype=float)
    for col in ex_full:
        r = ex_full[col]; ex = r - rf_port.reindex(r.index)
        table_full.loc['Ann. return', col] = DAYS_PER_YEAR * r.mean()
        table_full.loc['Ann. volatility', col] = np.sqrt(DAYS_PER_YEAR) * r.std()
        table_full.loc['Sharpe ratio', col] = DAYS_PER_YEAR * ex.mean() / (np.sqrt(DAYS_PER_YEAR) * r.std())
    start_cmp = prices_all.index[prices_all.index < COMPARE_START][-1]
    cmp_dates = prices_all.loc[start_cmp:].index
    cum_cmp = pd.DataFrame(index=cmp_dates)
    cum_cmp['strategy_rtn_cum_tc'] = cum['strategy_rtn_cum_tc'].reindex(cmp_dates)
    cum_cmp['V40A'] = prices_all.loc[cmp_dates, 'V40A']
    cum_cmp['V60A'] = prices_all.loc[cmp_dates, 'V60A']
    cum_cmp = cum_cmp / cum_cmp.iloc[0]
    rets_cmp = np.log(cum_cmp).diff().dropna()
    rf_cmp = rf_all.reindex(rets_cmp.index)
    ROWS = ['Ann. return', 'Ann. volatility', 'Sharpe ratio', 'Beta', 'Alpha (ann.)', 'Information ratio']
    table = pd.DataFrame(index=ROWS, dtype=float)
    columns = {
        'Strategy vs V40A': (rets_cmp['strategy_rtn_cum_tc'], rets_cmp['V40A']),
        'Strategy vs V60A': (rets_cmp['strategy_rtn_cum_tc'], rets_cmp['V60A']),
        'V40A': (rets_cmp['V40A'], None), 'V60A': (rets_cmp['V60A'], None),
    }
    for col in columns:
        r, bench = columns[col]; ex = r - rf_cmp
        table.loc['Ann. return', col] = DAYS_PER_YEAR * r.mean()
        table.loc['Ann. volatility', col] = np.sqrt(DAYS_PER_YEAR) * r.std()
        table.loc['Sharpe ratio', col] = DAYS_PER_YEAR * ex.mean() / (np.sqrt(DAYS_PER_YEAR) * r.std())
        if bench is not None:
            ex_m = bench - rf_cmp
            beta = ex.cov(ex_m) / ex_m.var(); alpha = ex.mean() - beta * ex_m.mean()
            resid = ex - alpha - beta * ex_m
            table.loc['Beta', col] = beta
            table.loc['Alpha (ann.)', col] = DAYS_PER_YEAR * alpha
            table.loc['Information ratio', col] = DAYS_PER_YEAR * alpha / (np.sqrt(DAYS_PER_YEAR) * resid.std())
    return cum, table_full, table


def test_app_matches_notebook():
    if os.environ.get("LIVE"):
        prices, rate = bt.download_prices(), bt.download_rate()
    else:
        prices, rate = synthetic()
    nb_cum, nb_full, nb_cmp = notebook(prices.copy(), rate)

    pp, pa = bt.prepare_prices(prices.copy())
    res = bt.run_backtest(pp)
    full = bt.full_period_table(res, rate)
    _, cmp_tbl = bt.benchmark_comparison(res, pa, rate)

    pd.testing.assert_frame_equal(res.cum, nb_cum, check_freq=False, check_names=False)
    np.testing.assert_allclose(full.values, nb_full.values, rtol=1e-12)
    np.testing.assert_allclose(cmp_tbl.values, nb_cmp.values, rtol=1e-12, equal_nan=True)
    print(cmp_tbl.round(4))


if __name__ == "__main__":
    test_app_matches_notebook()
    print("OK: app engine == notebook")
