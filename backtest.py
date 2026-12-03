"""
Backtest engine for the Global Retirement Portfolio (2270 Financial Modeling, Group M).

Every calculation here mirrors the group's Colab notebook (FM_Group_Prospectus.ipynb):
  * daily dividend-adjusted closes from Yahoo Finance (yfinance, auto_adjust=True), EUR listings
  * only days on which all relevant ETFs traded (dropna on the common calendar)
  * daily log returns; portfolio return = weighted sum of simple returns, stored as a log return
  * weights held each day are those decided at the previous close (no look-ahead)
  * rebalancing at the close of the last trading day of each period (quarter by default)
  * turnover = sum of |target - drifted| weights; cost = turnover x TRADING_COST, deducted that day
  * risk-free: EONIA until 30 Sep 2019, EUR STR from 1 Oct 2019 (ECB Data API), annual % / 100 / 252
  * annualisation: mean x 252, std x sqrt(252); beta = cov(ex, ex_b) / var(ex_b) (not annualised)
  * alpha = 252 x (mean(ex) - beta x mean(ex_b)); IR = annual alpha / annualised residual std

With the default parameters the app reproduces the notebook's numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Parameters (identical to section 2 of the notebook)
# --------------------------------------------------------------------------------------
TICKERS = {"equity": "VWRL.AS", "bonds": "EUNA.DE", "cash": "XEON.DE"}
BENCHMARKS = {"V40A": "V40A.DE", "V60A": "V60A.DE"}
WEIGHTS = {"equity": 0.40, "bonds": 0.50, "cash": 0.10}

BACKTEST_START = "2019-01-01"
COMPARE_START = "2021-01-01"
END = "2026-01-01"            # data up to 31 Dec 2025
DOWNLOAD_START = "2018-12-01"
TRADING_COST = 0.0010
DAYS_PER_YEAR = 252

ASSETS = ["equity", "bonds", "cash"]
ASSET_INFO = {
    "equity": {"ticker": "VWRL", "yahoo": "VWRL.AS", "name": "Vanguard FTSE All-World UCITS ETF (Dist)",
               "short": "Global Equity", "isin": "IE00B3RBWM25", "ter": 0.0014},
    "bonds": {"ticker": "AGGH", "yahoo": "EUNA.DE", "name": "iShares Core Global Aggregate Bond UCITS ETF EUR Hedged (Acc)",
              "short": "Global Bonds", "isin": "IE00BDBRDM35", "ter": 0.0010},
    "cash": {"ticker": "XEON", "yahoo": "XEON.DE", "name": "Xtrackers II EUR Overnight Rate Swap UCITS ETF 1C",
             "short": "EUR Cash", "isin": "LU0290358497", "ter": 0.0010},
}
BENCH_INFO = {
    "V40A": {"name": "Vanguard LifeStrategy 40% Equity UCITS ETF (Acc)", "ter": 0.0025, "role": "Primary benchmark"},
    "V60A": {"name": "Vanguard LifeStrategy 60% Equity UCITS ETF (Acc)", "ter": 0.0025, "role": "Secondary benchmark"},
}

REBAL_FREQS = ["Monthly", "Quarterly", "Semi-annual", "Annual", "Never (buy-and-hold)"]

ECB_EONIA = "https://data-api.ecb.europa.eu/service/data/EON/D.EONIA_TO.RATE?format=csvdata"
ECB_ESTR = "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata"

SNAPSHOT_DIR = Path(__file__).parent / "data"


# --------------------------------------------------------------------------------------
# Data (sections 3, 4 and 6 of the notebook)
# --------------------------------------------------------------------------------------
def download_prices(retries: int = 3) -> pd.DataFrame:
    """Same call as the notebook (auto_adjust=True, Close), done ticker by ticker with retries
    so that one failed Yahoo request does not leave a column empty."""
    import time

    import yfinance as yf

    cols = {}
    for ticker in list(TICKERS.values()) + list(BENCHMARKS.values()):
        for attempt in range(retries):
            try:
                data = yf.download(ticker, start=DOWNLOAD_START, end=END, auto_adjust=True,
                                   progress=False)["Close"]
                if isinstance(data, pd.DataFrame):
                    data = data.iloc[:, 0]
                data = data.dropna()
                if len(data) > 100:
                    cols[ticker] = data
                    break
            except Exception:
                pass
            time.sleep(2 * (attempt + 1))
        if ticker not in cols:
            raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")
    prices = pd.DataFrame(cols).sort_index()
    prices.columns.name = "Ticker"
    return prices


def download_rate() -> pd.Series:
    data_eonia = pd.read_csv(ECB_EONIA, index_col="TIME_PERIOD", parse_dates=True)["OBS_VALUE"]
    data_estr = pd.read_csv(ECB_ESTR, index_col="TIME_PERIOD", parse_dates=True)["OBS_VALUE"]
    rate = pd.concat([data_eonia[:"2019-09-30"], data_estr["2019-10-01":]]).sort_index()
    rate.index = pd.to_datetime(rate.index)
    return rate


def load_snapshot() -> tuple[pd.DataFrame, pd.Series]:
    prices = pd.read_csv(SNAPSHOT_DIR / "prices.csv", index_col=0, parse_dates=True)
    rate = pd.read_csv(SNAPSHOT_DIR / "rate.csv", index_col=0, parse_dates=True).iloc[:, 0]
    missing = [t for t in list(TICKERS.values()) + list(BENCHMARKS.values())
               if t not in prices or prices[t].notna().sum() < 100]
    if missing:
        raise RuntimeError(f"Snapshot incomplete: {missing}")
    return prices, rate


def prepare_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = prices.rename(columns={"VWRL.AS": "equity", "EUNA.DE": "bonds", "XEON.DE": "cash",
                                    "V40A.DE": "V40A", "V60A.DE": "V60A"})
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"
    prices_port = prices[["equity", "bonds", "cash"]].dropna()
    prices_all = prices[["equity", "bonds", "cash", "V40A", "V60A"]].dropna()
    return prices_port, prices_all


# --------------------------------------------------------------------------------------
# Backtest (sections 5, 7 and 8 of the notebook)
# --------------------------------------------------------------------------------------
def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Last available trading day of each period, taken from the data itself."""
    dates = index.to_series()
    if freq == "Monthly":
        keys = [dates.index.year, dates.index.month]
    elif freq == "Quarterly":
        keys = [dates.index.year, dates.index.quarter]
    elif freq == "Semi-annual":
        keys = [dates.index.year, (dates.index.month - 1) // 6]
    elif freq == "Annual":
        keys = [dates.index.year]
    else:
        return np.array([], dtype="datetime64[ns]")
    return dates.groupby(keys).max().values


@dataclass
class Backtest:
    df: pd.DataFrame          # daily: log returns, weights, turnover, strategy returns, costs
    cum: pd.DataFrame         # cumulative value (starts at 1): bh, gross, net
    rebal_dates: np.ndarray
    start: pd.Timestamp
    end: pd.Timestamp
    weights: dict = field(default_factory=dict)
    cost: float = TRADING_COST
    freq: str = "Quarterly"


def run_backtest(prices_port: pd.DataFrame, weights: dict = WEIGHTS, start: str = BACKTEST_START,
                 end: str = END, cost: float = TRADING_COST, freq: str = "Quarterly") -> Backtest:
    returns_port = (np.log(prices_port) - np.log(prices_port.shift(1))).loc[start:]
    returns_port = returns_port[returns_port.index < pd.Timestamp(end)]

    df = returns_port[["equity", "bonds", "cash"]].copy()
    simple = np.exp(df) - 1
    w_target = np.array([weights["equity"], weights["bonds"], weights["cash"]], dtype=float)

    rebal = rebalance_dates(df.index, freq)
    rebal_set = set(pd.to_datetime(rebal))

    w = w_target.copy()
    held, turnover = [], []
    sim = simple.values
    for i, d in enumerate(df.index):
        held.append(w.copy())                       # weights decided at the previous close
        r = sim[i]
        w = w * (1 + r) / np.dot(w, 1 + r)          # drift with the day's returns
        if d in rebal_set:
            turnover.append(np.abs(w_target - w).sum())
            w = w_target.copy()
        else:
            turnover.append(0.0)

    df[["w_equity", "w_bonds", "w_cash"]] = np.array(held)
    df["turnover"] = turnover

    df["strategy_rtn"] = np.log(1 + (df[["w_equity", "w_bonds", "w_cash"]].values * simple.values).sum(axis=1))
    df["strategy_rtn_cum"] = df["strategy_rtn"].cumsum().apply(np.exp)
    growth = df[["equity", "bonds", "cash"]].cumsum().apply(np.exp)
    df["bh_rtn_cum"] = np.dot(growth, w_target)
    df["tc"] = df["turnover"] * cost
    df["strategy_rtn_cum_tc"] = (df["strategy_rtn"] - df["tc"]).cumsum().apply(np.exp)

    start_port = prices_port.index[prices_port.index < pd.Timestamp(start)][-1]
    cum = df[["bh_rtn_cum", "strategy_rtn_cum", "strategy_rtn_cum_tc"]].copy()
    cum.loc[start_port] = 1.0
    cum = cum.sort_index()

    return Backtest(df=df, cum=cum, rebal_dates=rebal, start=start_port, end=df.index[-1],
                    weights=dict(weights), cost=cost, freq=freq)


# --------------------------------------------------------------------------------------
# Performance measures (section 9 of the notebook)
# --------------------------------------------------------------------------------------
def _rf_for(rate: pd.Series, index: pd.Index) -> pd.Series:
    return rate.reindex(index, method="ffill") / 100 / DAYS_PER_YEAR


def full_period_table(bt: Backtest, rate: pd.Series) -> pd.DataFrame:
    rf_port = _rf_for(rate, bt.df.index)
    series = {
        "Strategy net": bt.df["strategy_rtn"] - bt.df["tc"],
        "Strategy gross": bt.df["strategy_rtn"],
        "Buy-and-hold": np.log(bt.cum["bh_rtn_cum"]).diff().dropna(),
    }
    table = pd.DataFrame(index=["Ann. return", "Ann. volatility", "Sharpe ratio"], dtype=float)
    for col, r in series.items():
        ex = r - rf_port.reindex(r.index)
        table.loc["Ann. return", col] = DAYS_PER_YEAR * r.mean()
        table.loc["Ann. volatility", col] = np.sqrt(DAYS_PER_YEAR) * r.std()
        table.loc["Sharpe ratio", col] = DAYS_PER_YEAR * ex.mean() / (np.sqrt(DAYS_PER_YEAR) * r.std())
    return table


def benchmark_comparison(bt: Backtest, prices_all: pd.DataFrame, rate: pd.Series,
                         compare_start: str = COMPARE_START, use_net: bool = True):
    """Cumulative series (start = 1) and the comparison table vs V40A / V60A."""
    cmp_start = max(pd.Timestamp(compare_start), bt.cum.index[1])
    pa = prices_all[prices_all.index <= bt.end]
    start_cmp = pa.index[pa.index < cmp_start][-1]
    if start_cmp < bt.start:
        start_cmp = pa.index[pa.index >= bt.start][0]
    cmp_dates = pa.loc[start_cmp:].index

    col = "strategy_rtn_cum_tc" if use_net else "strategy_rtn_cum"
    cum_cmp = pd.DataFrame(index=cmp_dates)
    cum_cmp["Strategy"] = bt.cum[col].reindex(cmp_dates)
    cum_cmp["V40A"] = pa.loc[cmp_dates, "V40A"]
    cum_cmp["V60A"] = pa.loc[cmp_dates, "V60A"]
    cum_cmp = cum_cmp / cum_cmp.iloc[0]

    rets = np.log(cum_cmp).diff().dropna()
    rf = _rf_for(rate, rets.index)

    rows = ["Ann. return", "Ann. volatility", "Sharpe ratio", "Beta", "Alpha (ann.)", "Information ratio"]
    table = pd.DataFrame(index=rows, dtype=float)
    columns = {
        "Strategy vs V40A": (rets["Strategy"], rets["V40A"]),
        "Strategy vs V60A": (rets["Strategy"], rets["V60A"]),
        "V40A": (rets["V40A"], None),
        "V60A": (rets["V60A"], None),
    }
    for name, (r, bench) in columns.items():
        ex = r - rf
        table.loc["Ann. return", name] = DAYS_PER_YEAR * r.mean()
        table.loc["Ann. volatility", name] = np.sqrt(DAYS_PER_YEAR) * r.std()
        table.loc["Sharpe ratio", name] = DAYS_PER_YEAR * ex.mean() / (np.sqrt(DAYS_PER_YEAR) * r.std())
        if bench is not None:
            ex_m = bench - rf
            beta = ex.cov(ex_m) / ex_m.var()
            alpha = ex.mean() - beta * ex_m.mean()
            resid = ex - alpha - beta * ex_m
            table.loc["Beta", name] = beta
            table.loc["Alpha (ann.)", name] = DAYS_PER_YEAR * alpha
            table.loc["Information ratio", name] = DAYS_PER_YEAR * alpha / (np.sqrt(DAYS_PER_YEAR) * resid.std())
    return cum_cmp, table


# --------------------------------------------------------------------------------------
# Extra descriptive figures shown in the app (not in the notebook's tables)
# --------------------------------------------------------------------------------------
def drawdown(cum: pd.Series) -> pd.Series:
    return cum / cum.cummax() - 1


def cost_summary(bt: Backtest) -> dict:
    n_years = len(bt.df) / DAYS_PER_YEAR
    reb = bt.df.loc[bt.df.turnover > 0, "turnover"]
    return {
        "n_rebalancings": int(len(bt.rebal_dates)),
        "avg_turnover": float(reb.mean()) if len(reb) else 0.0,
        "annual_turnover": float(bt.df["turnover"].sum() / n_years),
        "cost_per_year": float(bt.df["tc"].sum() / n_years),
        "gap_gross_net": float(bt.cum["strategy_rtn_cum"].iloc[-1] - bt.cum["strategy_rtn_cum_tc"].iloc[-1]),
        "n_years": n_years,
    }


def weighted_ter(weights: dict) -> float:
    return sum(weights[a] * ASSET_INFO[a]["ter"] for a in ASSETS)
