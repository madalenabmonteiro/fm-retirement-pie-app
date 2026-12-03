# 🥧 Global Retirement Pie — interactive backtest app

**2270 Financial Modeling · Nova SBE · Group M**
Ana Soares · Madalena Monteiro · Maria do Carmo Galhardas · Maria João Vilhena · Maria Teresa Dinis · Salvador Rendeiro

A Trading 212–style app around our prospectus strategy: a moderately conservative portfolio for European investors
10–15 years from retirement.

| Slice | ETF | Yahoo ticker | Target |
|---|---|---|---|
| Global equity | Vanguard FTSE All-World UCITS ETF (VWRL) | `VWRL.AS` | 40% |
| Global bonds (EUR hedged) | iShares Core Global Aggregate Bond UCITS ETF (AGGH) | `EUNA.DE` | 50% |
| EUR cash | Xtrackers II EUR Overnight Rate Swap UCITS ETF (XEON) | `XEON.DE` | 10% |

Rebalanced to target at the close of the last trading day of each quarter, 0.10% cost on the amount traded.
Benchmarks: Vanguard LifeStrategy 40% (`V40A.DE`, primary) and 60% Equity (`V60A.DE`).

**Live app:** https://fm-retirement-pie-group-m.streamlit.app/
**Notebook:** https://colab.research.google.com/drive/1Ke7ykorFfWBU_sMwUEHUO0Xzu7BA_1sk

## What the user can change
- Asset allocation (equity / bonds / cash, or presets)
- Rebalancing frequency (monthly, quarterly, semi-annual, annual, never)
- Transaction cost (% of amount traded)
- Backtest window and initial investment

Every chart and table updates: portfolio value, cumulative performance vs V40A/V60A (both start at 1),
annualised return, volatility, Sharpe ratio, beta (not annualised), alpha and information ratio,
strategy vs buy-and-hold, drawdowns, weights over time, turnover and costs.

## Consistency with the notebook
`backtest.py` implements exactly the notebook's steps (sections 4–9): dividend-adjusted EUR prices from Yahoo Finance,
common trading days, daily log returns, weights decided at the previous close (no look-ahead), turnover × cost on
rebalancing days, EONIA (to 30 Sep 2019) / €STR (from 1 Oct 2019) from the ECB Data API divided by 252, ×252 / ×√252
annualisation. With the default settings the app shows the notebook's numbers (the header shows "✓ Notebook settings").

`tests/test_consistency.py` contains the notebook's code verbatim and checks that the app's engine produces identical
results (`python tests/test_consistency.py`; set `LIVE=1` to use live Yahoo/ECB data).

## Data
The app downloads data live from **Yahoo Finance** (`yfinance`) and the **ECB Data API** and caches it for 12 hours.
If Yahoo Finance rate-limits the server, the app falls back to a snapshot in `data/`, which the GitHub Action
*Update data snapshot* (`.github/workflows/update-data.yml`) downloads from the same APIs with `scripts/update_snapshot.py`.

## Run locally
```bash
git clone https://github.com/madalenabmonteiro/fm-retirement-pie-app
cd fm-retirement-pie-app
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
share.streamlit.io → **Create app** → pick this repository, branch `main`, main file `app.py` → **Deploy**.

## AI disclosure
Built with AI coding assistance (Claude) from the group's notebook and meeting notes; outputs were checked against
the notebook with `tests/test_consistency.py` and by comparing the default-settings tables with the notebook output.
Educational backtest, not investment advice.
