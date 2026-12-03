"""
Global Retirement Portfolio — interactive backtest app
2270 Financial Modeling · Group M (Nova SBE)

A Trading 212–style "Pie" view of the group's strategy: 40% global equity (VWRL),
50% global bonds hedged to EUR (AGGH), 10% EUR cash (XEON), rebalanced quarterly.
All numbers come from backtest.py, which mirrors the group's Colab notebook.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt

st.set_page_config(page_title="Retirement Pie · Group M", page_icon="🥧", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------------------
GREEN, RED, BLUE = "#1FC77E", "#F6465D", "#2E8CF0"
ASSET_COLORS = {"equity": "#2E8CF0", "bonds": "#8B5CF6", "cash": "#14B8A6"}
SERIES_COLORS = {"Strategy": "#2E8CF0", "V40A": "#F5A524", "V60A": "#E2E8F0",
                 "Gross": "#7DB9F7", "Buy-and-hold": "#94A3B8"}
MUTED = "#8A96A8"
CARD = "#151B23"
BORDER = "#232C38"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  html, body, [class*="css"], .stMarkdown, .stText, button, input {{ font-family: 'Inter', sans-serif !important; }}
  .block-container {{ padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1280px; }}
  [data-testid="stSidebar"] {{ background: #0F141B; border-right: 1px solid {BORDER}; }}
  .topbar {{ display:flex; align-items:center; justify-content:space-between; margin-bottom: 1.1rem; }}
  .brand {{ display:flex; align-items:center; gap:.65rem; font-weight:800; font-size:1.15rem; letter-spacing:-.01em; }}
  .brand-logo {{ width:34px; height:34px; border-radius:10px; background: linear-gradient(135deg,#2E8CF0,#8B5CF6);
                 display:flex; align-items:center; justify-content:center; font-size:1.05rem; }}
  .pill {{ display:inline-block; padding:.28rem .7rem; border-radius:999px; font-size:.74rem; font-weight:600;
           background:#1B2430; color:{MUTED}; border:1px solid {BORDER}; margin-left:.35rem; }}
  .pill.ok {{ color:{GREEN}; border-color: rgba(31,199,126,.35); background: rgba(31,199,126,.08); }}
  .pill.warn {{ color:#F5A524; border-color: rgba(245,165,36,.35); background: rgba(245,165,36,.08); }}
  .hero-label {{ color:{MUTED}; font-size:.85rem; font-weight:500; margin-bottom:.1rem; }}
  .hero-value {{ font-size:2.6rem; font-weight:800; letter-spacing:-.03em; line-height:1.1; }}
  .hero-delta {{ font-size:1.02rem; font-weight:600; margin-top:.25rem; }}
  .up {{ color:{GREEN}; }} .down {{ color:{RED}; }} .muted {{ color:{MUTED}; }}
  .card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:16px; padding:1rem 1.1rem; }}
  .stat-grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:.6rem; margin-top:1rem; }}
  .stat {{ background:{CARD}; border:1px solid {BORDER}; border-radius:14px; padding:.7rem .85rem; }}
  .stat .k {{ color:{MUTED}; font-size:.74rem; font-weight:500; }}
  .stat .v {{ font-size:1.15rem; font-weight:700; margin-top:.1rem; }}
  .holding {{ display:flex; align-items:center; gap:.8rem; padding:.7rem .2rem; border-bottom:1px solid {BORDER}; }}
  .holding:last-child {{ border-bottom:none; }}
  .hicon {{ width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center;
            font-weight:800; font-size:.72rem; color:white; flex-shrink:0; }}
  .hname {{ font-weight:700; font-size:.95rem; }}
  .hsub {{ color:{MUTED}; font-size:.75rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:100%; }}
  .hleft {{ flex:1 1 auto; min-width:120px; overflow:hidden; }}
  .hname {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .hright {{ margin-left:auto; text-align:right; flex-shrink:0; }}
  .hval {{ font-weight:700; font-size:.95rem; }}
  .bar {{ height:6px; border-radius:6px; background:#222B37; margin-top:.35rem; overflow:hidden; }}
  .bar > div {{ height:100%; border-radius:6px; }}
  .section-title {{ font-weight:800; font-size:1.15rem; margin: .4rem 0 .6rem 0; }}
  .explain {{ color:#C4CDD9; font-size:.9rem; line-height:1.55; }}
  .kpi-note {{ color:{MUTED}; font-size:.78rem; }}
  div[data-testid="stTabs"] button p {{ font-weight:600; font-size:.95rem; }}
  .stDataFrame {{ border-radius: 12px; }}
  footer {{ visibility:hidden; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def eur(x: float, decimals: int = 2) -> str:
    s = f"{abs(x):,.{decimals}f}"
    return ("-€" if x < 0 else "€") + s


def pct(x: float, decimals: int = 2, sign: bool = False) -> str:
    return (f"{x:+.{decimals}%}" if sign else f"{x:.{decimals}%}")


def cls(x: float) -> str:
    return "up" if x >= 0 else "down"


def base_layout(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=10, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#C4CDD9", size=12),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1B2430", bordercolor=BORDER, font_color="#E8EDF3"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#1C2430", zeroline=False)
    return fig


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@st.cache_data(ttl=12 * 3600, show_spinner="Downloading prices (Yahoo Finance) and rates (ECB)…")
def load_data():
    source = []
    try:
        prices = bt.download_prices()
        source.append("Yahoo Finance (live, yfinance)")
    except Exception:
        prices, _ = bt.load_snapshot()
        source.append("Yahoo Finance (cached snapshot)")
    try:
        rate = bt.download_rate()
        source.append("ECB Data API (live)")
    except Exception:
        _, rate = bt.load_snapshot()
        source.append("ECB Data API (cached snapshot)")
    return prices, rate, " · ".join(source)


try:
    raw_prices, rate, data_source = load_data()
except Exception as e:  # pragma: no cover
    st.error(f"Could not load data from Yahoo Finance / ECB and no snapshot is available. ({e})")
    st.stop()

prices_port, prices_all = bt.prepare_prices(raw_prices)


# --------------------------------------------------------------------------------------
# Sidebar — "Edit Pie"
# --------------------------------------------------------------------------------------
DEFAULTS = {"amount": 10000, "eq": 40, "bd": 50, "freq": "Quarterly", "cost_pct": 0.10,
            "start": pd.Timestamp(bt.BACKTEST_START).date(), "end": pd.Timestamp("2025-12-31").date()}
PRESETS = {
    "Our strategy · 40 / 50 / 10": (40, 50),
    "More defensive · 25 / 60 / 15": (25, 60),
    "Balanced · 60 / 35 / 5": (60, 35),
    "Bonds only · 0 / 90 / 10": (0, 90),
    "All equity · 100 / 0 / 0": (100, 0),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset():
    eq, bd = PRESETS[st.session_state.preset]
    st.session_state.eq, st.session_state.bd = eq, bd


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.preset = list(PRESETS)[0]


with st.sidebar:
    st.markdown("### 🥧 Edit your Pie")
    st.caption("Change an assumption and every chart and table updates.")
    st.number_input("Initial investment (€)", min_value=100, max_value=10_000_000, step=1000, key="amount")

    st.selectbox("Allocation preset", list(PRESETS), key="preset", on_change=apply_preset)
    st.slider("🌍 Global equity · VWRL (%)", 0, 100, key="eq", step=5)
    st.slider("🏛️ Global bonds · AGGH (%)", 0, 100, key="bd", step=5)
    cash_pct = 100 - st.session_state.eq - st.session_state.bd
    if cash_pct < 0:
        st.error(f"Equity + bonds = {st.session_state.eq + st.session_state.bd}%. Reduce one of them: "
                 "the cash slice is what is left up to 100%.")
        st.stop()
    st.markdown(f"💶 **EUR cash · XEON: {cash_pct}%** <span class='muted'>(remainder)</span>",
                unsafe_allow_html=True)

    st.divider()
    st.selectbox("Rebalancing frequency", bt.REBAL_FREQS, key="freq",
                 help="Rebalancing happens at the close of the last trading day of each period.")
    st.slider("Transaction cost (% of amount traded)", 0.0, 1.0, key="cost_pct", step=0.05,
              format="%.2f%%", help="Notebook assumption: 0.10% (≈0.05% commission + 0.05% spread/execution).")

    st.divider()
    st.date_input("Backtest start", key="start",
                  min_value=pd.Timestamp("2019-01-01").date(), max_value=pd.Timestamp("2025-06-30").date())
    st.date_input("Backtest end", key="end",
                  min_value=pd.Timestamp("2021-06-30").date(), max_value=pd.Timestamp("2025-12-31").date())
    st.button("↺ Reset to the group's strategy", on_click=reset_defaults, width="stretch")

weights = {"equity": st.session_state.eq / 100, "bonds": st.session_state.bd / 100, "cash": cash_pct / 100}
cost = st.session_state.cost_pct / 100
start = pd.Timestamp(st.session_state.start)
end_excl = pd.Timestamp(st.session_state.end) + pd.Timedelta(days=1)
amount = float(st.session_state.amount)

if end_excl - start < pd.Timedelta(days=365):
    st.warning("Please choose a backtest window of at least one year.")
    st.stop()

is_default = (st.session_state.eq == 40 and st.session_state.bd == 50 and st.session_state.freq == "Quarterly"
              and abs(st.session_state.cost_pct - 0.10) < 1e-9
              and st.session_state.start == DEFAULTS["start"] and st.session_state.end == DEFAULTS["end"])


# --------------------------------------------------------------------------------------
# Run the backtest
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def compute(weights_t, start_s, end_s, cost_, freq):
    w = dict(zip(bt.ASSETS, weights_t))
    res = bt.run_backtest(prices_port, w, start_s, end_s, cost_, freq)
    full = bt.full_period_table(res, rate)
    cum_cmp, cmp_table = bt.benchmark_comparison(res, prices_all, rate, bt.COMPARE_START)
    return res, full, cum_cmp, cmp_table


res, full_tbl, cum_cmp, cmp_tbl = compute(tuple(weights[a] for a in bt.ASSETS), str(start.date()),
                                          str(end_excl.date()), cost, st.session_state.freq)
costs = bt.cost_summary(res)

value = res.cum["strategy_rtn_cum_tc"] * amount
final_value = float(value.iloc[-1])
gain = final_value - amount
total_ret = final_value / amount - 1
ann_ret = full_tbl.loc["Ann. return", "Strategy net"]
ann_vol = full_tbl.loc["Ann. volatility", "Strategy net"]
sharpe = full_tbl.loc["Sharpe ratio", "Strategy net"]
mdd = float(bt.drawdown(res.cum["strategy_rtn_cum_tc"]).min())

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
badge = ("<span class='pill ok'>✓ Notebook settings</span>" if is_default
         else "<span class='pill warn'>Custom scenario</span>")
st.markdown(f"""
<div class="topbar">
  <div class="brand"><div class="brand-logo">🥧</div>Global Retirement Pie
     <span class="pill">Group M · 2270 Financial Modeling</span></div>
  <div><span class="pill">BACKTEST {res.cum.index[1]:%b %Y} – {res.end:%b %Y}</span>{badge}</div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.55, 1], gap="large")

with left:
    st.markdown(f"""
    <div class="hero-label">Portfolio value · net of transaction costs</div>
    <div class="hero-value">{eur(final_value)}</div>
    <div class="hero-delta {cls(gain)}">{'▲' if gain >= 0 else '▼'} {eur(gain)} ({pct(total_ret, sign=True)})
       <span class="muted" style="font-weight:500"> · from {eur(amount, 0)} invested on {res.start:%d %b %Y}</span></div>
    """, unsafe_allow_html=True)

    period = st.segmented_control("Period", ["1M", "3M", "6M", "1Y", "3Y", "ALL"], default="ALL",
                                  label_visibility="collapsed", key="period")
    period = period or "ALL"
    offsets = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6),
               "1Y": pd.DateOffset(years=1), "3Y": pd.DateOffset(years=3)}
    v = value if period == "ALL" else value[value.index >= value.index[-1] - offsets[period]]
    p_ret = v.iloc[-1] / v.iloc[0] - 1
    line_col = GREEN if p_ret >= 0 else RED

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v.index, y=v.values, mode="lines", name="Portfolio (net)",
                             line=dict(color=line_col, width=2.2), fill="tozeroy",
                             fillcolor="rgba(31,199,126,0.10)" if p_ret >= 0 else "rgba(246,70,93,0.10)",
                             hovertemplate="%{y:,.2f} €<extra></extra>"))
    ymin, ymax = float(v.min()), float(v.max())
    pad = (ymax - ymin) * 0.08 or ymax * 0.01
    fig.update_yaxes(range=[ymin - pad, ymax + pad], tickprefix="€", tickformat=",.0f")
    base_layout(fig, height=330, legend=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(f"<span class='kpi-note'>{period} return: </span>"
                f"<span class='{cls(p_ret)}' style='font-weight:700'>{pct(p_ret, sign=True)}</span>",
                unsafe_allow_html=True)

    st.markdown(f"""
    <div class="stat-grid">
      <div class="stat"><div class="k">Annualised return</div><div class="v {cls(ann_ret)}">{pct(ann_ret)}</div></div>
      <div class="stat"><div class="k">Annualised volatility</div><div class="v">{pct(ann_vol)}</div></div>
      <div class="stat"><div class="k">Sharpe ratio</div><div class="v">{sharpe:.2f}</div></div>
      <div class="stat"><div class="k">Max drawdown</div><div class="v down">{pct(mdd)}</div></div>
    </div>""", unsafe_allow_html=True)

with right:
    # current (end-of-period) weights after drift / last rebalance
    last = res.df.iloc[-1]
    w_last = np.array([last["w_equity"], last["w_bonds"], last["w_cash"]])
    r_last = np.exp(np.array([last["equity"], last["bonds"], last["cash"]])) - 1
    w_now = w_last * (1 + r_last) / np.dot(w_last, 1 + r_last)
    if res.df.index[-1] in set(pd.to_datetime(res.rebal_dates)):
        w_now = np.array([weights[a] for a in bt.ASSETS])

    labels = [bt.ASSET_INFO[a]["ticker"] for a in bt.ASSETS]
    vals = [weights[a] for a in bt.ASSETS]
    pie = go.Figure(go.Pie(labels=labels, values=[max(x, 1e-9) for x in vals], hole=0.72, sort=False,
                           marker=dict(colors=[ASSET_COLORS[a] for a in bt.ASSETS], line=dict(color="#0B0F14", width=3)),
                           textinfo="none", hovertemplate="%{label}: %{percent}<extra></extra>"))
    pie.add_annotation(text="My Pie", x=0.5, y=0.63, showarrow=False, font=dict(size=13, color=MUTED))
    pie.add_annotation(text=f"<b>{eur(final_value, 0)}</b>", x=0.5, y=0.5, showarrow=False,
                       font=dict(size=24, color="#E8EDF3"))
    pie.add_annotation(text=pct(total_ret, 1, True), x=0.5, y=0.37, showarrow=False,
                       font=dict(size=13, color=GREEN if gain >= 0 else RED))
    base_layout(pie, height=260, legend=False)
    pie.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(pie, width="stretch", config={"displayModeBar": False})

    rows = []
    start_px = prices_port.loc[:res.start].iloc[-1]
    end_px = prices_port.loc[:res.end].iloc[-1]
    for i, a in enumerate(bt.ASSETS):
        info = bt.ASSET_INFO[a]
        etf_ret = end_px[a] / start_px[a] - 1
        color = ASSET_COLORS[a]
        rows.append(f"""
        <div class="holding">
          <div class="hicon" style="background:{color}">{info['ticker']}</div>
          <div class="hleft">
            <div class="hname">{info['short']}</div>
            <div class="hsub">{info['ticker']} · {info['yahoo']} · TER {info['ter']:.2%}</div>
            <div class="bar" style="width:100%;max-width:150px"><div style="width:{w_now[i]*100:.1f}%;background:{color}"></div></div>
          </div>
          <div class="hright">
            <div class="hval">{eur(final_value * w_now[i])}</div>
            <div class="hsub">Target {weights[a]:.0%} · now {w_now[i]:.1%}</div>
            <div class="{cls(etf_ret)}" style="font-size:.78rem;font-weight:600">ETF {pct(etf_ret, 1, True)}</div>
          </div>
        </div>""")
    st.markdown(f"<div class='card'>{''.join(rows)}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='kpi-note' style='margin-top:.5rem'>Weighted ETF fee (TER): "
                f"<b>{bt.weighted_ter(weights):.3%}</b> per year vs 0.25% for the Vanguard LifeStrategy benchmarks. "
                f"Rebalancing: <b>{st.session_state.freq.lower()}</b>, {costs['n_rebalancings']} times.</div>",
                unsafe_allow_html=True)

st.write("")

# --------------------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------------------
t_bench, t_perf, t_rebal, t_method = st.tabs(
    ["📊  vs Benchmarks", "📈  Performance & risk", "🔁  Rebalancing & costs", "📚  Methodology"])

# ---- Benchmarks ---------------------------------------------------------------------
with t_bench:
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        st.markdown(f"<div class='section-title'>Growth of €1 vs Vanguard LifeStrategy "
                    f"({cum_cmp.index[0]:%b %Y} – {cum_cmp.index[-1]:%b %Y})</div>", unsafe_allow_html=True)
        f2 = go.Figure()
        names = {"Strategy": "Our portfolio (net)", "V40A": "V40A · LifeStrategy 40%", "V60A": "V60A · LifeStrategy 60%"}
        for col in ["Strategy", "V40A", "V60A"]:
            f2.add_trace(go.Scatter(x=cum_cmp.index, y=cum_cmp[col], name=names[col], mode="lines",
                                    line=dict(color=SERIES_COLORS[col], width=2.6 if col == "Strategy" else 1.6),
                                    hovertemplate="%{y:.3f}"))
        f2.add_hline(y=1, line_dash="dot", line_color="#3A4656")
        base_layout(f2, 380)
        st.plotly_chart(f2, width="stretch", config={"displayModeBar": False})
        st.caption("All series start at 1. V40A/V60A were launched in December 2020, so the comparison starts "
                   "in January 2021 (or at your chosen start date, if later).")
    with c2:
        final = cum_cmp.iloc[-1]
        st.markdown("<div class='section-title'>Final value of €1</div>", unsafe_allow_html=True)
        for col in ["Strategy", "V40A", "V60A"]:
            r = final[col] - 1
            st.markdown(f"""<div class="holding"><div class="hicon" style="background:{SERIES_COLORS[col]};color:#0B0F14">
              {'OUR' if col == 'Strategy' else col}</div><div><div class="hname">{names[col]}</div></div>
              <div class="hright"><div class="hval">{final[col]:.3f}</div>
              <div class="{cls(r)}" style="font-size:.8rem;font-weight:600">{pct(r, 1, True)}</div></div></div>""",
                        unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Performance measures vs benchmarks</div>", unsafe_allow_html=True)
    show = cmp_tbl.copy()
    fmt = show.astype(object)
    for row in show.index:
        for col in show.columns:
            x = show.loc[row, col]
            if pd.isna(x):
                fmt.loc[row, col] = "—"
            elif row in ("Ann. return", "Ann. volatility", "Alpha (ann.)"):
                fmt.loc[row, col] = f"{x:.2%}"
            else:
                fmt.loc[row, col] = f"{x:.3f}"
    st.dataframe(fmt, width="stretch")

    b40, a40, ir40 = cmp_tbl.loc["Beta", "Strategy vs V40A"], cmp_tbl.loc["Alpha (ann.)", "Strategy vs V40A"], \
        cmp_tbl.loc["Information ratio", "Strategy vs V40A"]
    b60, a60 = cmp_tbl.loc["Beta", "Strategy vs V60A"], cmp_tbl.loc["Alpha (ann.)", "Strategy vs V60A"]
    sh_s, sh_40, sh_60 = (cmp_tbl.loc["Sharpe ratio", c] for c in ["Strategy vs V40A", "V40A", "V60A"])
    vol_s, vol_40 = cmp_tbl.loc["Ann. volatility", "Strategy vs V40A"], cmp_tbl.loc["Ann. volatility", "V40A"]
    st.markdown(f"""<div class="card explain">
    <b>What this means for a European investor 10–15 years from retirement</b><br>
    • <b>Beta vs V40A = {b40:.2f}</b>: when the primary benchmark moves 1%, the portfolio moved about {b40:.2f}% on average
      — {'less' if b40 < 1 else 'more'} market sensitivity than the ready-made 40% equity fund. Versus V60A the beta is {b60:.2f}.<br>
    • <b>Alpha vs V40A = {a40:.2%} per year</b>: the return {'above' if a40 >= 0 else 'below'} what that exposure to V40A would explain.
      {'A positive alpha means the client was rewarded beyond simply holding the benchmark.' if a40 >= 0 else 'A negative alpha means the client would have done better, for the same exposure, holding the benchmark fund.'}<br>
    • <b>Information ratio = {ir40:.2f}</b>: alpha per unit of risk not shared with V40A (residual volatility).
      {'Above 0.5 is usually considered good.' if ir40 > 0.5 else 'Values close to zero mean the difference vs the benchmark is small relative to the tracking noise.'}<br>
    • <b>Sharpe ratio</b>: {sh_s:.2f} for the portfolio vs {sh_40:.2f} (V40A) and {sh_60:.2f} (V60A) — excess return over €STR per unit of total risk.
      Volatility was {vol_s:.2%} vs {vol_40:.2%} for V40A.
    </div>""", unsafe_allow_html=True)

# ---- Performance ----------------------------------------------------------------------
with t_perf:
    st.markdown("<div class='section-title'>Strategy vs buy-and-hold (full backtest)</div>", unsafe_allow_html=True)
    f3 = go.Figure()
    for col, name, color, dash, width in [("strategy_rtn_cum_tc", "Strategy net", SERIES_COLORS["Strategy"], None, 2.6),
                                          ("strategy_rtn_cum", "Strategy gross", SERIES_COLORS["Gross"], "dot", 1.6),
                                          ("bh_rtn_cum", "Buy-and-hold (no rebalancing)", SERIES_COLORS["Buy-and-hold"], "dash", 1.6)]:
        f3.add_trace(go.Scatter(x=res.cum.index, y=res.cum[col], name=name, mode="lines",
                                line=dict(color=color, width=width, dash=dash), hovertemplate="%{y:.3f}"))
    base_layout(f3, 360)
    st.plotly_chart(f3, width="stretch", config={"displayModeBar": False})

    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        ft = full_tbl.copy().astype(object)
        for row in ft.index:
            for col in ft.columns:
                x = full_tbl.loc[row, col]
                ft.loc[row, col] = f"{x:.2%}" if row != "Sharpe ratio" else f"{x:.3f}"
        st.dataframe(ft, width="stretch")
        st.caption(f"Sample: {res.cum.index[1]:%d %b %Y} – {res.end:%d %b %Y} · {len(res.df)} daily observations · "
                   "risk-free = EONIA/€STR.")
    with c2:
        dd = bt.drawdown(res.cum["strategy_rtn_cum_tc"])
        dd40 = bt.drawdown(cum_cmp["V40A"])
        f4 = go.Figure()
        f4.add_trace(go.Scatter(x=dd.index, y=dd, name="Portfolio (net)", fill="tozeroy", mode="lines",
                                line=dict(color=RED, width=1.4), fillcolor="rgba(246,70,93,0.15)",
                                hovertemplate="%{y:.1%}"))
        f4.add_trace(go.Scatter(x=dd40.index, y=dd40, name="V40A", mode="lines",
                                line=dict(color=SERIES_COLORS["V40A"], width=1.2), hovertemplate="%{y:.1%}"))
        f4.update_yaxes(tickformat=".0%")
        base_layout(f4, 260)
        st.markdown("<b>Drawdown</b> <span class='kpi-note'>(fall from the previous peak — extra, descriptive)</span>",
                    unsafe_allow_html=True)
        st.plotly_chart(f4, width="stretch", config={"displayModeBar": False})

    yearly = np.exp((res.df["strategy_rtn"] - res.df["tc"]).groupby(res.df.index.year).sum()) - 1
    f5 = go.Figure(go.Bar(x=yearly.index.astype(str), y=yearly.values,
                          marker_color=[GREEN if x >= 0 else RED for x in yearly.values],
                          text=[f"{x:+.1%}" for x in yearly.values], textposition="outside",
                          hovertemplate="%{x}: %{y:.2%}<extra></extra>"))
    f5.update_yaxes(tickformat=".0%")
    base_layout(f5, 280, legend=False)
    st.markdown("<b>Calendar-year returns (net)</b>", unsafe_allow_html=True)
    st.plotly_chart(f5, width="stretch", config={"displayModeBar": False})

# ---- Rebalancing ----------------------------------------------------------------------
with t_rebal:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rebalancings", costs["n_rebalancings"])
    k2.metric("Avg turnover per rebalancing", f"{costs['avg_turnover']:.2%}")
    k3.metric("Cost per year", f"{costs['cost_per_year']:.3%}")
    k4.metric("Gross − net (end value of €1)", f"{costs['gap_gross_net']:.4f}")

    f6 = go.Figure()
    for a, col in zip(bt.ASSETS, ["w_equity", "w_bonds", "w_cash"]):
        f6.add_trace(go.Scatter(x=res.df.index, y=res.df[col], name=bt.ASSET_INFO[a]["ticker"], mode="lines",
                                stackgroup="w", line=dict(width=0.5, color=ASSET_COLORS[a]),
                                hovertemplate="%{y:.1%}"))
    f6.update_yaxes(tickformat=".0%", range=[0, 1])
    base_layout(f6, 330)
    st.markdown("<div class='section-title'>Weights held each day</div>", unsafe_allow_html=True)
    st.plotly_chart(f6, width="stretch", config={"displayModeBar": False})
    st.markdown(f"""<div class="card explain">Between rebalancing dates no trades are made, so weights drift with prices.
    At the close of the last trading day of each period the portfolio is reset to
    {weights['equity']:.0%} / {weights['bonds']:.0%} / {weights['cash']:.0%}. Turnover (buys + sells as a share of the
    portfolio) is charged at {cost:.2%}, so the annual drag is turnover × cost ≈ <b>{costs['cost_per_year']:.3%}</b>
    — {'small next to' if costs['cost_per_year'] < bt.weighted_ter(weights) else 'larger than'} the ETFs' weighted TER of
    {bt.weighted_ter(weights):.3%}. Weights are decided at the previous close, so the backtest uses no future information.</div>""",
                unsafe_allow_html=True)

# ---- Methodology ------------------------------------------------------------------------
with t_method:
    st.markdown(f"""<div class="explain">

**Client.** European investors 10–15 years from retirement, moderately conservative: they want moderate growth and
income but care most about limiting large losses.

**Holdings (EUR listings, total-return prices).**

| Slice | ETF | Yahoo ticker | TER | Role |
|---|---|---|---|---|
| Global equity | Vanguard FTSE All-World UCITS ETF (Dist) — VWRL | VWRL.AS | 0.14% | Long-term growth |
| Global bonds | iShares Core Global Aggregate Bond UCITS ETF EUR Hedged (Acc) — AGGH | EUNA.DE | 0.10% | Income, lower volatility |
| EUR cash | Xtrackers II EUR Overnight Rate Swap UCITS ETF 1C — XEON | XEON.DE | 0.10% | Liquidity, capital preservation |
| Benchmark 1 | Vanguard LifeStrategy 40% Equity (Acc) | V40A.DE | 0.25% | Primary benchmark |
| Benchmark 2 | Vanguard LifeStrategy 60% Equity (Acc) | V60A.DE | 0.25% | Secondary benchmark |

**Data.** Daily dividend-adjusted closes from Yahoo Finance (`yfinance`, `auto_adjust=True`); VWRL's dividends are
assumed reinvested, the other ETFs accumulate. Only days on which all ETFs traded are kept. Risk-free rate: EONIA
until 30 Sep 2019, €STR from 1 Oct 2019 (ECB Data API), converted to a daily rate as annual % / 100 / 252.
The backtest starts in January 2019 because the bond ETF traded thinly in 2018 (≈23% of days unchanged).
Current data source: *{data_source}*.

**Calculations (identical to the notebook).** Daily log returns; portfolio return = weights from the previous close ×
simple asset returns. Rebalancing at the close of the last trading day of each period. Transaction cost = turnover ×
cost, deducted on rebalancing days. Annualised return = mean × 252; volatility = std × √252; Sharpe = annualised
excess return / annualised volatility. Beta = cov(excess, benchmark excess) / var(benchmark excess), **not annualised**;
alpha = 252 × (mean excess − β × mean benchmark excess); information ratio = annualised alpha / annualised residual
volatility. Max drawdown and calendar-year returns are extra descriptive figures.

**Limitations.** Historical results are not a forecast. Short benchmark sample (2021–2025, including the 2022 bond sell-off);
constant 0.10% cost; no taxes; Yahoo adjusted prices can be revised slightly when new dividends are paid, so later downloads may
differ from the notebook in the 4th decimal; survivorship bias is limited (ETFs were chosen in 2025 knowing they still exist).

**AI use.** This app was built with AI coding assistance (Claude) from the group's notebook; the group checked that, with the default
settings, it reproduces the notebook's figures.
</div>""", unsafe_allow_html=True)

st.markdown(f"<div class='kpi-note' style='margin-top:2rem;text-align:center'>Educational backtest · not investment advice · "
            f"Group M — Ana Soares, Madalena Monteiro, Maria do Carmo Galhardas, Maria João Vilhena, Maria Teresa Dinis, "
            f"Salvador Rendeiro · Data: {data_source}</div>", unsafe_allow_html=True)
