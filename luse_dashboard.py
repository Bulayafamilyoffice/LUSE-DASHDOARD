"""
LuSE Market Dashboard  |  Streamlit + Plotly
-------------------------------------------------
Run:
    pip install streamlit plotly pandas openpyxl
    streamlit run luse_dashboard.py

Place LUSE_DATASET.xlsx in the same folder as this script
(or upload it from the sidebar).

Data: monthly share prices (ZMW), one column per listed company.
Note: the 'LUSE SHARE INDEX' column is empty in the source file, so the
dashboard builds an equal-weighted index from the selected stocks instead.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup & theme
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="LuSE Market Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY, TEAL, GOLD = "#0B2545", "#13A89E", "#E0A800"
GREEN, RED, GREY = "#2E9E6B", "#D1495B", "#6B7A90"
PALETTE = [
    "#13A89E", "#0B2545", "#E0A800", "#D1495B", "#5B8DEF",
    "#8E6BBF", "#F28C38", "#2E9E6B", "#7A8B99", "#B5446E",
]
DEFAULT_FILE = Path(__file__).parent / "LUSE_DATASET.xlsx"

st.markdown(
    f"""
    <style>
    .block-container {{padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1500px;}}
    .hero {{
        background: linear-gradient(120deg, {NAVY} 0%, #14407A 60%, {TEAL} 130%);
        padding: 22px 28px; border-radius: 14px; color: white; margin-bottom: 18px;
    }}
    .hero h1 {{margin: 0; font-size: 1.75rem; font-weight: 700; color: white;}}
    .hero p  {{margin: 4px 0 0 0; opacity: .85; font-size: .95rem;}}
    div[data-testid="stMetric"] {{
        background: white; border: 1px solid #E4E9F0; border-left: 5px solid {TEAL};
        border-radius: 10px; padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(11,37,69,.06);
    }}
    div[data-testid="stMetricLabel"] p {{
        font-size: .78rem; color: {GREY}; text-transform: uppercase; letter-spacing: .04em;
    }}
    div[data-testid="stMetricValue"] {{color: {NAVY}; font-weight: 700;}}
    div[data-testid="stMetricLabel"] p {{white-space: normal;}}
    .stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
    .stTabs [data-baseweb="tab"] {{
        background: #EEF2F7; border-radius: 8px 8px 0 0; padding: 8px 18px; font-weight: 600;
    }}
    .stTabs [aria-selected="true"] {{background: {NAVY}; color: white;}}
    .footer {{color: {GREY}; font-size: .78rem; text-align: center; margin-top: 28px;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Data loading & analytics
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data…")
def load_data(source) -> pd.DataFrame:
    df = pd.read_excel(source)
    df.columns = [str(c).strip() for c in df.columns]
    date_col = next(c for c in df.columns if c.upper() == "DATE")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    df.index.name = "Date"
    return df


def max_drawdown(s: pd.Series) -> float:
    s = s.dropna()
    return (s / s.cummax() - 1).min() if len(s) > 1 else np.nan


def compute_stats(prices: pd.DataFrame) -> pd.DataFrame:
    rets = prices.pct_change(fill_method=None)
    rows = []
    for c in prices.columns:
        s = prices[c].dropna()
        if len(s) < 3:
            continue
        months = (s.index[-1].year - s.index[0].year) * 12 + (s.index[-1].month - s.index[0].month)
        total = s.iloc[-1] / s.iloc[0] - 1
        cagr = (1 + total) ** (12 / months) - 1 if months > 0 and total > -1 else np.nan
        rc = rets[c].dropna()
        vol = rc.std() * np.sqrt(12)
        rows.append(
            {
                "Stock": c,
                "Last Price (ZMW)": s.iloc[-1],
                "Total Return": total,
                "CAGR": cagr,
                "Volatility (ann.)": vol,
                "Return / Risk": cagr / vol if vol and vol > 0 else np.nan,
                "Max Drawdown": max_drawdown(s),
                "Unchanged Months": (rc == 0).mean(),
                "Months of Data": len(s),
            }
        )
    return pd.DataFrame(rows).set_index("Stock")


def style_fig(fig, height=380, title=None):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=NAVY, size=12),
        legend=dict(orientation="h", y=-0.18, x=0),
        title=dict(text=title, x=0, font=dict(size=15)) if title else None,
    )
    fig.update_xaxes(showgrid=False, linecolor="#D5DCE6")
    fig.update_yaxes(gridcolor="#EDF0F5", zeroline=False)
    return fig


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{x * 100:+.{d}f}%"


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.markdown("### 📊 Controls")
uploaded = st.sidebar.file_uploader("Upload dataset (optional)", type=["xlsx"])
if uploaded is not None:
    data = load_data(uploaded)
elif DEFAULT_FILE.exists():
    data = load_data(DEFAULT_FILE)
else:
    st.error("LUSE_DATASET.xlsx not found. Put it next to this script or upload it in the sidebar.")
    st.stop()

all_stocks = list(data.columns)
d_min, d_max = data.index.min().to_pydatetime(), data.index.max().to_pydatetime()

preset = st.sidebar.radio("Period preset", ["All", "5Y", "3Y", "1Y", "YTD", "Custom"], horizontal=True)
if preset == "Custom":
    start, end = st.sidebar.slider(
        "Date range", min_value=d_min, max_value=d_max, value=(d_min, d_max), format="MMM YYYY"
    )
else:
    end = d_max
    start = {
        "All": d_min,
        "5Y": d_max - pd.DateOffset(years=5),
        "3Y": d_max - pd.DateOffset(years=3),
        "1Y": d_max - pd.DateOffset(years=1),
        "YTD": pd.Timestamp(year=d_max.year - 1, month=12, day=1),
    }[preset]

selected = st.sidebar.multiselect("Stocks", all_stocks, default=all_stocks)
st.sidebar.caption(f"Data: {d_min:%b %Y} – {d_max:%b %Y} · {len(all_stocks)} stocks · prices in ZMW")

# ----------------------------------------------------------------------------
# Filtered data
# ----------------------------------------------------------------------------
window = data.loc[pd.Timestamp(start): pd.Timestamp(end), selected]
if len(selected) < 2 or len(window) < 4:
    st.warning("Select at least 2 stocks and a period covering 4+ months.")
    st.stop()

stats = compute_stats(window)
rets = window.pct_change(fill_method=None)
ew_ret = rets.mean(axis=1, skipna=True).fillna(0)
ew_index = 100 * (1 + ew_ret).cumprod()
ew_total = ew_index.iloc[-1] / 100 - 1

# ----------------------------------------------------------------------------
# Header & KPIs
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <h1>🇿🇲 Lusaka Securities Exchange — Market Dashboard</h1>
        <p>Monthly share-price analytics · {window.index[0]:%b %Y} to {window.index[-1]:%b %Y} · {len(selected)} listed stocks</p>
    </div>
    """,
    unsafe_allow_html=True,
)

best, worst = stats["Total Return"].idxmax(), stats["Total Return"].idxmin()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Stocks Tracked", len(selected))
k2.metric("Equal-Weighted Index", f"{ew_index.iloc[-1]:,.1f}", pct(ew_total))
k3.metric(f"Best: {best.title()}", pct(stats.loc[best, "Total Return"], 0))
k4.metric(f"Weakest: {worst.title()}", pct(stats.loc[worst, "Total Return"], 0))
k5.metric("Avg. Volatility (ann.)", f"{stats['Volatility (ann.)'].mean() * 100:.1f}%")
st.write("")

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Market Overview", "Performance & Risk", "Correlation", "Stock Explorer", "Data"]
)

# ---- Tab 1: overview --------------------------------------------------------
with tab1:
    c1, c2 = st.columns([3, 2])
    with c1.container(border=True):
        fig = go.Figure(
            go.Scatter(
                x=ew_index.index, y=ew_index, mode="lines", name="EW Index",
                line=dict(color=TEAL, width=3), fill="tozeroy", fillcolor="rgba(19,168,158,.12)",
            )
        )
        fig.add_hline(y=100, line_dash="dot", line_color=GREY)
        fig.update_layout(hovermode="x unified", showlegend=False)
        st.plotly_chart(style_fig(fig, 360, "Equal-weighted market index (start = 100)"), width="stretch")

    with c2.container(border=True):
        last_move = window.iloc[-1] / window.iloc[-2] - 1
        last_move = last_move.dropna()
        top = pd.concat([last_move.nlargest(5), last_move.nsmallest(5)]).drop_duplicates().sort_values()
        fig = go.Figure(
            go.Bar(
                x=top.values * 100, y=[f"{n}  ({v * 100:+.1f}%)" for n, v in top.items()], orientation="h",
                marker_color=[GREEN if v >= 0 else RED for v in top.values],
            )
        )
        fig.update_layout(xaxis_title="% change", yaxis_title=None)
        st.plotly_chart(
            style_fig(fig, 360, f"Latest month movers ({window.index[-1]:%b %Y})"), width="stretch"
        )

    c3, c4 = st.columns([3, 2])
    with c3.container(border=True):
        default_cmp = list(stats["Total Return"].nlargest(5).index)
        cmp_sel = st.multiselect("Compare stocks (rebased to 100)", list(stats.index), default=default_cmp)
        if cmp_sel:
            reb = window[cmp_sel].apply(lambda s: s / s.dropna().iloc[0] * 100)
            fig = px.line(reb, color_discrete_sequence=PALETTE)
            fig.update_layout(hovermode="x unified", legend_title_text="", yaxis_title="Rebased (100)", xaxis_title=None)
            st.plotly_chart(style_fig(fig, 340), width="stretch")

    with c4.container(border=True):
        chg = window.diff()
        breadth = pd.DataFrame(
            {"Advancing": (chg > 0).sum(axis=1), "Declining": (chg < 0).sum(axis=1), "Unchanged": (chg == 0).sum(axis=1)}
        ).iloc[1:]
        fig = go.Figure()
        for col, colr in [("Advancing", GREEN), ("Unchanged", "#C9D1DC"), ("Declining", RED)]:
            fig.add_bar(x=breadth.index, y=breadth[col], name=col, marker_color=colr)
        fig.update_layout(barmode="stack", bargap=0.1, xaxis_title=None, yaxis_title="Stocks")
        st.plotly_chart(style_fig(fig, 400, "Market breadth by month"), width="stretch")

# ---- Tab 2: performance & risk ------------------------------------------------
with tab2:
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        tr = stats["Total Return"].sort_values()
        fig = go.Figure(
            go.Bar(
                x=tr.values * 100, y=[f"{n}  ({v * 100:+,.0f}%)" for n, v in tr.items()], orientation="h",
                marker_color=[GREEN if v >= 0 else RED for v in tr.values],
            )
        )
        fig.update_layout(xaxis_title="Total return over period (%)", yaxis_title=None)
        st.plotly_chart(style_fig(fig, 640, "Total return by stock"), width="stretch")

    with c2.container(border=True):
        sc = stats.dropna(subset=["CAGR", "Volatility (ann.)"]).reset_index()
        sc["Label"] = ""
        extremes = set(sc.nlargest(4, "CAGR")["Stock"]) | set(sc.nsmallest(2, "CAGR")["Stock"]) | set(
            sc.nlargest(2, "Volatility (ann.)")["Stock"]
        )
        sc.loc[sc["Stock"].isin(extremes), "Label"] = sc["Stock"].str.title()
        fig = px.scatter(
            sc, x=sc["Volatility (ann.)"] * 100, y=sc["CAGR"] * 100, text="Label", hover_name="Stock",
            color=sc["CAGR"] >= 0, color_discrete_map={True: GREEN, False: RED},
        )
        fig.update_traces(
            textposition="top center", cliponaxis=False, marker=dict(size=11, line=dict(width=1, color="white"))
        )
        fig.update_xaxes(range=[-5, sc["Volatility (ann.)"].max() * 100 * 1.25])
        fig.add_hline(y=0, line_dash="dot", line_color=GREY)
        fig.update_layout(showlegend=False, xaxis_title="Annualised volatility (%)", yaxis_title="CAGR (%)")
        st.plotly_chart(style_fig(fig, 400, "Risk vs. return"), width="stretch")

        dd = stats["Max Drawdown"].sort_values().head(6).sort_values(ascending=False)
        fig = go.Figure(
            go.Bar(x=dd.values * 100, y=[f"{n}  ({v * 100:.0f}%)" for n, v in dd.items()], orientation="h", marker_color=RED)
        )
        fig.update_layout(xaxis_title="Max drawdown (%)", yaxis_title=None)
        st.plotly_chart(style_fig(fig, 240, "Deepest drawdowns"), width="stretch")

# ---- Tab 3: correlation ------------------------------------------------------
with tab3:
    with st.container(border=True):
        corr = rets.corr(min_periods=12)
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        fig.update_layout(coloraxis_colorbar=dict(title="ρ"))
        st.plotly_chart(style_fig(fig, 640, "Correlation of monthly returns"), width="stretch")
        st.caption("Stocks with long flat price runs (thin trading) show weak or undefined correlations.")

# ---- Tab 4: stock explorer ---------------------------------------------------
with tab4:
    pick = st.selectbox("Select a stock", list(stats.index), index=list(stats.index).index(best))
    s = window[pick].dropna()
    row = stats.loc[pick]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last Price", f"ZMW {row['Last Price (ZMW)']:,.2f}")
    m2.metric("Total Return", pct(row["Total Return"]))
    m3.metric("Volatility (ann.)", f"{row['Volatility (ann.)'] * 100:.1f}%")
    m4.metric("Max Drawdown", pct(row["Max Drawdown"]))

    c1, c2 = st.columns([3, 2])
    with c1.container(border=True):
        fig = go.Figure()
        fig.add_scatter(x=s.index, y=s, name="Price", line=dict(color=NAVY, width=2.5))
        fig.add_scatter(x=s.index, y=s.rolling(3).mean(), name="3M MA", line=dict(color=TEAL, width=1.5, dash="dot"))
        fig.add_scatter(x=s.index, y=s.rolling(12).mean(), name="12M MA", line=dict(color=GOLD, width=1.5, dash="dash"))
        fig.update_layout(hovermode="x unified", yaxis_title="ZMW")
        st.plotly_chart(style_fig(fig, 340, f"{pick} — price & moving averages"), width="stretch")
    with c2.container(border=True):
        r = s.pct_change().dropna() * 100
        fig = px.histogram(r, nbins=30, color_discrete_sequence=[TEAL])
        fig.update_layout(showlegend=False, xaxis_title="Monthly return (%)", yaxis_title="Months")
        st.plotly_chart(style_fig(fig, 340, "Return distribution"), width="stretch")
    with st.container(border=True):
        dd = (s / s.cummax() - 1) * 100
        fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=RED), fillcolor="rgba(209,73,91,.2)"))
        fig.update_layout(yaxis_title="Drawdown (%)")
        st.plotly_chart(style_fig(fig, 240, "Drawdown from peak"), width="stretch")

# ---- Tab 5: data -----------------------------------------------------------------
with tab5:
    fmt = {
        "Last Price (ZMW)": "{:,.2f}", "Total Return": "{:+.1%}", "CAGR": "{:+.1%}",
        "Volatility (ann.)": "{:.1%}", "Return / Risk": "{:.2f}", "Max Drawdown": "{:.1%}",
        "Unchanged Months": "{:.0%}", "Months of Data": "{:.0f}",
    }
    st.subheader("Summary statistics")
    st.dataframe(
        stats.sort_values("Total Return", ascending=False).style.format(fmt, na_rep="–")
        .background_gradient(subset=["Total Return"], cmap="RdYlGn"),
        width="stretch", height=480,
    )
    st.download_button("⬇ Download statistics (CSV)", stats.to_csv().encode(), "luse_stats.csv", "text/csv")
    with st.expander("Raw price data"):
        st.dataframe(window, width="stretch")

st.markdown(
    '<div class="footer">Source: LUSE_DATASET.xlsx · Equal-weighted index derived from selected stocks · '
    "Past performance is not indicative of future results. For information only, not investment advice.</div>",
    unsafe_allow_html=True,
)
