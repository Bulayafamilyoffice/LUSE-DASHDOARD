"""
LuSE Market Dashboard  |  Streamlit + Plotly
-------------------------------------------------
Run:
    pip install streamlit plotly pandas openpyxl
    streamlit run luse_dashboard.py

Place LUSE_DATASET.xlsx in the same folder as this script
(or upload it from the sidebar).

Advanced Analysis tab: Correlation, PCA, Portfolio Risk, Topological Analysis (TDA) and
Markov Switching (2/3/4-stage model selection). No packages beyond requirements.txt are needed.

Data: monthly share prices (ZMW), one column per listed company.
Note: the 'LUSE SHARE INDEX' column is empty in the source file, so the
dashboard builds an equal-weighted index from the selected stocks instead.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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


@st.cache_data(show_spinner=False)
def load_dividends(source) -> pd.DataFrame:
    """Read the dividend sheet (the one with STOCK and DIVIDEND columns) from the same workbook.

    Returns one row per payment: Date (ex-dividend month start), Stock, Dividend (ZMW/share), Type.
    """
    if hasattr(source, "seek"):
        source.seek(0)
    for df in pd.read_excel(source, sheet_name=None).values():
        cols = {str(c).strip().upper(): c for c in df.columns}
        ex_col = next((cols[k] for k in cols if k.startswith("EX")), None)
        if ex_col is not None and "STOCK" in cols and "DIVIDEND" in cols:
            out = pd.DataFrame(
                {
                    "Date": pd.to_datetime(df[ex_col], errors="coerce").dt.to_period("M").dt.to_timestamp(),
                    "Stock": df[cols["STOCK"]].astype(str).str.strip().str.upper(),
                    "Dividend": pd.to_numeric(df[cols["DIVIDEND"]], errors="coerce"),
                    "Type": df[cols["TYPE"]].fillna("UNSPECIFIED").astype(str).str.upper()
                    if "TYPE" in cols else "UNSPECIFIED",
                }
            )
            return out.dropna(subset=["Date", "Dividend"]).query("Dividend > 0").reset_index(drop=True)
    return pd.DataFrame(columns=["Date", "Stock", "Dividend", "Type"])


def total_return_prices(prices: pd.DataFrame, divs: pd.DataFrame, types=None) -> pd.DataFrame:
    """Price series that also carries dividends (reinvested on the ex-dividend month).

    Its month-on-month % change equals (P_t + D_t) / P_(t-1) - 1, i.e. the price change
    plus the dividend received in that month.
    """
    if divs.empty:
        return prices.copy()
    d = divs if types is None else divs[divs["Type"].isin(types)]
    dm = (
        d.groupby(["Date", "Stock"])["Dividend"].sum().unstack("Stock")
        .reindex(index=prices.index, columns=prices.columns).fillna(0.0)
    )
    factor = 1 + (dm / prices.ffill()).replace([np.inf, -np.inf], 0).fillna(0.0)
    return prices * factor.cumprod()


def max_drawdown(s: pd.Series) -> float:
    s = s.dropna()
    return (s / s.cummax() - 1).min() if len(s) > 1 else np.nan


def compute_stats(prices: pd.DataFrame, tr: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stats on total-return series `tr` (price + dividends); `prices` supplies last price and price return."""
    tr = prices if tr is None else tr
    rets = tr.pct_change(fill_method=None)
    rows = []
    for c in prices.columns:
        s = tr[c].dropna()
        px = prices[c].dropna()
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
                "Last Price (ZMW)": px.iloc[-1],
                "Total Return": total,
                "Price Return": px.iloc[-1] / px.iloc[0] - 1,
                "Dividend Return": total - (px.iloc[-1] / px.iloc[0] - 1),
                "CAGR": cagr,
                "Volatility (ann.)": vol,
                "Return / Risk": cagr / vol if vol and vol > 0 else np.nan,
                "Max Drawdown": max_drawdown(s),
                "Unchanged Months": (rc == 0).mean(),
                "Months of Data": len(s),
            }
        )
    return pd.DataFrame(rows).set_index("Stock")


def annualised(s: pd.Series) -> float:
    """CAGR of a price-like series (needs 12+ months between first and last observation)."""
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    months = (s.index[-1].year - s.index[0].year) * 12 + (s.index[-1].month - s.index[0].month)
    total = s.iloc[-1] / s.iloc[0] - 1
    return (1 + total) ** (12 / months) - 1 if months >= 12 and total > -1 else np.nan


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


def run_pca(returns: pd.DataFrame, min_obs: int = 12):
    """Correlation-matrix PCA on monthly returns via SVD (no sklearn needed).

    Flat months (no trade) count as 0% return; stocks with too little history
    or zero variance are dropped.
    """
    r = returns.iloc[1:]
    r = r.loc[:, r.notna().sum() >= min_obs].fillna(0.0)
    r = r.loc[:, r.std() > 0]
    if r.shape[1] < 3 or len(r) < 6:
        return None
    z = (r - r.mean()) / r.std()
    _, sv, vt = np.linalg.svd(z.values, full_matrices=False)
    signs = np.where(vt.sum(axis=1) < 0, -1.0, 1.0)  # PC1 = "market moves together"
    vt = vt * signs[:, None]
    eig = sv**2 / (len(z) - 1)
    names = [f"PC{i + 1}" for i in range(len(sv))]
    return {
        "loadings": pd.DataFrame(vt.T, index=z.columns, columns=names),
        "scores": pd.DataFrame(z.values @ vt.T, index=z.index, columns=names),
        "eig": eig,
        "ratio": eig / eig.sum(),
        "names": names,
        "dropped": [c for c in returns.columns if c not in z.columns],
    }


def risk_parity_weights(cov: np.ndarray, iters: int = 500) -> np.ndarray:
    """Long-only equal-risk-contribution weights (simple fixed-point iteration)."""
    n = len(cov)
    w = np.full(n, 1.0 / n)
    for _ in range(iters):
        rc = w * (cov @ w)
        target = rc.sum() / n
        if target <= 0:
            break
        w_new = w * np.sqrt(target / np.maximum(rc, 1e-12))
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < 1e-10:
            w = w_new
            break
        w = w_new
    return w


def portfolio_returns(r: pd.DataFrame, w: pd.Series) -> pd.Series:
    """Monthly portfolio return; weights are re-normalised over stocks with a price that month."""
    avail = r.notna().mul(w, axis=1).sum(axis=1)
    out = r.fillna(0.0).mul(w, axis=1).sum(axis=1) / avail.where(avail > 0)
    return out.dropna()


def portfolio_risk(pr: pd.Series, w: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> dict:
    """15 risk measures for a portfolio of monthly returns (cov is annualised)."""
    nav = (1 + pr).cumprod()
    years = len(pr) / 12
    cagr = nav.iloc[-1] ** (1 / years) - 1 if nav.iloc[-1] > 0 else np.nan
    vol = pr.std() * np.sqrt(12)
    ex = pr - ((1 + rf) ** (1 / 12) - 1)
    ds_dev = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(12)
    mdd = (nav / nav.cummax() - 1).min()
    q05 = np.percentile(pr, 5)
    sig = np.sqrt(np.diag(cov.values))
    wv = w.values
    port_vol_cov = np.sqrt(wv @ cov.values @ wv)
    corr = cov.values / np.outer(sig, sig)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": ex.mean() * 12 / vol if vol > 0 else np.nan,
        "sortino": ex.mean() * 12 / ds_dev if ds_dev > 0 else np.nan,
        "mdd": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "ds_dev": ds_dev,
        "var95": q05,
        "cvar95": pr[pr <= q05].mean(),
        "pvar95": pr.mean() - 1.645 * pr.std(),
        "skew": pr.skew(),
        "kurt": pr.kurt(),
        "div_ratio": (wv * sig).sum() / port_vol_cov if port_vol_cov > 0 else np.nan,
        "avg_corr": np.nanmean(off),
        "eff_n": 1 / (wv**2).sum(),
        "nav": nav,
    }


# ----------------------------------------------------------------------------
# Advanced analytics: topological data analysis (TDA) and Markov regime switching
# (pure NumPy / pandas - no extra packages needed)
# ----------------------------------------------------------------------------
def _find(parent: list, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def clean_returns(returns: pd.DataFrame, min_obs: int = 12, min_stocks: int = 4):
    """Monthly returns ready for TDA: drop thin/flat stocks, flat months count as 0%."""
    r = returns.iloc[1:]
    r = r.loc[:, r.notna().sum() >= min_obs].fillna(0.0)
    r = r.loc[:, r.std() > 0]
    return r if r.shape[1] >= min_stocks and len(r) >= 8 else None


def corr_distance(r: pd.DataFrame) -> np.ndarray:
    """Correlation distance d = sqrt(2 (1 - rho)): 0 = move together, 2 = move opposite."""
    c = np.nan_to_num(np.corrcoef(r.values.T))
    d = np.sqrt(np.clip(2 * (1 - c), 0, None))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    return d


def rips_persistence(D: np.ndarray):
    """Persistent homology (H0 and H1) of the Vietoris-Rips filtration of a distance matrix.

    H0 = clusters of stocks merging as the distance threshold grows (read off the minimum
    spanning tree). H1 = loops of stocks that are linked in a ring without a shortcut across.
    Returns (h0, h1, mst) where h0/h1 are lists of (birth, death) and mst is a list of
    (i, j, length). The one H0 class that never dies is left out of h0.
    """
    n = len(D)
    iu = np.triu_indices(n, 1)
    vals = D[iu]
    order = np.argsort(vals, kind="stable")
    ei, ej, ev = iu[0][order], iu[1][order], vals[order]
    eid = {(int(i), int(j)): r for r, (i, j) in enumerate(zip(ei, ej))}

    parent = list(range(n))
    h0, mst = [], []
    for i, j, v in zip(ei, ej, ev):
        a, b = _find(parent, int(i)), _find(parent, int(j))
        if a != b:
            parent[a] = b
            h0.append((0.0, float(v)))
            mst.append((int(i), int(j), float(v)))

    tri = []
    for i in range(n):
        for j in range(i + 1, n):
            e_ij = eid[(i, j)]
            for k in range(j + 1, n):
                e_ik, e_jk = eid[(i, k)], eid[(j, k)]
                tri.append((max(e_ij, e_ik, e_jk), e_ij, e_ik, e_jk))
    tri.sort()
    lows, h1 = {}, []
    for top, a, b, c in tri:
        col = (1 << a) | (1 << b) | (1 << c)  # boundary of the triangle over Z/2, as a bitset
        while col:
            p = col.bit_length() - 1
            if p in lows:
                col ^= lows[p]
            else:
                lows[p] = col
                if ev[top] > ev[p] + 1e-12:
                    h1.append((float(ev[p]), float(ev[top])))
                break
    return h0, h1, mst


def _entropy(lengths) -> float:
    l = np.asarray([x for x in lengths if x > 0], dtype=float)
    if len(l) < 2:
        return 0.0
    p = l / l.sum()
    return float(-(p * np.log(p)).sum())


def topo_summary(h0, h1, mst) -> dict:
    l0 = [d - b for b, d in h0]
    l1 = [d - b for b, d in h1]
    return {
        "mst_mean": float(np.mean([m[2] for m in mst])) if mst else np.nan,
        "h0_total": float(sum(l0)),
        "h0_max": float(max(l0)) if l0 else 0.0,
        "h0_ent": _entropy(l0),
        "h1_n": len(l1),
        "h1_total": float(sum(l1)),
        "h1_max": float(max(l1)) if l1 else 0.0,
        "h1_ent": _entropy(l1),
    }


def betti_curves(h0, h1, eps: np.ndarray):
    d0 = np.array([d for _, d in h0]) if h0 else np.array([])
    b1 = np.array([b for b, _ in h1]) if h1 else np.array([])
    d1 = np.array([d for _, d in h1]) if h1 else np.array([])
    beta0 = 1 + (d0[None, :] > eps[:, None]).sum(axis=1)
    beta1 = ((b1[None, :] <= eps[:, None]) & (eps[:, None] < d1[None, :])).sum(axis=1)
    return beta0, beta1


def mds_layout(D: np.ndarray) -> np.ndarray:
    """2-D classical MDS coordinates so that the network plot reflects stock distances."""
    n = len(D)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (D**2) @ j
    w, v = np.linalg.eigh(b)
    idx = np.argsort(w)[::-1][:2]
    return v[:, idx] * np.sqrt(np.clip(w[idx], 0, None))


@st.cache_data(show_spinner="Computing rolling topology…")
def rolling_topology(r: pd.DataFrame, window: int) -> pd.DataFrame:
    rows = []
    for t in range(window, len(r) + 1):
        sub = r.iloc[t - window: t]
        sub = sub.loc[:, sub.std() > 0]
        if sub.shape[1] < 5:
            continue
        h0, h1, mst = rips_persistence(corr_distance(sub))
        s = topo_summary(h0, h1, mst)
        s["Date"], s["Stocks"] = sub.index[-1], sub.shape[1]
        rows.append(s)
    return pd.DataFrame(rows).set_index("Date") if rows else pd.DataFrame()


def mapper_graph(X: np.ndarray, lens: np.ndarray, n_int: int = 8, overlap: float = 0.4, pct: float = 50.0):
    """Mapper: overlapping slices of months along the market-return lens, clustered by single linkage."""
    n = len(X)
    dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    thr = np.percentile(dist[np.triu_indices(n, 1)], pct)
    lo, hi = float(lens.min()), float(lens.max())
    width = (hi - lo) / (n_int - (n_int - 1) * overlap)
    step = width * (1 - overlap)
    nodes = []
    for a in range(n_int):
        s = lo + a * step
        e = s + width
        idx = np.where((lens >= s - 1e-12) & (lens <= e + 1e-12))[0]
        if len(idx) == 0:
            continue
        parent = list(range(len(idx)))
        sub = dist[np.ix_(idx, idx)]
        for u in range(len(idx)):
            for v in range(u + 1, len(idx)):
                if sub[u, v] <= thr:
                    ru, rv = _find(parent, u), _find(parent, v)
                    if ru != rv:
                        parent[ru] = rv
        groups = {}
        for u in range(len(idx)):
            groups.setdefault(_find(parent, u), []).append(int(idx[u]))
        for g in groups.values():
            nodes.append({"members": set(g), "interval": a, "lens": float(lens[g].mean())})
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            common = len(nodes[i]["members"] & nodes[j]["members"])
            if common:
                edges.append((i, j, common))
    parent = list(range(len(nodes)))
    for i, j, _ in edges:
        ri, rj = _find(parent, i), _find(parent, j)
        if ri != rj:
            parent[ri] = rj
    comps = len({_find(parent, i) for i in range(len(nodes))}) if nodes else 0
    return nodes, edges, comps


# ---- Markov regime switching (Gaussian, switching mean and variance; Hamilton filter + EM) ----
def _hmm_fb(x, mu, var, P, pi):
    T, k = len(x), len(mu)
    logb = -0.5 * (np.log(2 * np.pi * var)[None, :] + (x[:, None] - mu[None, :]) ** 2 / var[None, :])
    m = logb.max(axis=1, keepdims=True)
    B = np.exp(logb - m)
    alpha, c = np.zeros((T, k)), np.zeros(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ P) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.ones((T, k))
    for t in range(T - 2, -1, -1):
        beta[t] = (P @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = P * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
    return float(np.log(c).sum() + m.sum()), alpha, gamma, xi


def _hmm_em(x, k, rng, init_q=None, max_iter=400, tol=1e-9):
    T = len(x)
    floor = (0.15 * x.std()) ** 2 + 1e-12  # stops a regime collapsing onto a single month
    srt = np.sort(x)
    cuts = np.sort(rng.uniform(0.1, 0.9, k - 1)) if init_q is None else np.asarray(init_q)
    bounds = np.concatenate([[-np.inf], np.quantile(srt, cuts), [np.inf]])
    mu, var = np.zeros(k), np.zeros(k)
    for j in range(k):
        g = x[(x > bounds[j]) & (x <= bounds[j + 1])]
        g = g if len(g) >= 2 else x
        mu[j], var[j] = g.mean(), max(g.var(), floor)
    P = np.full((k, k), 0.15 / (k - 1)) + np.eye(k) * (0.85 - 0.15 / (k - 1))
    pi = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(max_iter):
        ll, alpha, gamma, xi = _hmm_fb(x, mu, var, P, pi)
        g = gamma.sum(axis=0) + 1e-12
        mu = (gamma * x[:, None]).sum(axis=0) / g
        var = np.maximum((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / g, floor)
        P = (xi + 1e-10) / (xi + 1e-10).sum(axis=1, keepdims=True)
        pi = np.maximum(gamma[0], 1e-6)
        pi /= pi.sum()
        if abs(ll - prev) < tol * (1 + abs(ll)):
            break
        prev = ll
    ll, alpha, gamma, xi = _hmm_fb(x, mu, var, P, pi)
    o = np.argsort(mu)  # stage 1 = lowest mean return ... stage k = highest
    return {
        "k": k, "ll": ll, "mu": mu[o], "var": var[o], "P": P[o][:, o],
        "alpha": alpha[:, o], "gamma": gamma[:, o],
    }


def fit_regimes(x: np.ndarray, k: int, n_init: int = 12, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    T = len(x)
    inits = [np.linspace(0.5 / k, 1 - 0.5 / k, k - 1) if k > 2 else [0.5]]
    best = None
    for i in range(n_init):
        fit = _hmm_em(x, k, rng, init_q=inits[0] if i == 0 else None)
        if best is None or fit["ll"] > best["ll"]:
            best = fit
    p = 2 * k + k * (k - 1)  # means + variances + transition probabilities
    best["n_params"] = p
    best["aic"] = -2 * best["ll"] + 2 * p
    best["bic"] = -2 * best["ll"] + p * np.log(T)
    occ = best["gamma"].sum(axis=0)
    best["occupancy"] = occ
    best["stable"] = bool(occ.min() >= max(3.0, 0.04 * T))  # every stage must be visited in a real number of months
    return best


@st.cache_data(show_spinner="Testing 2, 3 and 4-stage Markov switching models…")
def select_regime_model(x: np.ndarray, criterion: str = "bic"):
    """Fit 2-, 3- and 4-stage models and pick the best by AIC/BIC among models with stable stages."""
    fits = {}
    for k in (2, 3, 4):
        if len(x) >= 12 * k:
            fits[k] = fit_regimes(x, k)
    if not fits:
        return None, {}
    ok = [k for k, f in fits.items() if f["stable"]] or [min(fits)]
    best_k = min(ok, key=lambda k: fits[k][criterion])
    return best_k, fits


def stage_names(mu: np.ndarray, var: np.ndarray) -> list:
    """Plain-language names from each stage's own annualised return and its volatility vs. the other stages."""
    sd = np.sqrt(var)
    med = np.median(sd)
    out = []
    for m, s_ in zip(mu, sd):
        a = (1 + m) ** 12 - 1
        ret = "Declining" if a < -0.10 else "Flat" if a < 0.10 else "Rising" if a < 0.40 else "Surging"
        out.append(f"{ret}, {'volatile' if s_ > med * 1.0001 else 'calm'}")
    return out


REG_COLORS = {2: [RED, GREEN], 3: [RED, GOLD, GREEN], 4: [RED, GOLD, TEAL, GREEN]}


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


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

divs = load_dividends(uploaded if uploaded is not None else DEFAULT_FILE)
use_div = st.sidebar.toggle(
    "Include dividends in returns", value=not divs.empty, disabled=divs.empty,
    help="Adds the dividend received in a month to that month's price change for the stock.",
)
div_types = None
if use_div:
    all_types = sorted(divs["Type"].unique())
    div_types = st.sidebar.multiselect(
        "Dividend types to include", all_types, default=all_types,
        help="Untick types (e.g. BONUS, OTHER) that should not count as cash dividends.",
    )
st.sidebar.caption(f"Data: {d_min:%b %Y} – {d_max:%b %Y} · {len(all_stocks)} stocks · prices in ZMW")

# ----------------------------------------------------------------------------
# Filtered data
# ----------------------------------------------------------------------------
window = data.loc[pd.Timestamp(start): pd.Timestamp(end), selected]
if len(selected) < 2 or len(window) < 4:
    st.warning("Select at least 2 stocks and a period covering 4+ months.")
    st.stop()

tr_all = total_return_prices(data, divs, div_types) if use_div else data
tr_window = tr_all.loc[pd.Timestamp(start): pd.Timestamp(end), selected]

stats = compute_stats(window, tr_window)
rets = tr_window.pct_change(fill_method=None)  # monthly return = price change + dividend received that month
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
        <p>Monthly share-price analytics · {window.index[0]:%b %Y} to {window.index[-1]:%b %Y} · {len(selected)} listed stocks · {"returns include dividends" if use_div else "price returns only"}</p>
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
tab1, tab2, tab_adv, tab_div, tab4, tab5 = st.tabs(
    ["Market Overview", "Performance & Risk", "Advanced Analysis", "Dividends", "Stock Explorer", "Data"]
)

# Advanced Analysis groups the statistical, topological and regime-switching tools as sub-tabs.
# (The sub-tab containers are defined here and filled further down.)
with tab_adv:
    tab3, tab_pca, tab_risk, tab_tda, tab_ms = st.tabs(
        ["Correlation", "PCA", "Portfolio Risk", "Topological Analysis", "Markov Switching"]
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
        last_move = tr_window.iloc[-1] / tr_window.iloc[-2] - 1
        last_move = last_move.dropna()
        top = pd.concat([last_move.nlargest(5), last_move.nsmallest(5)]).drop_duplicates().sort_values()
        fig = go.Figure(
            go.Bar(
                x=top.values * 100, y=[f"{n}  ({v * 100:+.1f}%)" for n, v in top.items()], orientation="h",
                marker_color=[GREEN if v >= 0 else RED for v in top.values],
            )
        )
        fig.update_layout(xaxis_title="% return" + (" (incl. dividends)" if use_div else ""), yaxis_title=None)
        st.plotly_chart(
            style_fig(fig, 360, f"Latest month movers ({window.index[-1]:%b %Y})"), width="stretch"
        )

    c3, c4 = st.columns([3, 2])
    with c3.container(border=True):
        default_cmp = list(stats["Total Return"].nlargest(5).index)
        cmp_sel = st.multiselect("Compare stocks (rebased to 100)", list(stats.index), default=default_cmp)
        if cmp_sel:
            reb = tr_window[cmp_sel].apply(lambda s: s / s.dropna().iloc[0] * 100)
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

# ---- Tab PCA: principal component analysis --------------------------------------
with tab_pca:
    pca = run_pca(rets)
    if pca is None:
        st.info("PCA needs at least 3 stocks with 12+ months of returns in the selected period.")
    else:
        L, S_, ratio, pcs = pca["loadings"], pca["scores"], pca["ratio"], pca["names"]
        n_pc = len(pcs)
        cum = np.cumsum(ratio)
        n80 = int(np.argmax(cum >= 0.8)) + 1
        ew_al = ew_ret.reindex(S_.index)
        pc1_corr = np.corrcoef(S_["PC1"], ew_al)[0, 1]

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("PC1 variance explained", f"{ratio[0] * 100:.1f}%")
        p2.metric("PC1 + PC2", f"{cum[min(1, n_pc - 1)] * 100:.1f}%")
        p3.metric("Components for 80%", n80)
        p4.metric("PC1 vs equal-weighted index", f"ρ = {pc1_corr:.2f}")
        if pca["dropped"]:
            st.caption(
                f"Excluded (under 12 months of returns or no price movement): "
                + ", ".join(d.title() for d in pca["dropped"])
            )
        st.write("")

        # Row 1: weights + scree
        c1, c2 = st.columns([3, 2])
        with c1.container(border=True):
            pc_pick = st.selectbox(
                "Principal component", pcs[: min(10, n_pc)], index=0, key="pca_pc",
                help="Weights (loadings) show how strongly each stock moves with the component.",
            )
            w = L[pc_pick].sort_values()
            fig = go.Figure(
                go.Bar(
                    x=w.values, y=[n.title() for n in w.index], orientation="h",
                    marker_color=[GREEN if v >= 0 else RED for v in w.values],
                    hovertemplate="%{y}: %{x:.3f}<extra></extra>",
                )
            )
            fig.add_vline(x=0, line_color=GREY, line_width=1)
            fig.update_layout(xaxis_title="Weight (loading)", yaxis_title=None)
            idx = int(pc_pick[2:]) - 1
            st.plotly_chart(
                style_fig(fig, max(380, 22 * len(w) + 80), f"{pc_pick} weights by stock ({ratio[idx] * 100:.1f}% of variance)"),
                width="stretch",
            )
        with c2.container(border=True):
            k = min(10, n_pc)
            fig = go.Figure()
            fig.add_bar(x=pcs[:k], y=ratio[:k] * 100, name="Individual", marker_color=TEAL)
            fig.add_scatter(
                x=pcs[:k], y=cum[:k] * 100, name="Cumulative", mode="lines+markers",
                line=dict(color=NAVY, width=2.5),
            )
            fig.add_hline(y=80, line_dash="dot", line_color=GOLD)
            fig.update_layout(yaxis_title="Variance explained (%)", xaxis_title=None, yaxis_range=[0, 105])
            st.plotly_chart(style_fig(fig, 460, "Scree plot"), width="stretch")

        # Row 2: biplot + loadings heatmap
        c3, c4 = st.columns(2)
        with c3.container(border=True):
            if n_pc >= 2:
                sd = np.sqrt(pca["eig"])
                x, y = L["PC1"] * sd[0], L["PC2"] * sd[1]  # correlation of each stock with PC
                xs, ys = [], []
                for a, b in zip(x, y):
                    xs += [0, a, None]
                    ys += [0, b, None]
                fig = go.Figure()
                fig.add_shape(type="circle", x0=-1, y0=-1, x1=1, y1=1, line=dict(color="#D5DCE6", dash="dot"))
                fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#C9D1DC", width=1), hoverinfo="skip", showlegend=False)
                lab = (x**2 + y**2).nlargest(12).index
                fig.add_scatter(
                    x=x, y=y, mode="markers+text", text=[n.title() if n in lab else "" for n in x.index],
                    textposition="top center", hovertext=[n.title() for n in x.index],
                    marker=dict(size=10, color=TEAL, line=dict(width=1, color="white")),
                    hovertemplate="%{hovertext}<br>PC1 %{x:.2f} · PC2 %{y:.2f}<extra></extra>", showlegend=False,
                )
                fig.update_xaxes(range=[-1.15, 1.15], title=f"PC1 ({ratio[0] * 100:.0f}%)", zeroline=True, zerolinecolor="#D5DCE6")
                fig.update_yaxes(range=[-1.15, 1.15], title=f"PC2 ({ratio[1] * 100:.0f}%)", scaleanchor="x", zeroline=True, zerolinecolor="#D5DCE6")
                st.plotly_chart(style_fig(fig, 460, "Biplot: stock correlation with PC1 & PC2"), width="stretch")
        with c4.container(border=True):
            k4 = min(4, n_pc)
            hm = L[pcs[:k4]].sort_values("PC1")
            fig = px.imshow(
                hm.rename(index=str.title), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                text_auto=".2f" if len(hm) <= 20 else False,
            )
            fig.update_layout(coloraxis_colorbar=dict(title="Weight"))
            fig.update_xaxes(side="top")
            st.plotly_chart(style_fig(fig, 460, "Loadings heatmap (first 4 components)"), width="stretch")

        # Row 3: component scores over time
        with st.container(border=True):
            fig = go.Figure()
            for pc, colr in zip(pcs[:3], [TEAL, NAVY, GOLD]):
                fig.add_scatter(x=S_.index, y=S_[pc].cumsum(), name=pc, mode="lines", line=dict(color=colr, width=2.5))
            fig.add_hline(y=0, line_dash="dot", line_color=GREY)
            fig.update_layout(hovermode="x unified", yaxis_title="Cumulative score", xaxis_title=None)
            st.plotly_chart(style_fig(fig, 340, "Principal component scores over time (cumulative)"), width="stretch")
        st.caption(
            "PCA on standardised monthly returns of the selected stocks. PC1 is usually the broad-market factor "
            "(weights of the same sign = stocks moving together); later components capture sector or "
            "stock-specific splits. Thinly traded stocks load weakly because many of their months are flat."
        )

# ---- Tab Portfolio Risk: 15 risk measures for a combination of stocks --------------
with tab_risk:
    valid = [c for c in rets.columns if rets[c].notna().sum() >= 12 and rets[c].std() > 0]
    if len(valid) < 2:
        st.info("Portfolio risk needs at least 2 stocks with 12+ months of returns in the selected period.")
    else:
        a, b, c_ = st.columns([3, 1.4, 1.2])
        sel_p = a.multiselect("Stocks in portfolio", valid, default=valid, key="pr_sel")
        scheme = b.selectbox(
            "Weighting", ["Equal weight", "Inverse volatility", "Risk parity", "Custom"], key="pr_scheme"
        )
        rf = c_.number_input("Risk-free rate (% p.a.)", 0.0, 100.0, 0.0, 0.5, key="pr_rf") / 100

        if len(sel_p) < 2:
            st.info("Pick at least 2 stocks to build a portfolio.")
        else:
            rp = rets[sel_p]
            cov = rp.cov(min_periods=12).fillna(0.0) * 12
            vols = pd.Series(np.sqrt(np.diag(cov.values)), index=sel_p)
            if scheme == "Equal weight":
                w = pd.Series(1 / len(sel_p), index=sel_p)
            elif scheme == "Inverse volatility":
                iv = 1 / vols.replace(0, np.nan)
                w = (iv / iv.sum()).fillna(0)
            elif scheme == "Risk parity":
                w = pd.Series(risk_parity_weights(cov.values), index=sel_p)
            else:
                base = pd.DataFrame({"Weight (%)": round(100 / len(sel_p), 2)}, index=sel_p)
                ed = st.data_editor(base, key="pr_w_" + "|".join(sel_p), width="stretch")
                raw = ed["Weight (%)"].fillna(0).clip(lower=0)
                if raw.sum() <= 0:
                    st.warning("Weights must sum to more than 0; using equal weights.")
                    w = pd.Series(1 / len(sel_p), index=sel_p)
                else:
                    w = raw / raw.sum()

            pr = portfolio_returns(rp, w)
            m = portfolio_risk(pr, w, cov, rf)

            cards = [
                ("Return (CAGR)", pct(m["cagr"]), "Compound annual growth of the portfolio."),
                ("Volatility (ann.)", f"{m['vol'] * 100:.1f}%", "Std. dev. of monthly returns × √12."),
                ("Sharpe ratio", f"{m['sharpe']:.2f}", "Excess return per unit of total risk."),
                ("Sortino ratio", f"{m['sortino']:.2f}", "Excess return per unit of downside risk."),
                ("Max drawdown", pct(m["mdd"]), "Worst peak-to-trough fall."),
                ("Calmar ratio", f"{m['calmar']:.2f}", "CAGR ÷ |max drawdown|."),
                ("Downside deviation", f"{m['ds_dev'] * 100:.1f}%", "Annualised volatility of below-target months only."),
                ("VaR 95% (monthly)", pct(m["var95"]), "Historical: 1-in-20 worst month."),
                ("CVaR 95% (monthly)", pct(m["cvar95"]), "Average loss in the worst 5% of months."),
                ("Parametric VaR 95%", pct(m["pvar95"]), "Normal-distribution estimate of the 1-in-20 month."),
                ("Skewness", f"{m['skew']:.2f}", "Negative = longer left (loss) tail."),
                ("Excess kurtosis", f"{m['kurt']:.2f}", "Above 0 = fatter tails than a normal distribution."),
                ("Diversification ratio", f"{m['div_ratio']:.2f}", "Weighted avg. stock vol ÷ portfolio vol; higher = more diversification."),
                ("Avg. pairwise correlation", f"{m['avg_corr']:.2f}", "Mean correlation between the chosen stocks."),
                ("Effective no. of holdings", f"{m['eff_n']:.1f}", "1 ÷ Σw²; low = concentrated."),
            ]
            for row in range(3):
                cols = st.columns(5)
                for col, (lab, val, tip) in zip(cols, cards[row * 5: row * 5 + 5]):
                    col.metric(lab, val, help=tip)
            st.write("")

            # Row 1: weight vs risk contribution + drawdown
            g1, g2 = st.columns([3, 2])
            with g1.container(border=True):
                mrc = cov.values @ w.values
                rc = pd.Series(w.values * mrc / (w.values @ mrc), index=sel_p).sort_values(ascending=False)
                fig = go.Figure()
                fig.add_bar(x=[n.title() for n in rc.index], y=w[rc.index] * 100, name="Weight", marker_color=GREY)
                fig.add_bar(x=[n.title() for n in rc.index], y=rc * 100, name="Share of portfolio risk", marker_color=TEAL)
                fig.update_layout(barmode="group", yaxis_title="%", xaxis_title=None)
                st.plotly_chart(style_fig(fig, 380, "Capital weight vs. risk contribution"), width="stretch")
            with g2.container(border=True):
                dd = (m["nav"] / m["nav"].cummax() - 1) * 100
                fig = go.Figure(
                    go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=RED), fillcolor="rgba(209,73,91,.2)")
                )
                fig.update_layout(yaxis_title="Drawdown (%)")
                st.plotly_chart(style_fig(fig, 380, "Portfolio drawdown from peak"), width="stretch")

            # Row 2: return distribution with VaR + rolling volatility
            g3, g4 = st.columns(2)
            with g3.container(border=True):
                fig = go.Figure(go.Histogram(x=pr * 100, nbinsx=25, marker_color=TEAL))
                fig.add_vline(x=m["var95"] * 100, line_color=GOLD, line_dash="dash", annotation_text="VaR 95%")
                fig.add_vline(x=m["cvar95"] * 100, line_color=RED, line_dash="dash", annotation_text="CVaR 95%")
                fig.update_layout(showlegend=False, xaxis_title="Monthly return (%)", yaxis_title="Months")
                st.plotly_chart(style_fig(fig, 340, "Return distribution & tail risk"), width="stretch")
            with g4.container(border=True):
                if len(pr) >= 13:
                    rv = pr.rolling(12).std().dropna() * np.sqrt(12) * 100
                    fig = go.Figure(go.Scatter(x=rv.index, y=rv, line=dict(color=NAVY, width=2.5)))
                    fig.add_hline(y=m["vol"] * 100, line_dash="dot", line_color=GREY)
                    fig.update_layout(showlegend=False, yaxis_title="Volatility (%)", xaxis_title=None)
                    st.plotly_chart(style_fig(fig, 340, "Rolling 12-month volatility"), width="stretch")
                else:
                    st.info("Rolling volatility needs 13+ months of data.")

            st.caption(
                "Historical, in-sample risk from monthly prices; weights are re-normalised in months before a stock "
                "has a price. VaR/CVaR are monthly and shown as returns (negative = loss). "
                "Not investment advice."
            )

# ---- Advanced Analysis > Topological analysis ---------------------------------------------
with tab_tda:
    r_t = clean_returns(rets)
    if r_t is None:
        st.info("Topological analysis needs at least 4 stocks with 12+ months of returns in the selected period.")
    else:
        D = corr_distance(r_t)
        tnames = [c.title() for c in r_t.columns]
        h0, h1, mst = rips_persistence(D)
        S_t = topo_summary(h0, h1, mst)
        deg = np.zeros(len(tnames), dtype=int)
        for i, j, _ in mst:
            deg[i] += 1
            deg[j] += 1
        hub = tnames[int(deg.argmax())]
        isolated = tnames[int(D.mean(axis=1).argmax())]

        max_w = min(60, len(r_t) - 1)
        if max_w >= 13:
            win = st.slider("Rolling window for topology over time (months)", 12, max_w, min(24, max_w), key="tda_win")
            rt = rolling_topology(r_t, win)
        else:
            win, rt = None, pd.DataFrame()

        cohesion_txt, cohesion_sub = "–", None
        if len(rt) >= 5:
            pctl = float((rt["mst_mean"] <= rt["mst_mean"].iloc[-1]).mean())
            cohesion_txt = "Tightly coupled" if pctl <= 0.2 else ("Dispersed" if pctl >= 0.8 else "Normal")
            cohesion_sub = f"{pctl * 100:.0f}th percentile of history"

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Stocks analysed", len(tnames), help="Stocks with 12+ months of returns and some price movement.")
        a2.metric("Avg. link length (cohesion)", f"{S_t['mst_mean']:.2f}",
                  help="Mean length of the minimum-spanning-tree links. Lower = stocks move together more.")
        a3.metric("Isolation gap", f"{S_t['h0_max']:.2f}",
                  help="Longest H0 bar: the distance at which the last, most separate cluster joins the market.")
        a4.metric("Loops found (H1)", S_t["h1_n"],
                  help="Rings of stocks that are linked in a cycle without a shortcut: alternative diversification paths.")
        a5.metric("Longest loop persistence", f"{S_t['h1_max']:.3f}", help="Persistence of the most robust H1 loop.")
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Total cluster persistence (H0)", f"{S_t['h0_total']:.1f}", help="Sum of all H0 bar lengths: overall market fragmentation.")
        b2.metric("Total loop persistence (H1)", f"{S_t['h1_total']:.2f}", help="Sum of all H1 bar lengths.")
        b3.metric("Persistent entropy (H1)", f"{S_t['h1_ent']:.2f}", help="Higher = loop persistence spread over many small loops; lower = a few dominant loops.")
        b4.metric("Network hub", hub, help="Stock with most links in the minimum spanning tree.")
        b5.metric("Most isolated stock", isolated, help="Largest average correlation distance to the other stocks.")
        if cohesion_sub:
            st.caption(f"Latest {win}-month window: **{cohesion_txt}** ({cohesion_sub}). Isolated/peripheral stock above is from the full period.")
        st.write("")

        # Row 1: persistence diagram + barcode
        t1, t2 = st.columns(2)
        with t1.container(border=True):
            mx = max([d for _, d in h0] + [d for _, d in h1] + [0.1]) * 1.08
            fig = go.Figure()
            fig.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color="#C9D1DC", dash="dot"), showlegend=False, hoverinfo="skip")
            fig.add_scatter(
                x=[b for b, _ in h0], y=[d for _, d in h0], mode="markers", name="H0 · clusters merging",
                marker=dict(color=NAVY, size=8, opacity=0.8),
                hovertemplate="Born %{x:.2f} · dies %{y:.2f}<extra>H0</extra>",
            )
            if h1:
                fig.add_scatter(
                    x=[b for b, _ in h1], y=[d for _, d in h1], mode="markers", name="H1 · loops",
                    marker=dict(color=TEAL, size=10, symbol="diamond", line=dict(width=1, color="white")),
                    hovertemplate="Born %{x:.2f} · dies %{y:.2f}<extra>H1</extra>",
                )
            fig.update_layout(xaxis_title="Birth (correlation distance)", yaxis_title="Death (correlation distance)")
            st.plotly_chart(style_fig(fig, 420, "Persistence diagram (far from the diagonal = real structure)"), width="stretch")
        with t2.container(border=True):
            fig = go.Figure()
            bars0 = sorted(h0, key=lambda b: -(b[1] - b[0]))[:15]
            xs, ys = [], []
            for n_, (b, d) in enumerate(bars0):
                xs += [b, d, None]
                ys += [n_, n_, None]
            fig.add_scatter(x=xs, y=ys, mode="lines", name="H0 (15 longest)", line=dict(color=NAVY, width=4), hoverinfo="skip")
            if h1:
                xs, ys = [], []
                off = len(bars0) + 1
                for n_, (b, d) in enumerate(sorted(h1, key=lambda b: -(b[1] - b[0]))[:25]):
                    xs += [b, d, None]
                    ys += [off + n_, off + n_, None]
                fig.add_scatter(x=xs, y=ys, mode="lines", name="H1 (25 longest)", line=dict(color=TEAL, width=4), hoverinfo="skip")
            fig.update_yaxes(showticklabels=False, title="Features (longest first)", autorange="reversed")
            fig.update_layout(xaxis_title="Correlation distance threshold")
            st.plotly_chart(style_fig(fig, 420, "Persistence barcode"), width="stretch")

        # Row 2: Betti curves + MST network
        t3, t4 = st.columns(2)
        with t3.container(border=True):
            eps = np.linspace(0, float(D.max()) * 1.02, 200)
            beta0, beta1 = betti_curves(h0, h1, eps)
            fig = go.Figure()
            fig.add_scatter(x=eps, y=beta0, name="β0 · separate clusters", line=dict(color=NAVY, width=2.5, shape="hv"))
            fig.add_scatter(
                x=eps, y=beta1, name="β1 · loops", line=dict(color=TEAL, width=2.5, shape="hv"),
                fill="tozeroy", fillcolor="rgba(19,168,158,.15)",
            )
            fig.update_layout(xaxis_title="Correlation distance threshold", yaxis_title="Count", hovermode="x unified")
            st.plotly_chart(style_fig(fig, 420, "Betti curves: clusters and loops as the threshold grows"), width="stretch")
        with t4.container(border=True):
            xy = mds_layout(D)
            ex, ey = [], []
            for i, j, _ in mst:
                ex += [xy[i, 0], xy[j, 0], None]
                ey += [xy[i, 1], xy[j, 1], None]
            fig = go.Figure()
            fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color="#B8C2D0", width=1.5), hoverinfo="skip", showlegend=False)
            fig.add_scatter(
                x=xy[:, 0], y=xy[:, 1], mode="markers+text", text=tnames, textposition="top center", textfont=dict(size=10),
                marker=dict(size=10 + 4 * deg, color=deg, colorscale="Teal", showscale=True, colorbar=dict(title="Links"),
                            line=dict(width=1, color="white")),
                customdata=deg, hovertemplate="%{text}<br>%{customdata} links in the tree<extra></extra>", showlegend=False,
            )
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            st.plotly_chart(style_fig(fig, 420, "Market network (minimum spanning tree)"), width="stretch")

        # Row 3: topology over time
        with st.container(border=True):
            if len(rt) < 3:
                st.info("Rolling topology needs a longer period (about 14+ months) and at least 5 stocks that trade within each window.")
            else:
                fig = make_subplots(
                    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=("Equal-weighted index", f"Cohesion: avg. link length ({win}-month window)", f"Total loop persistence, H1 ({win}-month window)"),
                )
                fig.add_scatter(x=ew_index.index, y=ew_index, line=dict(color=NAVY, width=2.5), row=1, col=1)
                fig.add_scatter(x=rt.index, y=rt["mst_mean"], line=dict(color=TEAL, width=2.5), row=2, col=1)
                fig.add_hline(y=float(rt["mst_mean"].median()), line_dash="dot", line_color=GREY, row=2, col=1)
                fig.add_scatter(x=rt.index, y=rt["h1_total"], line=dict(color=GOLD, width=2.5), row=3, col=1)
                fig.add_hline(y=float(rt["h1_total"].median()), line_dash="dot", line_color=GREY, row=3, col=1)
                fig.update_layout(showlegend=False, hovermode="x unified")
                st.plotly_chart(style_fig(fig, 640, "Topology over time"), width="stretch")
                st.caption("Dips in link length mean stocks are moving together (typical of market-wide stress or a single dominant driver); rises mean the market is more dispersed. The dotted line is the median.")

        # Row 4: Mapper graph + strongest links
        t5, t6 = st.columns([3, 2])
        with t5.container(border=True):
            m1, m2, m3 = st.columns(3)
            n_int = m1.slider("Slices of market return", 4, 12, 8, key="map_int")
            ovl = m2.slider("Overlap (%)", 20, 70, 50, 5, key="map_ovl") / 100
            cut = m3.slider("Cluster cut (distance percentile)", 40, 95, 70, 5, key="map_cut")
            lens = ew_ret.reindex(r_t.index).values
            nodes, edges, comps = mapper_graph(r_t.values, lens, n_int, ovl, cut)
            loops = len(edges) - len(nodes) + comps
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Mapper nodes", len(nodes), help="Groups of similar months.")
            q2.metric("Links", len(edges))
            q3.metric("Separate pieces", comps, help="Disconnected parts: market states that never overlap.")
            q4.metric("Loops", loops, help="Cycles in the Mapper graph: the market leaves a state and returns to it by another route.")
            if nodes:
                per = {}
                pos = []
                for nd in nodes:
                    per.setdefault(nd["interval"], []).append(nd)
                for a, lst in per.items():
                    for n_, nd in enumerate(lst):
                        pos.append((nd["lens"] * 100, n_ - (len(lst) - 1) / 2))
                ex, ey = [], []
                for i, j, _ in edges:
                    ex += [pos[i][0], pos[j][0], None]
                    ey += [pos[i][1], pos[j][1], None]
                members = [sorted(nd["members"]) for nd in nodes]
                dates = r_t.index
                fig = go.Figure()
                fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color="#B8C2D0", width=1.5), hoverinfo="skip", showlegend=False)
                fig.add_scatter(
                    x=[p[0] for p in pos], y=[p[1] for p in pos], mode="markers",
                    marker=dict(
                        size=[8 + 5 * np.sqrt(len(m)) for m in members], color=[nd["lens"] * 100 for nd in nodes],
                        colorscale="RdYlGn", cmid=0, showscale=True, colorbar=dict(title="Avg. return %"),
                        line=dict(width=1, color="white"),
                    ),
                    text=[f"{len(m)} months · {dates[m[0]]:%b %Y} to {dates[m[-1]]:%b %Y}" for m in members],
                    hovertemplate="%{text}<br>Avg. market return %{x:.1f}%<extra></extra>", showlegend=False,
                )
                fig.update_xaxes(title="Equal-weighted market return (%)")
                fig.update_yaxes(visible=False)
                st.plotly_chart(style_fig(fig, 400, "Mapper graph of market states (months)"), width="stretch")
        with t6.container(border=True):
            st.markdown("**Closest stock pairs in the network**")
            mt = pd.DataFrame(
                [{"Stock A": tnames[i], "Stock B": tnames[j], "Distance": d, "Correlation": 1 - d * d / 2}
                 for i, j, d in sorted(mst, key=lambda m: m[2])[:10]]
            )
            st.dataframe(mt.style.format({"Distance": "{:.2f}", "Correlation": "{:+.2f}"}), hide_index=True, width="stretch")
            dg = pd.Series(deg, index=tnames).sort_values().tail(8)
            fig = go.Figure(go.Bar(x=dg.values, y=dg.index, orientation="h", marker_color=TEAL))
            fig.update_layout(xaxis_title="Links in the tree", yaxis_title=None)
            st.plotly_chart(style_fig(fig, 290, "Most connected stocks (network hubs)"), width="stretch")
        st.caption(
            "Distance between two stocks = √(2(1 − correlation)) of monthly returns. H0 tracks clusters of stocks merging as the "
            "threshold grows; H1 tracks loops. Thinly traded stocks have many flat months and so look distant from the rest."
        )

# ---- Advanced Analysis > Markov switching ---------------------------------------------------
with tab_ms:
    label_to_col = {c.title(): c for c in rets.columns if rets[c].notna().sum() >= 40 and rets[c].std() > 0}
    ms1, ms2 = st.columns([3, 2])
    src = ms1.selectbox("Series to model", ["Equal-weighted portfolio (selected stocks)"] + list(label_to_col), key="ms_src")
    crit_lbl = ms2.radio("Model-selection criterion", ["BIC (default)", "AIC"], horizontal=True, key="ms_crit",
                         help="BIC penalises extra stages more heavily than AIC, so it tends to pick simpler models.")
    crit = "bic" if crit_lbl.startswith("BIC") else "aic"
    ser = ew_ret.iloc[1:] if src.startswith("Equal") else rets[label_to_col[src]].dropna()
    ser = ser.astype(float)

    if len(ser) < 24:
        st.info("Markov switching needs at least 24 monthly returns (36 / 48 to test 3 / 4 stages). Widen the period.")
    else:
        best_k, fits = select_regime_model(ser.values, crit)
        k = best_k
        f = fits[k]
        P, gamma, filt = f["P"], f["gamma"], f["alpha"][-1]
        nm = stage_names(f["mu"], f["var"])
        labels = [f"Stage {i + 1} · {nm[i]}" for i in range(k)]
        short = [f"S{i + 1} · {nm[i]}" for i in range(k)]
        cols_ = REG_COLORS[k]
        dom = gamma.argmax(axis=1)
        stay = np.diag(P)
        dur = 1 / (1 - stay)
        w_, v_ = np.linalg.eig(P.T)
        stat = np.real(v_[:, np.argmin(np.abs(w_ - 1))])
        stat = stat / stat.sum()
        cur = int(filt.argmax())
        p_change = float(1 - filt @ stay)
        dest = np.where(np.arange(k) != cur, P[cur], -1).argmax()
        mu_a, sd_a = (1 + f["mu"]) ** 12 - 1, np.sqrt(f["var"]) * np.sqrt(12)

        st.success(
            f"**Best model: {k} stages** (lowest {crit.upper()} among {', '.join(str(x) for x in fits)}-stage candidates "
            f"whose stages are all visited for a meaningful number of months)."
        )
        # model comparison table
        cmp_ = pd.DataFrame(
            {
                "Stages": list(fits),
                "Log-likelihood": [fits[x]["ll"] for x in fits],
                "Parameters": [fits[x]["n_params"] for x in fits],
                "AIC": [fits[x]["aic"] for x in fits],
                "BIC": [fits[x]["bic"] for x in fits],
                "Smallest stage (months)": [fits[x]["occupancy"].min() for x in fits],
                "Stable": ["✓" if fits[x]["stable"] else "✗ too few months in a stage" for x in fits],
                "Selected": ["◀ best" if x == k else "" for x in fits],
            }
        )
        miss = [x for x in (2, 3, 4) if x not in fits]
        if miss:
            st.caption("Not tested (too few observations): " + ", ".join(f"{x}-stage" for x in miss))

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Stages selected", k, help="Chosen by comparing 2, 3 and 4-stage models.")
        c2.metric("Current stage", f"Stage {cur + 1}: {nm[cur]}", f"{filt[cur] * 100:.0f}% confidence", delta_color="off")
        c3.metric("Chance of changing stage next month", f"{p_change * 100:.1f}%", help="Probability that next month is in a different stage than the current one.")
        c4.metric("Most likely stage if it changes", f"Stage {dest + 1}: {nm[dest]}", f"{P[cur, dest] * 100:.0f}% chance next month", delta_color="off")
        c5.metric("Expected time in current stage", f"{dur[cur]:.1f} months", help="1 ÷ (1 − probability of staying).")
        d1_, d2_, d3_, d4_, d5_ = st.columns(5)
        d1_.metric("Chance of staying next month", f"{(1 - p_change) * 100:.1f}%")
        d2_.metric("Most persistent stage", f"Stage {int(dur.argmax()) + 1}: {nm[int(dur.argmax())]}", f"{dur.max():.1f} months on average", delta_color="off")
        d3_.metric("Stage changes in sample", int((np.diff(dom) != 0).sum()))
        d4_.metric("Time in highest-return stage", f"{(dom == k - 1).mean() * 100:.0f}%", help=f"Share of months classified as {labels[-1]} (the highest-return stage).")
        d5_.metric("Log-likelihood", f"{f['ll']:.1f}")
        st.write("")

        # Row 1: series by stage + model selection
        g1, g2 = st.columns([3, 2])
        with g1.container(border=True):
            lvl = (1 + ser).cumprod() * 100
            fig = go.Figure()
            start_i = 0
            for t_ in range(1, len(dom) + 1):
                if t_ == len(dom) or dom[t_] != dom[start_i]:
                    x1 = ser.index[t_] if t_ < len(dom) else ser.index[-1]
                    fig.add_vrect(x0=ser.index[start_i], x1=x1, fillcolor=_rgba(cols_[dom[start_i]], 0.18), line_width=0, layer="below")
                    start_i = t_
            fig.add_scatter(x=lvl.index, y=lvl, mode="lines", line=dict(color=NAVY, width=2.5), showlegend=False, hovertemplate="%{x|%b %Y}: %{y:.1f}<extra></extra>")
            for i in range(k):  # legend entries
                fig.add_scatter(x=[None], y=[None], mode="markers", marker=dict(size=10, color=cols_[i], symbol="square"), name=labels[i])
            fig.update_layout(yaxis_title="Cumulative value (start = 100)", yaxis_type="log")
            st.plotly_chart(style_fig(fig, 400, "Market history coloured by most likely stage"), width="stretch")
        with g2.container(border=True):
            fig = go.Figure()
            fig.add_scatter(x=list(fits), y=[fits[x]["aic"] for x in fits], mode="lines+markers", name="AIC", line=dict(color=GOLD, width=2.5))
            fig.add_scatter(x=list(fits), y=[fits[x]["bic"] for x in fits], mode="lines+markers", name="BIC", line=dict(color=NAVY, width=2.5))
            fig.add_scatter(x=[k], y=[f[crit]], mode="markers", name="Selected", marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=3, color=GREEN)))
            fig.update_xaxes(dtick=1, title="Number of stages")
            fig.update_layout(yaxis_title="Information criterion (lower is better)")
            st.plotly_chart(style_fig(fig, 400, "Choosing the number of stages"), width="stretch")
        st.dataframe(
            cmp_.style.format({"Log-likelihood": "{:.1f}", "AIC": "{:.1f}", "BIC": "{:.1f}", "Smallest stage (months)": "{:.1f}"}),
            hide_index=True, width="stretch",
        )

        # Row 2: probabilities over time + transition matrix
        g3, g4 = st.columns([3, 2])
        with g3.container(border=True):
            fig = go.Figure()
            for i in range(k):
                fig.add_scatter(
                    x=ser.index, y=gamma[:, i] * 100, stackgroup="p", name=labels[i], mode="lines",
                    line=dict(width=0.5, color=cols_[i]), fillcolor=_rgba(cols_[i], 0.75),
                    hovertemplate="%{y:.0f}%<extra>" + labels[i] + "</extra>",
                )
            fig.update_layout(yaxis_title="Probability (%)", yaxis_range=[0, 100], hovermode="x unified")
            st.plotly_chart(style_fig(fig, 360, "Probability of each stage over time (smoothed)"), width="stretch")
        with g4.container(border=True):
            fig = px.imshow(
                P, x=short, y=short, text_auto=".0%", color_continuous_scale="Teal", zmin=0, zmax=1, aspect="auto",
                labels=dict(x="To stage (next month)", y="From stage (this month)", color="Prob."),
            )
            fig.update_xaxes(side="top")
            st.plotly_chart(style_fig(fig, 360, "Probability of moving between stages"), width="stretch")

        # Row 3: stage profile + outlook
        g5, g6 = st.columns(2)
        with g5.container(border=True):
            fig = go.Figure()
            fig.add_bar(x=short, y=mu_a * 100, name="Return (ann.)", marker_color=cols_)
            fig.add_scatter(x=short, y=sd_a * 100, name="Volatility (ann.)", mode="lines+markers", line=dict(color=NAVY, width=2.5))
            fig.add_hline(y=0, line_color=GREY, line_width=1)
            fig.update_layout(yaxis_title="% per year")
            st.plotly_chart(style_fig(fig, 360, "What each stage looks like"), width="stretch")
        with g6.container(border=True):
            hz = [0, 1, 3, 6, 12]
            hp = np.array([filt @ np.linalg.matrix_power(P, h) for h in hz])
            xl = ["Now"] + [f"+{h}m" for h in hz[1:]]
            fig = go.Figure()
            for i in range(k):
                fig.add_bar(x=xl, y=hp[:, i] * 100, name=labels[i], marker_color=cols_[i], hovertemplate="%{y:.0f}%<extra>" + labels[i] + "</extra>")
            fig.update_layout(barmode="stack", yaxis_title="Probability (%)", yaxis_range=[0, 100])
            st.plotly_chart(style_fig(fig, 360, "Outlook: stage probabilities ahead"), width="stretch")

        # Tables
        prof = pd.DataFrame(
            {
                "Stage": labels,
                "Months": gamma.sum(axis=0),
                "% of time": gamma.mean(axis=0),
                "Mean monthly return": f["mu"],
                "Monthly volatility": np.sqrt(f["var"]),
                "Annualised return": mu_a,
                "Chance of staying": stay,
                "Chance of leaving": 1 - stay,
                "Expected duration (months)": dur,
                "Long-run share of time": stat,
            }
        ).set_index("Stage")
        st.dataframe(
            prof.style.format(
                {"Months": "{:.0f}", "% of time": "{:.0%}", "Mean monthly return": "{:+.2%}", "Monthly volatility": "{:.2%}",
                 "Annualised return": "{:+.1%}", "Chance of staying": "{:.0%}", "Chance of leaving": "{:.0%}",
                 "Expected duration (months)": "{:.1f}", "Long-run share of time": "{:.0%}"}
            ),
            width="stretch",
        )
        tm = pd.DataFrame(P, index=[f"From {s}" for s in short], columns=[f"To {s}" for s in short])
        st.dataframe(tm.style.format("{:.1%}"), width="stretch")
        st.download_button(
            "⬇ Download stage probabilities (CSV)",
            pd.DataFrame(gamma, index=ser.index, columns=labels).assign(**{"Most likely stage": [labels[i] for i in dom]}).to_csv().encode(),
            "luse_stage_probabilities.csv", "text/csv",
        )
        st.caption(
            "Gaussian Markov-switching model: each stage has its own mean and volatility of monthly returns, and the market moves "
            "between stages with the fitted transition probabilities (Hamilton filter, EM estimation, 12 random starts per model). "
            "Stages are numbered from lowest to highest mean return and named from their own return and volatility. A model is only eligible if every stage holds at least "
            "3 months (4% of the sample). Thin trading can show up as its own low-volatility stage. In-sample, not investment advice."
        )

# ---- Tab Dividends: dividend analysis ------------------------------------------------
with tab_div:
    types_tab = div_types if use_div else (sorted(divs["Type"].unique()) if not divs.empty else [])
    if divs.empty:
        st.info("No dividend sheet found in the workbook (needs STOCK, DIVIDEND and EX DIVIDEND DATE columns).")
    elif not types_tab:
        st.info("Tick at least one dividend type in the sidebar.")
    else:
        dv = divs[
            divs["Type"].isin(types_tab) & divs["Stock"].isin(selected)
            & divs["Date"].between(window.index[0], window.index[-1])
        ].copy()
        if dv.empty:
            st.info("No dividends were paid by the selected stocks in this period.")
        else:
            dv["Year"] = dv["Date"].dt.year
            # monthly dividend matrix on the full price calendar -> trailing-12-month (TTM) yield
            dm_full = (
                divs[divs["Type"].isin(types_tab)].groupby(["Date", "Stock"])["Dividend"].sum().unstack("Stock")
                .reindex(index=data.index, columns=data.columns).fillna(0.0)
            )
            ttm_y = (dm_full.rolling(12).sum() / data).replace([np.inf, -np.inf], np.nan)
            ttm_y = ttm_y.loc[window.index, selected]
            latest_y = ttm_y.iloc[-1].dropna()
            latest_y = latest_y[latest_y > 0].sort_values(ascending=False)
            payers = sorted(dv["Stock"].unique())

            # price-only vs dividend-inclusive CAGR for dividend payers
            tr_d = total_return_prices(data, divs, types_tab).loc[window.index, selected]
            cg = pd.DataFrame(
                {
                    "Price": {c: annualised(window[c]) for c in payers},
                    "Total": {c: annualised(tr_d[c]) for c in payers},
                }
            ).dropna()
            cg["Dividends"] = cg["Total"] - cg["Price"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Dividend payments", f"{len(dv):,}", help="Individual payments in the selected period.")
            k2.metric("Stocks paying", f"{len(payers)} of {len(selected)}")
            if len(latest_y):
                k3.metric("Highest TTM yield", f"{latest_y.iloc[0] * 100:.1f}%", latest_y.index[0].title(), delta_color="off")
            else:
                k3.metric("Highest TTM yield", "–", help="No dividends in the last 12 months of the period.")
            k4.metric(
                "Avg. return added by dividends",
                f"{cg['Dividends'].mean() * 100:+.1f} pp / yr" if len(cg) else "–",
                help="Average gap between annualised total return and price-only return, across paying stocks (12+ months of data needed).",
            )
            st.write("")

            # Row 1: DPS by year + TTM yield ranking
            d1, d2 = st.columns([3, 2])
            with d1.container(border=True):
                by_year = dv.groupby(["Year", "Stock"], as_index=False)["Dividend"].sum()
                order = by_year.groupby("Stock")["Dividend"].sum().sort_values(ascending=False).index
                by_year["Stock"] = pd.Categorical(by_year["Stock"], categories=order, ordered=True)
                by_year["Name"] = by_year["Stock"].astype(str).str.title()
                fig = px.bar(
                    by_year.sort_values("Stock"), x="Year", y="Dividend", color="Name", color_discrete_sequence=PALETTE,
                    labels={"Dividend": "ZMW per share", "Name": ""},
                )
                fig.update_layout(barmode="stack", bargap=0.25, xaxis=dict(dtick=1))
                st.plotly_chart(style_fig(fig, 400, "Dividends per share paid, by year"), width="stretch")
            with d2.container(border=True):
                if len(latest_y):
                    ly = latest_y.sort_values()
                    fig = go.Figure(
                        go.Bar(
                            x=ly.values * 100, y=[n.title() for n in ly.index], orientation="h", marker_color=TEAL,
                            text=[f"{v * 100:.1f}%" for v in ly.values], textposition="outside", cliponaxis=False,
                        )
                    )
                    fig.update_layout(xaxis_title="Trailing 12-month dividend yield (%)", yaxis_title=None)
                    st.plotly_chart(
                        style_fig(fig, 400, f"Current dividend yield ({window.index[-1]:%b %Y})"), width="stretch"
                    )
                else:
                    st.info("No stock paid a dividend in the last 12 months of the period.")

            # Row 2: consistency heatmap + dividend vs price contribution
            d3, d4 = st.columns([3, 2])
            with d3.container(border=True):
                years = list(range(window.index[0].year, window.index[-1].year + 1))
                dps = dv.pivot_table(index="Stock", columns="Year", values="Dividend", aggfunc="sum").reindex(columns=years)
                avg_px = window.groupby(window.index.year).mean().reindex(years).T.reindex(dps.index)
                yld = (dps / avg_px * 100).replace([np.inf, -np.inf], np.nan)
                yld = yld.loc[dps.sum(axis=1).sort_values().index]
                txt = yld.apply(lambda col: col.map(lambda v: "" if pd.isna(v) else f"{v:.1f}"))
                fig = go.Figure(
                    go.Heatmap(
                        z=yld.values, x=[str(y) for y in years], y=[n.title() for n in yld.index],
                        text=txt.values, texttemplate="%{text}", colorscale="Teal", hoverongaps=False,
                        colorbar=dict(title="Yield %"),
                        hovertemplate="%{y} · %{x}<br>Yield on avg. price: %{z:.1f}%<extra></extra>",
                    )
                )
                fig.update_xaxes(type="category", side="top")
                st.plotly_chart(
                    style_fig(fig, max(340, 30 * len(yld) + 120), "Dividend consistency — annual yield on average price (blank = no dividend)"),
                    width="stretch",
                )
            with d4.container(border=True):
                if len(cg):
                    cs = cg.sort_values("Total")
                    nm = [n.title() for n in cs.index]
                    fig = go.Figure()
                    fig.add_bar(x=cs["Price"] * 100, y=nm, orientation="h", name="Price only", marker_color=NAVY)
                    fig.add_bar(x=cs["Dividends"] * 100, y=nm, orientation="h", name="Added by dividends", marker_color=GREEN)
                    fig.update_layout(barmode="relative", xaxis_title="Annualised return (%)", yaxis_title=None)
                    st.plotly_chart(
                        style_fig(fig, max(340, 30 * len(cs) + 120), "Annual return: price vs dividends"), width="stretch"
                    )
                else:
                    st.info("Needs 12+ months of data for a paying stock.")

            # Row 3: TTM yield history
            with st.container(border=True):
                label_to_col = {p.title(): p for p in payers}
                pick_y = st.multiselect(
                    "Stocks for yield history", list(label_to_col),
                    default=[n.title() for n in latest_y.index[:5]] or list(label_to_col)[:5],
                    key="div_hist",
                )
                if pick_y:
                    hist = ttm_y[[label_to_col[n] for n in pick_y]].mul(100)
                    hist.columns = [c.title() for c in hist.columns]
                    fig = px.line(hist, color_discrete_sequence=PALETTE)
                    fig.update_layout(hovermode="x unified", legend_title_text="", yaxis_title="TTM yield (%)", xaxis_title=None)
                    st.plotly_chart(style_fig(fig, 360, "Trailing 12-month dividend yield over time"), width="stretch")
            st.caption(
                "Yield = dividends with an ex-date in the last 12 months ÷ the month-end price. Dividends are cash per share "
                "in ZMW and come from the dividend sheet; dividend types counted: " + ", ".join(t.title() for t in types_tab) + ". "
                "Unusually large yields usually point to a data issue (price split or a mismatched dividend), so check the "
                "audit table in the Data tab."
            )

# ---- Tab 4: stock explorer ---------------------------------------------------
with tab4:
    pick = st.selectbox("Select a stock", list(stats.index), index=list(stats.index).index(best))
    s = window[pick].dropna()
    t = tr_window[pick].dropna()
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
        if use_div:
            dv = divs[(divs["Stock"] == pick) & divs["Type"].isin(div_types)].groupby("Date")["Dividend"].sum()
            dv = dv[dv.index.isin(s.index)]
            if len(dv):
                fig.add_scatter(
                    x=dv.index, y=s.loc[dv.index], mode="markers", name="Dividend",
                    marker=dict(symbol="diamond", size=11, color=GREEN, line=dict(width=1, color="white")),
                    customdata=dv.values, hovertemplate="Dividend: ZMW %{customdata:.2f}<extra></extra>",
                )
        fig.update_layout(hovermode="x unified", yaxis_title="ZMW")
        st.plotly_chart(style_fig(fig, 340, f"{pick} — price & moving averages"), width="stretch")
    with c2.container(border=True):
        r = t.pct_change().dropna() * 100
        fig = px.histogram(r, nbins=30, color_discrete_sequence=[TEAL])
        fig.update_layout(showlegend=False, xaxis_title="Monthly return (%)", yaxis_title="Months")
        st.plotly_chart(style_fig(fig, 340, "Return distribution"), width="stretch")
    with st.container(border=True):
        dd = (t / t.cummax() - 1) * 100
        fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=RED), fillcolor="rgba(209,73,91,.2)"))
        fig.update_layout(yaxis_title="Drawdown (%)")
        st.plotly_chart(style_fig(fig, 240, "Drawdown from peak"), width="stretch")

# ---- Tab 5: data -----------------------------------------------------------------
with tab5:
    fmt = {
        "Last Price (ZMW)": "{:,.2f}", "Total Return": "{:+.1%}", "Price Return": "{:+.1%}",
        "Dividend Return": "{:+.1%}", "CAGR": "{:+.1%}",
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
    if use_div:
        with st.expander("Dividend contribution by month (audit)"):
            dd_ = divs[divs["Type"].isin(div_types) & divs["Stock"].isin(selected)]
            dd_ = dd_.groupby(["Date", "Stock"], as_index=False).agg(Dividend=("Dividend", "sum"), Type=("Type", "first"))
            dd_ = dd_[dd_["Date"].between(window.index[0], window.index[-1])]
            prev = window.shift(1)
            pnow = [window.at[d, s_] if d in window.index else np.nan for d, s_ in zip(dd_["Date"], dd_["Stock"])]
            pold = [prev.at[d, s_] if d in window.index else np.nan for d, s_ in zip(dd_["Date"], dd_["Stock"])]
            dd_["Prev price"], dd_["Price"] = pold, pnow
            dd_["Price change"] = dd_["Price"] / dd_["Prev price"] - 1
            dd_["Dividend return"] = dd_["Dividend"] / dd_["Prev price"]
            dd_["Month return"] = dd_["Price change"] + dd_["Dividend return"]
            dd_ = dd_.sort_values("Date", ascending=False)
            st.caption("Month return = price change + dividend ÷ previous month's price. Check unusually large dividend returns against the source data.")
            st.dataframe(
                dd_.style.format(
                    {"Date": "{:%b %Y}", "Dividend": "{:.2f}", "Prev price": "{:,.2f}", "Price": "{:,.2f}",
                     "Price change": "{:+.1%}", "Dividend return": "{:+.1%}", "Month return": "{:+.1%}"}, na_rep="–"),
                width="stretch", hide_index=True, height=360,
            )

st.markdown(
    '<div class="footer">Source: LUSE_DATASET.xlsx · Equal-weighted index derived from selected stocks · dividends from the dividend sheet · '
    "Past performance is not indicative of future results. For information only, not investment advice.</div>",
    unsafe_allow_html=True,
)
