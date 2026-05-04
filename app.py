import html
import os
from pathlib import Path

# Load .env from the project folder (Streamlit's cwd is not always the repo root).
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
except ImportError:
    pass

import streamlit as st
import pandas as pd

from investiq_data import (
    get_sql_warehouse_id,
    load_homepage_data,
    load_price_snapshot,
    load_stock_metrics,
    prepare_merged_universe,
)
from llm_chat import (
    get_gemini_api_key,
    get_gemini_model,
    recommendation_prompt_completion,
)

# ---------------------------------------------------------
# STREAMLIT PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="InvestIQ — AI Investment Advisor",
    page_icon="📈",
    layout="wide"
)

def build_recommendation_prompt(
    merged: pd.DataFrame,
    risk_level: str,
    amount: float,
    horizon_years: int,
    preferred_sector: str,
    wants_dividends: bool,
) -> str:
    sample = merged.sample(min(80, len(merged)), random_state=42)
    stock_lines = []
    for _, row in sample.iterrows():
        momentum = f"{row['price_momentum']:+.1f}%" if pd.notna(row.get("price_momentum")) else "N/A"
        volatility = f"{row['volatility']:.1f}%" if pd.notna(row.get("volatility")) else "N/A"
        eps = f"{row['tailing_eps']:.2f}" if pd.notna(row.get("tailing_eps")) else "N/A"
        rev_growth = f"{row['revenue_growth']:+.1f}%" if pd.notna(row.get("revenue_growth")) else "N/A"
        dividends = "Yes" if row.get("pays_dividends", 0) == 1 else "No"

        stock_lines.append(
            f"- {row['symbol']} | {row.get('company_name', row['symbol'])} | "
            f"{row['sector']} | {row['industry']} | "
            f"Price: ${row['close']:,.2f} | "
            f"1Y Momentum: {momentum} | "
            f"Volatility: {volatility} | "
            f"Trailing EPS: {eps} | "
            f"Revenue Growth: {rev_growth} | "
            f"Pays Dividends: {dividends}"
        )

    stock_list = "\n".join(stock_lines)
    dividend_pref = "prefers dividend-paying stocks" if wants_dividends else "no dividend preference"

    return f"""You are an AI investment advisor. Based on the investor profile and real stock metrics below, recommend exactly 5 stocks.

Investor Profile:
- Risk tolerance: {risk_level}
- Investment amount: ${amount:,.0f}
- Investment horizon: {horizon_years} year(s)
- Sector preference: {preferred_sector}
- Dividend preference: {dividend_pref}

Metric definitions:
- 1Y Momentum: price change % over last 365 days (positive = growing)
- Volatility: avg daily price range % over last 90 days (higher = riskier)
- Trailing EPS: earnings per share (positive = profitable)
- Revenue Growth: year-over-year revenue change %
- Pays Dividends: whether the stock paid dividends in the last 2 years

Matching guidance:
- Low risk → prefer low volatility, positive EPS, pays dividends
- Medium risk → balanced momentum and volatility, positive EPS
- High risk → higher momentum acceptable, growth-focused
- Short horizon (1-3 yrs) → prefer stable, lower volatility stocks
- Long horizon (7-10 yrs) → growth and momentum more important

Available stocks:
{stock_list}

Instructions:
- Pick exactly 5 stocks that best fit the investor profile using the metrics above.
- Base your reasoning on the actual metric values shown.
- Reply ONLY in this exact format, one stock per line, nothing else:
SYMBOL | Reason for recommendation (mention specific metrics)

Example:
AAPL | Low volatility of 1.2% and positive EPS of 6.43 make it ideal for a low-risk 3-year horizon.
"""


def parse_recommendation_response(raw: str, merged: pd.DataFrame) -> list[dict]:
    results = []
    for line in raw.splitlines():
        line = line.strip()
        if "|" not in line:
            continue
        parts = line.split("|", 1)
        if len(parts) != 2:
            continue
        sym = parts[0].strip().upper()
        reason = parts[1].strip()
        match = merged[merged["symbol"] == sym]
        if not match.empty:
            row = match.iloc[0]
            results.append({
                "symbol": sym,
                "company_name": row.get("company_name", sym),
                "sector": row["sector"],
                "industry": row["industry"],
                "close": row["close"],
                "reason": reason,
            })
    return results


def fallback_recommendations(merged: pd.DataFrame) -> pd.DataFrame:
    top5 = merged.head(5).copy()
    top5["reason"] = "Matches your sector and price preferences."
    return top5[["symbol", "company_name", "sector", "industry", "close", "reason"]].reset_index(drop=True)


def run_llm_recommendations(
    prompt: str,
    merged: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    if not get_gemini_api_key():
        return fallback_recommendations(merged)

    try:
        raw = recommendation_prompt_completion(prompt, model_name)
        results = parse_recommendation_response(raw, merged)
        if not results:
            st.warning(
                "The assistant did not return parseable lines. Showing filtered top picks."
            )
            return fallback_recommendations(merged)
        return pd.DataFrame(results).reset_index(drop=True)
    except Exception as e:
        st.error(f"Assistant error: {e}")
        return fallback_recommendations(merged)


def build_recommendations(
    profile_df: pd.DataFrame,
    latest_prices_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    risk_level: str,
    amount: float,
    horizon_years: int,
    preferred_sector: str,
    wants_dividends: bool,
    prefer_lower_price: bool,
) -> pd.DataFrame:
    """AI-powered stock recommendations."""
    if profile_df.empty or latest_prices_df.empty:
        st.error("No data available to generate recommendations.")
        return pd.DataFrame()

    merged = prepare_merged_universe(
        profile_df, latest_prices_df, metrics_df,
        preferred_sector, wants_dividends, prefer_lower_price,
    )
    if merged.empty:
        st.warning("No stocks matched your filters.")
        return pd.DataFrame()

    resolved_model = get_gemini_model()
    prompt = build_recommendation_prompt(
        merged, risk_level, amount, horizon_years, preferred_sector, wants_dividends,
    )

    if not get_gemini_api_key():
        st.warning(
            "GEMINI_API_KEY not set — showing basic filtered suggestions without AI reasoning. "
            "Create a `.env` file next to `app.py` (copy from `.env.example`) with one line "
            "`GEMINI_API_KEY=your_key` (no spaces around `=`). Or set it in `.streamlit/secrets.toml`. "
            "Get a key at https://aistudio.google.com/apikey — then restart Streamlit."
        )
        return fallback_recommendations(merged)

    return run_llm_recommendations(prompt, merged, resolved_model)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if "selected_symbol" not in st.session_state:
    st.session_state.selected_symbol = None
if "recommendation_result" not in st.session_state:
    st.session_state.recommendation_result = None

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
def _databricks_auth_error_message() -> None:
    st.error("Could not authenticate to Databricks (no default credentials).")
    st.markdown(
        """
**Run this app locally:** configure access to the same workspace your data lives in.

1. Create a [personal access token](https://docs.databricks.com/en/dev-tools/auth.html#databricks-personal-access-tokens) (or use the Databricks CLI profile).
2. Set environment variables **before** starting Streamlit, or put them in a `.env` file in this project folder:

   `DATABRICKS_HOST` — your workspace URL, e.g. `https://dbc-xxxx.cloud.databricks.com`  
   `DATABRICKS_TOKEN` — your PAT

   Example terminal session:

   ```bash
   export DATABRICKS_HOST="https://dbc-xxxx.cloud.databricks.com"
   export DATABRICKS_TOKEN="dapixxxxxxxx"
   streamlit run app.py
   ```

3. Alternatively: `databricks auth login` and a `~/.databrickscfg` profile — see [Unified authentication](https://docs.databricks.com/en/dev-tools/auth.html#databricks-client-unified-authentication).

**Hosted in Databricks Apps:** the platform usually injects credentials; you do not need to set these on the server if the app is already deployed there.
        """
    )


try:
    df = load_homepage_data()
    latest_prices = load_price_snapshot()
    with st.spinner("Loading stock metrics for smarter recommendations..."):
        stock_metrics = load_stock_metrics()
except Exception as exc:
    err = str(exc).lower()
    if "default credentials" in err or "cannot configure" in err:
        _databricks_auth_error_message()
        st.stop()
    raise

# ---------------------------------------------------------
# PAGE STYLES
# ---------------------------------------------------------
st.markdown("""
<style>
    :root {
        --ink: #1e1428;
        --ink-muted: #5c4d66;
        --surface: rgba(255, 255, 255, 0.72);
        --surface-solid: #faf7fb;
        --accent: #6b3d7a;
        --accent-soft: #e8dff0;
        --ring: rgba(107, 61, 122, 0.18);
        --shadow: 0 12px 40px rgba(62, 32, 78, 0.08);
        --shadow-sm: 0 4px 16px rgba(62, 32, 78, 0.06);
    }
    .stApp {
        font-family: "DM Sans", system-ui, sans-serif !important;
        background:
            radial-gradient(1200px 600px at 10% -10%, rgba(232, 210, 240, 0.55) 0%, transparent 55%),
            radial-gradient(900px 500px at 100% 0%, rgba(210, 230, 255, 0.35) 0%, transparent 50%),
            linear-gradient(175deg, #f3edf6 0%, #efe8f2 45%, #ebe4ef 100%) !important;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 72rem;
        padding-top: 1.25rem;
        padding-bottom: 3rem;
    }
    .hero-wrap {
        text-align: center;
        padding: 0.5rem 0 1.75rem;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--accent);
        background: var(--surface);
        border: 1px solid var(--ring);
        border-radius: 999px;
        padding: 0.35rem 0.85rem;
        margin-bottom: 0.85rem;
        box-shadow: var(--shadow-sm);
    }
    .main-title {
        font-family: "DM Sans", system-ui, sans-serif;
        font-size: clamp(1.85rem, 4vw, 2.65rem);
        font-weight: 750;
        letter-spacing: -0.03em;
        color: var(--ink);
        margin: 0 0 0.5rem;
        line-height: 1.15;
    }
    .sub-title {
        font-size: 1.05rem;
        color: var(--ink-muted);
        max-width: 36rem;
        margin: 0 auto;
        line-height: 1.55;
    }
    .top-nav {
        display: flex;
        justify-content: flex-end;
        align-items: flex-start;
        padding-top: 0.25rem;
    }
    .section-card {
        background: var(--surface);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 1.75rem 1.5rem 1.5rem;
        box-shadow: var(--shadow);
        border: 1px solid rgba(255, 255, 255, 0.85);
        margin-bottom: 1.5rem;
    }
    .form-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--ink-muted);
        margin: 0 0 0.65rem;
    }
    .form-section-label.spaced { margin-top: 1.25rem; }
    .section-heading {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
        margin: 0.25rem 0 1rem;
    }
    .section-heading h2 {
        font-size: 1.35rem;
        font-weight: 750;
        color: var(--ink);
        margin: 0;
        letter-spacing: -0.02em;
    }
    .section-heading .hint {
        font-size: 0.9rem;
        color: var(--ink-muted);
        margin: 0;
    }
    .suggestion-card {
        background: var(--surface-solid);
        border-radius: 16px;
        padding: 1.1rem 1.15rem;
        box-shadow: var(--shadow-sm);
        margin-bottom: 0.85rem;
        border: 1px solid rgba(255, 255, 255, 0.9);
    }
    .suggestion-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-bottom: 0.65rem;
    }
    .symbol-pill {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: var(--accent);
        background: var(--accent-soft);
        border-radius: 8px;
        padding: 0.2rem 0.5rem;
    }
    .company-name {
        font-size: 1.12rem;
        font-weight: 750;
        color: var(--ink);
        margin: 0 0 0.15rem;
        line-height: 1.25;
    }
    .metric-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.4rem 0.75rem;
        font-size: 0.86rem;
        color: var(--ink-muted);
        margin-bottom: 0.55rem;
    }
    .metric-row strong { color: var(--ink); font-weight: 600; }
    .reason-box {
        font-size: 0.9rem;
        line-height: 1.5;
        color: var(--ink);
        margin: 0;
        padding: 0.65rem 0.75rem;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.65);
        border-left: 3px solid var(--accent);
    }
    .reason-label {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--ink-muted);
        margin-bottom: 0.35rem;
    }
    div.stButton > button[kind="primary"] {
        width: 100%;
        border-radius: 14px !important;
        border: none !important;
        padding: 0.75rem 1.25rem !important;
        font-weight: 650 !important;
        background: linear-gradient(135deg, #5f3a73 0%, #7d4a6a 55%, #8a5a7b 100%) !important;
        color: #fff !important;
        box-shadow: 0 6px 22px rgba(95, 58, 115, 0.28) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.05);
        box-shadow: 0 8px 26px rgba(95, 58, 115, 0.35) !important;
    }
    div.stButton > button[kind="secondary"] {
        border-radius: 12px !important;
        border: 1px solid var(--ring) !important;
        background: var(--surface) !important;
        color: var(--ink) !important;
        font-weight: 600 !important;
    }
    .block-container label, .stSelectbox label, .stSlider label, .stCheckbox label {
        color: var(--ink) !important;
    }
    hr {
        margin: 1.1rem 0 !important;
        border: none !important;
        border-top: 1px solid rgba(90, 70, 100, 0.12) !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
hero_col, nav_col, cmp_col, mi_col, scr_col, news_col = st.columns(
    [2.0, 1, 1, 1, 1, 1]
)
with hero_col:
    st.markdown(
        """
        <div class="hero-wrap">
            <div class="hero-badge">InvestIQ · AI advisor</div>
            <div class="main-title">Shape a portfolio that fits you</div>
            <div class="sub-title">Set your preferences and get AI suggestions—use <strong>Compare stocks</strong> for a metric table, or <strong>Market IQ</strong> / <strong>Screener</strong> for analytics.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with nav_col:
    st.markdown('<div class="top-nav">', unsafe_allow_html=True)
    if st.button("Browse stocks", type="secondary", use_container_width=True):
        st.switch_page("pages/2_All_Stocks.py")
    st.markdown("</div>", unsafe_allow_html=True)
with cmp_col:
    st.markdown('<div class="top-nav">', unsafe_allow_html=True)
    if st.button("Compare stocks", type="secondary", use_container_width=True):
        st.switch_page("pages/3_Compare_Stocks.py")
    st.markdown("</div>", unsafe_allow_html=True)
with mi_col:
    st.markdown('<div class="top-nav">', unsafe_allow_html=True)
    if st.button("Market IQ", type="secondary", use_container_width=True):
        st.switch_page("pages/4_Market_Intelligence.py")
    st.markdown("</div>", unsafe_allow_html=True)
with scr_col:
    st.markdown('<div class="top-nav">', unsafe_allow_html=True)
    if st.button("Screener", type="secondary", use_container_width=True):
        st.switch_page("pages/5_Stock_Screener.py")
    st.markdown("</div>", unsafe_allow_html=True)
with news_col:
    st.markdown('<div class="top-nav">', unsafe_allow_html=True)
    if st.button("News", type="secondary", use_container_width=True):
        st.switch_page("pages/6_News_Sentiment.py")
    st.markdown("</div>", unsafe_allow_html=True)

with st.expander("Databricks runtime & universe snapshot", expanded=False):
    st.markdown(
        "This app reads **Unity Catalog** tables via the SQL warehouse. "
        "On **Databricks Apps**, attach the same workspace, grant the app identity access to the warehouse "
        "and catalog, and set `GEMINI_API_KEY` (e.g. Databricks secret scope) for Gemini."
    )
    st.code(get_sql_warehouse_id(), language="text")
    st.caption("Override with environment variable `INVESTIQ_SQL_WAREHOUSE_ID`.")
    u1, u2, u3 = st.columns(3)
    with u1:
        st.metric("Symbols in universe", f"{len(df):,}" if not df.empty else "0")
    with u2:
        st.metric(
            "Sectors",
            f"{int(df['sector'].nunique())}" if not df.empty and 'sector' in df.columns else "0",
        )
    with u3:
        if not latest_prices.empty and "report_date" in latest_prices.columns:
            mx = pd.to_datetime(latest_prices["report_date"], errors="coerce").max()
            st.metric("Latest price date", mx.strftime("%Y-%m-%d") if pd.notna(mx) else "—")
        else:
            st.metric("Latest price date", "—")

# ---------------------------------------------------------
# INPUT FORM
# ---------------------------------------------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<p class="form-section-label">Investor profile</p>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    risk_level = st.selectbox("Risk tolerance", ["Low", "Medium", "High"])
    amount = st.number_input(
        "Amount to invest (USD)",
        min_value=100,
        value=5000,
        step=100,
    )
    horizon_years = st.slider(
        "Investment horizon (years)",
        min_value=1,
        max_value=10,
        value=3,
    )

with col2:
    sector_options = ["Any"] + sorted(df["sector"].dropna().unique().tolist()) if not df.empty else ["Any"]
    preferred_sector = st.selectbox("Preferred sector", sector_options)
    wants_dividends = st.checkbox("Prefer dividend-oriented names")
    prefer_lower_price = st.checkbox("Prefer lower-priced stocks (vs. median in universe)")

generate = st.button("Generate suggestions", type="primary", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)


def render_recommendation_cards(recommendations: pd.DataFrame, button_key_prefix: str) -> None:
    if recommendations.empty:
        st.warning("No recommendations to show.")
        return
    for _, row in recommendations.iterrows():
        sym = html.escape(str(row.get("symbol", "")))
        name = html.escape(str(row.get("company_name", sym)))
        sector = html.escape(str(row.get("sector", "")))
        industry = html.escape(str(row.get("industry", "")))
        reason_raw = row.get("reason") or "Matches your filters and profile."
        reason = html.escape(str(reason_raw))
        try:
            price = float(row["close"])
            price_s = f"${price:,.2f}"
        except (TypeError, ValueError):
            price_s = html.escape(str(row.get("close", "")))

        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                f"""
                <div class="suggestion-card">
                    <div class="suggestion-meta">
                        <span class="company-name">{name}</span>
                        <span class="symbol-pill">{sym}</span>
                    </div>
                    <div class="metric-row">
                        <div><strong>Sector</strong><br>{sector}</div>
                        <div><strong>Industry</strong><br>{industry}</div>
                        <div><strong>Last price</strong><br>{price_s}</div>
                    </div>
                    <div class="reason-label">Why this pick</div>
                    <p class="reason-box">{reason}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
            btn_key = f"open_rec_{button_key_prefix}_{row['symbol']}"
            if st.button("Details", key=btn_key, use_container_width=True):
                st.session_state.selected_symbol = row["symbol"]
                st.switch_page("pages/1_Company_Details.py")


# ---------------------------------------------------------
# GENERATE RECOMMENDATIONS
# ---------------------------------------------------------
if generate:
    merged = prepare_merged_universe(
        df, latest_prices, stock_metrics,
        preferred_sector, wants_dividends, prefer_lower_price,
    )
    if df.empty or latest_prices.empty:
        st.error("No data available to generate recommendations.")
        st.session_state.recommendation_result = None
    elif merged.empty:
        st.warning("No stocks matched your filters.")
        st.session_state.recommendation_result = None
    else:
        with st.spinner("Asking AI for personalized stock suggestions..."):
            out = build_recommendations(
                profile_df=df,
                latest_prices_df=latest_prices,
                metrics_df=stock_metrics,
                risk_level=risk_level,
                amount=amount,
                horizon_years=horizon_years,
                preferred_sector=preferred_sector,
                wants_dividends=wants_dividends,
                prefer_lower_price=prefer_lower_price,
            )
        st.session_state.recommendation_result = {
            "mode": "single",
            "df": out,
        }

# ---------------------------------------------------------
# DISPLAY RECOMMENDATIONS
# ---------------------------------------------------------
res = st.session_state.recommendation_result
if res is not None:
    if res["mode"] == "single":
        st.markdown(
            """
            <div class="section-heading">
                <h2>Suggested stocks</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
        rec_df = res["df"]
        if rec_df is None or rec_df.empty:
            st.warning("No recommendations could be generated from the available dataset.")
        else:
            render_recommendation_cards(rec_df, "single")