"""Shared Databricks SQL loaders and snapshot helpers for InvestIQ pages."""

import os
import time

import pandas as pd
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

# Override when deploying (e.g. Databricks Apps / job): set INVESTIQ_SQL_WAREHOUSE_ID
SQL_WAREHOUSE_ID = (
    os.getenv("INVESTIQ_SQL_WAREHOUSE_ID", "15254d4da5befaaa").strip()
    or "15254d4da5befaaa"
)
CHUNK_SIZE = 1000


def get_sql_warehouse_id() -> str:
    """SQL warehouse ID used for Statement Execution API calls."""
    return SQL_WAREHOUSE_ID


def run_sql_query(sql: str, label: str = "query") -> pd.DataFrame:
    """Run arbitrary read-only SQL against the configured warehouse (paginated)."""
    w = WorkspaceClient()
    return _run_query(w, sql, label)


def _run_query(w: WorkspaceClient, sql: str, label: str) -> pd.DataFrame:
    all_rows = []
    columns = None
    offset = 0

    try:
        while True:
            paginated_sql = f"SELECT * FROM ({sql}) _q LIMIT {CHUNK_SIZE} OFFSET {offset}"

            resp = w.statement_execution.execute_statement(
                warehouse_id=SQL_WAREHOUSE_ID,
                statement=paginated_sql,
                wait_timeout="30s",
            )

            while resp.status.state in [StatementState.PENDING, StatementState.RUNNING]:
                time.sleep(1)
                resp = w.statement_execution.get_statement(resp.statement_id)

            if resp.status.state != StatementState.SUCCEEDED:
                st.error(
                    f"Query '{label}' failed at offset {offset} "
                    f"with state: {resp.status.state}. "
                    f"Error: {getattr(resp.status, 'error', 'unknown')}"
                )
                break

            if columns is None:
                schema = None
                if resp.manifest is not None and hasattr(resp.manifest, "schema") and resp.manifest.schema is not None:
                    schema = resp.manifest.schema
                elif hasattr(resp.result, "schema") and resp.result.schema is not None:
                    schema = resp.result.schema

                if schema is None:
                    st.error(f"Query '{label}': could not locate schema in response.")
                    return pd.DataFrame()

                columns = [c.name for c in schema.columns]

            if resp.result is None or not resp.result.data_array:
                break

            chunk = resp.result.data_array
            all_rows.extend(chunk)

            if len(chunk) < CHUNK_SIZE:
                break

            offset += CHUNK_SIZE

        if not all_rows:
            return pd.DataFrame(columns=columns) if columns else pd.DataFrame()

        return pd.DataFrame(all_rows, columns=columns)

    except Exception as exc:
        st.error(f"Exception running query '{label}': {exc}")
        return pd.DataFrame()


@st.cache_data
def load_homepage_data() -> pd.DataFrame:
    w = WorkspaceClient()

    query_profile = """
        SELECT symbol, sector, industry, long_business_summary, report_date
        FROM team_tech_innovators.default.stock_profile
    """
    query_sec = """
        SELECT symbol, company_name, filing_date
        FROM (
            SELECT
                symbol,
                company_name,
                filing_date,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY filing_date DESC) AS rn
            FROM team_tech_innovators.default.stock_sec_filing
        ) ranked
        WHERE rn = 1
    """

    profile_df = _run_query(w, query_profile, "stock_profile")
    if profile_df.empty:
        return pd.DataFrame()

    sec_df = _run_query(w, query_sec, "stock_sec_filing")

    profile_df["symbol"] = profile_df["symbol"].astype(str).str.strip().str.upper()
    profile_df["sector"] = profile_df["sector"].astype(str).str.strip()
    profile_df["industry"] = profile_df["industry"].astype(str).str.strip()
    profile_df["report_date"] = pd.to_datetime(profile_df["report_date"], errors="coerce")
    profile_df = profile_df.dropna(subset=["symbol", "sector"])
    profile_df = (
        profile_df
        .sort_values(["symbol", "report_date"])
        .drop_duplicates(subset=["symbol"], keep="last")
    )

    if sec_df.empty:
        profile_df["company_name"] = profile_df["symbol"]
        return profile_df.sort_values(["sector", "company_name"]).reset_index(drop=True)

    sec_df["symbol"] = sec_df["symbol"].astype(str).str.strip().str.upper()
    sec_df["company_name"] = sec_df["company_name"].astype(str).str.strip()
    sec_df["filing_date"] = pd.to_datetime(sec_df["filing_date"], errors="coerce")
    sec_df = sec_df.dropna(subset=["symbol", "company_name"])
    sec_df = sec_df[sec_df["company_name"] != ""]
    sec_df = sec_df[sec_df["company_name"].str.lower() != "nan"]
    sec_df = (
        sec_df
        .sort_values(["symbol", "filing_date"])
        .drop_duplicates(subset=["symbol"], keep="last")
    )

    df = profile_df.merge(sec_df[["symbol", "company_name"]], on="symbol", how="left")
    df["company_name"] = df["company_name"].fillna(df["symbol"])
    return df.sort_values(["sector", "company_name"]).reset_index(drop=True)


@st.cache_data
def load_price_snapshot() -> pd.DataFrame:
    w = WorkspaceClient()

    query_prices = """
        SELECT symbol, report_date, close
        FROM (
            SELECT
                symbol,
                report_date,
                close,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_prices
        ) ranked
        WHERE rn = 1
    """

    prices_df = _run_query(w, query_prices, "stock_prices")
    if prices_df.empty:
        return pd.DataFrame(columns=["symbol", "report_date", "close"])

    prices_df["symbol"] = prices_df["symbol"].astype(str).str.strip().str.upper()
    prices_df["report_date"] = pd.to_datetime(prices_df["report_date"], errors="coerce")
    prices_df["close"] = pd.to_numeric(prices_df["close"], errors="coerce")
    prices_df = prices_df.dropna(subset=["symbol", "report_date", "close"])
    return prices_df.reset_index(drop=True)


@st.cache_data
def load_stock_metrics() -> pd.DataFrame:
    w = WorkspaceClient()

    query_price_metrics = """
        SELECT
            curr.symbol,
            curr.close AS latest_close,
            prev.close AS close_365d_ago,
            ROUND((curr.close - prev.close) / NULLIF(prev.close, 0) * 100, 2) AS price_momentum,
            vol.volatility
        FROM (
            SELECT symbol, close,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_prices
        ) curr
        LEFT JOIN (
            SELECT symbol, close, report_date,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY ABS(DATEDIFF(report_date, DATE_SUB(CURRENT_DATE(), 365)))) AS rn
            FROM team_tech_innovators.default.stock_prices
        ) prev ON curr.symbol = prev.symbol AND prev.rn = 1
        LEFT JOIN (
            SELECT symbol,
                ROUND(AVG((high - low) / NULLIF(close, 0)) * 100, 2) AS volatility
            FROM team_tech_innovators.default.stock_prices
            WHERE report_date >= DATE_SUB(CURRENT_DATE(), 90)
            GROUP BY symbol
        ) vol ON curr.symbol = vol.symbol
        WHERE curr.rn = 1
    """

    query_dividends = """
        SELECT DISTINCT symbol, 1 AS pays_dividends
        FROM team_tech_innovators.default.stock_dividend_events
        WHERE report_date >= DATE_SUB(CURRENT_DATE(), 730)
          AND amount > 0
    """

    query_eps = """
        SELECT symbol, tailing_eps
        FROM (
            SELECT symbol, tailing_eps,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_tailing_eps
        ) ranked
        WHERE rn = 1
    """

    query_revenue = """
        SELECT
            curr.symbol,
            ROUND((curr.item_value - prev.item_value) / NULLIF(ABS(prev.item_value), 0) * 100, 2) AS revenue_growth
        FROM (
            SELECT symbol, item_value, report_date,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_statement
            WHERE LOWER(item_name) LIKE '%total revenue%'
              AND finance_type = 'income_statement'
              AND period_type = 'annual'
        ) curr
        LEFT JOIN (
            SELECT symbol, item_value, report_date,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_statement
            WHERE LOWER(item_name) LIKE '%total revenue%'
              AND finance_type = 'income_statement'
              AND period_type = 'annual'
        ) prev ON curr.symbol = prev.symbol AND prev.rn = 2
        WHERE curr.rn = 1
    """

    price_metrics_df = _run_query(w, query_price_metrics, "price_metrics")
    dividends_df = _run_query(w, query_dividends, "dividends")
    eps_df = _run_query(w, query_eps, "trailing_eps")
    revenue_df = _run_query(w, query_revenue, "revenue_growth")

    if price_metrics_df.empty:
        return pd.DataFrame()

    price_metrics_df["symbol"] = price_metrics_df["symbol"].astype(str).str.strip().str.upper()
    price_metrics_df["price_momentum"] = pd.to_numeric(price_metrics_df["price_momentum"], errors="coerce")
    price_metrics_df["volatility"] = pd.to_numeric(price_metrics_df["volatility"], errors="coerce")
    price_metrics_df["latest_close"] = pd.to_numeric(price_metrics_df["latest_close"], errors="coerce")

    metrics = price_metrics_df[["symbol", "latest_close", "price_momentum", "volatility"]].copy()

    if not dividends_df.empty:
        dividends_df["symbol"] = dividends_df["symbol"].astype(str).str.strip().str.upper()
        dividends_df["pays_dividends"] = pd.to_numeric(dividends_df["pays_dividends"], errors="coerce").fillna(0).astype(int)
        metrics = metrics.merge(dividends_df[["symbol", "pays_dividends"]], on="symbol", how="left")
    else:
        metrics["pays_dividends"] = 0

    metrics["pays_dividends"] = metrics["pays_dividends"].fillna(0).astype(int)

    if not eps_df.empty:
        eps_df["symbol"] = eps_df["symbol"].astype(str).str.strip().str.upper()
        eps_df["tailing_eps"] = pd.to_numeric(eps_df["tailing_eps"], errors="coerce")
        metrics = metrics.merge(eps_df[["symbol", "tailing_eps"]], on="symbol", how="left")
    else:
        metrics["tailing_eps"] = None

    if not revenue_df.empty:
        revenue_df["symbol"] = revenue_df["symbol"].astype(str).str.strip().str.upper()
        revenue_df["revenue_growth"] = pd.to_numeric(revenue_df["revenue_growth"], errors="coerce")
        metrics = metrics.merge(revenue_df[["symbol", "revenue_growth"]], on="symbol", how="left")
    else:
        metrics["revenue_growth"] = None

    return metrics.reset_index(drop=True)


def prepare_merged_universe(
    profile_df: pd.DataFrame,
    latest_prices_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    preferred_sector: str,
    wants_dividends: bool,
    prefer_lower_price: bool,
) -> pd.DataFrame:
    if profile_df.empty or latest_prices_df.empty:
        return pd.DataFrame()

    merged = profile_df.merge(latest_prices_df[["symbol", "close"]], on="symbol", how="inner")
    merged = merged.dropna(subset=["close"])

    if not metrics_df.empty:
        merged = merged.merge(metrics_df.drop(columns=["latest_close"], errors="ignore"), on="symbol", how="left")
    else:
        merged["price_momentum"] = None
        merged["volatility"] = None
        merged["pays_dividends"] = 0
        merged["tailing_eps"] = None
        merged["revenue_growth"] = None

    if preferred_sector and preferred_sector != "Any":
        sector_filtered = merged[merged["sector"] == preferred_sector]
        if not sector_filtered.empty:
            merged = sector_filtered

    if prefer_lower_price:
        median_price = merged["close"].median()
        merged = merged[merged["close"] <= median_price]

    if wants_dividends and "pays_dividends" in merged.columns:
        div_filtered = merged[merged["pays_dividends"] == 1]
        if not div_filtered.empty:
            merged = div_filtered

    return merged.reset_index(drop=True)


def snapshot_for_symbols(
    symbols: list[str],
    profile_df: pd.DataFrame,
    latest_prices_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """One row per selected symbol: profile + last price + metrics."""
    if not symbols or profile_df.empty or latest_prices_df.empty:
        return pd.DataFrame()

    norm: list[str] = []
    for s in symbols:
        u = str(s).strip().upper()
        if u and u not in norm:
            norm.append(u)

    sub = profile_df[profile_df["symbol"].isin(norm)].copy()
    if sub.empty:
        return pd.DataFrame()

    pr = latest_prices_df[latest_prices_df["symbol"].isin(norm)][["symbol", "close", "report_date"]].rename(
        columns={"report_date": "price_date"}
    )
    out = sub.merge(pr, on="symbol", how="left")

    if not metrics_df.empty:
        out = out.merge(
            metrics_df.drop(columns=["latest_close"], errors="ignore"),
            on="symbol",
            how="left",
        )
    else:
        out["price_momentum"] = None
        out["volatility"] = None
        out["pays_dividends"] = 0
        out["tailing_eps"] = None
        out["revenue_growth"] = None

    order = {s: i for i, s in enumerate(norm)}
    out["_ord"] = out["symbol"].map(order)
    out = out.sort_values("_ord").drop(columns=["_ord"], errors="ignore")
    return out.reset_index(drop=True)


def company_label_options(profile_df: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """
    Build multiselect options showing full company name with ticker in parentheses,
    sorted alphabetically by company name (Yahoo-style readability).

    Returns:
        options: list of strings like "American Airlines Group Inc. (AAL)"
        label_to_symbol: map each option string back to the uppercase ticker
    """
    if profile_df.empty or "symbol" not in profile_df.columns:
        return [], {}

    sub = profile_df[["symbol", "company_name"]].drop_duplicates(subset=["symbol"])
    packed: list[tuple[str, str, str]] = []
    for _, r in sub.iterrows():
        sym = str(r["symbol"]).strip().upper()
        raw_name = str(r.get("company_name", sym) or sym).strip()
        if not raw_name:
            raw_name = sym
        name = raw_name if len(raw_name) <= 90 else raw_name[:87] + "..."
        label = f"{name} ({sym})"
        sort_key = name.lower()
        packed.append((sort_key, label, sym))

    packed.sort(key=lambda x: x[0])
    options = [x[1] for x in packed]
    label_to_symbol = {x[1]: x[2] for x in packed}
    return options, label_to_symbol


def yahoo_style_comparison_table(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Rows = metrics (Yahoo Finance compare style), columns = tickers."""
    if snapshot.empty:
        return pd.DataFrame()

    cols: dict[str, dict[str, str]] = {}
    for _, row in snapshot.iterrows():
        sym = str(row["symbol"])
        price_date = row.get("price_date")
        if pd.notna(price_date):
            date_s = pd.Timestamp(price_date).strftime("%Y-%m-%d")
        else:
            date_s = "—"

        try:
            close = float(row["close"])
            price_s = f"${close:,.2f}"
        except (TypeError, ValueError, KeyError):
            price_s = "—"

        if pd.notna(row.get("price_momentum")):
            try:
                mom_s = f"{float(row['price_momentum']):+.1f}%"
            except (TypeError, ValueError):
                mom_s = "—"
        else:
            mom_s = "—"

        if pd.notna(row.get("volatility")):
            try:
                vol_s = f"{float(row['volatility']):.1f}%"
            except (TypeError, ValueError):
                vol_s = "—"
        else:
            vol_s = "—"

        if pd.notna(row.get("tailing_eps")):
            try:
                eps_s = f"{float(row['tailing_eps']):.2f}"
            except (TypeError, ValueError):
                eps_s = "—"
        else:
            eps_s = "—"

        if pd.notna(row.get("revenue_growth")):
            try:
                rev_s = f"{float(row['revenue_growth']):+.1f}%"
            except (TypeError, ValueError):
                rev_s = "—"
        else:
            rev_s = "—"

        div_s = "Yes" if row.get("pays_dividends", 0) == 1 else "No"

        cols[sym] = {
            "Company": str(row.get("company_name", sym)),
            "Sector": str(row.get("sector", "—")),
            "Industry": str(row.get("industry", "—")),
            "Last price": price_s,
            "Price as of": date_s,
            "1Y price change": mom_s,
            "90d volatility (avg daily range)": vol_s,
            "Trailing EPS": eps_s,
            "Revenue growth (YoY)": rev_s,
            "Dividend paid (last 2y)": div_s,
        }

    return pd.DataFrame(cols)


def _sql_quote(s: str) -> str:
    """Escape single quotes for SQL string literals."""
    return str(s).replace("'", "''")


# --- Databricks-heavy analytics (SQL warehouse) --------------------------------


@st.cache_data(ttl=300)
def load_sector_benchmarks() -> pd.DataFrame:
    """
    Aggregate 1Y momentum and 90d volatility by sector (computed in SQL).
    """
    sql = """
        WITH prof AS (
            SELECT symbol, sector
            FROM (
                SELECT symbol, sector,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_profile
            ) t
            WHERE rn = 1
        ),
        mom AS (
            SELECT
                curr.symbol,
                ROUND((curr.close - prev.close) / NULLIF(prev.close, 0) * 100, 2) AS price_momentum
            FROM (
                SELECT symbol, close,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) curr
            LEFT JOIN (
                SELECT symbol, close, report_date,
                    ROW_NUMBER() OVER (
                        PARTITION BY symbol
                        ORDER BY ABS(DATEDIFF(report_date, DATE_SUB(CURRENT_DATE(), 365)))
                    ) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) prev ON curr.symbol = prev.symbol AND prev.rn = 1
            WHERE curr.rn = 1
        ),
        vol AS (
            SELECT symbol,
                ROUND(AVG((high - low) / NULLIF(close, 0)) * 100, 2) AS volatility
            FROM team_tech_innovators.default.stock_prices
            WHERE report_date >= DATE_SUB(CURRENT_DATE(), 90)
            GROUP BY symbol
        )
        SELECT
            pr.sector,
            COUNT(DISTINCT pr.symbol) AS symbol_count,
            ROUND(AVG(m.price_momentum), 2) AS avg_1y_momentum_pct,
            ROUND(AVG(v.volatility), 2) AS avg_90d_volatility_pct
        FROM prof pr
        LEFT JOIN mom m ON pr.symbol = m.symbol
        LEFT JOIN vol v ON pr.symbol = v.symbol
        WHERE pr.sector IS NOT NULL AND TRIM(CAST(pr.sector AS STRING)) != ''
        GROUP BY pr.sector
        ORDER BY symbol_count DESC
    """
    return run_sql_query(sql, "sector_benchmarks")


@st.cache_data(ttl=300)
def load_top_movers(limit: int = 15, losers: bool = False) -> pd.DataFrame:
    """Best or worst symbols by 1Y price momentum (warehouse-computed)."""
    lim = max(1, min(int(limit), 100))
    order = "ASC" if losers else "DESC"
    sql = f"""
        WITH names AS (
            SELECT symbol, company_name
            FROM (
                SELECT symbol, company_name,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY filing_date DESC) AS rn
                FROM team_tech_innovators.default.stock_sec_filing
            ) x
            WHERE rn = 1
        ),
        mom AS (
            SELECT
                curr.symbol,
                ROUND((curr.close - prev.close) / NULLIF(prev.close, 0) * 100, 2) AS price_momentum
            FROM (
                SELECT symbol, close,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) curr
            LEFT JOIN (
                SELECT symbol, close, report_date,
                    ROW_NUMBER() OVER (
                        PARTITION BY symbol
                        ORDER BY ABS(DATEDIFF(report_date, DATE_SUB(CURRENT_DATE(), 365)))
                    ) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) prev ON curr.symbol = prev.symbol AND prev.rn = 1
            WHERE curr.rn = 1
        ),
        priced AS (
            SELECT symbol, close AS last_close
            FROM (
                SELECT symbol, close,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) x
            WHERE rn = 1
        )
        SELECT
            COALESCE(n.company_name, m.symbol) AS company_name,
            m.symbol,
            p.last_close,
            m.price_momentum
        FROM mom m
        LEFT JOIN names n ON m.symbol = n.symbol
        LEFT JOIN priced p ON m.symbol = p.symbol
        WHERE m.price_momentum IS NOT NULL
        ORDER BY m.price_momentum {order}
        LIMIT {lim}
    """
    return run_sql_query(sql, "top_movers" if not losers else "bottom_movers")


@st.cache_data(ttl=600)
def load_recent_sec_filings(limit: int = 40) -> pd.DataFrame:
    """Recent SEC filing rows (symbol, company, filing date)."""
    lim = max(1, min(int(limit), 500))
    sql = f"""
        SELECT symbol, company_name, filing_date
        FROM team_tech_innovators.default.stock_sec_filing
        ORDER BY filing_date DESC
        LIMIT {lim}
    """
    df = run_sql_query(sql, "recent_sec_filings")
    if not df.empty and "filing_date" in df.columns:
        df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    return df


@st.cache_data(ttl=300)
def load_volume_vs_average(limit: int = 25) -> pd.DataFrame:
    """Symbols where last session volume is high vs 30-day average (SQL)."""
    lim = max(1, min(int(limit), 200))
    sql = f"""
        WITH last_day AS (
            SELECT symbol, volume AS last_volume,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_prices
        ),
        avg30 AS (
            SELECT symbol, AVG(volume) AS avg_30d_volume
            FROM team_tech_innovators.default.stock_prices
            WHERE report_date >= DATE_SUB(CURRENT_DATE(), 30)
            GROUP BY symbol
        )
        SELECT
            l.symbol,
            ROUND(l.last_volume, 0) AS last_day_volume,
            ROUND(a.avg_30d_volume, 0) AS avg_30d_volume,
            ROUND(l.last_volume / NULLIF(a.avg_30d_volume, 0), 2) AS volume_vs_30d_avg
        FROM last_day l
        INNER JOIN avg30 a ON l.symbol = a.symbol
        WHERE l.rn = 1 AND a.avg_30d_volume > 0
        ORDER BY volume_vs_30d_avg DESC
        LIMIT {lim}
    """
    return run_sql_query(sql, "volume_vs_avg")


@st.cache_data(ttl=600)
def load_recent_dividend_events(limit: int = 50) -> pd.DataFrame:
    """Latest dividend events from warehouse."""
    lim = max(1, min(int(limit), 300))
    sql = f"""
        SELECT symbol, report_date, amount
        FROM team_tech_innovators.default.stock_dividend_events
        ORDER BY report_date DESC
        LIMIT {lim}
    """
    df = run_sql_query(sql, "dividend_events")
    if not df.empty and "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    if not df.empty and "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    return df


@st.cache_data(ttl=120)
def load_screener_results(
    *,
    sector: str | None = None,
    min_momentum: float | None = None,
    max_volatility: float | None = None,
    min_eps: float | None = None,
    dividend_only: bool = False,
    limit: int = 200,
) -> pd.DataFrame:
    """
    Filter the universe in SQL using the same metric definitions as the rest of InvestIQ.
    `sector` must be 'Any' or match a sector string exactly (validated against `allowed_sectors`
    if provided).
    """
    lim = max(1, min(int(limit), 500))
    where_extra: list[str] = []

    if sector and str(sector).strip() and str(sector).strip().lower() != "any":
        sec = _sql_quote(str(sector).strip())
        where_extra.append(f"TRIM(base.sector) = '{sec}'")

    if min_momentum is not None:
        where_extra.append(f"base.price_momentum >= {float(min_momentum)}")

    if max_volatility is not None:
        where_extra.append(f"(base.volatility IS NOT NULL AND base.volatility <= {float(max_volatility)})")

    if min_eps is not None:
        where_extra.append(f"(base.tailing_eps IS NOT NULL AND base.tailing_eps >= {float(min_eps)})")

    if dividend_only:
        where_extra.append("base.pays_dividends = 1")

    where_sql = " AND ".join(where_extra) if where_extra else "1=1"

    sql = f"""
        WITH prof AS (
            SELECT symbol, sector, industry
            FROM (
                SELECT symbol, sector, industry,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_profile
            ) t
            WHERE rn = 1
        ),
        names AS (
            SELECT symbol, company_name
            FROM (
                SELECT symbol, company_name,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY filing_date DESC) AS rn
                FROM team_tech_innovators.default.stock_sec_filing
            ) x
            WHERE rn = 1
        ),
        price AS (
            SELECT symbol, close AS last_close, report_date AS price_date
            FROM (
                SELECT symbol, close, report_date,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) x
            WHERE rn = 1
        ),
        mom AS (
            SELECT
                curr.symbol,
                ROUND((curr.close - prev.close) / NULLIF(prev.close, 0) * 100, 2) AS price_momentum
            FROM (
                SELECT symbol, close,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) curr
            LEFT JOIN (
                SELECT symbol, close, report_date,
                    ROW_NUMBER() OVER (
                        PARTITION BY symbol
                        ORDER BY ABS(DATEDIFF(report_date, DATE_SUB(CURRENT_DATE(), 365)))
                    ) AS rn
                FROM team_tech_innovators.default.stock_prices
            ) prev ON curr.symbol = prev.symbol AND prev.rn = 1
            WHERE curr.rn = 1
        ),
        vol AS (
            SELECT symbol,
                ROUND(AVG((high - low) / NULLIF(close, 0)) * 100, 2) AS volatility
            FROM team_tech_innovators.default.stock_prices
            WHERE report_date >= DATE_SUB(CURRENT_DATE(), 90)
            GROUP BY symbol
        ),
        div AS (
            SELECT DISTINCT symbol, 1 AS pays_dividends
            FROM team_tech_innovators.default.stock_dividend_events
            WHERE report_date >= DATE_SUB(CURRENT_DATE(), 730)
              AND amount > 0
        ),
        eps AS (
            SELECT symbol, tailing_eps
            FROM (
                SELECT symbol, tailing_eps,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
                FROM team_tech_innovators.default.stock_tailing_eps
            ) x
            WHERE rn = 1
        ),
        base AS (
            SELECT
                p.symbol,
                p.sector,
                p.industry,
                COALESCE(n.company_name, p.symbol) AS company_name,
                pr.last_close,
                pr.price_date,
                m.price_momentum,
                v.volatility,
                COALESCE(d.pays_dividends, 0) AS pays_dividends,
                e.tailing_eps
            FROM prof p
            INNER JOIN price pr ON p.symbol = pr.symbol
            LEFT JOIN mom m ON p.symbol = m.symbol
            LEFT JOIN vol v ON p.symbol = v.symbol
            LEFT JOIN div d ON p.symbol = d.symbol
            LEFT JOIN eps e ON p.symbol = e.symbol
            LEFT JOIN names n ON p.symbol = n.symbol
        )
        SELECT *
        FROM base
        WHERE {where_sql}
        ORDER BY price_momentum DESC NULLS LAST
        LIMIT {lim}
    """
    return run_sql_query(sql, "screener")


@st.cache_data(ttl=900)
def load_statement_highlights(limit_symbols: int = 30) -> pd.DataFrame:
    """
    Latest annual total-revenue lines from financial statements (warehouse).
    """
    lim = max(1, min(int(limit_symbols), 200))
    sql = f"""
        SELECT symbol, item_name, item_value, report_date, period_type
        FROM (
            SELECT symbol, item_name, item_value, report_date, period_type,
                ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY report_date DESC) AS rn
            FROM team_tech_innovators.default.stock_statement
            WHERE LOWER(item_name) LIKE '%total revenue%'
              AND finance_type = 'income_statement'
              AND period_type = 'annual'
        ) x
        WHERE rn = 1
        ORDER BY item_value DESC NULLS LAST
        LIMIT {lim}
    """
    df = run_sql_query(sql, "statement_highlights")
    if not df.empty and "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    if not df.empty and "item_value" in df.columns:
        df["item_value"] = pd.to_numeric(df["item_value"], errors="coerce")
    return df
