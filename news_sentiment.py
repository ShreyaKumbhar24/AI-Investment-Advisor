"""
Yahoo Finance news headlines + VADER sentiment (no separate news API key).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore[misc, assignment]


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    if BeautifulSoup is not None:
        return BeautifulSoup(raw, "html.parser").get_text(
            separator=" ", strip=True
        )
    return re.sub(r"<[^>]+>", " ", raw)


def _flatten_news_item(item: dict) -> dict:
    """Normalize yfinance news row (nested `content` dict)."""
    c = item.get("content") if isinstance(item.get("content"), dict) else item
    if not isinstance(c, dict):
        return {}
    title = str(c.get("title") or "").strip()
    summary = str(c.get("summary") or "").strip()
    desc = _strip_html(str(c.get("description") or ""))
    if not summary and desc:
        summary = desc[:800]
    pub = c.get("pubDate") or c.get("displayTime") or ""
    prov = c.get("provider")
    if isinstance(prov, dict):
        source = str(prov.get("displayName") or prov.get("sourceId") or "—")
    else:
        source = str(prov or "—")
    url = str(
        c.get("canonicalUrl")
        or c.get("clickThroughUrl")
        or c.get("previewUrl")
        or ""
    )
    return {
        "title": title,
        "text_for_sentiment": f"{title}. {summary}".strip(),
        "published": pub,
        "source": source,
        "url": url,
    }


def fetch_yahoo_news_with_sentiment(
    symbol: str, *, limit: int = 25
) -> pd.DataFrame:
    """
    Pull recent headlines for a ticker via yfinance (Yahoo Finance) and score
    sentiment with VADER (compound in [-1, 1]).
    """
    import yfinance as yf
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    sym = str(symbol or "").strip().upper()
    if not sym:
        return pd.DataFrame()

    lim = max(1, min(int(limit), 50))
    raw = yf.Ticker(sym).news
    if not raw:
        return pd.DataFrame(
            columns=[
                "published",
                "sentiment",
                "label",
                "title",
                "source",
                "url",
            ]
        )

    analyzer = SentimentIntensityAnalyzer()
    rows: list[dict] = []
    for item in raw[:lim]:
        if not isinstance(item, dict):
            continue
        flat = _flatten_news_item(item)
        if not flat.get("title"):
            continue
        text = flat.get("text_for_sentiment") or flat["title"]
        scores = analyzer.polarity_scores(text)
        compound = float(scores["compound"])
        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"

        pub_raw = flat.get("published") or ""
        pub_disp = pub_raw
        if isinstance(pub_raw, str) and "T" in pub_raw:
            try:
                dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                fmt = "%Y-%m-%d %H:%M UTC"
                pub_disp = dt.astimezone(timezone.utc).strftime(fmt)
            except ValueError:
                pub_disp = pub_raw

        rows.append(
            {
                "published": pub_disp,
                "sentiment": round(compound, 3),
                "label": label,
                "title": flat["title"],
                "source": flat["source"],
                "url": flat["url"],
            }
        )

    return pd.DataFrame(rows)
