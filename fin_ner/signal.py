import json
import re
from typing import Any

import pandas as pd

from .model import FinancialNERModel
from .symbology import resolve_from_company


TICKER_RE = re.compile(r"\(([A-Z]{1,5})\)")

POSITIVE_KEYWORDS = (
    "beat",
    "raised",
    "upgraded",
    "maintained overweight",
    "reiterated buy",
)
NEGATIVE_KEYWORDS = (
    "missed",
    "cut",
    "downgraded",
    "lowered",
    "warning",
)


def event_score(events: list[str]) -> int:
    score = 0
    for event in events:
        lower = event.lower()
        if any(k in lower for k in POSITIVE_KEYWORDS):
            score += 1
        if any(k in lower for k in NEGATIVE_KEYWORDS):
            score -= 1
    return max(-2, min(2, score))


def event_polarity(event_text: str) -> int:
    lower = event_text.lower()
    if any(k in lower for k in POSITIVE_KEYWORDS):
        return 1
    if any(k in lower for k in NEGATIVE_KEYWORDS):
        return -1
    return 0


def extract_ticker(
    entities: list[dict[str, Any]],
    headline: str,
    openfigi_map: dict[str, dict[str, str]] | None = None,
) -> tuple[str | None, str | None, str]:
    openfigi_map = openfigi_map or {}

    for entity in entities:
        if entity["label"] == "TICKER":
            return str(entity["text"]).upper(), None, "ner_ticker"

    match = TICKER_RE.search(headline)
    if match:
        return match.group(1).upper(), None, "headline_regex"

    companies = [x["text"] for x in entities if x["label"] == "COMPANY"]
    ticker, figi = resolve_from_company(companies, openfigi_map)
    if ticker:
        return ticker, figi, "openfigi_company"
    return None, None, "unresolved"


def build_signals(
    model: FinancialNERModel,
    news_path: str,
    extractions_path: str,
    signals_path: str,
    openfigi_map: dict[str, dict[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    news_df = pd.read_csv(news_path)
    extraction_rows: list[dict[str, Any]] = []

    for _, row in news_df.iterrows():
        date = str(row["date"])
        headline = str(row["headline"])
        pred = model.predict_text(headline)
        entities = pred["entities"]
        ticker, figi, resolution_source = extract_ticker(entities, headline, openfigi_map=openfigi_map)
        events = [x["text"] for x in entities if x["label"] == "EVENT"]
        polarities = [event_polarity(event) for event in events]
        pos_count = sum(1 for p in polarities if p > 0)
        neg_count = sum(1 for p in polarities if p < 0)
        neu_count = sum(1 for p in polarities if p == 0)
        score = event_score(events)

        extraction_rows.append(
            {
                "date": date,
                "headline": headline,
                "ticker": ticker,
                "figi": figi,
                "resolution_source": resolution_source,
                "event_text": " | ".join(events),
                "event_score": score,
                "event_count": len(events),
                "event_pos_count": pos_count,
                "event_neg_count": neg_count,
                "event_neu_count": neu_count,
                "entities_json": json.dumps(entities, ensure_ascii=False),
            }
        )

    extraction_df = pd.DataFrame(extraction_rows)
    extraction_df.to_csv(extractions_path, index=False)

    signal_df = extraction_df.dropna(subset=["ticker"]).copy()
    if signal_df.empty:
        signal_df = pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "signal_score",
                "signal_sum",
                "headline_count",
                "event_count",
                "event_pos_count",
                "event_neg_count",
                "event_neu_count",
            ]
        )
    else:
        signal_df = (
            signal_df.groupby(["date", "ticker"], as_index=False)
            .agg(
                signal_score=("event_score", "mean"),
                signal_sum=("event_score", "sum"),
                headline_count=("headline", "count"),
                event_count=("event_count", "sum"),
                event_pos_count=("event_pos_count", "sum"),
                event_neg_count=("event_neg_count", "sum"),
                event_neu_count=("event_neu_count", "sum"),
            )
            .sort_values(["date", "ticker"])
        )
    signal_df.to_csv(signals_path, index=False)
    return extraction_df, signal_df
