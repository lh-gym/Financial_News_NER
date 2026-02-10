import argparse
import csv
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests


ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"

# Large-cap universe with broad media coverage.
DEFAULT_UNIVERSE: dict[str, list[str]] = {
    "AAPL": ["Apple Inc", "Apple"],
    "MSFT": ["Microsoft Corp", "Microsoft"],
    "NVDA": ["NVIDIA Corp", "NVIDIA"],
    "AMZN": ["Amazon.com Inc", "Amazon"],
    "GOOGL": ["Alphabet Inc", "Google"],
    "META": ["Meta Platforms", "Meta"],
    "TSLA": ["Tesla Inc", "Tesla"],
    "JPM": ["JPMorgan Chase", "JPMorgan"],
    "BAC": ["Bank of America", "BofA"],
    "WMT": ["Walmart Inc", "Walmart"],
    "XOM": ["Exxon Mobil", "Exxon"],
    "JNJ": ["Johnson & Johnson", "J&J"],
    "UNH": ["UnitedHealth Group", "UnitedHealth"],
    "V": ["Visa Inc", "Visa"],
    "MA": ["Mastercard Inc", "Mastercard"],
}


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


def parse_dt(text: str) -> datetime:
    patterns = (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y%m%d%H%M%S",
        "%Y%m%d",
    )
    for pattern in patterns:
        try:
            return datetime.strptime(text, pattern)
        except ValueError:
            continue
    raise ValueError(f"Unsupported datetime format: {text}")


def normalize_date(raw: str) -> str:
    raw_text = (raw or "").strip()
    if not raw_text:
        return ""

    digits = "".join(ch for ch in raw_text if ch.isdigit())
    if len(digits) >= 8:
        try:
            return datetime.strptime(digits[:8], "%Y%m%d").strftime("%Y-%m-%d")
        except ValueError:
            return ""
    return ""


def extract_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        if isinstance(payload.get("articles"), list):
            return payload["articles"]
        for value in payload.values():
            if isinstance(value, list) and (not value or isinstance(value[0], dict)):
                return value
    if isinstance(payload, list):
        return payload
    return []


def fetch_window(
    session: requests.Session,
    query: str,
    start_dt: datetime,
    end_dt: datetime,
    maxrecords: int,
    timeout_sec: int,
    retry_count: int,
    retry_wait_sec: float,
) -> list[dict[str, Any]]:
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": maxrecords,
        "sort": "datedesc",
        "startdatetime": fmt(start_dt),
        "enddatetime": fmt(end_dt),
    }
    last_error: Exception | None = None
    for _ in range(max(1, retry_count + 1)):
        try:
            response = session.get(ENDPOINT, params=params, timeout=timeout_sec)
            response.raise_for_status()
            return extract_items(response.json())
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            time.sleep(max(0.0, retry_wait_sec))
    if last_error is None:
        return []
    raise last_error


def build_query(ticker: str, aliases: list[str], query_suffix: str) -> str:
    terms = [ticker] + aliases
    pieces: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        if " " in cleaned:
            pieces.append(f'"{cleaned}"')
        else:
            pieces.append(cleaned)
    joined = " OR ".join(pieces)
    suffix = query_suffix.strip()
    if suffix:
        return f"({joined}) {suffix}"
    return f"({joined})"


def article_to_row(item: dict[str, Any], ticker: str, query: str) -> dict[str, str]:
    seendate = (
        str(item.get("seendate", "")).strip()
        or str(item.get("seendatetime", "")).strip()
        or str(item.get("date", "")).strip()
    )
    date = normalize_date(seendate)
    headline = str(item.get("title", "")).strip() or str(item.get("name", "")).strip()
    return {
        "date": date,
        "headline": headline,
        "ticker": ticker,
        "query": query,
        "seendate": seendate,
        "url": str(item.get("url", "")).strip(),
        "domain": str(item.get("domain", "")).strip(),
        "language": str(item.get("language", "")).strip(),
        "sourcecountry": str(item.get("sourcecountry", "")).strip(),
    }


def generate_windows(
    start_dt: datetime,
    end_dt: datetime,
    window_hours: int,
) -> deque[tuple[datetime, datetime]]:
    windows: deque[tuple[datetime, datetime]] = deque()
    cursor = start_dt
    delta = timedelta(hours=window_hours)
    while cursor < end_dt:
        nxt = min(cursor + delta, end_dt)
        windows.append((cursor, nxt))
        cursor = nxt
    return windows


def run(
    queries: list[tuple[str, str]],
    start_dt: datetime,
    end_dt: datetime,
    output_path: Path,
    max_total_rows: int,
    maxrecords: int,
    window_hours: int,
    min_window_minutes: int,
    sleep_seconds: float,
    timeout_sec: int,
    retry_count: int,
    retry_wait_sec: float,
    dry_run: bool,
) -> int:
    if start_dt >= end_dt:
        raise ValueError("`start` must be earlier than `end`.")
    if max_total_rows <= 0:
        raise ValueError("`max_total_rows` must be > 0.")
    if window_hours <= 0:
        raise ValueError("`window_hours` must be > 0.")
    if min_window_minutes <= 0:
        raise ValueError("`min_window_minutes` must be > 0.")

    initial_windows = generate_windows(start_dt, end_dt, window_hours)
    print(
        f"[PLAN] tickers={len(queries)} windows_per_ticker={len(initial_windows)} "
        f"range={start_dt}~{end_dt} target_rows={max_total_rows}"
    )
    for ticker, query in queries:
        print(f"[QUERY] {ticker}: {query}")
    if dry_run:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    min_window = timedelta(minutes=min_window_minutes)
    session = requests.Session()
    session.headers.update({"User-Agent": "gdelt-page-title-extractor/2.0"})

    for ticker, query in queries:
        if len(rows) >= max_total_rows:
            break
        windows = generate_windows(start_dt, end_dt, window_hours)
        ticker_added = 0
        while windows and len(rows) < max_total_rows:
            window_start, window_end = windows.popleft()
            try:
                items = fetch_window(
                    session=session,
                    query=query,
                    start_dt=window_start,
                    end_dt=window_end,
                    maxrecords=maxrecords,
                    timeout_sec=timeout_sec,
                    retry_count=retry_count,
                    retry_wait_sec=retry_wait_sec,
                )
            except Exception as exc:
                print(f"[ERROR] {ticker} {window_start}~{window_end}: {exc}")
                time.sleep(max(sleep_seconds, 0.5))
                continue

            window_size = window_end - window_start
            if len(items) >= maxrecords and window_size > min_window:
                midpoint = window_start + window_size / 2
                windows.appendleft((midpoint, window_end))
                windows.appendleft((window_start, midpoint))
                print(
                    f"[SPLIT] {ticker} {window_start}~{window_end} "
                    f"hit cap={len(items)}; split finer."
                )
                continue
            if len(items) >= maxrecords and window_size <= min_window:
                print(
                    f"[WARN] {ticker} {window_start}~{window_end} "
                    f"still hit cap={len(items)} at min window."
                )

            kept = 0
            for item in items:
                row = article_to_row(item, ticker=ticker, query=query)
                if not row["headline"] or not row["date"]:
                    continue
                dedup_key = row["url"] or f"{row['date']}|{row['headline']}"
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                rows.append(row)
                ticker_added += 1
                kept += 1
                if len(rows) >= max_total_rows:
                    break
            print(
                f"[OK] {ticker} {window_start}~{window_end} fetched={len(items)} kept={kept} "
                f"total={len(rows)}"
            )
            time.sleep(max(0.0, sleep_seconds))
        print(f"[DONE] {ticker} added={ticker_added} cumulative={len(rows)}")

    rows.sort(key=lambda x: (x["date"], x["seendate"], x["headline"]))
    fieldnames = [
        "date",
        "headline",
        "ticker",
        "query",
        "seendate",
        "url",
        "domain",
        "language",
        "sourcecountry",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[SAVE] {len(rows)} rows -> {output_path}")
    return len(rows)


def parse_ticker_list(raw: str) -> list[str]:
    values = [x.strip().upper() for x in raw.split(",") if x.strip()]
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def resolve_queries(
    tickers: list[str],
    query_suffix: str,
    custom_query: str | None,
) -> list[tuple[str, str]]:
    if custom_query:
        if len(tickers) != 1:
            raise ValueError("When `--query` is provided, pass exactly one ticker in `--tickers`.")
        return [(tickers[0], custom_query)]

    queries: list[tuple[str, str]] = []
    for ticker in tickers:
        aliases = DEFAULT_UNIVERSE.get(ticker, [])
        query = build_query(ticker, aliases, query_suffix=query_suffix)
        queries.append((ticker, query))
    return queries


def main() -> None:
    today_str = datetime.now(UTC).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(
        description="Fetch GDELT page titles for multiple large-cap tickers."
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["run"],
        help="Optional compatibility command. Use 'run' or omit it.",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(DEFAULT_UNIVERSE.keys()),
        help="Comma-separated tickers, e.g. AAPL,MSFT,NVDA",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional custom GDELT query for single ticker mode.",
    )
    parser.add_argument(
        "--query-suffix",
        type=str,
        default="sourcelang:english",
        help="Suffix appended to generated ticker queries.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2024-01-01",
        help="Start datetime (inclusive).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=today_str,
        help="End datetime (exclusive).",
    )
    parser.add_argument(
        "--max-total-rows",
        type=int,
        default=120000,
        help="Stop once total kept rows reach this target.",
    )
    parser.add_argument(
        "--maxrecords",
        type=int,
        default=250,
        help="Max records per API request.",
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=12,
        help="Initial query window size in hours.",
    )
    parser.add_argument(
        "--min-window-minutes",
        type=int,
        default=15,
        help="Do not split windows below this size.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.1,
        help="Sleep between successful requests.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=30,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--retry-count",
        type=int,
        default=2,
        help="Retry times after initial request failure.",
    )
    parser.add_argument(
        "--retry-wait-sec",
        type=float,
        default=0.5,
        help="Sleep between retries.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/gdelt_gkg_page_titles.csv",
        help="Output CSV path; compatible with run_pipeline.py --gdelt_source",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned queries/windows without sending API requests.",
    )
    args = parser.parse_args()

    tickers = parse_ticker_list(args.tickers)
    if not tickers:
        raise ValueError("No ticker provided.")
    queries = resolve_queries(
        tickers=tickers,
        query_suffix=args.query_suffix,
        custom_query=args.query,
    )
    run(
        queries=queries,
        start_dt=parse_dt(args.start),
        end_dt=parse_dt(args.end),
        output_path=Path(args.output),
        max_total_rows=args.max_total_rows,
        maxrecords=args.maxrecords,
        window_hours=args.window_hours,
        min_window_minutes=args.min_window_minutes,
        sleep_seconds=args.sleep_seconds,
        timeout_sec=args.timeout_sec,
        retry_count=args.retry_count,
        retry_wait_sec=args.retry_wait_sec,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
