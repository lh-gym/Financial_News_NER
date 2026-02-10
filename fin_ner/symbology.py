from pathlib import Path

import pandas as pd


def _normalize_name(text: str) -> str:
    clean = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower())
    return " ".join(clean.split())


def load_openfigi_mapping(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    if df.empty:
        return {}

    company_col = None
    for col in ["company", "company_name", "name", "entity", "issuer"]:
        if col in df.columns:
            company_col = col
            break

    ticker_col = None
    for col in ["ticker", "symbol"]:
        if col in df.columns:
            ticker_col = col
            break

    figi_col = None
    for col in ["figi", "composite_figi", "compositeFIGI"]:
        if col in df.columns:
            figi_col = col
            break

    if company_col is None or ticker_col is None:
        return {}

    mapping: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        company = str(row[company_col]).strip()
        ticker = str(row[ticker_col]).strip().upper()
        if not company or not ticker or company.lower() == "nan" or ticker.lower() == "nan":
            continue
        norm = _normalize_name(company)
        payload = {"ticker": ticker}
        if figi_col is not None:
            figi = str(row[figi_col]).strip()
            if figi and figi.lower() != "nan":
                payload["figi"] = figi
        mapping[norm] = payload
    return mapping


def resolve_from_company(
    company_names: list[str],
    mapping: dict[str, dict[str, str]],
) -> tuple[str | None, str | None]:
    for name in company_names:
        norm = _normalize_name(name)
        if norm in mapping:
            payload = mapping[norm]
            return payload.get("ticker"), payload.get("figi")
    return None, None

