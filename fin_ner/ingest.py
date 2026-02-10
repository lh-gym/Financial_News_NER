from pathlib import Path
from typing import Any

import pandas as pd


def _first_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _normalize_date_value(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 8:
        candidate = digits[:8]
        try:
            parsed = pd.to_datetime(candidate, format="%Y%m%d", errors="raise")
            return parsed.strftime("%Y-%m-%d")
        except Exception:
            pass

    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def normalize_gdelt_titles(
    source_path: Path,
    out_path: Path,
    max_rows: int | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(source_path)

    title_col = _first_existing(
        df,
        [
            "PAGE TITLE",
            "PAGE_TITLE",
            "title",
            "headline",
            "V2Themes",
        ],
    )
    date_col = _first_existing(
        df,
        [
            "DATE",
            "SQLDATE",
            "date",
            "publish_date",
        ],
    )
    if title_col is None:
        raise ValueError("Cannot find title column in GDELT input file.")
    if date_col is None:
        raise ValueError("Cannot find date column in GDELT input file.")

    out_df = pd.DataFrame(
        {
            "date": df[date_col].map(_normalize_date_value),
            "headline": df[title_col].astype(str).str.strip(),
        }
    )

    out_df = out_df.dropna(subset=["date", "headline"])
    out_df = out_df[out_df["headline"] != ""]
    out_df = out_df.drop_duplicates(subset=["date", "headline"]).sort_values("date")

    if max_rows is not None and max_rows > 0:
        out_df = out_df.head(max_rows)

    out_df.to_csv(out_path, index=False)
    return out_df

