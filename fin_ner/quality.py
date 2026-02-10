import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .data import TaggedExample, bio_to_entities


@dataclass
class Issue:
    severity: str  # "error" | "warn" | "info"
    code: str
    message: str
    count: int = 1
    sample: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "count": int(self.count),
        }
        if self.sample is not None:
            payload["sample"] = self.sample
        return payload


def _add_issue(issues: list[Issue], issue: Issue) -> None:
    issues.append(issue)


def _try_parse_dates(series: pd.Series) -> tuple[int, list[str]]:
    parsed = pd.to_datetime(series, errors="coerce")
    invalid = parsed.isna()
    invalid_count = int(invalid.sum())
    sample_values = series[invalid].astype(str).head(3).tolist()
    return invalid_count, sample_values


def check_news_csv(path: Path) -> dict[str, Any]:
    issues: list[Issue] = []
    if not path.exists():
        _add_issue(
            issues,
            Issue("error", "news.missing_file", f"Missing news file: {path}", count=1),
        )
        return {"ok": False, "issues": [x.to_dict() for x in issues]}

    df = pd.read_csv(path)
    required = {"date", "headline"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        _add_issue(
            issues,
            Issue(
                "error",
                "news.missing_columns",
                f"Missing required columns: {missing_cols}",
                count=len(missing_cols),
            ),
        )
        return {"ok": False, "issues": [x.to_dict() for x in issues]}

    invalid_dates, date_samples = _try_parse_dates(df["date"])
    if invalid_dates:
        _add_issue(
            issues,
            Issue(
                "error",
                "news.invalid_dates",
                "Found unparseable 'date' values.",
                count=invalid_dates,
                sample=date_samples,
            ),
        )

    empty_headline = df["headline"].isna() | (df["headline"].astype(str).str.strip() == "")
    empty_count = int(empty_headline.sum())
    if empty_count:
        _add_issue(
            issues,
            Issue(
                "error",
                "news.empty_headline",
                "Found empty headline values.",
                count=empty_count,
            ),
        )

    dup_count = int(df.duplicated(subset=["date", "headline"]).sum())
    if dup_count:
        _add_issue(
            issues,
            Issue(
                "warn",
                "news.duplicate_rows",
                "Found duplicate (date, headline) rows.",
                count=dup_count,
            ),
        )

    ok = not any(x.severity == "error" for x in issues)
    return {
        "ok": ok,
        "rows": int(len(df)),
        "issues": [x.to_dict() for x in issues],
    }


def check_returns_csv(path: Path) -> dict[str, Any]:
    issues: list[Issue] = []
    if not path.exists():
        _add_issue(
            issues,
            Issue(
                "warn",
                "returns.missing_file",
                f"Missing returns file: {path}. Backtest may regenerate synthetic returns.",
                count=1,
            ),
        )
        return {"ok": True, "issues": [x.to_dict() for x in issues]}

    df = pd.read_csv(path)
    required = {"date", "ticker", "next_day_return"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        _add_issue(
            issues,
            Issue(
                "error",
                "returns.missing_columns",
                f"Missing required columns: {missing_cols}",
                count=len(missing_cols),
            ),
        )
        return {"ok": False, "issues": [x.to_dict() for x in issues]}

    invalid_dates, date_samples = _try_parse_dates(df["date"])
    if invalid_dates:
        _add_issue(
            issues,
            Issue(
                "error",
                "returns.invalid_dates",
                "Found unparseable 'date' values.",
                count=invalid_dates,
                sample=date_samples,
            ),
        )

    invalid_ticker = ~df["ticker"].astype(str).str.fullmatch(r"[A-Z]{1,5}")
    invalid_ticker_count = int(invalid_ticker.sum())
    if invalid_ticker_count:
        _add_issue(
            issues,
            Issue(
                "warn",
                "returns.invalid_ticker",
                "Found tickers not matching pattern [A-Z]{1,5}.",
                count=invalid_ticker_count,
                sample=df.loc[invalid_ticker, "ticker"].astype(str).head(3).tolist(),
            ),
        )

    # Numeric returns with finite values
    returns = pd.to_numeric(df["next_day_return"], errors="coerce")
    non_numeric = returns.isna()
    non_numeric_count = int(non_numeric.sum())
    if non_numeric_count:
        _add_issue(
            issues,
            Issue(
                "error",
                "returns.non_numeric",
                "Found non-numeric next_day_return values.",
                count=non_numeric_count,
                sample=df.loc[non_numeric, "next_day_return"].astype(str).head(3).tolist(),
            ),
        )

    dup_count = int(df.duplicated(subset=["date", "ticker"]).sum())
    if dup_count:
        _add_issue(
            issues,
            Issue(
                "warn",
                "returns.duplicate_rows",
                "Found duplicate (date, ticker) rows.",
                count=dup_count,
            ),
        )

    ok = not any(x.severity == "error" for x in issues)
    return {
        "ok": ok,
        "rows": int(len(df)),
        "unique_tickers": int(df["ticker"].nunique()),
        "issues": [x.to_dict() for x in issues],
    }


def _bio_is_valid(labels: list[str]) -> tuple[bool, int]:
    invalid = 0
    prev = "O"
    for label in labels:
        if label.startswith("I-"):
            ent_type = label[2:]
            if prev not in (f"B-{ent_type}", f"I-{ent_type}"):
                invalid += 1
        prev = label
    return invalid == 0, invalid


def check_tagged_jsonl(path: Path, max_samples: int = 50_000) -> dict[str, Any]:
    issues: list[Issue] = []
    if not path.exists():
        _add_issue(
            issues,
            Issue("error", "processed.missing_file", f"Missing file: {path}", count=1),
        )
        return {"ok": False, "issues": [x.to_dict() for x in issues]}

    n_rows = 0
    n_alignment_errors = 0
    n_bio_invalid = 0
    n_entity_mismatch = 0
    mismatch_samples: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if n_rows >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            n_rows += 1
            payload = json.loads(line)
            ex = TaggedExample.from_dict(payload)

            if not (len(ex.tokens) == len(ex.offsets) == len(ex.labels)):
                n_alignment_errors += 1
                if len(mismatch_samples) < 3:
                    mismatch_samples.append(
                        {
                            "text": ex.text,
                            "len_tokens": len(ex.tokens),
                            "len_offsets": len(ex.offsets),
                            "len_labels": len(ex.labels),
                        }
                    )
                continue

            # Check token<->offset substring alignment
            for token, (start, end) in zip(ex.tokens, ex.offsets):
                if start < 0 or end > len(ex.text) or start >= end:
                    n_alignment_errors += 1
                    break
                if ex.text[start:end] != token:
                    n_alignment_errors += 1
                    break

            valid_bio, invalid_count = _bio_is_valid(ex.labels)
            if not valid_bio:
                n_bio_invalid += invalid_count

            # Gold entities should match BIO reconstruction (this should be true for our generator)
            gold_set = {(s, e, label) for s, e, label in ex.entities}
            bio_entities = bio_to_entities(ex.text, ex.offsets, ex.labels)
            bio_set = {(e["start"], e["end"], e["label"]) for e in bio_entities}
            if gold_set != bio_set:
                n_entity_mismatch += 1
                if len(mismatch_samples) < 3:
                    mismatch_samples.append(
                        {
                            "text": ex.text,
                            "gold_entities": sorted(list(gold_set))[:6],
                            "bio_entities": sorted(list(bio_set))[:6],
                        }
                    )

    if n_alignment_errors:
        _add_issue(
            issues,
            Issue(
                "error",
                "processed.token_offset_mismatch",
                "Found token/offset/label alignment errors.",
                count=n_alignment_errors,
                sample=mismatch_samples[:2] if mismatch_samples else None,
            ),
        )

    if n_bio_invalid:
        _add_issue(
            issues,
            Issue(
                "error",
                "processed.invalid_bio",
                "Found invalid BIO transitions (I- without preceding B-/I- of same type).",
                count=n_bio_invalid,
            ),
        )

    if n_entity_mismatch:
        _add_issue(
            issues,
            Issue(
                "warn",
                "processed.gold_bio_mismatch",
                "Gold entities do not match BIO-derived entities for some rows.",
                count=n_entity_mismatch,
                sample=mismatch_samples[:2] if mismatch_samples else None,
            ),
        )

    ok = not any(x.severity == "error" for x in issues)
    return {
        "ok": ok,
        "rows_checked": int(n_rows),
        "issues": [x.to_dict() for x in issues],
    }


def run_quality_checks(
    news_path: Path,
    returns_path: Path,
    processed_paths: list[Path],
    out_path: Path,
) -> dict[str, Any]:
    report = {
        "news": check_news_csv(news_path),
        "returns": check_returns_csv(returns_path),
        "processed": {p.name: check_tagged_jsonl(p) for p in processed_paths},
    }
    report["ok"] = bool(report["news"]["ok"]) and all(
        x["ok"] for x in report["processed"].values()
    )
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

