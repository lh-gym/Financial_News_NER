import json
import random
import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


TOKEN_PATTERN = re.compile(
    r"\$?\d+(?:\.\d+)?(?:%|bn|billion|m|million)?|[A-Za-z]+[A-Za-z0-9]*|[()]|[^\w\s]"
)


@dataclass
class TaggedExample:
    text: str
    tokens: list[str]
    offsets: list[tuple[int, int]]
    labels: list[str]
    entities: list[tuple[int, int, str]]

    def to_serializable(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["offsets"] = [list(x) for x in self.offsets]
        payload["entities"] = [list(x) for x in self.entities]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaggedExample":
        return cls(
            text=payload["text"],
            tokens=list(payload["tokens"]),
            offsets=[(int(x[0]), int(x[1])) for x in payload["offsets"]],
            labels=list(payload["labels"]),
            entities=[(int(x[0]), int(x[1]), x[2]) for x in payload["entities"]],
        )


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    for match in TOKEN_PATTERN.finditer(text):
        tokens.append(match.group())
        offsets.append((match.start(), match.end()))
    return tokens, offsets


def locate_entities_in_order(
    text: str, ordered_entities: list[tuple[str, str]]
) -> list[tuple[int, int, str]]:
    entities: list[tuple[int, int, str]] = []
    cursor = 0
    for value, label in ordered_entities:
        if not value:
            raise ValueError(f"Empty entity value for label={label} in sentence: {text}")

        # Prefer boundary-aware matching for alnum entities (esp. TICKER) to avoid
        # substring collisions like 'JPM' inside 'JPMorgan' or 'C' inside 'Citigroup'.
        use_boundary = (value[0].isalnum() and value[-1].isalnum()) or label == "TICKER"
        if use_boundary:
            pattern = r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])"
            match = re.search(pattern, text[cursor:])
            if match is not None:
                start = cursor + match.start()
                end = cursor + match.end()
            else:
                match = re.search(pattern, text)
                if match is None:
                    raise ValueError(f"Cannot find entity text '{value}' in sentence: {text}")
                start = match.start()
                end = match.end()
        else:
            start = text.find(value, cursor)
            if start < 0:
                start = text.find(value)
                if start < 0:
                    raise ValueError(f"Cannot find entity text '{value}' in sentence: {text}")
            end = start + len(value)
        entities.append((start, end, label))
        cursor = end
    return entities


def char_spans_to_bio(
    offsets: list[tuple[int, int]], entities: list[tuple[int, int, str]]
) -> list[str]:
    labels = ["O"] * len(offsets)
    for start, end, label in entities:
        token_ids = [
            i for i, (t_start, t_end) in enumerate(offsets) if t_start >= start and t_end <= end
        ]
        if not token_ids:
            continue
        labels[token_ids[0]] = f"B-{label}"
        for idx in token_ids[1:]:
            labels[idx] = f"I-{label}"
    return labels


def bio_to_entities(
    text: str, offsets: list[tuple[int, int]], labels: list[str]
) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    idx = 0
    while idx < len(labels):
        label = labels[idx]
        if label.startswith("B-"):
            ent_type = label[2:]
            start = offsets[idx][0]
            end = offsets[idx][1]
            idx += 1
            while idx < len(labels) and labels[idx] == f"I-{ent_type}":
                end = offsets[idx][1]
                idx += 1
            entities.append(
                {
                    "start": start,
                    "end": end,
                    "label": ent_type,
                    "text": text[start:end],
                }
            )
            continue
        idx += 1
    return entities


def build_synthetic_corpus(n_examples: int, seed: int) -> list[TaggedExample]:
    rng = random.Random(seed)

    companies = [
        ("Apple", "AAPL"),
        ("Microsoft", "MSFT"),
        ("Amazon", "AMZN"),
        ("NVIDIA", "NVDA"),
        ("JPMorgan", "JPM"),
        ("Goldman Sachs", "GS"),
        ("Morgan Stanley", "MS"),
        ("BlackRock", "BLK"),
        ("Visa", "V"),
        ("Mastercard", "MA"),
        ("Bank of America", "BAC"),
        ("Citigroup", "C"),
        ("Tesla", "TSLA"),
        ("Meta Platforms", "META"),
        ("Alphabet", "GOOGL"),
    ]
    metrics = [
        "EPS",
        "revenue",
        "operating margin",
        "net income",
        "loan growth",
        "AUM",
        "net interest income",
        "free cash flow",
    ]
    periods = [
        "Q1 2025",
        "Q2 2025",
        "Q3 2025",
        "Q4 2025",
        "FY2025",
        "FY2026",
    ]
    dollar_values = [
        "$1.2 billion",
        "$850 million",
        "$4.25",
        "$2.10",
        "$14.8 billion",
        "$900 million",
        "$6.4 billion",
    ]
    growth_values = ["12%", "18%", "9%", "3%", "-4%", "-8%"]

    positive_events = [
        "beat",
        "raised",
        "upgraded",
        "reiterated buy on",
        "maintained overweight on",
    ]
    negative_events = [
        "missed",
        "cut",
        "downgraded",
        "lowered",
        "issued warning on",
    ]
    neutral_events = [
        "maintained",
        "reiterated",
    ]
    rating_houses = [
        "Goldman Sachs",
        "Morgan Stanley",
        "UBS",
        "Barclays",
        "JPMorgan",
    ]

    examples: list[TaggedExample] = []
    for _ in range(n_examples):
        company, ticker = rng.choice(companies)
        period = rng.choice(periods)
        metric = rng.choice(metrics)
        event_bucket = rng.choice(["positive", "negative", "neutral"])

        if event_bucket == "positive":
            event = rng.choice(positive_events)
        elif event_bucket == "negative":
            event = rng.choice(negative_events)
        else:
            event = rng.choice(neutral_events)

        template_id = rng.randint(1, 4)
        if template_id == 1:
            value = rng.choice(dollar_values)
            text = (
                f"{company} ({ticker}) {event} {metric} expectations and reported "
                f"{value} for {period}."
            )
            ordered_entities = [
                (company, "COMPANY"),
                (ticker, "TICKER"),
                (event, "EVENT"),
                (metric, "METRIC"),
                (value, "VALUE"),
                (period, "PERIOD"),
            ]
        elif template_id == 2:
            value = rng.choice(growth_values)
            text = (
                f"{company} ({ticker}) {event} guidance for {period} and sees "
                f"{value} {metric} growth."
            )
            ordered_entities = [
                (company, "COMPANY"),
                (ticker, "TICKER"),
                (event, "EVENT"),
                (period, "PERIOD"),
                (value, "VALUE"),
                (metric, "METRIC"),
            ]
        elif template_id == 3:
            house = rng.choice(rating_houses)
            rating_event = rng.choice(["upgraded", "downgraded", "reiterated"])
            value = rng.choice(["$180", "$220", "$95", "$310"])
            text = (
                f"{house} {rating_event} {company} ({ticker}) and set a {value} "
                f"price target for {period}."
            )
            ordered_entities = [
                (rating_event, "EVENT"),
                (company, "COMPANY"),
                (ticker, "TICKER"),
                ("price target", "METRIC"),
                (value, "VALUE"),
                (period, "PERIOD"),
            ]
        else:
            value = rng.choice(dollar_values + growth_values)
            outlook_event = rng.choice(["raised", "cut", "reiterated"])
            text = (
                f"{company} ({ticker}) posted {value} {metric} in {period} while "
                f"management {outlook_event} outlook."
            )
            ordered_entities = [
                (company, "COMPANY"),
                (ticker, "TICKER"),
                (value, "VALUE"),
                (metric, "METRIC"),
                (period, "PERIOD"),
                (outlook_event, "EVENT"),
            ]

        entities = locate_entities_in_order(text, ordered_entities)
        tokens, offsets = tokenize_with_offsets(text)
        labels = char_spans_to_bio(offsets, entities)
        examples.append(
            TaggedExample(
                text=text,
                tokens=tokens,
                offsets=offsets,
                labels=labels,
                entities=entities,
            )
        )
    return examples


def split_dataset(
    examples: list[TaggedExample], seed: int
) -> tuple[list[TaggedExample], list[TaggedExample], list[TaggedExample]]:
    shuffled = list(examples)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * 0.7)
    n_dev = int(n_total * 0.15)

    train = shuffled[:n_train]
    dev = shuffled[n_train : n_train + n_dev]
    test = shuffled[n_train + n_dev :]
    return train, dev, test


def write_jsonl(examples: list[TaggedExample], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_serializable(), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[TaggedExample]:
    records: list[TaggedExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            records.append(TaggedExample.from_dict(payload))
    return records


def generate_news_sample(path: Path, seed: int, n_rows: int = 120) -> pd.DataFrame:
    samples = build_synthetic_corpus(n_rows, seed=seed + 99)
    start = date(2025, 1, 2)
    rows: list[dict[str, str]] = []
    for i, sample in enumerate(samples):
        row_date = start + timedelta(days=i % 30)
        rows.append({"date": row_date.isoformat(), "headline": sample.text})

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df
