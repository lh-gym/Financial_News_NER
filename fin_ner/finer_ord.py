from pathlib import Path
from typing import Iterable

from .data import TaggedExample


def _parse_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line:
        return None
    if line.startswith("-DOCSTART-"):
        return None

    if "\t" in line:
        parts = [x for x in line.split("\t") if x]
    else:
        parts = [x for x in line.split(" ") if x]
    if len(parts) < 2:
        return None
    token = parts[0]
    label = parts[-1]
    return token, label


def _labels_to_entities(
    text: str, offsets: list[tuple[int, int]], labels: list[str]
) -> list[tuple[int, int, str]]:
    entities: list[tuple[int, int, str]] = []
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
            entities.append((start, end, ent_type))
            continue
        idx += 1
    return entities


def _build_example(tokens: list[str], labels: list[str]) -> TaggedExample:
    text_parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for token in tokens:
        if text_parts:
            text_parts.append(" ")
            cursor += 1
        start = cursor
        text_parts.append(token)
        cursor += len(token)
        offsets.append((start, cursor))
    text = "".join(text_parts)
    entities = _labels_to_entities(text, offsets, labels)
    return TaggedExample(
        text=text,
        tokens=tokens,
        offsets=offsets,
        labels=labels,
        entities=entities,
    )


def read_finer_ord_file(path: Path) -> list[TaggedExample]:
    examples: list[TaggedExample] = []
    current_tokens: list[str] = []
    current_labels: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            parsed = _parse_line(raw_line)
            if parsed is None:
                if current_tokens:
                    examples.append(_build_example(current_tokens, current_labels))
                    current_tokens = []
                    current_labels = []
                continue
            token, label = parsed
            current_tokens.append(token)
            current_labels.append(label)

    if current_tokens:
        examples.append(_build_example(current_tokens, current_labels))
    return examples


def finer_ord_available(paths: Iterable[Path]) -> bool:
    return all(path.exists() and path.is_file() for path in paths)

