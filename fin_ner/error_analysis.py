from pathlib import Path

import pandas as pd

from .data import TaggedExample, bio_to_entities
from .model import FinancialNERModel


def write_entity_error_analysis(
    model: FinancialNERModel,
    examples: list[TaggedExample],
    out_path: Path,
    split_name: str,
    max_rows: int = 500,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for ex in examples:
        pred_labels = model.predict_labels(ex.tokens)
        pred_entities = bio_to_entities(ex.text, ex.offsets, pred_labels)

        pred_set = {(e["start"], e["end"], e["label"]) for e in pred_entities}
        gold_set = {(s, e, label) for s, e, label in ex.entities}

        for (s, e, label) in sorted(gold_set - pred_set):
            rows.append(
                {
                    "split": split_name,
                    "error_type": "FN",
                    "label": label,
                    "start": s,
                    "end": e,
                    "span_text": ex.text[s:e],
                    "text": ex.text,
                }
            )
            if len(rows) >= max_rows:
                break
        if len(rows) >= max_rows:
            break

        for (s, e, label) in sorted(pred_set - gold_set):
            rows.append(
                {
                    "split": split_name,
                    "error_type": "FP",
                    "label": label,
                    "start": s,
                    "end": e,
                    "span_text": ex.text[s:e],
                    "text": ex.text,
                }
            )
            if len(rows) >= max_rows:
                break
        if len(rows) >= max_rows:
            break

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df

