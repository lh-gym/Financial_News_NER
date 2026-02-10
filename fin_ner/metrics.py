from collections import defaultdict
from typing import Any

from sklearn.metrics import classification_report

from .data import TaggedExample, bio_to_entities
from .model import FinancialNERModel


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def token_level_metrics(
    model: FinancialNERModel, examples: list[TaggedExample]
) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []

    for ex in examples:
        pred_labels = model.predict_labels(ex.tokens)
        y_true.extend(ex.labels)
        y_pred.extend(pred_labels)

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    return report


def entity_level_metrics(
    model: FinancialNERModel, examples: list[TaggedExample]
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for ex in examples:
        pred_labels = model.predict_labels(ex.tokens)
        pred_entities = bio_to_entities(ex.text, ex.offsets, pred_labels)

        pred_set = {(e["start"], e["end"], e["label"]) for e in pred_entities}
        gold_set = {(s, e, label) for s, e, label in ex.entities}

        matched = pred_set & gold_set
        tp += len(matched)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

        labels = {item[2] for item in pred_set | gold_set}
        for label in labels:
            pred_l = {x for x in pred_set if x[2] == label}
            gold_l = {x for x in gold_set if x[2] == label}
            match_l = pred_l & gold_l
            per_label[label]["tp"] += len(match_l)
            per_label[label]["fp"] += len(pred_l - gold_l)
            per_label[label]["fn"] += len(gold_l - pred_l)

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    by_label: dict[str, dict[str, float]] = {}
    for label, stats in sorted(per_label.items()):
        p = safe_div(stats["tp"], stats["tp"] + stats["fp"])
        r = safe_div(stats["tp"], stats["tp"] + stats["fn"])
        f = safe_div(2 * p * r, p + r)
        by_label[label] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
            "support": int(stats["tp"] + stats["fn"]),
        }

    return {
        "micro": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        },
        "by_label": by_label,
    }

