from pathlib import Path
from typing import Any

from .data import TaggedExample
from .metrics import entity_level_metrics, token_level_metrics
from .model import FinancialNERModel


def train_and_evaluate(
    train_data: list[TaggedExample],
    dev_data: list[TaggedExample],
    test_data: list[TaggedExample],
    model_path: Path,
    seed: int,
) -> tuple[FinancialNERModel, dict[str, Any]]:
    model = FinancialNERModel(random_state=seed)
    model.fit(train_data)
    model.save(model_path)

    metrics = {
        "dataset_size": {
            "train": len(train_data),
            "dev": len(dev_data),
            "test": len(test_data),
        },
        "token_dev": token_level_metrics(model, dev_data),
        "token_test": token_level_metrics(model, test_data),
        "entity_dev": entity_level_metrics(model, dev_data),
        "entity_test": entity_level_metrics(model, test_data),
    }
    return model, metrics

