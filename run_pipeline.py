import argparse
import json
from pathlib import Path
from typing import Any

from fin_ner.backtest import run_backtest
from fin_ner.config import (
    BACKTEST_DAILY_PATH,
    BACKTEST_SUMMARY_PATH,
    DATA_QUALITY_PATH,
    DEV_PATH,
    ERROR_ANALYSIS_PATH,
    EVENT_FEATURES_PATH,
    EXTRACTIONS_PATH,
    FINER_ORD_TRAIN_PATH,
    KG_EDGES_PATH,
    KG_NODES_PATH,
    KG_STATS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    N_SYNTHETIC_EXAMPLES,
    OPENFIGI_MAP_PATH,
    RAW_GDELT_SOURCE_PATH,
    RAW_NEWS_PATH,
    RAW_RETURNS_PATH,
    SEED,
    SIGNALS_PATH,
    TEST_PATH,
    TRAIN_PATH,
    ensure_directories,
)
from fin_ner.data import (
    build_synthetic_corpus,
    generate_news_sample,
    split_dataset,
    write_jsonl,
)
from fin_ner.finer_ord import finer_ord_available, read_finer_ord_file
from fin_ner.ingest import normalize_gdelt_titles
from fin_ner.signal import build_signals
from fin_ner.training import train_and_evaluate
from fin_ner.quality import run_quality_checks
from fin_ner.error_analysis import write_entity_error_analysis
from fin_ner.kg import build_knowledge_graph
from fin_ner.symbology import load_openfigi_mapping


def to_builtin(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run financial NER demo pipeline.")
    parser.add_argument(
        "--dataset_source",
        choices=["synthetic", "finer_ord"],
        default="synthetic",
        help="NER training corpus source.",
    )
    parser.add_argument(
        "--n_examples",
        type=int,
        default=N_SYNTHETIC_EXAMPLES,
        help="Number of synthetic labeled examples for NER training.",
    )
    parser.add_argument(
        "--finer_ord_dir",
        type=str,
        default=str(FINER_ORD_TRAIN_PATH.parent),
        help="Directory containing FiNER-ORD train/dev/test files.",
    )
    parser.add_argument(
        "--gdelt_source",
        type=str,
        default=str(RAW_GDELT_SOURCE_PATH),
        help="Path to raw GDELT GKG titles csv.",
    )
    parser.add_argument(
        "--gdelt_max_rows",
        type=int,
        default=120_000,
        help="Max number of GDELT rows to ingest into normalized news file.",
    )
    parser.add_argument(
        "--synthetic_news_rows",
        type=int,
        default=140,
        help="Synthetic news rows if GDELT source is unavailable.",
    )
    parser.add_argument(
        "--openfigi_map_path",
        type=str,
        default=str(OPENFIGI_MAP_PATH),
        help="OpenFIGI mapping csv path for company->ticker resolution.",
    )
    args = parser.parse_args()

    ensure_directories()

    dataset_source_used = args.dataset_source
    train_data = []
    dev_data = []
    test_data = []
    if args.dataset_source == "finer_ord":
        finer_dir = Path(args.finer_ord_dir)
        raw_train = finer_dir / "train.txt"
        raw_dev = finer_dir / "dev.txt"
        raw_test = finer_dir / "test.txt"
        if finer_ord_available([raw_train, raw_dev, raw_test]):
            train_data = read_finer_ord_file(raw_train)
            dev_data = read_finer_ord_file(raw_dev)
            test_data = read_finer_ord_file(raw_test)
        else:
            dataset_source_used = "synthetic_fallback"

    if not train_data:
        all_examples = build_synthetic_corpus(n_examples=args.n_examples, seed=SEED)
        train_data, dev_data, test_data = split_dataset(all_examples, seed=SEED)

    write_jsonl(train_data, TRAIN_PATH)
    write_jsonl(dev_data, DEV_PATH)
    write_jsonl(test_data, TEST_PATH)

    gdelt_source = Path(args.gdelt_source)
    if gdelt_source.exists():
        news_df = normalize_gdelt_titles(
            source_path=gdelt_source,
            out_path=RAW_NEWS_PATH,
            max_rows=args.gdelt_max_rows,
        )
        news_source_used = "gdelt"
    else:
        news_df = generate_news_sample(
            RAW_NEWS_PATH, seed=SEED, n_rows=args.synthetic_news_rows
        )
        news_source_used = "synthetic_fallback"

    openfigi_map = load_openfigi_mapping(Path(args.openfigi_map_path))

    run_quality_checks(
        news_path=RAW_NEWS_PATH,
        returns_path=RAW_RETURNS_PATH,
        processed_paths=[TRAIN_PATH, DEV_PATH, TEST_PATH],
        out_path=DATA_QUALITY_PATH,
    )

    model, metrics = train_and_evaluate(
        train_data=train_data,
        dev_data=dev_data,
        test_data=test_data,
        model_path=MODEL_PATH,
        seed=SEED,
    )
    write_entity_error_analysis(
        model=model,
        examples=test_data,
        out_path=ERROR_ANALYSIS_PATH,
        split_name="test",
        max_rows=500,
    )
    metrics["run_profile"] = {
        "dataset_source": dataset_source_used,
        "news_source": news_source_used,
        "news_rows": int(len(news_df)),
        "openfigi_mappings": int(len(openfigi_map)),
    }
    METRICS_PATH.write_text(
        json.dumps(to_builtin(metrics), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _, signal_df = build_signals(
        model=model,
        news_path=str(RAW_NEWS_PATH),
        extractions_path=str(EXTRACTIONS_PATH),
        signals_path=str(EVENT_FEATURES_PATH),
        openfigi_map=openfigi_map,
    )
    signal_df.to_csv(SIGNALS_PATH, index=False)
    build_knowledge_graph(
        extractions_path=EXTRACTIONS_PATH,
        nodes_path=KG_NODES_PATH,
        edges_path=KG_EDGES_PATH,
        stats_path=KG_STATS_PATH,
    )
    backtest_summary = run_backtest(
        signal_df=signal_df,
        returns_path=RAW_RETURNS_PATH,
        daily_out_path=BACKTEST_DAILY_PATH,
        summary_out_path=BACKTEST_SUMMARY_PATH,
        seed=SEED,
    )

    print("=== Financial NER Demo Complete ===")
    print(f"Train/Dev/Test: {len(train_data)}/{len(dev_data)}/{len(test_data)}")
    print("Dataset source:", dataset_source_used)
    print("News source:", news_source_used, "rows:", len(news_df))
    print("OpenFIGI map entries:", len(openfigi_map))
    print(
        "Entity Test F1:",
        metrics["entity_test"]["micro"]["f1"],
    )
    print("Backtest summary:", backtest_summary)
    print("Saved model:", MODEL_PATH)
    print("Saved metrics:", METRICS_PATH)
    print("Saved event features:", EVENT_FEATURES_PATH)
    print("Saved signals:", SIGNALS_PATH)
    print("Saved backtest:", BACKTEST_SUMMARY_PATH)


if __name__ == "__main__":
    main()
