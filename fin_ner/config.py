from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "output"
MODELS_DIR = ROOT_DIR / "models"

TRAIN_PATH = PROCESSED_DIR / "train.jsonl"
DEV_PATH = PROCESSED_DIR / "dev.jsonl"
TEST_PATH = PROCESSED_DIR / "test.jsonl"
RAW_NEWS_PATH = RAW_DIR / "news_sample.csv"
RAW_RETURNS_PATH = RAW_DIR / "returns_sample.csv"
RAW_GDELT_SOURCE_PATH = RAW_DIR / "gdelt_gkg_page_titles.csv"
OPENFIGI_MAP_PATH = RAW_DIR / "openfigi_mapping.csv"
FINER_ORD_DIR = RAW_DIR / "finer_ord"
FINER_ORD_TRAIN_PATH = FINER_ORD_DIR / "train.txt"
FINER_ORD_DEV_PATH = FINER_ORD_DIR / "dev.txt"
FINER_ORD_TEST_PATH = FINER_ORD_DIR / "test.txt"

MODEL_PATH = MODELS_DIR / "financial_ner.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
DATA_QUALITY_PATH = OUTPUT_DIR / "data_quality_report.json"
EXTRACTIONS_PATH = OUTPUT_DIR / "entity_extractions.csv"
SIGNALS_PATH = OUTPUT_DIR / "daily_signals.csv"
EVENT_FEATURES_PATH = OUTPUT_DIR / "daily_ticker_event_features.csv"
KG_NODES_PATH = OUTPUT_DIR / "kg_nodes.csv"
KG_EDGES_PATH = OUTPUT_DIR / "kg_edges.csv"
KG_STATS_PATH = OUTPUT_DIR / "kg_stats.json"
ERROR_ANALYSIS_PATH = OUTPUT_DIR / "entity_error_analysis.csv"
BACKTEST_DAILY_PATH = OUTPUT_DIR / "backtest_daily_returns.csv"
BACKTEST_SUMMARY_PATH = OUTPUT_DIR / "backtest_summary.json"

SEED = 42
N_SYNTHETIC_EXAMPLES = 900

ENTITY_TYPES = (
    "COMPANY",
    "TICKER",
    "EVENT",
    "METRIC",
    "VALUE",
    "PERIOD",
)


def ensure_directories() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
