# Financial NER Pipeline (Quant Equity DS Portfolio)

目标：把 unstructured finance text 变成可以直接服务 alpha research 的结构化数据。

- 输入：`GDELT 2.0 GKG (PAGE TITLE)` 级别的新闻标题（或 demo 回退数据）
- 模型：token-level NER（FiNER-ORD / BIO tags），sparse features + Logistic Regression + BIO-constrained Viterbi decoding
- 输出：
  - char-offset 实体 spans（可回溯到原文）
  - `date x ticker` 的 daily event features（可做因子/特征）
  - OpenFIGI symbology 解析（company mention -> public equity）
  - QA gates + FP/FN exports + ticker-entity relationship graph

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Demo 回退模式（没有真实数据也能跑完整流程）：

```bash
python run_pipeline.py
```

真实数据模式（与你简历描述一致）：

```bash
python run_pipeline.py \
  --dataset_source finer_ord \
  --finer_ord_dir data/raw/finer_ord \
  --gdelt_source data/raw/gdelt_gkg_page_titles.csv \
  --gdelt_max_rows 120000 \
  --openfigi_map_path data/raw/openfigi_mapping.csv
```

---

## Repo Layout

| Path | Type | Produced by | What it is |
|---|---|---|---|
| `run_pipeline.py` | code | hand-written | Pipeline entrypoint + CLI; orchestrates ingestion, training, QA, extraction, features, graph, backtest |
| `fin_ner/` | package | hand-written | All pipeline components (data, model, metrics, QA, graph, etc.) |
| `requirements.txt` | config | hand-written | Minimal runtime deps |
| `.gitignore` | config | hand-written | Ignore cache/venv |
| `PROJECT_DESCRIPTION.md` | doc | hand-written | Resume-ready bullets (update metrics from `data/output/metrics.json`) |
| `data/raw/` | data | external or generated | Raw inputs (GDELT, FiNER-ORD, OpenFIGI) + demo fallbacks |
| `data/processed/` | data | `run_pipeline.py` | Normalized labeled dataset in JSONL (train/dev/test) |
| `data/output/` | data | `run_pipeline.py` | All pipeline outputs (metrics, QA report, extractions, features, graph, error analysis, backtest) |
| `models/` | model | `run_pipeline.py` | Trained model artifact (`joblib`) |

---

## Data Flow (End-to-End)

1. Build or load labeled NER dataset
   - `--dataset_source finer_ord`: reads `data/raw/finer_ord/train.txt|dev.txt|test.txt`
   - fallback: generates synthetic labeled sentences (`fin_ner/data.py`)
2. Build normalized news feed
   - if `--gdelt_source` exists: normalize GDELT titles to `data/raw/news_sample.csv`
   - fallback: generate synthetic headlines (`fin_ner/data.py`)
3. Load OpenFIGI mapping (optional)
4. QA gates
   - raw `news/returns` schema + date parsing + null + duplicates
   - processed jsonl alignment + BIO validity
5. Train NER model
6. Evaluate + export entity FP/FN examples
7. Run NER inference on news titles -> entity spans
8. Resolve mentions to tickers (NER ticker / regex / OpenFIGI)
9. Aggregate daily per-ticker event features
10. Build ticker-entity graph
11. (Demo) backtest harness using next-day returns

---

## Code Reference (File-by-File, Function-by-Function)

### `run_pipeline.py`

Entry point that wires everything together.

| Symbol | What it does | Inputs | Outputs / Side effects |
|---|---|---|---|
| `to_builtin(obj)` | Converts numpy scalars/dicts/lists into JSON-serializable python types | nested objects | python builtin types |
| `main()` | CLI parse + pipeline orchestration | CLI args + files in `data/raw/` | writes `data/processed/*`, `data/output/*`, `models/*` |

CLI args (where they are used):
| Arg | Meaning | Used for |
|---|---|---|
| `--dataset_source {synthetic,finer_ord}` | Choose training corpus | selects FiNER-ORD loader vs synthetic generator |
| `--n_examples` | Synthetic labeled sample count | `fin_ner/data.py:build_synthetic_corpus` |
| `--finer_ord_dir` | FiNER-ORD directory containing `train.txt/dev.txt/test.txt` | `fin_ner/finer_ord.py:read_finer_ord_file` |
| `--gdelt_source` | Raw GDELT csv path | `fin_ner/ingest.py:normalize_gdelt_titles` |
| `--gdelt_max_rows` | Cap rows ingested from GDELT | `normalize_gdelt_titles(..., max_rows=...)` |
| `--synthetic_news_rows` | Fallback headline rows | `fin_ner/data.py:generate_news_sample` |
| `--openfigi_map_path` | OpenFIGI mapping csv path | `fin_ner/symbology.py:load_openfigi_mapping` |

`metrics.json` also records `run_profile`:
| Key | Meaning | Source |
|---|---|---|
| `dataset_source` | `synthetic`, `finer_ord`, or `synthetic_fallback` | `run_pipeline.py` |
| `news_source` | `gdelt` or `synthetic_fallback` | `run_pipeline.py` |
| `news_rows` | rows in normalized `news_sample.csv` | `run_pipeline.py` |
| `openfigi_mappings` | number of mapping rows loaded | `run_pipeline.py` |

### `fin_ner/config.py`

Centralizes all paths so the rest of the code doesn’t hard-code filenames.

| Symbol | What it does | Notes |
|---|---|---|
| `*_PATH` constants | Absolute/relative paths for raw/processed/output/model artifacts | Used across pipeline modules |
| `ensure_directories()` | Creates `data/raw`, `data/processed`, `data/output`, `models` if missing | called at start of `run_pipeline.py` |

### `fin_ner/finer_ord.py` (FiNER-ORD ingestion)

Reads CoNLL-style `token label` files and converts them into `TaggedExample` objects.

| Symbol | What it does | Inputs | Outputs |
|---|---|---|---|
| `_parse_line(line)` | Parses one non-empty line into `(token, label)` | raw text line | `(token, label)` or `None` |
| `_labels_to_entities(text, offsets, labels)` | Converts BIO labels into gold entity spans | reconstructed `text` + `offsets` + BIO | list of `(start,end,type)` |
| `_build_example(tokens, labels)` | Builds `TaggedExample` with offsets based on joining tokens with spaces | token list + label list | `TaggedExample` |
| `read_finer_ord_file(path)` | Reads a split file into a list of examples | `train.txt/dev.txt/test.txt` | list[`TaggedExample`] |
| `finer_ord_available(paths)` | Checks split files exist | list[Path] | bool |

Important: FiNER-ORD char offsets are relative to the *reconstructed* sentence (tokens joined by spaces), not the original raw document source.

### `fin_ner/ingest.py` (GDELT ingestion)

Normalizes “raw GDELT CSV” into our canonical news schema: `date,headline`.

| Symbol | What it does | Inputs | Outputs |
|---|---|---|---|
| `_first_existing(df, candidates)` | Finds the first existing column name in `df` | df, candidate list | column name or `None` |
| `_normalize_date_value(value)` | Parses GDELT date formats into `YYYY-MM-DD` | `DATE/SQLDATE` style values | normalized date or `None` |
| `normalize_gdelt_titles(source_path, out_path, max_rows)` | Creates `data/raw/news_sample.csv` | raw GDELT csv | normalized csv + returned DataFrame |

Expected minimal columns in the GDELT input (any one from each set):
| Field | Accepted columns |
|---|---|
| title | `PAGE TITLE`, `PAGE_TITLE`, `title`, `headline` |
| date | `DATE`, `SQLDATE`, `date` |

### `fin_ner/symbology.py` (OpenFIGI mapping)

Loads a mapping table and resolves company mentions to tickers/FIGIs.

| Symbol | What it does | Inputs | Outputs |
|---|---|---|---|
| `_normalize_name(text)` | Lowercases and strips punctuation for robust lookup keys | company string | normalized company key |
| `load_openfigi_mapping(path)` | Loads mapping rows into a dict keyed by normalized company | csv path | dict `{normalized_company: {ticker, figi?}}` |
| `resolve_from_company(company_names, mapping)` | Returns first match in `mapping` for any company name | list of company strings | `(ticker, figi)` or `(None, None)` |

### `fin_ner/data.py` (shared data utils + synthetic generator)

Defines the core labeled-example type and shared BIO/tokenization utilities. Also provides synthetic data generation for demo fallback.

| Symbol | What it does | Notes |
|---|---|---|
| `TOKEN_PATTERN` | Regex tokenizer used in synthetic mode and inference | keeps offsets consistent |
| `TaggedExample` | Dataclass holding one labeled sentence | fields documented in “Processed JSONL schema” |
| `TaggedExample.to_serializable()` | Converts example to JSON-safe dict | used by `write_jsonl` |
| `TaggedExample.from_dict(payload)` | Reads dict back into `TaggedExample` | used by `read_jsonl` |
| `tokenize_with_offsets(text)` | Tokenizes text and returns offsets | offsets are char spans into `text` |
| `locate_entities_in_order(text, ordered_entities)` | Finds char spans for given entity texts in-order | used only by synthetic generator |
| `char_spans_to_bio(offsets, entities)` | Converts gold char spans -> token-level BIO labels | token must be fully contained in span |
| `bio_to_entities(text, offsets, labels)` | Converts token BIO -> entity dicts with `start/end/text/label` | used for inference & metrics |
| `build_synthetic_corpus(n_examples, seed)` | Generates labeled financial headlines with entities | demo fallback |
| `split_dataset(examples, seed)` | Random shuffle + 70/15/15 split | returns train/dev/test |
| `write_jsonl(examples, path)` | Writes `TaggedExample` list to JSONL | creates `data/processed/*.jsonl` |
| `read_jsonl(path)` | Reads JSONL into `TaggedExample` list | helper |
| `generate_news_sample(path, seed, n_rows)` | Writes demo `data/raw/news_sample.csv` | demo fallback |

### `fin_ner/features.py` (feature engineering)

Token-level feature extraction for sparse linear models.

| Symbol | What it does | Output |
|---|---|---|
| `word_shape(token)` | Converts token into abstract shape string (`X`, `x`, `d`, punctuation) | `str` |
| `token_features(tokens, idx)` | Builds a dict of features for token `idx` incl. context | `dict[str, object]` |

### `fin_ner/model.py` (NER model + decoding)

Trains a token classifier and enforces BIO validity using Viterbi decoding.

| Symbol | What it does | Notes |
|---|---|---|
| `repair_bio_sequence(labels)` | Greedy repair for invalid BIO transitions | fallback if no `predict_proba` |
| `_bio_tag(label)` | Parses `O/B-X/I-X` into `(prefix,type)` | internal |
| `_is_allowed_transition(prev, next)` | Checks BIO transition validity | disallows `I-X` after wrong prefix/type |
| `_build_transition_matrix(classes)` | Builds Viterbi constraints + start penalties | disallows sequences starting with `I-*` |
| `decode_bio_viterbi(probs, classes, transition, start_penalty)` | Viterbi decoding on log-probs with constraints | returns best label sequence |
| `FinancialNERModel.fit(examples)` | Vectorizes token features + fits `LogisticRegression` | stores `DictVectorizer` + classifier |
| `FinancialNERModel.predict_labels(tokens)` | Predicts BIO labels using `predict_proba` + Viterbi | always returns valid BIO |
| `FinancialNERModel.predict_text(text)` | Tokenize -> label -> entity spans | returns dict incl. `entities` |
| `FinancialNERModel.save(path)` | Writes `joblib` artifact | saved to `models/financial_ner.joblib` |
| `FinancialNERModel.load(path)` | Loads saved model artifact | reconstructs model |

### `fin_ner/metrics.py` (evaluation)

| Symbol | What it does | Output |
|---|---|---|
| `safe_div(a, b)` | Safe division helper | float |
| `token_level_metrics(model, examples)` | Token-level classification report | sklearn `classification_report` dict |
| `entity_level_metrics(model, examples)` | Strict span-level metrics (start/end/label exact match) | dict with `micro` + `by_label` |

### `fin_ner/training.py` (train + evaluate wrapper)

| Symbol | What it does |
|---|---|
| `train_and_evaluate(train, dev, test, model_path, seed)` | Fit model, save, compute token/entity metrics on dev & test |

### `fin_ner/quality.py` (QA gates)

Produces `data/output/data_quality_report.json`.

| Symbol | What it does | Notes |
|---|---|---|
| `Issue` | Dataclass for an issue entry (`severity/code/message/count/sample`) | serializable via `to_dict()` |
| `_try_parse_dates(series)` | Counts invalid date parses and samples bad values | used by csv checks |
| `check_news_csv(path)` | Validates normalized news schema (`date,headline`) | errors if missing/invalid |
| `check_returns_csv(path)` | Validates returns file schema | missing returns is `warn` (demo can regenerate) |
| `check_tagged_jsonl(path)` | Validates JSONL alignment and BIO validity | checks offsets and BIO transitions |
| `run_quality_checks(news_path, returns_path, processed_paths, out_path)` | Runs all checks and writes report | `ok` requires news+processed ok |

Common issue codes produced:
| Code | Meaning |
|---|---|
| `news.missing_columns` | missing `date/headline` |
| `news.invalid_dates` | unparseable dates |
| `returns.missing_columns` | missing `date/ticker/next_day_return` |
| `processed.token_offset_mismatch` | token/offset/label alignment broken |
| `processed.invalid_bio` | invalid BIO transitions detected |

### `fin_ner/signal.py` (extraction -> event features)

Runs inference, resolves tickers, and aggregates features.

| Symbol | What it does | Output |
|---|---|---|
| `event_score(events)` | Converts extracted EVENT strings into clipped score `[-2,2]` | int |
| `event_polarity(event_text)` | Maps one EVENT string to `{+1,0,-1}` | int |
| `extract_ticker(entities, headline, openfigi_map)` | Resolves `(ticker, figi, resolution_source)` | tuple |
| `build_signals(model, news_path, extractions_path, signals_path, openfigi_map)` | Writes `entity_extractions.csv` + daily features | `(extraction_df, signal_df)` |

Ticker resolution categories:
| `resolution_source` | Meaning | Source |
|---|---|---|
| `ner_ticker` | model predicted a `TICKER` entity | NER entities |
| `headline_regex` | ticker found via `(AAPL)` style regex | headline text |
| `openfigi_company` | company mention resolved using OpenFIGI mapping | `openfigi_mapping.csv` |
| `unresolved` | no resolution found | - |

### `fin_ner/kg.py` (ticker-entity relationship graph)

Builds `data/output/kg_nodes.csv`, `data/output/kg_edges.csv`, `data/output/kg_stats.json`.

| Symbol | What it does |
|---|---|
| `_normalize(text)` | Normalizes whitespace |
| `_node_id(node_type, node_text)` | Builds stable node id `TYPE:text` |
| `build_knowledge_graph(extractions_path, nodes_path, edges_path, stats_path)` | Parses `entities_json` and creates nodes/edges + stats |

Graph relation types:
| Relation | Meaning |
|---|---|
| `MENTIONS_COMPANY` | ticker -> company mention |
| `HAS_EVENT` | ticker -> event mention |
| `HAS_METRIC` | ticker -> metric phrase |
| `HAS_VALUE` | ticker -> value phrase |
| `HAS_PERIOD` | ticker -> period phrase |

### `fin_ner/error_analysis.py` (FP/FN exports)

| Symbol | What it does |
|---|---|
| `write_entity_error_analysis(model, examples, out_path, split_name, max_rows)` | Exports strict entity-level FP/FN rows to CSV |

### `fin_ner/backtest.py` (demo backtest harness)

This is a minimal harness to demonstrate the “NER -> features -> returns join -> evaluation” loop.

| Symbol | What it does |
|---|---|
| `load_or_create_returns(signal_df, returns_path, seed)` | Reads returns CSV or generates synthetic `next_day_return` from signal + noise |
| `safe_sharpe(returns)` | Annualized Sharpe helper (`sqrt(252)*mean/std`) |
| `run_backtest(signal_df, returns_path, daily_out_path, summary_out_path, seed)` | Joins features with returns, computes daily pnl + summary |

Backtest position rule:
| Field | Definition |
|---|---|
| `position` | `sign(signal_score)` |
| `strategy_return` | `position * next_day_return` |

---

## Data Schemas (Columns/Fields + Provenance)

### Raw Inputs (`data/raw/`)

#### `data/raw/gdelt_gkg_page_titles.csv` (optional)

Raw input from GDELT 2.0 GKG. This repo only requires a title column and date column (names can vary).

| Required concept | Accepted columns | Used by |
|---|---|---|
| title | `PAGE TITLE`, `PAGE_TITLE`, `title`, `headline` | `fin_ner/ingest.py:normalize_gdelt_titles` |
| date | `DATE`, `SQLDATE`, `date` | `fin_ner/ingest.py:_normalize_date_value` |

Output of normalization is written to `data/raw/news_sample.csv`.

#### `data/raw/finer_ord/train.txt` / `dev.txt` / `test.txt` (optional)

CoNLL-style labeled dataset:

- Each non-empty line: `TOKEN LABEL` (space or tab separated)
- Empty line: sentence boundary
- Labels: BIO format (`O`, `B-<TYPE>`, `I-<TYPE>`)

Loaded by `fin_ner/finer_ord.py:read_finer_ord_file`.

#### `data/raw/openfigi_mapping.csv` (optional)

Used for company mention resolution when no explicit ticker is present.

| Column | Meaning | Used by |
|---|---|---|
| `company_name` (or `company`/`name`/`issuer`) | company string | `load_openfigi_mapping` |
| `ticker` (or `symbol`) | public equity ticker | `resolve_from_company` |
| `figi` (optional) | FIGI id | stored as `figi` in extractions |

#### `data/raw/news_sample.csv` (canonical normalized news feed)

This file is always used as the “inference input” and is created by:

- `fin_ner/ingest.py:normalize_gdelt_titles` if GDELT exists
- else `fin_ner/data.py:generate_news_sample` (demo fallback)

| Column | Type | Meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` string | publication date |
| `headline` | string | news title text |

#### `data/raw/returns_sample.csv` (demo only)

If missing, it is auto-generated by `fin_ner/backtest.py:load_or_create_returns`.

| Column | Type | Meaning | Source |
|---|---|---|---|
| `date` | `YYYY-MM-DD` string | join key | copied from `daily_ticker_event_features.csv` |
| `ticker` | string | join key | copied from `daily_ticker_event_features.csv` |
| `next_day_return` | float | next-day return | either provided externally or generated from signal + noise |

### Processed Labeled Dataset (`data/processed/*.jsonl`)

Always written by `fin_ner/data.py:write_jsonl` (regardless of source).

Each line is a JSON object:

| Key | Type | Meaning | Source |
|---|---|---|---|
| `text` | string | the sentence text | synthetic generator or FiNER-ORD reconstructed sentence |
| `tokens` | list[string] | token sequence | tokenizer or FiNER-ORD tokens |
| `offsets` | list[[int,int]] | char spans into `text` for each token | generated by tokenizer / builder |
| `labels` | list[string] | BIO label per token | gold labels from generator / FiNER-ORD |
| `entities` | list[[int,int,string]] | gold entities as char spans `(start,end,type)` | derived from gold labels |

### Outputs (`data/output/`)

#### `data/output/metrics.json`

Top-level keys:

| Key | Meaning | Produced by |
|---|---|---|
| `dataset_size` | train/dev/test sizes | `fin_ner/training.py:train_and_evaluate` |
| `token_dev`, `token_test` | sklearn token-level classification report dict | `fin_ner/metrics.py:token_level_metrics` |
| `entity_dev`, `entity_test` | strict entity-level metrics | `fin_ner/metrics.py:entity_level_metrics` |
| `run_profile` | run settings + row counts | `run_pipeline.py` |

`entity_*` schema:
| Field | Meaning |
|---|---|
| `micro.precision/recall/f1` | micro-averaged strict span metrics |
| `by_label.<TYPE>` | per-entity-type strict metrics |

#### `data/output/data_quality_report.json`

Top-level keys:
| Key | Meaning |
|---|---|
| `news` | results of `check_news_csv` |
| `returns` | results of `check_returns_csv` |
| `processed` | dict of `{train.jsonl/dev.jsonl/test.jsonl: check_tagged_jsonl(...)}` |
| `ok` | overall pass flag (news + processed) |

Issue entry schema:
| Field | Meaning |
|---|---|
| `severity` | `error` / `warn` / `info` |
| `code` | stable machine-readable string |
| `message` | human-readable message |
| `count` | how many rows/values triggered it |
| `sample` | optional examples |

#### `data/output/entity_extractions.csv`

One row per news headline after inference.

| Column | Type | Meaning | Source |
|---|---|---|---|
| `date` | string | headline date | from `data/raw/news_sample.csv` |
| `headline` | string | headline text | from `data/raw/news_sample.csv` |
| `ticker` | string/NA | resolved ticker | `extract_ticker` (NER/regex/OpenFIGI) |
| `figi` | string/NA | resolved FIGI | OpenFIGI mapping if available |
| `resolution_source` | string | how ticker was resolved | `extract_ticker` |
| `event_text` | string | `EVENT` entity texts concatenated by ` | ` | extracted entities |
| `event_score` | int | clipped sentiment score in `[-2,2]` | `event_score` |
| `event_count` | int | number of EVENT entities | `len(events)` |
| `event_pos_count` | int | count of positive EVENTs | `event_polarity` |
| `event_neg_count` | int | count of negative EVENTs | `event_polarity` |
| `event_neu_count` | int | count of neutral/unknown EVENTs | `event_polarity` |
| `entities_json` | string (json) | list of all extracted entities with char offsets | `FinancialNERModel.predict_text` |

`entities_json` list entry schema:
| Field | Meaning |
|---|---|
| `start/end` | char offsets into `headline` |
| `label` | entity type |
| `text` | span text |

#### `data/output/daily_ticker_event_features.csv`

Aggregated `date x ticker` features (daily).

| Column | Type | Meaning | Source |
|---|---|---|---|
| `date` | string | day | group key |
| `ticker` | string | equity identifier | group key |
| `signal_score` | float | mean of `event_score` for the day/ticker | groupby mean |
| `signal_sum` | int | sum of `event_score` | groupby sum |
| `headline_count` | int | number of headlines mapped to ticker on that date | groupby count |
| `event_count` | int | sum of `event_count` | groupby sum |
| `event_pos_count` | int | sum of positive events | groupby sum |
| `event_neg_count` | int | sum of negative events | groupby sum |
| `event_neu_count` | int | sum of neutral events | groupby sum |

#### `data/output/daily_signals.csv`

Currently identical to `daily_ticker_event_features.csv` (kept as a stable downstream interface for backtests).

#### `data/output/kg_nodes.csv`

| Column | Meaning | Source |
|---|---|---|
| `node_id` | stable id `TYPE:text` | `fin_ner/kg.py:_node_id` |
| `node_type` | `TICKER/COMPANY/EVENT/METRIC/VALUE/PERIOD` | from NER labels |
| `node_text` | normalized node string | from extracted entity text |

#### `data/output/kg_edges.csv`

| Column | Meaning | Source |
|---|---|---|
| `src_id` | usually `TICKER:<ticker>` | ticker node |
| `relation` | relation type | `fin_ner/kg.py` relation map |
| `dst_id` | entity node id | entity node |
| `date` | context | from extraction row |
| `ticker` | context | from extraction row |
| `headline` | context | from extraction row |

#### `data/output/kg_stats.json`

| Key | Meaning |
|---|---|
| `rows_in_extractions` | number of headlines processed |
| `nodes` / `edges` | counts |
| `nodes_by_type` | breakdown by `node_type` |
| `edges_by_relation` | breakdown by `relation` |

#### `data/output/entity_error_analysis.csv`

Entity-level strict FP/FN export (usually from the test split).

| Column | Meaning |
|---|---|
| `split` | `dev` / `test` etc |
| `error_type` | `FP` or `FN` |
| `label` | entity type |
| `start/end` | char offsets into `text` |
| `span_text` | span substring |
| `text` | full sentence |

#### `data/output/backtest_daily_returns.csv`

Daily aggregated performance.

| Column | Meaning | Source |
|---|---|---|
| `strategy_return` | mean of `position * next_day_return` across tickers that day | `fin_ner/backtest.py:run_backtest` |
| `benchmark_return` | mean of `next_day_return` across tickers | `run_backtest` |
| `n_names` | number of tickers traded that day | groupby count |
| `strategy_cum_return` | cumulative compounded return | cumprod |
| `benchmark_cum_return` | cumulative compounded return | cumprod |

#### `data/output/backtest_summary.json`

| Key | Meaning |
|---|---|
| `n_trades` | count of non-zero positions |
| `total_return` | final `strategy_cum_return` |
| `benchmark_return` | final `benchmark_cum_return` |
| `annualized_sharpe` | annualized Sharpe of daily strategy returns |
| `win_rate` | fraction of days with positive strategy return |

### Model Artifact (`models/financial_ner.joblib`)

Serialized model payload:
| Key | Meaning |
|---|---|
| `vectorizer` | `sklearn.feature_extraction.DictVectorizer` fitted on token features |
| `classifier` | `sklearn.linear_model.LogisticRegression` fitted on BIO labels |
| `is_fitted` | guard flag used by inference |
