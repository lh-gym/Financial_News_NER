# Financial NER Minimum

一个可复现的金融文本 NER 最小项目：
把新闻标题从非结构化文本转换为可用于量化研究的结构化特征（实体抽取、日频信号、关系图谱、简单回测）。

## 1. 项目做什么

- 训练一个 token-level NER 模型（BIO 标签）
- 从新闻标题抽取实体：`COMPANY / TICKER / EVENT / METRIC / VALUE / PERIOD`
- 生成 `date x ticker` 级别事件特征
- 可选用 OpenFIGI 做公司名到 ticker 的映射
- 生成数据质量报告、误差分析、知识图谱和回测摘要

核心入口：`run_pipeline.py`

## 2. 快速开始

### 2.1 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2.2 一键跑通

```bash
python run_pipeline.py
```

运行后会在以下目录看到产物：
- `models/`
- `data/processed/`
- `data/output/`

## 3. 运行模式

### 模式 A：默认模式（推荐先跑）

```bash
python run_pipeline.py
```

行为说明：
- 训练数据默认使用 synthetic（`--dataset_source synthetic`）
- 如果 `data/raw/gdelt_gkg_page_titles.csv` 存在，则新闻来自 GDELT；否则自动回退为 synthetic 新闻
- 如果 `data/raw/openfigi_mapping.csv` 不存在，则跳过 OpenFIGI 映射（不报错）

### 模式 B：FiNER-ORD + GDELT

```bash
python run_pipeline.py \
  --dataset_source finer_ord \
  --finer_ord_dir data/raw/finer_ord \
  --gdelt_source data/raw/gdelt_gkg_page_titles.csv \
  --gdelt_max_rows 120000 \
  --openfigi_map_path data/raw/openfigi_mapping.csv
```

说明：
- 需要 `data/raw/finer_ord/{train,dev,test}.txt`
- 若 FiNER-ORD 文件缺失，会自动回退到 synthetic 训练集

## 4. 常用参数

`run_pipeline.py` 主要参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--dataset_source` | `synthetic` | `synthetic` 或 `finer_ord` |
| `--n_examples` | `900` | synthetic 训练样本数 |
| `--finer_ord_dir` | `data/raw/finer_ord` | FiNER-ORD 数据目录 |
| `--gdelt_source` | `data/raw/gdelt_gkg_page_titles.csv` | GDELT 原始 CSV |
| `--gdelt_max_rows` | `120000` | GDELT 归一化时最大行数 |
| `--synthetic_news_rows` | `140` | 无 GDELT 时 synthetic 新闻条数 |
| `--openfigi_map_path` | `data/raw/openfigi_mapping.csv` | OpenFIGI 映射表路径 |

## 5. 输入数据约定

### 5.1 新闻数据（归一化后）

文件：`data/raw/news_sample.csv`

必需列：
- `date`（可解析成日期）
- `headline`

### 5.2 GDELT 原始数据（可选）

`fin_ner/ingest.py` 会尝试识别列名：
- 标题列候选：`PAGE TITLE`, `PAGE_TITLE`, `title`, `headline`, `V2Themes`
- 日期列候选：`DATE`, `SQLDATE`, `date`, `publish_date`

### 5.3 收益率数据（可选）

文件：`data/raw/returns_sample.csv`

推荐列：
- `date`
- `ticker`
- `next_day_return`

如果该文件不存在，回测模块会按 `signal_score` 自动生成 synthetic returns。

### 5.4 OpenFIGI 映射（可选）

文件：`data/raw/openfigi_mapping.csv`

至少需要可识别的公司列 + ticker 列：
- 公司列候选：`company`, `company_name`, `name`, `entity`, `issuer`
- ticker 列候选：`ticker`, `symbol`
- FIGI 列候选（可选）：`figi`, `composite_figi`, `compositeFIGI`

## 6. 输出文件说明

### 6.1 模型与评估

- `models/financial_ner.joblib`：训练后的模型
- `data/output/metrics.json`：token-level + entity-level 指标
- `data/output/entity_error_analysis.csv`：测试集 FP/FN 样例

### 6.2 抽取与信号

- `data/output/entity_extractions.csv`：逐条新闻的实体抽取结果
- `data/output/daily_ticker_event_features.csv`：日频 ticker 事件特征（聚合）
- `data/output/daily_signals.csv`：与上面同一聚合结果的镜像输出

`ticker` 解析来源在 `entity_extractions.csv` 的 `resolution_source` 字段中：
- `ner_ticker`
- `headline_regex`
- `openfigi_company`
- `unresolved`

### 6.3 质量检查、图谱与回测

- `data/output/data_quality_report.json`：数据质量报告
- `data/output/kg_nodes.csv`：知识图谱节点
- `data/output/kg_edges.csv`：知识图谱边
- `data/output/kg_stats.json`：图谱统计
- `data/output/backtest_daily_returns.csv`：日收益序列
- `data/output/backtest_summary.json`：回测摘要

## 7. 目录结构

```text
.
├── run_pipeline.py
├── extract_page_titles.py
├── requirements.txt
├── fin_ner/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── training.py
│   ├── metrics.py
│   ├── ingest.py
│   ├── symbology.py
│   ├── signal.py
│   ├── quality.py
│   ├── error_analysis.py
│   ├── kg.py
│   └── backtest.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── output/
└── models/
```

## 8. 可选：抓取 GDELT Page Titles

脚本：`extract_page_titles.py`

示例：

```bash
python extract_page_titles.py \
  --tickers AAPL,MSFT,NVDA \
  --start 2024-01-01 \
  --end 2025-12-31 \
  --max-total-rows 50000 \
  --output data/raw/gdelt_gkg_page_titles.csv
```

然后再运行：

```bash
python run_pipeline.py --gdelt_source data/raw/gdelt_gkg_page_titles.csv
```

## 9. 当前仓库样例结果（以已有输出文件为准）

来自 `data/output/metrics.json` 与 `data/output/backtest_summary.json`：
- `entity_test.micro.f1 = 0.9951`
- `run_profile.dataset_source = synthetic`
- `run_profile.news_source = gdelt`
- `run_profile.news_rows = 26`
- `backtest_summary.n_trades = 0`

注意：结果会随输入数据、参数和时间窗口变化。

## 10. 已知局限

- 当前模型是轻量线性模型（特征工程 + LR），更适合作为 baseline
- 新闻仅使用标题，不含正文语境
- ticker 解析中会出现噪声（例如把非股票缩写识别成 ticker）
- 回测模块是最小可运行版本，不包含交易成本、风控和执行约束

