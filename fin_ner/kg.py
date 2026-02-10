import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def _normalize(text: str) -> str:
    return " ".join(str(text).strip().split())


def _node_id(node_type: str, node_text: str) -> str:
    return f"{node_type}:{node_text}"


def build_knowledge_graph(
    extractions_path: Path,
    nodes_path: Path,
    edges_path: Path,
    stats_path: Path,
) -> dict[str, Any]:
    df = pd.read_csv(extractions_path)
    node_rows: dict[str, dict[str, str]] = {}
    edge_rows: list[dict[str, Any]] = []

    relation_map = {
        "COMPANY": "MENTIONS_COMPANY",
        "EVENT": "HAS_EVENT",
        "METRIC": "HAS_METRIC",
        "VALUE": "HAS_VALUE",
        "PERIOD": "HAS_PERIOD",
    }

    for _, row in df.iterrows():
        date = str(row.get("date", ""))
        headline = str(row.get("headline", ""))
        ticker = row.get("ticker")
        if pd.isna(ticker):
            continue
        ticker_text = _normalize(str(ticker)).upper()
        src_id = _node_id("TICKER", ticker_text)
        node_rows[src_id] = {"node_id": src_id, "node_type": "TICKER", "node_text": ticker_text}

        entities_json = row.get("entities_json", "[]")
        try:
            entities = json.loads(entities_json) if isinstance(entities_json, str) else []
        except json.JSONDecodeError:
            entities = []

        for ent in entities:
            label = ent.get("label")
            ent_text = _normalize(ent.get("text", ""))
            if not label or not ent_text:
                continue
            if label == "TICKER":
                continue
            if label not in relation_map:
                continue

            dst_id = _node_id(label, ent_text)
            node_rows[dst_id] = {"node_id": dst_id, "node_type": label, "node_text": ent_text}
            edge_rows.append(
                {
                    "src_id": src_id,
                    "relation": relation_map[label],
                    "dst_id": dst_id,
                    "date": date,
                    "ticker": ticker_text,
                    "headline": headline,
                }
            )

    nodes_df = pd.DataFrame(list(node_rows.values())).sort_values(["node_type", "node_text"])
    edges_df = pd.DataFrame(edge_rows)
    if not edges_df.empty:
        edges_df = edges_df.sort_values(["date", "ticker", "relation"])

    nodes_df.to_csv(nodes_path, index=False)
    edges_df.to_csv(edges_path, index=False)

    node_type_counts = Counter(nodes_df["node_type"].astype(str).tolist())
    edge_rel_counts = Counter(edges_df["relation"].astype(str).tolist()) if not edges_df.empty else Counter()
    stats = {
        "rows_in_extractions": int(len(df)),
        "nodes": int(len(nodes_df)),
        "edges": int(len(edges_df)),
        "nodes_by_type": dict(sorted(node_type_counts.items())),
        "edges_by_relation": dict(sorted(edge_rel_counts.items())),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats

