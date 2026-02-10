import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_or_create_returns(
    signal_df: pd.DataFrame, returns_path: Path, seed: int
) -> pd.DataFrame:
    if returns_path.exists():
        returns_df = pd.read_csv(returns_path)
        return returns_df

    rng = np.random.default_rng(seed)
    synth = signal_df[["date", "ticker", "signal_score"]].copy()
    noise = rng.normal(loc=0.0, scale=0.01, size=len(synth))
    synth["next_day_return"] = 0.003 * synth["signal_score"] + noise
    returns_df = synth[["date", "ticker", "next_day_return"]]
    returns_df.to_csv(returns_path, index=False)
    return returns_df


def safe_sharpe(returns: pd.Series) -> float:
    std = returns.std(ddof=0)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(np.sqrt(252.0) * returns.mean() / std)


def run_backtest(
    signal_df: pd.DataFrame,
    returns_path: Path,
    daily_out_path: Path,
    summary_out_path: Path,
    seed: int,
) -> dict[str, Any]:
    if signal_df.empty:
        summary = {
            "n_trades": 0,
            "total_return": 0.0,
            "benchmark_return": 0.0,
            "annualized_sharpe": 0.0,
            "win_rate": 0.0,
        }
        daily_out_path.write_text("", encoding="utf-8")
        summary_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    returns_df = load_or_create_returns(signal_df, returns_path, seed=seed)
    merged = signal_df.merge(returns_df, on=["date", "ticker"], how="inner")

    if merged.empty:
        summary = {
            "n_trades": 0,
            "total_return": 0.0,
            "benchmark_return": 0.0,
            "annualized_sharpe": 0.0,
            "win_rate": 0.0,
        }
        daily_out_path.write_text("", encoding="utf-8")
        summary_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    merged["position"] = np.sign(merged["signal_score"])
    merged["strategy_return"] = merged["position"] * merged["next_day_return"]

    daily = (
        merged.groupby("date", as_index=False)
        .agg(
            strategy_return=("strategy_return", "mean"),
            benchmark_return=("next_day_return", "mean"),
            n_names=("ticker", "count"),
        )
        .sort_values("date")
    )

    daily["strategy_cum_return"] = (1.0 + daily["strategy_return"]).cumprod() - 1.0
    daily["benchmark_cum_return"] = (1.0 + daily["benchmark_return"]).cumprod() - 1.0
    daily.to_csv(daily_out_path, index=False)

    summary = {
        "n_trades": int((merged["position"] != 0).sum()),
        "total_return": round(float(daily["strategy_cum_return"].iloc[-1]), 6),
        "benchmark_return": round(float(daily["benchmark_cum_return"].iloc[-1]), 6),
        "annualized_sharpe": round(safe_sharpe(daily["strategy_return"]), 4),
        "win_rate": round(float((daily["strategy_return"] > 0).mean()), 4),
    }

    summary_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

