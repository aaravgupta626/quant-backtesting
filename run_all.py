"""Reproduce every number quoted in the README.

Runs the gold backtest (defaults + a 20-trial Optuna search) and all four
NIFTY variants, and writes trade-level outputs to ``results/``.

Usage:
    python run_all.py [--trials 20] [--results results]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

import sys

sys.path.insert(0, str(ROOT))

from src import gold_mean_reversion as gold  # noqa: E402
from src import nifty_ifvg as nifty  # noqa: E402


def run_gold(trials: int, results_dir: Path) -> dict:
    print("=" * 68)
    print("GOLD -- XAUUSD mean reversion (daily GC=F, 2020-01-02 to 2024-12-30)")
    print("=" * 68)
    t0 = time.time()
    result = gold.run_default()
    gold.save_result(result, results_dir, "gold_default")
    out = {"default": result.metrics}

    # Same defaults, but with realistic trading costs: $0.30 spread,
    # $0.10 slippage, no commission.
    cost_settings = gold.BacktestSettings(spread_price=0.30, slippage_price=0.10)
    cost_result = gold.run_backtest(
        gold.load_ohlc_csv(gold.default_csv_path()),
        gold.StrategyParameters(),
        cost_settings,
    )
    print("\nSame run WITH costs (spread $0.30 + slippage $0.10):")
    gold.print_metrics(cost_result.metrics)
    gold.save_result(cost_result, results_dir, "gold_with_costs")
    out["with_costs"] = cost_result.metrics

    if trials > 0:
        print(f"\nOptuna search: {trials} trials, 70/30 train/test split ...")
        df = gold.load_ohlc_csv(gold.default_csv_path())
        train_df, test_df = gold.split_train_test(df, 0.70)
        settings = gold.BacktestSettings()
        best, study = gold.tune_parameters(
            train_df, settings, trials=trials, seed=42,
            min_trades=30, max_drawdown_limit_pct=35.0,
        )
        print("\nBEST PARAMETERS")
        print(json.dumps(best, indent=2))
        print(f"Best optimization score: {study.best_value:,.4f}")
        for label, split in [("train", train_df), ("test (out-of-sample)", test_df),
                             ("full", df)]:
            r = gold.run_backtest(split, gold.StrategyParameters(**best), settings)
            print(f"\n{label.upper()} PERFORMANCE (best params)")
            gold.print_metrics(r.metrics)
            gold.save_result(r, results_dir, f"gold_tuned_{label.split()[0]}")
            out[f"tuned_{label.split()[0]}"] = r.metrics
        out["best_params"] = best
        out["best_score"] = float(study.best_value)
        study.trials_dataframe().to_csv(
            results_dir / "gold_optimization_trials.csv", index=False)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def run_nifty(results_dir: Path) -> dict:
    print("=" * 68)
    print("NIFTY 50 -- 3-red + FVG (5-min ^NSEI, 2026-09-07 to 2026-12-04)")
    print("=" * 68)
    t0 = time.time()
    df = nifty.add_rsi(nifty.load_bars())
    costs = nifty.TradeCosts()
    summaries = nifty.run_default(costs=costs)
    # Save trade-level files for inspection.
    nifty.backtest_three_red(
        df, nifty.three_red_signals(df, False), costs
    ).to_csv(results_dir / "nifty_three_red_trades.csv", index=False)
    nifty.backtest_three_red(
        df, nifty.three_red_signals(df, True), costs
    ).to_csv(results_dir / "nifty_three_red_enhanced_trades.csv", index=False)
    nifty.backtest_fvg(
        df, nifty.fvg_signals(df, False), costs
    ).to_csv(results_dir / "nifty_fvg_biased_trades.csv", index=False)
    nifty.backtest_fvg(
        df, nifty.fvg_signals(df, True), costs, corrected=True
    ).to_csv(results_dir / "nifty_fvg_corrected_trades.csv", index=False)
    summaries["seconds"] = round(time.time() - t0, 1)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20,
                        help="Optuna trials for gold (0 to skip tuning)")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    results_dir = ROOT / args.results
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "gold": run_gold(args.trials, results_dir),
        "nifty": run_nifty(results_dir),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nAll trade-level outputs + summary.json written to: {results_dir}")


if __name__ == "__main__":
    main()
