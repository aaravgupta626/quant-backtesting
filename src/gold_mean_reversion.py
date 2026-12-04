"""Gold (XAUUSD) mean-reversion backtester.

A long-only strategy ported from TradingView Pine: price touching the lower
band of a linear-regression channel arms the setup, and a reclaim of the
regression line (basis) triggers a long entry on the next bar's open, with a
fixed take-profit and stop-loss in dollars.

Run it in Colab / a notebook with no arguments at all::

    from src.gold_mean_reversion import run_default
    run_default()

or from the command line::

    python -m src.gold_mean_reversion --csv data/xauusd_gold_daily.csv
    python -m src.gold_mean_reversion --mode tune --trials 20

The bundled sample data is daily gold futures (GC=F via Yahoo Finance,
2020-01-02 to 2024-12-30). See ``data/download_data.py`` and the README.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

try:
    import optuna
except ImportError:
    optuna = None


IntrabarRule = Literal["stop_first", "target_first", "nearest_open"]


@dataclass(frozen=True)
class StrategyParameters:
    lr_len: int = 100
    dev_mult: float = 1.5
    take_profit: float = 8.0
    stop_loss: float = 40.0


@dataclass(frozen=True)
class BacktestSettings:
    initial_capital: float = 10_000.0

    # TradingView code uses 100% of equity. This Python implementation
    # interprets that as notional exposure = equity * equity_fraction.
    equity_fraction: float = 1.0

    # Contract multiplier:
    # XAUUSD is often 100 ounces per 1 standard lot, but broker contracts vary.
    contract_size: float = 100.0

    commission_per_lot_per_side: float = 0.0
    spread_price: float = 0.0
    slippage_price: float = 0.0

    # Pine market orders normally fill on the next available bar.
    entry_on_next_open: bool = True

    # The original Pine code calculates TP and SL from signal-bar close:
    # entryPrice = close
    # tpLevel = entryPrice + tpDollars
    # slLevel = entryPrice - slDollars
    #
    # True reproduces that behavior. False calculates exits from actual fill.
    exit_levels_from_signal_close: bool = True

    # What to assume when TP and SL are both inside one candle.
    intrabar_rule: IntrabarRule = "stop_first"

    force_close_at_end: bool = True


@dataclass
class Trade:
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    signal_close: float
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    quantity_units: float
    lots: float
    gross_pnl: float
    commission: float
    net_pnl: float
    return_pct: float
    exit_reason: str
    bars_held: int


@dataclass
class BacktestResult:
    metrics: dict[str, float]
    trades: pd.DataFrame
    equity_curve: pd.DataFrame


def load_ohlc_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate OHLC data."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    df.columns = [str(column).strip().lower() for column in df.columns]

    time_candidates = ["time", "datetime", "date", "timestamp"]
    time_column = next((column for column in time_candidates if column in df.columns), None)

    required = {"open", "high", "low", "close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    if time_column is None:
        df["time"] = pd.RangeIndex(len(df))
    else:
        df["time"] = pd.to_datetime(df[time_column], errors="coerce")
        if df["time"].isna().any():
            bad_rows = int(df["time"].isna().sum())
            raise ValueError(f"{bad_rows} rows have invalid timestamps.")

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = (
        df[["time", "open", "high", "low", "close"]]
        .dropna()
        .drop_duplicates(subset="time", keep="last")
        .sort_values("time")
        .reset_index(drop=True)
    )

    invalid = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    if invalid.any():
        raise ValueError(f"Found {int(invalid.sum())} invalid OHLC rows.")

    if len(df) < 10:
        raise ValueError("Not enough rows to backtest.")

    return df


def add_channel(
    df: pd.DataFrame,
    lr_len: int,
    dev_mult: float,
) -> pd.DataFrame:
    """
    Calculate a Pine-compatible rolling linear regression endpoint and
    population standard deviation.

    Equivalent Pine expressions:
        basis = ta.linreg(close, lrLen, 0)
        dev   = ta.stdev(close, lrLen) * devMult
    """
    if lr_len < 2:
        raise ValueError("lr_len must be at least 2.")
    if dev_mult < 0:
        raise ValueError("dev_mult cannot be negative.")

    result = df.copy()
    close = result["close"].to_numpy(dtype=float)
    n = close.size

    basis = np.full(n, np.nan)
    deviation = np.full(n, np.nan)

    x = np.arange(lr_len, dtype=float)
    sum_x = float(x.sum())
    sum_x2 = float(np.square(x).sum())
    denominator = lr_len * sum_x2 - sum_x * sum_x

    for end_index in range(lr_len - 1, n):
        start_index = end_index - lr_len + 1
        window = close[start_index : end_index + 1]

        sum_y = float(window.sum())
        sum_xy = float(np.dot(x, window))

        slope = (lr_len * sum_xy - sum_x * sum_y) / denominator
        intercept = (sum_y - slope * sum_x) / lr_len

        # ta.linreg(source, length, 0)
        basis[end_index] = intercept + slope * (lr_len - 1)

        # Pine ta.stdev defaults to biased/population stdev.
        deviation[end_index] = float(np.std(window, ddof=0)) * dev_mult

    result["basis"] = basis
    result["upper"] = basis + deviation
    result["lower"] = basis - deviation

    return result


def choose_intrabar_exit(
    bar_open: float,
    bar_high: float,
    bar_low: float,
    stop_price: float,
    target_price: float,
    rule: IntrabarRule,
) -> tuple[float, str] | None:
    """
    Resolve exits for a long position.

    Gap handling:
      - If the bar opens below the stop, exit at the open.
      - If the bar opens above the target, exit at the open.

    If both stop and target are touched in the same candle, OHLC data cannot
    reveal which happened first. The selected rule determines the assumption.
    """
    if bar_open <= stop_price:
        return bar_open, "stop_gap"

    if bar_open >= target_price:
        return bar_open, "target_gap"

    stop_touched = bar_low <= stop_price
    target_touched = bar_high >= target_price

    if not stop_touched and not target_touched:
        return None

    if stop_touched and not target_touched:
        return stop_price, "stop"

    if target_touched and not stop_touched:
        return target_price, "target"

    if rule == "stop_first":
        return stop_price, "both_stop_first"

    if rule == "target_first":
        return target_price, "both_target_first"

    if rule == "nearest_open":
        stop_distance = abs(bar_open - stop_price)
        target_distance = abs(target_price - bar_open)

        if stop_distance <= target_distance:
            return stop_price, "both_nearest_stop"

        return target_price, "both_nearest_target"

    raise ValueError(f"Unsupported intrabar rule: {rule}")


def calculate_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float,
) -> dict[str, float]:
    equity = equity_df["equity"].astype(float)

    final_equity = float(equity.iloc[-1])
    net_profit = final_equity - initial_capital
    total_return = final_equity / initial_capital - 1.0

    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    max_drawdown = float(drawdown.min())

    number_of_trades = len(trades_df)

    if number_of_trades == 0:
        return {
            "initial_capital": initial_capital,
            "final_equity": final_equity,
            "net_profit": net_profit,
            "total_return_pct": total_return * 100.0,
            "max_drawdown_pct": max_drawdown * 100.0,
            "trades": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "average_trade": 0.0,
            "median_trade": 0.0,
            "average_bars_held": 0.0,
            "expectancy_pct": 0.0,
            "sharpe_per_trade": 0.0,
            "calmar_like": 0.0,
        }

    pnl = trades_df["net_pnl"].astype(float)
    trade_returns = trades_df["return_pct"].astype(float)

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    gross_profit = float(wins.sum())
    gross_loss = abs(float(losses.sum()))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0

    return_std = float(trade_returns.std(ddof=1)) if number_of_trades > 1 else 0.0
    sharpe_per_trade = (
        float(trade_returns.mean()) / return_std * math.sqrt(number_of_trades)
        if return_std > 0
        else 0.0
    )

    calmar_like = (
        total_return / abs(max_drawdown)
        if max_drawdown < 0
        else 0.0
    )

    return {
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "net_profit": net_profit,
        "total_return_pct": total_return * 100.0,
        "max_drawdown_pct": max_drawdown * 100.0,
        "trades": float(number_of_trades),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "profit_factor": profit_factor,
        "average_trade": float(pnl.mean()),
        "median_trade": float(pnl.median()),
        "average_bars_held": float(trades_df["bars_held"].mean()),
        "expectancy_pct": float(trade_returns.mean() * 100.0),
        "sharpe_per_trade": sharpe_per_trade,
        "calmar_like": calmar_like,
    }


def run_backtest(
    raw_df: pd.DataFrame,
    parameters: StrategyParameters,
    settings: BacktestSettings,
) -> BacktestResult:
    """
    Run the long-only strategy.

    Signal logic is evaluated in the same order as the Pine code:

        if low <= lower:
            lowerTouchLevel = lower
            waitingForBasisUp = true

        longTrigger =
            waitingForBasisUp
            and high >= basis
            and basis > lowerTouchLevel

    Therefore, the lower and basis can both be touched on the same signal bar.
    """
    df = add_channel(raw_df, parameters.lr_len, parameters.dev_mult)

    cash = float(settings.initial_capital)
    marked_equity = cash

    waiting_for_basis = False
    lower_touch_level = np.nan

    position: dict | None = None
    pending_entry: dict | None = None

    trades: list[Trade] = []
    equity_rows: list[dict] = []

    for index, row in df.iterrows():
        time = row["time"]
        bar_open = float(row["open"])
        bar_high = float(row["high"])
        bar_low = float(row["low"])
        bar_close = float(row["close"])

        # Fill a signal generated on the preceding candle.
        if pending_entry is not None and position is None:
            raw_fill = bar_open + settings.spread_price + settings.slippage_price

            # 100% of equity translates to notional exposure equal to equity.
            quantity_units = (
                cash * settings.equity_fraction / raw_fill
                if raw_fill > 0
                else 0.0
            )
            lots = quantity_units / settings.contract_size

            reference_price = (
                pending_entry["signal_close"]
                if settings.exit_levels_from_signal_close
                else raw_fill
            )

            stop_price = reference_price - parameters.stop_loss
            target_price = reference_price + parameters.take_profit

            entry_commission = (
                lots * settings.commission_per_lot_per_side
            )
            cash -= entry_commission

            position = {
                "signal_time": pending_entry["signal_time"],
                "signal_close": pending_entry["signal_close"],
                "entry_time": time,
                "entry_index": index,
                "entry_price": raw_fill,
                "quantity_units": quantity_units,
                "lots": lots,
                "stop_price": stop_price,
                "target_price": target_price,
                "entry_commission": entry_commission,
            }
            pending_entry = None

        # Manage the currently open long position.
        if position is not None:
            exit_result = choose_intrabar_exit(
                bar_open=bar_open,
                bar_high=bar_high,
                bar_low=bar_low,
                stop_price=position["stop_price"],
                target_price=position["target_price"],
                rule=settings.intrabar_rule,
            )

            if exit_result is not None:
                raw_exit, exit_reason = exit_result

                # Long positions sell at bid; spread is already included in
                # entry by adding it to the ask-side fill.
                exit_price = raw_exit - settings.slippage_price

                gross_pnl = (
                    exit_price - position["entry_price"]
                ) * position["quantity_units"]

                exit_commission = (
                    position["lots"] * settings.commission_per_lot_per_side
                )
                total_commission = (
                    position["entry_commission"] + exit_commission
                )
                net_pnl = gross_pnl - exit_commission
                cash += gross_pnl - exit_commission

                capital_before_trade = (
                    cash - net_pnl
                    if cash - net_pnl != 0
                    else settings.initial_capital
                )
                trade_return = net_pnl / capital_before_trade

                trades.append(
                    Trade(
                        signal_time=position["signal_time"],
                        entry_time=position["entry_time"],
                        exit_time=time,
                        signal_close=position["signal_close"],
                        entry_price=position["entry_price"],
                        exit_price=exit_price,
                        stop_price=position["stop_price"],
                        target_price=position["target_price"],
                        quantity_units=position["quantity_units"],
                        lots=position["lots"],
                        gross_pnl=gross_pnl,
                        commission=total_commission,
                        net_pnl=net_pnl,
                        return_pct=trade_return,
                        exit_reason=exit_reason,
                        bars_held=index - position["entry_index"] + 1,
                    )
                )
                position = None

        # Signal generation is performed at bar close.
        basis = float(row["basis"]) if pd.notna(row["basis"]) else np.nan
        lower = float(row["lower"]) if pd.notna(row["lower"]) else np.nan

        if np.isfinite(basis) and np.isfinite(lower):
            if bar_low <= lower:
                lower_touch_level = lower
                waiting_for_basis = True

            long_trigger = (
                waiting_for_basis
                and bar_high >= basis
                and basis > lower_touch_level
            )

            if long_trigger:
                # Pine resets the state even when an existing position prevents
                # another entry due to default pyramiding=0.
                waiting_for_basis = False

                if position is None and pending_entry is None:
                    signal = {
                        "signal_time": time,
                        "signal_close": bar_close,
                    }

                    if settings.entry_on_next_open:
                        pending_entry = signal
                    else:
                        # Optional same-close fill for experimentation.
                        raw_fill = (
                            bar_close
                            + settings.spread_price
                            + settings.slippage_price
                        )
                        quantity_units = (
                            cash * settings.equity_fraction / raw_fill
                            if raw_fill > 0
                            else 0.0
                        )
                        lots = quantity_units / settings.contract_size

                        reference_price = (
                            bar_close
                            if settings.exit_levels_from_signal_close
                            else raw_fill
                        )

                        entry_commission = (
                            lots * settings.commission_per_lot_per_side
                        )
                        cash -= entry_commission

                        position = {
                            "signal_time": time,
                            "signal_close": bar_close,
                            "entry_time": time,
                            "entry_index": index,
                            "entry_price": raw_fill,
                            "quantity_units": quantity_units,
                            "lots": lots,
                            "stop_price": reference_price - parameters.stop_loss,
                            "target_price": reference_price + parameters.take_profit,
                            "entry_commission": entry_commission,
                        }

        if position is None:
            marked_equity = cash
        else:
            unrealized = (
                bar_close - position["entry_price"]
            ) * position["quantity_units"]
            marked_equity = cash + unrealized

        equity_rows.append(
            {
                "time": time,
                "equity": marked_equity,
                "cash": cash,
                "close": bar_close,
                "in_position": int(position is not None),
            }
        )

    # Optional final liquidation.
    if position is not None and settings.force_close_at_end:
        final_row = df.iloc[-1]
        final_time = final_row["time"]
        final_price = (
            float(final_row["close"]) - settings.slippage_price
        )

        gross_pnl = (
            final_price - position["entry_price"]
        ) * position["quantity_units"]

        exit_commission = (
            position["lots"] * settings.commission_per_lot_per_side
        )
        total_commission = (
            position["entry_commission"] + exit_commission
        )
        net_pnl = gross_pnl - exit_commission
        cash += gross_pnl - exit_commission

        capital_before_trade = (
            cash - net_pnl
            if cash - net_pnl != 0
            else settings.initial_capital
        )

        trades.append(
            Trade(
                signal_time=position["signal_time"],
                entry_time=position["entry_time"],
                exit_time=final_time,
                signal_close=position["signal_close"],
                entry_price=position["entry_price"],
                exit_price=final_price,
                stop_price=position["stop_price"],
                target_price=position["target_price"],
                quantity_units=position["quantity_units"],
                lots=position["lots"],
                gross_pnl=gross_pnl,
                commission=total_commission,
                net_pnl=net_pnl,
                return_pct=net_pnl / capital_before_trade,
                exit_reason="end_of_data",
                bars_held=len(df) - position["entry_index"],
            )
        )

        equity_rows[-1]["equity"] = cash
        equity_rows[-1]["cash"] = cash
        equity_rows[-1]["in_position"] = 0

    trades_df = pd.DataFrame([asdict(trade) for trade in trades])
    equity_df = pd.DataFrame(equity_rows)

    metrics = calculate_metrics(
        equity_df=equity_df,
        trades_df=trades_df,
        initial_capital=settings.initial_capital,
    )

    return BacktestResult(
        metrics=metrics,
        trades=trades_df,
        equity_curve=equity_df,
    )


def objective_score(
    metrics: dict[str, float],
    min_trades: int,
    max_drawdown_limit_pct: float,
) -> float:
    """
    Optimization score balancing return, drawdown, trade count and stability.

    Trials with too few trades or excessive drawdown are penalized.
    """
    trades = int(metrics["trades"])
    max_drawdown_pct = abs(metrics["max_drawdown_pct"])
    total_return_pct = metrics["total_return_pct"]
    profit_factor = metrics["profit_factor"]
    sharpe = metrics["sharpe_per_trade"]

    if trades < min_trades:
        return -1_000_000.0 - (min_trades - trades) * 1_000.0

    if max_drawdown_pct > max_drawdown_limit_pct:
        return -500_000.0 - max_drawdown_pct * 100.0

    finite_profit_factor = (
        min(profit_factor, 10.0)
        if np.isfinite(profit_factor)
        else 10.0
    )

    return (
        total_return_pct
        - 1.50 * max_drawdown_pct
        + 3.00 * finite_profit_factor
        + 2.00 * sharpe
        + 0.02 * trades
    )


def tune_parameters(
    train_df: pd.DataFrame,
    settings: BacktestSettings,
    trials: int,
    seed: int,
    min_trades: int,
    max_drawdown_limit_pct: float,
) -> tuple[dict, "optuna.study.Study"]:
    if optuna is None:
        raise ImportError(
            "Optuna is not installed. Run: pip install optuna"
        )

    def objective(trial: "optuna.Trial") -> float:
        parameters = StrategyParameters(
            lr_len=trial.suggest_int("lr_len", 20, 300, step=5),
            dev_mult=trial.suggest_float("dev_mult", 0.5, 3.5, step=0.1),
            take_profit=trial.suggest_float("take_profit", 1.0, 30.0, step=0.5),
            stop_loss=trial.suggest_float("stop_loss", 5.0, 100.0, step=1.0),
        )

        # Optional basic constraint: avoid completely extreme reward/risk.
        reward_risk = parameters.take_profit / parameters.stop_loss
        if reward_risk < 0.02 or reward_risk > 3.0:
            raise optuna.TrialPruned()

        result = run_backtest(
            raw_df=train_df,
            parameters=parameters,
            settings=settings,
        )

        for key, value in result.metrics.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                trial.set_user_attr(key, float(value))

        return objective_score(
            result.metrics,
            min_trades=min_trades,
            max_drawdown_limit_pct=max_drawdown_limit_pct,
        )

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="channel_sequential_touch",
    )
    study.optimize(
        objective,
        n_trials=trials,
        show_progress_bar=True,
    )

    return study.best_params, study


def print_metrics(metrics: dict[str, float]) -> None:
    print("\nBACKTEST METRICS")
    print("-" * 52)

    preferred_order = [
        "initial_capital",
        "final_equity",
        "net_profit",
        "total_return_pct",
        "max_drawdown_pct",
        "trades",
        "win_rate_pct",
        "profit_factor",
        "average_trade",
        "median_trade",
        "average_bars_held",
        "expectancy_pct",
        "sharpe_per_trade",
        "calmar_like",
    ]

    for key in preferred_order:
        value = metrics.get(key, 0.0)

        if isinstance(value, float):
            if math.isinf(value):
                formatted = "inf"
            else:
                formatted = f"{value:,.4f}"
        else:
            formatted = str(value)

        print(f"{key:24s}: {formatted}")


def split_train_test(
    df: pd.DataFrame,
    train_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.50 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be from 0.50 up to, but not including, 1.0.")

    split_index = int(len(df) * train_fraction)

    train_df = df.iloc[:split_index].reset_index(drop=True)
    test_df = df.iloc[split_index:].reset_index(drop=True)

    return train_df, test_df


def save_result(
    result: BacktestResult,
    output_directory: str | Path,
    prefix: str,
) -> None:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    result.trades.to_csv(
        output_path / f"{prefix}_trades.csv",
        index=False,
    )
    result.equity_curve.to_csv(
        output_path / f"{prefix}_equity.csv",
        index=False,
    )

    with open(
        output_path / f"{prefix}_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result.metrics, file, indent=2)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backtest and hyperparameter-tune the channel strategy."
    )

    parser.add_argument("--csv", default=None,
                        help="OHLC CSV path (default: bundled data/xauusd_gold_daily.csv).")
    parser.add_argument(
        "--mode",
        choices=["backtest", "tune"],
        default="backtest",
    )
    parser.add_argument("--output", default="channel_results")

    parser.add_argument("--lr-len", type=int, default=100)
    parser.add_argument("--dev-mult", type=float, default=1.5)
    parser.add_argument("--take-profit", type=float, default=8.0)
    parser.add_argument("--stop-loss", type=float, default=40.0)

    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--equity-fraction", type=float, default=1.0)
    parser.add_argument("--contract-size", type=float, default=100.0)
    parser.add_argument("--commission", type=float, default=0.0)
    parser.add_argument("--spread", type=float, default=0.0)
    parser.add_argument("--slippage", type=float, default=0.0)

    parser.add_argument(
        "--intrabar-rule",
        choices=["stop_first", "target_first", "nearest_open"],
        default="stop_first",
    )

    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--min-trades", type=int, default=30)
    parser.add_argument("--max-drawdown", type=float, default=35.0)

    return parser


def default_csv_path() -> Path:
    """Path of the bundled sample data (``data/xauusd_gold_daily.csv``)."""
    return Path(__file__).resolve().parents[1] / "data" / "xauusd_gold_daily.csv"


def run_default(parameters: StrategyParameters | None = None,
                settings: BacktestSettings | None = None,
                csv_path: str | Path | None = None) -> BacktestResult:
    """Colab-friendly entry point: run the backtest with defaults, print metrics.

    No arguments needed -- this is what crashed in the original notebook
    (``argparse`` required ``--csv`` and Colab passes no CLI arguments).
    Returns the :class:`BacktestResult` so results can be inspected in-notebook.
    """
    df = load_ohlc_csv(csv_path or default_csv_path())
    result = run_backtest(
        raw_df=df,
        parameters=parameters or StrategyParameters(),
        settings=settings or BacktestSettings(),
    )
    print(f"Data: {len(df):,} daily bars, "
          f"{df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    print_metrics(result.metrics)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = build_argument_parser()
    # parse_known_args (not parse_args): in Colab/IPython sys.argv carries
    # kernel-launcher flags that must not crash the run.
    args, _unknown = parser.parse_known_args(argv)

    df = load_ohlc_csv(args.csv or default_csv_path())

    settings = BacktestSettings(
        initial_capital=args.initial_capital,
        equity_fraction=args.equity_fraction,
        contract_size=args.contract_size,
        commission_per_lot_per_side=args.commission,
        spread_price=args.spread,
        slippage_price=args.slippage,
        intrabar_rule=args.intrabar_rule,
    )

    if args.mode == "backtest":
        parameters = StrategyParameters(
            lr_len=args.lr_len,
            dev_mult=args.dev_mult,
            take_profit=args.take_profit,
            stop_loss=args.stop_loss,
        )

        result = run_backtest(
            raw_df=df,
            parameters=parameters,
            settings=settings,
        )

        print("\nPARAMETERS")
        print(json.dumps(asdict(parameters), indent=2))
        print_metrics(result.metrics)

        save_result(
            result=result,
            output_directory=args.output,
            prefix="full_backtest",
        )

        print(f"\nSaved results to: {Path(args.output).resolve()}")
        return

    train_df, test_df = split_train_test(
        df=df,
        train_fraction=args.train_fraction,
    )

    print(
        f"Training rows: {len(train_df):,} | "
        f"Testing rows: {len(test_df):,}"
    )

    best_parameters_dict, study = tune_parameters(
        train_df=train_df,
        settings=settings,
        trials=args.trials,
        seed=args.seed,
        min_trades=args.min_trades,
        max_drawdown_limit_pct=args.max_drawdown,
    )

    best_parameters = StrategyParameters(**best_parameters_dict)

    print("\nBEST PARAMETERS")
    print(json.dumps(best_parameters_dict, indent=2))
    print(f"Best optimization score: {study.best_value:,.4f}")

    train_result = run_backtest(
        raw_df=train_df,
        parameters=best_parameters,
        settings=settings,
    )
    test_result = run_backtest(
        raw_df=test_df,
        parameters=best_parameters,
        settings=settings,
    )
    full_result = run_backtest(
        raw_df=df,
        parameters=best_parameters,
        settings=settings,
    )

    print("\nTRAINING PERFORMANCE")
    print_metrics(train_result.metrics)

    print("\nOUT-OF-SAMPLE TEST PERFORMANCE")
    print_metrics(test_result.metrics)

    print("\nFULL-DATA PERFORMANCE")
    print_metrics(full_result.metrics)

    save_result(
        train_result,
        args.output,
        "train",
    )
    save_result(
        test_result,
        args.output,
        "test",
    )
    save_result(
        full_result,
        args.output,
        "full",
    )

    trials_df = study.trials_dataframe()
    trials_df.to_csv(
        Path(args.output) / "optimization_trials.csv",
        index=False,
    )

    with open(
        Path(args.output) / "best_parameters.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(best_parameters_dict, file, indent=2)

    print(f"\nSaved optimization results to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
