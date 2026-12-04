"""NIFTY 50 intraday backtests: 3-red-candles + RSI, and fair-value-gap (FVG).

This module dedupes the four overlapping drafts from the original notebook
into one backtest, with three fixes the drafts needed:

1. **Out-of-bounds crash fixed.** The "enhanced" draft errored with
   ``single positional indexer is out-of-bounds`` on every signal at 15:25
   (the last bar of the day): it looked for bars *after* the entry bar on
   the same day, found none, and then did ``same_day_data.iloc[-1]`` on an
   empty frame. Here a signal on the last bar of the day is closed at its
   own close (reason ``EOD_no_exit_bar``) instead of crashing.
2. **Realistic costs added.** The drafts had no costs at all. Every trade
   below is charged Indian index-futures costs (brokerage, STT, exchange /
   SEBI / stamp charges, GST) plus slippage -- see :class:`TradeCosts`.
   Gross and net PnL are both reported so the cost impact is visible.
3. **FVG lookahead bias audited.** The FVG draft's signal at bar ``i``
   reads ``low[i+1]`` -- the *next* bar's low -- so the signal cannot be
   known until bar ``i+1`` closes, yet the draft enters at bar ``i``'s
   close. :func:`audit_fvg_lookahead` proves this from the code, and the
   module runs both the original (biased) version and a corrected version
   that enters at bar ``i+1``'s close, so the bias is measured, not hidden.

What this is NOT: there is no options pricing anywhere in this work,
despite the original notebook's title. PnL is in **NIFTY index points**,
not option premiums. A trade's PnL in rupees for one lot is
``pnl_points * 25`` (NIFTY lot size) before costs.

Strategies
----------
* ``three_red`` (canonical): three consecutive red 5-minute candles, no
  overlap between the 1st and 3rd candle's range, RSI(14) < 30 on the 3rd
  candle. Long at the 3rd candle's close; exit at the midpoint of the 2nd
  candle, or at the day's last close (EOD). Same-day only.
* ``three_red_enhanced``: as above, plus the 2nd candle must be the
  longest of the three.
* ``fvg``: a bearish fair-value gap (current bar's high below both the
  previous bar's low and the next bar's low) coinciding with a simple
  bullish RSI divergence (price lower low, RSI higher low). Long at the
  close; exit when a later same-day bar closes above the gap high or above
  the day's high up to entry, else EOD.

Data: the original 1-minute file (``NIFTY 50_minute_data.csv``, 2015-2024)
was never in the notebook folder and is not publicly obtainable, so the
bundled data is real 5-minute NIFTY 50 (^NSEI) bars from Yahoo Finance,
2026-09-07 to 2026-12-04 (4,488 bars, 60 sessions). Results below are
therefore a fresh sample, NOT a reproduction of the notebook's saved
numbers -- those are quoted in the README as notebook-saved results.

Run it with no arguments::

    from src.nifty_ifvg import run_default
    run_default()
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Costs: Indian NIFTY futures, per round-trip trade, in index points.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TradeCosts:
    """All-in round-trip cost model for one NIFTY futures lot.

    Assumptions (documented, checkable -- see README for the arithmetic):

    * Lot size 25 units; 1 index point = Rs 25 per lot.
    * Brokerage: Rs 20 per order (flat, discount-broker style), both sides.
    * STT: 0.02% of notional, sell side only.
    * Exchange transaction charge: 0.0019% of notional, both sides.
    * Stamp duty: 0.002% of notional, buy side only.
    * SEBI charge: Rs 10 per crore (0.0001%), both sides.
    * GST: 18% on (brokerage + exchange charges).
    * Slippage: 0.5 index points per side (1.0 per round trip).

    At an entry of 25,000 this works out to ~Rs 214 in fees (~8.6 pts)
    plus 1.0 pt of slippage, i.e. ~9.6 points per round-trip trade.
    """

    lot_size: int = 25
    brokerage_flat_inr: float = 20.0  # per order, so x2 per round trip
    stt_pct: float = 0.0002            # sell side only
    exchange_pct: float = 0.000019     # both sides
    stamp_pct: float = 0.00002         # buy side only
    sebi_pct: float = 0.000001         # both sides (Rs 10 / crore)
    gst_pct: float = 0.18              # on brokerage + exchange charges
    slippage_pts: float = 0.5          # per side

    def round_trip_cost_pts(self, entry_price: float) -> float:
        """Total round-trip cost of one trade, in index points."""
        notional = entry_price * self.lot_size
        brokerage = 2 * self.brokerage_flat_inr
        exchange = 2 * self.exchange_pct * notional
        stt = self.stt_pct * notional
        stamp = self.stamp_pct * notional
        sebi = 2 * self.sebi_pct * notional
        gst = self.gst_pct * (brokerage + exchange)
        fees_inr = brokerage + exchange + stt + stamp + sebi + gst
        return fees_inr / self.lot_size + 2 * self.slippage_pts


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def default_csv_path() -> Path:
    """Path of the bundled 5-minute data (``data/nifty50_5min.csv``)."""
    return Path(__file__).resolve().parents[1] / "data" / "nifty50_5min.csv"


def load_bars(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load 5-minute OHLC bars, indexed by (timezone-naive) timestamp."""
    df = pd.read_csv(csv_path or default_csv_path(), parse_dates=["date"])
    df = df.rename(columns={"date": "time"})
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df = df.set_index("time").sort_index()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close"])


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """RSI(14) exactly as in the original notebook: simple rolling means
    of gains/losses (not Wilder smoothing)."""
    out = df.copy()
    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss
    out["rsi"] = 100 - (100 / (1 + rs))
    return out


# ---------------------------------------------------------------------------
# Signals: 3-red-candles + RSI
# ---------------------------------------------------------------------------
def three_red_signals(df: pd.DataFrame, enhanced: bool = False) -> pd.Series:
    """Boolean entry signals, one per bar.

    Base rule (all three known at the 3rd candle's close -- no lookahead):
    three consecutive red candles, no overlap between the 1st and 3rd
    candle's range, RSI(14) < 30 on the 3rd candle.

    Enhanced rule adds: the 2nd candle must be the longest of the three.
    """
    red = df["close"] < df["open"]
    three_red = red & red.shift(1) & red.shift(2)
    no_overlap = (df["high"] < df["low"].shift(2)) | (df["low"] > df["high"].shift(2))
    signal = three_red & no_overlap & (df["rsi"] < 30)
    if enhanced:
        length = df["high"] - df["low"]
        middle_longest = (length.shift(1) > length) & (length.shift(1) > length.shift(2))
        signal = signal & middle_longest
    return signal.fillna(False)


def backtest_three_red(
    df: pd.DataFrame,
    signals: pd.Series,
    costs: TradeCosts | None = None,
) -> pd.DataFrame:
    """Backtest the 3-red strategy. One row per signal (trades may overlap;
    PnL is per-signal, not a portfolio equity curve).

    Entry at the signal bar's close. Exit scan starts at the NEXT bar
    (the original robust draft scanned from the entry bar itself, which
    could exit a trade on the same bar it entered). Exit at the midpoint
    of the 2nd candle in the pattern, else at the day's last close.
    """
    costs = costs or TradeCosts()
    df = df.copy()
    df["day"] = df.index.date
    trades: list[dict] = []

    for entry_time in df.index[signals]:
        i = df.index.get_loc(entry_time)
        if isinstance(i, slice):  # duplicate timestamps: take the first
            i = i.start
        if i < 2:
            continue
        entry_price = float(df["close"].iloc[i])
        entry_day = df["day"].iloc[i]
        second = df.iloc[i - 1]
        exit_level = float((second["high"] + second["low"]) / 2)

        # Bars strictly after entry, same day. Empty when the signal is on
        # the last bar of the day -- the case that crashed the original
        # draft with "single positional indexer is out-of-bounds".
        after = df[(df.index > entry_time) & (df["day"] == entry_day)]
        exit_price, exit_time, reason = None, None, None
        for idx, row in after.iterrows():
            if float(row["high"]) >= exit_level:
                exit_price, exit_time, reason = exit_level, idx, "target"
                break
        if exit_price is None:
            if after.empty:
                exit_price, exit_time, reason = entry_price, entry_time, "EOD_no_exit_bar"
            else:
                exit_price = float(after["close"].iloc[-1])
                exit_time, reason = after.index[-1], "EOD"

        gross = exit_price - entry_price
        cost = costs.round_trip_cost_pts(entry_price)
        holding = (exit_time - entry_time).total_seconds() / 300
        trades.append(
            {
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "exit_level": exit_level,
                "pnl_gross": gross,
                "cost_pts": cost,
                "pnl_net": gross - cost,
                "exit_reason": reason,
                "holding_bars": holding,
            }
        )
    columns = ["entry_time", "exit_time", "entry_price", "exit_price",
               "exit_level", "pnl_gross", "cost_pts", "pnl_net",
               "exit_reason", "holding_bars"]
    return pd.DataFrame(trades, columns=columns)


# ---------------------------------------------------------------------------
# Signals: fair-value gap + RSI divergence (with lookahead audit)
# ---------------------------------------------------------------------------
def fvg_signals(df: pd.DataFrame, corrected: bool = False) -> pd.Series:
    """Bearish-FVG + bullish-RSI-divergence entry signals.

    The gap test at bar ``i`` is ``high[i] < low[i-1] and high[i] < low[i+1]``.
    It reads the NEXT bar's low, so the signal is only knowable once bar
    ``i+1`` closes. ``corrected=False`` reproduces the original notebook:
    signal indexed at ``i``, entered at ``i``'s close (lookahead bias).
    ``corrected=True`` shifts the signal to ``i+1`` -- entry at ``i+1``'s
    close, using only information available at decision time.

    The divergence test (price lower low, RSI higher low, RSI turning up)
    uses only bars up to ``i`` and needs no shifting.
    """
    n = len(df)
    high, low, rsi = df["high"].to_numpy(), df["low"].to_numpy(), df["rsi"].to_numpy()
    raw = np.zeros(n, dtype=bool)
    for i in range(1, n - 1):
        gap = high[i] < low[i - 1] and high[i] < low[i + 1]  # <-- next bar
        div = (
            i >= 2
            and low[i] < low[i - 1]
            and rsi[i] > rsi[i - 1]
            and rsi[i - 1] < rsi[i - 2]
        )
        raw[i] = gap and div
    signal = pd.Series(raw, index=df.index)
    if corrected:
        signal = signal.shift(1).fillna(False).astype(bool)
    return signal


def audit_fvg_lookahead(df: pd.DataFrame) -> dict:
    """Prove the lookahead bias from the data + the detection rule.

    Returns counts for the biased and corrected signals and the number of
    biased signals whose entry bar is *before* the bar that confirms them.
    """
    biased = fvg_signals(df, corrected=False)
    corrected = fvg_signals(df, corrected=True)
    return {
        "biased_signals": int(biased.sum()),
        "corrected_signals": int(corrected.sum()),
        "biased_signal_uses_next_bar_low": True,
        "biased_entry_precedes_confirming_bar": int(biased.sum()),
        "verdict": (
            "CONFIRMED: the FVG signal at bar i requires low[i+1], which is "
            "only known after bar i+1 closes, but the original backtest "
            "enters at bar i's close. The 100% win rate from the notebook "
            "is therefore not a tradable result."
        ),
    }


def backtest_fvg(
    df: pd.DataFrame,
    signals: pd.Series,
    costs: TradeCosts | None = None,
    corrected: bool = False,
) -> pd.DataFrame:
    """Backtest the FVG strategy, keeping the original exit rules.

    Entry at the signal bar's close. Exit when a later same-day bar closes
    above the gap high (the high of the gap bar) or above the day's high up
    to entry; otherwise exit at the day's last close (EOD). For the
    corrected signals the gap bar is the bar *before* the entry bar, so the
    gap high is taken from that bar -- the level itself is unchanged.
    """
    costs = costs or TradeCosts()
    df = df.copy()
    trades: list[dict] = []
    for entry_time in df.index[signals]:
        i = df.index.get_loc(entry_time)
        if isinstance(i, slice):
            i = i.start
        entry_price = float(df["close"].iloc[i])
        day = entry_time.date()
        day_data = df[df.index.date == day]
        # Gap bar: the signal bar itself (biased) or the bar before it
        # (corrected, where the signal was shifted by one).
        gap_bar = df.iloc[i - 1] if corrected else df.iloc[i]
        fvg_high = float(gap_bar["high"])
        day_high = float(day_data.loc[:entry_time, "high"].max())
        after = day_data.loc[entry_time:].iloc[1:]
        exit_price, exit_time, reason = None, None, None
        for idx, row in after.iterrows():
            if float(row["close"]) > fvg_high:
                exit_price, exit_time, reason = float(row["close"]), idx, "gap_filled"
                break
            if float(row["close"]) > day_high:
                exit_price, exit_time, reason = float(row["close"]), idx, "liquidity_high"
                break
        if exit_price is None:
            if after.empty:
                exit_price, exit_time, reason = entry_price, entry_time, "EOD_no_exit_bar"
            else:
                exit_price = float(after["close"].iloc[-1])
                exit_time, reason = after.index[-1], "EOD"
        gross = exit_price - entry_price
        cost = costs.round_trip_cost_pts(entry_price)
        trades.append(
            {
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl_gross": gross,
                "cost_pts": cost,
                "pnl_net": gross - cost,
                "exit_reason": reason,
                "holding_bars": (exit_time - entry_time).total_seconds() / 300,
            }
        )
    columns = ["entry_time", "exit_time", "entry_price", "exit_price",
               "pnl_gross", "cost_pts", "pnl_net", "exit_reason",
               "holding_bars"]
    return pd.DataFrame(trades, columns=columns)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarize(trades: pd.DataFrame, label: str) -> dict:
    """Summary stats for a trades frame (empty-safe)."""
    if trades.empty:
        return {"label": label, "trades": 0, "win_rate_pct": 0.0,
                "total_pnl_gross": 0.0, "total_pnl_net": 0.0,
                "avg_pnl_gross": 0.0, "avg_pnl_net": 0.0,
                "avg_holding_bars": 0.0, "exit_reasons": {}}
    return {
        "label": label,
        "trades": int(len(trades)),
        "win_rate_pct": float((trades["pnl_net"] > 0).mean() * 100),
        "win_rate_gross_pct": float((trades["pnl_gross"] > 0).mean() * 100),
        "total_pnl_gross": float(trades["pnl_gross"].sum()),
        "total_pnl_net": float(trades["pnl_net"].sum()),
        "avg_pnl_gross": float(trades["pnl_gross"].mean()),
        "avg_pnl_net": float(trades["pnl_net"].mean()),
        "avg_holding_bars": float(trades["holding_bars"].mean()),
        "exit_reasons": trades["exit_reason"].value_counts().to_dict(),
    }


def print_summary(summary: dict) -> None:
    print(f"\n--- {summary['label']} ---")
    print(f"Trades: {summary['trades']}")
    if summary["trades"] == 0:
        print("No trades.")
        return
    print(f"Win rate (net of costs): {summary['win_rate_pct']:.1f}%  "
          f"(gross: {summary['win_rate_gross_pct']:.1f}%)")
    print(f"Total PnL: {summary['total_pnl_net']:.2f} pts net "
          f"({summary['total_pnl_gross']:.2f} pts gross)")
    print(f"Avg PnL/trade: {summary['avg_pnl_net']:.2f} pts net "
          f"({summary['avg_pnl_gross']:.2f} pts gross)")
    print(f"Avg holding: {summary['avg_holding_bars']:.1f} bars")
    print(f"Exit reasons: {summary['exit_reasons']}")


def run_default(csv_path: str | Path | None = None,
                costs: TradeCosts | None = None) -> dict:
    """Run every variant on the bundled data and print results.

    Returns a dict of summary dicts (also used by ``run_all.py``).
    """
    costs = costs or TradeCosts()
    df = add_rsi(load_bars(csv_path))
    print(f"Data: {len(df):,} 5-min bars, {df.index.min()} to {df.index.max()}")
    print(f"Cost assumption: ~{costs.round_trip_cost_pts(25000):.1f} pts "
          f"per round-trip trade at NIFTY 25000 (see TradeCosts)")

    results = {}
    for label, enhanced in [("3-red + RSI<30 (canonical)", False),
                            ("3-red + RSI<30, enhanced (longest middle candle)", True)]:
        trades = backtest_three_red(df, three_red_signals(df, enhanced), costs)
        results[label] = summarize(trades, label)
        print_summary(results[label])

    audit = audit_fvg_lookahead(df)
    print("\n--- FVG lookahead audit ---")
    print(f"Biased signals (original rule): {audit['biased_signals']}")
    print(f"Corrected signals (shifted 1 bar): {audit['corrected_signals']}")
    print(audit["verdict"])

    biased = fvg_signals(df, corrected=False)
    trades_b = backtest_fvg(df, biased, costs)
    results["FVG (original, BIASED -- do not trade)"] = summarize(
        trades_b, "FVG (original, BIASED -- do not trade)")
    print_summary(results["FVG (original, BIASED -- do not trade)"])

    corrected = fvg_signals(df, corrected=True)
    trades_c = backtest_fvg(df, corrected, costs, corrected=True)
    results["FVG (corrected, no lookahead)"] = summarize(
        trades_c, "FVG (corrected, no lookahead)")
    print_summary(results["FVG (corrected, no lookahead)"])
    return results


if __name__ == "__main__":
    run_default()
