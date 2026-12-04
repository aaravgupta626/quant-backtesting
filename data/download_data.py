"""Re-download the bundled sample data (documents provenance; not needed to run).

    python data/download_data.py

* ``xauusd_gold_daily.csv`` -- COMEX gold futures, Yahoo Finance ticker
  ``GC=F``, daily bars, 2020-01-02 to 2024-12-30 (1,258 rows). First
  download attempt (2026-12-04) timed out; the retry succeeded.
* ``nifty50_5min.csv`` -- NIFTY 50 index, Yahoo Finance ticker ``^NSEI``,
  5-minute bars, 2026-09-07 to 2026-12-04 (4,488 bars, 60 sessions).
  Yahoo reports volume 0 for the index, so the volume column is dropped.
  2026-12-04 is a partial session (data pulled mid-day). The original
  notebook's 1-minute file (``NIFTY 50_minute_data.csv``, 2015-2024) was
  never in the notebook folder and is not available from Yahoo (intraday
  history only goes back 60 days), so this recent 5-minute sample is the
  closest real replacement.

Requires ``yfinance`` (in requirements.txt). Output files are written
next to this script.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent


def _flat(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c[0]).lower() if isinstance(c, tuple) else str(c).lower()
                  for c in df.columns]
    return df


def download_gold() -> None:
    df = _flat(yf.download("GC=F", start="2020-01-01", end="2024-12-31",
                           auto_adjust=False, progress=False))
    df = df[["open", "high", "low", "close", "volume"]].round(2)
    df.index.name = "date"
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(HERE / "xauusd_gold_daily.csv")
    print(f"gold: {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")


def download_nifty_5min() -> None:
    df = _flat(yf.download("^NSEI", period="60d", interval="5m",
                           auto_adjust=False, progress=False))
    df = df[["open", "high", "low", "close"]].round(2)  # volume is 0 for ^NSEI
    df.index.name = "date"
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(HERE / "nifty50_5min.csv")
    print(f"nifty 5m: {len(df)} rows, {df.index.min()} to {df.index.max()}")


if __name__ == "__main__":
    download_gold()
    download_nifty_5min()
