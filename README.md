# quant-backtesting

Two intraday/daily backtests, rebuilt from notebook drafts into clean,
runnable code with real data, realistic costs, and an honest audit of what
does and doesn't hold up.

1. **Gold (XAUUSD) mean reversion** — a long-only strategy ported from
   TradingView Pine: price touching the lower band of a linear-regression
   channel arms the setup; reclaiming the regression line triggers a long
   entry on the next bar's open, with a fixed take-profit and stop-loss.
   Includes an Optuna hyperparameter search with a train/test split.
2. **NIFTY 50 mean reversion** — a 3-red-candles + RSI(14) < 30 reversal
   strategy and a fair-value-gap (FVG) + RSI-divergence variant, deduped
   from four overlapping notebook drafts, with Indian index-futures costs
   added and the FVG variant audited for lookahead bias.

## Research question

Do simple mean-reversion rules — "price stretched too far below trend,
buy the reclaim" in gold, and "three red candles into oversold RSI, buy
the bounce" in NIFTY — produce a positive expectancy once you account
for how trades are actually entered and what they cost? The short answer
from the re-runs below: the gold rule fires rarely and makes little; the
NIFTY rule wins often but its average win is so small that realistic
futures costs erase it entirely; and the FVG variant's 100% win rate in
the notebook is an artefact of lookahead bias, not an edge.

## Method

### Gold mean reversion (`src/gold_mean_reversion.py`)

Per daily bar, compute a rolling linear-regression endpoint
(`basis = linreg(close, lr_len)`) and a band
`± dev_mult * stdev(close, lr_len)` (population stdev, as in Pine).
State machine, evaluated at each bar's close in the same order as the
original Pine code:

- if `low <= lower`: record the lower band level and arm the setup
  (`waiting_for_basis = True`);
- if armed and `high >= basis` and `basis > lower_touch_level`: trigger
  a long, entered at the **next bar's open** (market orders fill on the
  next bar), with stop = signal close − `stop_loss` and target =
  signal close + `take_profit` (both in dollars);
- if both stop and target are inside one candle, OHLC data can't say
  which hit first — the default assumption is **stop first**
  (`intrabar_rule="stop_first"`; `target_first` / `nearest_open`
  available). Positions are sized to 100% of equity; open positions are
  force-closed at the end of the data.

Defaults: `lr_len=100`, `dev_mult=1.5`, `take_profit=$8`, `stop_loss=$40`,
$10,000 starting capital, no costs (costs are configurable — see the
with-costs run below).

### NIFTY 50 (`src/nifty_ifvg.py`)

All variants run on 5-minute bars, enter long at the signal bar's close,
and exit same-day only.

- **3-red + RSI (canonical).** Three consecutive red candles, no overlap
  between the 1st and 3rd candle's range, RSI(14) < 30 on the 3rd candle
  (RSI uses simple rolling means of gains/losses, as in the notebook).
  Exit at the midpoint of the 2nd candle, else at the day's last close.
- **3-red, enhanced.** As above, plus the 2nd candle must be the longest
  of the three.
- **FVG + RSI divergence.** A bearish fair-value gap — the current bar's
  high below *both* the previous bar's low and the next bar's low —
  coinciding with a simple bullish RSI divergence (price lower low, RSI
  higher low, RSI turning up). Exit when a later same-day bar closes
  above the gap high or above the day's high up to entry, else EOD.

**Costs (both strategies report gross and net).** Every NIFTY trade is
charged the all-in round-trip cost of one NIFTY futures lot
(`TradeCosts` in `src/nifty_ifvg.py`): Rs 20/order brokerage both sides,
STT 0.02% of notional (sell side), exchange charge 0.0019% (both sides),
stamp duty 0.002% (buy side), SEBI Rs 10/crore (both sides), 18% GST on
brokerage + exchange charges, plus 0.5 pts slippage per side. At NIFTY
25,000 that is ≈ **9.6 index points per round-trip trade** (≈ Rs 214 in
fees + 1.0 pt slippage). PnL is in **index points** — for one lot,
rupees = points × 25. **There is no options pricing in this work**,
despite the original notebook's title: nothing here prices an option or
trades a premium.

## Verified results

Reproduced with `python run_all.py --trials 20` on 2026-12-04
(full logs and trade-level files in `results/`, summary in
`results/summary.json`).

### Gold — daily GC=F, 2020-01-02 to 2024-12-30 (1,258 bars)

| Run | Trades | Win rate | Total return | Max drawdown | Profit factor | Avg trade |
|---|---|---|---|---|---|---|
| Defaults (lr 100, dev 1.5, TP $8, SL $40) | 7 | 85.7% | **+1.42%** ($10,000 → $10,141.61) | −1.56% | 2.03 | +$20.23 |
| Same, with costs (spread $0.30 + slippage $0.10) | 7 | 85.7% | **+1.23%** ($10,123.38) | −1.58% | 1.89 | +$17.63 |

Seven trades in five years is barely a sample — the rule is extremely
selective at these defaults (average hold 2.0 bars). Treat the +1.4% as
"the strategy roughly breaks even on this sample", not as evidence of an
edge.

**Optuna search — 20 trials, 70/30 train/test split, seed 42** (search
itself ≈ 6 s; whole gold run ≈ 8 s). Best params:
`lr_len=30, dev_mult=0.8, take_profit=$21.50, stop_loss=$87.00`
(score 5.30).

| Split | Trades | Win rate | Total return | Max drawdown | Profit factor |
|---|---|---|---|---|---|
| Train (70%) | 53 | 81.1% | +16.98% | −12.91% | 1.44 |
| Test, out-of-sample (30%) | 22 | 86.4% | +14.13% | −4.79% | 4.08 |
| Full data | 75 | 82.7% | +33.57% | −12.91% | 1.78 |

Caution: 20 trials is a *small* search, and most early trials were
penalised for producing fewer than 30 trades. The tuned parameters held
up out-of-sample here, but that is one split of one 5-year sample — see
"What I'd do next" before trusting them.

### NIFTY — 5-minute ^NSEI, 2026-09-07 to 2026-12-04 (4,488 bars, 60 sessions)

| Variant | Trades | Win rate net (gross) | Avg PnL/trade net (gross) | Total PnL net (gross) | Avg hold |
|---|---|---|---|---|---|
| 3-red + RSI<30 (canonical) | 107 | 71.0% (79.4%) | **−8.21 pts** (+0.96) | −878.05 pts (+102.58) | 14.6 bars |
| 3-red, enhanced | 53 | 77.4% (84.9%) | **−3.32 pts** (+5.86) | −175.87 pts (+310.53) | 12.2 bars |
| FVG, original (biased) | 0 | — | — | — | — |
| FVG, corrected (no lookahead) | 0 | — | — | — | — |

The headline: both 3-red variants win ~4 out of 5 trades gross, but the
average gross win is tiny (+0.96 / +5.86 pts) against ≈ 9.6 pts of
round-trip costs, so **both lose money net of costs**. The enhanced
filter (longest middle candle) roughly halves the trade count and
improves the gross edge, but not enough to survive costs. Exits:
canonical 80 target / 27 EOD; enhanced 44 target / 9 EOD.

### FVG lookahead audit — confirmed

The notebook's FVG signal at bar `i` is defined using `low[i+1]` — the
*next* bar's low — which is only known after bar `i+1` closes. But the
notebook enters at bar `i`'s close. That is lookahead bias, and it is
confirmed by inspection (`audit_fvg_lookahead()` in `src/nifty_ifvg.py`),
not inferred from the win rate. Consequences:

- The notebook's saved result — **17 trades, 100% win rate, +87.40 pts
  total, +5.14/trade** — is **not a tradable result** and is quoted here
  only as the notebook's saved output. Do not cite it as performance.
- The corrected version (signal shifted one bar, entry at bar `i+1`'s
  close, using only information available at decision time) is
  implemented alongside the biased one so the bias can be measured.
- On the bundled 5-minute sample **neither version fires**: the gap
  condition (a bar whose high sits below both neighbours' lows) produced
  0 bars in 4,488 5-minute bars and 0 in 2,458 daily NIFTY bars
  (2015–2024), while the divergence half alone fired 491 times — so the
  detector works, the event is just very rare at these bar sizes. A
  synthetic test confirms the mechanics: with a forced gap + divergence,
  the biased version enters one bar earlier (98.20 vs 99.00) and books
  3.30 pts vs the corrected version's 2.50 pts — the bias is worth 0.80
  pts on that toy example. The corrected variant is untested on real
  data for lack of signals; it needs the original 1-minute data (or a
  much longer 5-minute sample) to evaluate.

### Notebook-saved results (original 1-minute data, 2015–2024 — NOT reproduced)

The original file `NIFTY 50_minute_data.csv` was never in the notebook
folder and Yahoo intraday history only goes back 60 days, so these
numbers could not be re-run. They are quoted from the notebook's saved
outputs for provenance only:

- Draft 1 (no EOD exit): 3,444 trades.
- Draft 2 (canonical): **3,508 trades, 77.1% win, +0.33 pts/trade**,
  avg hold 11.5 bars, exits target 2,561 / EOD 947. No costs.
- Draft 3 (enhanced): **1,474 trades, 75.8% win, −3.90 pts/trade**,
  avg hold 12.2 bars, target 1,068 / EOD 406 — and 14 repeated
  `single positional indexer is out-of-bounds` errors, all on 15:25
  signals (last bar of the day; fixed — see below).
- FVG draft: 17 trades, 100% win, +87.40 pts (biased — see audit).
- A fifth exploratory cell (FVG refill counting) found 24,966 FVG
  events, 397 with RSI divergence, 0 refills, and no trades; it was
  dropped, not carried into this repo.

The gold notebook never produced a backtest at all: its single cell
crashed in Colab (`argparse` required `--csv`, Colab passes no CLI
arguments), so it had zero metrics before this rebuild.

## Fixes made in this rebuild

- **Gold entry point (the original crash).** `--csv` is no longer
  required (defaults to the bundled file), `main()` uses
  `parse_known_args` so Colab/IPython kernel flags don't crash it, and
  `run_default()` runs the backtest with zero arguments. CLI still works:
  `python -m src.gold_mean_reversion --csv ... --mode tune --trials 20`.
- **NIFTY deduped.** Four overlapping drafts → one module with one
  loader, one RSI, and one backtest per strategy. Dead per-trade
  candlestick plotting loops (one figure per trade — 3,508 figures) and
  the exploratory refill cell were removed.
- **Out-of-bounds crash fixed.** A signal on the last bar of the day
  (e.g. 15:25) now closes at its own close (`EOD_no_exit_bar`) instead
  of indexing into an empty frame. Verified with a synthetic last-bar
  signal (the new 5-minute sample happens to contain no 15:25 signals,
  so the real-data run doesn't exercise the branch).
- **Costs added** (NIFTY, see Method; gold costs configurable via
  `--spread/--slippage/--commission`).
- **Exit-scan fix.** The canonical draft scanned for exits starting on
  the entry bar itself, which could exit a trade on the same bar it
  entered; exits now scan from the next bar.
- **FVG audit + corrected variant** (see above).

## How to run

```bash
pip install -r requirements.txt
python run_all.py --trials 20        # everything; writes results/
python -m src.gold_mean_reversion    # gold defaults, no args needed
python -m src.gold_mean_reversion --mode tune --trials 20
python -m src.nifty_ifvg             # all NIFTY variants + FVG audit
```

In Colab / a notebook (no CLI arguments — this is what used to crash):

```python
from src.gold_mean_reversion import run_default
run_default()

from src.nifty_ifvg import run_default as run_nifty
run_nifty()
```

## Data

Bundled under `data/` (re-download with `python data/download_data.py`,
requires `yfinance`):

- `xauusd_gold_daily.csv` — COMEX gold futures (`GC=F` via Yahoo
  Finance), daily OHLC, 2020-01-02 to 2024-12-30, 1,258 rows. (First
  download attempt timed out; the retry succeeded.)
- `nifty50_5min.csv` — NIFTY 50 index (`^NSEI` via Yahoo Finance),
  5-minute OHLC, 2026-09-07 to 2026-12-04, 4,488 bars, 60 sessions.
  Yahoo reports volume 0 for the index, so the volume column is dropped.
  2026-12-04 is a partial session (pulled mid-day). This replaces the
  original 1-minute file (2015–2024), which was never in the notebook
  folder and is not obtainable from Yahoo (intraday history: 60 days).

## Repo layout

```
README.md
LICENSE
requirements.txt
run_all.py                 # reproduces every number above -> results/
src/
  gold_mean_reversion.py   # XAUUSD backtester + Optuna tuner
  nifty_ifvg.py            # NIFTY 3-red + FVG backtests, costs, FVG audit
data/
  xauusd_gold_daily.csv
  nifty50_5min.csv
  download_data.py         # provenance / re-download script
results/
  summary.json             # all headline metrics from the 2026-12-04 run
  gold_default_* / gold_with_costs_* / gold_tuned_* / gold_optimization_trials.csv
  nifty_*_trades.csv       # trade-level files for every variant
```

## What I'd do next

- **Walk-forward validation for gold.** One 70/30 split and 20 Optuna
  trials is not enough to trust the tuned parameters (lr 30, dev 0.8,
  TP $21.50, SL $87). Re-tune on rolling windows and check the
  parameters are stable before trading anything.
- **Get the original NIFTY 1-minute data back** (or a multi-year
  5-minute sample) and re-run the 3-red and corrected-FVG variants on
  it — the current 3-month sample is too short, and the corrected FVG
  has zero signals on it.
- **Options pricing.** The notebook's title promises an options
  back-test; this repo has none. The honest next step is a
  Black-Scholes / binomial pricer with real implied-volatility data, so
  PnL is in option premium, not index points.
- **Regime analysis.** Both strategies are mean-reversion: test them
  separately in trending vs ranging periods (e.g. split by ADX or by
  200-day trend) instead of one pooled number.
- **Cost sensitivity.** The NIFTY result flips on the cost assumption;
  re-run with a range of slippage/brokerage values and report the
  break-even cost per trade.
- **Position sizing / risk.** Trades here are per-signal and may
  overlap; build a proper portfolio equity curve with one-position
  rules, and report drawdown on that curve rather than per-trade stats.

## Honesty notes

- Every number in "Verified results" comes from a re-run performed on
  2026-12-04 (see `results/`); numbers labelled "notebook-saved" come
  from the original notebooks' saved outputs and were not reproduced.
- The FVG 100% win rate is flagged as biased, not presented as a result.
- No credentials, no API keys, and no third-party tutorial code are in
  this repo. The gold module is the original notebook code with only the
  entry point fixed; the NIFTY module is a cleaned rewrite of the
  notebook's own drafts.
