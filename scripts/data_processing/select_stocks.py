"""Select 5 Nasdaq-100 stocks for thesis study window (Jul 1 – Dec 31, 2024).

Methodology:
  1. Load Nasdaq-100 constituents as of July 1, 2024 (pre-December reconstitution).
  2. Download daily OHLCV via yfinance for the study window.
  3. Compute four liquidity proxies per stock:
       - avg_volume          (trades proxy)
       - avg_dollar_volume   (order-book updates proxy)
       - avg_intraday_range  (price changes proxy)
       - cs_spread           (Corwin-Schultz 2012 bid-ask spread estimator)
  4. Rank each metric 1…N and normalise to [0,1].
  5. Compute composite = mean of four sub-scores.
  6. Pick stocks closest to the 20th, 40th, 60th, 80th, 100th percentile.
  NVDA is a fixed 6th instrument added as a high-volume reference outside
  the quintile construction (not selected by the procedure above).

Usage:
    python scripts/select_stocks.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STUDY_START = "2024-07-01"
STUDY_END   = "2024-12-31"
TARGET_PERCENTILES = [0.20, 0.40, 0.60, 0.80, 1.00]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "results" / "stock_selection"

# ---------------------------------------------------------------------------
# Step 1: Nasdaq-100 constituents as of July 1, 2024
# ---------------------------------------------------------------------------
# Source: Wikipedia "Nasdaq-100" revision as of July 2024 and NASDAQ official
# rebalance notices.  The December 2024 reconstitution (effective Dec 23, 2024)
# added PLTR, MU, SMCI and removed ILMN, MRNA, MELI – those changes are NOT
# reflected here.  SGEN (acquired by Pfizer, Dec 2023) is excluded: it left
# the index before the study window.
NDX_100_JULY_2024: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "TSLA", "AVGO",
    "COST", "ASML", "NFLX", "AMD", "AZN", "ADBE", "QCOM", "CSCO", "TMUS",
    "PEP", "LIN", "INTC", "INTU", "AMAT", "TXN", "ISRG", "AMGN", "BKNG",
    "REGN", "ADI", "LRCX", "VRTX", "PANW", "GILD", "SBUX", "MDLZ", "KLAC",
    "MELI", "ADP", "SNPS", "CDNS", "ABNB", "CTAS", "MAR", "ORLY", "MRVL",
    "NXPI", "ROST", "FTNT", "PAYX", "MCHP", "KDP", "BIIB", "DXCM", "PCAR",
    "CEG", "CPRT", "IDXX", "ODFL", "FAST", "CTSH", "EA", "EXC", "AEP",
    "FANG", "ON", "WDAY", "KHC", "ILMN", "GEHC", "GFS", "TTD", "VRSK",
    "XEL", "ZS", "DLTR", "ANSS", "MRNA", "WBD", "TEAM", "DDOG", "CRWD",
    "ALGN", "MTCH", "RIVN", "ZM", "OKTA", "LULU", "ROP", "TTWO", "PYPL",
    "MNST", "HON", "CSGP", "FSLR", "SIRI", "ARM", "RGEN", "GEHC",
]

# De-duplicate (GEHC appears twice in raw list)
NDX_100_JULY_2024 = list(dict.fromkeys(NDX_100_JULY_2024))


def get_ndx_100_july_2024() -> list[str]:
    return NDX_100_JULY_2024


# ---------------------------------------------------------------------------
# Step 2: Download OHLCV
# ---------------------------------------------------------------------------

def download_ohlcv(tickers: list[str], start: str = STUDY_START, end: str = STUDY_END) -> pd.DataFrame:
    """Download daily OHLCV for *tickers* from Yahoo Finance.

    Returns a long-form DataFrame with MultiIndex (Date, Ticker) and columns
    Open / High / Low / Close / Volume.  Tickers with more than 20 % missing
    trading days are dropped and reported to stderr.
    """
    warnings.filterwarnings("ignore", category=FutureWarning)

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    # yfinance ≥0.2 returns MultiIndex columns (field, ticker) when
    # group_by="ticker" is NOT set; with group_by="ticker" it returns
    # (ticker, field).  Normalise to long form.
    if isinstance(raw.columns, pd.MultiIndex):
        # Stack the ticker level regardless of column order.
        # Try (Price, Ticker) ordering first (default in yfinance 0.2+)
        if raw.columns.names[0] in ("Price", None) or raw.columns.names[1] == "Ticker":
            df = raw.stack(level=1, future_stack=True)
        else:
            df = raw.stack(level=0, future_stack=True)
        df.index.names = ["Date", "Ticker"]
    else:
        # Single ticker: create the Ticker level manually
        raw["Ticker"] = tickers[0]
        df = raw.reset_index().set_index(["Date", "Ticker"])

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df[df["Close"].notna() & (df["Volume"] > 0)]

    unique_dates = df.index.get_level_values("Date").unique()
    threshold = int(0.80 * len(unique_dates))

    valid_counts = df.groupby(level="Ticker")["Close"].count()
    dropped = valid_counts[valid_counts < threshold].index.tolist()
    if dropped:
        print(f"  WARNING: dropping {len(dropped)} ticker(s) with >20% missing days: "
              f"{', '.join(sorted(dropped))}", file=sys.stderr)

    valid_tickers = valid_counts[valid_counts >= threshold].index.tolist()
    df = df[df.index.get_level_values("Ticker").isin(valid_tickers)]
    return df


# ---------------------------------------------------------------------------
# Step 3: Compute liquidity metrics
# ---------------------------------------------------------------------------

def _corwin_schultz_spread(gdf: pd.DataFrame) -> float:
    """Corwin-Schultz (2012) high-low spread estimator.

    Returns the mean of positive spread estimates across all consecutive
    day-pairs.  Falls back to 1/avg_dollar_volume if fewer than 10 valid
    estimates survive.
    """
    H = gdf["High"].values.astype(float)
    L = gdf["Low"].values.astype(float)
    n = len(gdf)

    k = 3.0 - 2.0 * np.sqrt(2.0)
    spreads: list[float] = []

    for t in range(n - 1):
        # Guard against bad data (H < L or H/L = 0)
        if H[t] <= 0 or L[t] <= 0 or H[t + 1] <= 0 or L[t + 1] <= 0:
            continue
        if H[t] < L[t] or H[t + 1] < L[t + 1]:
            continue

        beta = (np.log(H[t] / L[t])) ** 2 + (np.log(H[t + 1] / L[t + 1])) ** 2
        gamma = (np.log(max(H[t], H[t + 1]) / min(L[t], L[t + 1]))) ** 2

        beta_term = np.sqrt(2.0 * beta) - np.sqrt(beta)
        alpha_sq_arg = gamma / k
        if alpha_sq_arg < 0:
            continue

        alpha = beta_term / k - np.sqrt(alpha_sq_arg)
        spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))

        if spread > 0:
            spreads.append(spread)

    if len(spreads) >= 10:
        return float(np.mean(spreads))

    # Fallback: proxy with inverse dollar volume
    dv = float((gdf["Close"] * gdf["Volume"]).mean())
    return (1.0 / dv) if dv > 0 else float("nan")


def compute_liquidity_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per ticker with four liquidity metric columns."""
    rows: list[dict] = []
    for ticker, gdf in df.groupby(level="Ticker"):
        gdf = gdf.droplevel("Ticker").sort_index()

        avg_vol = float(gdf["Volume"].mean())
        avg_dv  = float((gdf["Close"] * gdf["Volume"]).mean())
        avg_rng = float(((gdf["High"] - gdf["Low"]) / gdf["Close"]).mean())
        cs      = _corwin_schultz_spread(gdf)

        rows.append({
            "Ticker":                 ticker,
            "avg_volume":             avg_vol,
            "avg_dollar_volume":      avg_dv,
            "avg_intraday_range_pct": avg_rng,
            "cs_spread":              cs,
        })

    metrics = pd.DataFrame(rows).set_index("Ticker")
    # Drop any ticker whose spread estimate is NaN
    metrics = metrics.dropna(subset=["cs_spread"])
    return metrics


# ---------------------------------------------------------------------------
# Step 4: Rank and normalise
# ---------------------------------------------------------------------------

def rank_and_normalize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add four 0–1 sub-scores and a composite score to *metrics*."""
    df = metrics.copy()
    n  = len(df)

    # Higher = more liquid → ascending rank → higher score
    df["score_volume"] = df["avg_volume"].rank(ascending=True,  method="average") / n
    df["score_dv"]     = df["avg_dollar_volume"].rank(ascending=True,  method="average") / n
    df["score_range"]  = df["avg_intraday_range_pct"].rank(ascending=True,  method="average") / n
    # Lower spread = more liquid → descending rank → higher score
    df["score_spread"] = df["cs_spread"].rank(ascending=False, method="average") / n

    df["composite"] = df[["score_volume", "score_dv", "score_range", "score_spread"]].mean(axis=1)
    return df.sort_values("composite", ascending=False)


# ---------------------------------------------------------------------------
# Step 5: Select stocks at target percentiles
# ---------------------------------------------------------------------------

def select_percentile_stocks(ranked: pd.DataFrame) -> list[dict]:
    """Return 5 dicts, one per target percentile.

    We first compute the actual composite-score value at each target percentile
    of the distribution (via np.percentile), then pick the stock whose score is
    closest to that threshold.  This ensures the 100th-percentile stock is
    always the most liquid, the 20th-percentile is always the least liquid of
    the five, etc. — regardless of the absolute score range.
    """
    scores = ranked["composite"].values
    # Actual score thresholds at the 20th, 40th, 60th, 80th, 100th percentile
    # of the composite score distribution.
    thresholds = np.percentile(scores, [p * 100 for p in TARGET_PERCENTILES])

    selected: list[dict] = []
    used: set[str] = set()

    for p, threshold in zip(TARGET_PERCENTILES, thresholds):
        distances = (ranked["composite"] - threshold).abs()
        # Skip already-selected tickers so we always get five distinct stocks.
        candidates = distances[~distances.index.isin(used)]
        ticker = candidates.idxmin()
        used.add(ticker)
        row = ranked.loc[ticker]
        selected.append({
            "ticker":             ticker,
            "target_percentile":  f"{int(p * 100)}th",
            "composite":          round(float(row["composite"]),    4),
            "score_volume":       round(float(row["score_volume"]), 4),
            "score_dv":           round(float(row["score_dv"]),     4),
            "score_range":        round(float(row["score_range"]),  4),
            "score_spread":       round(float(row["score_spread"]), 4),
            "avg_volume_M":       round(float(row["avg_volume"]) / 1e6, 2),
            "avg_dollar_volume_B":round(float(row["avg_dollar_volume"]) / 1e9, 3),
            "avg_intraday_range_pct": round(float(row["avg_intraday_range_pct"]) * 100, 3),
            "cs_spread_bps":      round(float(row["cs_spread"]) * 10_000, 2),
            "percentile_threshold": round(float(threshold), 4),
        })

    return selected


# ---------------------------------------------------------------------------
# Step 6: Print results
# ---------------------------------------------------------------------------

def print_results_table(ranked: pd.DataFrame, selected: list[dict]) -> None:
    """Print the full ranking and the five selected stocks."""
    cols = ["composite", "score_volume", "score_dv", "score_range", "score_spread"]
    display = ranked[cols].copy()
    display.index.name = "Ticker"
    for c in cols:
        display[c] = display[c].map("{:.4f}".format)

    print("\n" + "=" * 72)
    print("FULL NASDAQ-100 LIQUIDITY RANKING  (Jul 1 – Dec 31, 2024)")
    print("=" * 72)
    print(f"{'Rank':<5}{'Ticker':<8}{'Composite':<12}{'Vol':>8}{'DolVol':>8}"
          f"{'Range':>8}{'Spread':>8}")
    print("-" * 72)
    for rank, (ticker, row) in enumerate(display.iterrows(), start=1):
        print(f"{rank:<5}{ticker:<8}{row['composite']:<12}"
              f"{row['score_volume']:>8}{row['score_dv']:>8}"
              f"{row['score_range']:>8}{row['score_spread']:>8}")

    print("\n" + "=" * 72)
    print("SELECTED STOCKS  (one per liquidity quintile)")
    print("=" * 72)
    header = (f"{'Ticker':<8}{'Pct':<7}{'Composite':<12}"
              f"{'Vol(M/d)':<11}{'DV(B/d)':<10}"
              f"{'Range%':<9}{'CS-Sprd(bps)':<14}  Why selected")
    print(header)
    print("-" * 72)
    for s in selected:
        why = (f"Composite {s['composite']:.4f} ≈ {s['target_percentile']}-pct threshold "
               f"({s['percentile_threshold']:.4f})")
        print(f"{s['ticker']:<8}{s['target_percentile']:<7}{s['composite']:<12.4f}"
              f"{s['avg_volume_M']:<11.2f}{s['avg_dollar_volume_B']:<10.3f}"
              f"{s['avg_intraday_range_pct']:<9.3f}{s['cs_spread_bps']:<14.2f}  {why}")

    print("\n" + "-" * 72)
    print("NVDA →  fixed 6th instrument (high-volume reference, added outside the")
    print("         quintile selection; processed under the same MBP-10 pipeline).")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Step 7: Save results
# ---------------------------------------------------------------------------

def save_results(ranked: pd.DataFrame, selected: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked.reset_index().to_csv(OUT_DIR / "stock_scores.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT_DIR / "selected_stocks.csv", index=False)
    print(f"Results saved to  {OUT_DIR}/")
    print(f"  stock_scores.csv     — full ranking of {len(ranked)} stocks")
    print(f"  selected_stocks.csv  — the 5 selected stocks + rationale")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("STOCK SELECTION PIPELINE  —  Bachelor Thesis")
    print("Study window: Jul 1, 2024 – Dec 31, 2024  (~126 trading days)")
    print("=" * 72)

    print("\nStep 1  Loading Nasdaq-100 constituents (July 2024)…")
    tickers = get_ndx_100_july_2024()
    print(f"         {len(tickers)} tickers loaded.")

    print("\nStep 2  Downloading daily OHLCV via yfinance…")
    ohlcv = download_ohlcv(tickers)
    n_tickers = ohlcv.index.get_level_values("Ticker").nunique()
    n_days    = ohlcv.index.get_level_values("Date").nunique()
    print(f"         {n_tickers} tickers × {n_days} trading days downloaded.")

    print("\nStep 3  Computing liquidity metrics (Corwin-Schultz spread)…")
    metrics = compute_liquidity_metrics(ohlcv)
    print(f"         Metrics computed for {len(metrics)} stocks.")

    print("\nStep 4  Ranking and normalising sub-scores…")
    ranked = rank_and_normalize(metrics)

    print("\nStep 5  Selecting stocks at 20/40/60/80/100th percentile…")
    selected = select_percentile_stocks(ranked)

    print_results_table(ranked, selected)
    save_results(ranked, selected)


if __name__ == "__main__":
    main()
