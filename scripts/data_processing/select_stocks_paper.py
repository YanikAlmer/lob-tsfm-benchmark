"""select_stocks_paper.py — Stock selection replicating the paper's exact methodology.

Paper: Lucchese, Pakkanen & Veraart, "The limit order book as a feature space"
       (IIF 2024 / arXiv 2211.13777)

Two changes from select_stocks.py that bring it in line with the paper:

  1. Normalization: (rank − 1) / (N − 1)
     → top stock = exactly 1.0, bottom = exactly 0.0
     Original used rank / N: top = 1.0, bottom ≈ 0.01 (not [0, 1] symmetric)

  2. Decile selection: 10 stocks at 10th/20th/…/100th percentile
     Original picked 5 at quintiles (20th/40th/60th/80th/100th), missing the
     illiquid tail the paper captures at the 10th percentile.

  Everything else is identical to select_stocks.py:
  - Same NDX-100 universe (Jul 1, 2024)
  - Same four daily OHLCV proxies for the paper's tick-level metrics:
      paper: Updates         → proxy: avg_dollar_volume
      paper: Trades          → proxy: avg_volume
      paper: Price Changes   → proxy: avg_intraday_range_pct  (H−L / Close)
      paper: Spread          → proxy: Corwin-Schultz (2012) H-L estimator
  - Same composite = mean of four normalised sub-scores
  - Same nearest-threshold stock picking logic

  NOTE ON PROXIES: The paper computes all four metrics from tick-level LOB data.
  Downloading MBP-10 for the full NDX-100 universe to replicate this exactly
  is cost-prohibitive, so daily OHLCV from Yahoo Finance is used instead.
  The CS estimator overestimates spread for highly volatile stocks (e.g. NVDA)
  because it conflates large intraday price swings with transaction costs.
  Document this limitation explicitly in the thesis.

Usage:
    python scripts/select_stocks_paper.py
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

# CHANGED from select_stocks.py: 10 deciles instead of 5 quintiles
TARGET_PERCENTILES = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "results" / "stock_selection_paper"

# ---------------------------------------------------------------------------
# Step 1: Nasdaq-100 constituents as of July 1, 2024
# ---------------------------------------------------------------------------
# Same list as select_stocks.py. 98 unique tickers after dedup; the NDX-100
# officially lists 101 securities (GOOGL + GOOG count as two) representing
# 100 distinct companies, so the effective ranking universe is ~98 companies.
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
NDX_100_JULY_2024 = list(dict.fromkeys(NDX_100_JULY_2024))  # remove duplicate GEHC


# ---------------------------------------------------------------------------
# Step 2: Download OHLCV  (unchanged from select_stocks.py)
# ---------------------------------------------------------------------------

def download_ohlcv(tickers: list[str], start: str = STUDY_START, end: str = STUDY_END) -> pd.DataFrame:
    """Download daily OHLCV for *tickers* from Yahoo Finance."""
    warnings.filterwarnings("ignore", category=FutureWarning)

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    if isinstance(raw.columns, pd.MultiIndex):
        if raw.columns.names[0] in ("Price", None) or raw.columns.names[1] == "Ticker":
            df = raw.stack(level=1, future_stack=True)
        else:
            df = raw.stack(level=0, future_stack=True)
        df.index.names = ["Date", "Ticker"]
    else:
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
    return df[df.index.get_level_values("Ticker").isin(valid_tickers)]


# ---------------------------------------------------------------------------
# Step 3: Compute liquidity metrics  (unchanged from select_stocks.py)
# ---------------------------------------------------------------------------

def _corwin_schultz_spread(gdf: pd.DataFrame) -> float:
    """Corwin-Schultz (2012) high-low spread estimator."""
    H = gdf["High"].values.astype(float)
    L = gdf["Low"].values.astype(float)
    k = 3.0 - 2.0 * np.sqrt(2.0)
    spreads: list[float] = []

    for t in range(len(gdf) - 1):
        if H[t] <= 0 or L[t] <= 0 or H[t+1] <= 0 or L[t+1] <= 0:
            continue
        if H[t] < L[t] or H[t+1] < L[t+1]:
            continue

        beta = (np.log(H[t] / L[t]))**2 + (np.log(H[t+1] / L[t+1]))**2
        gamma = (np.log(max(H[t], H[t+1]) / min(L[t], L[t+1])))**2
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))

        if spread > 0:
            spreads.append(spread)

    if len(spreads) >= 10:
        return float(np.mean(spreads))

    dv = float((gdf["Close"] * gdf["Volume"]).mean())
    return (1.0 / dv) if dv > 0 else float("nan")


def compute_liquidity_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per ticker with the paper's four metric columns (as daily proxies)."""
    rows: list[dict] = []
    for ticker, gdf in df.groupby(level="Ticker"):
        gdf = gdf.droplevel("Ticker").sort_index()
        rows.append({
            "Ticker":        ticker,
            "updates":       float((gdf["Close"] * gdf["Volume"]).mean()),        # proxy: avg dollar volume
            "trades":        float(gdf["Volume"].mean()),                          # proxy: avg share volume
            "price_changes": float(((gdf["High"] - gdf["Low"]) / gdf["Close"]).mean()),  # proxy: avg intraday range
            "spread":        _corwin_schultz_spread(gdf),                          # Corwin-Schultz estimator
        })

    metrics = pd.DataFrame(rows).set_index("Ticker")
    return metrics.dropna(subset=["spread"])


# ---------------------------------------------------------------------------
# Step 4: Rank and normalise  — CHANGED to (rank − 1) / (N − 1)
# ---------------------------------------------------------------------------

def rank_and_normalize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add four [0, 1] sub-scores and a composite score.

    CHANGED from select_stocks.py:
      Original : score = rank / N          → [1/N, 1.0]  (bottom ≠ 0)
      Paper    : score = (rank − 1) / (N − 1) → [0.0, 1.0]  (exact bounds)
    """
    df = metrics.copy()
    n  = len(df)

    def norm(series: pd.Series, ascending: bool) -> pd.Series:
        r = series.rank(ascending=ascending, method="average")
        return (r - 1) / (n - 1)   # paper formula: maps [1..N] → [0..1]

    df["score_updates"]       = norm(df["updates"],       ascending=True)
    df["score_trades"]        = norm(df["trades"],        ascending=True)
    df["score_price_changes"] = norm(df["price_changes"], ascending=True)
    df["score_spread"]        = norm(df["spread"],        ascending=False)  # lower spread = more liquid

    df["composite"] = df[["score_updates", "score_trades",
                           "score_price_changes", "score_spread"]].mean(axis=1)
    return df.sort_values("composite", ascending=False)


# ---------------------------------------------------------------------------
# Step 5: Select stocks at target deciles  — CHANGED to 10 deciles
# ---------------------------------------------------------------------------

def select_decile_stocks(ranked: pd.DataFrame) -> list[dict]:
    """Return one stock per decile (10 total), matching the paper's selection table."""
    scores     = ranked["composite"].values
    thresholds = np.percentile(scores, [p * 100 for p in TARGET_PERCENTILES])

    selected: list[dict] = []
    used: set[str] = set()

    for p, threshold in zip(TARGET_PERCENTILES, thresholds):
        distances  = (ranked["composite"] - threshold).abs()
        candidates = distances[~distances.index.isin(used)]
        ticker     = candidates.idxmin()
        used.add(ticker)
        row = ranked.loc[ticker]
        selected.append({
            "ticker":             ticker,
            "target_percentile":  f"{int(p * 100)}th",
            "composite":          round(float(row["composite"]),            4),
            "score_updates":      round(float(row["score_updates"]),        4),
            "score_trades":       round(float(row["score_trades"]),         4),
            "score_price_changes":round(float(row["score_price_changes"]),  4),
            "score_spread":       round(float(row["score_spread"]),         4),
            "updates_B":          round(float(row["updates"]) / 1e9,        3),
            "trades_M":           round(float(row["trades"]) / 1e6,         2),
            "price_changes_pct":  round(float(row["price_changes"]) * 100,  3),
            "cs_spread_bps":      round(float(row["spread"]) * 10_000,      2),
            "percentile_threshold": round(float(threshold),                  4),
        })

    return selected


# ---------------------------------------------------------------------------
# Step 6: Print results
# ---------------------------------------------------------------------------

def print_results_table(ranked: pd.DataFrame, selected: list[dict]) -> None:
    cols = ["composite", "score_updates", "score_trades", "score_price_changes", "score_spread"]

    print("\n" + "=" * 80)
    print("FULL NASDAQ-100 LIQUIDITY RANKING  (Jul 1 – Dec 31, 2024)")
    print("Normalisation: (rank − 1) / (N − 1)  [paper-exact]")
    print("=" * 80)
    print(f"{'Rank':<5}{'Ticker':<8}{'Composite':<12}"
          f"{'Updates':>10}{'Trades':>10}{'PrChng':>10}{'Spread':>10}")
    print("-" * 80)
    for rank, (ticker, row) in enumerate(ranked[cols].iterrows(), start=1):
        print(f"{rank:<5}{ticker:<8}{row['composite']:<12.4f}"
              f"{row['score_updates']:>10.4f}{row['score_trades']:>10.4f}"
              f"{row['score_price_changes']:>10.4f}{row['score_spread']:>10.4f}")

    print("\n" + "=" * 80)
    print("SELECTED STOCKS  (one per decile, paper-exact methodology)")
    print("=" * 80)
    print(f"{'Ticker':<8}{'Pct':<6}{'Comp':<10}"
          f"{'DV(B/d)':<10}{'Vol(M/d)':<10}"
          f"{'Range%':<9}{'CS-Sprd(bps)':<14}  Why selected")
    print("-" * 80)
    for s in selected:
        why = (f"Composite {s['composite']:.4f} ≈ {s['target_percentile']}-pct "
               f"threshold ({s['percentile_threshold']:.4f})")
        print(f"{s['ticker']:<8}{s['target_percentile']:<6}{s['composite']:<10.4f}"
              f"{s['updates_B']:<10.3f}{s['trades_M']:<10.2f}"
              f"{s['price_changes_pct']:<9.3f}{s['cs_spread_bps']:<14.2f}  {why}")
    print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Step 7: Save results
# ---------------------------------------------------------------------------

def save_results(ranked: pd.DataFrame, selected: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked.reset_index().to_csv(OUT_DIR / "stock_scores_paper.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT_DIR / "selected_stocks_paper.csv", index=False)
    print(f"Results saved to  {OUT_DIR}/")
    print(f"  stock_scores_paper.csv    — full ranking of {len(ranked)} stocks")
    print(f"  selected_stocks_paper.csv — the 10 selected stocks (paper deciles)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("STOCK SELECTION — paper-exact methodology  (arXiv 2211.13777)")
    print("Study window : Jul 1, 2024 – Dec 31, 2024  (~126 trading days)")
    print("Normalisation: (rank − 1) / (N − 1)  |  Deciles: 10th…100th")
    print("=" * 80)

    print("\nStep 1  Loading Nasdaq-100 constituents (July 2024)…")
    tickers = NDX_100_JULY_2024
    print(f"         {len(tickers)} unique tickers.")

    print("\nStep 2  Downloading daily OHLCV via yfinance…")
    ohlcv     = download_ohlcv(tickers)
    n_tickers = ohlcv.index.get_level_values("Ticker").nunique()
    n_days    = ohlcv.index.get_level_values("Date").nunique()
    print(f"         {n_tickers} tickers × {n_days} trading days.")

    print("\nStep 3  Computing liquidity metrics…")
    metrics = compute_liquidity_metrics(ohlcv)
    print(f"         Metrics computed for {len(metrics)} stocks.")

    print("\nStep 4  Ranking and normalising  [(rank − 1) / (N − 1)]…")
    ranked = rank_and_normalize(metrics)

    print("\nStep 5  Selecting stocks at 10th/20th/…/100th percentile…")
    selected = select_decile_stocks(ranked)

    print_results_table(ranked, selected)
    save_results(ranked, selected)


if __name__ == "__main__":
    main()
