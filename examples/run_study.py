"""Run the TDA market-stress study on real US index data.

Fetches daily prices for the four indices, computes the topological-norm
(regime-stress) series, marks the known crash episodes, and saves two figures to
``examples/outputs/``:

* ``topological_norm.png`` -- the L^p landscape norm over time with crash
  annotations.
* ``sample_diagram.png`` -- a persistence diagram for a single window near a
  crash, illustrating what the norm summarises.

Usage
-----
    uv run --extra data --extra viz python examples/run_study.py
    uv run --extra data --extra viz python examples/run_study.py \
        --start 1995-01-01 --end 2024-12-31 --window 50 --p 2

Public Yahoo Finance data only. This is educational/research code reproducing a
published method; it is not investment advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tda_crashes.data import (
    CRASH_EPISODES,
    DEFAULT_TICKERS,
    TICKER_NAMES,
    fetch_prices,
    log_returns,
)
from tda_crashes.homology import persistence_diagrams
from tda_crashes.pipeline import topological_norm_series

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="1995-01-01", help="ISO start date")
    parser.add_argument("--end", default="2024-12-31", help="ISO end date")
    parser.add_argument("--window", type=int, default=50, help="window length (days)")
    parser.add_argument("--p", type=float, default=2.0, help="L^p landscape norm order")
    parser.add_argument(
        "--homology-dim", type=int, default=1, help="homology dimension (1 = loops)"
    )
    parser.add_argument(
        "--diagram-event", choices=tuple(CRASH_EPISODES), default="Lehman / GFC",
        help="Crash to illustrate in the sample diagram (default: %(default)s)",
    )
    return parser.parse_args()


def plot_norm(norms: pd.Series, p: float, window: int, out: Path) -> None:
    """Plot the topological-norm series with crash-onset annotations."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(norms.index, norms.to_numpy(), lw=0.9, color="#1f4e79")
    ax.set_title(
        f"Topological stress signal: L{p:g} norm of the H"
        f"{norms.name.split('H')[-1]} persistence landscape "
        f"(window = {window} days)"
    )
    ax.set_xlabel("date")
    ax.set_ylabel(f"L{p:g} landscape norm")

    for label, date in CRASH_EPISODES.items():
        ts = pd.Timestamp(date)
        if norms.index.min() <= ts <= norms.index.max():
            ax.axvline(ts, color="#c0392b", ls="--", lw=1.0, alpha=0.8)
            ax.annotate(
                label,
                xy=(ts, ax.get_ylim()[1]),
                xytext=(0, -10),
                textcoords="offset points",
                rotation=90,
                va="top",
                ha="right",
                fontsize=8,
                color="#c0392b",
            )

    ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sample_diagram(
    returns: pd.DataFrame, window: int, out: Path, event: str = "Lehman / GFC"
) -> None:
    """Plot a complete window ending as close as possible to the selected event."""
    if not 1 <= window <= len(returns):
        raise ValueError("The sample diagram needs at least one complete window")
    target = pd.Timestamp(CRASH_EPISODES[event])
    if not (returns.index.min() <= target <= returns.index.max()):
        target = returns.index[len(returns) // 2]
        print(f"{event} outside sample. Using the midpoint for the diagram.")
    pos = int(returns.index.get_indexer([target], method="nearest")[0])
    start = max(0, pos - window + 1)
    if pos < window - 1:
        print(f"Insufficient history at {target.date()}. Using the first complete window.")
    cloud = returns.to_numpy()[start : start + window]

    h0, h1 = persistence_diagrams(cloud, maxdim=1)

    fig, ax = plt.subplots(figsize=(6, 6))
    lim = 0.1
    for dgm, color, label in ((h0, "#2c7fb8", "H0"), (h1, "#c0392b", "H1")):
        if dgm.size:
            ax.scatter(dgm[:, 0], dgm[:, 1], s=24, c=color, label=label, alpha=0.8)
            lim = max(lim, float(dgm.max()) * 1.1)
    ax.plot([0, lim], [0, lim], color="grey", lw=0.8, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("birth")
    ax.set_ylabel("death")
    ax.set_title(f"Persistence diagram, window ending {returns.index[start + window - 1].date()}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    """Fetch data, run the pipeline, and save the study figures."""
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {', '.join(TICKER_NAMES[t] for t in DEFAULT_TICKERS)} ...")
    prices = fetch_prices(DEFAULT_TICKERS, start=args.start, end=args.end)
    returns = log_returns(prices)
    print(f"  {len(returns)} trading days, {returns.shape[1]} indices")

    print(f"Computing topological-norm series (window={args.window}, p={args.p}) ...")
    result = topological_norm_series(
        returns, window=args.window, p=args.p, homology_dim=args.homology_dim
    )

    norm_path = OUTPUT_DIR / "topological_norm.png"
    diagram_path = OUTPUT_DIR / "sample_diagram.png"
    plot_norm(result.norms, args.p, args.window, norm_path)
    plot_sample_diagram(returns, args.window, diagram_path, args.diagram_event)

    # Pre- vs post-onset timing. The norm peak within +/- 90 days of each
    # crash onset is located, and we report whether it LEADS (before onset) or
    # LAGS (after) — the honest test of an "early-warning" reading. A leading
    # peak supports a precursor interpretation; a lagging one does not.
    median = float(result.norms.median())
    print(
        "\nNorm peak near each crash onset (+/- 90 calendar days) "
        "— lead (-) / lag (+) in days, and peak size vs the series median:"
    )
    for label, date in CRASH_EPISODES.items():
        ts = pd.Timestamp(date)
        window_mask = (result.norms.index >= ts - pd.Timedelta(days=90)) & (
            result.norms.index <= ts + pd.Timedelta(days=90)
        )
        local = result.norms[window_mask]
        if not len(local):
            print(f"  {label:16s}: outside the requested date range")
            continue
        peak_date = local.idxmax()
        offset_days = (peak_date - ts).days
        timing = "LEADS" if offset_days < 0 else "LAGS "
        ratio = local.max() / median if median > 0 else float("nan")
        print(
            f"  {label:16s}: peak {local.max():.4g} ({ratio:.1f}x median) "
            f"on {peak_date.date()} -> {timing} onset by {abs(offset_days)} days"
        )

    print(f"\nSaved:\n  {norm_path}\n  {diagram_path}")


if __name__ == "__main__":
    main()
