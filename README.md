# tda-market-crashes

A topological signal for financial market stress — persistent homology and persistence landscapes of index returns.

[![Tests](https://github.com/khshalnuaimi/tda-market-crashes/actions/workflows/tests.yml/badge.svg)](https://github.com/khshalnuaimi/tda-market-crashes/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

## Overview

Episodes of market stress coincide with a change in the joint dynamics of asset returns: correlations tighten, volatility regimes shift, and the geometry of recent return vectors deforms. Topological data analysis (TDA) measures that deformation directly. Treat a sliding window of daily returns across several indices as a point cloud in a few-dimensional space, then track how the shape of that cloud changes over time.

The shape is captured by *persistent homology*, which records the multi-scale loops and connected components of the point cloud as a persistence diagram. To turn each diagram into a single number that can be plotted against time, the diagram is converted to a *persistence landscape* (Bubenik, 2015) and reduced to its L^p norm. Gidea & Katz (2018) report that this "topological norm" rises around the 2000 and 2008 crashes. On the longer public sample used here, the norm spikes sharply (7–10x its median) during all three major dislocations. The norm is high during these market-stress episodes, but its peak **lags** crash onset in every episode (see the table in [Results](#results)). It is best read as an exploratory measure of regime stress, not a dependable early-warning indicator.

This repository implements the landscape-norm signal introduced by Gidea & Katz (2018) in Python and applies it to public US equity-index data through the 2020 COVID crash, which postdates the original paper. It is educational and research code, not investment advice.

## Method

The pipeline turns prices into a topological time series in five steps, following Gidea & Katz (2018).

1. **Log returns.** Take daily adjusted-close prices for four US indices and compute log returns `r_t = ln(P_t / P_{t-1})`, giving a multivariate series in `R^4` (one coordinate per index).
2. **Sliding-window point clouds.** A window of `w` consecutive days (default `w = 50`) forms a point cloud of `w` points in `R^4`: each point is one day's vector of returns. The window slides forward one day at a time, producing one cloud per trading day.
3. **Persistent homology.** Compute the Vietoris-Rips persistent homology of each cloud, yielding persistence diagrams in dimension 0 (connected components, `H0`) and dimension 1 (loops, `H1`). Ripser.py (Tralie et al., 2018) performs this computation. The point clouds, landscapes and norms are implemented here.
4. **Persistence landscape + L^p norm.** Convert each diagram to a persistence landscape and take its L^p norm (default L2). For a birth-death pair `(b, d)`, the tent function is

   ```
   Λ(t) = max(0, min(t - b, d - t)),
   ```

   a triangle peaking at height `(d - b) / 2` over the midpoint. Landscape layer `λ_k(t)` is the k-th largest tent value at `t` (so `λ_1` is the pointwise maximum). The L^p norm is

   ```
   ||λ||_p = ( Σ_k ∫ |λ_k(t)|^p dt )^(1/p),
   ```

   computed by sampling each layer on a shared grid and integrating by the trapezoidal rule.
5. **Stress signal.** Plot the norm against time. Gidea & Katz report that this norm spikes around major crashes as persistent loops grow and the return geometry destabilises. Whether the spike *leads* or *lags* onset is the empirical question the [Results](#results) examine — on this longer sample the peak lags, so the norm reads as a stress marker rather than a precursor.

The norm of the `H1` (loop) landscape is the signal Gidea & Katz emphasise; `H0` and the choice of `p` are configurable.

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# core library (numpy, pandas, scipy, ripser, persim)
uv sync

# add the data extra (yfinance, pyarrow) to fetch prices,
# and the viz extra (matplotlib) to render the study figures
uv sync --extra data --extra viz

# development tools (pytest, ruff, mypy)
uv sync --extra dev
```

## Quickstart

```python
from tda_crashes import (
    DEFAULT_TICKERS,
    fetch_prices,
    log_returns,
    topological_norm_series,
)

# Public Yahoo Finance data for the four indices (cached under data/).
prices = fetch_prices(DEFAULT_TICKERS, start="2005-01-01", end="2010-12-31")
returns = log_returns(prices)

# L2 norm of the H1 persistence landscape over a 50-day sliding window.
result = topological_norm_series(returns, window=50, p=2.0, homology_dim=1)

norms = result.norms          # pandas Series indexed by each window's last day
print(norms.idxmax())         # the date of the largest topological signal
```

## The study

`examples/run_study.py` runs the full pipeline on four major US equity indices, fetched as daily adjusted close from public Yahoo Finance data and cached locally:

| Index | Ticker |
| --- | --- |
| S&P 500 | `^GSPC` |
| Dow Jones Industrial Average | `^DJI` |
| NASDAQ Composite | `^IXIC` |
| Russell 2000 | `^RUT` |

It marks three well-documented crash episodes against the topological-norm series:

- **2000 dot-com peak** (~March 2000)
- **2008 global financial crisis** (Lehman, September 2008)
- **2020 COVID-19 crash** (late February 2020) — the extension beyond Gidea & Katz (2018), whose study predates it

Run it with:

```bash
uv run --extra data --extra viz python examples/run_study.py \
    --start 1995-01-01 --end 2024-12-31 --window 50 --p 2
```

Add `--diagram-event "COVID-19 crash"` or `--diagram-event "Dot-com peak"` to
select the sample diagram. The default is `"Lehman / GFC"`. Only the diagram
changes. The script reports when it falls back to the midpoint or the first
complete window. The diagram title shows the actual end date.

The script writes a norm-vs-time plot (with crash annotations) and a sample persistence diagram to `examples/outputs/`, and prints the peak norm in a window around each crash onset.

## Results

The figures and numbers below come from one real run of `examples/run_study.py` with its defaults — daily adjusted close for `^GSPC`, `^DJI`, `^IXIC`, `^RUT` from Yahoo Finance over **1995-01-03 to 2024-12-30** (7,551 trading days → 7,550 log-return rows), a **50-day** sliding window, the **L2** norm of the **H1** (loop) persistence landscape. The repository ships no precomputed numbers; rerun the study to regenerate everything.

![L2 norm of the H1 persistence landscape, 1995-2024, with the dot-com, GFC, and COVID crash onsets annotated](docs/assets/topological_norm.png)

The H1 landscape norm sits at a low, noisy baseline (median ≈ 2.9e-5) most of the time and rises sharply — 7-10x median — into all three major equity dislocations. Each crash period contains one of the largest topological spikes in the 30-year series. Spikes similar in height to the 2008 spike also appear in late 1998 and 2001, which this study does not examine. As a *precursor*, the evidence here is weak. Locating the norm's peak within ±90 calendar days of each onset, the peak **lags** onset in all three episodes:

| Episode | Onset (used) | Norm peak | Size | Peak timing |
|---|---|---|---|---|
| Dot-com | 2000-03-10 | 2000-03-14 | 9.9x median | **lags by 4 days** |
| Lehman / GFC | 2008-09-15 | 2008-11-04 | 7.1x median | **lags by 50 days** |
| COVID-19 | 2020-02-20 | 2020-04-30 | 8.7x median | **lags by 70 days** |

The norm's *baseline* is elevated for parts of the run-ups (above median through Jan-Feb 2000, and a ≈ 4.8x reading in late August 2008 before dipping and re-peaking in November), so there is some pre-onset structure. But the *peak* — the reading an observer would actually flag — consistently arrives at or after onset, and for the abrupt COVID sell-off the norm stays below median through onset and only spikes during the recovery. Exact timing also depends on how the onset date is defined (drawdown start vs. trough), which the table makes explicit.

The topological norm is high during these three market-stress episodes, reproducing the elevated readings reported by Gidea & Katz (2018). On this sample, however, it does not provide a reliable lead over crash onset. This study checks only when the norm peaks. Gidea & Katz support their early-warning claim with a rise in the low-frequency spectral density of the norm over the 250 trading days before the 2000 and 2008 crashes. That analysis is not implemented here. Treat it as an exploratory regime-stress measure, not an early-warning indicator.

![A single-window persistence diagram (H0 and H1) for the window ending 2008-09-15, near the GFC onset](docs/assets/sample_diagram.png)

The persistence diagram above is the window ending **2008-09-15** (Lehman day). The H0 (component) points stack along `birth = 0`, since every point is its own component at scale zero; the ~8 H1 (loop) points sit above the diagonal with finite persistence — these are the loops in the return point cloud whose total landscape mass the norm summarises.

## References

- Gidea, M., & Katz, Y. A. (2018). Topological data analysis of financial time series: Landscapes of crashes. *Physica A: Statistical Mechanics and its Applications*, 491, 820–834. https://doi.org/10.1016/j.physa.2017.09.028
- Bubenik, P. (2015). Statistical topological data analysis using persistence landscapes. *Journal of Machine Learning Research*, 16(3), 77–102. https://jmlr.org/papers/v16/bubenik15a.html
- Tralie, C., Saul, N., & Bar-On, R. (2018). Ripser.py: A lean persistent homology library for Python. *Journal of Open Source Software*, 3(29), 925. https://doi.org/10.21105/joss.00925
- Saul, N., & Tralie, C. (2019). Scikit-TDA: Topological data analysis for Python (persim). Zenodo. https://doi.org/10.5281/zenodo.2533369

## Citation

If you use this software, please cite it via [`CITATION.cff`](CITATION.cff), and cite Gidea & Katz (2018) as the origin of the method.

## License

MIT, © 2026 Khaled Alnuaimi. See [LICENSE](LICENSE). Prices come from Yahoo Finance through yfinance and are not included in this repository. The MIT License covers only the code. Use of the data is subject to Yahoo's terms. yfinance is not affiliated with Yahoo.

Educational and research code that reproduces a published method on public market data. Not investment advice.
