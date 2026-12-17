# QRT Data Challenge 2026 — Allocation return sign prediction

End-to-end, reproducible pipeline for the [QRT Data Challenge 2026](https://challengedata.ens.fr/) (ENS Challenge Data,
challenge 167): predict the sign of the next-day return of 278 investment allocations traded on four Asian markets
(Tokyo, Hong Kong, Seoul, Shanghai), from their 20 previous daily returns and signed volumes.

| | |
|---|---|
| **Final result** | **13th / 2,078** participants, private leaderboard accuracy **0.8580** (final submission v59, `out/submission_v59.csv`) |
| Public leaderboard | v59 0.8144 · v51 0.8166 · v47 baseline 0.8156 (differences within the ≈ 0.003 public-leaderboard noise) |
| Pipeline | raw challenge CSVs + free public market data → submission, one command per stage |
| Reproducibility | bit-exact non-regression test; every member prediction regenerated from downloaded data |
| Overfitting control | no hyperparameter chosen on the public leaderboard; pre-registered internal validation ([docs/validation.md](docs/validation.md)) |

## Approach

The solution combines two sources of information.

**1. Calendar reconstruction.** Test windows are anonymised, but they are sampled every 21 trading days of the union
calendar of the four exchanges. Matching the published returns against exchange holiday calendars recovers the real
date of each of the 120 test windows (2016-01 → 2025-08). Two consequences follow:

- *Visible rows (58 % of the test).* When a market was closed `h ≥ 1` days between two windows, the target return of
  window *k* reappears in window *k+1* at position `RET_{21−h}`, as a late, slightly revised version. These rows are
  predicted by `sign(z(leak) + c · z(model))`, with `c ∈ [0.1, 0.4]` per market calibrated on the 2006-2015 training set.
- *Training data inside the test.* Every window publishes 20 days of returns, so each market has ≈ 2,200 *known*
  test-period days per allocation to learn from.

**2. Allocation replication (invisible rows, 42 %).** An allocation is a portfolio of stocks of its market, so its
return is a linear function of stock returns with slowly varying weights.

- *Weekly allocations (254).* Local ridge regression on daily stock returns with a two-sided exponential kernel in
  time (τ = 60 trading days, target day left out) and an adaptive prior from a long-horizon fit (τ = 500), on
  point-in-time universes: top-N by traded value, liquidity thresholds, KOSPI 200 and CSI 300 historical
  constituents. Several universes per market are averaged with equal weights. Since v51, Tokyo universes admit
  recent IPOs from their first trading day: v47 kept only stocks with more than 250 quotes over the whole sample, a
  look-ahead filter that silently dropped every listing of the last year (lead 13 in
  [docs/validation.md](docs/validation.md)). Since v52, the Tokyo point-in-time universes are no longer restricted to
  a static pool chosen on 2016-2025 traded value (lead 14), and since v59 the Hong Kong pooled daily model no longer
  pre-selects stocks by their 2016-2025 presence (lead 20).
- *Daily allocations (24).* These behave like QRT signal portfolios (cumulative return / volatility, neutralised
  against a static PCA). They are replicated with a library of such neutralised signal portfolios, each allocation's
  own template, and a pooled per-stock multiplier model.

Market data is free: Yahoo Finance (Tokyo, Hong Kong), baostock (China A-shares, delisted included) and
FinanceData/marcap (KRX, delisted included).

## Results

Internal lag-0 accuracy of v59: on test window dates, the published `RET_1` value serves as a label, with the same
missing-data structure as the invisible targets. Standard errors come from a bootstrap over days.

| | Tokyo | Hong Kong | Korea | Shanghai |
|---|---|---|---|---|
| Weekly allocations | 0.752 | 0.744 | 0.764 | 0.809 |
| Daily allocations | 0.766 | 0.801 | 0.801 | 0.871 |

Bootstrap standard errors: ≈ 0.008-0.014 (weekly), ≈ 0.02 (daily). v47: Tokyo weekly 0.747, daily 0.772; Hong Kong daily 0.791.
Lead 14 was adopted mainly on lag-1 confirmation days (see [docs/validation.md](docs/validation.md)).

## Quick start

Requires Python ≥ 3.11.

```bash
pip install -r requirements.txt
# put X_train.csv, y_train.csv, X_test.csv (challenge download) in data/challenge/
python -m qrt167 prepare            # 15 s  — CSVs -> work/tensor.npz, known-day series
python -m qrt167 test-a             # 3 s   — shipped member predictions -> reference submission, bit-exact
python -m qrt167 download           # ~2 h  — market data into data/cache/ (resumable; re-run to retry failures)
python -m qrt167 ext                # ~3 min — caches -> data/ext/ files read by the models
python -m qrt167 members --jobs 1 --config configs/v59.json   # ~3 h — 33 jobs -> members/ (one file per member, resumable)
python -m qrt167 build --config configs/v59.json --tag v59     # 3 s  — members -> out/submission_v59.csv
python -m qrt167 eval-lag0 --config configs/v59.json           # 10 s — internal accuracy of every ensemble and member
```

Without `--config`, the commands use `configs/v47.json` and `build` writes `out/submission_e2e.csv` (the v47
baseline). Timings were measured on a 12-core laptop with 7 GB of RAM. Peak memory is ≈ 1.3-2 GB per job; scale `--jobs` with
available RAM. Replication jobs write checkpoints, so an interrupted run resumes where it stopped (same result).

`test-a` rebuilds the original research submission from the member predictions shipped in `legacy/`, and checks its
MD5 (`9e456701e9ed3dadd364641c5438eb31`). It validates the data preparation, the calendar logic and the ensembling
code, independently of any download.

## Repository layout

```
configs/v59.json     final recipe (private leaderboard 0.8580): v51 + leads 14 and 20
configs/v51.json     v47 + Tokyo universes without the look-ahead quote-count filter
configs/v47.json     baseline recipe: paths, member jobs, three-stage ensemble (weekly -> daily -> signal)
qrt167/
  data.py            CSVs -> date x allocation x lag tensor
  calendar.py        real window dates, known-day series, target day of each test row
  kernel.py          two-sided kernel ridge, leave-one-day-out, adaptive prior
  markets.py         market data loaders, factor libraries (cross-sectional alphas, aligned PCA factors)
  universes.py       point-in-time stock universes per market
  members.py         parametrised replication member (all four markets) and parallel job runner
  daily.py           daily and weekly "signal" allocation models
  ensemble.py        member combination and visible / invisible decision rule -> submission
  evaluate.py        lag-0 evaluation with bootstrap standard errors
  legacy.py          import of shipped member predictions (non-regression test)
  download/          JPX / HKEX security lists, Yahoo, baostock, marcap downloaders
artifacts/           calendar reconstruction outputs (window dates, test-row categories, target days)
data/ext/            small shipped inputs: KOSPI 200 point-in-time membership, CSI 300/500 constituents, factor libraries
legacy/              member predictions of the reference submission (for test-a)
docs/validation.md   validation protocol and the improvements that were tested and rejected
```

## Design choices

- **One config, no environment variables.** A config file (`configs/v59.json`) holds the complete recipe. Each member writes its own
  output file, so parallel jobs need no locking.
- **Leave-one-day-out everywhere.** The target day never enters its own fit, so internal accuracies are honest
  out-of-sample estimates.
- **Equal-weight ensembles.** Weights are not estimated; this is consistent with the forecast-combination literature
  (the "forecast combination puzzle").
- **Graceful degradation.** If a data source is unavailable, `build` combines the members that exist. A market left
  with no member falls back to the sign of the leak (visible rows) and to the allocation's mean training sign
  (invisible rows).

## Limitations

- Yahoo Finance revises adjusted prices and drops delisted tickers. A fresh download reproduces Korea and China members
  exactly, and Tokyo and Hong Kong members closely (93-99 % sign agreement), but not bit for bit. Tokyo and Hong Kong
  universes also miss delisted stocks (survivorship). For Hong Kong, a full history including delisted stocks (the
  public Webb-site database) was tested and brought no gain (lead 12); no free equivalent was found for Tokyo.
- The Tokyo signal stage (2 allocations) still uses the v47 Tokyo members: switching it to the v59 members was tested
  and brought no gain (lead 19).
- `artifacts/` comes from the exploratory phase; the scripts that reconstructed the calendar are not included.

## Data

Challenge data belongs to QRT / ENS Challenge Data and is not redistributed here. Market data is downloaded from public
sources by `python -m qrt167 download`, subject to each provider's terms. `data/ext/` ships small derived inputs:
KOSPI 200 membership rebuilt from KRX review announcements, CSI 300/500 constituents from baostock, factor libraries,
and index returns from the Kaggle *Stock Exchange Data* dataset.
