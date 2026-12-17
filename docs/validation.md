# Validation protocol and rejected improvements

The public leaderboard (≈ 16,000 rows) has a standard error of ≈ 0.003 in accuracy, which is larger than most of the
improvements one can hope for at this stage. It was therefore **never used to select anything**. Every candidate
improvement was evaluated internally under a protocol written down *before* the test was run.

## Protocol

- **Internal labels.**
  - *Lag 0:* on the 114-116 test window dates per market, the value published in `RET_1` is the label. These days
    have the same missing-data structure as the invisible targets, and every model leaves the day out of its own fit.
  - *Lag 1:* the day before each window date, used as an independent confirmation set.
  - *Train simulation:* 2006-2015 training data, where the true target and its late versions are both known.
- **Paired comparison.** Candidate and baseline are compared on the same days and allocations. The standard error
  comes from a bootstrap over days, where all allocations of a day are resampled together (1,000 draws).
- **Adoption rule, fixed in advance:**
  - pooled gain ≥ 2 standard errors;
  - positive gain on both halves of the period (2016-2020 and 2021-2025, or both cross-validation directions);
  - positive gain on at least 3 of the 4 markets.
- **No a-posteriori variants.** A rejected idea is not re-tuned and re-tested.

## Results

Gains are accuracy differences versus the production model.

| # | Idea | Evaluation | Gain (s.e.) | Decision |
|---|---|---|---|---|
| 1 | Blend weight `c` as a function of the leak's revision age `h` (noise-variance theory) | train, cross-validated | +0.00002 | rejected |
| 2 | Add the τ = 30 version of every weekly member (equal weights) | lag 0 | +0.0006 (0.0010) | rejected |
| 3 | τ = 30 for high-turnover allocations, τ = 60 otherwise | lag 0 | −0.0008 (0.0010) | rejected |
| 4 | Blend weight `c` per allocation from its replication reliability | visible rows inside the test, cross-validated | +0.0002 / −0.0004 (0.0012) | rejected |
| 5 | SIGNED_VOLUME as a second equation on the holdings (joint returns + volume model) | lag 0, Korea | −0.0156 (0.0048) | rejected |
| 6 | Non-linear leak denoising (LightGBM, MLP) on 1.7 M simulated visible rows | train, cross-validated | +0.0006 / −0.0046 | rejected |
| 7 | Non-synchronous trading correction (Dimson lead/lag market terms) | lag 0, Korea | −0.0011 (0.0012) | rejected |
| 8 | Sparse holdings (elastic net, L1 penalty) | lag 0, Korea | −0.0008 (0.0046) | rejected |
| 9 | Local-linear time-varying coefficients (Cai, 2007) | lag 0, Korea | +0.0049 (0.0028) | below threshold |
| 9b | Confirmation of #9 on independent days | lag 1, Korea | −0.0003 (0.0032) | rejected |
| 10 | LightGBM meta-model on top of the weekly ensemble (member dispersion, history, turnover) | lag 0, temporal cross-validation | −0.0031 (0.0017) | rejected |
| 11 | Reduced-rank holdings across allocations (multi-task, 95 % energy) | lag 0, Korea | −0.0056 (0.0033) | rejected |
| 12 | Hong Kong universes rebuilt from Webb-site quotes, delisted stocks included | lag 0, Hong Kong | −0.0140 (0.0060) | rejected |
| 13a | No full-sample "> 250 quotes" filter (recent IPOs kept), Hong Kong | lag 0 + lag 1, Hong Kong | −0.0005 (0.0029) | rejected |
| 13b | Same, Tokyo | lag 0 + lag 1, Tokyo | +0.0047 (0.0028) | **adopted (v51)** |
| 14a | Point-in-time universes without the static 2016-2025 pool, Hong Kong | lag 0 + lag 1, Hong Kong | −0.0019 (0.0033) | rejected |
| 14b | Same, Tokyo | lag 0 + lag 1, Tokyo | +0.0105 (0.0054) | **adopted (v52)** |
| 15 | True KOSPI 200 membership from published KODEX 200 ETF holdings | lag 0 + lag 1, Korea | +0.0011 (0.0024) | rejected |
| 16 | Korea: daily top-250 market cap (point-in-time) instead of the static basket | lag 0 + lag 1, Korea | −0.0069 (0.0024) | rejected |
| 17 | Shanghai: CSI 300 ∪ CSI 500 point-in-time universe | lag 0 + lag 1, Shanghai | −0.0296 (0.0035) | rejected |
| 18 | Pooled daily model added to the Tokyo daily stage | lag 0 + lag 1, Tokyo daily | −0.0300 (0.0104) | rejected |
| 19 | v52 Tokyo members in the Tokyo signal stage | lag 0 + lag 1, Tokyo signal | +0.0000 (0.0089) | rejected |
| 20a | Pooled daily model without the full-sample presence filter, Hong Kong | lag 0 + lag 1, Hong Kong daily | +0.0088 (0.0046) | **adopted (v59)** |
| 20b | Same, Korea / Shanghai | lag 0 + lag 1, daily | +0.0007 (0.0007) / −0.0022 (0.0032) | rejected |
| 21 | Point-in-time (yearly, 2-year) PCA for the neutralisation of daily and signal models | lag 0 + lag 1, 8 market × stage tests | best +0.0088 (0.0088) | rejected |

From lead 14 on, the rule fixed in advance was, per market: pooled lag-0 + lag-1 gain ≥ 1 standard error and positive
on both halves (2016-2020 and 2021-2025). Most of these leads remove a look-ahead choice (a universe or a filter fixed
on the whole 2016-2025 sample), but the look-ahead version was kept whenever it validated better (leads 16, 17, 20b,
21): the aim is to match how QRT built its portfolios, not to avoid future information for its own sake. Leads 14b and
20a were adopted under that rule (14b gained mostly on lag-1 days); the public leaderboard moved by −0.002 and −0.0002, within its noise, and was not
used to revisit either decision. The final submission v59 scored 0.8580 on the private leaderboard (13th / 2,078).

Lead 13 is a correction rather than a search for gain. The v47 filter counted quotes over the whole sample, so it
looked ahead and dropped every stock listed in the last year from its first day. A single variant (no filter) was
pre-registered with a rule suited to a bias fix: positive gain on the days whose predictions change, and no
significant loss overall. Because few evaluation days fall after the recent listings, lag-0 and lag-1 days were
pooled. Hong Kong failed the rule; Tokyo passed it, with gains on both halves of the period (+0.0009 in 2016-2020,
+0.0088 in 2021-2025). The idea came from another participant's remark, not from our own leaderboard probing.

Lead 9 illustrates why the protocol matters. Its +0.0049 on lag-0 days was the best of ten trials and looked
promising, but it vanished on fresh days: it was a winner's-curse artefact.

## Diagnostics behind the rejections

- **The leak is at its noise floor.** A version published 15-20 days after the fact has a revision noise of about
  24 % of the signal variance, and its sign matches the target 86-87 % of the time. The revision is nearly
  unpredictable: correlation with the neighbouring day's revision is 0.15, and non-linear models on 1.7 M rows gain
  nothing.
- **SIGNED_VOLUME is a holdings-weighted market volume.** It is well replicated from stock volumes (leave-one-out
  correlation 0.78). But because stock volumes co-move strongly, it identifies a combination of holdings unrelated to
  returns: holdings inferred from it predict return signs at 0.527.
- **Equal-weight ensembles are saturated.** Adding or re-weighting members of the same model family redistributes
  noise without adding information.

The model appears to be at the ceiling of the information available from free data.
