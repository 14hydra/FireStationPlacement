# Results and comparisons

Every comparison the project makes, in one place, with where each number comes from and
which figures show it. Update this file when a script is rerun. Last updated 2026-11-05.

**How to read the numbers**

- Times are first-engine **attendance** (turnout + drive) in seconds unless a table says
  "drive". Lower is better; a negative change is a saving.
- "2025 calls" = held-out calls the models never saw (trained or placed on 2021–2024 / 2024).
- Placement scores use the **learned dispatch model** (which station really responds) and
  busy engines, unless a table says otherwise. Modelled times run about 18 s below recorded
  (314 s modelled vs 332 s recorded for today's stations), so compare layouts with each
  other, not with recorded times.
- Each travel time model gives a different "today", so changes are always against today's
  stations under the same model.
- Intervals are 95 % paired bootstrap intervals (resampling calls).

---

## 1. Travel time model

### 1.1 Accuracy on 2025 trips (drive time)

Source: `data/processed/models/travel_time_lfb.metrics.json` (`scripts/train_travel_time_lfb.py`).

| Model | MAE (s) | Median error (s) | Bias (s) |
|---|---|---|---|
| Median of training trips | 111.9 | 85.0 | −36.9 |
| Straight line at 32 km/h | 95.2 | 72.1 | −65.8 |
| Road distance at 35 km/h | 80.8 | 54.8 | −3.5 |
| Kolesar formula, straight line | 71.4 | 48.9 | −16.9 |
| Kolesar formula, road distance | 68.7 | 45.8 | −16.1 |
| **LightGBM (street features)** | **57.6** | **35.3** | −17.7 |
| LightGBM, trips where the local engine was free | 50.0 | 30.7 | −17.2 |

### 1.1b Error on first-engine trips from the home station, and per route (production model, 2025)

Source: `data/figures/validation/travel_time_error/summary.json` (`scripts/travel_time_error_breakdown.py`). Placement scores the first engine, from its home station, with the local engine not busy, so 45.5 s is the error that applies to it.

| Trips | n | MAE (s) | Median error (s) | Bias (s) | MAE without each slice's worst 5 % (s) |
|---|---|---:|---:|---:|---:|
| All 2025 trips | 200,624 | 57.6 | 35.3 | −17.7 | 44.4 |
| **First engine, home station, not busy (placement)** | 87,937 | **45.5** | 29.4 | −14.5 | 35.2 |
| The same, exact address only | 32,155 | 50.3 | 31.2 | −17.0 | 38.3 |
| Every other trip | 112,687 | 67.1 | 41.3 | −20.2 | 52.3 |

On the same first-engine trips the classic formula (road distance) has 53.8 s and the never-seen-stations test 50.3 s. Figures 01 and 10 show these numbers.

The worst 5 % are chosen by their error, so that column describes the error's long tail and is not an accuracy claim. They carry 26–28 % of the error in each slice.

### 1.1b2 Error against the size of the trip, and the whole distribution (added 2026-11-18)

Asked for at the second eMentor meeting. Source: `scripts/travel_time_distribution.py`,
`data/figures/validation/travel_time_distribution/` (summary.json, percentiles.csv, distribution.png). Production model,
2025 trips.

**Normalised error (the average trip it is wrong about):**

| Trips | Mean recorded drive (s) | MAE (s) | MAE / mean drive | Median abs. error (s) | Median % error | Trips within ±20 % |
|---|---:|---:|---:|---:|---:|---:|
| All 2025 trips | 297.9 | 57.6 | 19 % | 35.3 | 14 % | 65 % |
| First engine, home station, not busy (placement) | 220.5 | 45.5 | **21 %** | 29.4 | 15 % | 62 % |

So the 60 s / 37 s figures are about a fifth of a typical drive. That is large for a single trip; placement uses the
*change* in time between layouts, where an error tied to the address (an unusual access, a slow last street) appears on
both sides and should largely cancel (argued, not tested directly; the 2014 closure test is the direct check; the relocation tests, 3.4 and 3.6, failed; 3.5 explains 3.4).

**Distribution (placement trips, July to December 2025, 44,847 trips):**

| | p10 | p50 | p90 | p95 | p99 | SD (s) | Over 6 min of driving | Gap to recorded (avg. over percentiles) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded | 111 | 209 | 344 | 398 | 560 | 103 | 8.1 % | - |
| One prediction per trip | 122 | 202 | 300 | 331 | 394 | 70 | 2.5 % | 20 s (KS 0.087) |
| Prediction + sampled spread | 110 | 208 | 341 | 394 | 547 | 101 | 7.8 % | **1.4 s** (KS 0.009) |

- One prediction per trip is too narrow: it predicts each trip's typical time, so it misses the slow tail (8.1 % of real
drive > 6 minutes, 2.5 % of predictions). This is what a point model does; it does not bias the average.
- "Prediction + sampled spread" is the simplest form of the eMentor's statistical model: each trip's prediction is
  multiplied by a random recorded/predicted ratio drawn from January to June trips with a similar predicted time (20 bins).
  Tested on July to December, it reproduces the real distribution almost exactly, tail included. (1.1e is a fuller
  version built from road-class pace PDFs; it has a larger point error than LightGBM.)
- What this shows and does not: the simulated distribution matches the real one as a whole; it does not make any single
  trip's prediction more accurate. The over-6-minute counts in 5.9 use recorded times plus a modelled change, so they are not
  affected by the point model's narrow tail.

### 1.1b3 Per-street statistical simulator (exploratory, 2026-11-18; production model unchanged)

Asked for at the second eMentor meeting. Source: `scripts/explore_street_pdf_model.py`,
`data/figures/analysis/street_pdf_model/` (summary.json, percentiles.csv, street_pdf_model.png, run.log).

- **Street means.** Every street segment's time comes from the learned street speeds (1.4), and each street then gets its
  own offset, learned from the 2021-2023 trips that drove it (ridge regression on trip residuals, strength chosen on
  January to June 2024; 158,001 streets). The offsets are small: 90 % lie within -4 % to +5 % of the street's time.
- **Trip spread.** LFB records whole-trip times, not times per street, so the spread cannot be estimated street by street.
  It is the empirical distribution of recorded / street-route time, learned on 2024 trips, by rush hour x first engine
  from home x 6 route-length bins. A trip's time = street-route time x a ratio drawn from its group.
- Scored on 2025 trips, never used for fitting. "LightGBM + spread" applies the same sampling to LightGBM's prediction.

| 2025, placement trips (87,937) | LightGBM point | LightGBM + spread | Street PDF simulator | Recorded |
|---|---:|---:|---:|---:|
| Average error per trip (s) | **45.5** | 45.5 | 48.0 | - |
| Gap to recorded distribution (s) | 19.3 | 1.7 | 1.8 | - |
| Over 6 minutes of driving | 2.2 % | 7.6 % | 7.6 % | 7.6 % |
| CRPS (s, lower is better) | - | **35.1** | 36.6 | - |
| 50 % / 80 % ranges contain the trip | - | 40 % / 74 % | **49 % / 79 %** | - |

All 2025 trips: average error 57.6 / 57.5 / 61.6 s; distribution gap 22.7 / 2.1 / 2.3 s; CRPS 44.5 (LightGBM + spread)
vs 47.1 (simulator); ranges 40 % / 74 % vs 49 % / 79 %. Street speeds alone 65.9 s, with each street's own offset 62.0 s.

- The street simulator reproduces the recorded distribution (percentiles within a few seconds up to the 99th, 7.6 % over
  6 minutes in both) and its ranges are honest per trip (49 % / 79 % against 50 % / 80 %).
- Per trip it is 2.5 s less accurate than LightGBM (48.0 vs 45.5 s). Giving each street its own offset closes about half
  the gap from the street speeds alone.
- LightGBM + spread scores slightly better on CRPS but its ranges are too narrow, because its spread is learned on 2024,
  which is inside LightGBM's training years (its 2024 errors are smaller than its errors on new data). The street simulator
  has no such leak, which is why its ranges come out right.
- The model is interpretable (every street has a speed) and transfers to another city by swapping its street speeds and
  spread table. It does not replace LightGBM for placement, where the per-trip error matters.

### 1.1c Normalized error + full residual histogram (advisor validation)

Source: `data/figures/validation/travel_time_normalized/summary.json`
(`scripts/validate_travel_time_normalized.py`). Absolute MAE alone understates relative
misses (60 s on a 5-minute trip = 20%). Figure: `error_distribution.png`.

| Slice | MAE (s) | MedAE (s) | MAPE | Median APE | Within 20% of actual | \|error\| > 400 s |
|---|---:|---:|---:|---:|---:|---:|
| All 2025 | 58.9 | 36.1 | 22.4% | 14.3% | 64% | 1,862 (0.9%) |
| Placement | 46.6 | 30.1 | 22.7% | 15.5% | 61% | 422 (0.5%) |

Detail: `docs/travel_time_normalized_validation.md`.

### 1.1d Quantile + conformal prediction intervals

Source: `data/figures/analysis/travel_time_intervals/summary.json`
(`scripts/train_travel_time_intervals.py`, `firestation.conformal_quantiles`). Quantile
LightGBM at p10/p25/p50/p75/p90, then asymmetric CQR calibrated on 2024; scored on 2025.

| Slice | p50 MAE (s) | 50% cov (target 0.50) | 50% median width (s) | 80% cov (target 0.80) | 80% median width (s) |
|---|---:|---:|---:|---:|---:|
| All 2025 | 58.7 | 0.504 | 76 | 0.806 | 163 |
| First engine, home, not busy | 46.4 | 0.515 | 66 | 0.821 | 143 |

Raw quantile bands under-cover (placement 50%/80%: 0.46 / 0.75); conformalization brings
coverage onto target. Production median MAE on the same placement trips: 46.6 s (p50 is
essentially tied). Detail: `docs/travel_time_intervals.md`. Figure:
`data/figures/analysis/travel_time_intervals/coverage.png`.

### 1.1e Megacity layouts with transferable trip-spread PDF (placement + scoring)

Source: `data/figures/megacities/summary.csv`, `summary_pdf_vs_kolesar.csv`,
`pdf_eval/summary.csv` (`scripts/run_megacity_placement.py --scorer kolesar_pdf_p80`,
`scripts/megacity_pdf_evaluate.py`).

**What changed:** megacity Move-10 now **places** on crow-Kolesar drive times scaled by
London trip-spread **p80** ratios (rush mix 25%), then Monte Carlo–scores the layout.
Point-only Kolesar baseline kept in `summary_kolesar_baseline.csv`.

| | Point Kolesar place | PDF p80 place |
|---|---:|---:|
| Mean Δ (s, on that scorer’s clock) | −35.5 | **−42.8** |
| Mean relative Δ (Δ / today’s average) | −12.7% | **−12.7%** |
| Monte Carlo P(plan faster) | 1.00 | **1.00** |

Absolute seconds grow because the PDF clock is ~1.24× slower (p80 noise); relative
savings stay similar while layouts are chosen to hold up under that noise. Figure
`17_megacity_pdf_check.png`. Detail: `docs/megacities.md`.

### 1.1f Advisor-style PDF travel-time model (vs LightGBM / Kolesar)

Source: `data/figures/analysis/pdf_travel_time/summary.json`
(`scripts/compare_pdf_travel_time.py`, `firestation.street_time_pdf`). Same 2021–2024 /
2025 split as §1.1. Instead of a point predictor, this model stores empirical pace PDFs
(s/km) by OSM road class (attributed from whole-trip times) and samples trip times from
those PDFs. Point guess = sample median.

| Model | MAE (s) | Median abs. error (s) | Notes |
|---|---:|---:|---|
| Constant (train median) | 111.9 | 85.0 | |
| PDF street-class (sample median) | 84.0 | 56.7 | CRPS 63.9 s; 50%/80% coverage 0.39/0.66 |
| PDF regime (distance × class × rush) | 72.2 | 47.5 | CRPS 53.7 s; coverage 0.48/0.77 |
| Kolesar (road km) | 68.7 | 45.8 | |
| **LightGBM (production)** | **58.9** | **36.1** | best point MAE |

First-engine, not-busy (n=89,588): LightGBM **47.4 s**, Kolesar 54.7 s, PDF regime 56.0 s,
PDF street-class 64.1 s. Figure: `data/figures/analysis/pdf_travel_time/comparison.png`.
Detail: `docs/pdf_travel_time_comparison.md`.

**Verdict:** LightGBM stays the placement travel-time model. The PDF sampler is useful for
distributional simulation / other-city parameter swap, not for beating point MAE.

Per route (one station to one spot of about 100 m; first-engine trips to exact addresses). The model predicts a typical (median) time, so the median comparison is the fair one; recorded means sit higher because of slow outliers.

| Routes with at least | Routes | Trips | Single-trip MAE (s) | Route median vs recorded median, MAE (s) | Bias (s) | Route mean vs recorded mean, MAE (s) | Bias (s) | Sampling noise in recorded mean (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 trips | 847 | 6,458 | 42.9 | 20.0 | −2.0 | 23.3 | −10.8 | 17.4 |
| 10 trips | 149 | 2,256 | 43.7 | 14.3 | −1.8 | 18.7 | −13.3 | 13.6 |
| 20 trips | 20 | 647 | 42.3 | 10.7 | +5.0 | 13.3 | −7.6 | 9.3 |

Most of the single-trip error is variation between trips on the same route (39–42 s around the route's own median), and the recorded averages are themselves noisy, so the route figures partly reflect that noise and likely overstate the model's error against a route's true average. Only 20 routes have 20+ such trips, and repeat spots are not typical of London. As an out-of-sample check, predicting 2025 trips from the route's own 2021–24 median gives 47.1 s against the model's 44.0 s on the same 13,165 trips (48.9 s against 45.4 s when also matching time of day, 3,844 trips).

### 1.2 Stations the model has never seen (new-location test)

Source: `data/figures/validation/new_stations/` (`scripts/new_station_check.py`; 20 groups
of about 5 stations, each held out once). Earlier 5-group version in the metrics file:
LightGBM 62.4 s vs Kolesar (road) 68.7 s.

All 20 groups (102 stations, 200,624 trips from 2025).

| Model | MAE (s) | Median error (s) | Bias (s) |
|---|---|---|---|
| LightGBM, station seen in training | 58.3 | 35.6 | −18.6 |
| **LightGBM, station never seen** | **62.3** | **41.2** | −11.5 |
| Kolesar, road distance (refit without the station) | 68.8 | 45.9 | −16.2 |

- A new site costs LightGBM about 4 s of accuracy (median per station 3.6 s, range −0.5
  to 22.4 s), and it still beats the Kolesar formula at 98 of 102 stations (not at Harold
  Hill, Wallington, Woodside, Eltham; all outer London, within 6 s).
- By trip length (MAE, seen / never seen / Kolesar): under 1 km 45 / 48 / 51 s; 2–3 km
  54 / 58 / 63 s; 4–6 km 73 / 77 / 88 s; over 6 km 104 / 109 / 126 s. LightGBM keeps its
  lead on the long trips that new sites far from today's stations would make.

Figure: `validation/new_stations/per_station.png`.

### 1.3 Trained before the 2014 closures, tested on 2014 trips after them

Source: `data/figures/validation/closure_2014/summary.json`.

| Model (trained 2009–2013) | MAE (s) | Median error (s) | Bias (s) |
|---|---|---|---|
| LightGBM | **64.8** | **38.3** | −30.4 |
| Kolesar, road distance | 73.4 | 45.8 | −30.4 |
| Kolesar, straight line | 74.8 | 48.3 | −30.1 |

### 1.3b Embedding-informed changes, tested like for like

Source: `data/figures/analysis/model_improvement/fair_comparison.{csv,json}`
(`scripts/compare_travel_time_variants.py`). Production settings (2,110 trees, same seed),
2021–2024 → 2025, MAE in seconds.

| Variant | All | Dense short | Long sparse | Over 6 km |
|---|---|---|---|---|
| Production | **57.80** | **49.40** | 78.78 | **103.30** |
| + interaction features | 57.85 | 49.43 | 78.83 | 103.55 |
| + sample weights | 57.82 | 49.41 | 78.70 | 103.69 |
| + both | 57.82 | 49.42 | 78.64 | 103.37 |
| + both + long-sparse correction (fitted in sample) | 57.80 | 49.42 | 78.51 | 103.30 |
| + both + long-sparse correction (fitted on unseen 2024 trips) | 57.85 | 49.42 | 78.92 | 103.53 |

No variant improves on production by more than noise, so the production model is unchanged
and these stay as options (`--interactions`, `--sample-weights`, `--regime-bias`).

### 1.4 Learned street speeds and the correction model

Source: `data/figures/travel_time/street_speeds/` (`scripts/train_street_speeds.py`).
A pace for every street segment from its characteristics, fitted so summed route times
match 2021–2024 trips, with routes re-chosen under the learned speeds each round (3
rounds). LightGBM then predicts only the correction (recorded drive minus street-speed
time). All LightGBM fits: same settings, one seed.

| Model (2025 trips) | MAE (s) | Median error (s) | Bias (s) |
|---|---|---|---|
| Kolesar, road distance | 68.7 | 45.8 | −16.1 |
| Fastest route at posted speed limits, calibrated to drive time (77.6 s + 0.78 × route time) | 68.6 | 45.2 | −18.5 |
| Street speeds alone | 65.9 | 42.5 | −17.8 |
| Street speeds + correction (time, season, turns, busy engines, call density only) | 62.9 | 40.4 | −18.7 |
| LightGBM alone | 57.8 | 35.5 | −17.7 |
| **Street speeds + correction (all features)** | **57.8** | **35.3** | −17.7 |

By trip length (MAE, s):

| Road km | Trips | Kolesar | Street speeds | LightGBM | Combined |
|---|---|---|---|---|---|
| < 1 | 17,336 | 50.4 | 49.4 | 44.8 | 44.8 |
| 1–2 | 51,525 | 55.1 | 53.8 | 47.7 | 47.6 |
| 2–3 | 54,690 | 63.0 | 60.7 | 53.5 | 53.4 |
| 3–4 | 36,913 | 73.9 | 70.5 | 60.8 | 60.7 |
| 4–6 | 30,900 | 88.2 | 83.1 | 72.5 | 72.3 |
| 6+ | 9,260 | 125.8 | 119.3 | 103.3 | 104.5 |

Learned-speed routes beat the fastest route at posted speed limits (calibrated the same robust way on 2021–2024) by 2.7 s overall and by 9.7 s on trips over 6 km (119.3 against 129.0 s). The combined model is as accurate as LightGBM alone; on the longest trips it is about 1 s
less accurate but slightly less biased (−8.9 vs −10.8 s), so on 2025 trips the street-speed
base does not yet show the hoped-for advantage on long trips.

Learned street effects (95 % bootstrap intervals, resampling trips):

| Road type | Pace (s/km) | Speed |
|---|---|---|
| Motorway / trunk | 50.1 [49.8, 50.4] | 72 km/h |
| A road | 52.4 [52.2, 52.7] | 69 km/h |
| B road | 58.2 [57.7, 58.5] | 62 km/h |
| Local distributor | 63.1 [63.0, 63.5] | 57 km/h |
| Residential | 71.2 [71.1, 71.8] | 51 km/h |
| Minor / unclassified | 88.4 [87.3, 89.5] | 41 km/h |

| Street feature | Effect |
|---|---|
| 20 mph limit | +8.7 s/km [8.6, 8.9] |
| One-way | +2.1 s/km [1.8, 2.3] |
| Bridge / tunnel | +1.2 s/km [0.8, 1.9] |
| Bus lane | −2.4 s/km [−2.6, −1.7] |
| 2+ lanes | −3.2 s/km [−3.4, −3.0] |
| Each traffic calming feature | +1.03 s [1.01, 1.07] |
| Each pedestrian crossing | +0.62 s [0.56, 0.64] |
| Each junction | +0.58 s [0.56, 0.60] |
| Each traffic signal | +0.56 s [0.55, 0.57] |
| Each roundabout | +0.03 s [−0.03, 0.09] |
| Each give-way / stop sign | −0.48 s [−0.59, −0.44] |
| Fixed start-up time per trip | 70 s |

These describe what the model learned, not cause and effect (a 20 mph street may be slow
because it is narrow and lined with parked cars). The negative give-way effect is likely
because give-way signs mark side-street exits onto main roads, where engines have priority.

Figures: `travel_time/street_speeds/coefficients.png`, `speed_map.png`.

Figures: `reports/weekly_2026-10-19/1_travel_time_accuracy.png`,
`data_exploration/london_eda/07_model_comparison.png`, `08_street_shap.png`,
`09_street_ablation.png`, `10_street_effects_per_km.png`, `travel_time/outliers/`.

---

### 1.5 Further attempts to improve the model (2021–24 to 2025, one seed, production settings)

**Stations never seen, combined model.** Sources: `data/figures/validation/new_stations_combined/summary.json` (`scripts/new_station_check_combined.py`). Street speeds and correction are both fitted without the held-out stations; same 20 groups and same 199,194 trips as section 1.2.

| Model, station never seen | All trips, MAE (s) | First-engine trips, MAE (s) |
|---|---:|---:|
| Street speeds + LightGBM correction | 62.05 | 50.16 |
| LightGBM alone | 62.22 | 50.30 |
| Street speeds alone | 66.16 | 52.02 |
| Kolesar, road distance | 68.69 | 53.91 |

The combined model is better at 62 of 102 stations. Over 6 km it matches LightGBM alone (108.64 s against 108.59 s), so the expected long-trip advantage does not appear on real trips, though this test cannot show behaviour beyond the distances in the data.

**Training for first-engine trips.** Source: `data/figures/analysis/model_improvement/placement_training.json` (`scripts/compare_placement_training.py`).

| Training | Trips | All trips, MAE (s) | First-engine trips, MAE (s) |
|---|---:|---:|---:|
| Production: every trip | 701,000 | 57.80 | 45.64 |
| First-engine trips only | 319,060 | 70.74 | 45.76 |
| First-engine trips weighted 3× | 701,000 | 58.13 | 45.61 |
| Without engines probably away from their station | 625,006 | 58.13 | 45.73 |

**Traffic counts and roadworks along the route.** Sources: `data/figures/analysis/model_improvement/traffic_features.json` and `traffic_features_residuals.json` (`scripts/build_traffic_features.py`, `compare_traffic_features.py`). Traffic is DfT road traffic counts: 2021–24 daily flow, hourly shape 07:00–18:59, main roads only. Roadworks are DfT Street Manager permits active on the day of the trip (1.49 million works on the carriageway). Change in MAE from production, with paired 95 % intervals resampling days:

| Added | All trips (s) | First-engine trips (s) | Over 6 km (s) | Rush hour (s) |
|---|---:|---:|---:|---:|
| Nothing, different seed (chance alone) | +0.02 [−0.01, +0.06] | +0.01 [−0.03, +0.06] | −0.03 [−0.38, +0.32] | +0.02 [−0.04, +0.10] |
| Traffic | +0.01 [−0.03, +0.05] | +0.03 [−0.01, +0.07] | −0.16 [−0.51, +0.22] | +0.09 [+0.02, +0.16] |
| Roadworks | +0.03 [−0.01, +0.07] | −0.01 [−0.06, +0.04] | +0.01 [−0.33, +0.39] | +0.02 [−0.05, +0.09] |
| Both | 0.00 [−0.04, +0.05] | +0.01 [−0.04, +0.05] | −0.10 [−0.50, +0.28] | +0.02 [−0.05, +0.10] |

Neither improves the model beyond chance. Roadworks do have a real but small effect: on first-engine trips, the production model's median shortfall rises from 2.4 s with no road closure on the route to 9.1 s with three or more, but 80 % of those trips have none (rank correlation with the error 0.02). Limits of this test: roadworks are by day and located at the nearest junction, routes are the model's shortest-distance routes and not the ones driven, and counts measure traffic volume on main roads, not congestion or speed. It therefore does not rule out traffic-aware travel times, such as Google's, which need a billing account and were not tried. Roadworks could not be used for scoring future sites in any case, because they are not known in advance.

## 2. Which station responds (busy engines and dispatch)

Source: `data/figures/validation/dispatch/` (`scripts/fit_dispatch_model.py`). Trained on
2021–2024 first engines, tested on 2025.

### 2.1 Share of first engines by rank (fastest open station = 1)

| Rank | Recorded 2025 | Dispatch model | Nearest, or next if busy |
|---|---|---|---|
| 1st | 69.6 % | 69.1 % | 72.3 % |
| 2nd | 18.1 % | 20.4 % | 27.7 % |
| 3rd | 6.3 % | 6.5 % | 0 % |
| 4th | 2.9 % | 2.4 % | 0 % |
| 5th | 1.2 % | 0.9 % | 0 % |

### 2.2 Expected drive per demand cell vs recorded (2025, cells with 20+ calls)

| Response model | Cell MAE (s) | Bias (s) | Correlation |
|---|---|---|---|
| Nearest station always | 47.8 | −46.6 | 0.883 |
| Nearest, or next if busy (Erlang) | 25.4 | −19.3 | 0.878 |
| **Dispatch model** | **23.4** | −16.1 | **0.891** |

### 2.3 Time of day: share sent by the nearest station (2025)

| Slot | Recorded | Dispatch, by hour (calibrated) | Dispatch, all day |
|---|---|---|---|
| 00–04 | 77.8 % | 77.3 % | 68.7 % |
| 04–08 | 79.6 % | 79.2 % | 69.1 % |
| 08–12 | 68.2 % | 67.3 % | 69.1 % |
| 12–16 | 60.5 % | 58.0 % | 69.4 % |
| 16–20 | 68.5 % | 67.9 % | 69.3 % |
| 20–24 | 72.7 % | 71.8 % | 69.0 % |

The nearest station is least available in the early afternoon (training, fire-safety
visits), not at the evening call peak.

Busy engines alone: today's modelled average rises from 284 s (all engines free) to 312 s
(Erlang busy model) and 314 s (dispatch model), against 332 s recorded.

Figures: `validation/dispatch/rank_shares.png`, `reports/weekly_2026-10-19/5_dispatch_time_of_day.png`,
`data_exploration/station_busyness/`.

---

## 2b. Why the first engine does not come from the local station (recorded, no model)

Source: `data/figures/validation/first_engine_gap/` (`scripts/first_engine_gap.py`; first look in
`scripts/busy_engine_check.py`). Board figure: `data/figures/final/22_missing_engine_gap.png`
(`scripts/plot_missing_engine_gap.py`). Engine busy periods are replayed from the mobilisation records. Extra time compares
each group with calls where the local engine arrived first, in the same 500 m square and period of the day; 95 % ranges
resample squares. "Limit" = share of calls x extra time: the most a perfect fix could recover, not an expected saving.

2024 (127,153 calls, average 322.7 s, 31.6 % over 6 min; local engine first on 71.9 %):

| Group | Share | Average | Over 6 min | Extra time | Limit |
|---|---|---|---|---|---|
| All local engines out | 5.8 % | 429 s | 66 % | +149 s [145, 154] | 8.6 s |
| Other first, local engine also sent | 4.7 % | 325 s | 33 % | +24 to +55 s | 1.2 s |
| Other first and closer by road | 4.5 % | 366 s | 46 % | +46 s [42, 51] | 2.1 s |
| **Other first, local engine looks free, not sent, local closer** | **13.2 %** | **438 s** | **69 %** | **+148 s [144, 153]** | **19.5 s** |

The last group ("real gap") across years:

| Year | Share of calls | Extra time | Limit | Limit, points of calls over 6 min |
|---|---|---|---|---|
| 2021 | 11.7 % | +142 s | 16.6 s | 5.4 |
| 2022 | 13.9 % | +154 s | 21.4 s | 6.8 |
| 2023 | 13.3 % | +146 s | 19.5 s | 6.3 |
| 2024 | 13.2 % | +148 s | 19.5 s | 6.3 |
| 2025 | 14.1 % | +153 s | 21.6 s | 6.9 |
| 2026 (part) | 14.1 % | +160 s | 22.5 s | 7.0 |

Share of calls in this group by period, 2024: night 5.3 %, morning 7.5 %, midday 22.2 %, evening 12.8 %, late 9.0 %.
On 2024 and 2025 the limit stays 18.0 to 21.8 s with 10 or 20 minutes allowed for the return trip, a different definition of a
regular engine, 250 m or 1 km squares, or comparison by hour (`sensitivity.csv`).

Reading: the gap is stable and larger than the modelled Move 10 saving. The cause is not established. Engines may be away on
duties the records do not show, which the midday peak suggests but does not prove. 2025-26 times are to the minute; distances
are by road, not time; 2021 was affected by Covid.

### 2b.1 Looking for the cause

Source: `data/figures/validation/gap_cause/` (`scripts/gap_cause_checks.py`).

**Runs of gap calls.** Calls in one station area in time order, previous call in a different 500 m square; chance the next
call is a gap after a gap vs after a local-first call. Null: 500 shuffles within station x hour x weekday/weekend (p values below
0.002 cannot be shown with 500 shuffles).

| Time since previous call (2024) | After a gap | After local first | Difference | Shuffled 95 % range |
|---|---|---|---|---|
| 0-15 min | 61.3 % | 37.7 % | 23.5 | 1.5 to 9.1 |
| 15-30 min | 43.1 % | 14.5 % | 28.6 | 2.4 to 9.1 |
| 30-60 min | 46.0 % | 11.8 % | 34.3 | 3.0 to 8.0 |
| 1-2 h | 38.0 % | 11.8 % | 26.2 | 2.9 to 6.7 |
| 2-4 h | 27.2 % | 12.0 % | 15.2 | 2.0 to 4.9 |
| 4-8 h | 16.5 % | 11.6 % | 4.9 | −0.5 to 2.2 |
| 8-24 h | 14.5 % | 14.8 % | −0.3 | −1.7 to 0.6 |

Same pattern in every year 2021-26 (`clustering.csv`). Windows under 30 minutes may include engines returning from a call.

**Time of day (2024).** Gap share jumps from 10.5 % at 09:00 to 31.9 % at 11:00 on weekdays, and 9.6 % to 30.0 % at weekends, then
falls through the afternoon; about 6 % overnight.

**Delay code.** "On outside duty when mobilised" is 0.24 % of mobilisations in 2024. Across hours of the week its rate tracks the
gap (correlation 0.78 to 0.85 per year, peaking at 12:00 to 14:00, about 1 %). Across stations it does not (−0.06 to −0.27; about 0
within station and period). First engines with this code average 498 s, against 323 s for others (2024).

**Engines at the station (2024, gap share).** Midday: one engine 30.9 %, two 21.4 %. Night: 6.2 %, 6.0 %.

Reading: boundaries and data errors do not fit, because runs fade within hours and appear across different squares. The local
engine, or how it is dispatched, changes for several hours (lengths in 2b.2), mostly around midday, in a clock-driven pattern. That fits engines away on
routine duties but does not prove it, and it does not exclude temporary dispatch changes, repairs or crewing.

### 2b.2 Estimating the windows

Source: `data/figures/validation/gap_windows/` (`scripts/gap_windows.py`). Two hidden states per station on a 15-minute grid, fitted
only on gap and local-first calls in 2024, ignoring calls within 20 minutes of an engine's last incident. Settings then fixed for 2021-23.
2025-26 were not used.

**Hidden calls.** 20 % of calls hidden and predicted, neighbouring calls in a different square. Baseline: station x hour x weekday/weekend.

| Year | Model AUC | Baseline AUC | Model log loss | Baseline log loss |
|---|---|---|---|---|
| 2024 (fitted) | 0.720 | 0.659 | 0.380 | 0.409 |
| 2021 | 0.706 | 0.649 | 0.359 | 0.381 |
| 2022 | 0.719 | 0.652 | 0.396 | 0.428 |
| 2023 | 0.726 | 0.653 | 0.382 | 0.413 |

2024: where the model predicts above 80 %, 81.5 % were gap calls and the baseline predicted 29.8 %, but that is 92 of 18,278 calls.
Only 4.8 % of hidden calls were predicted above 40 %, so most individual moments stay uncertain.

**Trips to other station areas, one-engine stations.** Rate ratio, likely away vs likely available, same station x hour x weekday/weekend. The
simulated baseline is what the method gives when labels have no link to the trips (10 simulations): well below 1, because calls just after a
trip are ignored. Compare with it, not with 1.

| Year | Ratio (95 % range) | Simulated baseline | Drop against baseline | No return-trip allowance | Windows moved 7 days |
|---|---|---|---|---|---|
| 2024 (fitted) | 0.166 (0.131-0.208) | 0.531 | 69 % | 0.297 | 1.14 |
| 2021 | 0.263 (0.175-0.363) | 0.559 | 53 % | 0.423 | 1.23 |
| 2022 | 0.235 (0.191-0.282) | 0.546 | 57 % | 0.334 | 1.11 |
| 2023 | 0.186 (0.148-0.225) | 0.522 | 64 % | 0.298 | 1.12 |

Two-engine stations are mixed (2024 0.635 vs baseline 0.847; 2022 0.913 vs 0.856; 2021 1.128 vs 0.860), as expected if a second engine can
still respond. Moved windows sit somewhat above 1, unexplained. Delay codes and depot on trips during windows do not separate clearly: few trips, and the
direction changes by year (`codes_on_trips.csv`).

**Length and timing, 2024, 2,331 of 8,453 windows with two or more gap calls.** First to last gap call: median 2.0 h (middle half 0.75-3.75 h), a lower
limit. Model window: median 5.75 h (4.5-7.25 h), which leans on the model's settings. 72 % start 09:00-10:59; ends spread over 13:00-18:00.
The model gives about 28 % of 10:00-16:00 as away, but station differences are compressed by the shared settings (23-33 %), so these
are not a station ranking.

**Repeat cycle.** Seen in 2024, then checked on 2021-23. Midday gap share by whether the same station looked away for 3+ midday hours k days earlier
(same station and hour, percentage points):

| Days earlier | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| 7 | −2.49 | −0.85 | −1.67 | −0.83 |
| **14** | **+5.03** | **+5.30** | **+7.27** | **+4.97** |
| 21 | +1.24 | −2.66 | −2.90 | −1.09 |
| **28** | **+3.60** | **+3.63** | **+4.82** | **+4.51** |

Raw gap calls without the model, correlation for the same station k days apart: 14 days 0.018 to 0.048, 28 days 0.015 to 0.040, 7 days −0.014 to −0.025, 8 days
−0.012 to −0.019. Smaller peaks at 5, 9, 23 and 37 days. Correlations are small because a day holds few calls.

Reading: during windows, one-engine stations' engines also make far fewer trips elsewhere, which counts against causes that only affect local calls. Trips do not stop,
and the test cannot separate duties, crewing, repairs or a dispatch change that covers all calls. A cycle at 14 and 28 days but not 7 or 8 suggests a
rota, but which one is unknown.

### 2b.3 Fresh test of the 14-day cycle on 2025

Prediction written on 2026-11-04, before any 2025 result was calculated: with the 2024 model settings unchanged and the same measure as the table above,
2025 will show **at least +3.0 points at 14 days, and 0 or below at 7 days**. Both must hold. One run only. 2026 stays unused.

**Result: the prediction as written failed.** The 14-day part held; the 7-day part did not. Run once (a first attempt crashed on a date edge before calculating anything; one call stamped in 2026 was dropped).
Source: `data/figures/validation/gap_windows/cycle_2025.csv` (`scripts/gap_cycle_2025.py`).

| Days earlier | Gap share if flagged | If not flagged | Same station and hour, points | 95 % range (stations resampled) | Predicted |
|---|---|---|---|---|---|
| 7 | 29.5 % | 27.1 % | +0.99 | −0.61 to +2.63 | 0 or below: **not met** |
| 14 | 33.8 % | 26.4 % | +5.29 | +3.46 to +7.08 | +3.0 or above: **met** |
| 21 | 26.6 % | 27.8 % | −2.63 | −4.16 to −1.20 | not predicted |
| 28 | 31.0 % | 27.1 % | +1.93 | +0.29 to +3.54 | not predicted |

Raw gap calls, correlation: 14 days 0.041 (0.030 to 0.052), 7 days 0.005 (−0.008 to 0.015), 21 days −0.017, 28 days 0.013 (−0.001 to 0.028).

Reading, after seeing the result so not a confirmed test: the 14-day signal is the same size as in 2021-24 and clearly larger than at 7 days, but the 7-day value was not below zero as predicted,
and the 28-day signal is weaker than in earlier years. A 14-day pattern is supported; the exact prediction is not. Any stricter claim needs a new prediction, tested on 2026.

### 2b.4 Neighbouring stations

Source: `data/figures/validation/gap_overlap/` (`scripts/gap_overlap.py`). 2021-24, 2024 model settings. 2025-26 not used.

**Pairs of calls, no model, 10:00-16:00.** A call, then within 60 minutes a call in a neighbouring station's area (3 nearest stations), leaving out pairs where the neighbour's engine reached the
first call. Is the second a gap call? Comparison: station pairs at least 10 km apart. Null: 200 shuffles within station x hour x weekday/weekend.

| Year | Neighbours: after gap / after local | Difference | Shuffled 95 % range | 10 km+ apart: difference | Shuffled 95 % range |
|---|---|---|---|---|---|
| 2024 | 34.4 % / 26.9 % | 7.5 | −0.7 to 2.7 | 0.5 | −1.6 to 2.0 |
| 2021 | 36.0 % / 23.8 % | 12.2 | −1.0 to 3.1 | 1.5 | −1.2 to 2.5 |
| 2022 | 36.6 % / 26.6 % | 10.0 | −1.3 to 2.4 | 2.8 | −1.2 to 2.4 |
| 2023 | 35.3 % / 27.5 % | 7.9 | −1.0 to 2.8 | 1.6 | −1.2 to 2.4 |

Neighbours' gap calls come together more than chance, so there is no sign that neighbours currently avoid being away together. It does not show why: joint activity, shared
dispatch effects or knock-on effects that were not removed would all fit.

**Overlap in the model, 10:00-16:00, 2024.** Both away 8.05 % of the time; the same pairs 7 or 21 days apart 8.00 %. The model is unsure at most moments, which understates any link, so this does
not contradict the pairs test. While a station is likely away, at least one of its 3 nearest is too 63.6 % of the time, and all three 2.7 %. Other years are similar.

**Passing over the next-nearest station by road (2024).** Extra seconds against gap calls where that station reached the call first, same 500 m square and period. Limit = share of all calls x extra seconds.

| On a gap call, the next-nearest station... | Share of gap calls | Share of all calls | Mean attendance | Extra (95 % range) | Limit | Limit, over-6-min points |
|---|---|---|---|---|---|---|
| reached it first | 63.0 % | 7.70 % | 410 s | baseline | - | - |
| had every engine out | 9.8 % | 1.20 % | 509 s | +106 s (95-118) | 1.27 s | 0.33 |
| looked free, passed over | 27.1 % | 3.31 % | 487 s | +74 s (66-81) | **2.45 s** | **0.61** |

Passed over, limit in other years: 2021 2.17 s, 2022 3.72 s, 2023 2.66 s (0.58 to 0.91 points). With a 500 m tie margin instead of 200 m, 1.82 to 3.40 s.

**Check.** Using only its own area's calls, the model says the next-nearest station was likely away 30.1 % of the time when passed over and 22.1 % when it reached the call first (2024); differences 6.6 to 9.4 points across
years, against about 0 on simulated labels. So being passed over is linked to that station looking away, but most passed-over stations do not look away, and road distance is an imperfect guide to who is quickest.

Reading: keeping the next-nearest station available has an upper limit of about 2 to 4 s across all calls, or 0.5 to 0.9 points. That is below the planned target (10 s or 3 points), so staggering between neighbours
cannot reach it alone. The remainder of the gap's 19.5 s limit comes from the local engine's own absence. Moving that away time to quieter hours is tested in 2b.5.

### 2b.5 Moving away time to quieter hours

Source: `scripts/gap_shift.py`, `data/figures/validation/gap_shift/`. A calculation, not a simulation. Total away hours per day stay fixed for each engine class and day type, and only their timing changes. Each call costs
the chance of a gap above the available-state rate x 148 s, or x 48 over-6-minute points. The savings are upper limits: duties are assumed free to move, with no effect from neighbours.

| Plan | Cost, 2024 | Saving, 2024 | Saving, over-6-min points | Saving, 2023 |
|---|---|---|---|---|
| Today | 11.02 s | - | - | - |
| Spread evenly, 08:00-18:00 | 11.21 s | -0.19 s | -0.06 | -0.22 s |
| Spread evenly, 08:00-20:00 | 11.43 s | -0.41 s | -0.13 | -0.45 s |
| Spread evenly, 07:00-22:00 | 11.10 s | -0.08 s | -0.03 | -0.10 s |
| Quietest hours in 08:00-18:00 | 10.95 s | 0.07 s | 0.02 | 0.07 s |
| Quietest hours in 08:00-20:00 | 10.95 s | 0.07 s | 0.02 | 0.09 s |
| Quietest hours in 07:00-22:00 | 10.12 s | 0.90 s | 0.29 | 0.91 s |
| Quietest hours of the whole day (not realistic) | 5.63 s | 5.39 s | 1.75 | 5.50 s |
| 25 % less away time | 8.27 s | 2.75 s | 0.89 | 2.77 s |
| 50 % less away time | 5.51 s | 5.51 s | 1.78 | 5.54 s |

Reading: within realistic hours, moving away time saves about 0 to 1 s, because daytime demand is too flat for the timing to matter. Only doing less away time, or moving it into the night, saves more. This does not reach the
planned target (10 s or 3 points).

---

## 3. The 2014 closures (main real-world test)

Source: `data/figures/validation/closure_2014/` (`closure_2014_test.py`, `closure_2014_diagnostic.py`)
and `validation/dispatch/summary.json` (part B). Ten stations closed on 9 January 2014.
Effect = change in first-engine attendance in the closed stations' former areas, 2014 vs
2013, minus the change in the rest of London.

### 3.1 London-wide effect across the 10 areas

| | Effect (s) |
|---|---|
| **Recorded** | **+70.5** |
| Kolesar, road distance (nearest engine free) | +71.0 |
| LightGBM (nearest engine free) | +76.8 |
| Kolesar, straight line (nearest engine free) | +78.3 |
| LightGBM (busy engines) | +67.5 |

### 3.2 Which areas were hit hardest: correlation across the 10 areas

| What the model is given | LightGBM | Kolesar road | Kolesar straight |
|---|---|---|---|
| Nearest open station responds | 0.29 (attendance) / 0.42 (drive) | 0.08 | 0.16 |
| The station that actually responded (drive) | **0.88** | 0.84 | 0.75 |

| Response model (LightGBM drive, trained 2009–13) | Correlation | Area MAE (s) |
|---|---|---|
| Nearest station | 0.42 | 17.2 |
| Nearest, or next if busy | 0.31 | 16.3 |
| **Dispatch model** (all day) | **0.59** | **13.0** |
| Dispatch model (by hour, calibrated) | 0.64 | 12.4 |

The all-day model is the one that scores layouts, so it is the headline result; with 10 areas, the two dispatch versions cannot be told apart (95 % range of 0.64: about 0.20 to 0.96).

Reading: the travel time model gets the drive right when it knows who responded; the
remaining error is dispatch (after the closures the nearest station sent the first engine
on as few as 38 % of calls in some areas).

Figures: `reports/weekly_2026-10-19/4_closure_2014.png`.

### 3.3 Ranking the closed stations, compared like for like

`scripts/closed_station_ranking_check.py`, `validation/closure_2014/ranking_like_for_like.*`. Predictions use
the dispatch model, today's stations and 2025 calls, except the last row. Damage = recorded change per call in the
area, as in 3.1. Rank correlation across 10 stations; range includes the error in the recorded effects.

| Comparison | Rank correlation | 95 % range | Permutation p |
|---|---|---|---|
| London-wide saving vs damage per call (units do not match) | −0.15 | −0.87 to 0.71 | 0.68 |
| London-wide saving vs damage × calls in the area | +0.22 | −0.58 to 0.87 | 0.54 |
| Saving per call in the area vs damage per call | +0.33 | −0.53 to 0.87 | 0.35 |
| 2014 test: predicted vs recorded effect per call (all-day dispatch) | +0.68 | −0.08 to 0.96 | 0.035 |

The −0.42 first reported compared unlike units with the older nearest-or-next model (−0.33 when rerun with
the 73 s new-site turnout). Silvertown shows the difference: the most damage per call (+126 s) but few calls.
The ranking of which station to reopen today cannot be told apart from chance with 10 stations, so it is
not validated. The last row is optimistic: the dispatch model was improved while watching this test.

### 3.4 Test A: real engine relocations, 2013-2023 (fixed prediction, run once 2026-12-06) — FAILED

Prediction and pass marks fixed on 2026-11-11 (`docs/prediction_relocations_and_late_2026.md`, committed c8bfc0a before
any event-area attendance was looked at). Source: `scripts/relocation_test.py`, `data/figures/validation/relocations/`
(result.json, relocation_test.csv; predictions committed beforehand in predicted.csv, and the run reproduced them exactly).
The code check passed first (2014 closures reproduced: recorded +70.5 s, LightGBM busy +67.5 s). While each station was
rebuilt its engine worked from a nearby station; effect = change in average first-engine attendance in the station's
area (difference in differences against the rest of London). Primary model: pre-2014 LightGBM with busy engines.

| Event | Station, engine worked from | km | Calls | Recorded (s) [95 %] | Predicted, LightGBM busy | Error |
|---|---|---:|---:|---|---:|---:|
| 1 | Leytonstone, Leyton | 1.8 | 608 | +76.7 [62, 91] | +48.5 | -28 |
| 2 | Shadwell, Poplar | 2.8 | 398 | +66.0 [48, 82] | +53.3 | -13 |
| 3 | Purley, Mitcham | 8.0 | 362 | +162.6 [144, 182] | +158.4 | -4 |
| 4 | Dockhead, Deptford | 3.1 | 324 | +24.8 [10, 40] | **-32.1** | -57 |
| 5 | Plaistow, Stratford | 2.9 | 1,030 | +74.2 [60, 89] | +72.6 | -2 |
| 6 | Deptford, New Cross | 1.7 | 1,341 | -11.5 [-27, +4] | **+74.9** | +86 |
| 7 (reported) | Dagenham, Barking and elsewhere | 5.7 | 1,295 | +128.2 [119, 139] | +92.1 | -36 |
| 8 (reported) | Lee Green, Lewisham (current model) | 1.8 | 562 | +86.0 [73, 99] | +68.0 | -18 |

| Pass mark (events 1-6) | Needed | Result |
|---|---|---|
| 1. Direction, events with a clear recorded effect | same sign in all 5 | **fail**: Dockhead predicted faster, recorded slower |
| 2. Overall size | inside recorded 49.4 s [42.4, 56.9] | **fail**: predicted 67.1 s |
| 3. Error per event | 20 s or less | **fail**: 31.7 s |

All other models fail all three marks as well (error per event 24.6-34.0 s). None beats LightGBM busy by the 5 s needed to
claim it predicts real moves better.

Reading:
- **Test A failed.** Part 2's gains stay a modelled result; this test does not add real-world support for them. Reported
  as fixed, whatever it showed.
- The two large misses (-57 s and +86 s) are Dockhead and Deptford, and they push the overall prediction too high (mark 2).
  **Cause found on 2026-12-13 (3.5): the test had the wrong engine positions for these two events.** (An earlier version of
  this section blamed unmodelled overlapping moves. That was wrong: the test did model overlaps.)
- In the other four scored events the predictions are close (errors -28, -13, -4, -2 s), including the largest move
  (Purley to Mitcham, +163 s recorded, +158 s predicted). Dropping events after seeing results is not allowed by the fixed
  method, so this is not a pass.
- The direction of the errors on the clean events is mostly too small (models under-predict how much slower an area gets),
  consistent with the 2014 test (+67.5 predicted against +70.5 recorded).

**Secondary / exploratory (after the FAIL; does not change the verdict).** Source:
`scripts/relocation_secondary.py`, `validation/relocations/secondary/`. The prediction promised a secondary score on
events 1–3, 5 and 6 (without Dockhead). That set still fails (Deptford’s +86 s error remains; MAE 26.6 s; overall
predicted 75.7 s outside recorded 51.6 [35.9, 67.1]). An *exploratory* isolation that also drops Deptford (events 1–3, 5
only) would meet all three marks (direction OK; overall predicted 76.2 s inside recorded 86.8 [71.3, 102.6]; MAE
11.7 s). This shows *where* the errors are, not why, and it is not a pass: events cannot be dropped after seeing results.
The main cause is wrong engine locations in the log (3.5), not overlapping rebuilds, which the test modelled. Figure: `secondary/recorded_vs_predicted.png`.

**Reproducibility note (2026-12-09):** re-running `relocation_test.py --check-2014` with current code drifts LightGBM
busy to ~68.8 s (vs the Test A gate’s 67.5 s). The historical gate snapshot that allowed the one-shot run is kept in
`check_2014/summary.json`. Kolesar numbers are unchanged.

### 3.5 Why Test A missed Dockhead and Deptford (after the fact, 2026-12-13; Test A stays a fail)

Source: `scripts/diagnose_relocation_misses.py`, `data/figures/validation/relocations/diagnosis/` (diagnosis.json,
corrected_positions.csv, label_check.csv, diagnosis.png).

**Cause: the log gives the wrong station for two engines.** Test A took each engine's position from the mobilisation records'
"deployed from station". While Old Kent Road and Dockhead were rebuilt, their engines worked from Deptford but were
logged under their home station.

| Engine | Logged at | Really at | Dates |
|---|---|---|---|
| Old Kent Road (E351) | Old Kent Road | Deptford | 14 Oct 2013 to 24 Mar 2015 |
| Dockhead (E341) | Dockhead until Nov 2015, then Deptford | Deptford | 21 Mar 2015 to 10 May 2016 |
| Deptford (E361) | New Cross | New Cross | Oct 2013 to 9 May 2016 (Test A ended it on 15 Nov 2015) |

So Deptford station always had an engine, and Old Kent Road was an undetected real relocation.

Evidence, from three separate places:
- **Trip times.** Trips logged from Old Kent Road in 2014 got *shorter* the further the call was from Old Kent Road, and fit
  Deptford's site. The same check on every station and half-year with 80+ trips finds only these two stations wrong (4 of
  2,953 station-half-years), and none from 2017 to July 2026, so the data behind Part 2 shows no such error.
- **Who attended.** While Deptford's own engine was away, "Old Kent Road" and then "Dockhead" engines were first to about 60 %
  of calls in Deptford's area; before, each was first to under 10 %.
- **News reports.** Old Kent Road reopened on 24 March 2015, the same date the trip times give; its crews had worked from
  Deptford and Dockhead, and Dockhead's crews then moved to Deptford
  (https://www.se1.news/old-kent-road-fire-station-reopens-as-dockhead-shuts/,
  https://www.se1.news/dockhead-fire-station-firefighters-move-in-to-new-building/).

**Same method, true positions.** Areas, windows, travel models and recorded effects unchanged. With Test A's positions the
code gives Test A's predictions to 0.005 s. LightGBM with busy engines:

| Event | Recorded (s) | Predicted, as tested | Predicted, true positions | Error now |
|---|---:|---:|---:|---:|
| Leytonstone | +76.7 | +48.5 | +48.4 | -28 |
| Shadwell | +66.0 | +53.3 | +54.9 | -11 |
| Purley | +162.6 | +158.4 | +158.3 | -4 |
| Dockhead | +24.8 | -32.1 | **+10.4** | -14 |
| Plaistow | +74.2 | +72.6 | +72.3 | -2 |
| Deptford | -11.5 | +74.9 | **-10.4** | +1 |

Error per event 31.7 s → 10.2 s (all six models: 10.2-14.1 s). Overall +67.1 s → +42.5 s, against +49.4 [42.4, 56.9]
recorded. Dockhead's direction is now right.

Limits:
- **Not a pass.** The correction was made after seeing the results. Test A's official result is the fail in 3.4.
- The overall figure is only just inside the recorded range (42.5 against a lower end of 42.4).
- Deptford is now a check that nothing changed when nothing moved, not a relocation. The same holds for half of Dockhead:
  its engine had already moved in the "before" window (recorded +1.3 s, predicted +0.2 s). Against the "after" window,
  a real move, the model predicts too little: +20.5 s against +48.3 s recorded.
- The models still predict too little slowing in all five events that got slower.
- One coding error was found and fixed while writing this: an engine at its temporary base was first counted as a visitor
  there, which gave Deptford -47.1 s. The fix changes nothing when Test A's own positions are used.
- Old Kent Road's own area was not looked at for this diagnosis. Its prediction was then fixed in
  `docs/prediction_old_kent_road.md` and tested once (Test C, 3.6).

### 3.6 Test C: Old Kent Road's unlogged move (fixed prediction, run once 2026-12-14) — FAILED (2 of 3 marks)

Prediction and pass marks: `docs/prediction_old_kent_road.md`, committed (67fc0c7) and pushed to GitHub before any attendance
time in this area was looked at. Source: `scripts/okr_relocation_test.py`,
`data/figures/validation/relocations/okr_test/result.json`. Board figure: `data/figures/final/23_test_c.png`
(`scripts/plot_test_c.py`). All code checks passed first (largest gap 0.046 s).

While Old Kent Road's engine worked from Deptford, its area (5 cells, 764 calls) was **89.2 s slower [76.6, 101.9]** than
after it returned, relative to the rest of London. Primary model (LightGBM, busy engines): **+70.9 s**.

| Pass mark (all three needed) | Result |
|---|---|
| 1. Direction: recorded range entirely above 0 | **pass**: [76.6, 101.9] |
| 2. Size: +70.9 s inside the recorded range | **fail**: 5.7 s below its lower end |
| 3. Error: within 20 s | **pass**: 18.3 s too small |

| Compared with | Recorded (s) [95 %] | Predicted (s) |
|---|---|---:|
| Soon after the return | +84.5 [68.5, 100.3] | +65.8 |
| All stations home | +94.0 [78.5, 108.9] | +76.1 |

| Model (average of both windows) | Predicted (s) | Error (s) | Meets all three? |
|---|---:|---:|---|
| **LightGBM, busy (primary)** | **+70.9** | **-18.3** | **no (size)** |
| LightGBM, free | +77.3 | -11.9 | yes, but does not count |
| Road Kolesar, busy / free | +51.5 / +50.5 | -37.7 / -38.7 | no |
| Straight-line Kolesar, busy / free | +46.6 / +48.1 | -42.6 / -41.2 | no |
| Primary model if the log's position were right | +1.4 | -87.8 | (rival explanation) |

Reading:
- **Test C failed.** As fixed beforehand, a fail on size in the right direction means the models know that moving an engine
  matters, but not by how much. The primary model gave about four fifths of the recorded effect.
- The engine's true position (3.5) is supported: with the engine at Old Kent Road, as logged, the model expects almost no
  change (+1.4 s), far below the recorded range. This supports the cause found for Test A's misses. Test A stays a fail.
- The primary model again predicts too little slowing, as in every slowed event in 3.5. This pattern was noticed
  after the fact. It does not show that Part 2's gains are too small: those are gains from new sites in outer London.
- LightGBM with free engines would have met all three marks, but it was not the fixed primary model, and one event cannot
  show that one model is better than another.
- One event and 5 cells in inner London. The range covers chance in which calls happened, not other changes in the area.

---

## 4. Choosing the objective

### 4.1 Efficiency vs equal coverage (the α dial)

Source: `data/figures/placement/tradeoff_busy/tradeoff.csv` (busy engines, 2024 demand, all
calls). E = call-weighted average, Q = area average (each area once). Scores: 0 = today,
100 = best possible for that measure.

| Scenario | α | E (s) | Q (s) | Efficiency score | Equity score | Beats today on both |
|---|---|---|---|---|---|---|
| Today | – | 309.5 | 354.0 | 0 | 0 | – |
| Add 3 | 1 | 305.7 | 353.2 | 100 | 13 | yes |
| Add 3 | 0.5 | 307.4 | 348.6 | 55 | 86 | yes |
| Add 3 | 0 | 308.4 | 347.7 | 29 | 100 | yes |
| Move up to 10 | 1 | 304.6 | 353.0 | 100 | 8 | yes |
| Move up to 10 | 0.5 | 307.9 | 345.1 | 33 | 67 | yes |
| Move up to 10 | 0 | 315.3 | 340.8 | −118 | 100 | no |
| Full redesign | 1 | 304.3 | 358.6 | 100 | −26 | no |
| Full redesign | 0.5 | 307.6 | 344.3 | 37 | 55 | yes |
| Full redesign | 0 | 333.2 | 336.2 | −456 | 100 | no |

Same pattern for serious calls and fires in homes (full table in the CSV). Without busy
engines (`placement/tradeoff/`), every α from 0.25 to 1 beats today on both measures.

### 4.2 Average vs slowest calls

Source: `data/figures/placement/slow_calls/slow_calls.csv` (nearest engine free, 2024 demand).

| Scenario | Objective | Average (s) | Slowest 10 % (s) |
|---|---|---|---|
| Today | – | 281.9 | 406.7 |
| Move up to 10 | minimise average | 276.3 | 405.8 |
| Move up to 10 | minimise slowest 10 % | 284.2 | 394.9 |
| Full redesign | minimise average | 268.6 | 403.0 |
| Full redesign | minimise slowest 10 % | 287.3 | 398.6 |

Choice made: minimise the average (α = 1) with floors (slowest 10 %, the average and every
borough no worse than today), which keeps most of the efficiency gain without anyone losing.

Figures: `reports/weekly_2026-10-19/2_price_of_fairness.png`, `placement/tradeoff_busy/tradeoff.png`.

---

## 5. Recommended layouts

Source: `data/figures/placement/recommended/<scenario>/summary.json`. Rules: α = 1, busy
engines, slowest 10 % and average no worse than today, 10-minute cap, pumps move with
stations (142 in total), street refinement, every borough within the stated tolerance.
"Planning" columns are on 2024 demand with the solver's busy model; the last column is
2025 calls.

| Scenario | Borough tolerance | Average (s) | Slowest 10 % (s) | Area avg (s) | Eff. score | Equity score | Within 6 min | 2025 avg (s) | Solver |
|---|---|---|---|---|---|---|---|---|---|
| Today | – | 309.5 | 423.2 | 354.0 | 0 | 0 | 81.6 % | 311.7 | – |
| Add 1 | 1 s | 308.1 | 423.0 | 353.8 | 103 | 11 | 82.5 % | 310.5 | exact |
| Add 2 | 1 s | 307.5 | 423.0 | 353.7 | 87 | 10 | 82.5 % | 310.0 | exact |
| Add 3 | 1 s | 306.4 | 423.1 | 353.4 | 98 | 13 | 82.5 % | 308.9 | exact |
| Add 5 | 1 s | 304.5 | 421.5 | 351.9 | 106 | 30 | 83.5 % | 307.0 | exact |
| Move up to 5 | 1 s | 306.7 | 420.5 | 351.0 | 79 | 36 | 82.4 % | 308.9 | GA + swaps (fallback) |
| **Move up to 10** | **1 s** | **304.0** | **420.2** | **349.7** | **98** | **33** | **83.8 %** | **306.4** | exact |
| Move up to 10 | 0 s | 305.6 | 420.9 | 351.2 | 69 | 22 | 82.7 % | 308.0 | GA + swaps (fallback) |
| Move up to 10 | 5 s | 303.4 | 420.0 | 349.8 | 109 | 32 | 84.3 % | 306.2 | exact |
| Move up to 10 | none | 302.9 | 420.9 | 351.3 | 117 | 21 | 83.6 % | 305.7 | exact |
| Full redesign | 1 s | 293.3 | 409.5 | 338.0 | 144 | 73 | 86.8 % | 296.1 | GA + swaps (fallback) |
| Full redesign | none | 290.5 | 406.8 | 337.0 | 170 | 76 | 88.4 % | 293.7 | exact |

Scores above 100 come from street refinement after the solve. "GA + swaps" means the exact
solver found no layout within its time limit and the genetic algorithm plus swap search
supplied one, so it is not proven optimal.

Figures: per scenario `01_metrics_comparison.png`, `03_response_surface_map.png`,
`04_relocations.png`, `fire_station_plan_map.html`.

### 5.1 Screening other placement methods

Source: `scripts/placement_methods.py`, `data/figures/placement/methods/`. Chosen on 2024 calls, scored with the models on 2025 calls. 2026 is not used. Search: repeated best swap, with a limit on stations moved, no borough
or slowest-10 % floors, no street refinement. It is weaker than the exact planner, so compare these rows with each other, not with the table above.

Change from today in average attendance (s), busy-engine model:

| Stations moved (limit) | Average | Over 6 min objective | Average, away time kept apart | Average, many more sites |
|---|---|---|---|---|
| 5 | -2.80 | -3.03 | -2.77 | -3.45 |
| 10 | -4.86 | -4.52 | -4.63 | -5.25 |
| 15 | -6.12 | -5.88 | -5.99 | -6.88 |
| 20 | -7.12 | -6.61 | -6.96 | -7.55 |
| 30 | -8.51 | -8.16 | -8.44 | -9.76 |
| 40 | -9.50 | -9.07 (36 moved) | -8.77 | -11.07 |
| No limit (search stops) | -9.61 (41 moved) | -9.07 (36 moved) | -9.74 (56 moved) | -12.94 (53 moved) |

Candidate sites: 370 for the first three columns, 989 for the last.

The widest pool, under the other scores. The 95 % ranges are narrow (at most 0.3 s and 0.08 points either way) because they only cover which calls occur, not model error:

| Moved | Busy engines | Road | Kolesar | Learned dispatch | Slowest 10 % | Over 6 min, points | Over-6 calls avoided per year | Calls 30+ s faster | Calls 30+ s slower |
|---|---|---|---|---|---|---|---|---|---|
| 10 | -5.25 | -4.52 | -3.17 | -5.03 | +7.59 | -1.49 | 1,924 | 10.3 % | 3.3 % |
| 20 | -7.55 | -6.91 | -5.39 | -6.87 | +9.43 | -1.98 | 2,555 | 17.3 % | 7.8 % |
| 30 | -9.76 | -9.18 | -7.38 | -8.66 | +8.93 | -2.51 | 3,243 | 21.0 % | 9.3 % |
| 40 | -11.07 | -11.07 | -8.81 | -9.72 | +8.00 | -2.86 | 3,695 | 23.9 % | 11.6 % |
| 53 | -12.94 | -13.98 | -11.15 | -11.56 | +8.50 | -3.28 | 4,246 | 28.3 % | 13.8 % |

Moving second engines only, with every building kept (calculated from 2024 calls, not scored on 2025): 10 engines -0.84 s, and no further gain at 40. With a different arrangement in each period of the day: 10 engines -1.07 s, and
no further gain at 40.

Over-6-minute curve (logistic, attendance to chance, per cell): 33.0 % modelled against 31.9 % recorded in 2024. Calls avoided are modelled, not observed.

Reading:

- The number of stations moved matters far more than the method. No method moves Move 10 beyond about 5 s in this search.
- Optimising over 6 minutes directly adds almost nothing: -1.35 points at 10 moved against -1.29 for the average. Keeping away time apart also changes little.
- More candidate sites help most: 0.4 s at 10 moved, 1.3 s at 30, 3.3 s with no limit. The exact planner already refines sites within 1 km, and reaches -6.0 s at 10 moved, so the gain may not simply add to the planner's.
- Moving engines without moving buildings saves about 1 s at most.
- The search stops at 41 moved and -9.6 s on the standard sites, while the exact redesign reaches -18.0 s with 66 moved, or -15.6 s with 46 moved and the 1 s borough floor. So the search is well short of what is possible.
- Without a floor, the slowest 10 % get worse in every screened layout (+4 to +24 s). The exact planner's slowest-10 % floor would reduce the gains here. New sites are grid cells and are not checked for whether a station could be built.

---

### 5.2 Checks that inform placement

Source: `scripts/placement_analysis.py`, `data/figures/placement/analysis/`. Layouts use the screening search of 5.1, not the exact planner, and have no borough or slowest-10 % floors, so compare rows with each other.

**Does the model reproduce recorded calls? (2025)** Recorded 329 s; learned dispatch model 315 s. Removing gap calls gives 311 s; removing gap and empty-station calls gives 302 s. The size of the overall miss is about the size of the gap, but this does not prove the gap causes it.

| Period | Gap share | Recorded (s) | Recorded without gap calls (s) | All-day model (s) |
|---|---|---|---|---|
| Night 00-07 | 5.6 % | 329 | 323 | 313 |
| Morning 07-10 | 7.7 % | 315 | 306 | 314 |
| Midday 10-16 | 21.9 % | 341 | 309 | 315 |
| Evening 16-20 | 13.0 % | 339 | 318 | 316 |
| Late 20-24 | 8.5 % | 306 | 295 | 315 |

The model does not vary by hour here, so part of the period difference is traffic. It matches how often the nearest station responds (69.2 % vs 69.4 % recorded; by station ground, r = 0.92), so it gets the rate of diversion right but not the delay. It gives the recorded station an average chance of 57 %.

The error is uneven and persistent: average recorded minus model is +7 s within 5 km of central London, rising to +28 s beyond 20 km; across squares with 30+ calls it correlates 0.63 between 2024 and 2025. By station ground it ranges from -6.5 s (Chelsea) to +52 s (Woodford), and does not follow gap share (r = -0.04). Areas whose nearest station changes under the screened Move 10 have a smaller error (+4.6 s vs +19.0 s elsewhere). Outer-area closures are the least reliable.

**Does the gap follow the station, area, workload or engines?** 102 stations, 2021-25, 10:00-16:00. Share of variation in station-year gap share explained (weighted):

| Explained by (each with year) | R² |
|---|---|
| Year only | 0.04 |
| Workload | 0.20 |
| Area (distance from centre, local road distance, calls) | 0.31 |
| Number of engines | 0.42 |
| Engines + workload + area | 0.53 |
| Station identity | 0.81 |

Predicting a held-out year from the other years: station identity r = 0.81, engines + workload + area r = 0.67. In 180 1 km squares served by two stations, a station's gap share elsewhere predicts its share in the shared square: slope 0.88 [0.56, 1.15], where 1 means the station and 0 means the place. Neighbouring stations are only weakly alike once other factors are removed (r = 0.08). Within a station, years with more workload have a lower gap share: -1.4 points for 10 % more [-2.2, -0.7]. This could run backwards, since an engine that is away makes fewer trips. One-engine stations: 30.4 %; two-engine: 21.7 %. No station changed engine count, so the engine effect is not causal. No crew data exist, so a station-level trait is not proven to be crew or duties.

Reading: moving a station would probably not remove the gap, and lowering workload has no support as a fix. Whether the pattern would travel with a moved station cannot be tested here.

**Which savings hold up?** Choosing on each year 2021-24 and scoring on 2025 (s):

| Chosen on | Move 10 | Move 20 | Move 40 |
|---|---|---|---|
| 2021 | -5.19 | -7.83 | -9.93 |
| 2022 | -5.05 | -8.16 | -11.32 |
| 2023 | -5.50 | -7.99 | -11.13 |
| 2024 | -5.39 | -7.94 | -11.05 |

Wide site pool. Standard pool: -4.0 to -4.8, -6.6 to -7.1, -9.6 to -9.9. Sites chosen in two different years share on average 6.2 of 10 opened and 8.3 of 10 closed (wide pool). Reverting one move at a time, every move in Move 10 and Move 20 helps in every year 2021-25; contributions correlate 0.88-0.95 between 2024 and 2025. At 40 moves, 2 of 40 failed the 2021-23 check; dropping them changes 2025 by 0.08 s. Savings are spread out: in wide-pool Move 10 the best move gives 1.15 of 5.39 s, the best 5 give 3.11 s (58 %). Only demand changes between years; travel times are fixed, so this is not a test of the travel model.

**Where could stations go?** Local OpenStreetMap extract, 2025 score, searching only among allowed sites (wide pool; change in average, LightGBM):

| Rule for new sites | Sites | Move 10 | Move 20 | Move 40 | No limit |
|---|---|---|---|---|---|
| All | 887 | -5.48 | -7.78 | -10.95 | -13.33 (58 moved) |
| A: not parks, water, schools, hospitals etc.; road within 100 m; main road within 300 m | 624 | -5.12 | -7.61 | -11.01 | -11.75 (48) |
| B: A + commercial, industrial, retail or brownfield plot within 300 m | 481 | -5.08 | -7.17 | -10.59 | -11.60 (55) |
| C: B + site itself not on residential land | 180 | -4.49 | -6.73 | -8.39 (34) | -8.39 (34) |

Grouped together, 201 of 887 new wide-pool sites sit on excluded land. All 10 official Move 10 sites, and the Add 3 and redesign sites, pass the excluded-land and road checks; 8 of 10 Move 10 sites have a plot within 300 m. This checks land type only, not whether any plot is for sale, large enough or allowed by planning rules. Rule labels come from OSM and can be missing or out of date.

**Do engines and buildings need to move together?** One formula, moves chosen on 2024, scored on 2025 (standard pool). All layouts keep 142 engines.

| Option | Change in average (s) |
|---|---|
| Move engines only: 1 / 3 / 5 moves | -0.32 / -0.49 / -0.60 |
| Move engines only: no gain after 6 moves | -0.66 |
| Move 10, engines go with the building | -4.82 |
| Move 10, new sites get one engine, the spare goes to the nearest kept station | -4.76 |
| Move 10 + 9 further engine moves | -5.73 |
| Move 20, engines go with the building | -7.05 |
| Move 20 + 10 further engine moves | -8.44 |

Engines alone are not a substitute for moving stations, and they need not follow the building. As an addition, 9 or 10 engine moves add 0.9 to 1.4 s with no construction. The busy-engine formula does not model away time.

### 5.3 The limit of Move 10, with every protection removed

Source: `scripts/move10_limit.py`, `scripts/move10_polish.py`, `data/figures/placement/move10_limit/`. Busy engines, chosen on 2024, scored by the models on 2025. No slowest-10 %, average or borough floor, no 10-minute cap. "Quietest" means the 10 stations with
the fewest calls. "Central" means new sites within 8 km of Charing Cross, and outer stations are over 12 km from it.

Exact solver, no street refinement:

| Plan | Sites | Moved | Average | Road | Kolesar | Slowest 10 % | Calls 30+ s slower | Calls 120+ s slower |
|---|---|---|---|---|---|---|---|---|
| Free choice | 989 | 10 | -5.21 | -4.51 | -2.73 | +6.36 | 4.4 % | 0.57 % |
| Close the quietest, open anywhere | 989 | 10 | -3.75 | -2.72 | -1.73 | +18.81 | 4.2 % | 1.27 % |
| Close the quietest, open central | 989 | 10 | -1.62 | -0.78 | -0.23 | +35.27 | 5.5 % | 2.09 % |
| Close outer only, open central | 989 | 8 (10 allowed) | -1.72 | -0.94 | -0.89 | +25.27 | 5.2 % | 1.27 % |
| Close the quietest, open central | 370 | 10 | -1.22 | -0.31 | +0.07 | +35.44 | 5.1 % | 2.09 % |
| Close outer only, open central | 370 | 6 (10 allowed) | -1.64 | -0.91 | -0.85 | +19.56 | 3.2 % | 1.13 % |

The exact solver fixes busy rates in each round, so its layout need not be the best once they are recalculated. Improving the layouts under the full model (989 sites):

| Layout | 2024 demand | 2025 calls | Slowest 10 % | Calls 30+ s faster | Calls 30+ s slower |
|---|---|---|---|---|---|
| Search from the exact free-choice layout | -5.99 | -5.07 | +7.36 | 10.5 % | 4.0 % |
| Search from the planner's Move 10 | -5.96 | -5.30 | +6.20 | 9.4 % | 3.0 % |
| Search from today's stations | -6.07 | -5.25 | +7.59 | 10.3 % | 3.3 % |
| **Best Move 10 + street refinement** | **-7.00** | **-6.22** | +5.91 | 11.7 % | 3.2 % |
| Ceiling: add 10 stations, 2 new engines each, close none, street refinement | -13.94 | -13.87 | -8.67 | 13.8 % | 0.0 % |

Reading:

- Three different starts reach about -6.0 s on 2024 demand, and street refinement adds about 1 s. Removing every protection gives only about 0.2 s more on 2025 than the planner's Move 10 with the slowest-10 % floor (-6.02 s). That layout improves the slowest 10 % by 2.3 s on 2024 demand; this one worsens them by 5.9 s on 2025 calls.
- Moving outer stations to the centre is the weakest option, with no gain on Kolesar for the 370-site quietest plan. Forced to choose outer stations, the solver stops before 10 moves.
- The ceiling is a limit from the model, not a proof that Move 10 could reach it. The best layout found is less than half of it. Closing 10 stations costs about 7 s of what opening 10 gives.
- The 2025 scores are modelled and the search is not proven optimal, so about -6 s is the best found, not the true maximum.

### 5.4 Planner on the wider sites, moves against saving

Source: `scripts/recommended_placement.py --scenarios replace_10,replace_20,replace_30,replace_46,redesign --keep-boroughs 1 --no-references --demand-candidates 300 --spread-km 1.5 --solver-time 900 --out-dir data/figures/placement/recommended_wide`.
989 candidate sites, the same rules as section 5: busy engines, slowest 10 % and average no worse than today, 10-minute cap, every borough within 1 s, street refinement. Chosen on 2024 demand. LightGBM only.

| Stations moved | Average, 2025 calls | Average, 2024 demand | Slowest 10 % | Within 6 min (today 81.6 %) | Boroughs 5+ s better | Boroughs 1+ s worse | Solver |
|---|---|---|---|---|---|---|---|
| 10 | -5.8 s | -5.7 s | -4.0 s | 83.6 % | 12 | 0 | GA + swaps |
| 20 | -8.1 s | -8.1 s | -5.2 s | 84.5 % | 19 | 0 | GA + swaps |
| 30 | -12.8 s | -13.1 s | -7.8 s | 86.8 % | 24 | 0 | GA + swaps |
| 46 | -18.0 s | -18.5 s | -14.4 s | 88.0 % | 31 | 0 | GA + swaps |
| 64 (full redesign, no limit) | -20.6 s | -20.7 s | -16.0 s | 89.0 % | 31 | 0 | GA + swaps |

Same rules on the 370 standard sites: 10 moved -5.3 s, full redesign (46 moved) -15.6 s. The wider sites add 0.5 s at 10 moved and 5.0 s for the full redesign. Standard sites have not been run at 20 or 30 moved.

Reading:

- The exact solver found no valid layout within its limit in any of these runs, so every layout comes from the genetic algorithm and swap search and is not proven optimal. The gain from 20 to 30 moved (4.7 s) is larger than from 10 to 20 (2.3 s), which suggests the 20-move layout could improve, so the shape of the curve is not settled.
- Savings are modelled, not observed. Section 5.5 scores these layouts under the other travel models and land rules.
- Borough averages are protected, not individual streets.

### 5.5 The wider-site layouts under other models and land rules

Source: `scripts/score_wide_layouts.py`, `data/figures/placement/recommended_wide/rescore/`. Layouts of 5.4, chosen with LightGBM on 2024 demand and not solved again. Scored on 2025 calls with busy engines. Land rules as in 5.2. A new site that fails a rule moves to the nearest
unused passing candidate, keeping its engines, with no re-optimising or street refinement, so the rule rows are a cautious estimate.

Change in average attendance (s):

| Stations moved | LightGBM | Road | Kolesar | Rule B: LightGBM | Rule B: road | Rule B: Kolesar | Rule C: LightGBM | Rule C: road | Rule C: Kolesar |
|---|---|---|---|---|---|---|---|---|---|
| 10 | -5.76 | -4.56 | -2.57 | -5.17 | -4.21 | -2.46 | -4.02 | -3.38 | -2.02 |
| 20 | -8.10 | -7.83 | -4.59 | -8.02 | -7.74 | -4.82 | -7.05 | -7.16 | -4.43 |
| 30 | -12.76 | -10.71 | -6.17 | -11.52 | -10.05 | -6.26 | -10.35 | -9.13 | -5.55 |
| 46 | -17.98 | -14.95 | -8.64 | -16.70 | -14.15 | -8.38 | -14.76 | -12.46 | -7.65 |
| 64 (full redesign) | -20.59 | -17.19 | -8.64 | -18.11 | -15.64 | -8.87 | -14.91 | -12.72 | -6.60 |
| Standard sites: 10 | -5.31 | -4.56 | -2.33 | -4.77 | -4.21 | -2.25 | -4.76 | -4.08 | -2.21 |
| Standard sites: redesign (46) | -15.63 | -12.19 | -6.07 | -14.06 | -11.54 | -6.28 | -13.11 | -10.45 | -5.85 |

Every 95 % range is below 0. The ranges are about 0.1 to 0.25 s either way because they only cover which calls occur. The difference between models is the larger uncertainty. Rule A changes only one site, in the full redesign (-20.45, -17.02, -8.71).

New sites passing each rule:

| Layout | New sites | Rule A | Rule B | Rule C | Median move for Rule B |
|---|---|---|---|---|---|
| 10 | 10 | 10 | 8 | 7 | 0.99 km |
| 20 | 20 | 20 | 19 | 18 | 0.92 km |
| 30 | 30 | 30 | 23 | 23 | 0.94 km |
| 46 | 46 | 46 | 42 | 38 | 0.95 km |
| 64 | 64 | 63 | 53 | 49 | 0.73 km |

Who gains and loses, no land rule:

| Stations moved | Calls 30+ s faster (LightGBM) | Calls 30+ s slower: LightGBM / road / Kolesar | Slowest 10 %: LightGBM / road / Kolesar | Boroughs 1+ s worse: LightGBM / road / Kolesar | Worst borough: LightGBM / road / Kolesar |
|---|---|---|---|---|---|
| 10 | 9.1 % | 1.6 / 2.0 / 2.6 % | -4.45 / -5.49 / -4.49 s | 1 / 1 / 4 | +1.2 / +8.4 / +7.9 s |
| 20 | 13.0 % | 3.6 / 3.6 / 4.6 % | -4.83 / -6.81 / -4.79 s | 0 / 0 / 1 | +0.7 / +0.5 / +8.1 s |
| 30 | 19.4 % | 4.8 / 5.8 / 7.2 % | -7.39 / -7.74 / -5.62 s | 0 / 1 / 2 | +0.1 / +1.5 / +8.1 s |
| 46 | 28.8 % | 8.5 / 9.7 / 11.3 % | -13.54 / -10.45 / -7.38 s | 0 / 2 / 4 | +0.4 / +7.0 / +7.8 s |
| 64 | 32.6 % | 8.6 / 11.3 / 14.1 % | -15.38 / -12.68 / -6.86 s | 0 / 0 / 5 | -2.0 / -0.7 / +9.9 s |

With the learned dispatch model (LightGBM): -5.13, -8.00, -11.59, -16.20, -19.51 s for 10, 20, 30, 46, 64 moved.

Reading:

- Every layout wins under all three models, with or without Rule A or B, and the wider sites at least match the standard sites at both 10 moved and the redesign.
- Under Rule C at 10 moved, the standard sites do better than the wider sites (-4.76 vs -4.02 s, LightGBM), because the wider layout has more sites to move.
- The saving depends heavily on the model. On the wider-site layouts, road keeps 79 to 97 % of the LightGBM saving, and Kolesar keeps 42 to 57 %. The layouts were chosen with LightGBM, so its score is likely to be the most favourable of the three.
- Under Kolesar the redesign adds nothing beyond 46 moved (-8.64 s for both), and under Rule C the redesign adds little beyond 46 moved for LightGBM and road.
- The 1 s borough rule was enforced with LightGBM on 2024 demand, and it does not hold fully under other models: up to 5 boroughs are 1+ s worse, by up to about 10 s.
- Bigger plans also make more calls slower: 46 moved has 8.5 to 11.3 % of calls 30+ s slower.
- Rule C costs more because some sites move up to about 3.3 km with nothing else adjusted. There, some boroughs break the rule by up to +30 s (LightGBM). Re-optimising under the rule would be needed before quoting those rows as limits.
- The land rules use OpenStreetMap labels only. They do not show a plot is for sale, large enough or allowed by planning rules.

### 5.6 Option A: speeding up the slowest boroughs with no borough slower

Source: `scripts/targeted_areas.py`, `data/figures/placement/targeted/` (re-optimised under land rules: `targeted/rule_b/`, `targeted/rule_c/`).
The target rule and pass marks were written down before the run, in `docs/targeted_areas_rule.md`.

- **Targets:** the 5 boroughs with the slowest recorded average attendance in 2024 (1,000+ calls): Hillingdon 384.5 s, Havering 371.4 s,
  Enfield 366.5 s, Bromley 366.1 s, Redbridge 358.3 s. Recorded times only, so the choice does not depend on a model.
- **Layouts:** best-swap search on the 989 wider sites, chosen on 2024 demand with LightGBM and busy engines. Objective: the target boroughs'
  average. Every step keeps, on 2024 demand, every borough no worse at all (0 s), the London average no worse and the slowest 10 % no worse.
  "Citywide" uses the same search and limits but minimises the London average. "Planner" is the 1 s borough-floor layout of 5.4, not built for
  these boroughs. No street refinement on the searched layouts.
- **Scoring:** 2025 calls, busy engines, three travel models. Land rules as in 5.2: "shifted" moves failing sites to the nearest passing site
  (as in 5.5), "re-optimised" searches again using only passing sites.
- **Pass marks set in advance:** (1) target boroughs at least 10 s faster under all three models; (2) no borough 1+ s worse under any model.

Change in the target boroughs' average (s), 2025 calls, [95 % range from call sampling]:

| Layout | Moved | LightGBM | Road | Kolesar | London average (LightGBM / road / Kolesar) | Boroughs 1+ s worse (L / R / K) | Worst borough (L / R / K) |
|---|---|---|---|---|---|---|---|
| **Targeted, up to 10** | 10 | **-11.9** [-12.7, -11.2] | **-12.0** [-12.9, -11.2] | **-9.8** [-10.6, -8.9] | -2.4 / -2.3 / -2.0 | 0 / 0 / 0 | 0.0 / +0.6 / +0.5 |
| Targeted, up to 20 (search stopped) | 15 | -15.2 | -17.2 | -14.1 | -2.7 / -2.9 / -2.6 | 0 / 0 / 0 | 0.0 / +0.6 / +0.5 |
| Targeted 10, Rule B re-optimised | 10 | -12.2 | -14.3 | -10.8 | -2.3 / -2.5 / -2.0 | 0 / 0 / 0 | 0.0 / +0.1 / +0.5 |
| Targeted 20, Rule B re-optimised | 13 | -14.5 | -17.2 | -12.9 | -2.7 / -3.0 / -2.4 | 0 / 0 / 0 | 0.0 / +0.2 / +0.5 |
| Targeted 10, Rule C re-optimised | 10 | -7.1 | -7.5 | -4.5 | -2.5 / -2.7 / -2.1 | 0 / 0 / 1 | 0.0 / +0.1 / +7.0 (Havering) |
| Targeted 10, Rule B shifted | 10 | -10.7 | -11.4 | -7.1 | -2.3 / -2.4 / -1.7 | 0 / 0 / 1 | 0.0 / +0.2 / +2.2 |
| Targeted up to 20, Rule B shifted | 15 | -12.9 | -16.3 | -11.5 | -2.5 / -2.9 / -2.3 | 0 / 0 / 1 | 0.0 / +0.2 / +2.2 |
| Targeted up to 20, Rule C shifted | 15 | +3.9 | +4.6 | -0.4 | -0.7 / -0.6 / -1.3 | 3 / 3 / 4 | up to +36 |
| Targeted 10, Rule C shifted | 10 | 0.0 | +0.6 | -0.5 | -0.9 / -0.8 / -0.9 | 3 / 3 / 4 | up to +13 |
| Citywide, up to 10 | 10 | -6.2 | -8.6 | -6.2 | -4.2 / -4.8 / -3.7 | 0 / 0 / 2 | 0.0 / 0.0 / +6.0 |
| Citywide, up to 20 | 20 | -7.7 | -10.8 | -7.1 | -7.4 / -7.8 / -6.3 | 0 / 1 / 2 | 0.0 / +4.9 / +5.8 |
| Planner Move 10 (5.4) | 10 | -10.2 | -9.5 | -5.7 | -5.8 / -4.6 / -2.6 | 1 / 1 / 4 | +1.2 / +8.4 / +7.9 |
| Planner Move 20 (5.4) | 20 | -13.1 | -13.6 | -7.5 | -8.1 / -7.8 / -4.6 | 0 / 0 / 1 | +0.7 / +0.5 / +8.1 |

Each target borough, targeted up to 10 (LightGBM / road / Kolesar, s): Redbridge -19.7 / -25.3 / -18.4, Bromley -13.2 / -11.3 / -15.3,
Havering -19.9 / -14.2 / -7.4, Hillingdon -5.4 / -5.8 / -4.9, Enfield -4.7 / -7.0 / -4.4. Every target borough gains under every model.
The 10 moves close Biggin Hill, Bromley, Orpington, Harold Hill, Wennington, Hainault, Woodford, Ruislip, Heathrow and Edmonton and reopen
nearby, so they are mostly relocations within or next to the target boroughs.

Reading:

- **Against the pass marks, tests fixed in advance only.** The rule (`docs/targeted_areas_rule.md`) set two layouts (up to 10 and up to 20
  moves) and applied land rules B and C by moving failing sites to the nearest passing site ("shifted").

  | Pre-set test | (1) Targets 10+ s faster under all 3 models | (2) No borough 1+ s worse under any model |
  |---|---|---|
  | Up to 10 moves | Missed under Kolesar (-9.8 s, range -10.6 to -8.9) | Passed (worst +0.6 s) |
  | Up to 20 moves (stopped at 15) | **Passed** (-15.2 / -17.2 / -14.1) | **Passed** (worst +0.6 s) |
  | Up to 10, Rule B shifted | Missed under Kolesar (-7.1) | Missed under Kolesar (one borough +2.2 s) |
  | Up to 20, Rule B shifted | Passed (-12.9 / -16.3 / -11.5) | Missed under Kolesar (one borough +2.2 s) |
  | Rule C shifted (10 or 20) | Missed | Missed |

  So one pre-set test passes in full (up to 20 moves, no land rule), and the 10-move version misses by 0.2 s under one model. Once sites must
  be buildable under Rule B, no pre-set test passes in full.
- **Added after the first results, not set in advance:** searching again using only Rule B sites ("re-optimised"). It passes both marks at 10
  moves (-12.2 / -14.3 / -10.8 s) and at up to 20 (13 moved; -14.5 / -17.2 / -12.9 s). It is a fair analysis but must be labelled as decided
  after seeing results. The 2026 test (still unused) is where it can be tested as a fixed prediction.
- **How much comes from targeting.** The planner's ordinary Move 10 (5.4), not built for these boroughs, already speeds them up by
  -10.2 / -9.5 / -5.7 s. Targeting adds 1.7 / 2.5 / 4.1 s for the target boroughs, so the gain is largest under Kolesar, and keeps every borough
  protected. Against the planner Move 10 it costs London 3.4 / 2.2 / 0.6 s of average.
- **Not everyone is protected.** Borough averages are protected, single calls are not: 1.9 to 2.0 % of all calls are 30+ s slower in the targeted
  Move 10, against 21 to 25 % of target-borough calls 30+ s faster. The slowest 10 % of calls improve slightly under all three models
  (-0.1 / -1.9 / -1.0 s) without land rules, but get worse with Rule B shifted (+1.2 / -1.2 / +2.1 s).
- **Rerun check (2026-11-05).** The script was edited after the first run, to add `--rule`. The main case was rerun with the final script and
  every layout, score and borough file came out identical.
- The 0 s borough limit set with LightGBM held under the other two models (worst +0.6 s). The planner's 1 s limit did not (up to +8.4 s), and
  neither did the citywide search's (up to +6.0 s). Requiring no change at all, rather than 1 s, seems to make the protection travel across models.
- Against the citywide search with the same limits, targeting costs London 1.8 / 2.5 / 1.7 s of average (LightGBM: -2.4 against -4.2 s) and
  gives the target boroughs about twice the gain under LightGBM (-11.9 against -6.2 s), 1.4 times under road and 1.6 times under Kolesar. This
  is the "cost of fairness" to quote. An earlier figure of 2.3 s compared two other layouts: the planner's Move 10 without and with a 0 s
  borough floor (section 5).
- The strictest land rule (Rule C: site itself not residential) halves the gain even when re-optimised (-7.1 / -7.5 / -4.5 s), and Havering is
  7 s worse under Kolesar. Outer boroughs have few non-residential plots. Rule B, which only needs a commercial or industrial plot within 300 m,
  costs nothing once the search is re-run with it, but costs 1 to 3 s when failing sites are only shifted.
- The search is not proven optimal: Rule B re-optimised beat the unrestricted search under road and Kolesar, which a perfect search could not
  do. The "up to 20" search stopped at 15 moves. Savings are modelled, not observed. 2026 is not used.

### 5.7 Does the outer-London model error shrink the Part 2 saving?

Source: `scripts/outer_error_check.py`, `data/figures/placement/outer_error/`. 2025 recorded data only. Numbers from the
2026-11-23 rerun (commit 868fbf9), which scores the production model without its in-sample regime correction (that
correction was not fitted out of sample); the never-seen-stations model and the responder shares are unchanged by this.

The model under-predicts recorded attendance in outer London (5.2: +28 s beyond 20 km; +26.5 s in the target boroughs'
station grounds against +15.7 s elsewhere). A saving is the difference between two modelled times, so a fixed offset cancels.
Two things would not cancel: recorded time rising less than one second per modelled second, and the local station
responding less often than the model expects.

Drive time, 2025 first-engine trips from the home station, engine not busy (recorded on modelled, least squares, 95 % range
from resampling trips):

| Trips | n | Recorded minus model (s) | Slope, production model | Slope, never-seen-stations model |
|---|---:|---:|---|---|
| Target boroughs | 12,497 | +18.2 | 0.99 [0.97, 1.01] | 0.96 [0.94, 0.98] |
| Rest of London | 75,440 | +15.3 | 0.99 [0.98, 1.00] | 0.94 [0.93, 0.94] |

In the target boroughs the offset is the same at every trip length (+21, +18, +18, +12, +22 s across the five fifths of
modelled time). Per borough the slope is 0.96 to 1.08. Who responds: the local station sent the first engine on 74.9 % of
target-borough calls against 76.0 % modelled (ratio 0.986; rest of London 68.6 % against 68.1 %).

Scaling the target-borough savings by slope x ratio (a rough first-order check, not a re-score):

| Layout | Modelled (L / R / K) | Adjusted, production slope | Adjusted, never-seen slope |
|---|---|---|---|
| Targeted up to 10 | -11.9 / -12.0 / -9.8 | -11.7 / -11.7 / -9.6 | -11.3 / -11.4 / -9.3 |
| Targeted up to 20 | -15.2 / -17.2 / -14.1 | -14.8 / -16.8 / -13.8 | -14.4 / -16.3 / -13.4 |
| Rule B re-optimised 10 | -12.2 / -14.3 / -10.8 | -11.9 / -14.0 / -10.6 | -11.6 / -13.6 / -10.3 |

Reading: the outer-London error is mostly a fixed offset of about 18 s on the drive, plus about 8 s from dispatch and other
causes, and it shrinks the saving by 2 to 5 %. Absolute times in outer London are optimistic; the changes are not. Limits:
the slope is across trips, not a before-and-after test of a moved station; part of the offset may belong to particular
stations (Woodford +52 s, 5.2), and a new site's offset is unknown. The 2026 test repeats the slope check as a fixed
prediction (`docs/prediction_2026.md`).

### 5.8 Part 2 final test on 2026 (run once, 2026-11-05)

Source: `scripts/final_test_2026.py`, `data/figures/placement/final_test_2026/` (result.json, scores.csv, boroughs.csv).
Board figures: `12_part2_three_models.png` (includes 95% bootstrap CIs from `target_lo`/`target_hi`),
`13_part2_no_borough_worse.png`. Claim checksum: `scripts/verify_isef_claims.py`.
Prediction and pass marks fixed and committed first (`docs/prediction_2026.md`, commit c896434). Calls dated 1 January to
31 July 2026 (80,710 calls, 10,992 in the target boroughs). Scoring as 5.6; only the calls counted changed.

**Main layout (Rule B targeted Move 10), change in the target boroughs (s), [95 % range from call sampling]:**

| Model | 2026 | 2025 (5.6) | London average | Boroughs 1+ s worse | Worst borough (s) |
|---|---|---|---|---|---|
| LightGBM | **-13.7** [-14.4, -12.9] | -12.2 | -2.4 | 0 | 0.0 |
| Road Kolesar | **-16.1** [-16.9, -15.3] | -14.3 | -2.8 | 0 | +0.1 |
| Straight-line Kolesar | **-13.0** [-13.8, -12.1] | -10.8 | -2.2 | 0 | +0.4 |

Drive-time slope in the target boroughs (2026 first-engine trips from the home station, engine not busy, 7,602 trips):
1.04 [1.01, 1.07]; recorded minus model +21.3 s (2025: 1.00 and +17.8 s).

| Prediction | Pass mark | Result |
|---|---|---|
| 1. Targets faster | at least 10 s under all three models | **Pass** (-13.7 / -16.1 / -13.0) |
| 2. No borough slower | no borough 1+ s worse under any model | **Pass** (worst +0.4 s) |
| 3. Model error does not shrink the saving | slope 0.9 to 1.1 | **Pass** (1.04) |

All other layouts, reported as fixed (target-borough change, L / R / K; boroughs 1+ s worse L / R / K):

| Layout | Moved | Target boroughs | London | Boroughs 1+ s worse |
|---|---|---|---|---|
| Rule B targeted, up to 20 | 13 | -15.5 / -18.4 / -14.2 | -2.8 / -3.2 / -2.6 | 0 / 0 / 0 |
| Targeted up to 10 | 10 | -14.5 / -15.1 / -13.0 | -2.7 / -2.8 / -2.5 | 0 / 0 / 0 |
| Targeted up to 20 | 15 | -16.1 / -18.5 / -15.5 | -2.9 / -3.2 / -2.8 | 0 / 0 / 0 |
| Citywide Move 10 | 10 | -7.1 / -9.8 / -7.5 | -4.5 / -5.2 / -4.1 | 0 / 0 / 2 (up to +6.3) |
| Planner Move 10 (5.4) | 10 | -11.5 / -10.8 / -6.8 | -6.1 / -4.9 / -2.8 | 0 / 1 / 3 (up to +7.7) |
| Planner Move 20 (5.4) | 20 | -13.2 / -13.7 / -7.6 | -8.3 / -8.0 / -4.7 | 0 / 0 / 2 (up to +8.6) |

Reading:

- The fixed prediction passed in full. Every targeted layout kept every borough within 1 s under all three models; the
  citywide and planner layouts again did not under Kolesar. The protection carrying across models is the most stable result
  of Part 2 (2025 and 2026).
- Gains were larger than in 2025 under every model (1.5 to 2.2 s more). 2026 covers only January to July, so part of this may
  be the season or the mix of calls; it should not be quoted as an improvement over time.
- 1.5 to 1.8 % of calls are 30+ s slower with the main layout; borough averages are protected, single calls are not.
- The drive-time slope (1.04) is slightly above 1, so if anything the model slightly under-states the savings in the target
  boroughs. The offset grew to +21 s.
- Still modelled: the layouts are scored on 2026 calls with travel models; no station has actually moved. The test checks that
  the result holds on new calls and that the model's outer-London error stays a fixed offset, not that the stations would
  perform as modelled once built.

**What the saving means against LFB's own target (added 2026-11-06, after the test; not a pass mark).** LFB's attendance
standard is a first engine in 6 minutes (360 s) on average, committed London-wide and aimed at in every borough. Four of the
five target boroughs missed it in 2024. Recorded 2024 borough average plus the main layout's modelled change (from
`final_test_2026/boroughs.csv` and `final_test_2026/check_2025/boroughs.csv`), in s, LightGBM / road / Kolesar:

| Borough | Recorded 2024 | With main layout, 2025 calls | With main layout, 2026 calls | Under 360 s? |
|---|---|---|---|---|
| Hillingdon | 384.5 | 379.8 / 376.6 / 381.1 | 379.3 / 376.3 / 381.0 | No |
| Havering | 371.4 | 351.5 / 348.4 / 357.0 | 344.7 / 338.4 / 345.9 | **Yes, all models, both years** |
| Enfield | 366.5 | 361.8 / 359.5 / 362.1 | 363.3 / 361.2 / 363.4 | Road 2025 only |
| Bromley | 366.1 | 358.5 / 361.4 / 357.0 | 357.8 / 361.2 / 355.8 | LightGBM and Kolesar only |
| Redbridge | 358.3 | 329.1 / 323.4 / 331.1 | 327.7 / 322.2 / 330.7 | Already under |

- The 13-16 s average hides an uneven gain: 25-36 s in Havering and Redbridge in 2026, 3-10 s in the other three.
- Havering moves inside the target under every model in both years; Bromley sits on the line; Hillingdon and Enfield stay
  outside it. Ten relocations do not close the gap for the two slowest-improving boroughs.
- This mixes a recorded baseline with a modelled change, so the "with layout" times are estimates. The model's outer-London
  offset (about 18-21 s, 5.7) cancels in the change but not in the baseline, which is why the recorded 2024 baseline is used.
- The 360 s target is a borough average. It says nothing about single calls, and LFB does not commit to it below
  borough level.

### 5.8b Target-count sensitivity (after the fact, 2026-12-09)

Source: `scripts/target_count_sensitivity.py`, `data/figures/placement/target_count_sensitivity/`. Same Rule B Move-10
layout and 2026 borough deltas as 5.8; only the *set* of “target” boroughs changes (k = 3, 5, 7 slowest from recorded
2024). Pre-registered test remains k = 5.

| k | LightGBM | Road | Kolesar | ≥10 s under all 3? | Any borough ≥1 s worse? |
|---|---:|---:|---:|---|---|
| 3 (after fact) | −11.0 | −14.6 | −9.9 | No (Kolesar −9.9) | No |
| **5 (pre-registered)** | **−13.7** | **−16.1** | **−13.0** | **Yes** | **No** |
| 7 (after fact) | −10.1 | −11.9 | −9.6 | No (Kolesar −9.6) | No |

Reading: protection (“no borough worse”) is stable. The 10 s bar is tightest under straight-line Kolesar and is why
k = 5 was the right pre-registered size — k = 3 and k = 7 miss that model by under a second. Not a new pass mark.

### 5.9 Beyond the average: calls over 6 minutes (exploratory, after Part 2, 2026-11-18)

Asked for at the second eMentor meeting. Not a pass mark; nothing here changes 5.8. Source: `scripts/beyond_average.py`,
`data/figures/placement/beyond_average/` (stats.csv, beyond_average.png). Final pack copy:
`data/figures/final/24_beyond_average.png` (`scripts/plot_beyond_average_final.py`). Same 2026 calls as 5.8 (1 January to 31 July).
Each call's time after a change = its recorded first-engine time + the modelled change for its 0.9 km cell, so the "today"
numbers are recorded and only the change is modelled. Check: the mean change reproduces 5.8 exactly (-13.7 / -16.1 / -13.0).

**Calls whose first engine took over 6 minutes, change from today (L / R / K):**

| Layout | 5 target boroughs (today 5,629) | London (today 29,227) |
|---|---|---|
| Rule B targeted Move 10 (main) | **-504 / -545 / -402** | -635 / -667 / -497 |
| Rule B targeted, up to 20 | -635 / -661 / -484 | -806 / -810 / -622 |
| Citywide Move 10 | -225 / -299 / -246 | **-1,082 / -1,137 / -932** |

By borough (main layout, LightGBM): Redbridge 871 to 679, Havering 1,031 to 838, Hillingdon 1,443 to 1,362, Bromley
1,244 to 1,212, Enfield 1,040 to 1,034. Over 8 minutes 2,356 to 2,207; over 10 minutes 1,004 to 944.

**Targeting beats spreading the same 10 moves across London.** The London-wide Move 10 cuts more over-6-minute calls across
London (-1,082 vs -635, LightGBM), but only -225 in the target boroughs, against -504 for the targeted layout. The same holds
under all three models. Where the problem is concentrated, narrowing the scope buys more than twice the improvement there,
which backs the decision to target the slowest boroughs.

**The whole distribution, 5 target boroughs, main layout (today recorded; faster by, range over the three models):**

| Measure | Today | Faster by |
|---|---|---|
| Median | 365 s | 14-18 s |
| Mean | 389 s | 13-16 s |
| Mean without the slowest 5 % | 365 s | 13-16 s |
| 90th percentile | 587 s | 8-11 s |
| 95th percentile | 686 s | 5-6 s |
| Slowest 10 % (mean) | 735 s | 7-11 s |
| Slowest 5 % (mean) | 839 s | 6-11 s |

- The gain is mostly in the middle of the distribution. The target-borough median sits right at 360 s, so a 15 s shift
  carries many calls just over the line under it; the slowest calls (8-14 minutes) improve far less and are likely slow for
  reasons placement does not reach (busy engines, remote addresses).
- The saving is concentrated: removing the 5 % of target calls that gain most drops the mean saving to 6-9 s; those calls
  gain about 2-2.5 minutes each.
- Hillingdon calls over 8 minutes rise slightly (583 to 592, LightGBM) even though its average improves.
- Limitation: every call in a 0.9 km cell gets the same change, so this does not model which single calls get faster.

**Independent recount with the street PDF simulator (2026-11-19).** Source: `scripts/simulate_calls_over_6min.py`,
`data/figures/placement/simulated_over_6min/` (counts.csv, summary.json). Every 2026 call is simulated from scratch, today
and under each layout, with the per-street simulator of 1.1b3 (responder = nearest open station by simulator time, or the
second-nearest with the Part 2 Erlang busy chance; drive = street-route time x a drawn ratio; turnout = station median + a
drawn deviation). 200 paired draws per call; ranges are 95 % over draws. It shares only the busy model with LightGBM.

| Calls over 6 minutes | Recorded today | Simulated today | Main layout, simulator | Main layout, recorded + LightGBM change (L / R / K) |
|---|---:|---:|---:|---:|
| 5 target boroughs | 5,629 | 5,440 | **-596** [-648, -544] (-11 %) | -504 / -545 / -402 |
| London | 29,227 | 27,918 | -827 [-891, -765] | -635 / -667 / -497 |
| Redbridge | 871 | 814 | -233 | -192 (L) |
| Havering | 1,031 | 965 | -188 | -193 (L) |
| Hillingdon | 1,443 | 1,424 | -70 | -81 (L) |
| Enfield | 1,040 | 1,018 | -53 | -6 (L) |
| Bromley | 1,244 | 1,220 | -52 | -32 (L) |

Other layouts, target boroughs / London: Rule B up to 20 -683 / -937; Citywide Move 10 -387 / -1,509.

- The simulator reproduces today's count within 3 % (5,440 against 5,629 recorded) without being fitted to it; its
  average is 14 s low, the known outer-London under-prediction (5.7).
- The two methods agree on direction, size and which boroughs gain: about a 9-11 % cut in the target boroughs, largest
  in Redbridge and Havering, small in Hillingdon, Enfield and Bromley. The simulator's cut is somewhat larger.
- The targeting result holds under the simulator too: targeted Move 10 cuts -596 in the target boroughs against -387 for
  the London-wide Move 10, which in turn cuts more across London (-1,509 against -827).

**Can more calls be brought under 6 minutes?** Source: `scripts/explore_calls_under_6min.py`,
`data/figures/placement/calls_under_6min/` (scores.csv and layouts). Exploratory search on 2024 calls, scored on the same 2026
calls. "count" layouts aim directly at the number of target-borough calls over 360 s (smoothed) instead of borough averages.
All count layouts keep the protections (no borough average worse, London average and slowest 10 % no worse, on 2024).
"Engines from elsewhere" = each new station takes the second engine of the nearest two-engine station (London's engine count
fixed); "new engines" adds one per station. Calls over 6 minutes in the 5 target boroughs, change from 5,629 (L / R / K):

| Layout | Change | Worst other borough (s) | London over 6 min (from 29,227) |
|---|---|---|---|
| Main layout, Move 10 (5.8) | -504 / -545 / -402 | 0.0 / +0.1 / +0.4 | -635 / -667 / -497 |
| Move 10, aimed at the call count | -509 / -520 / -436 | 0.0 / +0.6 / +0.4 | -662 / -658 / -585 |
| Move 20, aimed at the call count (12 moved) | -618 / -645 / -543 | 0.0 / +0.6 / 0.0 | -869 / -873 / -767 |
| Add 5, engines from elsewhere, aimed at averages (5.10) | -583 / -627 / -592 | **+14.8 / +14.4 / +12.9** (Hounslow) | -462 / -503 / -528 |
| Add 5, engines from elsewhere, aimed at the call count | **-680 / -688 / -628** | 0.0 / +0.4 / 0.0 | -729 / -742 / -703 |
| Add 5, new engines, aimed at averages (5.10) | -759 / -795 / -720 | 0.0 / 0.0 / 0.0 | -971 / -999 / -916 |
| Add 5, new engines, aimed at the call count | **-833 / -863 / -766** | 0.0 / 0.0 / 0.0 | -886 / -914 / -820 |

- Aiming the 10 moves at the call count instead of averages barely changes the result (-509 vs -504, LightGBM): moving
  stations stalls at about a 9 % cut.
- **Adding 5 stations with engines taken from elsewhere cuts 628-688 calls (11-12 %) when aimed at the call count, with no
  borough worse.** The earlier average-aimed version cut fewer and made Hounslow 13-15 s slower; the protections fix that.
- Five new engines cut the most, 766-863 (14-15 %). The count-aimed version leaves Havering unchanged (1,031) and takes
  its gain in Redbridge, Bromley and Hillingdon instead.
- Exploratory search, not proof of the best layout. Land, cost and staffing of new stations are not modelled; "engines from
  elsewhere" leaves the donor station with one engine.

**Second, independent check on every threshold result (street PDF simulator, 2026-11-20).** Source:
`scripts/simulate_threshold_checks.py`, `data/figures/placement/simulated_thresholds/` (counts.csv, comparison.csv,
cell_chance.csv, summary.json, chance_within_6min_map.png). Same simulator, busy model, calls and paired draws as the recount
above (the main layout reproduces it exactly); every layout in this section, pumps as in Part 2 or by the same rule
(PumpPlan; it matches Part 2's saved pumps on 100 % of stations). Calls over 6 minutes, change from today:

| Layout | 5 target boroughs: recorded + change (L / R / K) | Simulator [95 %] | London: recorded + change (L / R / K) | Simulator |
|---|---|---|---|---|
| Main layout, Move 10 (5.8) | -504 / -545 / -402 | **-596** [-648, -544] | -635 / -667 / -497 | -827 |
| Rule B targeted, up to 20 | -635 / -661 / -484 | -683 [-743, -630] | -806 / -810 / -622 | -937 |
| Citywide Move 10 | -225 / -299 / -246 | -387 [-435, -342] | -1,082 / -1,137 / -932 | -1,509 |
| Move 10, aimed at the call count | -509 / -520 / -436 | -667 [-726, -617] | -662 / -658 / -585 | -959 |
| Move 20, aimed at the call count | -618 / -645 / -543 | -781 [-844, -717] | -869 / -873 / -767 | -1,205 |
| Add 5, engines from elsewhere, averages | -583 / -627 / -592 | -770 [-808, -731] | -462 / -503 / -528 | -690 |
| Add 5, engines from elsewhere, call count | -680 / -688 / -628 | -709 [-764, -657] | -729 / -742 / -703 | -887 |
| Add 5, new engines, averages | -759 / -795 / -720 | -923 [-965, -878] | -971 / -999 / -916 | -1,248 |
| Add 5, new engines, call count | -833 / -863 / -766 | **-966** [-1,012, -910] | -886 / -914 / -820 | -1,076 |

Over 8 and 10 minutes, 5 target boroughs (main layout): simulator -269 [-312, -227] and -68 [-97, -38], against
-149 / -200 / -110 and -60 / -69 / -45.

- **Every threshold result is confirmed in direction.** All 9 layouts cut calls over 6 minutes under both methods, and the
  borough-level pattern matches (for example Redbridge and Havering gain most from the main layout; the count-aimed new-engine
  layout leaves Havering unchanged under both).
- **The simulator's cuts are larger in every case** than recorded + modelled change: 4-32 % above LightGBM in the target
  boroughs for 8 of 9 layouts, and 72 % for Citywide Move 10 (-387 against -225). A likely reason: recorded + change gives every call in a 0.9 km cell the same shift, while the simulator lets
  individual calls near the line cross it. Report the recorded + change numbers as the main figures (more conservative) and
  the simulator as the check.
- **Rankings agree, with one exception.** Under the simulator, Add 5 with engines from elsewhere aimed at averages (-770)
  edges out the call-count version (-709), the reverse of LightGBM. The call-count version is still preferred: it is the one
  with no borough worse (the averages version makes Hounslow 13-15 s slower). Targeting beats citywide under both.
- **Caveat on the slow tail.** The simulator under-counts today's slowest calls: over 8 minutes 2,059 against 2,356
  recorded, over 10 minutes 663 against 1,004 (5 target boroughs). Its over-6-minute count is close (within 3 %), so the
  6-minute check is solid; the 8- and 10-minute checks are weaker.

**Chance of arrival within 6 minutes, maps** (`chance_within_6min_map.png`; per 0.9 km cell, the share of its 2026 calls x
200 draws arriving within 360 s). The single prediction can't give this; the simulator can.

| Chance within 6 min | Recorded | Simulated today | Main layout | Add 5 new engines (call count) |
|---|---:|---:|---:|---:|
| 5 target boroughs | 48.8 % | 50.5 % | 55.9 % | 59.3 % |
| London | 63.8 % | 65.4 % | 66.4 % | 66.7 % |
| Redbridge / Havering | 52.7 / 48.6 % | 55.8 / 51.9 % | 68.5 / 61.3 % | 70.6 / 51.9 % |
| Hillingdon / Enfield / Bromley | 44.7 / 51.5 / 48.0 % | 45.4 / 52.5 / 49.0 % | 48.1 / 55.0 / 51.2 % | 59.2 / 60.5 / 55.9 % |

- The main layout raises the chance in the target boroughs from about 51 % to 56 %. Cells with more than 1 point gain hold
  8,501 calls (average +12.6 points; up to +54 points).
- **Not every area gains.** Cells next to a station that moves away lose: 2,513 calls sit in cells more than 1 point worse,
  on average -10.3 points (worst -44). They are in Enfield (908), Havering (603), Barking and Dagenham (539), Redbridge
  (226), Hillingdon (160) and Waltham Forest (77). Part 2's "no borough worse" protects borough averages, not every street;
  the maps make this visible, and it should be stated alongside the headline.

### 5.10 Can all 5 target boroughs get under a 6-minute average? (exploratory, after Part 2, 2026-11-15)

Source: `scripts/explore_all_targets_under_6min.py`, `data/figures/placement/all_targets_6min/` (scores.csv, layouts,
summary.json, all_targets_6min.png). Not pre-registered; nothing here changes 5.8. A borough is "under 6 minutes" when its
recorded 2024 average + the modelled change is below 360 s (the reading of 5.8). Searched on 2024 demand with LightGBM and
busy engines; scored on 2025 calls under LightGBM / road Kolesar / straight-line Kolesar.

- **Move up to k stations** (k = 5 to 40), same engines, with Part 2's protections (no borough average worse, London
  average and slowest 10 % no worse). Objective: total seconds the 5 boroughs sit over 360 s.
- **Add n stations, closing none** (greedy, one at a time) until every target borough is under 360 s. "Engines from
  elsewhere": each new station takes the second engine of the nearest two-engine station. "New engines": one new engine each.

Average first-engine attendance (s), LightGBM (road / Kolesar for the deciding rows):

| Layout | Hillingdon | Havering | Enfield | Bromley | Redbridge | All under 360 s | Worst other borough |
|---|---:|---:|---:|---:|---:|---|---|
| Recorded 2024 | 384.5 | 371.4 | 366.5 | 366.1 | 358.3 | no | |
| Move 5 | 379.1 | 362.3 | 361.8 | 362.2 | 358.3 | no | 0.0 s |
| Move 10 to 40 (search stops at 7 moves) | **379.1** | 354.2 | 361.8 | 358.5 | 352.0 | no | 0.0 s |
| Add 4, new engines | 364.9 | 338.7 | 342.4 | 348.1 | 358.3 | no | 0.0 s |
| Add 5, engines from elsewhere | 353.2 | 339.7 | 344.1 | 348.1 | 358.3 | **yes** (all 3 models) | **+15.7 s** (Hounslow; road +15.3, Kolesar +13.7) |
| Add 5, new engines | 347.5 | 338.7 | 342.4 | 348.1 | 358.3 | **yes** (all 3 models) | 0.0 s |

- **Moving stations cannot do it.** However many moves are allowed, the protected search stops after 7 and Hillingdon
  stays at about 379 s (379.1 / 378.7 / 379.6); Enfield also stays just over (361.8 / 359.5 / 362.1). Any further move that
  helps Hillingdon makes another borough slower.
- **Adding 5 stations does it, under all three models.** With 5 new engines no other borough gets slower and London's
  average improves by 4.0 s (3.8-4.3). The fifth station is the one that brings Hillingdon under (364.9 to 347.5).
- With engines taken from elsewhere it also gets all 5 under, but Hounslow becomes 13.7-15.7 s slower, breaking the
  no-borough-worse rule; the call-count search in 5.9 finds a version with no borough worse (cutting 628-688 slow calls)
  but it was not aimed at the averages.
- Land, cost and staffing of new stations are not modelled; borough averages here are recorded 2024 + modelled change,
  scored on 2025, not a 2026 test.

---

## 6. Do the layouts hold up under other travel time models?

Source: `data/figures/placement/layout_scoring/scores.csv` (`scripts/score_layouts.py`).
2025 calls, dispatch model (retrained 2026-10-23), 1000 bootstrap resamples. Today: LightGBM 314.9 s,
Kolesar road 324.5 s, Kolesar straight 330.1 s.

Change in average (s); a layout "wins" if the interval is below 0 under all three models.

| Layout | LightGBM | Kolesar road | Kolesar straight | Wins under all 3 | Slowest 10 % no worse under all 3 |
|---|---|---|---|---|---|
| Add 1 (1 s) | −1.2 | −0.8 | −0.3 | yes | yes |
| Add 2 (1 s) | −1.4 | −1.1 | −0.6 | yes | yes |
| Add 3 (1 s) | −2.1 | −1.6 | −1.0 | yes | no (+0.0) |
| Add 5 (1 s) | −3.7 | −3.0 | −2.0 | yes | yes |
| Move up to 5 (1 s) | −2.4 | −2.4 | −1.4 | yes | yes |
| **Move up to 10 (1 s)** | **−5.6** | **−4.6** | **−2.2** | **yes** | **yes** |
| Full redesign (1 s) | −14.4 | −10.7 | −4.7 | yes | yes |
| Full redesign (no borough rule) | −16.8 | −12.1 | −5.2 | yes | yes |
| Add 3, sites chosen by Kolesar road | −2.1 | −2.0 | −1.3 | yes | yes |
| Move 10, sites chosen by Kolesar road | −3.5 | −4.8 | −2.7 | yes | no (+2.5) |
| Move 10, sites chosen by Kolesar straight | −2.9 | −3.1 | −3.5 | yes | yes |

Move up to 10 (1 s), slowest 10 %: LightGBM −4.2 [−4.5, −4.0], Kolesar road −4.7 [−5.1, −4.3], Kolesar straight −3.6 [−4.0, −3.3].

Every LightGBM-chosen layout beats today under all three models. Gains are largest under
LightGBM (the model that chose them) and smallest under the straight-line formula, so the
spread between models is the honest uncertainty on the size of the gain.

Figures: `reports/weekly_2026-10-19/3_three_models.png`, `placement/station_sweep.png`.

---

### 6.1 Neutral test: hidden stations scored on recorded trips

The table above is scored by the same models that choose the layouts. This test is not
(`scripts/neutral_siting_test.py`, `data/figures/validation/neutral_siting/`). Twenty of today's
102 stations are hidden; all models are refit without their trips (2021–24), so they look like
new sites; 82 stay open; each model picks k of the 20 on 2024 calls with the project's solver and
busy engines. Picks are scored with recorded 2025–26 drive times from those stations (half the
trips choose the fastest open station, the other half give its time, then the reverse). 20 hidden
groups (4 splits of 5); 98 % of calls could be scored; average with the 82 alone is about 362 s.

Average seconds saved compared with the 82 stations alone:

| Sites picked | LightGBM | Kolesar road | Kolesar straight | Random | Hindsight (rough limit) |
|---|---|---|---|---|---|
| 3 of 20 | 7.08 | 6.74 | 6.86 | 4.20 | 7.50 |
| 5 of 20 | 10.79 | 10.20 | 10.59 | 6.96 | 11.22 |
| 10 of 20 | 18.16 | 17.97 | 18.01 | 13.74 | 18.47 |

LightGBM's extra saving, [95 % interval across groups], and groups won / tied / lost:

| Sites picked | vs road | W/T/L | vs straight | W/T/L | Sites shared with road, straight |
|---|---|---|---|---|---|
| 3 of 20 | +0.34 [−0.00, 0.69] | 8/11/1 | +0.22 [−0.10, 0.57] | 7/9/4 | 2.55, 2.45 |
| 5 of 20 | +0.59 [0.26, 0.95] | 10/10/0 | +0.20 [−0.26, 0.67] | 8/5/7 | 4.45, 3.85 |
| 10 of 20 | +0.19 [−0.01, 0.39] | 9/8/3 | +0.15 [−0.18, 0.44] | 13/2/5 | 9.25, 8.60 |

With the learned dispatch model deciding who responds (unrecorded pairs filled from a curve on the
held-out trips), the extra saving is smaller: vs road +0.09, +0.33 [0.06, 0.58], −0.02; vs straight
+0.14, +0.09, −0.17 (only 5 of 20 vs road has an interval above zero).

**Which of two stations arrives first** (2025–26 calls with engines from two home stations; each
station predicted by a model that never saw it; split 1 only):

| Pairs | Number | LightGBM right | Road right | Straight right |
|---|---|---|---|---|
| All | 118,398 | 80.0 % | 80.2 % | 78.8 % |
| Road distances within 25 % | 35,745 | 60.9 % | 61.5 % | 58.3 % |

LightGBM minus road: −0.2 points [−0.37, −0.06] on all pairs, −0.6 [−1.12, −0.20] on close pairs.
LightGBM minus straight: +1.2 [1.04, 1.45] and +2.6 [2.01, 3.27].

Reading: the hypothesis gets weak support. LightGBM's picks were never significantly worse and
sometimes slightly better, but mostly the same sites, and the difference is under 1 s. Choosing with
any model matters far more (3 to 4 s better than random). LightGBM predicts times better
(section 1.2) but does not order two stations better than road distance, and placement depends on order.

Limits: candidates are real stations rather than free grid sites, where models could differ more;
only part of the network changes; groups share stations across splits, so intervals are a little narrow;
six comparisons were made without correction; second engines are not a random sample of trips.

---

## 7. Robustness: time of day, severity, borough, income

Source: `data/figures/placement/robustness/` (`scripts/placement_robustness.py`), rerun
2026-11-01 with the current dispatch model. 2025 calls; LightGBM rows use travel times for each period's hour and the hourly dispatch
model; Kolesar rows have no hour. 500 bootstrap resamples (100 for boroughs).

### 7.1 Time of day (LightGBM): change in average, [95 % interval]

| Period | Calls | Today (s) | Add 3 | Move up to 10 | Full redesign |
|---|---|---|---|---|---|
| Night 00–07 | 21,939 | 287.0 | −1.8 [−1.9, −1.6] | −4.7 [−5.0, −4.4] | −12.0 [−12.6, −11.5] |
| Morning rush 07–10 | 12,320 | 318.2 | −2.2 [−2.4, −2.0] | −4.6 [−5.1, −4.1] | −13.7 [−14.4, −12.9] |
| Day 10–16 | 38,789 | 330.4 | −2.0 [−2.1, −1.9] | −5.5 [−5.7, −5.3] | −15.8 [−16.2, −15.4] |
| Evening rush 16–20 | 30,027 | 325.9 | −1.7 [−1.8, −1.6] | −5.3 [−5.6, −5.0] | −14.4 [−14.9, −13.9] |
| Evening 20–24 | 26,193 | 296.4 | −1.5 [−1.6, −1.4] | −4.9 [−5.2, −4.6] | −12.7 [−13.2, −12.2] |
| All day | 129,268 | 314.0 | −1.8 | −5.1 | −14.0 |

Slowest 10 % by period: move up to 10 and the redesign improve in every period (−3.2 to
−5.9 s and −11.9 to −15.7 s). Add 3 makes the slowest 10 % 0.1–0.3 s worse at night and in
both rush hours (the floor holds all day, not in every period).

### 7.2 Call severity: change in average (s)

| Calls | Add 3 (LGBM / road / straight) | Move up to 10 | Full redesign |
|---|---|---|---|
| All (129,268) | −1.8 / −1.6 / −1.0 | −5.1 / −4.6 / −2.2 | −14.0 / −10.7 / −4.7 |
| Fires and special services (68,263) | −1.3 / −1.2 / −0.8 | −4.6 / −4.3 / −2.0 | −13.5 / −10.2 / −4.2 |
| Fires in homes (4,878) | −1.3 / −1.2 / −0.8 | −5.4 / −5.2 / −3.1 | −14.6 / −11.4 / −5.8 |

These three layouts are faster for every severity group under all three models.

### 7.3 Neighbourhood income: change in average (s)

Each call takes the ONS FYE 2020 equivalised household income after housing costs of its
nearest London MSOA (about 980 neighbourhoods, split into fifths).

| Income fifth | Add 3 (LGBM / road / straight) | Move up to 10 | Full redesign |
|---|---|---|---|
| Q1 (poorest) | −1.2 / −1.1 / −0.7 | **−9.6 / −9.3 / −5.7** | **−19.3 / −17.1 / −9.5** |
| Q2 | −1.6 / −1.6 / −1.3 | −3.9 / −3.6 / −2.6 | −15.2 / −11.9 / −7.8 |
| Q3 | −1.0 / −1.1 / −0.7 | −3.0 / −2.3 / −0.6 | −13.9 / −8.9 / −4.2 |
| Q4 | −1.4 / −1.3 / −0.6 | −2.8 / −1.9 / +0.3 | −9.1 / −6.3 / −0.1 |
| Q5 (richest) | −4.0 / −2.8 / −1.8 | −5.5 / −5.2 / −1.4 | −10.7 / −7.2 / +0.1 |

Moving stations helps the poorest fifth most, under every model. Adding stations helps the
richest fifth most (new sites go to central London, which is both busy and wealthy). Under
the straight-line formula two fifths get no gain: Q4 in move up to 10 and Q5 in the redesign.

### 7.4 Boroughs

With a 1 s borough tolerance, under LightGBM:

- Add 3: 12 boroughs better, 8 slightly worse; worst Barnet +0.9 s.
- Move up to 10: 25 better, 7 worse; worst City of London +2.7 s (few calls).
- Full redesign: 32 better, Sutton unchanged.

Under the Kolesar formulas some boroughs get worse. In move up to 10: City of London up to
+10.3 s, Richmond +5.6 s, Tower Hamlets +3.7 s (straight-line). In the redesign: Tower Hamlets up to +11.0 s and
Lewisham +10.1 s (straight-line). The borough rule is enforced with the model that chose the
layout, so a borough's protection is only as good as that model's map of it.

Figures: `placement/robustness/time_of_day.png`, `income.png`, `boroughs.png`.

---

## 8. Figures

Have (path under `data/figures/`) and still needed for the board / paper.

| # | Figure | Shows | Status |
|---|---|---|---|
| 1 | `reports/weekly_2026-10-19/1_travel_time_accuracy.png` | LightGBM vs baselines (MAE) | have |
| 2 | `data_exploration/london_eda/08_street_shap.png`, `10_street_effects_per_km.png` | Which street features matter | have |
| 3 | `validation/new_stations/per_station.png` | Accuracy at stations never seen | have |
| 4 | `validation/dispatch/rank_shares.png` | Who sends the first engine: model vs recorded | have |
| 5 | `reports/weekly_2026-10-19/5_dispatch_time_of_day.png` | Nearest-station availability by hour | have |
| 6 | `reports/weekly_2026-10-19/4_closure_2014.png` | 2014 closures: recorded vs predicted | have |
| 7 | `reports/weekly_2026-10-19/2_price_of_fairness.png` | α trade-off | have |
| 8 | `placement/recommended/replace_10_boroughs1s/04_relocations.png` | Map of the recommended moves | have (draft); needs a poster-quality map with street names |
| 9 | `placement/recommended/replace_10_boroughs1s/03_response_surface_map.png` | Response time map before/after | have (draft) |
| 10 | `reports/weekly_2026-10-19/3_three_models.png` | Gain under three models | have; add the sweep layouts |
| 11 | `placement/station_sweep.png` | Saving vs number of stations | have |
| 12 | `placement/robustness/time_of_day.png` | Gain by time of day | have |
| 13 | `placement/robustness/income.png` | Who gains, by income | have |
| 14 | `placement/robustness/boroughs.png` | Change by borough, three models | have |
| 15 | `final/method_diagram.png` | Data → travel time → dispatch/busy → solver → validation | have |
| 16 | `travel_time/street_speeds/speed_map.png`, `coefficients.png` | Learned fire engine speed per street; which features slow engines | have |

---

## 8b. External weak-label check: NYC FDNY (2026-11-13)

Source: `scripts/validate_nyc_fdny_travel.py`, `data/figures/validation/nyc_fdny/summary.json`.
Background: `docs/megacity_validation_data.md`.

Open FDNY CAD gives travel seconds but not which company responded. Destinations use the
official alarm-box map (`v57i-gtxb`); origin is the **nearest Engine** firehouse. About 53k
incidents match after filters. The **headline** slice is structural/non-structural fires
with travel &lt; 600 s, scored with distance + hour + borough on a holdout.

| Protocol | n | MAE (s) | Corr |
|---|---:|---:|---:|
| All calls · NYC Kolesar holdout | ~53k | 84.4 | 0.24 |
| Fires &lt;10 min · NYC Kolesar | ~4.1k | 57.7 | 0.34 |
| **Fires &lt;10 min · dist+hour+borough** | **~4.1k** | **55.3** | **0.44** |
| Fires &lt;10 min · constant | ~4.1k | 62.3 | — |

Reading: cleaning the slice (fires) and adding hour/borough lifts correlation from
0.24 → **0.44** and MAE from 84 → **55 s**, beating the constant (62 s). The ceiling is
still the missing responder — the same structural issue as London’s 2014 nearest-only
closure test before the dispatch model. External open-CAD check only; not LFB-grade OD
validation; does not validate LightGBM or megacity placement savings.

## 9. Limitations to state

- Modelled attendance is about 18 s below recorded (314 vs 332 s); comparisons between
  layouts are fair, absolute times are optimistic.
- Gains depend on the travel time model: under the straight-line formula they are about
  half the LightGBM gain. Borough-level protection holds under LightGBM, not always under
  the Kolesar formulas.
- Some layouts (move up to 5, move up to 10 with 0 s borough tolerance, the borough-limited
  redesign) come from the genetic algorithm fallback and are not proven optimal.
- The dispatch model cannot see LFB's own moves of engines between stations (after the
  2014 closures, the likely cause of the remaining error).
- Demand is past calls (2024), not predicted future calls; land, cost and staffing are not
  modelled.
- Outside London, open CAD rarely names the responding station; the NYC weak-label check
  (section 8b) shows that limit clearly.
