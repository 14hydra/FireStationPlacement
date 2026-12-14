Faster Help for London's Slowest Boroughs: Relocating Fire Stations with Street-Learned Travel Times
Authors: Ricky Zhao and Sarp Akalin (ASI)
Abstract
Emergency response times in Greater London vary substantially across boroughs, with outer boroughs experiencing the slowest first-engine arrivals. Recorded 2024 London Fire Brigade (LFB) data also reveal a persistent operational gap: on ~13.2% of calls, the local station appears free and closer yet another engine arrives first, adding +148 s on average. We tested whether relocating a small number of stations using street-learned travel times can make London’s slowest boroughs materially faster without delaying any other borough.
Using a LightGBM travel-time model trained on historical LFB trips and OpenStreetMap street characteristics (without station IDs), combined with an empirical busy-engine dispatch model and a fairness-constrained p-median optimizer, we pre-registered a targeted 10-station relocation ("Rule B Move-10") aimed at the
𝑘
=
5
k=5 slowest 2024 boroughs (Hillingdon, Havering, Enfield, Bromley, Redbridge). Pass criteria were fixed before scoring unused Jan–Jul 2026 calls:
≥
10
 s
≥10 s faster in target boroughs under all three scorers (LightGBM, road-distance Kolesar, straight-line Kolesar) and no borough
≥
1
 s
≥1 s worse.
On held-out 2026 calls, Rule B Move-10 passed all pre-registered criteria, reducing modelled target-borough response times by −13.7 s (LightGBM), −16.1 s (road Kolesar), and −13.0 s (straight-line Kolesar), with zero boroughs worsening by
≥
1
 s
≥1 s (worst: +0.4 s) and an outer-drive calibration slope of 1.04 [1.01, 1.07]. However, a separate pre-registered validation on real 2013–2016 station rebuilds (Test A) failed all three marks (busy LightGBM MAE ~31.7 s vs.
≤
20
 s
≤20 s threshold), concentrated in overlapping concurrent rebuilds. All relocation gains remain modelled; no stations have physically moved.
1. Introduction
The Response-Time Gap in Outer London
In structural fires and life-threatening emergencies, arrival time directly governs survivability and property loss. While Greater London maintains a dense fire station network, attendance times are uneven: outer boroughs with sparser road grids and longer drive segments—specifically Hillingdon, Havering, Enfield, Bromley, and Redbridge in 2024—consistently experience the slowest first-engine responses.
Compounding this geographic disparity is an operational dispatch gap visible in recorded LFB mobilisation data. Across 2024 calls, roughly 13.2% of incidents exhibit a "missing-local-engine" pattern: the nearest home station appears free and closer on paper, yet a more distant engine arrives first, adding an average of +148 s to response time. Any realistic station-placement model must account for both the physical street network and the probability that a local engine is unavailable.
Why Distance-Only Placement Falls Short
For decades, emergency facility location studies (Toregas et al., 1971; Church & ReVelle, 1974) have estimated travel times using straight-line or road-network distance formulas, most notably the classic piecewise Kolesar formula (Kolesar et al., 1975). While tractable, distance-only formulas assume uniform speed-distance relationships and ignore hyper-local street geometry. Fire engines responding on lights and sirens are slowed by narrow carriageways, dense traffic signals, turns, and one-way systems, and aided by wide arterials and bus lanes. Optimizing station sites with distance-only formulas can place stations in geometric centers that are practically slow to exit.
Research Question and Pre-Registered Promise
This study asks: Can relocating a small number of fire stations make London's slowest boroughs clearly faster without making any borough slower?
To prevent post-hoc cherry-picking, we fixed our primary evaluation criteria in advance (docs/prediction_2026.md) before touching Jan–Jul 2026 LFB records:
Target-borough gain: Relocating 10 stations under our targeted equity rule (Rule B Move-10) must reduce modelled first-engine response times across the
𝑘
=
5
k=5 slowest 2024 boroughs by
≥
10
 s
≥10 s under all three travel-time scorers (LightGBM, road-distance Kolesar, and straight-line Kolesar).
Zero-harm protection: No borough in Greater London may become
≥
1
 s
≥1 s slower under the relocation.
All placement gains reported in this paper are modelled; no London fire station has been physically relocated as part of this study.
2. Methods
Data Sources
All analyses rely on public, anonymised administrative and geospatial records:
London Fire Brigade (LFB) Incident and Mobilisation Records (London Datastore, 2009–2026): origin station, turnout time, travel time, and incident coordinates (London Fire Brigade, 2022).
Street Network Geometry: Directed OpenStreetMap drive graph (osmnx / NetworkX) enriched with street attributes (road class, speed limits, lanes, signals, one-way restrictions, turns).
Historical Natural Experiments: The January 2014 ten-station closures (studied previously by Taylor, 2017) and the 2013–2016 temporary station rebuilds (used for real-relocation Test A).
Core Modelling Pipeline
Our pipeline consists of three modular stages:
Street-Learned Travel-Time Model (LightGBM): Gradient-boosted decision trees predict driving time (in seconds, separate from turnout) from routed street characteristics, time of day, and contextual features. Station IDs are strictly excluded so the model can score candidate sites where no station currently exists.
Empirical Busy-Engine and Learned Dispatch Model: Inspired by the Larson hypercube queuing framework (Larson, 1974), we empirically estimate station-level unavailability rates from historical dispatch records and use a learned dispatch model to estimate which open station sends the first engine when the nearest unit is busy.
Fairness-Constrained Placement Optimizer: Using integer programming (p-median / maximal covering formulation; Church & ReVelle, 1974), we optimize the relocation of up to 10 stations ("Move-10"). Under Rule B (Targeted Move-10), the objective prioritizes reducing response times in the
𝑘
=
5
k=5 slowest 2024 boroughs subject to a strict no-harm constraint preventing any borough from degrading by
≥
1
 s
≥1 s.
Travel-Time Reliability and Supporting Checks
To assess prediction reliability beyond point accuracy, we evaluated:
Normalized Error and Residuals: Mean Absolute Percentage Error (MAPE) and residual distributions to verify error stability across short and long drives.
Uncertainty Intervals: Quantile LightGBM combined with Conformalized Quantile Regression (CQR) to generate calibrated 80% prediction intervals for placement travel times.
Transferable Trip-Spread PDFs: We constructed a street/trip-spread probability density function (kolesar_pdf_p80) to test how travel-time noise transfers to synthetic megacity layouts.
External Weak-Label Check (NYC FDNY): As a secondary directional check on a different urban grid, we evaluated a simplified model (distance, hour, borough) on open NYC FDNY fire records (<10 min travel) by pairing incidents to the nearest engine and alarm box.
Pre-Registered Real-Relocation Validation (Test A)
Because future station relocations cannot be observed directly, we pre-registered Test A on real 2013–2016 LFB station rebuilds, during which engines temporarily operated from nearby host stations. Predictions were frozen and run once on December 6, 2026, against three pass marks: correct direction of change, overall magnitude, and station-level MAE
≤
20
 s
≤20 s.
3. Data Analysis and Results
Primary Result: 2026 Pre-Registered Equity Test (PASS)
On unused Jan–Jul 2026 LFB calls, the pre-registered Rule B Targeted Move-10 layout targeting London's five slowest 2024 boroughs (Hillingdon, Havering, Enfield, Bromley, Redbridge) passed all criteria in full.
Evaluation Scorer	Target Boroughs
Δ (
k=5)	Worst Non-Target Borough
Δ	Pre-Registered Pass Threshold	Status
Street-Learned LightGBM	−13.7 s	+0.4 s
≤−10.0 s & worst
<+1.0 s	PASS
Road-Distance Kolesar	−16.1 s	+0.4 s
≤−10.0 s & worst
<+1.0 s	PASS
Straight-Line Kolesar	−13.0 s	+0.4 s
≤−10.0 s & worst
<+1.0 s	PASS
Note: All placement gains are modelled on held-out Jan–Jul 2026 calls; no stations have physically moved. Outer-drive calibration slope on 2026 calls is 1.04 [95% CI: 1.01, 1.07], confirming that long outer-borough drives are well calibrated.
Target-Count Sensitivity (Post-Hoc Check)
To test whether the result depends heavily on choosing
𝑘
=
5
k=5 target boroughs, we rescored the same 2026 Rule B Move-10 layout across the
𝑘
=
3
k=3,
𝑘
=
5
k=5, and
𝑘
=
7
k=7 slowest boroughs:
Zero-harm protection (no borough
≥
1
 s
≥1 s worse) held across all three values of
𝑘
k.
Only
𝑘
=
5
k=5 cleared the
≥
10
 s
≥10 s threshold under all three scorers;
𝑘
=
3
k=3 and
𝑘
=
7
k=7 missed the 10 s mark under straight-line Kolesar by
<
1
 s
<1 s. The pre-registered test remains
𝑘
=
5
k=5.
Real-Relocation Validation: Test A (FAIL)
On December 6, 2026, we executed the fixed, pre-registered Test A on real 2013–2016 LFB station rebuilds. Test A failed all three pre-registered marks (direction, overall size, and MAE
≤
20
 s
≤20 s):
Primary Result: Busy-engine LightGBM achieved an MAE of ~31.7 s (failing the
≤
20
 s
≤20 s mark).
Failure Mode Diagnosis: Error was heavily concentrated in the overlapping Dockhead–Deptford concurrent rebuilds, where two neighboring stations were displaced simultaneously.
Exploratory Diagnostics (Not a Pass): A secondary check excluding Dockhead still failed. An exploratory drop of both Dockhead and Deptford reduced MAE to ~11.7 s and met the marks, which diagnoses concurrent neighboring moves as the primary failure mode—but does not convert Test A into a pass.
Supporting Method Results (Travel-Time Accuracy, Reliability, and Noise Checks)
While the Part 2 equity test is our primary claim, the underlying travel-time and dispatch components were verified through several supporting benchmarks:
Point Accuracy (2025 Held-Out LFB Calls): LightGBM outperformed road-distance Kolesar on both first-engine home-station trips (45.5 s vs. 53.8 s MAE) and all trips (~57.6 s vs. 68.7 s MAE).
Reliability and Uncertainty: Normalized travel-time error (MAPE) averaged ~21–23% of drive time. Quantile LightGBM with conformalized quantile regression (CQR) achieved ~0.82 empirical coverage for nominal 80% intervals (median width ~143 s). Street/trip-spread PDFs were effective for modelling distribution noise but did not beat LightGBM on point MAE.
2014 Station Closure Test: Training strictly on pre-2014 data and adding learned busy-engine dispatch raised the correlation between predicted and actual area slowdowns from ~0.42 to 0.59.
Part 1 Citywide Move-10 (Baseline Context): Optimizing 10 stations citywide under fairness constraints yielded 2.2–5.6 s average citywide savings, 3.6–4.7 s on the slowest 10% of calls, and ~9.6 s for the poorest income fifth.
Megacity Transfer (Noise Check Only): Scoring synthetic megacity Move-10 layouts with the transferable London trip-spread PDF (kolesar_pdf_p80) produced relative savings similar to point Kolesar (~−12.7%), while absolute seconds scaled with the slower PDF clock (~1.24×). Because megacity runs use synthetic demand without local mobilisation truth, this serves only as a noise-transfer check, not external validation of London savings.
NYC FDNY Weak-Label Check: On open FDNY fire records (<10 min travel; distance, hour, borough), the model achieved
𝑟
≈
0.44
r≈0.44 and MAE
≈
55
 s
≈55 s. Because open CAD data omit the actual responding company, this is a weak-label check rather than LFB-grade origin-destination validation.
4. Discussion and Limitations
Interpreting the 2026 Pass Alongside the Test A Fail
Our results present a clear, scientifically honest picture. On one hand, the pre-registered 2026 equity test demonstrates that street-aware travel-time modelling can identify targeted station relocations that save 13.0 to 16.1 seconds in London's slowest boroughs without harming any other borough—and these gains hold even when re-evaluated by traditional distance-based formulas. Addressing the 13.2% missing-local-engine gap (+148 s penalty) via empirical dispatch modelling was essential to making those predictions realistic.
On the other hand, the failure of Test A imposes an important boundary on what we can claim. When multiple neighboring stations are displaced at the same time (as in the overlapping Dockhead–Deptford rebuilds), local dispatch dynamics and secondary-unit cascades shift in ways our current static busy-rate model does not fully capture. Consequently, while our single-station and well-separated relocation estimates are well calibrated, concurrent multi-station moves in adjacent catchment areas remain a known modelling limitation.
Key Limitations
Modelled Gains Only: No fire station has physically moved; all Part 2 savings are counterfactual simulations on recorded 2026 calls.
Concurrent-Move Limitation: As exposed by Test A, simultaneous relocations of neighboring stations can degrade prediction accuracy due to coupled queuing effects.
Real-World Site Constraints: Mathematical optimization identifies high-performing street nodes, not real-estate availability, construction costs, or local zoning constraints.
External Data Limits: Neither the synthetic megacity noise check nor the weak-label NYC FDNY check provides true origin-destination mobilisation validation outside London.
Next Steps
Future work should couple the street-learned travel-time model with a dynamic, coupled queuing simulator capable of handling concurrent neighboring relocations, re-testing against the full 2013–2016 rebuild dataset before any operational policy recommendations are made.
5. Conclusion
By shifting from distance-only travel-time formulas to street-learned gradient-boosted trees paired with empirical busy-engine dispatch, we demonstrated that a targeted 10-station relocation (Rule B Move-10) passes strict pre-registered 2026 equity criteria: saving 13.0–16.1 s in London’s five slowest boroughs while keeping every other borough within +0.4 s of baseline. At the same time, our pre-registered real-relocation test (Test A) failed on overlapping concurrent rebuilds (MAE ~31.7 s), underscoring that modelled gains must be treated as a decision-support tool rather than a guarantee—especially when neighboring stations move simultaneously.
References
Church, R., & ReVelle, C. (1974). The maximal covering location problem. Papers of the Regional Science Association, 32(1), 101–118.
Kolesar, P., Walker, W., & Hausner, J. (1975). Determining the relation between fire engine travel times and travel distances in New York City. Operations Research, 23(4), 614–627.
Larson, R. C. (1974). A hypercube queuing model for facility location and redistricting in urban emergency services. Computers & Operations Research, 1(1), 67–95.
London Fire Brigade. (2022). Fire facts: Incident response times [Dataset]. London Datastore. https://data.london.gov.uk
Taylor, B. M. (2017). Spatial modelling of emergency service response times. Journal of the Royal Statistical Society: Series A (Statistics in Society), 180(2), 433–453.
Toregas, C., Swain, R., ReVelle, C., & Bergman, L. (1971). The location of emergency service facilities. Operations Research, 19(6), 1363–1373.