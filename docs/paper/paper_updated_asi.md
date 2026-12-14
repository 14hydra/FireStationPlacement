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
≤20 s threshold). Its two largest misses were later traced mainly to wrong engine locations in the mobilisation log. A further fixed test on one relocation the log had hidden (Test C) predicted the right direction but too small an effect (+70.9 s against +89.2 s recorded) and also failed. All relocation gains remain modelled; no stations have physically moved.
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
Historical Natural Experiments: The January 2014 ten-station closures (studied previously by Taylor, 2017) and the 2013–2016 temporary station rebuilds (used for real-relocation Tests A and C).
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
≤20 s.
Fixed Follow-Up on an Unlogged Relocation (Test C)
While diagnosing Test A we found that Old Kent Road's engine had worked from Deptford from October 2013 to March 2015 but was logged under its home station. We fixed a prediction for its area, using the same method and the same three marks, before examining any attendance times there, and ran the test once on December 14, 2026. All three marks were needed to pass.
3. Data Analysis and Results
Primary Result: 2026 Pre-Registered Equity Test (PASS)
On unused Jan–Jul 2026 LFB calls, the pre-registered Rule B Targeted Move-10 layout targeting London's five slowest 2024 boroughs (Hillingdon, Havering, Enfield, Bromley, Redbridge) passed all criteria in full.
Evaluation Scorer	Target Boroughs
Δ (
k=5)	Worst Non-Target Borough
Δ	Pre-Registered Pass Threshold	Status
Street-Learned LightGBM	−13.7 s	0.0 s
≤−10.0 s & worst
<+1.0 s	PASS
Road-Distance Kolesar	−16.1 s	+0.1 s
≤−10.0 s & worst
<+1.0 s	PASS
Straight-Line Kolesar	−13.0 s	+0.4 s
≤−10.0 s & worst
<+1.0 s	PASS
Note: All placement gains are modelled on held-out Jan–Jul 2026 calls; no stations have physically moved. Outer-drive calibration slope on 2026 calls is 1.04 [95% CI: 1.01, 1.07], supporting the modelled differences in outer-borough drive times.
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
Failure Diagnosis (After the Result): The two largest errors were at Dockhead (−57 s) and Deptford (+86 s). The test already modelled overlapping rebuilds, so overlap does not explain them. Trip times showed that the log had placed engines at the wrong station: Old Kent Road's and Dockhead's engines worked from Deptford while logged under their home stations. Local news reports support these moves. The same check found no such error in data from 2017 to July 2026.
Corrected Locations (Not a Pass): With true engine locations and everything else unchanged, MAE fell from 31.7 s to 10.2 s, and the overall prediction fell from 67.1 s to 42.5 s against 49.4 s [95% range: 42.4, 56.9] recorded. Because this correction was made after seeing the results, Test A remains a fail.
Follow-Up on a Hidden Relocation: Test C (FAIL, 2 of 3 Marks)
While Old Kent Road's engine was at Deptford, recorded attendance in its area was 89.2 s slower [95% range: 76.6, 101.9] relative to the rest of London. The prediction fixed in advance was +70.9 s:
Direction: pass (the recorded range is entirely above 0).
Size: fail (the prediction is 5.7 s below the recorded range).
Error: pass (18.3 s, within the 20 s mark).
If the engine had stayed at Old Kent Road, as logged, the same model expects only +1.4 s, so the result supports the corrected location. It is one event covering five 0.9 km map cells in inner London.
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
Our results present a clear, scientifically honest picture. On one hand, the pre-registered 2026 equity test demonstrates that street-aware travel-time modelling can identify targeted station relocations that save a modelled 13.0 to 16.1 seconds in London's slowest boroughs with no borough 1 s or more slower on average—and these gains hold even when re-evaluated by traditional distance-based formulas. The predictions allow for busy engines, but relocation alone cannot close the 13.2% missing-local-engine gap (+148 s).
On the other hand, both tests on real engine moves failed their fixed marks, which limits what we can claim. Test A's largest errors came mainly from wrong engine locations in the log rather than from the travel model, but we established that only after seeing the results. Test C, fixed in advance, shows that the method recognised a real relocation and its direction but underestimated its size by about 20%. With corrected locations, the model also predicted too little slowing in all five Test A events where attendance got slower. We noticed this pattern afterwards, and it does not show that the Part 2 gains are too small, because those are gains from new sites in outer London.
Key Limitations
Modelled Gains Only: No fire station has physically moved; all Part 2 savings are counterfactual simulations on recorded 2026 calls.
Not Confirmed on Real Moves: Tests A and C both failed. The real moves were temporary and mostly made areas slower, while Part 2 predicts gains.
Log Accuracy: Engine locations come from the mobilisation log, which was wrong for two stations during the 2013–2016 rebuilds. The corrected locations are inferred from trip times and news reports; LFB has not confirmed them.
Real-World Site Constraints: Mathematical optimization identifies high-performing street nodes, not real-estate availability, construction costs, or local zoning constraints.
External Data Limits: Neither the synthetic megacity noise check nor the weak-label NYC FDNY check provides true origin-destination mobilisation validation outside London.
Next Steps
We will ask LFB to confirm where the Old Kent Road and Dockhead engines worked in 2013–2016, and score the fixed August–December 2026 prediction once those calls are released. Future work should examine why the model underestimates slowing when an engine moves away, and test any change on relocations not used here, before any operational recommendation is made.
5. Conclusion
By shifting from distance-only travel-time formulas to street-learned gradient-boosted trees paired with empirical busy-engine dispatch, we found that a targeted 10-station relocation (Rule B Move-10) passes strict pre-registered 2026 equity criteria: a modelled saving of 13.0–16.1 s in London’s five slowest boroughs, with no borough more than 0.4 s slower on average. Both fixed tests on real engine moves failed: Test A mainly because of wrong engine locations in the log, and Test C because the predicted effect was about 20% too small. The modelled gains should therefore be treated as decision support, not a guarantee.
References
Church, R., & ReVelle, C. (1974). The maximal covering location problem. Papers of the Regional Science Association, 32(1), 101–118.
Kolesar, P., Walker, W., & Hausner, J. (1975). Determining the relation between fire engine travel times and travel distances in New York City. Operations Research, 23(4), 614–627.
Larson, R. C. (1974). A hypercube queuing model for facility location and redistricting in urban emergency services. Computers & Operations Research, 1(1), 67–95.
London Fire Brigade. (2022). Fire facts: Incident response times [Dataset]. London Datastore. https://data.london.gov.uk
Taylor, B. M. (2017). Spatial modelling of emergency service response times. Journal of the Royal Statistical Society: Series A (Statistics in Society), 180(2), 433–453.
Toregas, C., Swain, R., ReVelle, C., & Bergman, L. (1971). The location of emergency service facilities. Operations Research, 19(6), 1363–1373.