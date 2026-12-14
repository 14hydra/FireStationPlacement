# Fixed prediction, Test C: Old Kent Road's engine move, 2013-2015

Written 2026-12-13, before the test is run. Commit this file, the script and the predictions before running it. Nothing
below is changed after the run. If a bug stops the script before it gives a result, the fix is committed with a note here
before it is run again.

## Why

Test A (`docs/prediction_relocations_and_late_2026.md`) asked whether the models predict what happens when engines really
move. It failed. Afterwards we found that the log had two engines in the wrong place (results.md 3.5): while Old Kent Road
station was rebuilt, its engine worked from Deptford but was logged as "Old Kent Road". With true positions the models
fit Test A's events much better, but that was found after seeing the results, so it is not a pass.

Old Kent Road's own move is a real relocation that Test A did not know about and did not score. It tests the corrected
method on an effect nobody has calculated yet.

**This does not replace Test A.** Test A stays a fail whatever happens here.

## What has been looked at so far (disclosure)

- **Not calculated:** attendance times in Old Kent Road's area, their average, or their change, in any period.
- **Seen: where the engine was.** Travel times of trips logged from Old Kent Road and other stations were used to find which
  station site they fit best, per half-year and month. This gave the engine's position and the dates. Some of those trips
  went to calls inside this area.
- **Seen: the two neighbouring areas.** Quarterly attendance in the Deptford and Dockhead areas, 2012-2016, including Old
  Kent Road's engine's median travel time to calls there. None of their cells is in Old Kent Road's area.
- **Seen: London-wide averages that include this area.** Its 5 cells were part of "the rest of London" in the 2014 test
  and in Test A (control cells). They were never looked at separately.
- **Seen: calls per cell, turnout, engine counts and busy rates**, which the predictions need.
- We know from Test A's events that areas usually get slower when their engine leaves, and that the models predicted too
  little slowing in all five that did. The predictions below are not adjusted for that.

## The event

| | |
|---|---|
| Station rebuilt | Old Kent Road |
| Engine worked from | Deptford, 2.8 km away (straight line) |
| Dates | 14 October 2013 to 24 March 2015 (trip times; the reopening date is confirmed by news reports) |
| Sources | `data/figures/validation/relocations/diagnosis/`; https://www.se1.news/old-kent-road-fire-station-reopens-as-dockhead-shuts/ |

One uncertainty: the reports say Old Kent Road's crews worked from "Deptford and Dockhead", and a 2013 plan put a second
engine at New Cross and a specialist vehicle at Dockhead. The log shows one regular Old Kent Road engine (E351) in this
period, and its trip times fit Deptford. The second (E352) has no regular use after September 2013.

## Method

Test A's method, with the corrected positions (results.md 3.5). Script: `scripts/okr_relocation_test.py`.

- **Area:** the 0.9 km cells whose first engine most often came from Old Kent Road in the 365 days before the move
  (14 October 2012 to 13 October 2013). 5 cells. None is in a Test A area.
- **Control:** every cell outside this area and Test A's 8 areas (1,907 cells).
- **During:** 9 January 2014 (the day of the 2014 closures) to 23 March 2015. As for Plaistow and Deptford in Test A, the
  period before the closures is not used, because the closures changed nearby areas too.
- **Compared with two later windows, averaged:**

| Window | Dates | Why | Calls in area |
|---|---|---|---:|
| During | 2014-01-09 to 2015-03-23 | engine at Deptford | 764 |
| Soon after | 2015-04-24 to 2015-10-20 | Test A's rule: 180 days from 30 days after the return. Dockhead was being rebuilt | 361 |
| All home | 2016-06-09 to 2016-12-05 | 180 days from 30 days after the last rebuild ended, so only this area's own engine differs nearby | 414 |

- **Recorded effect:** change in average first-engine attendance in the area (during minus later) minus the same change in
  the control. 95 % range from 1,000 draws that resample calls within each window. One difference from Test A: each draw
  uses the same "during" sample for both windows, because they share those calls. The centre is not affected.
- **Predicted effect:** pre-2014 LightGBM travel model with busy engines (primary, as in Test A), each engine at its true
  base in every window. Also reported: LightGBM with engines free, and road and straight-line Kolesar.

## Predictions (fixed)

From `data/figures/validation/relocations/okr_test/predicted.json`. Positive = slower while the engine was away.

| Model | Average (scored) | Against "soon after" | Against "all home" |
|---|---:|---:|---:|
| **LightGBM, busy engines (primary)** | **+70.9 s** | +65.8 | +76.1 |
| LightGBM, engines free | +77.3 s | +75.4 | +79.2 |
| Road Kolesar, busy | +51.5 s | +46.2 | +56.8 |
| Road Kolesar, free | +50.5 s | +48.3 | +52.8 |
| Straight-line Kolesar, busy | +46.6 s | +41.1 | +52.2 |
| Straight-line Kolesar, free | +48.1 s | +46.1 | +50.0 |
| *Primary model if the log's position were right* | *+1.4 s* | *-0.4* | *+3.1* |

The last row is the rival explanation: if the engine had stayed at Old Kent Road, as logged, the area should barely change.

## Pass marks

For the primary model's average, +70.9 s:

1. **Direction:** the recorded 95 % range is entirely above 0.
2. **Size:** +70.9 s is inside the recorded 95 % range.
3. **Error:** +70.9 s is within 20 s of the recorded effect.

Test C passes only if all three hold. They are Test A's marks, applied to one event. Other models are scored the same way
but do not count. No model is called better than another from one event.

## What each result would mean

- **Pass:** the corrected method predicted one real relocation it had not been scored on. This is modest support for Part
  2's modelled gains: one event, 5 cells, in inner London, while Part 2's target boroughs are in outer London.
- **Fail on size or error, right direction:** the models know that moving an engine matters, but not by how much.
- **Recorded effect near 0:** the engine's position in results.md 3.5 is in doubt, or the models are wrong here. The Test A
  diagnosis would have to be reconsidered.

Reported whatever it shows, in results.md and the notebook, next to Test A's fail.

## Checks done before writing this

- With Test A's positions the script gives Test A's predictions for Shadwell, Dockhead, Plaistow and Deptford (largest gap
  0.003 s); with true positions, those in results.md 3.5 (0.05 s).
- The recorded-effect code gives Test A's published Plaistow and Purley effects (0.005 s).
- The script repeats these checks before the real run. It refuses to run if this file, the predictions or the scripts it
  uses are not committed, if the predictions do not reproduce, or if it has already been run.
