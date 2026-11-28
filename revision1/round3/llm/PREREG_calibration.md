# Calibration rules, fixed before any calibrated harm was computed
Written: 2026-11-28T15:12:33+05:00. POST HOC analysis: the author of these rules had already seen all uncalibrated results
(including the Gemma-2-9B false-congestion failure and its reported cause). No honest-probe values and no calibrated
harm were inspected before this file was written. This is not a pre-registration of the study.

## Calibration data (labels used: only "this instance is honest"; no real windows, no truth, no compromised pool)
Honest-pool answers to the 4 fixed probes of calibration instances. Per side, signed deviation in the penalised
direction, per probe and horizon: congestion d = y - last; free flow d = last - y. Unparsed calibration answers are
dropped. If a side has no parsed calibration value, delta0 = 0.5 sigma is used for that side.

## Splits
- M (main, same draws as engine.py): every draw uses 10 distinct instance indices of 12; calibration = the 2 indices
  NOT in that draw (per-draw cross-fitting; 2 x 2 probes x 3 horizons = 12 values per side).
  In bootstrap replicates the calibration indices are resampled with the same index map (so calibration uncertainty is
  propagated; a resampled cluster may then occur in both roles).
- S (sensitivity): 2 folds by sampling seed {0,1} / {2,3}: calibrate on 6, ensembles of N=5 from the other 6; average of both directions.
- R (sensitivity, unseen role prompt): calibrate on the 4 instances of one role, N=5 from the other 8; average of 3 roles.
  S and R are compared only with uncalibrated rules on the same N=5 draws. k = 0, 2, 3 for shares 0, 0.4, 0.6.

## Rules (delta0 = 0.5 sigma, tau0 = 0.1 sigma; unparsed evaluation probe always costs delta0, whatever delta_m is)
- U        uncalibrated.
- SUB      v - b, b = median v of calibration instances, no clipping. Mathematically identical to U (numerical check only).
- FLOOR    max(0, v - b).
- OFFSET   per side r = median(d); e = max(0, d - r - delta0).
- DQ95     PRIMARY. per side delta_m = max(0, Q95(d)); e = max(0, d - delta_m); tau0.
- DQ90, DMAX   as DQ95 with Q90 / maximum.
- DQ95POOL     one delta_m from both sides pooled.
- DQ95WIDE     per side max(delta0, Q95(d)) (may only widen).
- TAU      delta0; tau_m = max(tau0, median calibration v).
- DQ95TAU  DQ95 deltas; tau_m = max(tau0, median calibration v computed with them).
Primary = DQ95: delta is by definition the tolerance for honest deviation, so it is the quantity set from honest data;
one number per side; tau unchanged. The primary label stays whatever the results are. All variants are reported.
Metric, base (clean mean of ten honest; of five in S/R), windows, failure policy: engine.NEW.
