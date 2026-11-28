# Round 2 of the revision experiments

- `src/` - simulator with the probe-constrained attack (`--attack con_hide|con_exagg|con_bias`, `PT_KNOW=exact|gen|foreign`, `PT_PROBEGEN=same` for public-history server probes), per-probe logging, configurable baseline parameters (`HP_*`), `verify_baselines.py`, `ci_all.py`.
- `run_rev2.sh` - stages `verify ci con gatelog tune median con2`. It expects the data in `../data` (see the top-level data notes) and, for `ci`, the results of `revision1` (variable `OLD`).
- `results/` - raw per-run results. `con_*` and `pcon_*`: probe-constrained attack; `glog_*`: gated runs with per-probe logs; `tune_*`: baseline parameter check; `medstd_*`: standard median; `ci_all.csv`: bootstrap intervals; `constrained_summary.csv`: Table "probe-constrained poisoning"; `verify_baselines.json`: implementation checks.
- `analysis/` - the summary scripts. They were run on the server; paths were made relative afterwards and they were not re-run in this layout.
- `rerun_check/` - 180 runs repeated from a fresh clone of tag `revision1` on a second server and the comparison output.

Thresholds are those of the main grid (delta = 0.5 sigma, tau = 0.1 sigma).
