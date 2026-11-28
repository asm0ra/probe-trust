# rev3/strong: STGCN and Graph WaveNet under adaptive and non-adaptive attacks

Status 28.11.2026: code written, NOTHING trained or inferred on real data. See "What was checked".

## Server
Layout: `/workspace/rev3/strong` (this folder) and `/workspace/rev3/data`. Do not create `/workspace/rev3/src` (bflx.py puts it first on sys.path). `rev3/results/` is created for the event cache.
Data: `metr_la.h5`, `adj_mx.pkl` (minimal grid). Only for `stg_other`: `PEMS-BAY.csv`, `adj_mx_PEMS-BAY.pkl`, `pemsd7m/PeMSD7_V_228.csv`, `pemsd7m/PeMSD7_W_228.csv`.
In this folder: `cache/ev_cache*.npz` (copied from rev1, same event masks as the paper), `cache/districts_*.json` (so a different sklearn cannot change the clients).

    cd /workspace/rev3/strong
    bash run_strong.sh smoke      # read the BENCH lines first
    bash run_strong.sh            # persist stg_clean stg_con stg_gate gwn_sel gwn_clean gwn_att overhead agg

Output: `out/<arch>/*.jsonl` (one line per run), `out/<arch>/npz/` (per-sensor and per-day error sums, final weights, private embeddings; per round and client: weights, probe violation seen/true congestion/true free, repair before/after/target/steps), `out/overhead.json`, `out/summary.{json,csv}`, `out/tables.md`.
To put the rev1 non-adaptive STGCN runs (5 seeds) next to the adaptive ones, run on the PC after copying `out/` back:
`python aggregate.py --ref <project>/rev1/strong/out` (numpy only). Harm is always computed against the clean run of the same machine. Optional `stg_ref` gives a same-machine reference.

Restart: finished commands leave `flags/*.flag`, finished runs are skipped by their jsonl key. The key does not include code or environment variables: after a code change use a fresh `out/` and `flags/`.

## Grid (METR-LA, 20 district clients, 60 rounds x 40 steps, batch 32, MSE, residual output)
Rules: A = FedAvg, FLTrust, Probe-Trust, PT+FLTrust. Attacks: hide, false congestion (exagg), bias, all 25 mph; zero-sum.

| minimal stage | content | runs |
|---|---|---|
| stg_clean | clean, A, 3 seeds | 12 |
| stg_con | con_{hide,exagg,bias} x {exact,foreign} x 60 % x A x 3 seeds | 72 |
| stg_gate | gate_{hide,exagg,bias} x {knows,perfect} x 60 % x {PT, PT+FLTrust} x 3 | 36 |
| gwn_sel | {gwn_local,gwn_fixed} x lr {0.001,0.003} x seeds 100,101, clean FedAvg, VALIDATION | 8 |
| gwn_clean | FedAvg clean for both variants (6) + Median, FLTrust, PT, PT+FLTrust clean for gwn_local (12) | 18 |
| gwn_att | gwn_local: {hide,exagg,bias,zerosum} x {40,60 %} x {FedAvg,Median,FLTrust,PT,PT+FLTrust} x 3 | 120 |
| total | STGCN 120, Graph WaveNet 146 | 266 |

For gate, FedAvg and FLTrust are not rerun: the gate only changes the probe score, so their non-adaptive rows apply.

| optional stage | runs |
|---|---|
| stg_con_gen (60 %) | 36 |
| stg_s04 (con exact/gen/foreign and gate knows/perfect at 40 %) | 144 |
| stg_gate_foreign | 18 |
| stg_ref (non-adaptive, same machine) | 36 |
| `SEEDS=3,4 bash run_strong.sh stg_clean stg_con stg_gate` | 80 |
| stg_other (PeMS-D7(M) and PEMS-BAY: clean, con exact/foreign, gate, ref) | 312 |
| gwn_att_extra (Krum, district-root FLTrust; incl. clean) | 54 |
| gwn_fixed_att (clean rules + attacks at 60 %) | 69 |
| gwn_adapt (gwn_local, con exact/foreign + gate, 60 %) | 108 |

Suggested order if money remains: stg_con_gen, SEEDS=3,4, stg_s04. stg_other and gwn_adapt are the expensive ones.

## GPU time: ESTIMATE, not a measurement
Measured basis (rev1/strong/logs, local RX 9070 XT, STGCN 60x40, batches of 14): 214-228 s per batch in the faster part of the METR-LA grid, i.e. 15-16 s/run of training (about 13.6 s local, 1.4 s root); the first batches of that grid took 27-40 s/run (cause not logged; probably a shared GPU). PeMS-D7(M) 16-17 s/run, PEMS-BAY 23-24 s/run.
Assumed, not measured: an RTX 4090 is 1.0-1.7 times as fast on this workload.
* STGCN without constraint (48 runs): 10-18 s/run including evaluation: 0.15-0.25 h.
* STGCN constrained (72 runs): the dominant and least certain item. Worst case per round at 60 %: 12 attackers x 60 steps x 192 probe windows, about 5.4 times the windows of all local training. Assumed 25-90 s/run: 0.5-1.8 h. Early stopping of each model reduces it.
* Graph WaveNet (146 runs): never timed. A hand count gives roughly 2-3 times the arithmetic of STGCN. Assumed 25-65 s/run: 1.0-2.6 h.
* persist, smoke, bench, overhead: 0.2-0.4 h.
* **Minimal grid: about 2-5 h of rented GPU time.** `smoke` runs bench.py (3 full-size rounds, 14 runs, STGCN and gwn_local, with and without constraint) and prints a projection that replaces these numbers. It excludes evaluation, and early rounds may not show the typical number of repair steps.
* Optional: stg_con_gen about 0.3-0.9 h; stg_s04 about 0.6-2 h; gwn_adapt possibly 1-5 h (repair on the larger model).
Memory is not measured. fedsim.py halves the batch of runs on CUDA out-of-memory; `CHUNK=` and `PT_PROBE_CHUNK=` (default 48 models) reduce it by hand. Disk: expected well below 1 GB.

## Graph WaveNet: what it is and what it is not
Reference: authors' `model.py`, `engine.py`, `train.py` (github.com/nnzhan/Graph-WaveNet, master, read on 28.11.2026; not executed or imported).
Kept: 4x2 gated dilated layers, skips, order-2 diffusion convolution on forward and backward transition matrices, applied transposed as in their code.
Changed: channels 16/16/32/64 instead of 32/32/256/512; LayerNorm over channels instead of BatchNorm; no dropout, weight decay or gradient clipping; MSE instead of masked MAE; 3 horizons; input speed + validity mask (no time of day); residual output. The unused graph convolution and norm of the last layer are omitted.
Shared parameters: gwn_local 28,035; gwn_fixed 24,451 (STGCN 24,611).
Adaptive adjacency: the original learns one N x N matrix over all sensors, which has no counterpart for clients with disjoint node sets.
* `gwn_local` (main variant, chosen before any result): private n_k x 10 embeddings per district (220 numbers with padding), trained locally, persistent, never submitted; adaptive adjacency only inside the district; SVD initialisation from the district's forward transition matrix. FLTrust's root keeps its own private embeddings. FedAvg, FLTrust, Median and Krum see shared weights only.
* `gwn_fixed`: adaptive adjacency removed.
* Probe-Trust consequence: the server cannot run the client's exact local model. It probes the submitted shared weights with the public initial embeddings. `viol_own_*` (client's own embeddings) is a diagnostic that a real server could not compute; report the gap between the two for honest clients. Private embeddings do not propagate to other districts; evaluation uses each honest district's own.
* Suggested paper name: "compact Graph WaveNet with district-local adaptive adjacency (cross-silo variant)". Do not call either variant the original Graph WaveNet, and do not compare with published centralised Graph WaveNet errors.
* No cross-district edges are used (60.5 % of the edge weight kept in the rev1 split).
* Tuning: only lr {0.001, 0.003}, on clean validation (mean event RMSE, 2 seeds), per variant; rounds, steps, batch and loss are inherited from the STGCN selection. State this.
* `gwn_clean` compares with persistence. It stops before the attacks only if gwn_local is not clearly better (95 % day-bootstrap) on BOTH all windows and events; a partial pass prints a warning. `FORCE=1` overrides. The bootstrap reflects test-day sampling, not training variance.

## Adaptive attacks: semantics and limits
* con: as in rev2/src/bfl.py (after local poisoned training in every round; up to 60 fresh-Adam steps, lr = local lr or PT_REPAIR_LR, on the model's own probe violation until <= the median violation of the honest local models of the same run on the ATTACKER's probe set; frozen once there). exact = server probes; gen = seeds 3101/3103; foreign = make_probes_alt seed 4001. Zero-sum is applied after training as in bfl.py and is not in the minimal con grid. `repaired_share` is relative to the attacker's own probes; with gen/foreign compare it with `att_viol_true` (server probes).
* Implementation difference from bfl.py: already frozen models are not evaluated again, and models are processed in chunks (same updates up to floating-point rounding).
* gate: same single-sensor boosting detector as for the GRU (bflx.gate_flags, 5 % false positives); recognised share is logged.
* IMPORTANT for the paper: STGCN/GWN probes replicate one window on every sensor of a district. An attacker that looks across sensors can recognise this trivially (zero cross-sensor variance). The `knows` detector does not use this, so it understates what an attacker could do; `perfect` (all probes recognised, attackers' violation zero) is the realistic worst case against these homogeneous probes. Under `perfect`, plain Probe-Trust has no probe signal against attackers by construction; the question is only what PT+FLTrust retains. Do not claim robustness to gating without saying this.
* Not tested: attackers that optimise against both Probe-Trust and the FLTrust cosine at the same time; heterogeneity beyond the spatial district split.
* "Defended" thresholds (<= 5 % harm on events and all windows) were set after the rev1 runs, not preregistered. Report absolute errors and persistence next to them. With 3 seeds, show per-seed values (in summary.json), not only medians.
* False congestion can "improve" event RMSE while destroying all-window RMSE: always report both.

## What was checked on the PC (28.11.2026)
* ast.parse on all .py files; `bash -n run_strong.sh`.
* Tiny CPU forward-only check (random tensors, no gradients): STGCN init vector and forward output identical to rev1/strong/stg.py (difference 0.0); for all three models zero output layer = persistence, padded nodes do not affect real ones, batched and single models agree (~2e-7); adaptive rows sum to 1 and padding is zero; 10-node root forward works.
* District files generated from the adjacency matrices (graph only), in the rev1 environment.
* aggregate.py run on a scratch copy of rev1 results with made-up con rows and a one-day stand-in for the per-day arrays: reproduces rev1 clean STGCN vs persistence (-8.6 % all, -4.6 % events, seeds 0-1). Confidence intervals in that test were meaningless.

**Only syntax-checked, never executed:** fedsim.py training loop, repair (constrained attack), gate path, evaluation, restart logic, OOM fallback; persist.py, overhead.py, bench.py; all stages of run_strong.sh. `smoke` is the first real test: run it and check that it ends with SMOKE OK before the grid. Smoke does not exercise the OOM fallback, the lr pick or the clean check (these run in gwn_clean).

`bflx.py, evalx.py` are unmodified copies from rev1/strong; `data.py, h1_v6.py, model.py, fedavg.py` from rev2/src; `probe_detect.py` holds two functions copied from rev2/src. rev1 and rev2 were not modified.
