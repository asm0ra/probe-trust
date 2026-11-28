# rev3/extra: three GPU tasks, PREPARED, NOT RUN (2026-11-28)
No training and no LLM inference was done; no model weights, llama.cpp archives or the full PeMSD7(L) archive were downloaded.
Run only on the rented GPU server, never on the user's PC. All GPU times below are ESTIMATES.

## 1. big/ : PeMSD7(L), 1026 sensors (3.2 x PEMS-BAY)
Source: official STGCN authors' repo VeritasYin/STGCN_IJCAI-18, `dataset/PeMSD7_Full.zip`, pinned commit 4ab75ab, no account,
29,211,203 B, git blob sha1 cdd7a6f80f6a33826bf25646e21d68cf0420b584 (GitHub API). Repo licence file/badge: BSD-2-Clause
(whether it is meant to cover the data is not stated; the data come from Caltrans PeMS).
Checked by HTTP range requests (central directory + first 64 KB of two members): V_1026 (64,965,829 B) and W_1026 (9,250,858 B)
exist; first rows have 1026 columns; speeds in mph; W holds distances (same scale as PeMSD7(M)). The CRC-32 of the archive's
V_228/W_228 equal those of our local PeMSD7(M) files. NOT checked: full row count and whole content (fetch script checks it).
Limits to state in the paper: NOT independent of PeMSD7(M) (same district family and the same 44 weekdays of May-June 2012;
station lists share 146 of 228 IDs). The files have no zeros in the sampled rows; the authors describe linear interpolation of
missing values.
Other candidates: LargeST = flow in its README, hosted on Kaggle (account) - unsuitable. Zenodo 3939793
(11,160 PeMS speed series, 2018, CC-BY-4.0, md5 3458b8fb88e6162c66de62c53dfc1c0a, 635 MB, open) is a possible independent and
larger fallback; its record describes no distance matrix (correlation adjacency would be needed) - contents not inspected.
Loader: copy of rev2/src in big/src; only data.py (dataset "pemsd7l", same adjacency rule: exp(-(d/10000)^2/0.1), eps 0.5) and
driver.py (prints peak GPU memory) differ. Original hashes: big/SRC_ORIG_SHA256.txt. bfl.py is identical to rev2.
Median is the simulator's default (torch lower median; N=1026 is even), as in the main rev2 runs; HP_MEDIAN is unset.

Run: `PY=/venv/main/bin/python ./run_big.sh` (stages fetch cache smoke clean atk con summary). Smoke = one full chunk of
probe2_fl, con_bias, 60 % (25 rounds) plus a median/krum pair.
Grid (5 seeds): clean 6 methods x 5 = 30; hide/exagg/bias x 40/60 % x 6 x 5 = 180; con_bias (PT_KNOW=gen) x 40/60 % x 4 x 5 = 40.
Total 250 runs, 43 batches. With SEEDS=0,1,2: 150 runs.
Memory (ESTIMATE from "325 clients x 24 = about 21 GB", about 2.7 MB per client-model, assumed linear): CHUNK=6 (6156 models)
about 17 GB; 7 about 19 GB; 8 about 22 GB (too tight). Default 6. Check the peak printed by smoke before raising it.
Time (ESTIMATE; earlier server logs for PEMS-BAY: about 3-5 s/run plain, 6-12 s/run constrained, scaled by 3.16, linearity
assumed): 5 seeds 1-2 h, book up to 3 h; 3 seeds about 0.6-1.2 h. CPU event cache: minutes.

## 2. probe_variants/ : published speed-range probes B, C, D
emp/ and sim_src/ are unchanged copies (empirics scripts; rev1/src = simulator of variant A); results/ has copies of the rev1 event
caches. run_variant.py patches only IND, make_ind_probes (upper clip as parameter) and output folders: out/<V>/{models,results}.
B: congestion upper 39. C: free flow 62.7-76.5, clip 5-80. D: both. delta 5, tau 1, noise 2, seeds 777/778 unchanged.
As in the original code, the free-flow range also sets the START speed of congestion probes, so C changes both probe sets.
check_probes.py (run on CPU here, probe arrays only): the wrapper's variant A reproduces common.make_ind_probes bit for bit.
Server: upload the folder; `data` is a relative link to ../../../data - point it at the data folder there. Run ./run_variants.sh
(check smoke run). Smoke: METR-LA D exagg (3 runs) into out/smoke.
Grid per variant: 3 datasets x (iid hide: probe2 clean+attack, 6 runs; non-iid hide: 6; iid exagg: attack, 3) = 45 runs;
3 variants = 135 runs, 27 jobs. 60 % attackers, 25 rounds, seeds 0-2. FedAvg references come from the existing q_* runs.
Time ESTIMATE: 15-45 min (file times of the A runs suggest about 1 min per job). Disk about 0.4 GB of snapshots.
Not prepared: comparison tables/analysis of B-D against A.

## 3. llm/ : LLM responders
URLs (HEAD only + HF tree API, 2026-11-28): all four in llm_calib/gpu/models.tsv resolve without login; NONE was wrong,
including Qwen3. The copy llm/models.tsv pins each to a repo commit and fills in the two missing hashes.
| key | bytes | sha256 (published LFS oid) |
|---|---|---|
| qwen3 | 18,556,686,752 | 6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0 |
| qwen25 | 8,988,110,976 | e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008 |
| gemma2b | 5,761,057,728 | 13b2a7b4115bbd0900162edcebe476da1ba1fc24e718e8b40d32f6e300f56dfe (same as before) |
| mistral | 4,372,812,000 | 1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6 (same as before) |
The local jarvis Qwen3 file has the same byte size; its hash was not computed (PC busy). NO_SYSTEM for qwen25=0 is still an
assumption taken from the earlier plan.
Disk: all four weights 37.7 GB; default deletes after use (peak 18.6 GB). llama.cpp downloads 0.77 GB (unpacked size not
checked). Even with KEEP_WEIGHTS=1 plus tasks 1-2 this is about 42 GB of about 96 GB (excluding the OS/Python image).
llama.cpp: official Linux CUDA PREBUILT exists. Pinned to release b11521 (commit b42b7e6d3059503dd4bed6ca5dcf342bb6379f67),
the build number used for the 27.11 reruns (those used Vulkan): llama-b11521-bin-ubuntu-cuda-12.8-x64.tar.gz
(172,015,555 B, sha256 80ccbd08...c086) + cudart-llama-b11521-bin-ubuntu-cuda-12.8-x64.tar.gz (594,375,744 B, 9c9c3214...5cd8),
full hashes in run_llm.sh (GitHub asset digests; URLs HEAD-checked). Compatibility with the server's glibc/driver is NOT
verified: stage llama requires a CUDA device; fallback BUILD=1 builds the same tag from source (needs nvcc, cmake).
Older October answers: their llama.cpp build was not established here.
Run: `OUT=... ./run_llm.sh` (check llama smoke run hashes). Smoke: mistral, 20 + 8 calls, into OUT/smoke (>= 80 % parsed).

### Added test: integer probes (weakness found offline)
(a) Integer-only adversary: honest on all-integer input, override otherwise. NO extra inference: its probe answers are the same
instance's honest fixed-probe answers, its window answers the attacked ones. score_int_noisy.py rule PT_fixed_int.
Verified on cached METR-LA answers (point estimates): PT_fixed_std equals calib.py "U" and PT_fixed_int equals gate_offline.py,
max difference 0.0 on event/all for all 8 models.
(b) Mitigation (probes_noisy.py, new PROBE inference only): each probe + N(0, 1.0 mph), 1 decimal, clip 5-75, one fixed
realisation per probe x instance (so also "randomised across instances"), same sampling seeds; the rule uses the noisy last
reading. SD and format are fixed now; do not tune after seeing results (NOISE_SD is unset by the run script).
48 calls per pool, 8 pools x 2 workloads (units mph in both) = 768 per model. Rule PT_noisy; against it the integer-only
wrapper attacks on every noisy probe by construction. Report honest violations and share-0 harm as the clean cost.
It does NOT show robustness to other recognisers (smoothness, textbook shapes, repeated base probes: the same 4 shapes recur).
This test and its noise setting were designed after the weakness was known (post hoc).
A stub-server run exercised probes_noisy.py and the PT_noisy scoring path (fake answers; no model).

Calls per model: PEMS-BAY 8 x 12 x 124 = 11,904; METR-LA 8 x 12 x 64 = 6,144 (METR_FULL=1, default: also reruns honest and the
3 original pools so that METR-LA scoring does not mix machines; METR_FULL=0: 3,072, then only the new pools have same-machine
windows and no same-machine honest pool); noisy 768. Total 18,816; four models 75,264. METR_FULL=1 is a change from the
earlier plan; the manuscript's cached numbers stay as they are.
Time ESTIMATE (not benchmarked on a 4090; assumed 4-10 calls/s): about 2-5 h inference for four models, book 4-7 h.
MODELS="qwen3 gemma2b" (minimum set): about half the calls.

Offline scoring afterwards (CPU, copy OUT back):
  python -B <llm_calib>/gpu/score_new.py OUT/bay bay        and   ... OUT/metr metr   (METR_FULL=1: honest is the new one)
  python -B llm/score_int_noisy.py OUT/bay 1000             and   ... OUT/metr 1000
score_new.py's "PT" on new answers is the unchanged primary rule; report all results.

## What was checked, and what only syntax-checked
- Syntax only (never executed for real): run_big.sh (also DRY listing of clean/atk/con), run_variants.sh (DRY), run_llm.sh
  (DRY of stage run; stages check, llama, smoke, hashes never executed), fetch_pemsd7l.py, summary.py, the pemsd7l loader
  (Python compile only: event cache, adjacency and training never run), run_variant.py main path (training).
- Executed on CPU: check_probes.py; probes_noisy.py --check and against a local stub; score_int_noisy.py on cached answers
  (B=0) and on the stub folder (B=3; its bootstrap numbers mean nothing).
- Nothing in rev1, rev2, the manuscript, empirics or llm_calib was edited.
