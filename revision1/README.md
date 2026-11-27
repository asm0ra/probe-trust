# Revision 1

Code and raw results added while revising the manuscript. The files outside this folder describe the earlier version.

**Corrections to the earlier version**

* LLM experiment: a model instance none of whose probe answers could be parsed received zero violation and full weight, and the violation did not match the stated equation. `llm_scoring/` applies one failure policy to all cached answers. The LLM numbers in the top-level README are superseded (for Mistral-7B the reported failure was caused by this bug).
* The two LLM runs with an added prompt sentence (Gemma-2-9B, Mistral-Nemo-12B) were repeated with a recorded sentence: `llm_rerun/`. The wording used in the first runs was not preserved.
* Persistence baseline: `src/trivial_baselines.py` forecasts a missing last reading as 0 mph, which inflates the METR-LA error. The corrected version (last valid reading) is in `strong/evalx.py` and `strong/persist.py`.
* The rule is now evaluated at every forecast step (`PT_SCORE=horizon`, the default in `src/bfl.py`; `PT_SCORE=mean` gives the earlier score).

| Folder | Content |
|---|---|
| `src/`, `run_*.sh` | simulator with the per-step score, zero-sum and detector-gated attacks, per-seed random generators |
| `llm_scoring/` | revised scoring of the cached LLM answers in `../agentic/` |
| `llm_rerun/` | repeated runs: prompts, raw answers, model hashes and settings (`manifest.json`) |
| `strong/` | cross-silo residual STGCN and persistence-anchored GRU: code, raw runs, per-sensor error sums |
| `empirics/` | rule violations on real traffic, event definitions, crash-record comparison, proposition, cost |
| `results/` | recomputed main grid of the GRU simulator with the per-step score, one JSON line per run; thresholds delta=0.5 sigma, tau=0.1 sigma except in the sensitivity and threshold-selection files |
| `paper/` | `make_tables.py` (rows of the revised GRU-simulator tables, text numbers) and `make_figs.py` (three figures); both read `../results/` |

During the recomputation the root-quality block was first run with the wrong thresholds (a threshold file on the server had been overwritten); those runs were discarded and the block was repeated with the thresholds of the main grid. `run_redo.sh` and `run_rootweak.sh` show the corrected launch.

Datasets, model files and downloaded crash records are not redistributed. Scripts were collected from separate working directories; some expect the datasets under `../data/` or a copy of `data.py` and `h1_v6.py` from `src/`, and have not been re-run from a clean checkout.
