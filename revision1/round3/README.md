# Round 3 of the revision experiments (tag revision3)

All runs in this folder were made on a rented RTX 4090 after round 2. Paths of the form `/workspace/...` are server paths; `<project>`, `<work>` and `<local path>` replace paths of the authors' machine.

- `band_criteria_prereg.md` - acceptance criteria for the two-sided band rule, written before its results were inspected.
- `gru/` - GRU simulator with source-faithful baseline variants (`flame_ref`, `foolsgold_ref`, `zenopp_paper`, `fedmid_ref`, attack `fang_rand`), the FLDetector-style detector (`fldetector`), the band rule (`PT_RULE=band`) and the strongest-compliant-attacker search (`PT_JOINT_LAM`, `--hide_mag`, `PT_REPAIR_STEPS`). `run_gru3.sh` (stages band maxdmg fang fldet foolsgold zeno flame), `run_rerun.sh` + `compare_rerun.py` (537 runs from a fresh clone of tag revision2), `results/`, `rerun_from_revision2/`.
- `strong/` - STGCN adaptive attacks and the federated Graph WaveNet variant (district-private adaptive adjacency); `run_strong.sh`, `NOTES.md`, `out/` (per-run jsonl and summary tables; per-day arrays omitted).
- `extra/big/` - PeMS-D7(L), 1,026 clients (`fetch_pemsd7l.py` downloads and verifies the data), results and summary.
- `extra/probe_variants/` - published speed-range probe variants B, C, D (`compare_variants.py`).
- `llm/` - independent PEMS-BAY workload and repeated METR-LA workload for four models (llama.cpp b11521), prompts, scripts, raw answers (`out/bay`, `out/metr`), scores; offline calibration, dependence and integer-probe analyses.
- `incidents/` - SWITRS collision analysis scripts and aggregate results (the collision records themselves are not redistributed; see `extract_switrs.py` for the source).
- `refcode/` - patch with the source-faithful baseline variants and the list of sources read.
- `tools/` - evaluation scripts for the band rule, the compliant-attacker search, Fang/FLDetector, and the bibliography sorter.

Not re-run from a clean clone: the STGCN, Graph WaveNet, LLM, solar and PeMS-D7(L) experiments.
