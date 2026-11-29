# Round 4 of the revision experiments (tag revision4)

- `strong/` - adaptive attacks (probe-constrained, detector-gated) against the federated Graph WaveNet variant on METR-LA (code in `../round3/strong`, stage `gwn_adapt`), a same-machine clean check, and the regenerated tables (`tables.md`, `summary.csv`).
- `gru/` - FedMID following Algorithm 1 of the preprint (`fedmid_ref`, code in `../round3/gru/src`), three datasets, five seeds; `run_round4.sh`.
- `indep/` - independent network: 1,000 of 11,160 PeMS sensors from the first eight weeks of 2018 (Chen et al., Zenodo record 3939793, CC-BY-4.0; `prep_pems18.py` draws them with seed 2018; `pems18_meta.json` lists the rows and the checksum of the source file). No sensor graph is released, so neighbours are correlation-based. Main non-adaptive grid and the probe-constrained bias attack, three seeds.

Not re-run from a clean clone.

Note (tag revision5): the attack-free Graph WaveNet runs were repeated on the round-4 server (`strong/clean_round4.jsonl`) and wrote their per-day arrays under the same file names as the first reference run, which was overwritten. `tables.md` and `summary.csv` were regenerated without `clean_round4.jsonl` as a separate input, so every Graph WaveNet harm is computed against the repeated reference (three seeds, counted once).
