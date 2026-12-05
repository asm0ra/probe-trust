# Second review round (minor revision)

No new training runs. `gen_r2_tables.py` computes two Supplementary Tables of the revised manuscript from raw runs already in `../results/` (plain Python 3, no extra packages):

* Table S47: threshold-selection grid (METR-LA, selection seeds 100 and 101, 40% attackers, per-step score), with the pairs that lie within the one-point tolerance of the selection rule (`../src/pick_norm.py`). Input: `norm_tune.jsonl`.
* Table S48: five against 20 seeds at 60% attackers (hide, false congestion, bias; FedAvg, median, FLTrust, Probe-Trust, cohort-relative variant; three datasets), including the share of all five-seed subsets of the 20 seeds that reach the same verdict on the 10% limit. Inputs: `final_*.jsonl`, `rev_P4_*.jsonl`, `abl_*.jsonl`.

Run: `python3 gen_r2_tables.py` writes `r2_supp_tables.tex` (the LaTeX of both tables) next to the script and prints the summary numbers quoted in the text.
