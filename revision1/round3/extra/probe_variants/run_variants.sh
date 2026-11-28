#!/usr/bin/env bash
# NOT YET EXECUTED on a GPU. Probe variants B C D: ind_iid hide, ind_noniid hide, ind_iid exagg x 3 datasets (3 seeds, 60 %, 25 rounds).
# Stages (default all): check smoke run.   Env: PY, DRY=1.  Restart: a flag per finished job; unfinished jobs are recomputed.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"; PY=${PY:-/venv/main/bin/python}; export PYTHONDONTWRITEBYTECODE=1
unset PT_KNOW PT_PROBEGEN PT_PROBERANGE PT_ARCH PT_DOMAIN PT_COMPILE PT_GATE PT_HIDE_THR PT_EXAGG_THR HP_MEDIAN HP_TRIM
mkdir -p out/flags out/logs
for ST in ${@:-check smoke run}; do echo "=== $ST $(date -u)"; case $ST in
 check) for f in data/metr_la.h5 data/adj_mx.pkl data/PEMS-BAY.csv data/adj_mx_PEMS-BAY.pkl data/pemsd7m/PeMSD7_V_228.csv data/pemsd7m/PeMSD7_W_228.csv; do [ -s $f ] || { echo "missing $f (link the data folder to ./data)"; exit 1; }; done
        sha256sum -c --quiet COPIES_SHA256.txt; [ "${DRY:-0}" = 1 ] || $PY check_probes.py ;;
 smoke) # one real job (METR-LA, variant D, exagg: 3 runs) into a separate folder
        if [ "${DRY:-0}" != 1 ]; then rm -rf out/smoke; $PY run_variant.py D metr_la ind_iid exagg --outroot out/smoke | tee out/logs/smoke.log; [ "$(wc -l < out/smoke/D/results/runs_metr_la_ind_iid_exagg.jsonl)" = 3 ]; fi ;;
 run) for V in B C D; do for DS in metr_la pems_bay pemsd7m; do for CFG in ind_iid:hide ind_noniid:hide ind_iid:exagg; do
        G=${CFG%:*}; A=${CFG#*:}; N=${V}_${DS}_${G}_$A
        if [ -f out/flags/$N ]; then echo "skip $N"; continue; fi
        if [ "${DRY:-0}" = 1 ]; then echo "$PY run_variant.py $V $DS $G $A"; continue; fi
        $PY run_variant.py $V $DS $G $A 2>&1 | tee out/logs/$N.log; touch out/flags/$N
      done; done; done ;;
 *) echo "unknown stage $ST"; exit 2 ;;
esac; done
echo STAGES_DONE "$(date -u)"
