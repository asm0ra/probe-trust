#!/usr/bin/env bash
# Extended clean-checkout re-run: a fresh clone of tag revision2, a stratified sample of the stored GRU runs, comparison of RMSE.
set -e; cd "$(dirname "$(readlink -f "$0")")"; PY=${PY:-/venv/main/bin/python}; export PT_NOGUARD=1
[ -d clean ] || git clone -q --branch revision2 --depth 1 https://github.com/asm0ra/probe-trust clean
cd clean/revision1; mkdir -p results; ln -sfn "$(readlink -f ../../data)" data; echo '{"delta": 0.5, "tau": 0.1}' > results/norm_choice.json; cd src
declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24); M=fedavg,median,trimmed,krum,normbound,bulyan,foolsgold,fltrust,probe,probe2,probe2_fl
for DS in metr_la pems_bay pemsd7m; do C="--dataset $DS --norm 1 --delta 0.5 --tau 0.1 --chunk ${CH[$DS]}"
 for A in exagg bias flip alie backdoor; do [ -f ../results/rr_${DS}_$A.flag ] || { $PY driver.py $C --methods $M --seeds 0 --shares 0.2,0.4,0.6 --attack $A --out ../results/rr_$DS.jsonl && touch ../results/rr_${DS}_$A.flag; }; done
 [ -f ../results/rr_${DS}_zs.flag ] || { $PY driver.py $C --methods fedavg,probe2,probe2_fl --seeds 0,1 --shares 0.6 --attack zerosum --hide_mag 25 --out ../results/rrzs_$DS.jsonl && touch ../results/rr_${DS}_zs.flag; }
 [ -f ../results/rr_${DS}_gate.flag ] || { PT_GATE=knows $PY driver.py $C --methods fedavg,fltrust,probe2,probe2_fl --seeds 0,1 --shares 0.6 --attack gate_bias --out ../results/rrgate_$DS.jsonl && touch ../results/rr_${DS}_gate.flag; }
done
echo RERUN_DONE
