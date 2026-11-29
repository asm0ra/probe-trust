#!/usr/bin/env bash
# Round 4 (rented GPU): Graph WaveNet adaptive attacks, then FedMID as described in the preprint (fedmid_ref).
cd "$(dirname "$(readlink -f "$0")")"; PY=${PY:-/venv/main/bin/python}; export PT_NOGUARD=1
echo "=== gwn_adapt $(date -u)"; (cd ../strong && bash run_strong.sh gwn_adapt) || { echo "FAILED gwn_adapt"; exit 1; }
echo "=== gwn_clean_check $(date -u)"
(cd ../strong && $PY fedsim.py --chunk 14 --model gwn_local --dataset metr_la --attacks clean --methods fedavg,fltrust,probe2,probe2_fl --seeds 0,1,2 --lr 0.003 --out out/gwn_local/clean_round4.jsonl) || { echo "FAILED gwn_clean_check"; exit 1; }
cd src; declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24)
run() { F=../results/$1.flag; shift; [ -f $F ] || { "$@" && touch $F; } || { echo "FAILED $F"; exit 1; }; }
for DS in metr_la pems_bay pemsd7m; do B="--dataset $DS --norm 1 --delta 0.5 --tau 0.1 --chunk ${CH[$DS]}"
 echo "=== fedmid $DS $(date -u)"
 run fedmidref_${DS}_clean $PY driver.py $B --methods fedmid_ref --seeds 0,1,2,3,4 --clean 1 --out ../results/fedmidref_$DS.jsonl
 for A in hide exagg bias flip alie; do run fedmidref_${DS}_$A $PY driver.py $B --methods fedmid_ref --seeds 0,1,2,3,4 --shares 0.2,0.4,0.6 --attack $A --out ../results/fedmidref_$DS.jsonl; done
done
echo ROUND4_DONE $(date -u)
