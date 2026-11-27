#!/usr/bin/env bash
# Stronger gated adversaries: knows the server's probe generator (synthetic and public-history probes), and a perfect gate. Waits for the two main workers.
cd "$(dirname "$(readlink -f "$0")")"; while ps -eo args | grep -q "[r]un_workers.sh"; do sleep 120; done
cd src; PY=/venv/main/bin/python; export PT_NOGUARD=1; declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24)
for G in knows perfect; do for DS in metr_la pems_bay pemsd7m; do C="--dataset $DS --norm 1 --delta 0.5 --tau 0.1 --chunk ${CH[$DS]} --seeds 0,1,2,3,4 --methods fedavg,fltrust,probe2,probe2_fl"
 for A in gate_hide gate_exagg gate_bias; do
  F=../results/gate_${G}_${DS}_$A.flag; [ -f $F ] || { PT_GATE=$G $PY driver.py $C --attack $A --out ../results/gate_${G}_$DS.jsonl && touch $F; }
  [ $G = knows ] && { F=../results/gatesame_${G}_${DS}_$A.flag; [ -f $F ] || { PT_GATE=$G PT_PROBEGEN=same $PY driver.py $C --attack $A --out ../results/gatesame_${G}_$DS.jsonl && touch $F; }; }
 done
done; done
echo DONE > ../results/gate2_done.flag
