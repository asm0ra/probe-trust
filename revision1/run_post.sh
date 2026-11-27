#!/usr/bin/env bash
# Sensitivity point (delta=1.0, tau=0.05 sigma): the pair that the pre-fixed selection rule picks under the per-horizon score. Runs after run_gate2.sh.
cd "$(dirname "$(readlink -f "$0")")"; while ps -eo args | grep -q "[r]un_gate2.sh"; do sleep 60; done
[ -f results/gate2_done.flag ] || { echo "gate2 not finished"; exit 1; }
cd src; PY=/venv/main/bin/python; export PT_NOGUARD=1; declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24); ok=1
for DS in metr_la pems_bay pemsd7m; do C="--dataset $DS --norm 1 --delta 1.0 --tau 0.05 --chunk ${CH[$DS]} --seeds 0,1,2,3,4 --methods probe2"
 for A in hide exagg bias; do F=../results/sens_${DS}_1.0_0.05_$A.flag; [ -f $F ] || { $PY driver.py $C --shares 0.4,0.6 --attack $A --out ../results/sens_$DS.jsonl && touch $F; } || ok=0; done
 F=../results/sensclean_${DS}_1.0_0.05.flag; [ -f $F ] || { $PY driver.py $C --clean 1 --out ../results/sensclean_$DS.jsonl && touch $F; } || ok=0
done
[ $ok = 1 ] && echo DONE > ../results/post_done.flag
