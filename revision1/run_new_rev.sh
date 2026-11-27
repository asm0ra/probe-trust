#!/usr/bin/env bash
# New experiments of the revision: zero-sum attack (R2#2) and detector-gated adversary (R1#13, R2#3, R3#1), synthetic and public-history probes.
cd "$(dirname "$(readlink -f "$0")")/src"; PY=${PY:-/venv/main/bin/python}; declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24)
M=fedavg,median,fltrust,probe2,probe2_fl; S=0,1,2,3,4
for DS in metr_la pems_bay pemsd7m; do C="--dataset $DS --norm 1 --delta $DK --tau $TK --chunk ${CH[$DS]} --seeds $S"
 for A in gate_hide gate_exagg gate_bias; do
  F=../results/gate_${DS}_$A.flag; [ -f $F ] || { $PY driver.py $C --methods $M --attack $A --out ../results/gate_$DS.jsonl && touch $F; }
  F=../results/gatesame_${DS}_$A.flag; [ -f $F ] || { PT_PROBEGEN=same $PY driver.py $C --methods $M --attack $A --out ../results/gatesame_$DS.jsonl && touch $F; }
 done
 for MAG in 4 6 12 25; do F=../results/zs_${DS}_$MAG.flag; [ -f $F ] || { $PY driver.py $C --methods $M --attack zerosum --hide_mag $MAG --out ../results/zs_$DS.jsonl && touch $F; }; done
done
echo DONE > ../results/new_done.flag
