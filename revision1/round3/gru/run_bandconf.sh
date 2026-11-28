#!/usr/bin/env bash
# Confirmation of the two-sided rule on new seeds 5-9 (criteria fixed beforehand in band_criteria_prereg.md). Run only if criteria 1-3 hold on seeds 0-4.
cd "$(dirname "$(readlink -f "$0")")/src"; PY=${PY:-/venv/main/bin/python}; export PT_NOGUARD=1 PT_RULE=band
declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24); S=5,6,7,8,9; P3=fedavg,probe2,probe2_fl
B() { echo "--dataset $1 --norm 1 --delta 0.5 --tau 0.1 --chunk ${CH[$1]}"; }
run() { F=../results/$1.flag; shift; [ -f $F ] || { "$@" && touch $F; } || { echo "FAILED $F"; exit 1; }; }
for DS in metr_la pems_bay pemsd7m; do
 run bconf_${DS}_clean $PY driver.py $(B $DS) --methods $P3 --seeds $S --clean 1 --out ../results/bconf_$DS.jsonl
 for A in hide exagg bias; do run bconf_${DS}_$A $PY driver.py $(B $DS) --methods $P3 --seeds $S --shares 0.4,0.6 --attack $A --out ../results/bconf_$DS.jsonl; done
 for K in exact gen foreign; do for A in con_hide con_exagg con_bias; do PT_KNOW=$K run bconfcon_${K}_${DS}_$A $PY driver.py $(B $DS) --methods $P3 --seeds $S --shares 0.6 --attack $A --out ../results/bconfcon_${K}_$DS.jsonl; done; done
done; echo BANDCONF_DONE
