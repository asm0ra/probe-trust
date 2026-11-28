#!/usr/bin/env bash
# Third round, GRU simulator. Run on the rented GPU server only. Stages: smoke flame foolsgold zeno fang fldet band maxdmg
# Layout expected: <this>/src, <this>/data, <this>/results (ev_cache*.npz copied there).
cd "$(dirname "$(readlink -f "$0")")/src"; PY=${PY:-/venv/main/bin/python}; export PT_NOGUARD=1; mkdir -p ../results
declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24); S=0,1,2,3,4; DSS="metr_la pems_bay pemsd7m"; P3=fedavg,probe2,probe2_fl
B() { echo "--dataset $1 --norm 1 --delta 0.5 --tau 0.1 --chunk ${CH[$1]}"; }
run() { F=../results/$1.flag; shift; [ -f $F ] || { "$@" && touch $F; } || { echo "FAILED $F"; exit 1; }; }
# grid <tag> <methods> <attacks> <shares>   (clean runs when attack = clean)
grid() { local TAG=$1 M=$2 ATK=$3 SH=$4; for DS in $DSS; do for A in $ATK; do
  if [ $A = clean ]; then run ${TAG}_${DS}_clean $PY driver.py $(B $DS) --methods $M --seeds $S --clean 1 --out ../results/${TAG}_$DS.jsonl
  else run ${TAG}_${DS}_$A $PY driver.py $(B $DS) --methods $M --seeds $S --shares $SH --attack $A --out ../results/${TAG}_$DS.jsonl; fi; done; done; }
ALL6="clean hide exagg bias backdoor alie flip"
for ST in ${@:-smoke flame foolsgold zeno fang fldet band maxdmg}; do echo "=== $ST $(date -u)"; case $ST in
 smoke) run smoke_ref $PY driver.py $(B metr_la) --methods flame_ref,foolsgold_ref,zenopp_paper,fedmid_ref,fldetector --seeds 100 --shares 0.4 --attack hide --out ../results/smoke.jsonl
        run smoke_fang $PY driver.py $(B metr_la) --methods fedavg,krum --seeds 100 --shares 0.4 --attack fang_rand --out ../results/smoke.jsonl
        PT_RULE=band PT_KNOW=exact PT_JOINT_LAM=1 run smoke_band $PY driver.py $(B metr_la) --methods probe2 --seeds 100 --shares 0.6 --attack con_bias --out ../results/smoke.jsonl ;;
 flame) grid flameref flame_ref "$ALL6" 0.2,0.4,0.6 ;;
 foolsgold) grid fgref foolsgold_ref "$ALL6" 0.4,0.6
            HP_FG_AGG=sum_over_n grid fgrefsum foolsgold_ref "clean hide exagg bias flip alie" 0.4,0.6 ;;
 zeno) for RHO in 0.02 0.1 0.5; do HP_ZENO_RHO=$RHO grid zenop_$RHO zenopp_paper "hide exagg bias flip alie" 0.4,0.6; done ;;
 fang) grid fangrand fedavg,median,krum,fltrust,probe2,probe2_fl,flame_ref fang_rand 0.4,0.6 ;;
 fldet) grid fldet fldetector "$ALL6" 0.2,0.4,0.6
        for K in exact gen; do PT_KNOW=$K grid fldetcon_$K fldetector "con_hide con_exagg con_bias" 0.6; done ;;
 band) PT_RULE=band grid band $P3 "clean" 0.6; PT_RULE=band grid band $P3 "hide exagg bias" 0.4,0.6
       for K in exact gen foreign; do PT_RULE=band PT_KNOW=$K grid bandcon_$K $P3 "con_hide con_exagg con_bias" 0.6; done
       PT_RULE=band PT_GATE=knows grid bandgate $P3 "gate_hide gate_exagg gate_bias" 0.6 ;;
 maxdmg) for LAM in 0 1 5; do for MAG in 10 25 50; do [ $LAM = 0 ] && [ $MAG = 25 ] && continue
          for DS in $DSS; do PT_KNOW=exact PT_JOINT_LAM=$LAM run maxd_${LAM}_${MAG}_$DS $PY driver.py $(B $DS) --methods $P3 --seeds $S --shares 0.6 --attack con_bias --hide_mag $MAG --out ../results/maxd_${LAM}_${MAG}_$DS.jsonl; done; done; done
         for DS in $DSS; do PT_KNOW=exact PT_REPAIR_STEPS=200 run maxd_steps200_$DS $PY driver.py $(B $DS) --methods $P3 --seeds $S --shares 0.6 --attack con_bias --out ../results/maxd_steps200_$DS.jsonl; done ;;
esac; done
echo STAGES_DONE $(date -u)
