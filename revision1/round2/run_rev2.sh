#!/usr/bin/env bash
# Second round of review experiments. Run on the rented GPU server only. Stages: smoke verify ci con gatelog tune median
cd "$(dirname "$(readlink -f "$0")")/src"; PY=${PY:-python}; export PT_NOGUARD=1; mkdir -p ../results ../logs
declare -A CH=([metr_la]=40 [pemsd7m]=32 [pems_bay]=24); S=0,1,2,3,4; M=fedavg,fltrust,probe2,probe2_fl; DSS="metr_la pems_bay pemsd7m"
B() { echo "--dataset $1 --norm 1 --delta 0.5 --tau 0.1 --chunk ${CH[$1]}"; }
run() { F=../results/$1.flag; shift; [ -f $F ] || { "$@" && touch $F; } || { echo "FAILED $F"; exit 1; }; }
for ST in ${@:-smoke verify ci con gatelog tune median}; do echo "=== $ST $(date -u)"; case $ST in
 smoke) run smoke $PY driver.py $(B metr_la) --methods fedavg,probe2 --seeds 100 --shares 0.6 --attack con_hide --out ../results/smoke.jsonl ;;
 verify) /venv/main/bin/pip install -q --no-deps byzfl >/dev/null 2>&1 || echo "byzfl not installed"; run verify $PY verify_baselines.py ;;
 ci) run ci $PY ci_all.py ${OLD:-../../rev1/results} ../results/ci_all.csv ;;
 con) for K in exact gen; do for DS in $DSS; do for A in con_hide con_exagg con_bias; do PT_KNOW=$K run con_${K}_${DS}_$A $PY driver.py $(B $DS) --methods $M --seeds $S --shares 0.4,0.6 --attack $A --out ../results/con_${K}_$DS.jsonl; done; done; done ;;
 con2) for CFG in syn:foreign pub:gen pub:foreign; do IFS=: read SRV K <<<"$CFG"; for DS in $DSS; do for A in con_hide con_exagg con_bias; do G=""; [ $SRV = pub ] && G=same; PT_PROBEGEN=$G PT_KNOW=$K run con2_${SRV}_${K}_${DS}_$A $PY driver.py $(B $DS) --methods fedavg,probe2,probe2_fl --seeds $S --shares 0.6 --attack $A --out ../results/pcon_${SRV}_${K}_$DS.jsonl; done; done; done ;;
 gatelog) for G in foreign knows; do for DS in $DSS; do for A in gate_hide gate_exagg gate_bias; do PT_GATE=$G run glog_${G}_${DS}_$A $PY driver.py $(B $DS) --methods probe2,probe2_fl --seeds $S --shares 0.4,0.6 --attack $A --out ../results/glog_${G}_$DS.jsonl; done; done; done ;;
 tune) for CFG in trimmed:HP_TRIM:0.1 trimmed:HP_TRIM:0.2 trimmed:HP_TRIM:0.3 trimmed:HP_TRIM:0.4 normbound:HP_NB:0.5 normbound:HP_NB:1.0 normbound:HP_NB:2.0 zenopp:HP_ZENO_RHO:0.001 zenopp:HP_ZENO_RHO:0.1 zenopp:HP_ZENO_RHO:0.5 foolsgold:HP_FG_KAPPA:0.5 foolsgold:HP_FG_KAPPA:1.0 foolsgold:HP_FG_KAPPA:2.0; do IFS=: read ME VAR VAL <<<"$CFG"
   export $VAR=$VAL; run tune_${ME}_${VAL}_clean $PY driver.py $(B metr_la) --methods $ME --seeds 100,101 --clean 1 --out ../results/tune_${ME}_${VAL}.jsonl
   for A in hide exagg bias; do run tune_${ME}_${VAL}_$A $PY driver.py $(B metr_la) --methods $ME --seeds 100,101 --shares 0.4,0.6 --attack $A --out ../results/tune_${ME}_${VAL}.jsonl; done; unset $VAR; done ;;
 median) for DS in pemsd7m; do for A in hide exagg bias backdoor alie flip; do HP_MEDIAN=standard run medstd_${DS}_$A $PY driver.py $(B $DS) --methods median --seeds $S --attack $A --out ../results/medstd_$DS.jsonl; done; done ;;
esac; done
echo STAGES_DONE $(date -u)
