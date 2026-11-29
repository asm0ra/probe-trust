#!/usr/bin/env bash
# Independent network pems18 (1,000 PeMS sensors, 2018). Rented 24 GB GPU only (not the user's PC).
# Stages (default all, in order): fetch cache smoke clean atk con summary.   Usage: ./run_big.sh [stage ...]
# Restart: every finished (attack, share, seed list) has a flag in results/; an unfinished one is recomputed from scratch.
# Env: PY, CHUNK (default 6), SEEDS (default 0,1,2,3,4; add seeds later with SEEDS=3,4 after SEEDS=0,1,2), DRY=1 (print only).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/src"; PY=${PY:-/venv/main/bin/python}; export PT_NOGUARD=1 PYTHONDONTWRITEBYTECODE=1
# the paper's settings come from the defaults; stray variables from an earlier shell would silently change the method
unset PT_KNOW PT_PROBEGEN PT_PROBERANGE PT_ARCH PT_SCORE PT_DOMAIN PT_COMPILE PT_GATE PT_REPAIR_LR PT_REPAIR_STEPS PT_HIDE_THR PT_EXAGG_THR HP_MEDIAN HP_TRIM
DS=pems18; CHUNK=${CHUNK:-6}; SEEDS=${SEEDS:-0,1,2,3,4}; TAG=s${SEEDS//,/}; RES=../results; mkdir -p $RES ../logs
M=fedavg,median,krum,fltrust,probe2,probe2_fl; MC=fedavg,fltrust,probe2,probe2_fl
B=(--dataset $DS --norm 1 --delta 0.5 --tau 0.1 --chunk $CHUNK)
job() {  # job <name> <driver args...>   (PT_KNOW is taken from the caller's environment)
  local n=$1_$TAG; shift
  if [ -f $RES/$n.flag ]; then echo "skip $n"; return 0; fi
  if [ "${DRY:-0}" = 1 ]; then echo "PT_KNOW=${PT_KNOW:-} $PY driver.py ${B[*]} $* --out $RES/$n.jsonl"; return 0; fi
  rm -f $RES/$n.part
  $PY driver.py "${B[@]}" "$@" --out $RES/$n.part 2>&1 | tee -a ../logs/$n.log
  mv $RES/$n.part $RES/$n.jsonl; touch $RES/$n.flag
}
for ST in ${@:-fetch cache smoke clean atk con summary}; do echo "=== $ST $(date -u)"; case $ST in
 fetch) [ -f ../data/pems18/pems18_V_1000.npy ] || $PY ../prep_pems18.py ../data/pems18/pems-8w.csv ../data/pems18 | tee ../logs/fetch.log ;;
 cache) [ "${DRY:-0}" = 1 ] || $PY -c 'import torch,bfl; c=bfl.Ctx(torch.device("cpu"),"pems18"); d=c.data; print("N",c.N,"T",d.T,"mean",round(d.mean,2),"sigma",round(d.std,2),"missing",float((~d.valid).mean()),"event share",float(c.ev.mean()),"test event windows",len(c.ev_nodes),"adj edges/node",float((d.adj>0).sum(1).mean()-1))' | tee ../logs/cache.log ;;
 smoke) # one FULL chunk of the most memory-hungry case (con_bias, 60 % attackers), full 25 rounds; read the printed peak memory
   if [ "${DRY:-0}" != 1 ]; then rm -f $RES/smoke.jsonl
     SS=$($PY -c "print(','.join(str(100+i) for i in range($CHUNK)))")
     PT_KNOW=gen $PY driver.py "${B[@]}" --methods probe2_fl --seeds $SS --shares 0.6 --attack con_bias --out $RES/smoke.jsonl 2>&1 | tee ../logs/smoke.log
     $PY driver.py "${B[@]}" --methods median,krum --seeds 100 --shares 0.4 --attack hide --out $RES/smoke.jsonl 2>&1 | tee -a ../logs/smoke.log
   fi ;;
 clean) job clean --methods $M --seeds $SEEDS --clean 1 ;;
 atk) for A in hide exagg bias; do for S in 0.4 0.6; do job atk_${A}_$S --methods $M --seeds $SEEDS --shares $S --attack $A; done; done ;;
 con) for S in 0.4 0.6; do PT_KNOW=gen job con_gen_bias_$S --methods $MC --seeds $SEEDS --shares $S --attack con_bias; done ;;
 summary) [ "${DRY:-0}" = 1 ] || $PY ../summary.py $RES | tee ../logs/summary.tsv ;;
 *) echo "unknown stage $ST"; exit 2 ;;
esac; done
echo STAGES_DONE "$(date -u)"
