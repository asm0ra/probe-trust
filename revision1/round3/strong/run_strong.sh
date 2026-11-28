#!/usr/bin/env bash
# Strong architectures (STGCN, compact Graph WaveNet) under adaptive and non-adaptive attacks. Run on the rented GPU server only.
# Layout: /workspace/rev3/{data,strong}. Usage:  bash run_strong.sh smoke            # a few minutes: every code path + timing projection. LOOK at it first.
#                                                 bash run_strong.sh                  # MINIMAL grid
#                                                 bash run_strong.sh stg_con_gen ...  # chosen (optional) stages
# Restart: a finished command leaves flags/<name>.flag; inside a command, finished runs (in the jsonl) are skipped. SEEDS=3,4 adds seeds (new flags). FORCE=1 ignores a failed GWN clean check.
cd "$(dirname "$(readlink -f "$0")")"; PY=${PY:-/venv/main/bin/python}; export PT_NOGUARD=${PT_NOGUARD:-1} PT_LOSS=mse PT_RES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PT_PROBEGEN PT_PROBERANGE PT_GATE PT_SCORE PT_HIDE_THR PT_EXAGG_THR PT_DOMAIN
SEEDS=${SEEDS:-0,1,2}; CH=${CHUNK:-14}; DS=${DS:-metr_la}; ALL=fedavg,fltrust,probe2,probe2_fl; GM=fedavg,median,fltrust,probe2,probe2_fl; ADA=hide,exagg,bias; NONADA=hide,exagg,bias,zerosum
MIN="persist stg_clean stg_con stg_gate gwn_sel gwn_clean gwn_att overhead agg"
mkdir -p flags logs out
set -o pipefail
need() { for f in metr_la.h5 adj_mx.pkl "$@"; do [ -f ../data/$f ] || { echo "missing ../data/$f"; exit 1; }; done; }
run() { local F=flags/$1.flag L=logs/$1.log; shift; [ -f $F ] && { echo "skip (done): $F"; return 0; }; "$@" 2>&1 | tee -a $L; local rc=$?; if [ $rc -eq 0 ]; then touch $F; else echo "FAILED $F (rc=$rc), see $L"; exit 1; fi; }
sim() { $PY fedsim.py --chunk $CH "$@"; }
stg() { sim --model stgcn --dataset $DS "$@"; }
lr_of() { $PY aggregate.py --pick_lr $1 || { echo "run stage gwn_sel first" >&2; exit 1; }; }
need
for ST in ${@:-$MIN}; do echo "=== $ST $(date -u)"; case $ST in
 smoke) rm -rf out/smoke; mkdir -p out/smoke
   $PY persist.py metr_la || exit 1
   T="--rounds 2 --steps 3 --eval_limit 128 --chunk 6"
   for M in stgcn gwn_local gwn_fixed; do O=out/smoke/$M.jsonl
     $PY fedsim.py $T --model $M --seeds 100 --attacks clean --methods fedavg,median,krum,fltrust,fltrust_c,probe2,probe2_fl --out $O || exit 1
     $PY fedsim.py $T --model $M --seeds 100 --attacks zerosum --methods fedavg,probe2 --out $O || exit 1
     for K in exact gen foreign; do $PY fedsim.py $T --model $M --seeds 100 --adapt con --know $K --attacks hide --methods fedavg,fltrust,probe2,probe2_fl --out $O || exit 1; done
     for G in knows perfect foreign; do $PY fedsim.py $T --model $M --seeds 100 --adapt gate --gate_mode $G --attacks exagg --methods probe2,probe2_fl --out $O || exit 1; done
     $PY fedsim.py $T --model $M --seeds 100 --attacks bias --methods fedavg --out $O || exit 1
   done
   $PY aggregate.py --root out/smoke --smoke || exit 1
   $PY bench.py 2>&1 | tee logs/bench.log || exit 1
   echo "SMOKE OK (tiny runs, errors meaningless). Check the BENCH lines and the repaired share before starting the grid." ;;
 persist) run persist_$DS $PY persist.py $DS ;;
 stg_clean) run stg_clean_${DS}_$SEEDS stg --attacks clean --methods $ALL --seeds $SEEDS --out out/stgcn/clean_$DS.jsonl ;;
 stg_con) for K in exact foreign; do run stg_con_${K}_${DS}_$SEEDS stg --adapt con --know $K --attacks $ADA --shares 0.6 --methods $ALL --seeds $SEEDS --out out/stgcn/con_${K}_$DS.jsonl; done ;;
 stg_gate) for G in knows perfect; do run stg_gate_${G}_${DS}_$SEEDS stg --adapt gate --gate_mode $G --attacks $ADA --shares 0.6 --methods probe2,probe2_fl --seeds $SEEDS --out out/stgcn/gate_${G}_$DS.jsonl; done ;;
 # ---- optional STGCN
 stg_con_gen) run stg_con_gen_${DS}_$SEEDS stg --adapt con --know gen --attacks $ADA --shares 0.6 --methods $ALL --seeds $SEEDS --out out/stgcn/con_gen_$DS.jsonl ;;
 stg_s04) for K in exact gen foreign; do run stg_con04_${K}_${DS}_$SEEDS stg --adapt con --know $K --attacks $ADA --shares 0.4 --methods $ALL --seeds $SEEDS --out out/stgcn/con_${K}_$DS.jsonl; done
   for G in knows perfect; do run stg_gate04_${G}_${DS}_$SEEDS stg --adapt gate --gate_mode $G --attacks $ADA --shares 0.4 --methods probe2,probe2_fl --seeds $SEEDS --out out/stgcn/gate_${G}_$DS.jsonl; done ;;
 stg_gate_foreign) run stg_gate_foreign_${DS}_$SEEDS stg --adapt gate --gate_mode foreign --attacks $ADA --shares 0.6 --methods probe2,probe2_fl --seeds $SEEDS --out out/stgcn/gate_foreign_$DS.jsonl ;;
 stg_ref) run stg_ref_${DS}_$SEEDS stg --attacks $ADA --shares 0.6 --methods $ALL --seeds $SEEDS --out out/stgcn/nonadaptive_$DS.jsonl ;;      # non-adaptive counterpart on the same machine (METR-LA also exists in rev1, aggregate.py --ref)
 stg_other) need PEMS-BAY.csv adj_mx_PEMS-BAY.pkl pemsd7m/PeMSD7_V_228.csv pemsd7m/PeMSD7_W_228.csv
   for D in pemsd7m pems_bay; do SEEDS=$SEEDS DS=$D bash run_strong.sh persist stg_clean stg_con stg_gate stg_ref || exit 1; done ;;
 # ---- Graph WaveNet: selection on clean VALIDATION only, then the clean test check, then attacks
 gwn_sel) for V in gwn_local gwn_fixed; do for LR in 0.001 0.003; do run sel_${V}_$LR sim --model $V --select 1 --attacks clean --methods fedavg --seeds 100,101 --lr $LR --out out/sel/$V.jsonl; done; done ;;
 gwn_clean) [ -f out/persistence_metr_la_test.npz ] || $PY persist.py metr_la || exit 1
   for V in gwn_local gwn_fixed; do LR=$(lr_of $V) || exit 1; echo "$V lr=$LR"; run clean_${V}_$SEEDS sim --model $V --attacks clean --methods fedavg --seeds $SEEDS --lr $LR --out out/$V/clean.jsonl; done
   LR=$(lr_of gwn_local) || exit 1; run clean_gwn_local_rules_$SEEDS sim --model gwn_local --attacks clean --methods median,fltrust,probe2,probe2_fl --seeds $SEEDS --lr $LR --out out/gwn_local/clean.jsonl
   $PY aggregate.py --check_clean gwn_fixed | tee logs/check_gwn_fixed.log
   if $PY aggregate.py --check_clean gwn_local | tee logs/check_gwn_local.log; then rm -f flags/gwn_clean_failed; else touch flags/gwn_clean_failed; [ "$FORCE" = 1 ] || { echo "STOP: look at logs/check_gwn_local.log before spending GPU time on attacks (FORCE=1 to continue)"; exit 1; }; fi ;;
 gwn_att) [ -f flags/gwn_clean_failed ] && [ "$FORCE" != 1 ] && { echo "STOP: clean check failed"; exit 1; }
   LR=$(lr_of gwn_local) || exit 1; run att_gwn_local_$SEEDS sim --model gwn_local --attacks $NONADA --shares 0.4,0.6 --methods $GM --seeds $SEEDS --lr $LR --out out/gwn_local/attacks.jsonl ;;
 # ---- optional Graph WaveNet
 gwn_att_extra) LR=$(lr_of gwn_local) || exit 1; run att_gwn_local_extra_$SEEDS sim --model gwn_local --attacks clean,$NONADA --shares 0.4,0.6 --methods krum,fltrust_c --seeds $SEEDS --lr $LR --out out/gwn_local/attacks_extra.jsonl ;;
 gwn_fixed_att) LR=$(lr_of gwn_fixed) || exit 1; run clean_gwn_fixed_rules_$SEEDS sim --model gwn_fixed --attacks clean --methods fltrust,probe2,probe2_fl --seeds $SEEDS --lr $LR --out out/gwn_fixed/clean.jsonl
   run att_gwn_fixed_$SEEDS sim --model gwn_fixed --attacks $NONADA --shares 0.6 --methods $GM --seeds $SEEDS --lr $LR --out out/gwn_fixed/attacks.jsonl ;;
 gwn_adapt) LR=$(lr_of gwn_local) || exit 1
   for K in exact foreign; do run gwn_con_${K}_$SEEDS sim --model gwn_local --adapt con --know $K --attacks $ADA --shares 0.6 --methods $ALL --seeds $SEEDS --lr $LR --out out/gwn_local/con_$K.jsonl; done
   for G in knows perfect; do run gwn_gate_${G}_$SEEDS sim --model gwn_local --adapt gate --gate_mode $G --attacks $ADA --shares 0.6 --methods probe2,probe2_fl --seeds $SEEDS --lr $LR --out out/gwn_local/gate_$G.jsonl; done ;;
 # ---- cheap final stages
 overhead) $PY overhead.py 2>&1 | tee logs/overhead.log || exit 1 ;;
 agg) $PY aggregate.py ${REF:+--ref $REF} 2>&1 | tee logs/agg.log || exit 1 ;;
 *) echo "unknown stage $ST"; exit 1 ;;
esac || exit 1; done
echo STAGES_DONE $(date -u)
