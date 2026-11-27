#!/usr/bin/env bash
# After the main STGCN grid: bias +8 mph (the magnitude stated in the paper text), then clean + hide/zero-sum on the other two datasets. Restartable.
cd "$(dirname "$(readlink -f "$0")")"; P=python; export PT_LOSS=mse; C="--rounds 60 --steps 40 --chunk 14"
until grep -q ALLDONE logs/stg_metr_la.log; do sleep 20; done
nice $P overhead.py > logs/overhead.log 2>&1
nice $P beat.py metr_la > logs/beat.log 2>&1
nice $P stg.py $C --attacks bias --hide_mag 8 --methods fedavg,krum,fltrust,fltrust_c,probe2,probe2_fl --seeds 0,1,2 --out out/stg_metr_la_bias8.jsonl > logs/stg_bias8.log 2>&1
for DS in pemsd7m pems_bay; do
  nice $P persist.py $DS > logs/persist_$DS.log 2>&1
  nice $P stg.py $C --dataset $DS --attacks clean --methods fedavg,probe2 --seeds 0,1,2 --out out/stg_$DS.jsonl > logs/stg_$DS.log 2>&1
  nice $P beat.py $DS > logs/beat_$DS.log 2>&1
  nice $P stg.py $C --dataset $DS --attacks hide,bias,zerosum --shares 0.6 --methods fedavg,median,fltrust,fltrust_c,probe2,probe2_fl --seeds 0,1,2 --out out/stg_$DS.jsonl >> logs/stg_$DS.log 2>&1
done
echo EXTRADONE > logs/extra.done
