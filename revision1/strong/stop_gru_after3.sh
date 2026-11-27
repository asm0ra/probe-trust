#!/usr/bin/env bash
# stop the GRU grid once seeds 0-2 are complete (it is restartable: gru_run.py skips finished runs)
cd "$(dirname "$0")"
until grep -qE "^3 clean|ALLDONE" logs/gru_metr_la.log; do sleep 20; done
for p in $(ps -eo pid,args | grep -E '[g]ru_run\.py' | awk '{print $1}'); do kill "$p"; done
echo STOPPED >> logs/gru_metr_la.log
