#!/usr/bin/env bash
# Restart 2026-11-27: the first rootweak run took delta=1.0, tau=0.05 from an overwritten norm_choice.json (kept in results/extra_delta1.0/). Two streams, then the sensitivity point.
cd "$(dirname "$(readlink -f "$0")")"; export PY=/venv/main/bin/python PT_NOGUARD=1 NOWAIT=1
a() { for d in metr_la pems_bay pemsd7m; do bash run_rootweak.sh $d; done; for s in review4 review5 review6 same; do echo "=== $s $(date)"; bash run_$s.sh; done; echo STREAM_DONE $(date); }
b() { bash run_gate2.sh; echo "=== review3 $(date)"; bash run_review3.sh; echo STREAM_DONE $(date); }
a > redo_a.log 2>&1 &
b > redo_b.log 2>&1 &
wait
bash run_post.sh > post.log 2>&1
