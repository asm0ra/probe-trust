#!/usr/bin/env bash
# Two parallel workers on one GPU; each stage writes its own result files and has restart flags.
cd "$(dirname "$(readlink -f "$0")")"; export PY=/venv/main/bin/python PT_NOGUARD=1 NOWAIT=1 DK=0.5 TK=0.1
w() { for s in "$@"; do echo "=== $s $(date)"; if [ $s = rootweak ]; then for d in metr_la pems_bay pemsd7m; do bash run_rootweak.sh $d; done; else bash run_$s.sh; fi; done; echo WORKER_DONE $(date); }
w new_rev ablation sens sens_clean review review2 > w1.log 2>&1 &
w final rootweak review3 review4 review5 review6 same > w2.log 2>&1 &
wait
