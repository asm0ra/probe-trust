cd "$(dirname "$0")"; P=python
run(){ PT_LOSS=$1 nice $P stg.py --methods fedavg --attacks clean --seeds 100,101 --rounds $2 --steps $3 --lr $4 --select 1 --out out/sel_stg.jsonl 2>&1 | grep -E "^fedavg|batch" ; echo "^ $1 $2x$3 lr$4 res=${PT_RES:-1}"; }
"$@"
