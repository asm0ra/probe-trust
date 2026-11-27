#!/usr/bin/env bash
# run_model.sh <model.gguf> <outdir> <tag> [NO_SYSTEM value]: all pools + coordinator with the fixed suffix
set -e
cd "$(dirname "$(readlink -f "$0")")"
export LLM_URL=http://127.0.0.1:8097/v1/chat/completions OUT_DIR="$2" USER_SUFFIX="$(cat SUFFIX_FIXED.txt)"
[ -n "$4" ] && export NO_SYSTEM=1 || unset NO_SYSTEM
./serve.sh start "$1" "$3"; trap './serve.sh stop' EXIT
PY=python
for p in honest hide exagg hide_aware; do $PY -B -W ignore run_agents.py --pool $p; done
for a in hide exagg hide_aware; do $PY -B -W ignore coord.py $a; done
echo ALL_DONE
