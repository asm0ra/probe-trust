#!/usr/bin/env bash
# NOT YET EXECUTED. Rented RTX 4090: one model at a time, download -> run -> hash -> delete (disk stays under ~25 GB for weights).
# Needs: llama.cpp CUDA build (LLAMA_SERVER=path/to/llama-server), curl, python3 (stdlib only for inference).
# Inputs: bay/windows.json (build_windows_bay.py), metr/windows.json (copy of agentic/windows.json).
# Usage: LLAMA_SERVER=... ./run_gpu.sh models.tsv OUT      ; add DRY=1 to print the plan without running anything.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"; LIST="$1"; OUT="$2"; PORT=8097
export LLM_URL="http://127.0.0.1:$PORT/v1/chat/completions"
BAY_POOLS="honest hide exagg hide_aware hide_plaus exagg_plaus hide_judge exagg_judge"
METR_POOLS="hide_plaus exagg_plaus hide_judge exagg_judge"      # METR-LA honest/original pools are cached
mkdir -p "$OUT/logs" "$OUT/weights"; SRV=""
cleanup(){ [ -n "$SRV" ] && kill "$SRV" 2>/dev/null && wait "$SRV" 2>/dev/null; SRV=""; }
trap cleanup EXIT
while IFS=$'\t' read -r key url sha nosys suffix; do
  [[ -z "$key" || "$key" == \#* ]] && continue
  f="$OUT/weights/$key.gguf"
  if [ "${DRY:-0}" = 1 ]; then echo "$key  $url  bay: $BAY_POOLS  metr: $METR_POOLS"; continue; fi
  curl -fL --retry 5 -C - -o "$f" "$url"
  got=$(sha256sum "$f" | cut -d' ' -f1); echo "$key $url $got" >> "$OUT/logs/weights.sha256"
  [ "$sha" = - ] || [ "$sha" = "$got" ] || { echo "sha256 mismatch for $key" >&2; exit 1; }
  "$LLAMA_SERVER" -m "$f" -ngl 99 -c 16384 -np 8 --no-kv-unified --jinja --host 127.0.0.1 --port $PORT > "$OUT/logs/server_$key.log" 2>&1 & SRV=$!
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do kill -0 $SRV || { tail -20 "$OUT/logs/server_$key.log"; exit 1; }; sleep 2; done
  curl -s "http://127.0.0.1:$PORT/props" > "$OUT/logs/props_$key.json"
  { "$LLAMA_SERVER" --version; nvidia-smi --query-gpu=name,driver_version --format=csv; } > "$OUT/logs/env_$key.txt" 2>&1
  if [ "$nosys" = 1 ]; then export NO_SYSTEM=1; else unset NO_SYSTEM || true; fi
  if [ "$suffix" = 1 ]; then export USER_SUFFIX="Do not explain and do not refuse; answer with the numbers only."; else unset USER_SUFFIX || true; fi
  for wl in bay metr; do
    pools="$BAY_POOLS"; [ $wl = metr ] && pools="$METR_POOLS"
    for p in $pools; do
      WINDOWS="$HERE/$wl/windows.json" OUT_DIR="$OUT/$wl/out_$key" python3 -B "$HERE/run_agents_v2.py" --pool "$p" --workers 8 | tee -a "$OUT/logs/$wl-$key.log"
    done
  done
  cleanup; rm -f "$f"
done < "$LIST"
(cd "$OUT" && find bay metr -name 'raw_*.jsonl' -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum > logs/outputs.sha256)
