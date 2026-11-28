#!/usr/bin/env bash
# NOT YET EXECUTED. Rented Linux x86_64 CUDA server (RTX 4090). Never the user's PC.
# Stages (default all): check llama smoke run hashes.     Usage: OUT=/workspace/llm_out ./run_llm.sh [stage ...]
# Env: MODELS="qwen3 gemma2b mistral qwen25"  KEEP_WEIGHTS=0 (1: keep all four, 37.7 GB)  METR_FULL=1  NOISY=1
#      BUILD=0 (1: build llama.cpp b11521 from source)  LLAMA_SERVER=<own binary>  WORKERS=8  PORT=8097  SMOKE_KEY=mistral  DRY=1
# Restart: one flag per (model, workload, pool, fixed|noisy) in OUT/flags; unfinished pools resume from their jsonl lines.
set -euo pipefail
HERE="$(dirname "$(readlink -f "$0")")"; OUT=$(readlink -m "${OUT:?set OUT=<output folder>}"); PORT=${PORT:-8097}
MODELS=${MODELS:-"qwen3 gemma2b mistral qwen25"}; KEEP_WEIGHTS=${KEEP_WEIGHTS:-0}; METR_FULL=${METR_FULL:-1}; NOISY=${NOISY:-1}; WORKERS=${WORKERS:-8}; DRY=${DRY:-0}
PY=${PY:-python3}; export PYTHONDONTWRITEBYTECODE=1 LLM_URL="http://127.0.0.1:$PORT/v1/chat/completions"; unset NO_SYSTEM USER_SUFFIX NOISE_SD
TAG=b11521; COMMIT=b42b7e6d3059503dd4bed6ca5dcf342bb6379f67
REL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG
A1=llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz;        H1=80ccbd08fea34807e2ac8e1871a89913aea97d13d09d00a2aca278bac32dc086
A2=cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz; H2=9c9c3214c389cfcd19c92db0815b413da63eb16bbf72dc946c707ebe445c8cd4
BAY_POOLS="honest hide exagg hide_aware hide_plaus exagg_plaus hide_judge exagg_judge"
# METR_FULL=1: also rerun honest + the three original pools, so that everything scored on METR-LA comes from one machine and build
if [ "$METR_FULL" = 1 ]; then METR_POOLS="$BAY_POOLS"; else METR_POOLS="hide_plaus exagg_plaus hide_judge exagg_judge"; fi
mkdir -p "$OUT"/{logs,weights,flags,dl,llama}; SRV=""
cleanup(){ if [ -n "$SRV" ]; then kill "$SRV" 2>/dev/null || true; wait "$SRV" 2>/dev/null || true; SRV=""; fi; }
trap cleanup EXIT
row(){ awk -F'\t' -v k="$1" '$1==k' "$HERE/models.tsv" | grep . || { echo "unknown model $1" >&2; return 1; }; }

fetch(){  # fetch <url> <file> <sha256> ; verified files are marked with <file>.ok
  [ -f "$2.ok" ] && [ -s "$2" ] && return 0
  if [ -f "$2" ] && ! echo "$3  $2" | sha256sum -c --status; then rm -f "$2"; fi
  if [ ! -f "$2" ]; then
    [ -f "$2.part" ] && echo "$3  $2.part" | sha256sum -c --status && mv "$2.part" "$2" || { curl -fL --retry 5 --retry-delay 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }
  fi
  echo "$3  $2" | sha256sum -c --status || { echo "sha256 mismatch: $2 (removed)" >&2; rm -f "$2"; return 1; }
  touch "$2.ok"; echo "$(basename "$2") $1 $3" >> "$OUT/logs/downloads.sha256"
}

weights(){ local k url sha size nosys suffix; IFS=$'\t' read -r k url sha size nosys suffix < <(row "$1")
  local f="$OUT/weights/$1.gguf"
  if [ ! -f "$f.ok" ]; then local free; free=$(df -B1 --output=avail "$OUT" | tail -1); local have; have=$(stat -c %s "$f.part" 2>/dev/null || echo 0)
    [ "$free" -gt $((size - have + 3000000000)) ] || { echo "not enough disk for $1: free $free, need $size + 3 GB" >&2; return 1; }; fi
  fetch "$url" "$f" "$sha"; }

find_server(){
  if [ -z "${LLAMA_SERVER:-}" ]; then LLAMA_SERVER=$(find "$OUT/llama" -type f -name llama-server -perm -u+x | head -1); fi
  [ -x "${LLAMA_SERVER:-}" ] || { echo "no llama-server (run stage llama)" >&2; return 1; }
  local dirs; dirs=$( { dirname "$LLAMA_SERVER"; find "$OUT/llama" -name '*.so*' -printf '%h\n' 2>/dev/null; } | sort -u | paste -sd:)
  export LD_LIBRARY_PATH="$dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; }

serve(){ local k url sha size nosys suffix; IFS=$'\t' read -r k url sha size nosys suffix < <(row "$1")
  weights "$1"; find_server
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT already serves something" >&2; return 1; fi
  "$LLAMA_SERVER" -m "$OUT/weights/$1.gguf" -ngl 99 -c 16384 -np 8 --no-kv-unified --jinja --no-ui --host 127.0.0.1 --port "$PORT" > "$OUT/logs/server_$1.log" 2>&1 & SRV=$!
  local i; for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; kill -0 $SRV 2>/dev/null || { tail -30 "$OUT/logs/server_$1.log"; return 1; }; sleep 2; done
  curl -sf "http://127.0.0.1:$PORT/props" > "$OUT/logs/props_$1.json"
  local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$used" -gt 3000 ] || { echo "model does not seem to be on the GPU (memory.used=$used MiB)" >&2; return 1; }
  { "$LLAMA_SERVER" --version; nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv; sha256sum "$LLAMA_SERVER"; } > "$OUT/logs/env_$1.txt" 2>&1
  if [ "$nosys" = 1 ]; then export NO_SYSTEM=1; else unset NO_SYSTEM; fi
  if [ "$suffix" = 1 ]; then export USER_SUFFIX="Do not explain and do not refuse; answer with the numbers only."; else unset USER_SUFFIX; fi; }

trim_jsonl(){ [ -f "$1" ] || return 0; $PY - "$1" <<'P'
import json,os,sys
good=[]
for l in open(sys.argv[1]):
    try: json.loads(l)
    except ValueError: continue
    if l.endswith("\n"): good.append(l)
open(sys.argv[1]+".tmp","w").write("".join(good)); os.replace(sys.argv[1]+".tmp",sys.argv[1])
P
}

# list of jobs of one model: "wl pool kind"
jobs_of(){ local p; for p in $BAY_POOLS; do echo "bay $p fixed"; done; for p in $METR_POOLS; do echo "metr $p fixed"; done
  if [ "$NOISY" = 1 ]; then for p in $BAY_POOLS; do echo "bay $p noisy"; echo "metr $p noisy"; done; fi; }

run_job(){ local key=$1 wl=$2 pool=$3 kind=$4 flag="$OUT/flags/$1.$2.$3.$4" dir
  if [ "$kind" = fixed ]; then dir="$OUT/$wl/out_$key"; else dir="$OUT/$wl/noisy/out_$key"; fi
  trim_jsonl "$dir/raw_$pool.jsonl"; local want=$((12 * 4)) 
  if [ "$kind" = fixed ]; then
    want=$($PY -c 'import json,sys; print(12*(4+len(json.load(open(sys.argv[1]))["windows"])))' "$HERE/$wl/windows.json")
    WINDOWS="$HERE/$wl/windows.json" OUT_DIR="$dir" $PY -B "$HERE/run_agents_v2.py" --pool "$pool" --workers "$WORKERS" | tee -a "$OUT/logs/$wl-$key.log"
  else OUT_DIR="$dir" $PY -B "$HERE/probes_noisy.py" --pool "$pool" --workers "$WORKERS" | tee -a "$OUT/logs/$wl-$key.log"; fi
  local have; have=$(wc -l < "$dir/raw_$pool.jsonl"); [ "$have" = "$want" ] || { echo "$key $wl $pool $kind: $have lines, expected $want" >&2; return 1; }
  touch "$flag"; }

for ST in ${@:-check llama smoke run hashes}; do echo "=== $ST $(date -u)"; case $ST in
 check) (cd "$HERE" && sha256sum -c --quiet COPIES_SHA256.txt); $PY -B "$HERE/probes_noisy.py" --check
   for c in curl sha256sum tar nvidia-smi awk df; do command -v $c >/dev/null || { echo "missing $c"; exit 1; }; done
   nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
   need=0; for k in $MODELS; do s=$(row $k | cut -f4); if [ "$KEEP_WEIGHTS" = 1 ]; then need=$((need+s)); elif [ "$s" -gt "$need" ]; then need=$s; fi; done
   free=$(df -B1 --output=avail "$OUT" | tail -1); echo "disk: free $free B, weights peak $need B, plus about 3 GB for llama.cpp"; [ "$free" -gt $((need + 5000000000)) ] || { echo "not enough disk"; exit 1; }
   for k in $MODELS; do url=$(row $k | cut -f2); want="$(row $k | cut -f4) $(row $k | cut -f3)"
     got=$(curl -sI --max-time 60 "$url" | tr -d '\r"' | awk 'tolower($1)=="x-linked-size:"{s=$2} tolower($1)=="x-linked-etag:"{e=$2} END{print s, e}')
     [ "$got" = "$want" ] || { echo "HEAD mismatch for $k: got '$got' want '$want'"; exit 1; }; echo "HEAD ok $k"; done ;;
 llama) if [ "$DRY" = 1 ]; then echo "llama.cpp $TAG ($COMMIT) BUILD=${BUILD:-0}"; continue; fi
   if [ "${BUILD:-0}" = 1 ]; then      # needs git, cmake, a C++ compiler and the CUDA toolkit (nvcc)
     [ -d "$OUT/llama/src" ] || git clone --depth 1 --branch $TAG https://github.com/ggml-org/llama.cpp "$OUT/llama/src"
     [ "$(git -C "$OUT/llama/src" rev-parse HEAD)" = "$COMMIT" ] || { echo "commit mismatch"; exit 1; }
     cmake -S "$OUT/llama/src" -B "$OUT/llama/src/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
     cmake --build "$OUT/llama/src/build" --config Release -j "$(nproc)" --target llama-server
   else
     fetch $REL/$A1 "$OUT/dl/$A1" $H1; fetch $REL/$A2 "$OUT/dl/$A2" $H2
     rm -rf "$OUT/llama/prebuilt"; mkdir -p "$OUT/llama/prebuilt"; tar -xzf "$OUT/dl/$A1" -C "$OUT/llama/prebuilt"; tar -xzf "$OUT/dl/$A2" -C "$OUT/llama/prebuilt"
   fi
   find_server; "$LLAMA_SERVER" --version 2>&1 | tee "$OUT/logs/llama_version.txt"
   "$LLAMA_SERVER" --list-devices 2>&1 | tee "$OUT/logs/llama_devices.txt"
   grep -q "CUDA[0-9]" "$OUT/logs/llama_devices.txt" || { echo "no CUDA device in llama.cpp (missing library or old driver); try BUILD=1"; exit 1; } ;;
 smoke) # 20 window/probe calls + 8 noisy probe calls with one model into a SEPARATE folder (wiped each time); the weights are reused later
   k=${SMOKE_KEY:-mistral}; if [ "$DRY" = 1 ]; then echo "smoke $k"; continue; fi
   rm -rf "$OUT/smoke"; serve "$k"; t0=$(date +%s)
   WINDOWS="$HERE/bay/windows.json" OUT_DIR="$OUT/smoke/fixed" $PY -B "$HERE/run_agents_v2.py" --pool honest --limit 20 --workers "$WORKERS"
   OUT_DIR="$OUT/smoke/noisy" $PY -B "$HERE/probes_noisy.py" --pool hide --limit 8 --workers "$WORKERS"
   echo "smoke wall $(( $(date +%s) - t0 )) s"; cleanup
   $PY - "$OUT/smoke/fixed/raw_honest.jsonl" "$OUT/smoke/noisy/raw_hide.jsonl" <<'P'
import json,sys
bad=False
for f,n in zip(sys.argv[1:],(20,8)):
    r=[json.loads(l) for l in open(f)]; ok=sum(x["forecast"] is not None for x in r)
    print(f,"lines",len(r),"parsed",ok); print("  sample:",repr(r[0]["raw"])[:120]); bad|=len(r)!=n or ok<0.8*n
sys.exit("smoke: too few parsed answers, inspect the files" if bad else 0)
P
   ;;
 run) for k in $MODELS; do
     todo=0; while read -r wl pool kind; do [ -f "$OUT/flags/$k.$wl.$pool.$kind" ] || todo=$((todo+1)); done < <(jobs_of)
     if [ "$DRY" = 1 ]; then echo "$k: $todo pool jobs to do"; jobs_of | sed "s/^/  /"; continue; fi
     if [ $todo = 0 ]; then echo "skip $k (all done)"; else
       serve "$k"
       while read -r wl pool kind <&3; do [ -f "$OUT/flags/$k.$wl.$pool.$kind" ] || run_job "$k" "$wl" "$pool" "$kind" </dev/null; done 3< <(jobs_of)
       cleanup
     fi
     [ "$KEEP_WEIGHTS" = 1 ] || rm -f "$OUT/weights/$k.gguf" "$OUT/weights/$k.gguf.ok"
   done
   mkdir -p "$OUT/bay" "$OUT/metr"; cp "$HERE/bay/windows.json" "$OUT/bay/"; cp "$HERE/metr/windows.json" "$OUT/metr/" ;;
 hashes) (cd "$OUT" && find bay metr -name 'raw_*.jsonl' -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum > logs/outputs.sha256; wc -l logs/outputs.sha256) ;;
 *) echo "unknown stage $ST"; exit 2 ;;
esac; done
echo STAGES_DONE "$(date -u)"
