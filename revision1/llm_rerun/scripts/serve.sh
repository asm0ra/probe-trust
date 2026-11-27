#!/usr/bin/env bash
# serve.sh start <model.gguf> <logname> | stop.  Flags follow the October server logs: 4 slots, 2048 tokens per slot, non-unified KV.
cd "$(dirname "$(readlink -f "$0")")"
if [ "$1" = start ]; then
  ./llama.cpp-b11521/llama-server -m "$2" --device Vulkan0 -ngl 99 -c 8192 -np 4 --no-kv-unified --jinja --host 127.0.0.1 --port 8097 --no-ui > "logs/server_$3.log" 2>&1 &
  echo $! > logs/server.pid
  for i in $(seq 1 600); do curl -sf http://127.0.0.1:8097/health >/dev/null && exit 0; kill -0 "$(cat logs/server.pid)" 2>/dev/null || { tail -20 "logs/server_$3.log"; exit 1; }; read -t 1 <> <(:) ; done; exit 1
else
  P=$(cat logs/server.pid); kill "$P"; while kill -0 "$P" 2>/dev/null; do read -t 1 <> <(:); done; rm logs/server.pid
fi
