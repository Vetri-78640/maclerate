#!/bin/bash
# Run the sweep on one torch version in a throwaway environment: ./run.sh 2.16.0
cd "$(dirname "$0")" && mkdir -p results && out="results/torch$1.jsonl"
for _ in $(seq 20); do
  uv run -q --no-project --python 3.12 --with "torch==$1" --with numpy python sweep.py "$out" 2> /dev/null && exit 0
  [ -f "$out.current" ] || exit 1
  printf '{"id": "%s", "error": "process crashed"}\n' "$(cat "$out.current")" >> "$out"
done
