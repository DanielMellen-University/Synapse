#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
cargo build --workspace --release --locked -j 4

demo_dir=$(mktemp -d)
server_pid=
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  rm -r -- "$demo_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ((line = 0; line < 64; line++)); do
  printf '%s\n' 'hello world'
done > "$demo_dir/corpus.txt"

target_dir="${CARGO_TARGET_DIR:-target}"
"$target_dir/release/synapse" train "$demo_dir/corpus.txt" "$demo_dir/demo.syn" \
  --steps 2 --batch-size 1
: > "$demo_dir/server.log"
"$target_dir/release/axon" "$demo_dir/demo.syn" 127.0.0.1:0 > "$demo_dir/server.log" &
server_pid=$!

address=
for ((attempt = 0; attempt < 100; attempt++)); do
  if read -r _ _ _ address < "$demo_dir/server.log"; then
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    break
  fi
  sleep 0.05
done
if [[ -z "$address" ]]; then
  printf '%s\n' 'Axon failed to start.' >&2
  exit 1
fi

curl --fail --silent --show-error --max-time 15 \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"hello ","max_tokens":8,"seed":47}' "http://$address/generate"
printf '\n'
curl -N --fail --silent --show-error --max-time 15 \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"hello ","max_tokens":8,"stream":true}' "http://$address/generate"
