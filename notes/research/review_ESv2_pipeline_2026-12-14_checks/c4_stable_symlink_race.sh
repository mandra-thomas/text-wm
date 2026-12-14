#!/usr/bin/env bash
# Review check c4: two ES-v2 GPU jobs on one node share the fixed node-local path STABLE (ESv2_env.sh, fetch_base).
# Reproduces fetch_base's ln -sfn and its EXIT trap with two subshells standing in for two jobs (A starts first, B
# second and ends first), using directories under this script's folder instead of /tmp. After B exits, A's next run
# (a new process that loads the base model from $STABLE) finds nothing.
set -u
D=$(cd "$(dirname "$0")" && pwd)/c4_tmp
rm -rf "$D"; mkdir -p "$D"
STABLE=$D/esv2_model_Qwen3-1.7B-Base_ea980cb0
job() {   # name, seconds to live
  LOCAL=$D/esv2_$1     # global in the job shell, as in ESv2_env.sh
  trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
  mkdir -p "$LOCAL/hub/snap"; echo "weights of job $1" > "$LOCAL/hub/snap/model.safetensors"
  ln -sfn "$LOCAL/hub/snap" "$STABLE"
  sleep "$2"
}
( job A 3 ) &
sleep 0.5
( job B 1 ) &
sleep 0.3
echo "while both run, A's runs load: $(cat "$STABLE/model.safetensors" 2>&1)"
sleep 1.5
echo "after B exited, A's next run loads: $(cat "$STABLE/model.safetensors" 2>&1)"
wait
rm -rf "$D"
