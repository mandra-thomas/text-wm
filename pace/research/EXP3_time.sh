#!/bin/bash
# Slurm time string -> seconds (sourced by EXP3_submit.sh; review m2). Accepts the sbatch -t forms
# MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS. Prints nothing and returns 1 on any other form.
exp3_time_to_s() {
  local t="$1" d=0 rest h=0 m=0 s=0
  if [[ "$t" =~ ^([0-9]+)-(.+)$ ]]; then d="${BASH_REMATCH[1]}"; rest="${BASH_REMATCH[2]}"
    IFS=: read -r h m s <<< "$rest"
    [[ "$rest" =~ ^[0-9]+(:[0-9]+){0,2}$ ]] || return 1
  elif [[ "$t" =~ ^[0-9]+$ ]]; then m="$t"
  elif [[ "$t" =~ ^[0-9]+:[0-9]+$ ]]; then IFS=: read -r m s <<< "$t"
  elif [[ "$t" =~ ^[0-9]+:[0-9]+:[0-9]+$ ]]; then IFS=: read -r h m s <<< "$t"
  else return 1; fi
  echo $(( 10#${d:-0} * 86400 + 10#${h:-0} * 3600 + 10#${m:-0} * 60 + 10#${s:-0} ))
}
