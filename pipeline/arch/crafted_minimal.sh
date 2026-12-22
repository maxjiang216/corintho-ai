#!/bin/bash
# Minimal crafted sets (worklog entry 34): keep only the tactics groups
set -e
cd "$(dirname "$0")/.."
T=".venv/bin/python arch/nnue_feature_train.py --crafted AB --hidden 256 --mono-m 0 --mono-m2 0 --steps 80000"
ALL="A_S_place A_S_move A_S_double A_O_place A_O_move A_O_double A_standing B_S_making B_S_tactics B_O_making B_O_tactics B_breakers"
keep() {
  local tag=$1; shift
  local drop=""
  for g in $ALL; do [[ " $* " == *" $g "* ]] || drop="$drop,$g"; done
  $T --tag "$tag" --crafted-drop "${drop#,}" | tail -1 | cut -c1-120
}
keep min_S_tactics B_S_tactics
keep min_tactics B_S_tactics B_O_tactics
keep min_tactics_near B_S_tactics B_O_tactics A_S_place A_O_place A_S_double A_O_double
