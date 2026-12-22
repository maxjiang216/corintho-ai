#!/bin/bash
# Group ablation of the crafted features (worklog entry 34): h256, mode AB,
# no monotone constraint, 80k steps on ab-1 gens 41-44 (as c_h256_AB), with
# one group (or a set) zeroed. Results in runs/nnue-analysis/train.jsonl,
# tags abl_<name>. Skips tags already present.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() {
  local tag=abl_$1 drop=$2 seed=${3:-0}
  grep -q "\"tag\": \"$tag\"" runs/nnue-analysis/train.jsonl && return
  echo "[$(date +%H:%M:%S)] $tag drop=$drop"
  $PY arch/nnue_feature_train.py --tag "$tag" --crafted AB --hidden 256 \
    --mono-m 0 --mono-m2 0 --steps 80000 --seed "$seed" \
    --crafted-drop "$drop" | tail -1 | cut -c1-200
}
run base_s1 "" 1
for g in A_S_place A_S_move A_S_double A_O_place A_O_move A_O_double \
         A_standing B_S_making B_S_tactics B_O_making B_O_tactics B_breakers; do
  run "$g" "$g"
done
run near_all A_S_place,A_S_move,A_O_place,A_O_move
run making_all B_S_making,B_O_making
run standing_all A_standing,B_breakers
run opp_all A_O_place,A_O_move,A_O_double,B_O_making,B_O_tactics
echo done
