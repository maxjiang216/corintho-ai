#!/bin/bash
# Alpha-beta self-play with a crafted-feature evaluator (worklog entry 34):
# does the crafted model keep improving where ab-1 plateaued?
#
#   arch/crafted_loop.sh            # RUN=runs/ab-c1, GENS=3
#
# Generation g: ab_selfplay with model g-1 (cpp/crafted_eval.h at the
# leaves), POSITIONS positions at depth 5 (ab_loop's other settings); then
# nnue_feature_train warm-started from g-1 on the last WINDOW generations
# (ab-1's gens 42-44 fill the window at first), lambda 0.8; export; then
# ab_duel (depth 5, DUEL_GAMES) against ab-1 gen 44 (the anchor) and
# against model g-1. Resumable step by step.
set -e
cd "$(dirname "$0")/.."
RUN=${RUN:-runs/ab-c1}
GENS=${GENS:-3}
POSITIONS=${POSITIONS:-200000}
WINDOW=${WINDOW:-4}
STEPS=${STEPS:-40000}
MODE=${MODE:-AB}
HIDDEN=${HIDDEN:-256}
DUEL_GAMES=${DUEL_GAMES:-1000}
START_TAG=${START_TAG:-c_h256_AB}
A=runs/nnue-analysis
PY=.venv/bin/python
CLS=$(cat $A/bins/cls.txt)
G44=runs/ab-1/gen_44/net.bin
mkdir -p "$RUN"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUN/progress.log"; }

if [ ! -f "$RUN/gen_0/model.bin" ]; then
  mkdir -p "$RUN/gen_0"
  cp "$A/bins/$START_TAG.bin" "$RUN/gen_0/model.bin"
  cp "$A/model_$START_TAG.pt" "$RUN/gen_0/model.pt"
fi
DATA=(runs/ab-1/gen_42/data.npy runs/ab-1/gen_43/data.npy runs/ab-1/gen_44/data.npy)
for g in $(seq 1 "$GENS"); do
  G=$RUN/gen_$g P=$RUN/gen_$((g - 1))
  mkdir -p "$G"
  if [ ! -f "$G/data.npy" ]; then
    log "gen $g: self-play, $POSITIONS positions"
    build/ab_selfplay --small $G44 --crafted "$P/model.bin" --cls "$CLS" \
      --out "$G/data.tmp.npy" --positions "$POSITIONS" --threads 18 \
      --depth 5 --seed $((3000 + g)) --report-seconds 120 \
      2> >(tee -a "$G/selfplay.err" >> "$RUN/progress.log") \
      | tee "$G/selfplay.txt"
    mv "$G/data.tmp.npy" "$G/data.npy"
  fi
  DATA+=("$G/data.npy")
  WIN=$(printf '%s\n' "${DATA[@]}" | tail -n "$WINDOW" | paste -sd,)
  if [ ! -f "$G/model.bin" ]; then
    log "gen $g: train on $WIN"
    $PY arch/nnue_feature_train.py --tag "$(basename $RUN)_g$g" \
      --crafted "$MODE" --hidden "$HIDDEN" --mono-m 0 --mono-m2 0 \
      --gens "$WIN" --init-same "$P/model.pt" --steps "$STEPS" --seed "$g" \
      > "$G/train.txt"
    cp "$A/model_$(basename $RUN)_g$g.pt" "$G/model.pt"
    $PY arch/nnue_crafted.py export "$(basename $RUN)_g$g" "$G/model.bin"
  fi
  if [ ! -f "$G/duel_g44.txt" ]; then
    log "gen $g: duel against ab-1 gen 44"
    build/ab_duel --small $G44 --a small --b "crafted:$G/model.bin" \
      --cls "$CLS" --depth 5 --games "$DUEL_GAMES" --threads 18 \
      2> "$G/duel_g44.err" > "$G/duel_g44.txt"
    log "  $(head -1 "$G/duel_g44.txt")"
  fi
  if [ ! -f "$G/duel_prev.txt" ]; then
    log "gen $g: duel against gen $((g - 1))"
    build/ab_duel --small $G44 --a "crafted:$P/model.bin" \
      --b "crafted:$G/model.bin" --cls "$CLS" --depth 5 \
      --games "$DUEL_GAMES" --threads 18 \
      2> "$G/duel_prev.err" > "$G/duel_prev.txt"
    log "  $(head -1 "$G/duel_prev.txt")"
  fi
done
log "done"
