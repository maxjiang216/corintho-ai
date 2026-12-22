#!/usr/bin/env bash
# From the repo root. All builds, model copies, generated rows and logs stay in D.
set -euo pipefail
stage=${1:-cpu}
D=$(mktemp -d /tmp/corintho-audit.XXXXXXXX)
echo "Audit files in $D"
cp worklog/az-audit/*.{cpp,py,mjs} worklog/az-audit/cases "$D/"
mkdir "$D"/{m,fresh,model,ref,before,after,cap,mixed}
PY=pipeline/.venv/bin/python
export OMP_NUM_THREADS=4
unset SERVICE
make -C pipeline -j4 BUILD="$D" >"$D/build.log" 2>&1
"$PY" "$D/instrument.py"
# Compile the traced Trainer and both of its callers with the extra seed field.
# The match diagnostic in m/ uses the original Trainer header and objects.
cat >"$D/check.mk" <<'MK'
include Makefile
diagnostics:
	$(CXX) $(CXXFLAGS) $(INC) $(BUILD)/m/match.cpp $(filter-out $(BUILD)/corintho_play.o,$(OBJS)) $(LDFLAGS) -o $(BUILD)/match
	$(CXX) $(CXXFLAGS) $(INC) $(BUILD)/infer.cpp $(BUILD)/backend.o $(BUILD)/mlp.o $(LDFLAGS) -o $(BUILD)/infer
	$(CXX) $(CXXFLAGS) $(INC) $(BUILD)/mcts.cpp $(CORE:%=$(BUILD)/%.o) $(LDFLAGS) -o $(BUILD)/mcts
	$(CXX) $(CXXFLAGS) $(INC) $(BUILD)/verify.cpp $(CORE:%=$(BUILD)/%.o) $(LDFLAGS) -o $(BUILD)/verify
	$(CXX) $(CXXFLAGS) -I$(BUILD) $(INC) $(BUILD)/trainer.cpp $(BUILD)/selfplayer.cpp $(BUILD)/corintho_play.cpp $(filter-out $(BUILD)/trainer.o $(BUILD)/selfplayer.o $(BUILD)/corintho_play.o,$(OBJS)) $(LDFLAGS) -o $(BUILD)/play
MK
make -C pipeline -f "$D/check.mk" BUILD="$D" diagnostics >>"$D/build.log" 2>&1
"$D/mcts" <"$D/cases"
"$PY" "$D/resume.py"
cpu=pipeline/models/gen_93.mlp
"$D/corintho_play" train --model "$cpu" --games 16 --threads 2 --searches 32 --seed 42 \
    --solve-p 46 --solve-table 12 --solve-cap 1 --solve-threads 1 --logged 1 --out "$D/cap"
case "$stage" in
    cpu) model=$cpu; ref=$cpu; games=96; flight=40; searches=128; match=32 ;;
    gpu)
        cp pipeline/runs/solve-0/gen_5/model.onnx "$D/model/"
        cp pipeline/runs/solve-0/gen_0/model.onnx "$D/ref/"
        model=trt16:$D/model/model.onnx; ref=trt16:$D/ref/model.onnx
        games=4128; flight=2000; searches=1600; match=1600 ;;
    history)
        "$PY" "$D/split.py"
        "$PY" "$D/history.py"
        "$PY" "$D/logs.py"
        "$D/verify" <"$D/exact"
        "$PY" "$D/duplicates.py"
        exit ;;
    *) exit 2 ;;
esac
"$D/play" train --model "$model" --games "$games" --in-flight "$flight" --groups 2 --threads 14 \
    --searches "$searches" --seed 12202026 --out "$D/fresh" >"$D/trace"
PYTHONPATH=pipeline/arch "$PY" -c 'import features, dataset, sys
features.LIB = sys.argv.pop(1)
dataset.main()' "$D/libcorintho_features.so" "$D/fresh.npz" "$D/fresh"
"$PY" "$D/replay.py"
node "$D/web.mjs"
args=(test --new "$model" --best "$ref" --games "$match" --searches "$searches" --seed 7005 --threads 14 --logged 2)
"$D/match" "${args[@]}" --out "$D/before" >"$D/before.log"
SERVICE=1 "$D/match" "${args[@]}" --out "$D/after" >"$D/after.log"
awk '/pending/{n++;a+=$3;b+=$4}END{print "switches, pending rows, different states",n,a,b}' "$D/before.log"
"$PY" pipeline/arch/paired.py "$D/before" "$D/after"
if [[ $stage == cpu ]]; then exit; fi
"$PY" - "$D/states" <<'PY'
import sys,numpy as np
x=np.load('pipeline/runs/solve-0/gen_5/data.npz')['states']
(x[np.random.default_rng(42).choice(len(x),32768,replace=False)].astype('f')/4).tofile(sys.argv[1])
PY
"$D/infer" "$model" <"$D/states" >"$D/trt"
"$D/infer" "$D/model/model.onnx" <"$D/states" >"$D/cuda"
"$PY" "$D/parity.py"
cp -r "$D/model/trt_cache" "$D/mixed/"
cp pipeline/runs/solve-0/gen_4/model.onnx "$D/mixed/"
"$D/infer" "trt16:$D/mixed/model.onnx" <"$D/states" >"$D/stale"
sha256sum "$D/trt" "$D/stale"
for i in {0..5}; do
    mkdir "$D/archive$i"
    cp -r pipeline/runs/solve-0/gen_"$i"/{model.onnx,trt_cache} "$D/archive$i/"
    "$D/infer" "trt16:$D/archive$i/model.onnx" <"$D/states" >"$D/archive$i/out"
done
"$PY" "$D/archive.py"
"$PY" "$D/toy.py"
for i in true shuf; do
    "$PY" pipeline/arch/sup.py --data "$D/$i.npz" --model res --width 64 --depth 2 --block post \
        --mask --no-sym --lr .003 --epochs 12 --batch 128 --seed 42 --tag "$i" --models "$D" --out "$D/fit.jsonl"
done
