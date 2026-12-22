#!/usr/bin/env bash
# Build the libFuzzer harness with ASan + UBSan and fuzz.
#   tests/fuzz/run.sh                 fuzz for 60 s
#   tests/fuzz/run.sh -max_total_time=600 -jobs=8
#   tests/fuzz/run.sh crash-<hash>    reproduce one input
# Corpus: tests/fuzz/corpus (gitignored); crashes land in the current dir.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src=$root/corintho_ai/cpp/src
out=$root/build/fuzz
mkdir -p "$out" "$here/corpus"

CXX=${CXX:-clang++-20}
SAN=${SAN:-fuzzer,address,undefined}
"$CXX" -std=c++17 -g -O1 -fno-omit-frame-pointer -fopenmp \
  -fsanitize="$SAN" -fno-sanitize-recover=undefined \
  -I"$root/corintho_ai/cpp/include" -I"$root/gsl/include" \
  "$here/fuzz_game.cpp" "$src"/{util,move,game,game_reference,solver,node,trainmc}.cpp \
  -o "$out/fuzz_game"

if [[ $# -gt 0 && -f $1 ]]; then
  exec "$out/fuzz_game" "$@"
fi
exec "$out/fuzz_game" -max_len=128 -max_total_time=60 "$@" "$here/corpus"
