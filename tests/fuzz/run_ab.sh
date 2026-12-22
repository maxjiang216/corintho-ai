#!/usr/bin/env bash
# Build the alpha-beta fuzz harness (tests/fuzz/fuzz_ab.cpp) and fuzz. Run
# from the repository root (the default network path is relative to it).
#   tests/fuzz/run_ab.sh                 fuzz for 60 s
#   tests/fuzz/run_ab.sh crash-<hash>    reproduce one input
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src=$root/corintho_ai/cpp/src
out=$root/build/fuzz
mkdir -p "$out" "$here/corpus_ab"

CXX=${CXX:-clang++-20}
SAN=${SAN:-fuzzer,address,undefined}
"$CXX" -std=c++17 -g -O1 -fno-omit-frame-pointer -fopenmp -march=native \
  -fsanitize="$SAN" -fno-sanitize-recover=undefined \
  -I"$root/corintho_ai/cpp/include" -I"$root/gsl/include" \
  -I"$root/pipeline/cpp" \
  "$here/fuzz_ab.cpp" "$src"/{util,move,game,game_reference,solver,node,trainmc}.cpp \
  -o "$out/fuzz_ab"

if [[ $# -gt 0 && -f $1 ]]; then
  exec "$out/fuzz_ab" "$@"
fi
exec "$out/fuzz_ab" -max_len=128 -max_total_time=60 "$@" "$here/corpus_ab"
