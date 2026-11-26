#!/usr/bin/env bash
# Compiles fj_shim.cc (+feasibilityjump.hh) → libfj.dylib (macOS) / libfj.so (Linux).
# FeasibilityJump.jl runs this script automatically when the library is missing.
set -euo pipefail
cd "$(dirname "$0")"

ext=so
[ "$(uname -s)" = Darwin ] && ext=dylib

"${CXX:-c++}" -O3 -std=c++17 -shared -fPIC fj_shim.cc -o "libfj.$ext"
echo "built $(pwd)/libfj.$ext"
