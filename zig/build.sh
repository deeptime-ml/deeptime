#!/usr/bin/env bash
# builds the library for the x86-64 levels into lib/ next to this script; needs zig 0.17.1
set -e
cd "$(dirname "$0")"
mkdir -p lib
pids=()
for cpu in x86_64 x86_64_v3 x86_64_v4 x86_64_v4-prefer_256_bit; do
  name=$cpu; [ $cpu = x86_64_v4-prefer_256_bit ] && name=x86_64_v4zmm
  zig build-lib -dynamic -lc -O "${OPTIMIZE:-ReleaseFast}" -mcpu=$cpu src/root.zig -femit-bin=lib/libkm_$name.so &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
ls lib/*.so
