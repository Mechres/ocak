#!/usr/bin/env bash
# Local GPU check (replaces the former self-hosted GPU CI workflow). Run before pushing changes
# that touch kernels, executors, the engine or MTP:
#   ci/gpu_check.sh          tests, count-test and MTP losslessness on Vulkan and HIP
#   ci/gpu_check.sh --bench  the above plus benchmarks vs ci/bench-baseline*.md
# Models come from OCAK_MODELS_DIR (default ~/models). Do not use the GPU for anything else while
# it runs: contention makes the benchmark comparison meaningless.
set -euo pipefail
cd "$(dirname "$0")/.."
export OCAK_MODELS_DIR="${OCAK_MODELS_DIR:-$HOME/models}"
bench=0
[ "${1:-}" = "--bench" ] && bench=1

step() { echo; echo "=== $*"; }

step "Build (release)"
cargo build --release --workspace

step "Tests (GPU kernels included)"
cargo test --release --workspace

step "Vulkan kernel tests on the 4-bit KV caches (OCAK_KV_QUANT=q4, k8v4)"
OCAK_KV_QUANT=q4 cargo test --release -p ocak-vk
OCAK_KV_QUANT=k8v4 cargo test --release -p ocak-vk

step "Matmul tests with the wider tile, off by default before RDNA3 (OCAK_QMM_TN16=1)"
OCAK_QMM_TN16=1 cargo test --release -p ocak-vk vk_qmm

step "Long-context counting test (Vulkan)"
cargo run --release --bin ocak -- count-test
step "Long-context counting test (HIP)"
cargo run --release --bin ocak -- count-test --backend hip

step "MTP losslessness (Vulkan)"
ci/mtp_lossless.sh vk
step "MTP losslessness (HIP)"
ci/mtp_lossless.sh hip

if [ $bench = 1 ]; then
  out="${TMPDIR:-/tmp}/ocak-bench-$$"
  mkdir -p "$out"
  for be in vk hip; do
    base=ci/bench-baseline.md
    [ $be = hip ] && base=ci/bench-baseline-hip.md
    step "Benchmark ($be) vs $base"
    cargo run --release --bin ocak -- bench --prompt-tokens 512 --decode-tokens 64 --backend $be | tee "$out/bench-$be.md"
    python3 ci/bench_check.py "$base" "$out/bench-$be.md"
  done
fi

echo
echo "gpu_check: all passed"
