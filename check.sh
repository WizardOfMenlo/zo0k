#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:-full}"
case "$mode" in
  full | quick | wasm) ;;
  *) echo "usage: ./check.sh [quick|full|wasm]" >&2; exit 2 ;;
esac

step() { printf '\n== %s\n' "$*"; }

skipped=""
skip() { skipped="${skipped:+$skipped, }$1"; }
pass() { printf '\ncheck %s: PASS%s\n' "$mode" "${skipped:+ (skipped: $skipped)}"; }

bg_pids=""
cleanup() {
  for pid in $bg_pids; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

finish_job() {
  local pid="$1" log="$2" status=0
  wait "$pid" || status=$?
  cat "$log"
  if [ "$status" -ne 0 ]; then
    exit "$status"
  fi
}

wasm_cargo() { env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS -u CARGO_BUILD_RUSTFLAGS cargo "$@"; }

inline_intrinsics() {
  local binary="$1" allowed="$2" found
  if ! command -v nm >/dev/null 2>&1; then
    skip "nm $binary"
    return 0
  fi
  step "nm: intrinsics of $binary are inline"
  found="$(nm -C "$binary" | grep 'core::core_arch' | grep -v 'xsave::_xgetbv' | grep -v -- "$allowed" || true)"
  if [ -n "$found" ]; then
    echo "$binary calls intrinsics out of line: a kernel uses them without their target feature" >&2
    echo "$found" >&2
    exit 1
  fi
}

wasm_targets_installed() {
  local sysroot target
  sysroot="$(rustc --print sysroot)"
  for target in wasm32-wasip1 wasm32-wasip1-threads wasm32-unknown-unknown; do
    [ -d "$sysroot/lib/rustlib/$target/lib" ] || return 1
  done
}

wasm_node_installed() {
  local version major minor
  version="$("${ZO0K_NODE:-node}" --version 2>/dev/null || true)"
  version="${version#v}"
  major="${version%%.*}"
  minor="${version#*.}"
  minor="${minor%%.*}"
  case "$major.$minor" in
    *[!0-9.]* | .* | *.) return 1 ;;
  esac
  [ "$major" -gt 24 ] || { [ "$major" -eq 24 ] && [ "$minor" -ge 4 ]; }
}

wasm_aux() {
  local build_overflow="$1"
  step "wasm: check for wasm32-wasip1 without simd128"
  RUSTFLAGS="-C target-feature=-simd128" CARGO_TARGET_DIR=target/wasm-scalar \
    env -u CARGO_ENCODED_RUSTFLAGS -u CARGO_BUILD_RUSTFLAGS cargo check --locked --all-targets --target wasm32-wasip1
  if [ "$build_overflow" = 1 ]; then
    step "wasm: release build of the sim with overflow checks"
    CARGO_TARGET_DIR=target/wasm-overflow wasm_cargo build --release --locked --bin sim --target wasm32-wasip1 \
      --config profile.release.overflow-checks=true
  fi
}

wasm_compile_main() {
  step "wasm: clippy for wasm32-wasip1"
  wasm_cargo clippy --locked --all-targets --target wasm32-wasip1 -- -D warnings
  step "wasm: check for wasm32-wasip1-threads and wasm32-unknown-unknown"
  wasm_cargo check --locked --all-targets --target wasm32-wasip1-threads
  wasm_cargo check --locked --lib --target wasm32-unknown-unknown
}

wasm_build_main() {
  step "wasm: release builds for wasm32-wasip1 and wasm32-wasip1-threads"
  wasm_cargo build --release --locked --bin zo0k --bin sim --target wasm32-wasip1
  wasm_cargo build --release --locked --bin zo0k --bin sim --target wasm32-wasip1-threads
}

wasm_msrv() {
  local msrv sysroot
  msrv="$(sed -n 's/^rust-version = "\(.*\)"$/\1/p' Cargo.toml)"
  sysroot="$(RUSTUP_AUTO_INSTALL=0 rustc "+$msrv" --print sysroot 2>/dev/null || true)"
  if [ -n "$msrv" ] && [ -d "$sysroot/lib/rustlib/wasm32-wasip1/lib" ]; then
    step "wasm: msrv rust $msrv for wasm32-wasip1"
    wasm_cargo "+$msrv" check --locked --all-targets --target wasm32-wasip1
  else
    skip "wasm msrv"
  fi
}

step "build"
cargo build --release --locked --bins
step "lint"
target/release/lint

if [ "$mode" = wasm ]; then
  if ! wasm_targets_installed; then
    echo "the Rust targets wasm32-wasip1, wasm32-wasip1-threads and wasm32-unknown-unknown are not installed" >&2
    exit 1
  fi
  if ! wasm_node_installed; then
    echo "node 24.4 or newer is not on PATH, and ZO0K_NODE does not name one" >&2
    exit 1
  fi
  wasm_aux 1 >target/check-wasm-aux.log 2>&1 &
  wasm_aux_pid=$!
  bg_pids="$bg_pids $wasm_aux_pid"
  wasm_compile_main
  wasm_build_main
  finish_job "$wasm_aux_pid" target/check-wasm-aux.log
  step "sim: wasm in node"
  target/release/sim --wasm
  wasm_msrv
  pass
  exit 0
fi

step "fmt"
cargo fmt --check
step "clippy"
cargo clippy --locked --all-targets -- -D warnings
step "sim: carry-less arithmetic"
if [ "$mode" = quick ]; then
  target/release/sim --fresh 100
  printf '\ncheck quick: PASS\n'
  exit 0
fi
target/release/sim

no_intrinsic='^$'
portable_intrinsic='pclmulqdq::_mm_clmulepi64_si128'
machine="$(uname -m)"
case "$machine" in
  arm64 | aarch64) portable_flags="-C target-feature=-aes,-sha3" ;;
  x86_64) portable_flags="-C target-cpu=x86-64" ;;
  *) echo "unsupported architecture $machine" >&2; exit 1 ;;
esac

(
  step "sim: portable arithmetic"
  RUSTFLAGS="$portable_flags" CARGO_TARGET_DIR=target/portable cargo build --release --locked --bin zo0k --bin sim
  target/portable/release/sim --no-cli --fresh 100
  if [ "$machine" = x86_64 ]; then
    inline_intrinsics target/portable/release/zo0k "$portable_intrinsic"
    inline_intrinsics target/portable/release/sim "$portable_intrinsic"
  fi
) >target/check-portable.log 2>&1 &
portable_pid=$!
bg_pids="$bg_pids $portable_pid"

run_wasm_targets=0
run_wasm_node=0
if wasm_targets_installed; then
  run_wasm_targets=1
  if wasm_node_installed; then run_wasm_node=1; fi
  wasm_aux "$run_wasm_node" >target/check-wasm-aux.log 2>&1 &
  wasm_aux_pid=$!
  bg_pids="$bg_pids $wasm_aux_pid"
fi

if [ "$machine" = x86_64 ]; then
  inline_intrinsics target/release/zo0k "$no_intrinsic"
  inline_intrinsics target/release/sim "$no_intrinsic"
  for isa in x86_64-sse-pclmul x86_64-avx2-pclmul x86_64-avx2-vpclmul; do
    step "sim: tier $isa"
    target/release/sim --isa "$isa" --fresh 100 | tee target/check-tier.log
    if grep -q '^sim SKIP' target/check-tier.log; then skip "sim tier $isa"; fi
  done
fi

msrv="$(sed -n 's/^rust-version = "\(.*\)"$/\1/p' Cargo.toml)"
case "$msrv" in
  [0-9]*.[0-9]*) ;;
  *) echo "Cargo.toml does not state a rust-version" >&2; exit 1 ;;
esac
step "msrv: rust $msrv"
cargo "+$msrv" check --locked --all-targets

if [ "$machine" != x86_64 ]; then
  cross_target=x86_64-unknown-linux-gnu
  step "cross: clippy for $cross_target"
  cargo clippy --locked --all-targets --target "$cross_target" -- -D warnings
fi

if [ "$(uname -s)" = Darwin ] && [ "$machine" = arm64 ]; then
  rosetta_target=x86_64-apple-darwin
  step "sim: $rosetta_target under Rosetta 2"
  if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo "SKIP: Rosetta 2 is not installed"
    skip "sim under Rosetta 2"
  elif [ ! -d "$(rustc --print sysroot)/lib/rustlib/$rosetta_target/lib" ]; then
    echo "SKIP: the Rust target $rosetta_target is not installed"
    skip "sim under Rosetta 2"
  else
    cargo build --release --locked --bin zo0k --bin sim --target "$rosetta_target"
    "target/$rosetta_target/release/sim" --no-cli --fresh 100
    inline_intrinsics "target/$rosetta_target/release/zo0k" "$no_intrinsic"
    inline_intrinsics "target/$rosetta_target/release/sim" "$no_intrinsic"
  fi
fi

if [ "$run_wasm_targets" = 1 ]; then
  wasm_compile_main
  if [ "$run_wasm_node" = 1 ]; then
    wasm_build_main
    finish_job "$wasm_aux_pid" target/check-wasm-aux.log
    step "sim: wasm in node"
    target/release/sim --wasm
  else
    finish_job "$wasm_aux_pid" target/check-wasm-aux.log
    skip "wasm run"
  fi
  wasm_msrv
else
  skip "wasm compile"
  skip "wasm run"
  skip "wasm msrv"
fi

finish_job "$portable_pid" target/check-portable.log
pass
