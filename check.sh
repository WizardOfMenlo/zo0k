#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:-full}"
case "$mode" in
  full | quick) ;;
  *) echo "usage: ./check.sh [quick|full]" >&2; exit 2 ;;
esac

step() { printf '\n== %s\n' "$*"; }

step "build"
cargo build --release --locked --bins
step "lint"
target/release/lint
step "fmt"
cargo fmt --check
step "clippy"
cargo clippy --locked --all-targets -- -D warnings
step "sim: carry-less arithmetic"
target/release/sim

if [ "$mode" = quick ]; then
  printf '\ncheck quick: PASS\n'
  exit 0
fi

machine="$(uname -m)"
case "$machine" in
  arm64 | aarch64) portable_flags="-C target-feature=-aes,-sha3" ;;
  x86_64) portable_flags="-C target-cpu=x86-64" ;;
  *) echo "unsupported architecture $machine" >&2; exit 1 ;;
esac
if [ "$machine" = x86_64 ]; then
  for isa in x86_64-sse-pclmul x86_64-avx2-pclmul x86_64-avx2-vpclmul; do
    step "sim: tier $isa"
    target/release/sim --isa "$isa" --fresh 200
  done
fi

step "sim: portable arithmetic"
RUSTFLAGS="$portable_flags" CARGO_TARGET_DIR=target/portable cargo build --release --locked --bins
target/portable/release/sim --fresh 200

msrv="$(sed -n 's/^rust-version = "\(.*\)"$/\1/p' Cargo.toml)"
case "$msrv" in
  [0-9]*.[0-9]*) ;;
  *) echo "Cargo.toml does not state a rust-version" >&2; exit 1 ;;
esac
step "msrv: rust $msrv"
cargo "+$msrv" check --locked --all-targets

if [ "$machine" != x86_64 ]; then
  cross_target=x86_64-unknown-linux-gnu
  step "cross: check and clippy for $cross_target"
  cargo check --locked --all-targets --target "$cross_target"
  cargo clippy --locked --all-targets --target "$cross_target" -- -D warnings
fi

if [ "$(uname -s)" = Darwin ] && [ "$machine" = arm64 ]; then
  rosetta_target=x86_64-apple-darwin
  step "sim: $rosetta_target under Rosetta 2"
  if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo "SKIP: Rosetta 2 is not installed"
  elif [ ! -d "$(rustc --print sysroot)/lib/rustlib/$rosetta_target/lib" ]; then
    echo "SKIP: the Rust target $rosetta_target is not installed"
  else
    cargo build --release --locked --bins --target "$rosetta_target"
    "target/$rosetta_target/release/sim"
  fi
fi

printf '\ncheck full: PASS\n'
