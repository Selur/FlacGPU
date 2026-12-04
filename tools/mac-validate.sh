#!/bin/sh
# Validates the Metal backend on a Mac: build with Metal, run all tests (the GPU exactness test and the
# round trips then cover Metal), check every encode with the reference flac and compare Metal output byte
# for byte with the CPU path.
# Usage: tools/mac-validate.sh [audio.wav ...]
# Reference decoder: $FLACGPU_REF_FLAC, else flac in PATH; without one the round trips are skipped.
set -eu
cd "$(dirname "$0")/.."
# A non-login shell (ssh) lacks rustup's PATH entry.
[ -d "$HOME/.cargo/bin" ] && PATH="$HOME/.cargo/bin:$PATH"
if [ -z "${FLACGPU_REF_FLAC:-}" ]; then
    FLACGPU_REF_FLAC=$(command -v flac || true)
fi
if [ -n "${FLACGPU_REF_FLAC:-}" ]; then
    export FLACGPU_REF_FLAC
    echo "reference: $FLACGPU_REF_FLAC ($("$FLACGPU_REF_FLAC" --version))"
else
    echo "no reference flac found: round trips are skipped"
fi
cargo build --release --features metal
cargo test --workspace --release --features flacgpu/metal -- --nocapture
./target/release/flacgpu --list-devices
work=$(mktemp -d)
for f in "$@"; do
    for level in 5 8 11; do
        ./target/release/flacgpu "$f" -o "$work/cpu.flac" -f -q --lax -$level --backend cpu
        ./target/release/flacgpu "$f" -o "$work/metal.flac" -f -q --lax -$level --backend metal
        if [ -n "${FLACGPU_REF_FLAC:-}" ]; then
            "$FLACGPU_REF_FLAC" -t -s -w "$work/metal.flac" || { echo "flac -t failed: $f level $level"; exit 1; }
        fi
        if cmp -s "$work/cpu.flac" "$work/metal.flac"; then echo "identical: $f level $level"; else echo "DIFFERENT: $f level $level"; exit 1; fi
    done
done
rm -rf "$work"
