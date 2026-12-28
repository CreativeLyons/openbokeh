#!/bin/sh
# Runs the engine's tests in the Rocky 8 container that build.sh sets up. Without a graphics card, so only the CPU side.
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
exec docker --context colima-rocky8 run --rm --platform linux/amd64 -v "$here:/openBokeh" -v openbokeh-target:/target \
  -v openbokeh-crates:/opt/cargo/registry -e CARGO_TARGET_DIR=/target/tests -e HOME=/home/builder openbokeh-rocky8 \
  sh -c 'mkdir -p "$HOME"; exec cargo test --release --locked --no-fail-fast "$@"' test "${@:---workspace}"
