#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Usage: pack-runtime.sh WARP_CHECKOUT NEWTON_CHECKOUT FLAT_NPZ OUTPUT_DIR
# Warp must have warp-clang.so built from the source revision in its checkout.
set -euo pipefail
warp=$(realpath "${1:?Warp checkout required}")
newton=$(realpath "${2:?Newton checkout required}")
flat=$(realpath "${3:?Settled flat state required}")
mkdir -p "${4:?Output directory required}"
output=$(realpath "$4")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
warp_sha=ebc394da436cd0bbadedd5c7cabc40d4bac7e901
newton_sha=f128c497c66fe191ecc4a98272bc1a1a493bbdc8
test "$(git -C "$warp" rev-parse HEAD)" = "$warp_sha"
test "$(git -C "$newton" rev-parse HEAD)" = "$newton_sha"
git -C "$warp" archive --prefix=warp/ "$warp_sha" | tar -x -C "$work"
git -C "$newton" archive --prefix=newton/ "$newton_sha" newton | tar -x -C "$work"
mkdir -p "$work/warp/warp/bin"
cp "$warp/warp/bin/warp-clang.so" "$work/warp/warp/bin/"
cp "$flat" "$work/flat.npz"
(
  cd "$work"
  printf 'Newton %s\nWarp %s\n' "$newton_sha" "$warp_sha" > revisions.txt
  sha256sum flat.npz warp/warp/bin/warp-clang.so >> revisions.txt
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='@0' -czf "$output/runtime-input.tar.gz" .
)
sha256sum "$output/runtime-input.tar.gz"
