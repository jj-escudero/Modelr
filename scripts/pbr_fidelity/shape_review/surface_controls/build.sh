#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"; cd "$D/../../../.."
out="${1:?pass an absolute, new output directory}"; [[ "$out" == /* && ! -e "$out" ]]; mkdir -p "$out";p=.derived/Build/Products/Debug; module="${2:-$p}"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
flags=(-I "$module" -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap)
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac;objs+=("$f");done
xcrun swiftc "${flags[@]}" "$D/Crop.swift" "$D/main.swift" "$module/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/surface-controls"
ln -sf "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
