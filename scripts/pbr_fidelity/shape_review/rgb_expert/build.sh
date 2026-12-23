#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../.."; out="${1:?new absolute directory}"; mod="${2:?same-source Paint module}/products"
[[ "$out" == /* && ! -e "$out" && -f "$mod/HunyuanPaintMLX.o" ]]; mkdir "$out"
p=.derived/Build/Products/Debug; export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac;objs+=("$f");done
xcrun swiftc -O -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$mod" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap scripts/pbr_fidelity/shape_review/rgb_expert/main.swift "$mod/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/rgb-expert"
ln -s "$PWD/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
