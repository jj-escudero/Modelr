#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../.."
out="${1:?existing shape_review build dir}"; mod="$out/products"; test -f "$mod/HunyuanPaintMLX.o"
test ! -e "$out/native-review-cameras"
p=.derived/Build/Products/Debug; export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac;objs+=("$f");done
xcrun swiftc -O -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$mod" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap scripts/pbr_fidelity/shape_review/cameras/main.swift "$mod/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/native-review-cameras"
