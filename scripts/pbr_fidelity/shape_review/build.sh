#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
out="${1:?new absolute build directory}"; [[ "$out" == /* && ! -e "$out" ]]
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
bash scripts/pbr_fidelity/diffusion/build.sh "$out" base
p=.derived/Build/Products/Debug
sed -n '/^protocol CancellableRun:/,/^}/p; /^enum GenerationOutcome {/,/^}/p' Sources/ShapeEngine.swift > "$out/EngineTypes.swift"
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac; objs+=("$f"); done
xcrun swiftc -O -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$out/products" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap "$PWD/scripts/pbr_fidelity/shape_review/main.swift" Sources/Core/MeshDecimator.swift Sources/Core/MeshExporter.swift Sources/PaintEngine.swift "$out/EngineTypes.swift" "$out/products/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/shape-review"
