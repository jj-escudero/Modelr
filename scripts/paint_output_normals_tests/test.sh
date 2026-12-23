#!/bin/bash
# CPU-only, no Paint or install. Read existing dependency objects, compile current
# production sources into a private directory. No writes in .derived.
set -eu
cd "$(dirname "$0")/../.."
out=$(mktemp -d "${TMPDIR:-/tmp}/modelr-output-normals.XXXXXX")
echo "Isolated build: $out"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
bash scripts/pbr_fidelity/diffusion/build.sh "$out" base
p=.derived/Build/Products/Debug
flags=(-target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$out/products" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap)
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac; objs+=("$f"); done
# Compile the actual app reader/writer, without dragging the shape engine into this fixture.
sed -n '/^protocol CancellableRun:/,/^}/p; /^enum GenerationOutcome {/,/^}/p' Sources/ShapeEngine.swift > "$out/EngineTypes.swift"
xcrun swiftc "${flags[@]}" scripts/paint_output_normals_tests/main.swift Sources/PaintEngine.swift "$out/EngineTypes.swift" "$out/products/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/check"
"$out/check" "$out"
