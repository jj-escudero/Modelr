#!/bin/bash
# Isolated experiment: rebuild only the Paint module, never overwrite the Xcode app or its objects.
set -eu
cd "$(dirname "$0")/../../.."
out="${1:?absolute build folder}"; mkdir -p "$out/src" "$out/products"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
p=.derived/Build/Products/Debug
cp Packages/HunyuanPaintMLX/Sources/HunyuanPaintMLX/*.swift "$out/src/"
# Compose receiver normals independently of UNet conditioning. The standalone
# source-normals variant must not inadvertently enable directional attention.
variant=${2:-directional}; source_normals=false
case "$variant" in
    source-normals) variant=base; source_normals=true ;;
    *-source-normals) variant=${variant%-source-normals}; source_normals=true ;;
esac
partial_interior=false
case "$variant" in interior-partial|narrow-partial) variant=${variant%-partial}; partial_interior=true ;; esac
case "$variant" in base|directional|spatial|spatial-partial|interior|narrow) ;; *) echo "Unsupported variant: $variant" >&2; exit 2 ;; esac
if [[ "$variant" != base ]]; then patch -s -F0 "$out/src/PBRAttention.swift" scripts/pbr_fidelity/diffusion/directional.patch; fi
if [[ "$variant" = spatial || "$variant" = spatial-partial || "$variant" = interior || "$variant" = narrow ]]; then patch -s -F0 "$out/src/Pipeline.swift" scripts/pbr_fidelity/diffusion/spatial.patch; fi
if [[ "$variant" = spatial-partial ]]; then patch -s -F0 "$out/src/Pipeline.swift" scripts/pbr_fidelity/diffusion/partial.patch; fi
if [[ "$variant" = interior || "$variant" = narrow ]]; then patch -s -F0 "$out/src/Pipeline.swift" scripts/pbr_fidelity/diffusion/interior.patch; fi
if [[ "$variant" = narrow ]]; then patch -s -F0 "$out/src/Pipeline.swift" scripts/pbr_fidelity/diffusion/narrow.patch; fi
if $partial_interior; then patch -s -F0 "$out/src/Pipeline.swift" scripts/pbr_fidelity/diffusion/interior-partial.patch; fi
if $source_normals; then patch -s -F0 "$out/src/Pipeline.swift" scripts/pbr_fidelity/diffusion/source-normals.patch; fi
if [[ "${3:-}" == --check-patches ]]; then exit 0; fi
flags=(-target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap)
xcrun swiftc "${flags[@]}" -Onone -whole-module-optimization -enable-testing -module-name HunyuanPaintMLX -parse-as-library -emit-module -emit-module-path "$out/products/HunyuanPaintMLX.swiftmodule" -emit-object "$out"/src/*.swift -o "$out/products/HunyuanPaintMLX.o"
{ echo 'import Foundation'; echo 'import simd'; sed -n '/^enum PaintMeshWriter {/,$p' Sources/PaintEngine.swift; } > "$out/PaintMeshWriter.swift"
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac;objs+=("$f");done
xcrun swiftc -I "$out/products" "${flags[@]}" scripts/pbr_fidelity/main.swift "$out/PaintMeshWriter.swift" "$out/products/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/replay"
# Optional off-history runner: use identical unpainted source and face limit to the base bank.
if [[ "${3:-}" == control ]]; then
    xcrun swiftc -I "$out/products" "${flags[@]}" scripts/pbr_fidelity/control_nuevo/main.swift \
      Sources/Core/MeshDecimator.swift Sources/Core/MeshExporter.swift "$out/PaintMeshWriter.swift" \
      "$out/products/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/control"
fi
ln -sf "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
