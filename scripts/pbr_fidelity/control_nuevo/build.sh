#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
out="${1:?absolute build folder}"; mkdir -p "$out"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
p=.derived/Build/Products/Debug
{ echo 'import Foundation'; echo 'import simd'; sed -n '/^enum PaintMeshWriter {/,$p' Sources/PaintEngine.swift; } > "$out/PaintMeshWriter.swift"
xcrun swiftc -O -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap scripts/pbr_fidelity/control_nuevo/main.swift Sources/Core/MeshDecimator.swift Sources/Core/MeshExporter.swift "$out/PaintMeshWriter.swift" "$p"/*.o -lc++ -framework Metal -framework Accelerate -o "$out/control"
ln -sf "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
xcrun swiftc -O -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap scripts/pbr_fidelity/control_nuevo/cameras/main.swift "$p"/*.o -lc++ -framework Metal -framework Accelerate -o "$out/cameras"
