#!/bin/bash
# Build diagnostics only, never install or modify the Modelr app.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
out="${1:?Indique una carpeta absoluta de salida}"; [[ "$out" == /* ]]; mkdir -p "$out"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
p=.derived/Build/Products/Debug
for name in camaras atlas; do
 xcrun swiftc -O -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap "scripts/pbr_fidelity/control_nuevo/observacion/$name/main.swift" "$p"/*.o -lc++ -framework Metal -framework Accelerate -o "$out/$name"
done
ln -sf "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
