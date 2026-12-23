#!/bin/bash
set -eu
cd "$(dirname "$0")/../../../.."
out="${1:?new executable path}"
test ! -e "$out"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
p=.derived/Build/Products/Debug
xcrun swiftc -O -target arm64-apple-macos14 -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap scripts/pbr_fidelity/control_nuevo/entrada_paint/main.swift Sources/Core/MeshDecimator.swift "$p"/*.o -lc++ -framework Metal -framework Accelerate -o "$out"
