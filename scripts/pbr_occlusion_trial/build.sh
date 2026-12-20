#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
out="${1:?pass absolute temporary build directory}"; mkdir -p "$out"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
p=.derived/Build/Products/Debug
xcrun swiftc -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap "$here/main.swift" "$p"/*.o -lc++ -framework Metal -framework Accelerate -o "$out/occlusion"
ln -sf "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
