#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../../../.."
p=.derived/Build/Products/Debug; out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun swiftc -I "$p" -target arm64-apple-macos14 -module-cache-path "$out/cache" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include "$here/main.swift" "$here/../PhysicalEditDomain.swift" "$p/MLX.o" "$p/Cmlx.o" "$p/ComplexModule.o" "$p/RealModule.o" "$p/_NumericsShims.o" -lc++ -framework Metal -framework Accelerate -o "$out/check"
ln -s "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
"$out/check"
