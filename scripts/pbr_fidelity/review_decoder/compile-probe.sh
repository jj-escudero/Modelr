#!/bin/bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"; cd "$D/../../.."
out="${1:?pass an absolute, new output directory}"; [[ "$out" == /* && ! -e "$out" ]]; p=.derived/Build/Products/Debug
# Always compile against a fresh checkout module, or reuse an explicitly supplied
# isolated build from the same revision (never an old installed app module).
if [[ -n "${2:-}" ]]; then mkdir -p "$out"; module="$2/products"
else bash scripts/pbr_fidelity/diffusion/build.sh "$out" base; module="$out/products"; fi
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
flags=(-I "$module" -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap)
objs=(); for f in "$p"/*.o; do case "$f" in */HunyuanPaintMLX.o) continue;; esac;objs+=("$f");done
xcrun swiftc "${flags[@]}" "$D/main.swift" "$D/SinglePhotoExperts.swift" "$D/PhysicalLatentFeedback.swift" "$D/PhysicalEditDomain.swift" "$module/HunyuanPaintMLX.o" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$out/review-decoder"
[[ -e "$out/mlx-swift_Cmlx.bundle" ]] || ln -s "$(pwd)/$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
