#!/bin/bash
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"; cd "$d/../../../.."
[[ $# == 5 || $# == 6 ]] || { echo "BUILD ORACLE_PYTHON WEIGHTS CAPSULE NEW_OUTPUT [VIEW]" >&2; exit 2; }
build=$1; py=$2; weights=$3; cap=$4; out=$5; [[ "$out" == /* && ! -e "$out" && -f "$build/products/HunyuanPaintMLX.o" ]] || exit 2
mkdir "$out"; "$py" "$d/prepare.py" "$weights" "$cap" "$out/reference"
p="$PWD/.derived/Build/Products/Debug"; export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
ln -s "$p/mlx-swift_Cmlx.bundle" "$out/mlx-swift_Cmlx.bundle"
flags=(-I "$build/products" -target arm64-apple-macos14 -module-cache-path "$out/cache" -I "$p" -I vendor/mlx-swift/Source/Cmlx/include -I vendor/swift-numerics/Sources/_NumericsShims/include -Xcc -fmodule-map-file=.derived/Build/Intermediates.noindex/GeneratedModuleMaps/CXatlas.modulemap)
objs=("$build/products/HunyuanPaintMLX.o"); for f in "$p"/*.o; do [[ "$f" == */HunyuanPaintMLX.o ]] || objs+=("$f"); done
compile(){ xcrun swiftc "${flags[@]}" "$1" "${objs[@]}" -lc++ -framework Metal -framework Accelerate -o "$2"; }
compile "$d/main.swift" "$out/check"; "$out/check" "$out/reference" "$cap" | tee "$out/check.log"
if [[ $# == 6 ]]; then
 k=$6; case "$k" in front|back|left|right|top|bottom) ;; *) exit 2 ;; esac
 [[ -f "$cap/$k.png" ]] || exit 2
 "$py" "$d/feature_reference.py" "$weights/dinov2-giant" "$out/reference" "$k" "$out/view.f32"
 compile "$d/features/main.swift" "$out/check-features"
 "$out/check-features" "$weights/dinov2-giant/model.safetensors" "$cap/$k.png" "$out/view.f32" | tee "$out/features.log"
fi
