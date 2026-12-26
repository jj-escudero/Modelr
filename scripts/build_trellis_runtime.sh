#!/bin/bash
# Build the pinned texture-only runtime. No weights, Python or external
# experiment directory is needed at runtime. Optional local checkouts can
# supply the exact pinned commits without a network fetch.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
REV=6b9d57fb556641497e5b1e09a4b6b021e9c551c5
GGML=f8697b33795db2ee6a2569b40853ca6aaa69f9b9
SRC="$ROOT/runtime/trellis-src"
BUILD="$ROOT/runtime/trellis-build"
DEST="$ROOT/runtime/trellis"
PATCHES="$ROOT/vendor/trellis2"
[[ $(uname -m) == arm64 ]] || { echo "Apple Silicon required"; exit 1; }
if [[ ! -d "$SRC/.git" ]]; then
    git clone --no-checkout "${TRELLIS_SOURCE:-https://github.com/pwilkin/trellis.cpp.git}" "$SRC"
    git -C "$SRC" checkout --detach "$REV"
    if [[ -n "${TRELLIS_GGML_SOURCE:-}" ]]; then
        git clone --no-checkout "$TRELLIS_GGML_SOURCE" "$SRC/thirdparty/ggml"
        git -C "$SRC/thirdparty/ggml" checkout --detach "$GGML"
    else
        git -C "$SRC" submodule update --init --recursive
    fi
fi
[[ $(git -C "$SRC" rev-parse HEAD) == "$REV" ]]
[[ $(git -C "$SRC/thirdparty/ggml" rev-parse HEAD) == "$GGML" ]]
# Idempotent: the source belongs to this build, not the user checkout.
git -C "$SRC" restore CMakeLists.txt src/trellis_cli.cpp src/trellis_args.cpp include/flow_runner.h src/flow_runner.cpp
rm -f "$SRC/include/smd_sampler.h" "$SRC/src/test_smd_sampler.cpp" "$SRC/src/test_smd_metal.cpp"
git -C "$SRC" apply "$PATCHES/texture-only-multiview.patch"
cp "$PATCHES/visibility_weights.h" "$SRC/src/"
cp "$PATCHES/"{bake_driver,preset_audit,test_visibility,test_multiview}.cpp "$SRC/src/"
# The same core library and precise test/audit implementation as STEP 2.
cat >> "$SRC/CMakeLists.txt" <<'CMAKE'

add_executable(modelr-preset-baker src/bake_driver.cpp src/preset_audit.cpp)
target_link_libraries(modelr-preset-baker PRIVATE trellis_core)
add_executable(modelr-test-visibility src/test_visibility.cpp)
target_link_libraries(modelr-test-visibility PRIVATE trellis_core)
target_compile_options(modelr-test-visibility PRIVATE -UNDEBUG)
add_executable(modelr-test-multiview src/test_multiview.cpp src/trellis_args.cpp)
target_link_libraries(modelr-test-multiview PRIVATE trellis_core)
CMAKE
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DTRELLIS_WEBP=OFF
cmake --build "$BUILD" --config Release --target trellis-cli modelr-preset-baker modelr-test-visibility modelr-test-multiview -j "${TRELLIS_BUILD_JOBS:-4}"
"$BUILD/modelr-test-visibility"
"$BUILD/modelr-test-multiview"
# Stage relocatable, ad-hoc-signed binaries. SONAMEs use .0.dylib.
STAGE="$ROOT/runtime/trellis-stage"
mkdir -p "$STAGE"
cp "$BUILD/trellis-cli" "$STAGE/texture-field"
cp "$BUILD/modelr-preset-baker" "$STAGE/preset-baker"
# Freeze the original quality worker and common libraries before the SMD build.
# The additional patch affects only the second executable, not the first.
git -C "$SRC" apply "$PATCHES/smd-texture.patch"
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DTRELLIS_WEBP=OFF
cmake --build "$BUILD" --config Release --target trellis-cli smd-test-sampler -j "${TRELLIS_BUILD_JOBS:-4}"
"$BUILD/smd-test-sampler"
cp "$BUILD/trellis-cli" "$STAGE/texture-field-smd"
for name in ggml ggml-base ggml-cpu ggml-metal ggml-blas; do
    cp -L "$BUILD/lib$name.0.dylib" "$STAGE/lib$name.0.dylib"
done
for binary in "$STAGE/"*; do
    while IFS= read -r rpath; do
        install_name_tool -delete_rpath "$rpath" "$binary"
    done < <(otool -l "$binary" | awk '/cmd LC_RPATH/{getline;getline;print $2}')
    install_name_tool -add_rpath @loader_path "$binary"
    codesign --force --sign - "$binary"
done
mkdir -p "$DEST"
cp "$STAGE/"* "$DEST/"
mkdir -p "$DEST/licenses"
cp "$PATCHES"/LICENSE-* "$DEST/licenses/"
"$DEST/texture-field" --help >/dev/null 2>&1
"$DEST/texture-field-smd" --help >/dev/null 2>&1
