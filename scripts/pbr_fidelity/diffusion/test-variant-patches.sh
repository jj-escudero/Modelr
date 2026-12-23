#!/bin/bash
# Exercise the *same* preparation path as the real compiler. No models or MLX.
set -eu
d="$(cd "$(dirname "$0")" && pwd)"
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
for mode in base directional spatial spatial-partial interior interior-partial narrow narrow-partial; do
    for normals in no yes; do
        variant="$mode"
        if [[ "$normals" = yes ]]; then
            if [[ "$mode" = base ]]; then variant=source-normals; else variant="$mode-source-normals"; fi
        fi
        out="$t/$variant"; bash "$d/build.sh" "$out" "$variant" --check-patches
        if [[ "$mode" != base ]]; then
            grep -q 'Do not combine directional and registered reference plans' "$out/src/PBRAttention.swift"
            grep -q 'cond.dim(1) == l + 5\*extra' "$out/src/PBRAttention.swift"
        else
            ! grep -q 'Do not combine directional and registered reference plans' "$out/src/PBRAttention.swift" || exit 1
        fi
        if [[ "$normals" = yes ]]; then grep -q 'R.worldVN = take(preUV.worldVN' "$out/src/Pipeline.swift"; fi
        echo "PASS: $variant"
    done
done
