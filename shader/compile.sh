#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SPV_PATH="$SCRIPT_DIR/color_convert.spv"

if ! command -v glslc &>/dev/null; then
    echo "Error: glslc not found. Install the Vulkan SDK or glslc package." >&2
    exit 1
fi

echo "Compiling color_convert.comp → color_convert.spv"
glslc -x glsl --target-env=vulkan1.1 -O \
    "$SCRIPT_DIR/color_convert.comp" \
    -o "$SPV_PATH"

FILE_SIZE=$(stat -c%s "$SPV_PATH" 2>/dev/null || stat -f%z "$SPV_PATH" 2>/dev/null)
echo "Written $FILE_SIZE bytes to $SPV_PATH"

# The passes of the hybrid H.264 and H.265 decoders.
for passes in "h264 residual intra output filter inter" "h265 residual intra deblock output inter"; do
    read -r codec names <<< "$passes"
    pass=0
    for name in $names; do
        echo "Compiling ${codec}_hybrid.comp → ${codec}_$name.spv"
        glslc -x glsl --target-env=vulkan1.1 -O -DPASS=$pass \
            "$PROJECT_ROOT/shader/${codec}_hybrid.comp" -o "$PROJECT_ROOT/shader/${codec}_$name.spv"
        pass=$((pass + 1))
    done
done

# The ProRes and DNx compute decoders, sampling example and plane-view test.
for path in shader/prores shader/prores_idct shader/dnx shader/dnx_idct examples/shader/sample_frame tests/shader/sample_planes; do
    name="$(basename "$path")"
    EXAMPLE_SRC="$PROJECT_ROOT/$path.comp"
    EXAMPLE_SPV="$PROJECT_ROOT/$path.spv"
    echo "Compiling $name.comp → $name.spv"
    glslc -x glsl --target-env=vulkan1.1 -O "$EXAMPLE_SRC" -o "$EXAMPLE_SPV"
    FILE_SIZE=$(stat -c%s "$EXAMPLE_SPV" 2>/dev/null || stat -f%z "$EXAMPLE_SPV" 2>/dev/null)
    echo "Written $FILE_SIZE bytes to $EXAMPLE_SPV"
done
# The 12-block macroblocks of DNx 4:4:4.
glslc -x glsl --target-env=vulkan1.1 -O -DBLOCKS=12 \
    "$PROJECT_ROOT/shader/dnx_idct.comp" -o "$PROJECT_ROOT/shader/dnx_idct444.spv"
