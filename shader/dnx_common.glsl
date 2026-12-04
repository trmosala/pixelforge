// Both DNx pipelines use the same descriptors and push constants.
layout(binding = 1, std430) readonly buffer Metadata { uint meta[]; };
layout(binding = 3, std430) COEFFICIENT_ACCESS buffer Coefficients { uint scratch[]; };
layout(push_constant) uniform Params {
    uint mbWidth;
    uint mbHeight;
    // Blocks in a macroblock: 8 for 4:2:2 and 12 for 4:4:4.
    uint blocks;
    // Sample depth, 8 or 10. An index extension is 4 bits at 8 and 6 at 10.
    uint depth;
    // Bits dropped from a dequantized level, 4 or 6.
    uint levelShift;
} pc;

// Word offsets in the metadata buffer, as laid out by the host parser.
const uint AC_LONG = 1024, RUN_TABLE = 2176, DC_TABLE = 3200, WEIGHTS = 3328, ROWS = 3456;

// A block owns 64 workspace words: a header holding its DC in the low 16 bits
// and its token count above, then up to 63 tokens. A token packs the scan
// position (6 bits), the sign (1) and twice the level plus one. One quantizer
// scale per macroblock follows all blocks.
bool workspaceFits() {
    uint macroblocks = pc.mbWidth * pc.mbHeight;
    return macroblocks <= uint(scratch.length()) / (64u * pc.blocks + 1u) &&
        ROWS + 2u * pc.mbHeight <= uint(meta.length());
}

// The colour component of block n: Y Y Cb Cr per half in 4:2:2, and Y Y Cb Cb
// Cr Cr per half in 4:4:4.
uint componentOf(uint n) {
    return pc.blocks == 12u ? (n >> 1) % 3u : ((n & 2u) == 0 ? 0u : 1u + (n & 1u));
}
