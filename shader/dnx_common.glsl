// Both DNx pipelines use the same descriptors and push constants.
layout(binding = 1, std430) readonly buffer Metadata { uint meta[]; };
layout(binding = 3, std430) COEFFICIENT_ACCESS buffer Coefficients { uint scratch[]; };
layout(push_constant) uniform Params {
    uint mbWidth;
    uint mbHeight;
} pc;

// Word offsets in the metadata buffer, as laid out by the host parser.
const uint AC_LONG = 1024, RUN_TABLE = 2048, DC_TABLE = 3072, WEIGHTS = 3200, ROWS = 3328;

// A block owns 64 workspace words: a header holding its DC in the low 16 bits
// and its token count above, then up to 63 tokens. A token packs the scan
// position (6 bits), the sign (1) and twice the level plus one. One quantizer
// scale per macroblock follows all blocks.
bool workspaceFits() {
    uint macroblocks = pc.mbWidth * pc.mbHeight;
    return macroblocks <= uint(scratch.length()) / 513u &&
        ROWS + 2u * pc.mbHeight <= uint(meta.length());
}
