// Both ProRes pipelines use the same descriptors and push constant layout.
layout(binding = 1, std430) readonly buffer Metadata { uint meta[]; };
layout(binding = 3, r32ui) uniform writeonly uimage2D planeImage;
layout(binding = 4, std430) COEFFICIENT_ACCESS buffer Coefficients { uint scratch[]; };
layout(push_constant) uniform Params {
    uint plane;
    uint chroma;
    uint depth;
    uint alphaType;
    uint slices;
    uint planeBase[3];
} pc;

// The parser reserves dense DCs, bounded AC values, and two 11-bit scan
// positions per index word. Every run/level/sign consumes at least three bits.
bool workspace(uint desc, uint plane, uint blocks, out uint start, out uint capacity) {
    uint planeBase = pc.planeBase[plane];
    uint offset = meta[desc + 12 + plane];
    uint available = uint(scratch.length());
    capacity = min(63 * blocks, meta[desc + 5 + 2*plane] / 3);
    uint required = 1 + blocks + capacity + (capacity + 1)/2;
    if (planeBase > available || offset > available - planeBase ||
        required > available - planeBase - offset) return false;
    start = planeBase + offset;
    return true;
}
