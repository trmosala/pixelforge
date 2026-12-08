// Runs shader/h264_entropy.comp on the CPU, one slice after another, on the buffers that
// `h264_entropy --dump` wrote. For debugging the shader, and to time the same parser on
// one CPU core.
//
//   tail -n +2 shader/h264_entropy.comp > /tmp/h264_entropy.glsl
//   g++ -O2 -std=c++17 -DSHADER='"/tmp/h264_entropy.glsl"' tools/h264_entropy_host.cpp -o h264_entropy_host
//   h264_entropy_host dump.bin
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

typedef uint32_t uint;
static const uint *words, *tab, *slices;
static uint *results, *scratch;
static inline int findMSB(uint v) { return v ? 31 - __builtin_clz(v) : -1; }
static inline uint min(uint a, uint b) { return a < b ? a : b; }
static inline int clamp(int v, int low, int high) { return v < low ? low : v > high ? high : v; }
#define HOST
#define SHARED static
#include SHADER

int main(int argc, char **argv) {
    FILE *f = argc > 1 ? fopen(argv[1], "rb") : nullptr;
    uint lengths[4];
    if (!f || fread(lengths, 4, 4, f) != 4) return fprintf(stderr, "usage: %s dump.bin\n", argv[0]), 2;
    std::vector<uint> data(size_t(lengths[0]) + lengths[1] + lengths[2]);
    if (fread(data.data(), 4, data.size(), f) != data.size()) return fprintf(stderr, "short dump\n"), 2;
    tab = data.data();
    slices = tab + lengths[0];
    words = slices + lengths[1];
    std::vector<uint> out(RESULT_WORDS * slices[0]), rows(lengths[3] + 1);
    results = out.data();
    scratch = rows.data();
    auto start = std::chrono::steady_clock::now();
    for (uint i = 0; i < slices[0]; ++i) run(i);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    // A picture starts at the slice whose first macroblock is 0. The lines are those of
    // `h264_entropy --pictures`: slices, macroblocks, checksum, symbols.
    uint64_t symbols = 0;
    for (uint i = 0; i < slices[0];) {
        uint count = 0, macroblocks = 0, sum = 0, failed = 0;
        uint64_t picture = 0;
        do {
            const uint *r = results + RESULT_WORDS * i;
            if (r[0]) failed = r[0], fprintf(stderr, "slice %u: error %u at macroblock %u\n", i, r[0] & 255, r[0] >> 8);
            macroblocks += r[1];
            sum = (sum << 1 | sum >> 31) ^ r[2];
            picture += r[3];
            ++count;
        } while (++i < slices[0] && slices[SLICE_HEADER + SLICE_WORDS * i + 5] != 0);
        symbols += picture;
        printf("%u %u %08x %llu%s\n", count, macroblocks, sum, (unsigned long long)picture, failed ? " FAILED" : "");
    }
    fprintf(stderr, "%u slices, %llu symbols, %.3f ms on one core\n", slices[0], (unsigned long long)symbols, ms);
    return 0;
}
