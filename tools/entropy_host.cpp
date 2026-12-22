// Runs shader/h264_entropy.comp or shader/h265_entropy.comp on the CPU, one slice or
// substream after another, on the buffers that `h264_entropy --dump` or `h265_entropy
// --dump` wrote. For debugging the shader, and to time the same parser on one CPU core.
//
//   tail -n +2 shader/h265_entropy.comp > h265_entropy.glsl
//   g++ -O2 -std=c++17 -I. -DSHADER='"h265_entropy.glsl"' tools/entropy_host.cpp -o h265_entropy_host
//   h265_entropy_host dump.bin
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

typedef uint32_t uint;
static const uint *words, *tab, *slices;
static uint *results, *scratch;
static inline int findMSB(uint v) { return v ? 31 - __builtin_clz(v) : -1; }
static inline int findLSB(uint v) { return v ? __builtin_ctz(v) : -1; }
static inline int bitCount(uint v) { return __builtin_popcount(v); }
static inline uint min(uint a, uint b) { return a < b ? a : b; }
static inline uint max(uint a, uint b) { return a > b ? a : b; }
static inline int clamp(int v, int low, int high) { return v < low ? low : v > high ? high : v; }
// One thread runs the substreams in order, so what one waits for is always there.
static inline void publish(uint i, uint v) { scratch[i] = v; }
static inline uint published(uint i) { return scratch[i]; }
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
    std::vector<uint> out(size_t(RESULT_WORDS) * slices[0]), rows(size_t(lengths[3]) + 1);
    results = out.data();
    scratch = rows.data();
    auto start = std::chrono::steady_clock::now();
    for (uint i = 0; i < slices[0]; ++i) run(i);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    // A picture starts at the slice whose first block is 0. The lines are those of
    // `--pictures`: slices or substreams, blocks, checksum, symbols, and for H.265 the sum
    // over the coefficients.
    uint64_t symbols = 0;
    bool any = false;
    for (uint i = 0; i < slices[0];) {
        uint count = 0, blocks = 0, sum = 0, coefficients = 0;
        uint64_t picture = 0;
        bool failed = false;
        do {
            const uint *r = results + size_t(RESULT_WORDS) * i;
            if (r[0]) failed = true, fprintf(stderr, "slice %u: error %u at block %u\n", i, r[0] & 255, r[0] >> 8);
            blocks += r[1];
            sum = (sum << 1 | sum >> 31) ^ r[2];
            picture += r[3];
            if (RESULT_WORDS > 4) coefficients += r[RESULT_WORDS - 1];
            ++count;
        } while (++i < slices[0] && slices[SLICE_HEADER + SLICE_WORDS * i + 5] != 0);
        symbols += picture;
        any |= failed;
        printf("%u %u %08x %llu", count, blocks, sum, (unsigned long long)picture);
        if (RESULT_WORDS > 4) printf(" %08x", coefficients);
        puts(failed ? " FAILED" : "");
    }
    fprintf(stderr, "%u slices, %llu symbols, %.3f ms on one core\n", slices[0], (unsigned long long)symbols, ms);
    return any;
}
