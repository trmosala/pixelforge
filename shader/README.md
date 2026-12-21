# PixelForge Shaders

Precompiled Vulkan compute shaders for color conversion, ProRes and DNx decoding, and for parsing H.264 and H.265 slice data.

## Shaders

**color_convert.comp** — RGB → YUV compute shader.
Converts BGRx/RGBx/BGRA/RGBA/ABGR2101010/RGBA16F input to NV12/I420/YUV444/P010/YUV444P10 output using BT.709, BT.2020, or sRGB→BT.2020+PQ color space matrices.

**prores.comp** — one workgroup per slice and component. One lane reads the
bounded entropy stream. The group reconstructs its blocks in shared memory
and writes native integer samples directly to a frame-owned image. The
bitstream syntax, codebooks, scan, IDCT and alpha coding follow SMPTE RDD
36:2022 sections 5–7.

**dnx.comp**, **dnx_idct.comp** — progressive DNxHD and DNxHR (SMPTE ST
2019-1) at 8 and 10 bits, 4:2:2 and YCbCr 4:4:4. `dnx.comp` runs one invocation per macroblock row: the
frame header gives each row its own offset and DC prediction restarts there,
so rows decode in parallel, while the codes inside a row are sequential. It
writes each block's DC and its level tokens to a workspace. `dnx_idct.comp`
runs one workgroup per macroblock, dequantizes, and applies the 8- or 10-bit
integer transform of FFmpeg's simple IDCT, so every sample equals FFmpeg's C
decoder. The profile's code tables and weights come from the host in the
metadata buffer, and its block count, depth and level shift as push constants.
`dnx_idct444.spv` is `dnx_idct.comp` compiled with `-DBLOCKS=12` for the
12-block macroblocks of 4:4:4.

**h264_entropy.comp** — the entropy decoding of H.264 alone, for measuring it: one
invocation parses the slice data of one slice, CABAC or CAVLC, to its last bit (Rec.
ITU-T H.264 clauses 7.3.4, 7.3.5, 9.2 and 9.3). It reads the bytes as they are in
the NAL unit, emulation prevention included, keeps what the next macroblock needs
of its neighbours, and reports the macroblocks it found, a hash of what it parsed
and the bins or bits it used. It writes no coefficient and reconstructs nothing.
Frame macroblocks of I, P and B slices at any chroma format and depth; the host
(`decoder::h264_entropy`) refuses fields, separate colour planes, slice groups, data
partitioning and SP and SI slices. Its tables come from the text of the
specification through `scripts/h264_entropy_tables.py`.

```bash
cargo run --release -p pixelforge-tools --bin h264_entropy -- clip.264
cargo test --test h264_entropy -- --ignored --nocapture
```

The shader is written in the subset of GLSL that is also C++, and
`tools/entropy_host.cpp` runs the same text on the CPU, a slice at a time, on
the buffers `h264_entropy --dump` writes. It prints the lines of
`h264_entropy --pictures`, so the two can be compared.

**h265_entropy.comp** — the same for H.265 (Rec. ITU-T H.265 clauses 7.3.8 and 9.3).
One invocation parses one substream: a slice, a tile, or a row of coding tree blocks
under wavefront parallel processing. A row needs the contexts the row above has after
its second block, and the split depths and skip flags above it. Each block publishes a
word when it is parsed. A row that finds the word above it missing looks again for a
bounded number of times, then saves its state and ends, and the next of the batch's
dispatches goes on from there: the parse does not depend on the device running the rows
at the same time. 4:0:0, 4:2:0 and 4:2:2 at any depth; the host
(`decoder::h265_entropy`) refuses 4:4:4, most tools of the Range Extensions, later
extensions, and dependent slice segments that start inside a row or tile.
`--pictures` ends each line with a sum over the coefficients that does not depend on
their order, to compare with another decoder's. Its tables come from
`scripts/h265_entropy_tables.py`.

```bash
cargo run --release -p pixelforge-tools --bin h265_entropy -- clip.265
cargo test --test h265_entropy -- --ignored --nocapture
```

```bash
ffmpeg -i clip.mov -map 0:v:0 -c:v copy -f data frames.dnx
cargo run --release -p pixelforge-tools --bin decode_dnx -- frames.dnx planes.yuv
ffmpeg -cpuflags 0 -c:v dnxhd -i clip.mov -map 0:v:0 -c:v rawvideo -fps_mode passthrough -f rawvideo reference.yuv
cmp planes.yuv reference.yuv
cargo test --test dnx -- --ignored --nocapture
```

`-cpuflags 0` selects FFmpeg's C transform. Its x86 SIMD row pass saturates
where C narrows to 16 bits, so the two differ in the few samples of a block
that overflows, which only heavy synthetic noise produced here.

## Decoding a ProRes fixture

```bash
ffmpeg -i clip.mov -map 0:v:0 -c:v copy -f data frames.prores
cargo run --release -p pixelforge-tools --bin decode_prores -- frames.prores planes.yuv
ffmpeg -c:v prores -i clip.mov -map 0:v:0 -c:v rawvideo -fps_mode passthrough -f rawvideo reference.yuv
cargo test --test prores -- --ignored --nocapture
```

The raw output contains little-endian 16-bit words, packed in Y, Cb, Cr,
then optional alpha order. The tool renders 4:2:2 to 10-bit and 4:4:4 to
12-bit. For a YUVA file it rescales alpha to the color depth using RDD 36
section 7.5.2. The library's alpha image and its readback retain the coded
8 or 16 bits. See `decoder::prores::ProResFrame` for ownership and queue
synchronization. The input consists of complete RDD 36 packets. A demuxer
must reject RAW container sample entries even when a file mislabels a
conventional ProRes payload.

## Compilation

Requires `glslc` from the Vulkan SDK.

```bash
./compile.sh
```

This compiles the shaders to SPIR-V 1.3 (Vulkan 1.1, optimized), the newest
version a Vulkan 1.1 device must accept: pixelforge also runs on a device the
caller created, which can be 1.1. The `.spv` files are included in source via
`include_bytes!`, so rerun this after editing a `.comp` and commit the result.

`h264_entropy.spv` and `h265_entropy.spv` are compiled without `-O`. For the first, the optimizer inlines every call, the
module grows from 100 KB to 4 MB, and on NVIDIA 620.73.04 it runs no faster. That
driver takes about two minutes to build the pipeline the first time it sees the
shader, with or without `-O`, and reads it from its cache after that.

Two more are outside the library. `examples/shader/sample_frame.comp` reads a
decoded frame through a sampler-YCbCr conversion and writes RGBA, which is what
`examples/sample_frame.rs` uses to show the zero-copy render path.
`tests/shader/sample_planes.comp` reads it through per-plane views, for
`tests/sample_planes.rs`.
