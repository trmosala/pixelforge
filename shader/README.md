# PixelForge Shaders

Precompiled Vulkan compute shaders for color conversion and ProRes decoding.

## Shaders

**color_convert.comp** — RGB → YUV compute shader.
Converts BGRx/RGBx/BGRA/RGBA/ABGR2101010/RGBA16F input to NV12/I420/YUV444/P010/YUV444P10 output using BT.709, BT.2020, or sRGB→BT.2020+PQ color space matrices.

**prores.comp** — one workgroup per slice and component. One lane reads the
bounded entropy stream. The group reconstructs its blocks in shared memory
and writes native integer samples directly to a frame-owned image. The
bitstream syntax, codebooks, scan, IDCT and alpha coding follow SMPTE RDD
36:2022 sections 5–7.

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

Two more are outside the library. `examples/shader/sample_frame.comp` reads a
decoded frame through a sampler-YCbCr conversion and writes RGBA, which is what
`examples/sample_frame.rs` uses to show the zero-copy render path.
`tests/shader/sample_planes.comp` reads it through per-plane views, for
`tests/sample_planes.rs`.
