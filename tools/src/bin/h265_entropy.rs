//! Parse the slice data of an H.265 Annex B stream on the GPU, or time it. See
//! `tools/src/entropy_tool.rs`.

use pixelforge::decoder::h265_entropy as codec;

#[cfg(feature = "ffmpeg")]
const FFMPEG_DECODER: &std::ffi::CStr = c"hevc";

#[path = "../entropy_tool.rs"]
mod tool;

fn main() -> tool::Result<()> {
    tool::main()
}
