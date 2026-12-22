//! Decode an H.265 Annex B stream with the hybrid decoder, or time it, as `decode_h264_hybrid`
//! does for H.264. A key latency is that of an intra random access point.

#[path = "../consumer.rs"]
#[allow(dead_code)]
mod consumer;
#[path = "../decode_hybrid.rs"]
mod decode_hybrid;

use pixelforge::decoder::h265_hybrid::{HybridDecoder, access_units};

/// Whether a NAL unit that starts with `byte` is a slice of an intra random access point.
fn is_key(byte: u8) -> bool {
    matches!(byte >> 1 & 63, 16..=23)
}

fn main() -> consumer::Result<()> {
    decode_hybrid::main("usage: decode_h265_hybrid [--bench hybrid IN_FLIGHT] clip.265")
}
