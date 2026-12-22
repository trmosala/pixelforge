//! Decode an H.264 Annex B stream with the hybrid decoder, or time it.
//!
//! `decode_h264_hybrid clip.264` writes every picture's planes to standard output, one
//! after another: bytes at 8 bits, else 16-bit little-endian codes, as FFmpeg's rawvideo.
//!
//! `decode_h264_hybrid --bench hybrid IN_FLIGHT clip.264` times the decode with 16 parse
//! threads and prints one JSON line. The clip is in memory and its first picture has been
//! decoded before the clock starts. A picture ends when its three planes are in consumer
//! textures, copied on the GPU, and a frame time is the interval between two such ends. A
//! decode time is from a picture's `decode` until `try_next_frame` returns it, which with
//! several in flight can be some time after its last pass and, with reordering, after later
//! pictures' decodes. With one picture in flight each picture is flushed out alone, and a
//! key latency is from an IDR picture's `decode` to the end of its copy.

#[path = "../consumer.rs"]
#[allow(dead_code)]
mod consumer;
#[path = "../decode_hybrid.rs"]
mod decode_hybrid;

use pixelforge::decoder::h264_hybrid::{HybridDecoder, access_units};

/// Whether a NAL unit that starts with `byte` is a slice of an IDR picture.
fn is_key(byte: u8) -> bool {
    byte & 31 == 5
}

fn main() -> consumer::Result<()> {
    decode_hybrid::main("usage: decode_h264_hybrid [--bench hybrid IN_FLIGHT] clip.264")
}
