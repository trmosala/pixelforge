//! The superframe index (VP9 bitstream specification, Annex B).
//!
//! A chunk is one frame, or several frames followed by an index giving their
//! sizes. The index starts and ends with the same marker byte, `110` then the
//! size of a frame size in bytes minus one, then the number of frames minus
//! one. A chunk whose last byte is not such a marker, or whose byte at the
//! start of where the index would be differs from it, is a single frame.

use crate::error::{PixelForgeError, Result};

fn invalid(what: &str) -> PixelForgeError {
    PixelForgeError::InvalidInput(format!("VP9: {what}"))
}

/// The frames of one chunk, in decode order.
///
/// An index must give every frame a size above zero, and the sizes must add
/// up to everything before the index: a frame or a tail that would be dropped
/// unseen is an error, as it is in ffmpeg.
pub(crate) fn frames(chunk: &[u8]) -> Result<Vec<&[u8]>> {
    let Some(&marker) = chunk.last() else {
        return Err(invalid("empty chunk"));
    };
    if marker & 0xe0 != 0xc0 {
        return Ok(vec![chunk]);
    }
    let count = usize::from(marker & 7) + 1;
    let size_bytes = usize::from((marker >> 3) & 3) + 1;
    let index_size = 2 + size_bytes * count;
    if chunk.len() < index_size || chunk[chunk.len() - index_size] != marker {
        return Ok(vec![chunk]);
    }
    let index = &chunk[chunk.len() - index_size + 1..chunk.len() - 1];
    let mut data = &chunk[..chunk.len() - index_size];
    let mut frames = Vec::with_capacity(count);
    for size in index.chunks_exact(size_bytes) {
        let size = size
            .iter()
            .rev()
            .fold(0usize, |acc, &byte| (acc << 8) | usize::from(byte));
        if size == 0 {
            return Err(invalid("superframe index names an empty frame"));
        }
        if size > data.len() {
            return Err(invalid(
                "superframe index names more bytes than the chunk holds",
            ));
        }
        let (frame, rest) = data.split_at(size);
        frames.push(frame);
        data = rest;
    }
    if !data.is_empty() {
        return Err(invalid(
            "superframe index leaves bytes of the chunk unaccounted for",
        ));
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A superframe of `frames`, with frame sizes of `size_bytes` bytes.
    fn superframe(frames: &[&[u8]], size_bytes: usize) -> Vec<u8> {
        let marker = 0xc0 | ((size_bytes as u8 - 1) << 3) | (frames.len() as u8 - 1);
        let mut out: Vec<u8> = frames.concat();
        out.push(marker);
        for frame in frames {
            out.extend(&frame.len().to_le_bytes()[..size_bytes]);
        }
        out.push(marker);
        out
    }

    #[test]
    fn a_chunk_without_an_index_is_one_frame() {
        assert_eq!(frames(&[0x82, 0x49, 0x83]).unwrap(), [&[0x82, 0x49, 0x83]]);
        // The last byte looks like a marker and the first byte of the index
        // it implies does not match.
        let lone = [0x82, 1, 2, 3, 0xc1];
        assert_eq!(frames(&lone).unwrap(), [&lone[..]]);
        // Too short to hold the index its last byte describes.
        assert_eq!(frames(&[0xc9]).unwrap(), [&[0xc9][..]]);
    }

    #[test]
    fn an_index_splits_the_chunk_at_every_size_width() {
        let (hidden, shown) = ([0x84u8; 300], [0x86u8; 5]);
        for size_bytes in 1..=4 {
            if size_bytes == 1 {
                // 300 does not fit one byte.
                let chunk = superframe(&[&hidden[..200], &shown], 1);
                assert_eq!(frames(&chunk).unwrap(), [&hidden[..200], &shown[..]]);
                continue;
            }
            let chunk = superframe(&[&hidden, &shown], size_bytes);
            assert_eq!(frames(&chunk).unwrap(), [&hidden[..], &shown[..]]);
        }
        let eight: Vec<&[u8]> = (0..8).map(|_| &shown[..]).collect();
        assert_eq!(frames(&superframe(&eight, 2)).unwrap().len(), 8);
    }

    #[test]
    fn a_broken_index_is_an_error() {
        let mut chunk = superframe(&[&[0x84; 10], &[0x86; 5]], 1);
        let first_size = chunk.len() - 3;
        chunk[first_size] = 200;
        assert!(matches!(
            frames(&chunk),
            Err(PixelForgeError::InvalidInput(_))
        ));
        assert!(frames(&[]).is_err());
    }

    fn error(chunk: &[u8]) -> String {
        match frames(chunk) {
            Err(PixelForgeError::InvalidInput(what)) => what,
            other => panic!("expected invalid input, got {other:?}"),
        }
    }

    #[test]
    fn an_empty_frame_in_the_index_is_an_error() {
        for chunk in [
            superframe(&[&[], &[0x86; 5]], 1),
            superframe(&[&[0x84; 10], &[]], 2),
            superframe(&[&[], &[]], 1),
        ] {
            assert!(error(&chunk).contains("empty frame"), "{chunk:02x?}");
        }
    }

    #[test]
    fn bytes_the_index_does_not_account_for_are_an_error() {
        // The index names 10 and 4 bytes of the 15 before it.
        let mut chunk = superframe(&[&[0x84; 10], &[0x86; 5]], 1);
        let second_size = chunk.len() - 2;
        chunk[second_size] = 4;
        assert!(error(&chunk).contains("unaccounted"));
        chunk[second_size] = 5;
        assert_eq!(frames(&chunk).unwrap().len(), 2);
    }
}
