//! Annex B byte streams, as H.264 and H.265 both use them: NAL units separated
//! by 3- or 4-byte start codes.
//!
//! Only the splitting lives here. The NAL header differs between the two
//! codecs (one byte in H.264, two in H.265), so each codec parses its own.

/// Annex B start code prefixed to each slice handed to the driver.
///
/// Three bytes, not four. The leading zero byte of a 4-byte start code is legal
/// Annex B, and RADV decodes either form, but Intel's ANV decodes almost nothing
/// when a slice offset points at that extra zero: it reports no error and
/// returns a picture with a handful of macroblocks in it. ffmpeg's Vulkan
/// decoder uses three bytes for the same reason.
pub(crate) const START_CODE: [u8; 3] = [0, 0, 1];

/// Iterate over the NAL units in an Annex B byte stream.
///
/// Yields each NAL's start-code offset within `data` together with the NAL
/// unit itself (header and EBSP payload, without the start code). Trailing
/// zero bytes before the next start code are trimmed, and empty NAL units are
/// skipped.
pub(crate) fn iter_nal_units(data: &[u8]) -> impl Iterator<Item = (usize, &[u8])> {
    NalIterator { data, pos: 0 }
}

struct NalIterator<'a> {
    data: &'a [u8],
    pos: usize,
}

/// Find the next start code at or after `from`. Returns (start_code_pos, payload_pos).
fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, i + 3));
            }
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                return Some((i, i + 4));
            }
        }
        i += 1;
    }
    None
}

impl<'a> Iterator for NalIterator<'a> {
    type Item = (usize, &'a [u8]);

    fn next(&mut self) -> Option<(usize, &'a [u8])> {
        loop {
            let (start_code_pos, payload_start) = find_start_code(self.data, self.pos)?;
            let end = match find_start_code(self.data, payload_start) {
                Some((next_start, _)) => next_start,
                None => self.data.len(),
            };
            self.pos = end;

            // Trim trailing zero padding before the next start code.
            let mut trimmed_end = end;
            while trimmed_end > payload_start && self.data[trimmed_end - 1] == 0 {
                trimmed_end -= 1;
            }
            if trimmed_end > payload_start {
                return Some((start_code_pos, &self.data[payload_start..trimmed_end]));
            }
        }
    }
}

/// Write the RBSP of a NAL unit payload to `out`: the payload without its
/// emulation prevention bytes. `out` keeps its memory between calls.
pub(crate) fn unescape(payload: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(payload.len() + 8);
    // The start of what is not copied yet, and the byte to look at next.
    let (mut start, mut at) = (0, 2);
    while at < payload.len() {
        // A byte above 3 is neither the 3 of 0, 0, 3 nor one of its zeros, so
        // the next candidate is three bytes on.
        if payload[at] > 3 {
            at += 3;
        } else if payload[at] == 3 && payload[at - 1] == 0 && payload[at - 2] == 0 {
            out.extend_from_slice(&payload[start..at]);
            start = at + 1;
            // The zero run starts again after the removed byte.
            at += 3;
        } else {
            at += 1;
        }
    }
    out.extend_from_slice(&payload[start..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_start_codes_and_trims_zero_padding() {
        let stream = [
            0, 0, 0, 1, 0x67, 0xAA, 0, 0, 1, 0x68, 0xBB, 0, 0, 0, 0, 1, 0x65,
        ];
        let nals: Vec<_> = iter_nal_units(&stream).collect();
        assert_eq!(
            nals,
            vec![
                (0, &[0x67, 0xAA][..]),
                (6, &[0x68, 0xBB][..]),
                (12, &[0x65][..]),
            ]
        );
    }

    #[test]
    fn skips_empty_nal_units() {
        let stream = [0, 0, 1, 0, 0, 1, 0x41];
        let nals: Vec<_> = iter_nal_units(&stream).collect();
        assert_eq!(nals, vec![(3, &[0x41][..])]);
    }

    #[test]
    fn unescapes_as_the_syntax_says() {
        let slow = |data: &[u8]| {
            let (mut out, mut zeros) = (Vec::new(), 0);
            for &byte in data {
                if zeros >= 2 && byte == 3 {
                    zeros = 0;
                    continue;
                }
                zeros = if byte == 0 { zeros + 1 } else { 0 };
                out.push(byte);
            }
            out
        };
        let mut out = Vec::new();
        // Every string of nine bytes from 0, 3 and 7.
        for mut n in 0..3u32.pow(9) {
            let data: [u8; 9] = std::array::from_fn(|_| {
                let byte = [0, 3, 7][n as usize % 3];
                n /= 3;
                byte
            });
            for length in 0..=9 {
                unescape(&data[..length], &mut out);
                assert_eq!(out, slow(&data[..length]), "{:?}", &data[..length]);
            }
        }
    }
}
