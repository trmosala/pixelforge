//! Byte-oriented syntax, RDD 36 sections 5 and 6. Reserved fields are ignored.

use super::ProResError::{self, *};

type Result<T> = std::result::Result<T, ProResError>;

/// Limit both upload allocation and per-frame work for untrusted input.
pub const MAX_FRAME_BYTES: usize = 64 << 20;
const MAX_DIMENSION: u32 = 8192;
const MAX_PIXELS: u32 = 4096 * 4320;

pub(super) struct Picture {
    pub width: u32,
    pub height: u32,
    pub chroma: u8,
    pub alpha: u8,
    pub columns: u32,
    // Two raster-order matrices, the 15-word slice descriptors, then the color worklist.
    pub metadata: Vec<u32>,
    // Maximum workspace in u32s for the three color components.
    pub scratch: [u32; 3],
}

fn take<'a>(data: &mut &'a [u8], count: usize, field: &'static str) -> Result<&'a [u8]> {
    data.split_off(..count).ok_or(Syntax(field))
}

fn be16(data: &[u8]) -> usize {
    u16::from_be_bytes([data[0], data[1]]) as usize
}
fn be32(data: &[u8]) -> usize {
    u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize
}

impl Picture {
    pub fn parse(mut frame: &[u8]) -> Result<Self> {
        let size = frame.len();
        let prefix = take(&mut frame, 8, "frame prefix")?;
        if &prefix[4..] != b"icpf" {
            return Err(Identifier);
        }
        if size > MAX_FRAME_BYTES || be32(prefix) != size {
            return Err(Size);
        }
        let header_size = be16(frame.get(..2).ok_or(Syntax("frame header size"))?);
        let mut header = take(&mut frame, header_size, "frame header size")?;
        let fields = take(&mut header, 20, "frame header")?;
        let version = fields[3];
        if version > 1 {
            return Err(Version(version));
        }
        let width = be16(&fields[8..]) as u32;
        let height = be16(&fields[10..]) as u32;
        if !(1..=MAX_DIMENSION).contains(&width)
            || !(1..=MAX_DIMENSION).contains(&height)
            || width * height > MAX_PIXELS
        {
            return Err(Size);
        }
        let mode = (fields[12] >> 2) & 3;
        if mode != 0 {
            return Err(Interlace(mode));
        }
        let chroma = fields[12] >> 6;
        if !(2..=3).contains(&chroma) || (version == 0 && chroma != 2) {
            return Err(Chroma(chroma));
        }
        let alpha = fields[17] & 15;
        if alpha > 2 || (alpha != 0 && (version == 0 || chroma != 3)) {
            return Err(Alpha(alpha));
        }
        let mut matrix = [4u8; 64];
        let mut metadata = Vec::with_capacity(128);
        for flag in [2, 1] {
            if fields[19] & flag != 0 {
                matrix.copy_from_slice(take(&mut header, 64, "quantization matrix")?);
                if !matrix.iter().all(|w| (2..=63).contains(w)) {
                    return Err(Syntax("quantization weight"));
                }
            }
            metadata.extend(matrix.map(u32::from));
        }

        let fields = frame.get(..8).ok_or(Syntax("picture header"))?;
        let picture_start = size - frame.len();
        let mut picture = take(&mut frame, be32(&fields[1..]), "picture size")?;
        let picture_end = picture_start + picture.len();
        take(
            &mut picture,
            usize::from(fields[0] >> 3),
            "picture header size",
        )?;
        if fields[0] >> 3 < 8 || frame.iter().any(|&b| b != 0) {
            return Err(Syntax("picture header or stuffing"));
        }
        let mut row = Vec::new();
        let mut remaining = width.div_ceil(16);
        let mut slice_width = 1 << ((fields[7] >> 4) & 3);
        while remaining > 0 {
            while slice_width > remaining {
                slice_width /= 2;
            }
            row.push(slice_width);
            remaining -= slice_width;
        }
        let columns = row.len() as u32;
        let rows = height.div_ceil(16);
        let table = take(&mut picture, 2 * (columns * rows) as usize, "slice table")?;
        metadata.reserve_exact((18 * columns * rows) as usize);
        let mut result = Self {
            width,
            height,
            chroma,
            alpha,
            columns,
            metadata,
            scratch: [0; 3],
        };
        for y in 0..rows {
            let mut x = 0;
            for (column, &mbs) in row.iter().enumerate() {
                let index = 2 * (y as usize * row.len() + column);
                let offset = (picture_end - picture.len()) as u32;
                let slice = take(&mut picture, be16(&table[index..]), "slice size")?;
                result.slice(slice, offset, x, y, mbs)?;
                x += mbs;
            }
        }
        if !picture.is_empty() {
            return Err(Syntax("unclaimed picture bytes"));
        }
        // Start the longest entropy cursors first and group streams of similar
        // length so one long stream does not leave the other lanes idle.
        let mut buckets: [Vec<u32>; 16] = Default::default();
        for (slice, desc) in result.metadata[128..]
            .as_chunks::<15>()
            .0
            .iter()
            .enumerate()
        {
            for plane in 0..3 {
                let bytes = desc[5 + 2 * plane] / 8;
                buckets[bytes.ilog2() as usize].push(4 * slice as u32 + plane as u32);
            }
        }
        for bucket in buckets.iter().rev() {
            result.metadata.extend_from_slice(bucket);
        }
        Ok(result)
    }

    fn slice(&mut self, mut data: &[u8], offset: u32, x: u32, y: u32, mbs: u32) -> Result<()> {
        let header_len = data.first().ok_or(Syntax("empty slice"))? >> 3;
        let header = take(&mut data, header_len.into(), "slice header size")?;
        if header.len() < if self.alpha == 0 { 6 } else { 8 } {
            return Err(Syntax("slice header"));
        }
        let index = u32::from(header[1]);
        if !(1..=224).contains(&index) {
            return Err(Syntax("quantization index"));
        }
        self.metadata
            .extend([x, y, mbs, index + 3 * index.saturating_sub(128)]);
        let y_data = take(&mut data, be16(&header[2..]), "luma size")?;
        let cb = take(&mut data, be16(&header[4..]), "Cb size")?;
        let cr_len = if self.alpha == 0 {
            data.len()
        } else {
            be16(&header[6..])
        };
        let cr = take(&mut data, cr_len, "Cr size")?;
        let starts = self.scratch;
        let mut offset = offset + u32::from(header_len);
        for (i, component) in [y_data, cb, cr, data].into_iter().enumerate() {
            if component.is_empty() && (i != 3 || self.alpha != 0) {
                return Err(Syntax("empty component"));
            }
            self.metadata.extend([offset, component.len() as u32 * 8]);
            offset += component.len() as u32;
            if i < 3 {
                // Each AC token consumes at least a run, magnitude and sign bit.
                let blocks = mbs * if i == 0 || self.chroma == 3 { 4 } else { 2 };
                let tokens = (63 * blocks).min(component.len() as u32 * 8 / 3);
                self.scratch[i] += 1 + blocks + tokens + tokens.div_ceil(2);
            }
        }
        self.metadata.extend(starts);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A 1x1 422 picture with implicit matrices, one macroblock, zero DC/AC.
    fn packet() -> Vec<u8> {
        let mut data = vec![0; 50];
        data[..4].copy_from_slice(&50u32.to_be_bytes());
        data[4..8].copy_from_slice(b"icpf");
        data[9] = 20;
        data[17] = 1;
        data[19] = 1;
        data[20] = 0x80;
        data[28] = 8 << 3;
        data[32] = 22;
        data[37] = 12;
        data[38..].copy_from_slice(&[6 << 3, 1, 0, 2, 0, 2, 0x82, 0x30, 0x82, 0, 0x82, 0]);
        data
    }

    #[test]
    fn structural_bounds_precede_upload() {
        let valid = packet();
        let p = Picture::parse(&valid).unwrap();
        assert_eq!(p.metadata[..128], [4; 128]);
        assert_eq!(p.columns, 1);
        for n in 0..valid.len() {
            assert!(Picture::parse(&valid[..n]).is_err());
        }
        for (offset, value) in [
            (9, 19),
            (11, 2),
            (16, 255),
            (19, 0),
            (20, 0),
            (20, 0x84),
            (25, 3),
            (27, 2),
            (28, 7 << 3),
            (32, 23),
            (37, 11),
            (37, 13),
            (38, 5 << 3),
            (39, 0),
            (39, 225),
            (41, 7),
            (43, 0),
        ] {
            let mut d = valid.clone();
            d[offset] = value;
            assert!(Picture::parse(&d).is_err(), "offset {offset}");
        }
        for tag in [b"prrf", b"aprn", b"aprh"] {
            let mut raw = valid.clone();
            raw[4..8].copy_from_slice(tag);
            assert!(matches!(Picture::parse(&raw), Err(Identifier)));
        }
    }

    #[test]
    fn inherited_matrix_extensions_and_stuffing() {
        let mut d = packet();
        d[9] = 85;
        d[27] = 2;
        d.splice(28..28, [11; 65]);
        d.extend([0; 3]);
        let length = (d.len() as u32).to_be_bytes();
        d[..4].copy_from_slice(&length);
        let p = Picture::parse(&d).unwrap();
        assert_eq!(p.metadata[..128], [11; 128]);
        *d.last_mut().unwrap() = 1;
        assert!(Picture::parse(&d).is_err());
        *d.last_mut().unwrap() = 0;
        d[28] = 0;
        assert!(Picture::parse(&d).is_err());
    }
}
