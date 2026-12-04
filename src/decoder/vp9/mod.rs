//! Host-side VP9 parsing for Vulkan Video decode (`VK_KHR_video_decode_vp9`).
//!
//! Vulkan decodes a VP9 frame from its own bytes: the driver reads the
//! compressed header and the tiles. The application supplies the uncompressed
//! header already parsed, with the loop filter and segmentation values the
//! frame inherits, says where the three parts start, and names the pictures
//! the frame references.
//!
//! - [`superframe`]: the frames inside one chunk (Annex B of the VP9
//!   bitstream specification).
//! - [`header`]: the uncompressed header (section 6.2) and the state that
//!   carries from frame to frame: the eight reference slots, the loop filter
//!   deltas and the segmentation features.
//!
//! VP9 has no byte-stream format of its own. A container delivers chunks,
//! each one frame or a superframe, and [`superframe::frames`] splits those.

pub(crate) mod header;
pub(crate) mod superframe;

mod session;

/// Parser tests against libvpx streams (host-side, no GPU).
#[cfg(test)]
mod stream_tests;

pub(crate) use session::Vp9Decoder;

/// The colour labels of a VP9 picture: those of the frame that coded it, which
/// a `show_existing_frame` shows unchanged. They are per frame: a key frame may
/// change them, and an intra-only frame of profile 0 is BT.601 in studio
/// range whatever the key frame said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp9Color {
    /// `color_space`: 0 unknown, 1 BT.601, 2 BT.709, 3 SMPTE 170M, 4 SMPTE
    /// 240M, 5 BT.2020, 6 reserved, 7 sRGB.
    pub color_space: u8,
    /// `color_range`: full range when set, studio range otherwise.
    pub full_range: bool,
}

/// What a chunk of VP9 holds, read from the superframe index and the first
/// bits of each frame without decoding anything.
///
/// A container sample normally shows exactly one frame: hidden frames travel
/// in a superframe with the frame that follows them. A caller that maps one
/// timestamp to one sample can check that here before it feeds the sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp9ChunkInfo {
    /// Frames in the chunk, hidden ones included.
    pub frames: usize,
    /// Frames the chunk shows: those with `show_frame` set, and each
    /// `show_existing_frame`.
    pub shown: usize,
    /// How many of the shown frames are a `show_existing_frame`.
    pub shown_existing: usize,
    /// Whether the first frame is a key frame.
    pub starts_with_key_frame: bool,
    /// The profile of the first frame, 0 to 3.
    pub profile: u8,
}

/// Describe one chunk of VP9: a frame or a superframe.
///
/// Fails with [`InvalidInput`](crate::PixelForgeError::InvalidInput) for a
/// chunk that is empty, has a broken superframe index, or holds a frame too
/// short to carry the first header bits.
pub fn vp9_chunk_info(chunk: &[u8]) -> crate::error::Result<Vp9ChunkInfo> {
    let frames = superframe::frames(chunk)?;
    let mut info = Vp9ChunkInfo {
        frames: frames.len(),
        shown: 0,
        shown_existing: 0,
        starts_with_key_frame: false,
        profile: 0,
    };
    for (i, frame) in frames.iter().enumerate() {
        let start = header::frame_start(frame)?;
        info.shown += usize::from(start.shown);
        info.shown_existing += usize::from(start.show_existing_frame);
        if i == 0 {
            info.starts_with_key_frame = start.key_frame;
            info.profile = start.profile;
        }
    }
    Ok(info)
}
