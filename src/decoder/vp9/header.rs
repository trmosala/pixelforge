//! The VP9 uncompressed header (VP9 bitstream specification, section 6.2) and
//! the state it reads and leaves behind (sections 7.2 and 8.4.2 to 8.4.4).
//!
//! A header is not self-contained. An inter frame takes its size from a
//! reference, every frame inherits the loop filter deltas and segmentation
//! features of the one before unless it resets them, and whether motion
//! vectors of the previous frame may be used depends on that frame.
//! [`Vp9Parser`] keeps that state. It moves on only when the caller commits a
//! frame, so a frame that fails to decode leaves it as it was.

use crate::decoder::av1::bits::BitReader;
use crate::error::{PixelForgeError, Result};

/// `NUM_REF_FRAMES`: reference slots.
pub(crate) const NUM_REF_FRAMES: usize = 8;
/// `REFS_PER_FRAME`: references an inter frame names.
pub(crate) const REFS_PER_FRAME: usize = 3;
/// `MAX_SEGMENTS`.
pub(crate) const MAX_SEGMENTS: usize = 8;
/// `SEG_LVL_MAX`: features of a segment.
pub(crate) const SEG_LVL_MAX: usize = 4;
/// Bits of each segmentation feature value, and whether a sign follows.
const SEGMENTATION_FEATURE_BITS: [(u32, bool); SEG_LVL_MAX] =
    [(8, true), (6, true), (2, false), (0, false)];
const FRAME_SYNC_CODE: [u32; 3] = [0x49, 0x83, 0x42];
/// `CS_BT_601` and `CS_RGB`.
const COLOR_SPACE_BT_601: u8 = 1;
const COLOR_SPACE_RGB: u8 = 7;

fn invalid(what: impl std::fmt::Display) -> PixelForgeError {
    PixelForgeError::InvalidInput(format!("VP9: {what}"))
}

/// Bit depth, chroma layout and colour labels, from `color_config()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ColorConfig {
    pub bit_depth: u8,
    pub color_space: u8,
    /// Full range.
    pub color_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
}

/// `interpolation_filter`, by name: the header codes it in another order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum InterpolationFilter {
    #[default]
    EightTap,
    EightTapSmooth,
    EightTapSharp,
    Bilinear,
    Switchable,
}

/// `loop_filter_params()`, with the deltas in effect after this frame's
/// updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct LoopFilter {
    pub level: u8,
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    /// Bit `i` set when this frame coded `loop_filter_ref_deltas[i]`.
    pub update_ref_delta: u8,
    pub ref_deltas: [i8; 4],
    /// Bit `i` set when this frame coded `loop_filter_mode_deltas[i]`.
    pub update_mode_delta: u8,
    pub mode_deltas: [i8; 2],
}

/// `segmentation_params()`, with the features in effect after this frame's
/// updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub update_data: bool,
    pub abs_or_delta_update: bool,
    pub tree_probs: [u8; 7],
    pub pred_probs: [u8; 3],
    /// Bit `j` of entry `i` set when segment `i` has feature `j`.
    pub feature_enabled: [u8; MAX_SEGMENTS],
    pub feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
}

/// One parsed uncompressed header.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct FrameHeader {
    pub profile: u8,
    pub show_existing_frame: bool,
    /// The reference slot a `show_existing_frame` shows.
    pub frame_to_show_map_idx: u8,
    pub key_frame: bool,
    pub show_frame: bool,
    pub error_resilient_mode: bool,
    pub intra_only: bool,
    pub reset_frame_context: u8,
    pub color: ColorConfig,
    pub refresh_frame_flags: u8,
    pub ref_frame_idx: [u8; REFS_PER_FRAME],
    /// Bit `LAST_FRAME + i` (1 to 3) set for `ref_frame_sign_bias`.
    pub ref_frame_sign_bias: u8,
    pub width: u32,
    pub height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub allow_high_precision_mv: bool,
    pub interpolation_filter: InterpolationFilter,
    pub refresh_frame_context: bool,
    pub frame_parallel_decoding_mode: bool,
    /// As coded. An intra or error resilient frame decodes with context 0
    /// whatever this says (section 7.2).
    pub frame_context_idx: u8,
    pub loop_filter: LoopFilter,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_uv_dc: i8,
    pub delta_q_uv_ac: i8,
    pub segmentation: Segmentation,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    /// Bytes the uncompressed header takes, trailing bits included: where
    /// the compressed header starts.
    pub uncompressed_header_size: usize,
    /// `header_size_in_bytes`: bytes of the compressed header.
    pub compressed_header_size: usize,
    /// `UsePrevFrameMvs`: the previous decoded frame was shown, has this
    /// frame's size, and neither frame forbids it.
    pub use_prev_frame_mvs: bool,
    /// Position after the last syntax element, before the trailing bits.
    #[cfg_attr(not(test), allow(dead_code))]
    pub header_bits: usize,
}

impl FrameHeader {
    /// `FrameIsIntra`.
    pub fn is_intra(&self) -> bool {
        self.key_frame || self.intra_only
    }
}

/// What a reference slot remembers of the frame it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RefSlot {
    pub width: u32,
    pub height: u32,
    pub color: ColorConfig,
    pub key_frame: bool,
    /// The Vulkan DPB slot holding the picture, which the parser never looks
    /// at: the decoder supplies it through [`Vp9Parser::commit`].
    pub dpb_slot: Option<u8>,
}

/// The state one frame leaves for the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Carried {
    color: ColorConfig,
    loop_filter_ref_deltas: [i8; 4],
    loop_filter_mode_deltas: [i8; 2],
    segmentation: Segmentation,
    /// Size and `show_frame` of the last decoded frame. A
    /// `show_existing_frame` decodes nothing and does not count.
    last: Option<(u32, u32, bool)>,
}

impl Default for Carried {
    fn default() -> Self {
        let mut carried = Self {
            color: ColorConfig::default(),
            loop_filter_ref_deltas: [0; 4],
            loop_filter_mode_deltas: [0; 2],
            segmentation: Segmentation::default(),
            last: None,
        };
        carried.setup_past_independence();
        carried
    }
}

impl Carried {
    /// `setup_past_independence()`, less the probabilities, which the driver
    /// keeps.
    fn setup_past_independence(&mut self) {
        self.segmentation.feature_enabled = [0; MAX_SEGMENTS];
        self.segmentation.feature_data = [[0; SEG_LVL_MAX]; MAX_SEGMENTS];
        self.segmentation.abs_or_delta_update = false;
        self.loop_filter_ref_deltas = [1, 0, -1, -1];
        self.loop_filter_mode_deltas = [0; 2];
    }
}

/// What parsing a frame's header found.
#[derive(Debug)]
pub(crate) enum Parsed {
    /// A header. Decode or show the frame, then call [`Vp9Parser::commit`].
    Frame(Box<FrameHeader>),
    /// The frame references slots that hold nothing: bit `i` set for slot
    /// `i`. It cannot be decoded until a key frame arrives.
    MissingReferences(u8),
}

/// The uncompressed header parser and the state between frames.
#[derive(Debug, Default)]
pub(crate) struct Vp9Parser {
    refs: [Option<RefSlot>; NUM_REF_FRAMES],
    carried: Carried,
    /// The header last parsed and the state it leaves, until committed.
    pending: Option<(Box<FrameHeader>, Carried)>,
}

impl Vp9Parser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget every frame, as at a seek.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn refs(&self) -> &[Option<RefSlot>; NUM_REF_FRAMES] {
        &self.refs
    }

    /// Whether DPB slot `slot` holds a picture a reference slot names.
    pub fn dpb_slot_in_use(&self, slot: u8) -> bool {
        self.refs.iter().flatten().any(|r| r.dpb_slot == Some(slot))
    }

    /// Parse the uncompressed header of `frame`, one whole frame.
    pub fn parse(&mut self, frame: &[u8]) -> Result<Parsed> {
        self.pending = None;
        let mut carried = self.carried;
        let header = match parse_header(frame, &self.refs, &mut carried) {
            Ok(header) => header,
            Err(Stop::Missing(slots)) => return Ok(Parsed::MissingReferences(slots)),
            Err(Stop::Error(e)) => return Err(e),
        };
        let header = Box::new(header);
        self.pending = Some((header.clone(), carried));
        Ok(Parsed::Frame(header))
    }

    /// Move the state past the frame last parsed, whose picture is in
    /// `dpb_slot`. Call once the frame is decoded; a `show_existing_frame`
    /// changes nothing.
    pub fn commit(&mut self, dpb_slot: u8) {
        let Some((header, mut carried)) = self.pending.take() else {
            return;
        };
        if header.show_existing_frame {
            return;
        }
        carried.last = Some((header.width, header.height, header.show_frame));
        self.carried = carried;
        for i in 0..NUM_REF_FRAMES {
            if header.refresh_frame_flags & (1 << i) != 0 {
                self.refs[i] = Some(RefSlot {
                    width: header.width,
                    height: header.height,
                    color: header.color,
                    key_frame: header.key_frame,
                    dpb_slot: Some(dpb_slot),
                });
            }
        }
    }
}

/// The first bits of a frame, which say whether it is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameStart {
    pub profile: u8,
    pub show_existing_frame: bool,
    pub key_frame: bool,
    /// `show_frame`, or a `show_existing_frame`.
    pub shown: bool,
}

/// Read the first bits of `frame`.
pub(crate) fn frame_start(frame: &[u8]) -> Result<FrameStart> {
    let mut r = BitReader::new(frame);
    (|| {
        let profile = profile(&mut r)?;
        if r.flag()? {
            return Ok(FrameStart {
                profile,
                show_existing_frame: true,
                key_frame: false,
                shown: true,
            });
        }
        Ok(FrameStart {
            profile,
            show_existing_frame: false,
            key_frame: !r.flag()?,
            shown: r.flag()?,
        })
    })()
    .map_err(truncated)
}

/// Why header parsing stopped without a header.
enum Stop {
    Missing(u8),
    Error(PixelForgeError),
}

impl From<PixelForgeError> for Stop {
    fn from(e: PixelForgeError) -> Self {
        Stop::Error(e)
    }
}

/// The reader reports the end of the data in AV1's name; say whose it is.
fn truncated(e: PixelForgeError) -> PixelForgeError {
    match e {
        PixelForgeError::InvalidInput(m) if m.starts_with("AV1") => {
            invalid("frame ended inside its uncompressed header")
        }
        other => other,
    }
}

/// `frame_marker` and the profile.
fn profile(r: &mut BitReader) -> Result<u8> {
    if r.f(2)? != 2 {
        return Err(invalid("frame does not start with the frame marker"));
    }
    let low = r.f(1)?;
    let high = r.f(1)?;
    let profile = ((high << 1) | low) as u8;
    if profile == 3 && r.flag()? {
        return Err(invalid("reserved bit set after profile 3"));
    }
    Ok(profile)
}

/// `su(n)`: an n-bit magnitude, then a sign bit.
fn su(r: &mut BitReader, n: u32) -> Result<i32> {
    let value = r.f(n)? as i32;
    Ok(if r.flag()? { -value } else { value })
}

fn frame_sync_code(r: &mut BitReader) -> Result<()> {
    for byte in FRAME_SYNC_CODE {
        if r.f(8)? != byte {
            return Err(invalid("frame sync code is wrong"));
        }
    }
    Ok(())
}

fn color_config(r: &mut BitReader, profile: u8) -> Result<ColorConfig> {
    let bit_depth = match profile {
        0 | 1 => 8,
        _ if r.flag()? => 12,
        _ => 10,
    };
    let color_space = r.f(3)? as u8;
    let odd_profile = profile & 1 == 1;
    let (color_range, subsampling_x, subsampling_y);
    if color_space != COLOR_SPACE_RGB {
        color_range = r.flag()?;
        if odd_profile {
            subsampling_x = r.flag()?;
            subsampling_y = r.flag()?;
            if r.flag()? {
                return Err(invalid("reserved bit set in color_config"));
            }
        } else {
            (subsampling_x, subsampling_y) = (true, true);
        }
    } else {
        color_range = true;
        if !odd_profile {
            return Err(invalid("RGB needs profile 1 or 3"));
        }
        (subsampling_x, subsampling_y) = (false, false);
        if r.flag()? {
            return Err(invalid("reserved bit set in color_config"));
        }
    }
    Ok(ColorConfig {
        bit_depth,
        color_space,
        color_range,
        subsampling_x,
        subsampling_y,
    })
}

/// `frame_size()`.
fn frame_size(r: &mut BitReader) -> Result<(u32, u32)> {
    Ok((r.f(16)? + 1, r.f(16)? + 1))
}

/// `render_size()`, given the frame's own size.
fn render_size(r: &mut BitReader, frame: (u32, u32)) -> Result<(u32, u32)> {
    if r.flag()? { frame_size(r) } else { Ok(frame) }
}

fn loop_filter_params(r: &mut BitReader, carried: &mut Carried) -> Result<LoopFilter> {
    let mut lf = LoopFilter {
        level: r.f(6)? as u8,
        sharpness: r.f(3)? as u8,
        delta_enabled: r.flag()?,
        ..Default::default()
    };
    if lf.delta_enabled {
        lf.delta_update = r.flag()?;
        if lf.delta_update {
            for i in 0..4 {
                if r.flag()? {
                    lf.update_ref_delta |= 1 << i;
                    carried.loop_filter_ref_deltas[i] = su(r, 6)? as i8;
                }
            }
            for i in 0..2 {
                if r.flag()? {
                    lf.update_mode_delta |= 1 << i;
                    carried.loop_filter_mode_deltas[i] = su(r, 6)? as i8;
                }
            }
        }
    }
    lf.ref_deltas = carried.loop_filter_ref_deltas;
    lf.mode_deltas = carried.loop_filter_mode_deltas;
    Ok(lf)
}

/// `read_delta_q()`.
fn delta_q(r: &mut BitReader) -> Result<i8> {
    Ok(if r.flag()? { su(r, 4)? as i8 } else { 0 })
}

/// `read_prob()`.
fn prob(r: &mut BitReader) -> Result<u8> {
    Ok(if r.flag()? { r.f(8)? as u8 } else { 255 })
}

fn segmentation_params(r: &mut BitReader, carried: &mut Carried) -> Result<Segmentation> {
    let seg = &mut carried.segmentation;
    seg.update_map = false;
    seg.temporal_update = false;
    seg.update_data = false;
    seg.enabled = r.flag()?;
    if seg.enabled {
        seg.update_map = r.flag()?;
        if seg.update_map {
            for p in &mut seg.tree_probs {
                *p = prob(r)?;
            }
            seg.temporal_update = r.flag()?;
            for p in &mut seg.pred_probs {
                *p = if seg.temporal_update { prob(r)? } else { 255 };
            }
        }
        seg.update_data = r.flag()?;
        if seg.update_data {
            seg.abs_or_delta_update = r.flag()?;
            for i in 0..MAX_SEGMENTS {
                seg.feature_enabled[i] = 0;
                for (j, &(bits, signed)) in SEGMENTATION_FEATURE_BITS.iter().enumerate() {
                    let mut value = 0;
                    if r.flag()? {
                        seg.feature_enabled[i] |= 1 << j;
                        value = r.f(bits)? as i16;
                        if signed && r.flag()? {
                            value = -value;
                        }
                    }
                    seg.feature_data[i][j] = value;
                }
            }
        }
    }
    Ok(*seg)
}

/// `tile_info()`: the base-2 logarithms of the tile columns and rows.
fn tile_info(r: &mut BitReader, width: u32) -> Result<(u8, u8)> {
    let sb64_cols = width.div_ceil(8).div_ceil(8);
    let mut min_log2 = 0;
    while (64u32 << min_log2) < sb64_cols {
        min_log2 += 1;
    }
    let mut max_log2 = 1;
    while (sb64_cols >> max_log2) >= 4 {
        max_log2 += 1;
    }
    max_log2 -= 1;
    let mut cols_log2 = min_log2;
    while cols_log2 < max_log2 && r.flag()? {
        cols_log2 += 1;
    }
    let mut rows_log2 = r.f(1)?;
    if rows_log2 == 1 {
        rows_log2 += r.f(1)?;
    }
    Ok((cols_log2 as u8, rows_log2 as u8))
}

fn parse_header(
    frame: &[u8],
    refs: &[Option<RefSlot>; NUM_REF_FRAMES],
    carried: &mut Carried,
) -> std::result::Result<FrameHeader, Stop> {
    let mut r = BitReader::new(frame);
    read_header(&mut r, frame.len(), refs, carried).map_err(|stop| match stop {
        Stop::Error(e) => Stop::Error(truncated(e)),
        missing => missing,
    })
}

fn read_header(
    r: &mut BitReader,
    frame_len: usize,
    refs: &[Option<RefSlot>; NUM_REF_FRAMES],
    carried: &mut Carried,
) -> std::result::Result<FrameHeader, Stop> {
    let mut h = FrameHeader {
        profile: profile(r)?,
        ..Default::default()
    };
    h.show_existing_frame = r.flag()?;
    if h.show_existing_frame {
        h.frame_to_show_map_idx = r.f(3)? as u8;
        h.show_frame = true;
        h.header_bits = r.position();
        h.uncompressed_header_size = r.byte_position();
        return Ok(h);
    }
    h.key_frame = !r.flag()?;
    h.show_frame = r.flag()?;
    h.error_resilient_mode = r.flag()?;
    let size;
    if h.key_frame {
        frame_sync_code(r)?;
        carried.color = color_config(r, h.profile)?;
        size = frame_size(r)?;
        (h.render_width, h.render_height) = render_size(r, size)?;
        h.refresh_frame_flags = 0xff;
    } else {
        h.intra_only = !h.show_frame && r.flag()?;
        if !h.error_resilient_mode {
            h.reset_frame_context = r.f(2)? as u8;
        }
        if h.intra_only {
            frame_sync_code(r)?;
            carried.color = if h.profile > 0 {
                color_config(r, h.profile)?
            } else {
                ColorConfig {
                    bit_depth: 8,
                    color_space: COLOR_SPACE_BT_601,
                    color_range: false,
                    subsampling_x: true,
                    subsampling_y: true,
                }
            };
            h.refresh_frame_flags = r.f(8)? as u8;
            size = frame_size(r)?;
            (h.render_width, h.render_height) = render_size(r, size)?;
        } else {
            h.refresh_frame_flags = r.f(8)? as u8;
            let mut missing = 0u8;
            for i in 0..REFS_PER_FRAME {
                h.ref_frame_idx[i] = r.f(3)? as u8;
                if refs[h.ref_frame_idx[i] as usize].is_none() {
                    missing |= 1 << h.ref_frame_idx[i];
                }
                if r.flag()? {
                    h.ref_frame_sign_bias |= 2 << i;
                }
            }
            if missing != 0 {
                return Err(Stop::Missing(missing));
            }
            // `frame_size_with_refs()`.
            let mut found = None;
            for &idx in &h.ref_frame_idx {
                if r.flag()? {
                    let slot = refs[idx as usize].expect("checked above");
                    found = Some((slot.width, slot.height));
                    break;
                }
            }
            size = match found {
                Some(size) => size,
                None => frame_size(r)?,
            };
            (h.render_width, h.render_height) = render_size(r, size)?;
            h.allow_high_precision_mv = r.flag()?;
            h.interpolation_filter = if r.flag()? {
                InterpolationFilter::Switchable
            } else {
                // `literal_to_type`.
                match r.f(2)? {
                    0 => InterpolationFilter::EightTapSmooth,
                    1 => InterpolationFilter::EightTap,
                    2 => InterpolationFilter::EightTapSharp,
                    _ => InterpolationFilter::Bilinear,
                }
            };
        }
    }
    (h.width, h.height) = size;
    h.color = carried.color;
    if h.error_resilient_mode {
        h.frame_parallel_decoding_mode = true;
    } else {
        h.refresh_frame_context = r.flag()?;
        h.frame_parallel_decoding_mode = r.flag()?;
    }
    h.frame_context_idx = r.f(2)? as u8;
    if h.is_intra() || h.error_resilient_mode {
        carried.setup_past_independence();
    }
    h.loop_filter = loop_filter_params(r, carried)?;
    h.base_q_idx = r.f(8)? as u8;
    h.delta_q_y_dc = delta_q(r)?;
    h.delta_q_uv_dc = delta_q(r)?;
    h.delta_q_uv_ac = delta_q(r)?;
    h.segmentation = segmentation_params(r, carried)?;
    (h.tile_cols_log2, h.tile_rows_log2) = tile_info(r, h.width)?;
    h.compressed_header_size = r.f(16)? as usize;
    h.header_bits = r.position();
    h.uncompressed_header_size = r.byte_position();
    if h.compressed_header_size == 0 {
        return Err(invalid("compressed header is empty").into());
    }
    if h.uncompressed_header_size + h.compressed_header_size >= frame_len {
        return Err(invalid("frame ends before its tiles").into());
    }
    h.use_prev_frame_mvs =
        !h.is_intra() && !h.error_resilient_mode && carried.last == Some((h.width, h.height, true));
    Ok(h)
}
