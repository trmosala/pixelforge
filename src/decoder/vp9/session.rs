//! The VP9 Vulkan decode session: lazy stream-driven setup and per-frame
//! record/submit.
//!
//! One unit of input is one frame. A chunk that is a superframe holds
//! several: hidden frames, then the frame shown now, which may be a
//! `show_existing_frame` that decodes nothing and shows a picture a reference
//! slot holds. Each frame is parsed only once the one before it is committed,
//! since its header reads the state that frame leaves behind.

use ash::vk;
use ash::vk::native::{
    StdVideoDecodeVP9PictureInfo, StdVideoVP9ColorConfig, StdVideoVP9LoopFilter,
    StdVideoVP9Profile, StdVideoVP9Segmentation,
};
use tracing::debug;

use super::header::{
    FrameHeader, InterpolationFilter, NUM_REF_FRAMES, Parsed, REFS_PER_FRAME, Vp9Parser,
};
use super::superframe;
use crate::decoder::common::DecoderCommon;
use crate::decoder::driver::{CodecDecoder, Decoded};
use crate::decoder::pipeline::DECODE_PIPELINE_DEPTH;
use crate::decoder::plan::StreamNeeds;
use crate::decoder::profile::DecodeProfile;
use crate::decoder::record::{DecodeRecord, LinkParams, RecordCodec};
use crate::decoder::{DecodeConfig, Framing};
use crate::encoder::{BitDepth, ChromaFormat};
use crate::error::{PixelForgeError, Result};
use crate::vulkan::VideoContext;

/// The most DPB slots the VP9 decoder uses: the 8 reference frames, the frame
/// being decoded, and spare slots for frames held for output.
const MAX_DPB_SLOTS: u32 = 17;

/// VP9's part of a [`DecodeRecord`].
struct Vp9Record;

/// What the VP9 picture info points at.
struct Vp9Picture {
    std: StdVideoDecodeVP9PictureInfo,
    color: StdVideoVP9ColorConfig,
    loop_filter: StdVideoVP9LoopFilter,
    segmentation: StdVideoVP9Segmentation,
    /// The DPB slot of each of LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME, or
    /// -1.
    reference_name_slot_indices: [i32; REFS_PER_FRAME],
    /// Where the compressed header and the tiles start in the bitstream
    /// buffer, which holds the whole frame from offset 0.
    compressed_header_offset: u32,
    tiles_offset: u32,
}

impl Default for Vp9Picture {
    fn default() -> Self {
        // SAFETY: plain C data, for which all-zero is valid.
        unsafe { std::mem::zeroed() }
    }
}

impl RecordCodec for Vp9Record {
    // VP9 describes its references in the picture info alone.
    type RefStd = ();
    type DpbSlot = ();
    type Picture = Vp9Picture;
    type PictureInfo = vk::VideoDecodeVP9PictureInfoKHR<'static>;

    fn dpb_slot(_std: &'static ()) {}

    fn chain_dpb_slot(
        slot: vk::VideoReferenceSlotInfoKHR<'static>,
        _dpb: &'static mut (),
    ) -> vk::VideoReferenceSlotInfoKHR<'static> {
        slot
    }

    fn picture_info(
        picture: &'static mut Vp9Picture,
        _offsets: &'static [u32],
    ) -> Self::PictureInfo {
        picture.std.pColorConfig = &picture.color;
        picture.std.pLoopFilter = &picture.loop_filter;
        picture.std.pSegmentation = &picture.segmentation;
        let picture: &'static Vp9Picture = picture;
        vk::VideoDecodeVP9PictureInfoKHR::default()
            .std_picture_info(&picture.std)
            .reference_name_slot_indices(picture.reference_name_slot_indices)
            .uncompressed_header_offset(0)
            .compressed_header_offset(picture.compressed_header_offset)
            .tiles_offset(picture.tiles_offset)
    }
}

/// What a session is built for. A key frame that changes any of it gets a
/// new session. The colour labels are not part of it: an intra-only frame of
/// profile 0 always carries BT.601.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StreamShape {
    profile: u8,
    width: u32,
    height: u32,
    bit_depth: u8,
    subsampling: (bool, bool),
}

/// VP9 decoder.
///
/// Owns only what is specific to VP9: the header parser with its reference
/// state. Everything Vulkan lives in [`DecoderCommon`].
pub(crate) struct Vp9Decoder {
    common: DecoderCommon,

    /// How many DPB slots to reserve beyond the stream's needs, so the caller
    /// can hold decoded frames while decoding continues.
    output_depth: usize,

    parser: Vp9Parser,
    /// What the current session was built for.
    active: Option<StreamShape>,
    /// DPB slots in the current session.
    slot_count: usize,

    /// Shown frames since the last key frame, which is the display order: VP9
    /// shows frames in the order the stream gives them.
    shown_since_key: i32,

    /// What each pipeline slot's decode command was recorded from, indexed like
    /// the pipeline's slots.
    records: Box<[DecodeRecord<Vp9Record>]>,
}

impl Vp9Decoder {
    pub(crate) fn create(context: VideoContext, config: &DecodeConfig) -> Result<Self> {
        if config.framing != Framing::FrameAligned {
            return Err(PixelForgeError::InvalidInput(
                "VP9 decode: VP9 has no byte-stream format; feed whole container chunks"
                    .to_string(),
            ));
        }
        Ok(Self {
            common: DecoderCommon::new(context, config.consumer_queue_family)?,
            output_depth: config.output_depth,
            parser: Vp9Parser::new(),
            active: None,
            slot_count: 0,
            shown_since_key: 0,
            records: (0..DECODE_PIPELINE_DEPTH)
                .map(|_| DecodeRecord::new(Vp9Picture::default()))
                .collect(),
        })
    }

    /// The decode profile for a frame: profile 0, which is 8-bit 4:2:0, or
    /// profile 2, which is 4:2:0 at 10 or 12 bits.
    ///
    /// Profiles 1 and 3 are valid VP9 this decoder does not implement.
    fn profile_for(header: &FrameHeader) -> Result<(DecodeProfile, ChromaFormat, BitDepth)> {
        let color = &header.color;
        let bit_depth = match (header.profile, color.bit_depth) {
            (0, 8) => Some(BitDepth::Eight),
            (2, 10) => Some(BitDepth::Ten),
            (2, 12) => Some(BitDepth::Twelve),
            _ => None,
        };
        let Some(bit_depth) = bit_depth.filter(|_| color.subsampling_x && color.subsampling_y)
        else {
            return Err(PixelForgeError::Unsupported(format!(
                "VP9 decode: profile {} ({}-bit, chroma subsampling {}x{}) is not implemented; \
                 profile 0 (8-bit 4:2:0) and profile 2 (10- and 12-bit 4:2:0) are",
                header.profile,
                color.bit_depth,
                1 + color.subsampling_x as u8,
                1 + color.subsampling_y as u8
            )));
        };
        let profile = DecodeProfile::vp9(
            header.profile as StdVideoVP9Profile,
            ChromaFormat::Yuv420,
            bit_depth,
        );
        Ok((profile, ChromaFormat::Yuv420, bit_depth))
    }

    /// Create (or recreate) the Vulkan session for a key frame, and check
    /// that any other frame fits the session there is.
    fn activate(&mut self, header: &FrameHeader) -> Result<()> {
        let shape = StreamShape {
            profile: header.profile,
            width: header.width,
            height: header.height,
            bit_depth: header.color.bit_depth,
            subsampling: (header.color.subsampling_x, header.color.subsampling_y),
        };
        if self.common.session.is_some() && self.active == Some(shape) {
            return Ok(());
        }
        let (profile, chroma_format, bit_depth) = Self::profile_for(header)?;
        if !header.key_frame {
            // Its references are pictures of the session's size, which the
            // driver would have to scale.
            return Err(PixelForgeError::Unsupported(format!(
                "VP9 decode: a {}x{} frame that is not a key frame follows frames of another \
                 size or format; reference scaling is not implemented",
                header.width, header.height
            )));
        }

        let needs = StreamNeeds {
            codec: "VP9",
            width: header.width,
            height: header.height,
            chroma_format,
            bit_depth,
            references: NUM_REF_FRAMES as u32,
            active_references: REFS_PER_FRAME as u32,
            slot_limit: MAX_DPB_SLOTS,
            // Frames are shown in the order the stream gives them.
            reorder_depth: 0,
            output_depth: self.output_depth,
            film_grain: false,
        };
        let mut vp9_caps = vk::VideoDecodeVP9CapabilitiesKHR::default();
        let plan = self
            .common
            .plan_session(profile.info(), &mut vp9_caps, &needs)?;
        if !plan.coincide {
            // A frame shown again by `show_existing_frame` is read from its DPB
            // slot, which only a coincident DPB hands out.
            return Err(PixelForgeError::NoSuitableDevice(
                "VP9 decode: needs a device whose DPB and output images coincide".to_string(),
            ));
        }
        self.slot_count = plan.slot_count;
        // VP9 has no session parameters: everything is in the picture info.
        self.common.create_session(&plan, profile, |_, _| {
            Ok(vk::VideoSessionParametersKHR::null())
        })?;
        self.active = Some(shape);
        Ok(())
    }

    /// Decode (or show) one frame and commit it to the reference state.
    fn decode_frame(&mut self, frame: &[u8], pts: u64) -> Result<Decoded> {
        let header = match self.parser.parse(frame)? {
            Parsed::Frame(header) => header,
            Parsed::MissingReferences(slots) => {
                return Ok(Decoded::NeedsKeyframe(format!(
                    "frame references empty slots (mask {slots:#04x})"
                )));
            }
        };

        if header.show_existing_frame {
            let shown = self.parser.refs()[header.frame_to_show_map_idx as usize];
            let Some((shown, slot)) = shown.and_then(|s| Some((s, s.dpb_slot?))) else {
                return Ok(Decoded::NeedsKeyframe(
                    "show_existing_frame of a slot with no picture".to_string(),
                ));
            };
            if shown.key_frame {
                self.shown_since_key = 0;
            }
            let mut picture = self.common.decoded_picture(
                slot,
                shown.width,
                shown.height,
                pts,
                self.shown_since_key,
                shown.key_frame,
            );
            picture.vp9_color = Some(labels(&shown.color));
            self.shown_since_key += 1;
            return Ok(Decoded::Shown(picture));
        }

        // An intra-only frame parses without references, but only a key frame
        // resets everything a decode reads.
        if self.common.session.as_ref().is_none_or(|s| s.needs_reset) && !header.key_frame {
            return Ok(Decoded::NeedsKeyframe(
                "no key frame decoded yet".to_string(),
            ));
        }
        self.activate(&header)?;

        let slot = self.allocate_slot()?;
        self.common.begin_decode_commands()?;
        // The driver reads the frame whole: both headers and the tiles.
        let (buffer_range, _) = self.common.stage_slices(&[frame], &[])?;
        self.common.record_barriers(slot);
        self.record_decode(&header, slot, buffer_range);
        self.common.submit_decode()?;

        let shown_key = header.key_frame && header.show_frame;
        if shown_key {
            self.shown_since_key = 0;
        }
        let mut picture = self.common.decoded_picture(
            slot,
            header.width,
            header.height,
            pts,
            self.shown_since_key,
            shown_key,
        );
        picture.vp9_color = Some(labels(&header.color));
        self.parser.commit(slot);
        if !header.show_frame {
            return Ok(Decoded::Hidden);
        }
        self.shown_since_key += 1;
        Ok(Decoded::Shown(picture))
    }

    /// A DPB slot no reference frame holds and no caller's frame pins.
    fn allocate_slot(&self) -> Result<u8> {
        loop {
            let pins = &self.common.session()?.slot_pins;
            if let Some(slot) = (0..self.slot_count as u8)
                .find(|&s| !self.parser.dpb_slot_in_use(s) && !pins.is_pinned(s))
            {
                return Ok(slot);
            }
            if !pins.any_pinned() {
                return Err(PixelForgeError::InvalidInput(
                    "VP9 decode: no free DPB slot".to_string(),
                ));
            }
            pins.wait_for_release();
        }
    }

    /// Fill and link this pipeline slot's record, and record the coding
    /// commands from it.
    fn record_decode(&mut self, header: &FrameHeader, slot: u8, buffer_range: u64) {
        let active = self.common.session.as_ref().expect("active");
        let refs = self.parser.refs();
        let record = &mut self.records[self.common.pipeline.current_index()];
        record.reset(&[]);

        // Every picture the frame references, once each: several reference
        // names can point at the same picture.
        let mut names = [-1i32; REFS_PER_FRAME];
        if !header.is_intra() {
            let mut pushed = [false; MAX_DPB_SLOTS as usize];
            for (name, &idx) in names.iter_mut().zip(&header.ref_frame_idx) {
                let Some(r) = refs[idx as usize] else {
                    continue;
                };
                let Some(dpb_slot) = r.dpb_slot else { continue };
                *name = dpb_slot as i32;
                if std::mem::replace(&mut pushed[dpb_slot as usize], true) {
                    continue;
                }
                record.push_reference(
                    dpb_slot,
                    active.dpb_entry(dpb_slot).2,
                    Some(vk::Extent2D {
                        width: r.width,
                        height: r.height,
                    }),
                    (),
                );
            }
        }

        let picture = record.picture_mut();
        *picture = std_picture(header);
        picture.reference_name_slot_indices = names;
        picture.compressed_header_offset = header.uncompressed_header_size as u32;
        picture.tiles_offset =
            (header.uncompressed_header_size + header.compressed_header_size) as u32;

        record.link(&LinkParams {
            extent: vk::Extent2D {
                width: header.width,
                height: header.height,
            },
            session: active.session,
            session_params: active.session_params,
            bitstream: self.common.bitstream_buffer(),
            bitstream_range: buffer_range,
            setup_slot: slot,
            setup_view: active.dpb_entry(slot).2,
            output_view: active.output_image.map(|(_, _, view)| view),
            setup_std: (),
        });
        self.common.record_coding(record);
    }
}

fn labels(color: &super::header::ColorConfig) -> crate::decoder::Vp9Color {
    crate::decoder::Vp9Color {
        color_space: color.color_space,
        full_range: color.color_range,
    }
}

/// The Std structures for a frame, less the pointers between them and the
/// offsets, which the record fills in.
fn std_picture(h: &FrameHeader) -> Vp9Picture {
    let mut p = Vp9Picture::default();

    p.color.flags.set_color_range(h.color.color_range as u32);
    p.color.BitDepth = h.color.bit_depth;
    p.color.subsampling_x = h.color.subsampling_x as u8;
    p.color.subsampling_y = h.color.subsampling_y as u8;
    p.color.color_space = h.color.color_space as u32;

    let lf = &h.loop_filter;
    p.loop_filter
        .flags
        .set_loop_filter_delta_enabled(lf.delta_enabled as u32);
    p.loop_filter
        .flags
        .set_loop_filter_delta_update(lf.delta_update as u32);
    p.loop_filter.loop_filter_level = lf.level;
    p.loop_filter.loop_filter_sharpness = lf.sharpness;
    p.loop_filter.update_ref_delta = lf.update_ref_delta;
    p.loop_filter.loop_filter_ref_deltas = lf.ref_deltas;
    p.loop_filter.update_mode_delta = lf.update_mode_delta;
    p.loop_filter.loop_filter_mode_deltas = lf.mode_deltas;

    let seg = &h.segmentation;
    let f = &mut p.segmentation.flags;
    f.set_segmentation_update_map(seg.update_map as u32);
    f.set_segmentation_temporal_update(seg.temporal_update as u32);
    f.set_segmentation_update_data(seg.update_data as u32);
    f.set_segmentation_abs_or_delta_update(seg.abs_or_delta_update as u32);
    p.segmentation.segmentation_tree_probs = seg.tree_probs;
    p.segmentation.segmentation_pred_prob = seg.pred_probs;
    p.segmentation.FeatureEnabled = seg.feature_enabled;
    p.segmentation.FeatureData = seg.feature_data;

    let f = &mut p.std.flags;
    f.set_error_resilient_mode(h.error_resilient_mode as u32);
    f.set_intra_only(h.intra_only as u32);
    f.set_allow_high_precision_mv(h.allow_high_precision_mv as u32);
    f.set_refresh_frame_context(h.refresh_frame_context as u32);
    f.set_frame_parallel_decoding_mode(h.frame_parallel_decoding_mode as u32);
    f.set_segmentation_enabled(seg.enabled as u32);
    f.set_show_frame(h.show_frame as u32);
    f.set_UsePrevFrameMvs(h.use_prev_frame_mvs as u32);
    p.std.profile = h.profile as StdVideoVP9Profile;
    p.std.frame_type = !h.key_frame as u32;
    p.std.frame_context_idx = h.frame_context_idx;
    p.std.reset_frame_context = h.reset_frame_context;
    p.std.refresh_frame_flags = h.refresh_frame_flags;
    p.std.ref_frame_sign_bias_mask = h.ref_frame_sign_bias;
    use ash::vk::native;
    p.std.interpolation_filter = match h.interpolation_filter {
        InterpolationFilter::EightTap => {
            native::StdVideoVP9InterpolationFilter_STD_VIDEO_VP9_INTERPOLATION_FILTER_EIGHTTAP
        }
        InterpolationFilter::EightTapSmooth => {
            native::StdVideoVP9InterpolationFilter_STD_VIDEO_VP9_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH
        }
        InterpolationFilter::EightTapSharp => {
            native::StdVideoVP9InterpolationFilter_STD_VIDEO_VP9_INTERPOLATION_FILTER_EIGHTTAP_SHARP
        }
        InterpolationFilter::Bilinear => {
            native::StdVideoVP9InterpolationFilter_STD_VIDEO_VP9_INTERPOLATION_FILTER_BILINEAR
        }
        InterpolationFilter::Switchable => {
            native::StdVideoVP9InterpolationFilter_STD_VIDEO_VP9_INTERPOLATION_FILTER_SWITCHABLE
        }
    };
    p.std.base_q_idx = h.base_q_idx;
    p.std.delta_q_y_dc = h.delta_q_y_dc;
    p.std.delta_q_uv_dc = h.delta_q_uv_dc;
    p.std.delta_q_uv_ac = h.delta_q_uv_ac;
    p.std.tile_cols_log2 = h.tile_cols_log2;
    p.std.tile_rows_log2 = h.tile_rows_log2;
    p
}

impl CodecDecoder for Vp9Decoder {
    type Unit<'a> = &'a [u8];

    const NAME: &'static str = "VP9";

    fn common(&self) -> &DecoderCommon {
        &self.common
    }

    fn common_mut(&mut self) -> &mut DecoderCommon {
        &mut self.common
    }

    fn reset(&mut self) {
        self.parser.reset();
        self.shown_since_key = 0;
    }

    /// Never asked: byte-stream framing is refused at creation.
    fn complete_prefix(buffer: &[u8]) -> usize {
        buffer.len()
    }

    fn split_units<'a>(&mut self, data: &'a [u8]) -> Result<(Vec<&'a [u8]>, Option<String>)> {
        Ok((superframe::frames(data)?, None))
    }

    /// The parser tracks which reference slots hold what and reports a frame
    /// it cannot decode, so every frame is offered.
    fn is_keyframe(_unit: &&[u8]) -> bool {
        true
    }

    fn decode_unit(&mut self, unit: &&[u8], pts: u64) -> Result<Decoded> {
        let outcome = self.decode_frame(unit, pts)?;
        if let Decoded::NeedsKeyframe(reason) = &outcome {
            debug!("VP9 decode: {reason}");
        }
        Ok(outcome)
    }

    fn reorder_depth(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::vp9::stream_tests::ivf_chunks;

    /// The Std structures of every frame of a stream, as the decoder builds
    /// them.
    fn std_pictures(stream: &[u8]) -> Vec<(FrameHeader, Vp9Picture)> {
        let mut parser = Vp9Parser::new();
        let mut out = Vec::new();
        for chunk in ivf_chunks(stream) {
            for frame in superframe::frames(chunk).unwrap() {
                let Parsed::Frame(header) = parser.parse(frame).unwrap() else {
                    panic!("missing references");
                };
                parser.commit(0);
                if !header.show_existing_frame {
                    out.push((*header.clone(), std_picture(&header)));
                }
            }
        }
        out
    }

    #[test]
    fn the_std_structures_carry_the_parsed_header_and_the_inherited_state() {
        let stream = include_bytes!("../../../tests/data/vp9/realtime.ivf");
        let pictures = std_pictures(stream);
        let mut inherited = 0;
        for (h, p) in &pictures {
            assert_eq!(p.std.frame_type, !h.key_frame as u32);
            assert_eq!(p.std.flags.show_frame(), h.show_frame as u32);
            assert_eq!(p.std.flags.UsePrevFrameMvs(), h.use_prev_frame_mvs as u32);
            assert_eq!(p.std.refresh_frame_flags, h.refresh_frame_flags);
            assert_eq!(p.std.base_q_idx, h.base_q_idx);
            assert_eq!(p.loop_filter.loop_filter_level, h.loop_filter.level);
            assert_eq!(p.segmentation.FeatureData, h.segmentation.feature_data);
            assert_eq!(p.color.BitDepth, 8);
            assert_eq!((p.color.subsampling_x, p.color.subsampling_y), (1, 1));
            // A frame that codes no delta still carries the ones in effect:
            // the key frame's, which are the defaults.
            if !h.loop_filter.delta_update {
                assert_eq!(p.loop_filter.loop_filter_ref_deltas, [1, 0, -1, -1]);
                assert_eq!(p.loop_filter.update_ref_delta, 0);
                inherited += 1;
            }
        }
        assert!(inherited > 0, "no frame inherited loop filter deltas");
    }

    #[test]
    fn profiles_1_and_3_are_unsupported_not_invalid() {
        for stream in [
            include_bytes!("../../../tests/data/vp9/profile1.ivf").as_slice(),
            include_bytes!("../../../tests/data/vp9/profile3.ivf").as_slice(),
        ] {
            let (header, _) = &std_pictures(stream)[0];
            assert!(matches!(
                Vp9Decoder::profile_for(header),
                Err(PixelForgeError::Unsupported(_))
            ));
        }
    }

    /// Profile 0 is 8-bit and profile 2 is 10- or 12-bit, each with its own
    /// decode profile, and the Std colour configuration carries the depth.
    #[test]
    fn profiles_0_and_2_decode_at_their_own_depth() {
        for (stream, profile, depth, number, bits) in [
            (
                include_bytes!("../../../tests/data/vp9/altref.ivf").as_slice(),
                0,
                BitDepth::Eight,
                8,
                vk::VideoComponentBitDepthFlagsKHR::TYPE_8,
            ),
            (
                include_bytes!("../../../tests/data/vp9/p2_10_multiarf.ivf").as_slice(),
                2,
                BitDepth::Ten,
                10,
                vk::VideoComponentBitDepthFlagsKHR::TYPE_10,
            ),
            (
                include_bytes!("../../../tests/data/vp9/p2_12_multiarf.ivf").as_slice(),
                2,
                BitDepth::Twelve,
                12,
                vk::VideoComponentBitDepthFlagsKHR::TYPE_12,
            ),
        ] {
            for (header, picture) in &std_pictures(stream) {
                let (decode, chroma, found) = Vp9Decoder::profile_for(header).unwrap();
                assert_eq!((chroma, found), (ChromaFormat::Yuv420, depth));
                let info = decode.info();
                assert_eq!((info.luma_bit_depth, info.chroma_bit_depth), (bits, bits));
                assert_eq!(picture.std.profile, profile);
                assert_eq!(picture.color.BitDepth, number);
            }
        }
    }
}
