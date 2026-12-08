//! What a stream says of itself in its own headers, read without a device.
//!
//! A caller that has to choose a decoder, or to check a container's labels
//! against the bitstream, needs the profile, the picture layout and the colour
//! labels before anything is decoded. The parsers that feed the decoders read
//! all of it already.

use super::{av1, bitreader::BitReader, h264, h265, vp9};
use crate::encoder::Codec;
use crate::error::{PixelForgeError, Result};

/// A stream's description of its pictures, from the parameter sets or headers
/// of its first coded frame. Nothing here is a default: an `Option` that is
/// `None` is a label the stream does not carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamDescription {
    /// The codec's own profile number: `profile_idc` (H.264),
    /// `general_profile_idc` (H.265), `seq_profile` (AV1), `profile` (VP9).
    pub profile: u8,
    /// H.264 `constraint_set0_flag` to `constraint_set5_flag`, the first in
    /// bit 7. Zero for the other codecs.
    pub constraint_flags: u8,
    /// The displayed size: after the cropping or conformance window of H.264
    /// and H.265, the largest frame of an AV1 sequence, the first frame of a
    /// VP9 stream.
    pub width: u32,
    pub height: u32,
    /// log2 of the horizontal and the vertical chroma subsampling, or `None`
    /// for a monochrome stream.
    pub chroma_shift: Option<(u8, u8)>,
    pub bit_depth: u8,
    /// Colour primaries, transfer characteristics and matrix coefficients as
    /// ITU-T H.273 codes, where the stream writes them. VP9 writes none: see
    /// `vp9_color_space`.
    pub colour: Option<[u8; 3]>,
    /// Full range when set, where the stream says which.
    pub full_range: Option<bool>,
    /// VP9 `color_space`, as [`Vp9Color::color_space`](super::Vp9Color).
    pub vp9_color_space: Option<u8>,
    /// Where chroma sits: `chroma_sample_loc_type_top_field` (H.264, H.265) or
    /// `chroma_sample_position` (AV1), as coded.
    pub chroma_location: Option<u8>,
    /// The sample aspect ratio, horizontal then vertical, where the stream
    /// states one.
    pub sample_aspect: Option<(u32, u32)>,
    /// Frames per second as a fraction, from the stream's timing information:
    /// `time_scale / (2 * num_units_in_tick)` for H.264, a field being half a
    /// frame, `vui_time_scale / vui_num_units_in_tick` for H.265, and
    /// `time_scale / (num_units_in_display_tick * ticks per picture)` for an
    /// AV1 sequence with equal picture intervals.
    pub frame_rate: Option<(u32, u32)>,
    /// The stream may code fields: H.264 without `frame_mbs_only_flag`, H.265
    /// with `field_seq_flag`.
    pub interlaced: bool,
    /// The sequence parameter set carries VUI parameters (H.264, H.265).
    pub vui: bool,
    /// H.265: the extensions the active parameter sets carry and this crate's
    /// decoder does not implement, which is why it returns `Unsupported` for
    /// the stream: screen content or multi-layer in the sequence set,
    /// multi-layer, 3D or screen content in the picture set of the first
    /// picture. `None` when they carry none, and for the other codecs.
    pub unsupported_extension: Option<&'static str>,
}

fn invalid(what: &str) -> PixelForgeError {
    PixelForgeError::InvalidInput(format!("Stream description: {what}"))
}

/// Table E-1 of H.264 and H.265: the sample aspect ratio of an
/// `aspect_ratio_idc`, or the explicit one for 255.
fn sample_aspect(idc: u8, width: u16, height: u16) -> Option<(u32, u32)> {
    const TABLE: [(u32, u32); 16] = [
        (1, 1),
        (12, 11),
        (10, 11),
        (16, 11),
        (40, 33),
        (24, 11),
        (20, 11),
        (32, 11),
        (80, 33),
        (18, 11),
        (15, 11),
        (64, 33),
        (160, 99),
        (4, 3),
        (3, 2),
        (2, 1),
    ];
    match idc {
        255 if width != 0 && height != 0 => Some((width.into(), height.into())),
        1..=16 => Some(TABLE[usize::from(idc) - 1]),
        _ => None,
    }
}

fn chroma_shift(chroma_format_idc: u8) -> Option<(u8, u8)> {
    match chroma_format_idc {
        0 => None,
        1 => Some((1, 1)),
        2 => Some((1, 0)),
        _ => Some((0, 0)),
    }
}

/// Describe a stream from its first coded frame, framed as
/// [`Decoder::decode`](super::Decoder::decode) takes it: an Annex B access
/// unit that carries its sequence parameter set (H.264, H.265), a temporal
/// unit that carries a sequence header (AV1), or a key frame (VP9).
///
/// For H.264 and H.265 the sequence parameter set described is the one the
/// first picture uses: the data's parameter sets are taken in order, a later
/// one replacing an earlier one with its ID, up to the first slice, whose
/// picture parameter set names it. Data without a slice, such as the parameter
/// sets of a configuration record alone, is described by its first sequence
/// parameter set. For AV1 it is the first sequence header.
///
/// Fails with [`InvalidInput`](PixelForgeError::InvalidInput) when the data
/// holds no such header, holds one that does not parse or whose sizes are out
/// of range, or has a first slice that names a parameter set it does not hold.
pub fn describe_stream(codec: Codec, data: &[u8]) -> Result<StreamDescription> {
    match codec {
        Codec::H264 => {
            use h264::parser::NalType;
            let (mut sets, mut pictures) = (Vec::<h264::parser::Sps>::new(), Vec::new());
            let mut active = None;
            for nal in h264::parser::iter_nal_units(data) {
                let mut r = BitReader::new(nal.payload());
                match nal.nal_type {
                    NalType::Sps => {
                        let sps = h264::parser::parse_sps(nal.payload())?;
                        sets.retain(|other| other.sps_id != sps.sps_id);
                        sets.push(sps);
                    }
                    NalType::Pps => {
                        let ids = (r.ue()?, r.ue()?);
                        pictures.retain(|&(id, _)| id != ids.0);
                        pictures.push(ids);
                    }
                    kind if kind.is_slice() => {
                        // first_mb_in_slice and slice_type come first.
                        let (_, _, id) = (r.ue()?, r.ue()?, r.ue()?);
                        active = Some(
                            pictures
                                .iter()
                                .find(|&&(picture, _)| picture == id)
                                .and_then(|&(_, sequence)| {
                                    sets.iter().position(|sps| u32::from(sps.sps_id) == sequence)
                                })
                                .ok_or_else(|| invalid("the first H.264 slice names a parameter set the data lacks"))?,
                        );
                        break;
                    }
                    _ => {}
                }
            }
            if sets.is_empty() {
                return Err(invalid("no H.264 sequence parameter set"));
            }
            let sps = sets.swap_remove(active.unwrap_or(0));
            // Sizes a level allows, so that no arithmetic on them overflows.
            if sps.pic_width_in_mbs_minus1 >= 1 << 12
                || sps.pic_height_in_map_units_minus1 >= 1 << 12
                || sps.bit_depth_luma_minus8 > 6
                || [
                    sps.frame_crop_left_offset,
                    sps.frame_crop_right_offset,
                    sps.frame_crop_top_offset,
                    sps.frame_crop_bottom_offset,
                ]
                .iter()
                .any(|&offset| offset >= 1 << 16)
            {
                return Err(invalid(
                    "H.264 picture size, cropping or depth out of range",
                ));
            }
            let (width, height) = sps.display_dimensions();
            Ok(StreamDescription {
                profile: sps.profile_idc,
                constraint_flags: sps.constraint_set_flags,
                width,
                height,
                chroma_shift: chroma_shift(sps.chroma_format_idc),
                bit_depth: sps.bit_depth_luma_minus8 + 8,
                colour: sps.vui.colour,
                full_range: sps.vui.video_full_range_flag,
                vp9_color_space: None,
                chroma_location: sps
                    .vui
                    .chroma_sample_loc_type
                    .and_then(|location| u8::try_from(location).ok()),
                sample_aspect: sps
                    .vui
                    .aspect_ratio
                    .and_then(|(idc, width, height)| sample_aspect(idc, width, height)),
                frame_rate: sps
                    .vui
                    .timing
                    .filter(|&(units, scale)| units != 0 && scale != 0)
                    .and_then(|(units, scale)| Some((scale, units.checked_mul(2)?))),
                interlaced: !sps.frame_mbs_only_flag,
                vui: sps.vui.present,
                unsupported_extension: None,
            })
        }
        Codec::H265 => {
            use h265::parser::{NalType, Reader};
            let (mut sets, mut pictures) = (Vec::<h265::sps::Sps>::new(), Vec::new());
            let mut active = None;
            for nal in h265::parser::iter_nal_units(data) {
                let mut r = Reader::new(nal.payload());
                match nal.nal_type() {
                    NalType::Sps => {
                        let sps = h265::sps::parse_sps(nal.payload())?;
                        sets.retain(|other| {
                            other.sps_seq_parameter_set_id != sps.sps_seq_parameter_set_id
                        });
                        sets.push(sps);
                    }
                    NalType::Pps => {
                        let ids = (r.ue()?, r.ue()?);
                        // A set this cannot read in full is the decoder's to refuse.
                        let extension = h265::pps::parse_pps(nal.payload())
                            .ok()
                            .and_then(|pps| pps.unsupported_extension());
                        pictures.retain(|&(id, _, _)| id != ids.0);
                        pictures.push((ids.0, ids.1, extension));
                    }
                    kind if kind.is_vcl() => {
                        // first_slice_segment_in_pic_flag, then
                        // no_output_of_prior_pics_flag of an IRAP picture.
                        r.skip(1 + u32::from(kind.is_irap()))?;
                        let id = r.ue()?;
                        active = Some(
                            pictures
                                .iter()
                                .find(|&&(picture, _, _)| picture == id)
                                .and_then(|&(_, sequence, extension)| {
                                    let at = sets.iter().position(|sps| {
                                        u32::from(sps.sps_seq_parameter_set_id) == sequence
                                    })?;
                                    Some((at, extension))
                                })
                                .ok_or_else(|| invalid("the first H.265 slice names a parameter set the data lacks"))?,
                        );
                        break;
                    }
                    _ => {}
                }
            }
            if sets.is_empty() {
                return Err(invalid("no H.265 sequence parameter set"));
            }
            // Parameter sets alone are described by the first sequence set.
            let (at, picture_extension) = active.unwrap_or((0, None));
            let sps = sets.swap_remove(at);
            let shift = chroma_shift(sps.chroma_format_idc);
            // Conformance window offsets count chroma samples.
            let (unit_x, unit_y) = shift.map_or((1, 1), |(x, y)| (1 << x, 1 << y));
            let crop = |size: u32, unit: u32, a: u32, b: u32| {
                size.saturating_sub(unit.saturating_mul(a.saturating_add(b)))
            };
            let vui = sps.vui.as_ref();
            Ok(StreamDescription {
                profile: sps.profile_tier_level.general_profile_idc,
                constraint_flags: 0,
                width: crop(
                    sps.pic_width_in_luma_samples,
                    unit_x,
                    sps.conf_win_left_offset,
                    sps.conf_win_right_offset,
                ),
                height: crop(
                    sps.pic_height_in_luma_samples,
                    unit_y,
                    sps.conf_win_top_offset,
                    sps.conf_win_bottom_offset,
                ),
                chroma_shift: shift,
                bit_depth: sps.bit_depth_luma_minus8.saturating_add(8),
                colour: vui
                    .filter(|vui| vui.colour_description_present_flag)
                    .map(|vui| {
                        [
                            vui.colour_primaries,
                            vui.transfer_characteristics,
                            vui.matrix_coeffs,
                        ]
                    }),
                full_range: vui
                    .filter(|vui| vui.video_signal_type_present_flag)
                    .map(|vui| vui.video_full_range_flag),
                vp9_color_space: None,
                chroma_location: vui
                    .filter(|vui| vui.chroma_loc_info_present_flag)
                    .map(|vui| vui.chroma_sample_loc_type_top_field),
                sample_aspect: vui
                    .filter(|vui| vui.aspect_ratio_info_present_flag)
                    .and_then(|vui| {
                        sample_aspect(vui.aspect_ratio_idc, vui.sar_width, vui.sar_height)
                    }),
                frame_rate: vui
                    .filter(|vui| {
                        vui.vui_timing_info_present_flag
                            && vui.vui_num_units_in_tick != 0
                            && vui.vui_time_scale != 0
                    })
                    .map(|vui| (vui.vui_time_scale, vui.vui_num_units_in_tick)),
                interlaced: vui.is_some_and(|vui| vui.field_seq_flag),
                vui: vui.is_some(),
                unsupported_extension: sps.unsupported_extension().or(picture_extension),
            })
        }
        Codec::AV1 => {
            let mut header = None;
            for obu in av1::obu::iter_obus(data) {
                let obu = obu?;
                if obu.header.obu_type == av1::obu::ObuType::SequenceHeader {
                    header = Some(av1::sequence::parse_sequence_header(obu.payload)?);
                    break;
                }
            }
            let header = header.ok_or_else(|| invalid("no AV1 sequence header"))?;
            let colour = &header.color_config;
            Ok(StreamDescription {
                profile: header.seq_profile,
                constraint_flags: 0,
                width: header.max_frame_width(),
                height: header.max_frame_height(),
                chroma_shift: (!colour.mono_chrome)
                    .then_some((colour.subsampling_x.into(), colour.subsampling_y.into())),
                bit_depth: colour.bit_depth,
                colour: colour.color_description_present_flag.then_some([
                    colour.color_primaries,
                    colour.transfer_characteristics,
                    colour.matrix_coefficients,
                ]),
                full_range: Some(colour.color_range),
                vp9_color_space: None,
                chroma_location: Some(colour.chroma_sample_position),
                sample_aspect: None,
                frame_rate: header
                    .timing_info
                    .as_ref()
                    .filter(|timing| timing.equal_picture_interval && timing.time_scale != 0)
                    .and_then(|timing| {
                        let ticks = timing.num_ticks_per_picture_minus_1.checked_add(1)?;
                        let units = timing.num_units_in_display_tick.checked_mul(ticks)?;
                        (units != 0).then_some((timing.time_scale, units))
                    }),
                interlaced: false,
                vui: false,
                unsupported_extension: None,
            })
        }
        Codec::VP9 => {
            let frames = vp9::superframe::frames(data)?;
            let first = frames.first().ok_or_else(|| invalid("no VP9 frame"))?;
            let vp9::header::Parsed::Frame(header) = vp9::header::Vp9Parser::new().parse(first)?
            else {
                return Err(invalid("the first VP9 frame is not a key frame"));
            };
            if !header.key_frame {
                return Err(invalid("the first VP9 frame is not a key frame"));
            }
            Ok(StreamDescription {
                profile: header.profile,
                constraint_flags: 0,
                width: header.width,
                height: header.height,
                chroma_shift: Some((
                    header.color.subsampling_x.into(),
                    header.color.subsampling_y.into(),
                )),
                bit_depth: header.color.bit_depth,
                colour: None,
                full_range: Some(header.color.color_range),
                vp9_color_space: Some(header.color.color_space),
                chroma_location: None,
                sample_aspect: None,
                frame_rate: None,
                interlaced: false,
                vui: false,
                unsupported_extension: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first frame of an IVF file: a 32-byte header, then each frame after
    /// its 4-byte size and 8-byte timestamp.
    fn ivf_first(file: &[u8]) -> &[u8] {
        let size = u32::from_le_bytes(file[32..36].try_into().unwrap()) as usize;
        &file[44..44 + size]
    }

    macro_rules! stream {
        ($name:literal) => {
            include_bytes!(concat!("../../tests/data/", $name)).as_slice()
        };
    }

    #[test]
    fn streams_are_described_as_ffprobe_reports_them() {
        // Profile, size, chroma shift and depth of each, as `ffprobe` gives them.
        type Case = (Codec, &'static [u8], u8, (u32, u32), Option<(u8, u8)>, u8);
        let cases: [Case; 9] = [
            (
                Codec::H264,
                stream!("bframes.264"),
                100,
                (320, 240),
                Some((1, 1)),
                8,
            ),
            (
                Codec::H264,
                stream!("base.264"),
                66,
                (320, 240),
                Some((1, 1)),
                8,
            ),
            (
                Codec::H265,
                stream!("main10.265"),
                2,
                (172, 140),
                Some((1, 1)),
                10,
            ),
            (
                Codec::H265,
                stream!("rext422_10.265"),
                4,
                (176, 144),
                Some((1, 0)),
                10,
            ),
            (
                Codec::H265,
                stream!("rext444_12.265"),
                4,
                (176, 144),
                Some((0, 0)),
                12,
            ),
            (
                Codec::AV1,
                stream!("av1/aom_10bit.obu"),
                0,
                (320, 240),
                Some((1, 1)),
                10,
            ),
            (
                Codec::AV1,
                stream!("av1/aom_mono.obu"),
                0,
                (176, 144),
                None,
                8,
            ),
            (
                Codec::VP9,
                ivf_first(stream!("vp9/tiles.ivf")),
                0,
                (580, 290),
                Some((1, 1)),
                8,
            ),
            (
                Codec::VP9,
                ivf_first(stream!("vp9/profile3.ivf")),
                3,
                (176, 144),
                Some((0, 0)),
                10,
            ),
        ];
        for (codec, data, profile, size, chroma_shift, bit_depth) in cases {
            let described = describe_stream(codec, data).unwrap();
            assert_eq!(
                (
                    described.profile,
                    (described.width, described.height),
                    described.chroma_shift,
                    described.bit_depth
                ),
                (profile, size, chroma_shift, bit_depth),
                "{codec:?}"
            );
            assert!(!described.interlaced);
        }
    }

    #[test]
    fn labels_are_the_streams_own_or_absent() {
        // x264 writes timing and no colour; the constrained baseline flag is set1.
        let h264 = describe_stream(Codec::H264, stream!("base.264")).unwrap();
        assert_eq!(h264.constraint_flags & 0x40, 0x40);
        assert_eq!((h264.colour, h264.full_range), (None, None));
        // 60 ticks a second, two to a frame: ffprobe's `r_frame_rate` is the tick rate.
        assert_eq!(h264.frame_rate.map(|(n, d)| n / d), Some(30));
        // A stream without a VUI states no rate and no aspect.
        let bare = describe_stream(Codec::H264, stream!("novui.264")).unwrap();
        assert_eq!((bare.frame_rate, bare.sample_aspect), (None, None));
        assert!(h264.vui && !bare.vui);
        let h265 = describe_stream(Codec::H265, stream!("main10.265")).unwrap();
        assert_eq!(h265.sample_aspect, Some((1, 1)));
        assert_eq!(h265.frame_rate.map(|(n, d)| n / d), Some(30));
        let vp9 = describe_stream(Codec::VP9, ivf_first(stream!("vp9/p2_10_multiarf.ivf")));
        let vp9 = vp9.unwrap();
        assert_eq!(
            (vp9.vp9_color_space, vp9.full_range),
            (Some(5), Some(false))
        );
        assert_eq!(vp9.colour, None);
        let av1 = describe_stream(Codec::AV1, stream!("av1/aom_10bit.obu")).unwrap();
        assert_eq!((av1.colour, av1.full_range), (None, Some(false)));
    }

    #[test]
    fn the_first_picture_names_the_parameter_set_described() {
        // The High set of another stream, then a whole Baseline stream whose own set has
        // the same ID and replaces it before the first slice.
        let high = h264::parser::iter_nal_units(stream!("bframes.264"))
            .find(|nal| nal.nal_type == h264::parser::NalType::Sps)
            .unwrap();
        let both = [&[0, 0, 0, 1][..], high.data, stream!("base.264")].concat();
        assert_eq!(describe_stream(Codec::H264, &both).unwrap().profile, 66);
        // Parameter sets alone are described by the first.
        let alone = [&[0, 0, 0, 1][..], high.data].concat();
        assert_eq!(describe_stream(Codec::H264, &alone).unwrap().profile, 100);
        // A slice whose picture parameter set is not there describes nothing.
        let slice = h264::parser::iter_nal_units(stream!("base.264"))
            .find(|nal| nal.nal_type.is_slice())
            .unwrap();
        let orphan = [&[0, 0, 0, 1][..], high.data, &[0, 0, 0, 1], slice.data].concat();
        assert!(describe_stream(Codec::H264, &orphan).is_err());
        let h265 = stream!("main10.265");
        assert_eq!(describe_stream(Codec::H265, h265).unwrap().profile, 2);
    }

    #[test]
    fn sizes_out_of_range_are_refused() {
        // Baseline at level 3: sps_id 0, log2_max_frame_num 4, POC type 2, one reference
        // frame, then a width of 2^20 macroblocks, a height of one, frames only, no
        // cropping and no VUI. As ue codes: 1, 1, 011, 010, a zero flag, 20 zeros with a
        // one and 20 zeros, 1, then flags 1, 1, 0, 0 and the stop bit.
        let sps = [0, 0, 0, 1, 0x67, 66, 0, 30, 0xda, 0, 0, 0x04, 0, 0, 0x39];
        match describe_stream(Codec::H264, &sps) {
            Err(PixelForgeError::InvalidInput(why)) => assert!(why.contains("out of range")),
            other => panic!("{other:?}"),
        }
        // The same with a width of 2^28 macroblocks, more than 32 bits of samples, and a
        // cropping rectangle of no offsets: the rectangle is checked without an overflow.
        let cropped = [
            0, 0, 0, 1, 0x67, 66, 0, 30, 0xda, 0, 0, 3, 0, 4, 0, 0, 3, 0, 0x3f, 0xd0,
        ];
        match describe_stream(Codec::H264, &cropped) {
            Err(PixelForgeError::InvalidInput(why)) => assert!(why.contains("out of range")),
            other => panic!("{other:?}"),
        }
        // High profile, 4:2:0, with a luma depth of 264 bits: sps_id 0, chroma_format_idc 1,
        // then bit_depth_luma_minus8 256 as eight zeros, a one and 0000 0001.
        let deep: [u8; 11] = [0, 0, 0, 1, 0x67, 100, 0, 30, 0xa0, 0x08, 0x08];
        match describe_stream(Codec::H264, &deep) {
            Err(PixelForgeError::InvalidInput(why)) => assert!(why.contains("above 6"), "{why}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn data_without_a_header_is_refused() {
        for codec in [Codec::H264, Codec::H265, Codec::AV1, Codec::VP9] {
            assert!(matches!(
                describe_stream(codec, &[]),
                Err(PixelForgeError::InvalidInput(_))
            ));
        }
        // A slice alone, and an inter frame alone, describe nothing.
        assert!(describe_stream(Codec::H264, &[0, 0, 1, 0x41, 0x9a, 0x00]).is_err());
        let inter = stream!("vp9/tiles.ivf");
        let second = 44 + ivf_first(inter).len();
        assert!(describe_stream(Codec::VP9, ivf_first(&inter[second - 32..])).is_err());
    }
}
