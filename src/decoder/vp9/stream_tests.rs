//! Parser tests against real encoder output.
//!
//! The fixtures in `tests/data/vp9` are libvpx streams in IVF, 176x144
//! (`tiles`: 580x290) and 4 to 30 frames. Each `<name>.expected` holds what
//! ffmpeg's `trace_headers` bitstream filter printed for that stream, reduced
//! by `tests/data/vp9/extract_trace.py` to one `F` line per frame, listing
//! every syntax element of its uncompressed header, and one `S` line per
//! superframe index. `tests/data/vp9/make_fixtures.sh` made them and lists
//! the encoder settings.
//!
//! | stream      | what it covers                                              |
//! |-------------|-------------------------------------------------------------|
//! | `altref`    | hidden alt-refs in superframes, all three fixed filters     |
//! | `multiarf`  | superframes of four frames, `show_existing_frame`           |
//! | `realtime`  | segmentation with a temporally predicted map                |
//! | `errres`    | error resilient frames                                      |
//! | `tiles`     | two tile columns and rows, a width that is no multiple of 8 |
//! | `segments`  | segmentation features on every frame                        |
//! | `lossless`  | `base_q_idx` 0                                              |
//! | `layers`    | frames that refresh no reference slot                       |
//! | `intraonly` | an intra-only frame (rewritten from a key frame, see        |
//! |             | `make_intra_only.py`) shown by `show_existing_frame`        |
//! | `profile1`  | 4:4:4 8-bit, `color_config()` with subsampling bits         |
//! | `profile2`  | 4:2:0 10-bit, `ten_or_twelve_bit`                           |
//! | `profile3`  | 4:4:4 10-bit, the reserved bit after the profile            |
//!
//! Profile 2 streams, named `p2_<depth>_`:
//!
//! | stream            | what it covers                                        |
//! |-------------------|-------------------------------------------------------|
//! | `p2_10_multiarf`  | as `multiarf`, labelled BT.2020 NCL (`color_space` 5) |
//! | `p2_12_multiarf`  | as `multiarf`, 12-bit                                 |
//! | `p2_12_lossless`  | as `lossless`, 12-bit                                 |
//! | `p2_10_tiles`     | as `tiles`                                            |
//! | `p2_12_intraonly` | as `intraonly`: an intra-only frame of profile 2      |
//! |                   | carries a colour configuration of its own             |
//!
//! No encoder at hand writes a frame size that differs from its references,
//! a render size, or a nonzero quantizer delta; the tests at the end cover
//! those on synthetic headers.

use super::header::{FrameHeader, InterpolationFilter, Parsed, Vp9Parser};
use super::superframe;

macro_rules! fixture {
    ($name:literal, $shown:literal) => {
        (
            $name,
            include_bytes!(concat!("../../../tests/data/vp9/", $name, ".ivf")).as_slice(),
            include_str!(concat!("../../../tests/data/vp9/", $name, ".expected")),
            $shown,
        )
    };
}

/// Name, stream, expectations, and the frames ffmpeg's decoder outputs.
const FIXTURES: [(&str, &[u8], &str, usize); 17] = [
    fixture!("altref", 30),
    fixture!("multiarf", 30),
    fixture!("realtime", 30),
    fixture!("errres", 20),
    fixture!("tiles", 12),
    fixture!("segments", 24),
    fixture!("lossless", 8),
    fixture!("layers", 24),
    fixture!("intraonly", 16),
    fixture!("profile1", 4),
    fixture!("profile2", 4),
    fixture!("profile3", 4),
    fixture!("p2_10_multiarf", 30),
    fixture!("p2_12_multiarf", 30),
    fixture!("p2_12_lossless", 8),
    fixture!("p2_10_tiles", 12),
    fixture!("p2_12_intraonly", 16),
];

/// The chunks of an IVF file: a 32-byte file header, then each chunk behind
/// a 12-byte header holding its size and timestamp.
pub(super) fn ivf_chunks(data: &[u8]) -> Vec<&[u8]> {
    assert_eq!(&data[..4], b"DKIF");
    let mut pos = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut chunks = Vec::new();
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        chunks.push(&data[pos + 12..pos + 12 + size]);
        pos += 12 + size;
    }
    chunks
}

/// The `name=value` pairs of one line.
type Elements = Vec<(String, i64)>;

/// The lines of an `.expected` file, each with its kind, `F` or `S`.
fn parse_expected(text: &str) -> Vec<(char, Elements)> {
    text.lines()
        .map(|line| {
            let mut words = line.split_whitespace();
            let kind = words.next().unwrap().chars().next().unwrap();
            let pairs = words
                .map(|w| {
                    let (k, v) = w.split_once('=').unwrap();
                    (k.to_string(), v.parse().unwrap())
                })
                .collect();
            (kind, pairs)
        })
        .collect()
}

/// `name[i]` or `name[i][j]` as the name and its indices.
fn indexed(key: &str) -> (&str, Vec<usize>) {
    let key = key.split('.').next().unwrap();
    let (name, rest) = key.split_once('[').unwrap_or((key, ""));
    let indices = rest
        .split(['[', ']'])
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    (name, indices)
}

/// The parsed value of the syntax element `trace_headers` calls `key`.
/// `coded` is the traced value, returned for an element the parser keeps no
/// copy of.
fn parsed_value(h: &FrameHeader, key: &str, coded: i64) -> i64 {
    let suffix = key.rsplit_once('.').map(|(_, s)| s);
    let (name, at) = indexed(key);
    let i = at.first().copied().unwrap_or(0);
    let j = at.get(1).copied().unwrap_or(0);
    let seg = &h.segmentation;
    let lf = &h.loop_filter;
    let bit = |mask: u8, n: usize| i64::from(mask >> n & 1);
    match (name, suffix) {
        ("frame_marker", _) => 2,
        ("profile_low_bit", _) => i64::from(h.profile & 1),
        ("profile_high_bit", _) => i64::from(h.profile >> 1),
        ("show_existing_frame", _) => h.show_existing_frame as i64,
        ("frame_to_show_map_idx", _) => h.frame_to_show_map_idx as i64,
        ("frame_type", _) => !h.key_frame as i64,
        ("show_frame", _) => h.show_frame as i64,
        ("error_resilient_mode", _) => h.error_resilient_mode as i64,
        ("intra_only", _) => h.intra_only as i64,
        ("reset_frame_context", _) => h.reset_frame_context as i64,
        ("frame_sync_byte_0", _) => 0x49,
        ("frame_sync_byte_1", _) => 0x83,
        ("frame_sync_byte_2", _) => 0x42,
        ("ten_or_twelve_bit", _) => (h.color.bit_depth == 12) as i64,
        ("color_space", _) => h.color.color_space as i64,
        ("color_range", _) => h.color.color_range as i64,
        ("subsampling_x", _) => h.color.subsampling_x as i64,
        ("subsampling_y", _) => h.color.subsampling_y as i64,
        ("reserved_zero", _) => 0,
        ("frame_width_minus_1", _) => h.width as i64 - 1,
        ("frame_height_minus_1", _) => h.height as i64 - 1,
        ("render_and_frame_size_different", _) => {
            ((h.render_width, h.render_height) != (h.width, h.height)) as i64
        }
        ("render_width_minus_1", _) => h.render_width as i64 - 1,
        ("render_height_minus_1", _) => h.render_height as i64 - 1,
        ("refresh_frame_flags", _) => h.refresh_frame_flags as i64,
        ("ref_frame_idx", _) => h.ref_frame_idx[i] as i64,
        ("ref_frame_sign_bias", _) => bit(h.ref_frame_sign_bias, i),
        ("found_ref", _) => coded,
        ("allow_high_precision_mv", _) => h.allow_high_precision_mv as i64,
        ("is_filter_switchable", _) => {
            (h.interpolation_filter == InterpolationFilter::Switchable) as i64
        }
        ("raw_interpolation_filter_type", _) => match h.interpolation_filter {
            InterpolationFilter::EightTapSmooth => 0,
            InterpolationFilter::EightTap => 1,
            InterpolationFilter::EightTapSharp => 2,
            InterpolationFilter::Bilinear => 3,
            InterpolationFilter::Switchable => -1,
        },
        ("refresh_frame_context", _) => h.refresh_frame_context as i64,
        ("frame_parallel_decoding_mode", _) => h.frame_parallel_decoding_mode as i64,
        ("frame_context_idx", _) => h.frame_context_idx as i64,
        ("loop_filter_level", _) => lf.level as i64,
        ("loop_filter_sharpness", _) => lf.sharpness as i64,
        ("loop_filter_delta_enabled", _) => lf.delta_enabled as i64,
        ("loop_filter_delta_update", _) => lf.delta_update as i64,
        ("update_ref_delta", _) => bit(lf.update_ref_delta, i),
        ("loop_filter_ref_deltas", _) => lf.ref_deltas[i] as i64,
        ("update_mode_delta", _) => bit(lf.update_mode_delta, i),
        ("loop_filter_mode_deltas", _) => lf.mode_deltas[i] as i64,
        ("base_q_idx", _) => h.base_q_idx as i64,
        ("delta_q_y_dc", Some("delta_q")) => h.delta_q_y_dc as i64,
        ("delta_q_uv_dc", Some("delta_q")) => h.delta_q_uv_dc as i64,
        ("delta_q_uv_ac", Some("delta_q")) => h.delta_q_uv_ac as i64,
        ("delta_q_y_dc" | "delta_q_uv_dc" | "delta_q_uv_ac", Some("delta_coded")) => coded,
        ("segmentation_enabled", _) => seg.enabled as i64,
        ("segmentation_update_map", _) => seg.update_map as i64,
        ("segmentation_temporal_update", _) => seg.temporal_update as i64,
        ("segmentation_update_data", _) => seg.update_data as i64,
        ("segmentation_abs_or_delta_update", _) => seg.abs_or_delta_update as i64,
        // A probability that is not coded is 255.
        ("segmentation_tree_probs", Some("prob_coded")) if seg.tree_probs[i] == 255 => coded,
        ("segmentation_tree_probs", Some("prob_coded")) => 1,
        ("segmentation_tree_probs", Some("prob")) => seg.tree_probs[i] as i64,
        ("segmentation_pred_prob", Some("prob_coded")) if seg.pred_probs[i] == 255 => coded,
        ("segmentation_pred_prob", Some("prob_coded")) => 1,
        ("segmentation_pred_prob", Some("prob")) => seg.pred_probs[i] as i64,
        ("feature_enabled", _) => bit(seg.feature_enabled[i], j),
        ("feature_value", _) => seg.feature_data[i][j].unsigned_abs() as i64,
        // A zero value can carry either sign.
        ("feature_sign", _) if seg.feature_data[i][j] == 0 => coded,
        ("feature_sign", _) => (seg.feature_data[i][j] < 0) as i64,
        ("tile_cols_log2", _) => h.tile_cols_log2 as i64,
        ("tile_rows_log2", _) => h.tile_rows_log2 as i64,
        ("increment_tile_cols_log2" | "increment_tile_rows_log2", _) => coded,
        ("header_size_in_bytes", _) => h.compressed_header_size as i64,
        ("header_bits", _) => h.header_bits as i64,
        _ => panic!("no parsed value for {key}"),
    }
}

/// Every header of a stream, with the chunk each frame came in.
fn parse_stream(name: &str, data: &[u8]) -> Vec<(usize, FrameHeader)> {
    let mut parser = Vp9Parser::new();
    let mut headers = Vec::new();
    let mut next_dpb_slot = 0u8;
    for (chunk_index, chunk) in ivf_chunks(data).into_iter().enumerate() {
        let frames = superframe::frames(chunk)
            .unwrap_or_else(|e| panic!("{name}: chunk {chunk_index}: {e}"));
        for frame in frames {
            match parser.parse(frame) {
                Ok(Parsed::Frame(header)) => {
                    // A stand-in for the DPB slot the decoder would pick.
                    parser.commit(next_dpb_slot);
                    next_dpb_slot = (next_dpb_slot + 1) % 16;
                    headers.push((chunk_index, *header));
                }
                Ok(Parsed::MissingReferences(slots)) => {
                    panic!("{name}: chunk {chunk_index}: missing references {slots:#010b}")
                }
                Err(e) => panic!("{name}: chunk {chunk_index}: {e}"),
            }
        }
    }
    headers
}

#[test]
fn every_header_matches_ffmpeg_trace_headers() {
    for (name, data, expected, shown) in FIXTURES {
        let headers = parse_stream(name, data);
        let expected = parse_expected(expected);
        let traced: Vec<&Elements> = expected
            .iter()
            .filter(|(kind, _)| *kind == 'F')
            .map(|(_, e)| e)
            .collect();
        assert_eq!(headers.len(), traced.len(), "{name}: frame count");
        for (n, ((_, header), elements)) in headers.iter().zip(&traced).enumerate() {
            for (key, value) in elements.iter() {
                assert_eq!(
                    parsed_value(header, key, *value),
                    *value,
                    "{name}: frame {n}: {key}"
                );
            }
            assert_eq!(
                header.uncompressed_header_size,
                header.header_bits.div_ceil(8),
                "{name}: frame {n}"
            );
        }
        let frames_shown = headers.iter().filter(|(_, h)| h.show_frame).count();
        assert_eq!(frames_shown, shown, "{name}: frames shown");
    }
}

#[test]
fn superframes_split_as_their_index_says_and_every_chunk_shows_one_frame() {
    for (name, data, expected, _) in FIXTURES {
        let chunks = ivf_chunks(data);
        let headers = parse_stream(name, data);
        let indexes: Vec<Elements> = parse_expected(expected)
            .into_iter()
            .filter(|(kind, _)| *kind == 'S')
            .map(|(_, e)| e)
            .collect();
        let mut index = indexes.iter();
        for (n, chunk) in chunks.iter().enumerate() {
            let frames = superframe::frames(chunk).unwrap();
            let info = super::vp9_chunk_info(chunk).unwrap();
            assert_eq!(info.frames, frames.len(), "{name}: chunk {n}");
            assert_eq!(info.shown, 1, "{name}: chunk {n} shows one frame");
            let first = &headers.iter().find(|(chunk, _)| *chunk == n).unwrap().1;
            assert_eq!(info.starts_with_key_frame, first.key_frame);
            assert_eq!(info.profile, first.profile);
            if frames.len() == 1 {
                continue;
            }
            let traced: Vec<usize> = index
                .next()
                .unwrap_or_else(|| panic!("{name}: chunk {n}: no traced index"))
                .iter()
                .filter(|(k, _)| k.starts_with("frame_sizes"))
                .map(|(_, v)| *v as usize)
                .collect();
            let sizes: Vec<usize> = frames.iter().map(|f| f.len()).collect();
            assert_eq!(sizes, traced, "{name}: chunk {n}");
        }
        assert!(index.next().is_none(), "{name}: an index was not used");
    }
}

#[test]
fn the_fixtures_cover_what_the_table_says() {
    let headers = |name: &str| {
        let (_, data, _, _) = FIXTURES.iter().find(|f| f.0 == name).unwrap();
        parse_stream(name, data)
    };
    let count = |name: &str, f: &dyn Fn(&FrameHeader) -> bool| {
        headers(name).iter().filter(|(_, h)| f(h)).count()
    };
    assert_eq!(count("altref", &|h| !h.show_frame), 3);
    assert_eq!(count("multiarf", &|h| h.show_existing_frame), 10);
    assert_eq!(count("multiarf", &|h| !h.show_frame), 10);
    assert_eq!(count("realtime", &|h| h.segmentation.temporal_update), 16);
    assert_eq!(count("errres", &|h| h.error_resilient_mode), 20);
    assert_eq!(
        count("tiles", &|h| h.tile_cols_log2 == 1 && h.tile_rows_log2 == 1),
        12
    );
    assert_eq!(count("segments", &|h| h.segmentation.enabled), 24);
    assert_eq!(count("lossless", &|h| h.base_q_idx == 0), 8);
    assert_eq!(count("layers", &|h| h.refresh_frame_flags == 0), 12);
    assert_eq!(count("intraonly", &|h| h.intra_only), 1);
    assert_eq!(count("intraonly", &|h| h.show_existing_frame), 1);
    assert_eq!(
        count("profile1", &|h| h.profile == 1 && !h.color.subsampling_x),
        4
    );
    assert_eq!(
        count("profile2", &|h| h.profile == 2 && h.color.bit_depth == 10),
        4
    );
    assert_eq!(
        count("profile3", &|h| h.profile == 3 && !h.color.subsampling_x),
        4
    );
    // Profile 2 at both depths, 4:2:0 throughout.
    let depth = |name: &str, depth: u8| {
        // A show_existing_frame header carries no colour configuration.
        let headers = headers(name);
        let coded = headers.iter().filter(|(_, h)| !h.show_existing_frame);
        coded
            .inspect(|(_, h)| {
                assert_eq!(h.profile, 2, "{name}");
                assert!(h.color.subsampling_x && h.color.subsampling_y, "{name}");
            })
            .filter(|(_, h)| h.color.bit_depth == depth)
            .count()
    };
    for (name, bits) in [("p2_10_multiarf", 10), ("p2_12_multiarf", 12)] {
        assert_eq!(count(name, &|h| h.show_existing_frame), 10, "{name}");
        assert_eq!(count(name, &|h| !h.show_frame), 10, "{name}");
        // 20 frames shown as they are decoded and 10 hidden ones.
        assert_eq!(depth(name, bits), 30, "{name}");
    }
    assert_eq!(
        count("p2_10_multiarf", &|h| !h.show_existing_frame
            && h.color.color_space == 5),
        30
    );
    assert_eq!(count("p2_12_lossless", &|h| h.base_q_idx == 0), 8);
    assert_eq!(depth("p2_12_lossless", 12), 8);
    assert_eq!(
        count("p2_10_tiles", &|h| h.tile_cols_log2 == 1
            && h.tile_rows_log2 == 1),
        12
    );
    assert_eq!(depth("p2_10_tiles", 10), 12);
    assert_eq!(
        count("p2_12_intraonly", &|h| h.intra_only
            && h.color.bit_depth == 12),
        1
    );
    assert_eq!(count("p2_12_intraonly", &|h| h.show_existing_frame), 1);
    for filter in [
        InterpolationFilter::EightTap,
        InterpolationFilter::EightTapSmooth,
        InterpolationFilter::EightTapSharp,
        InterpolationFilter::Switchable,
    ] {
        assert!(count("altref", &|h| h.interpolation_filter == filter) > 0);
    }
}

#[test]
fn previous_motion_vectors_need_a_shown_previous_frame_of_the_same_size() {
    for (name, data, _, _) in FIXTURES {
        let headers = parse_stream(name, data);
        // The last frame decoded before each one; showing an existing frame
        // decodes nothing.
        let mut previous: Option<&FrameHeader> = None;
        for (n, (_, h)) in headers.iter().enumerate() {
            if h.show_existing_frame {
                assert!(!h.use_prev_frame_mvs);
                continue;
            }
            let expected = !h.is_intra()
                && !h.error_resilient_mode
                && previous
                    .is_some_and(|p| p.show_frame && (p.width, p.height) == (h.width, h.height));
            assert_eq!(h.use_prev_frame_mvs, expected, "{name}: frame {n}");
            previous = Some(h);
        }
    }
    let uses = |name: &str| {
        let (_, data, _, _) = FIXTURES.iter().find(|f| f.0 == name).unwrap();
        let headers = parse_stream(name, data);
        headers.iter().filter(|(_, h)| h.use_prev_frame_mvs).count()
    };
    assert_eq!(uses("errres"), 0);
    // Every frame after the key frames of a stream with no hidden frame.
    assert_eq!(uses("lossless"), 7);
    // In `multiarf` 10 frames follow a hidden frame and 3 are key frames.
    assert_eq!(uses("multiarf"), 30 - 10 - 3);
}

/// Write `bits` (value, width) pairs MSB first, zero-padded to a byte, then
/// `tail` bytes.
fn bits(fields: &[(u32, u32)], tail: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut count = 0;
    for &(value, width) in fields {
        for i in (0..width).rev() {
            if count % 8 == 0 {
                out.push(0);
            }
            *out.last_mut().unwrap() |= ((value >> i & 1) as u8) << (7 - count % 8);
            count += 1;
        }
    }
    out.extend(std::iter::repeat_n(0x55, tail));
    out
}

/// A profile 0 key frame header of `width` x `height`, up to the loop filter.
fn key_frame(width: u32, height: u32) -> Vec<(u32, u32)> {
    vec![
        (2, 2),
        (0, 2),
        (0, 1), // show_existing_frame
        (0, 1), // frame_type: key
        (1, 1), // show_frame
        (0, 1), // error_resilient_mode
        (0x49, 8),
        (0x83, 8),
        (0x42, 8),
        (2, 3), // color_space
        (0, 1), // color_range
        (width - 1, 16),
        (height - 1, 16),
    ]
}

/// From `refresh_frame_context` to `header_size_in_bytes`, with `delta_q`
/// fields as given and a compressed header of 4 bytes.
fn header_tail(delta_q: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut tail = vec![
        (1, 1), // refresh_frame_context
        (0, 1), // frame_parallel_decoding_mode
        (0, 2), // frame_context_idx
        (10, 6),
        (0, 3),
        (0, 1),  // loop_filter_delta_enabled
        (60, 8), // base_q_idx
    ];
    tail.extend_from_slice(delta_q);
    tail.extend_from_slice(&[(0, 1), (0, 1), (4, 16)]); // segmentation, tile rows, size
    tail
}

fn parse_one(parser: &mut Vp9Parser, fields: &[(u32, u32)]) -> FrameHeader {
    match parser.parse(&bits(fields, 16)).unwrap() {
        Parsed::Frame(h) => {
            parser.commit(0);
            *h
        }
        Parsed::MissingReferences(slots) => panic!("missing references {slots:#010b}"),
    }
}

#[test]
fn render_size_quantizer_deltas_and_a_size_of_its_own_are_read() {
    let mut parser = Vp9Parser::new();
    let mut key = key_frame(64, 48);
    // render_and_frame_size_different, then 32x24.
    key.extend_from_slice(&[(1, 1), (31, 16), (23, 16)]);
    // delta_q_y_dc -3, delta_q_uv_dc absent, delta_q_uv_ac +5.
    key.extend(header_tail(&[
        (1, 1),
        (3, 4),
        (1, 1),
        (0, 1),
        (1, 1),
        (5, 4),
        (0, 1),
    ]));
    let h = parse_one(&mut parser, &key);
    assert_eq!((h.width, h.height), (64, 48));
    assert_eq!((h.render_width, h.render_height), (32, 24));
    assert_eq!(
        (h.delta_q_y_dc, h.delta_q_uv_dc, h.delta_q_uv_ac),
        (-3, 0, 5)
    );
    assert_eq!(h.refresh_frame_flags, 0xff);
    assert_eq!(h.loop_filter.ref_deltas, [1, 0, -1, -1]);

    // An inter frame that finds its size in no reference and codes 32x32.
    let mut inter = vec![
        (2, 2),
        (0, 2),
        (0, 1),
        (1, 1), // frame_type: non-key
        (1, 1), // show_frame
        (0, 1),
        (0, 2), // reset_frame_context
        (1, 8), // refresh_frame_flags
    ];
    for _ in 0..3 {
        inter.extend_from_slice(&[(0, 3), (0, 1)]); // ref_frame_idx, sign bias
    }
    inter.extend_from_slice(&[(0, 1), (0, 1), (0, 1)]); // found_ref
    inter.extend_from_slice(&[(31, 16), (31, 16), (0, 1)]); // frame_size, render_size
    inter.extend_from_slice(&[(0, 1), (0, 1), (3, 2)]); // high precision, bilinear
    inter.extend(header_tail(&[(0, 1), (0, 1), (0, 1)]));
    let h = parse_one(&mut parser, &inter);
    assert_eq!((h.width, h.height), (32, 32));
    assert_eq!(h.interpolation_filter, InterpolationFilter::Bilinear);
    // The previous frame was shown, at another size.
    assert!(!h.use_prev_frame_mvs);
}

#[test]
fn a_frame_without_its_references_and_a_broken_header_are_told_apart() {
    let mut parser = Vp9Parser::new();
    let (_, data, _, _) = FIXTURES[0];
    let chunks = ivf_chunks(data);
    // The second chunk of `altref` is a superframe of two inter frames.
    let inter = superframe::frames(chunks[1]).unwrap()[0];
    assert!(matches!(
        parser.parse(inter).unwrap(),
        Parsed::MissingReferences(0b111)
    ));
    assert!(matches!(parser.parse(chunks[0]).unwrap(), Parsed::Frame(_)));
    // Not committed: the references are still missing.
    assert!(matches!(
        parser.parse(inter).unwrap(),
        Parsed::MissingReferences(_)
    ));
    assert!(matches!(parser.parse(chunks[0]).unwrap(), Parsed::Frame(_)));
    parser.commit(3);
    assert!(parser.dpb_slot_in_use(3) && !parser.dpb_slot_in_use(2));
    assert!(matches!(parser.parse(inter).unwrap(), Parsed::Frame(_)));
    parser.reset();
    assert!(matches!(
        parser.parse(inter).unwrap(),
        Parsed::MissingReferences(_)
    ));

    let key = chunks[0];
    for broken in [
        &key[..3],                 // ends inside the header
        &[0x40, 0, 0, 0][..],      // no frame marker
        &[0x82, 0x49, 0x83, 0x43], // wrong sync code
        &key[..20],                // ends before the tiles
    ] {
        let error = parser.parse(broken).expect_err("broken header");
        assert!(
            matches!(error, crate::PixelForgeError::InvalidInput(ref m) if m.starts_with("VP9")),
            "{error}"
        );
    }
    assert!(super::vp9_chunk_info(&[]).is_err());
    assert!(super::vp9_chunk_info(&[0x40]).is_err());
}
