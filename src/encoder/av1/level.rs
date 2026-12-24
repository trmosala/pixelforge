//! The AV1 level and tier a stream needs (Annex A.3).

use ash::vk::native::{
    StdVideoAV1Level, StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_3_1 as LEVEL_3_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_4_0 as LEVEL_4_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_4_1 as LEVEL_4_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_0 as LEVEL_5_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_1 as LEVEL_5_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_5_2 as LEVEL_5_2,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_0 as LEVEL_6_0,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_1 as LEVEL_6_1,
    StdVideoAV1Level_STD_VIDEO_AV1_LEVEL_6_2 as LEVEL_6_2,
};

/// What a level allows, from the tables of Annex A.3.
struct Limits {
    level: StdVideoAV1Level,
    /// `MaxPicSize`, `MaxHSize` and `MaxVSize`: luma samples per picture, and
    /// its largest sides.
    max_pic_size: u64,
    max_sides: [u32; 2],
    /// `MaxDisplayRate`: luma samples per second.
    max_display_rate: u64,
    /// `MainMbps` and `HighMbps`, before the profile's factor. No High tier
    /// below level 4.0.
    max_mbps: [u64; 2],
}

const fn limits(
    level: StdVideoAV1Level,
    max_pic_size: u64,
    max_sides: [u32; 2],
    max_display_rate: u64,
    max_mbps: [u64; 2],
) -> Limits {
    Limits {
        level,
        max_pic_size,
        max_sides,
        max_display_rate,
        max_mbps,
    }
}

/// From level 3.1. It was the only level the encoder wrote before, and every
/// stream that fits it keeps it. Levels 5.3 and 6.3 differ from the ones
/// before them only in how many hidden frames a second they decode.
const LEVELS: [Limits; 9] = [
    limits(LEVEL_3_1, 1_065_024, [5504, 3096], 31_950_720, [10, 10]),
    limits(LEVEL_4_0, 2_359_296, [6144, 3456], 70_778_880, [12, 30]),
    limits(LEVEL_4_1, 2_359_296, [6144, 3456], 141_557_760, [20, 50]),
    limits(LEVEL_5_0, 8_912_896, [8192, 4352], 267_386_880, [30, 100]),
    limits(LEVEL_5_1, 8_912_896, [8192, 4352], 534_773_760, [40, 160]),
    limits(LEVEL_5_2, 8_912_896, [8192, 4352], 1_069_547_520, [60, 240]),
    limits(
        LEVEL_6_0,
        35_651_584,
        [16384, 8704],
        1_069_547_520,
        [60, 240],
    ),
    limits(
        LEVEL_6_1,
        35_651_584,
        [16384, 8704],
        2_139_095_040,
        [100, 480],
    ),
    limits(
        LEVEL_6_2,
        35_651_584,
        [16384, 8704],
        4_278_190_080,
        [160, 800],
    ),
];

/// What a stream needs from its level.
pub(super) struct Needs {
    /// The coded size.
    pub width: u32,
    pub height: u32,
    /// Frames per second, rounded up.
    pub frame_rate: u32,
    /// The peak bitrate in bits per second, or 0 if not known (constant QP).
    pub max_bitrate: u64,
    /// `BitrateProfileFactor`: 1 for the Main profile, 2 for High.
    pub bitrate_factor: u64,
}

/// A level, and whether the stream needs its High tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    pub idx: StdVideoAV1Level,
    pub is_high_tier: bool,
}

/// The lowest level from 3.1 that allows `needs`, in its Main tier where that
/// has the bitrate, or the highest level there is if none does.
pub(super) fn level_for(needs: &Needs) -> Level {
    let pic_size = u64::from(needs.width) * u64::from(needs.height);
    let bits_per_second = |mbps: u64| mbps * 1_000_000 * needs.bitrate_factor;
    let fits = |limits: &&Limits| {
        pic_size <= limits.max_pic_size
            && needs.width <= limits.max_sides[0]
            && needs.height <= limits.max_sides[1]
            && pic_size * u64::from(needs.frame_rate) <= limits.max_display_rate
            && needs.max_bitrate <= bits_per_second(limits.max_mbps[1])
    };
    let limits = LEVELS
        .iter()
        .find(fits)
        .unwrap_or(&LEVELS[LEVELS.len() - 1]);
    Level {
        idx: limits.level,
        is_high_tier: needs.max_bitrate > bits_per_second(limits.max_mbps[0]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn needs(width: u32, height: u32, frame_rate: u32) -> Needs {
        Needs {
            width,
            height,
            frame_rate,
            max_bitrate: 0,
            bitrate_factor: 1,
        }
    }

    fn main_tier(idx: StdVideoAV1Level) -> Level {
        Level {
            idx,
            is_high_tier: false,
        }
    }

    fn high_tier(idx: StdVideoAV1Level) -> Level {
        Level {
            idx,
            is_high_tier: true,
        }
    }

    #[test]
    fn size_and_rate_need_their_levels() {
        assert_eq!(level_for(&needs(1280, 720, 30)), main_tier(LEVEL_3_1));
        assert_eq!(level_for(&needs(1280, 720, 60)), main_tier(LEVEL_4_0));
        assert_eq!(level_for(&needs(1920, 1088, 30)), main_tier(LEVEL_4_0));
        assert_eq!(level_for(&needs(1920, 1088, 60)), main_tier(LEVEL_4_1));
        assert_eq!(level_for(&needs(3840, 2160, 30)), main_tier(LEVEL_5_0));
        assert_eq!(level_for(&needs(3840, 2160, 60)), main_tier(LEVEL_5_1));
        assert_eq!(level_for(&needs(7680, 4320, 60)), main_tier(LEVEL_6_1));
    }

    #[test]
    fn a_tall_picture_needs_a_level_that_allows_it() {
        assert_eq!(level_for(&needs(64, 3096, 30)), main_tier(LEVEL_3_1));
        assert_eq!(level_for(&needs(64, 4096, 30)), main_tier(LEVEL_5_0));
    }

    #[test]
    fn the_bitrate_needs_its_tier_and_then_its_level() {
        let mut stream = needs(1280, 720, 30);
        // Level 3.1 has no High tier.
        stream.max_bitrate = 10_000_001;
        assert_eq!(level_for(&stream), main_tier(LEVEL_4_0));
        stream.max_bitrate = 12_000_001;
        assert_eq!(level_for(&stream), high_tier(LEVEL_4_0));
        stream.bitrate_factor = 2;
        assert_eq!(level_for(&stream), main_tier(LEVEL_3_1));
        stream.bitrate_factor = 1;
        stream.max_bitrate = 80_000_000;
        assert_eq!(level_for(&stream), high_tier(LEVEL_5_0));
    }

    #[test]
    fn too_much_for_any_level_is_the_highest() {
        assert_eq!(level_for(&needs(32768, 16384, 30)), main_tier(LEVEL_6_2));
    }
}
