//! The H.265 level and tier a stream needs (Annex A, Tables A.8 and A.9).

use ash::vk::native::{
    StdVideoH265LevelIdc, StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1 as LEVEL_4_1,
    StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_0 as LEVEL_5_0,
    StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1 as LEVEL_5_1,
    StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_2 as LEVEL_5_2,
    StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_0 as LEVEL_6_0,
    StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_1 as LEVEL_6_1,
    StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2 as LEVEL_6_2,
};

/// What a level allows, from Tables A.8 and A.9.
struct Limits {
    level: StdVideoH265LevelIdc,
    /// `MaxLumaPs`: luma samples per picture.
    max_luma_ps: u64,
    /// `MaxLumaSr`: luma samples per second.
    max_luma_sr: u64,
    /// `MaxBR` of the Main and of the High tier in units of 1000 bits per
    /// second, before the profile's factor.
    max_br: [u64; 2],
}

const fn limits(
    level: StdVideoH265LevelIdc,
    max_luma_ps: u64,
    max_luma_sr: u64,
    max_br: [u64; 2],
) -> Limits {
    Limits {
        level,
        max_luma_ps,
        max_luma_sr,
        max_br,
    }
}

/// From level 4.1, the lowest level the encoder writes. With a constant QP
/// the bitrate is not known, and the levels below it allow 12 Mbit/s or less.
const LEVELS: [Limits; 7] = [
    limits(LEVEL_4_1, 2_228_224, 133_693_440, [20_000, 50_000]),
    limits(LEVEL_5_0, 8_912_896, 267_386_880, [25_000, 100_000]),
    limits(LEVEL_5_1, 8_912_896, 534_773_760, [40_000, 160_000]),
    limits(LEVEL_5_2, 8_912_896, 1_069_547_520, [60_000, 240_000]),
    limits(LEVEL_6_0, 35_651_584, 1_069_547_520, [60_000, 240_000]),
    limits(LEVEL_6_1, 35_651_584, 2_139_095_040, [120_000, 480_000]),
    limits(LEVEL_6_2, 35_651_584, 4_278_190_080, [240_000, 800_000]),
];

/// What a stream needs from its level.
pub(super) struct Needs {
    /// The coded size, conformance window included.
    pub width: u32,
    pub height: u32,
    /// Frames per second, rounded up.
    pub frame_rate: u32,
    /// `sps_max_dec_pic_buffering_minus1` + 1: the pictures the DPB holds.
    pub dpb_pictures: u64,
    /// The peak bitrate in bits per second, or 0 if not known (constant QP).
    pub max_bitrate: u64,
    /// `CpbVclFactor` of the profile (Table A.10): 1000 for Main and Main 10.
    pub bitrate_factor: u64,
}

/// A level, and whether the stream needs its High tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    pub idc: StdVideoH265LevelIdc,
    pub is_high_tier: bool,
}

/// `MaxDpbSize` (A.4.2) for pictures of `luma_ps` samples.
fn max_dpb_pictures(luma_ps: u64, max_luma_ps: u64) -> u64 {
    const MAX_DPB_PIC_BUF: u64 = 6;
    if luma_ps <= max_luma_ps / 4 {
        16
    } else if luma_ps <= max_luma_ps / 2 {
        2 * MAX_DPB_PIC_BUF
    } else if luma_ps <= 3 * max_luma_ps / 4 {
        4 * MAX_DPB_PIC_BUF / 3
    } else {
        MAX_DPB_PIC_BUF
    }
}

/// The lowest level from 4.1 that allows `needs`, in its Main tier where that
/// has the bitrate, or the highest level there is if none does.
pub(super) fn level_for(needs: &Needs) -> Level {
    let luma_ps = u64::from(needs.width) * u64::from(needs.height);
    let side = u64::from(needs.width.max(needs.height));
    let fits = |limits: &&Limits| {
        luma_ps <= limits.max_luma_ps
            && side * side <= 8 * limits.max_luma_ps
            && luma_ps * u64::from(needs.frame_rate) <= limits.max_luma_sr
            && needs.dpb_pictures <= max_dpb_pictures(luma_ps, limits.max_luma_ps)
            && needs.max_bitrate <= limits.max_br[1] * needs.bitrate_factor
    };
    let limits = LEVELS
        .iter()
        .find(fits)
        .unwrap_or(&LEVELS[LEVELS.len() - 1]);
    Level {
        idc: limits.level,
        is_high_tier: needs.max_bitrate > limits.max_br[0] * needs.bitrate_factor,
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
            dpb_pictures: 5,
            max_bitrate: 0,
            bitrate_factor: 1000,
        }
    }

    fn main_tier(idc: StdVideoH265LevelIdc) -> Level {
        Level {
            idc,
            is_high_tier: false,
        }
    }

    fn high_tier(idc: StdVideoH265LevelIdc) -> Level {
        Level {
            idc,
            is_high_tier: true,
        }
    }

    #[test]
    fn size_and_rate_need_their_levels() {
        assert_eq!(level_for(&needs(320, 256, 30)), main_tier(LEVEL_4_1));
        assert_eq!(level_for(&needs(1920, 1088, 60)), main_tier(LEVEL_4_1));
        assert_eq!(level_for(&needs(1920, 1088, 120)), main_tier(LEVEL_5_0));
        assert_eq!(level_for(&needs(3840, 2176, 30)), main_tier(LEVEL_5_0));
        assert_eq!(level_for(&needs(3840, 2176, 60)), main_tier(LEVEL_5_1));
        assert_eq!(level_for(&needs(7680, 4320, 30)), main_tier(LEVEL_6_0));
        assert_eq!(level_for(&needs(7680, 4320, 60)), main_tier(LEVEL_6_1));
    }

    #[test]
    fn a_long_side_needs_a_level_that_allows_it() {
        assert_eq!(level_for(&needs(4192, 64, 30)), main_tier(LEVEL_4_1));
        assert_eq!(level_for(&needs(4224, 64, 30)), main_tier(LEVEL_5_0));
    }

    #[test]
    fn a_larger_dpb_needs_a_higher_level() {
        let mut stream = needs(3840, 2176, 30);
        stream.dpb_pictures = 6;
        assert_eq!(level_for(&stream), main_tier(LEVEL_5_0));
        stream.dpb_pictures = 7;
        assert_eq!(level_for(&stream), main_tier(LEVEL_6_0));
    }

    #[test]
    fn the_bitrate_needs_its_tier_and_then_its_level() {
        let mut stream = needs(1920, 1088, 30);
        stream.max_bitrate = 20_000_000;
        assert_eq!(level_for(&stream), main_tier(LEVEL_4_1));
        stream.max_bitrate = 50_000_000;
        assert_eq!(level_for(&stream), high_tier(LEVEL_4_1));
        // 4:4:4 at 10 bits has 2.5 times the bitrate.
        stream.bitrate_factor = 2500;
        assert_eq!(level_for(&stream), main_tier(LEVEL_4_1));
        stream.bitrate_factor = 1000;
        stream.max_bitrate = 50_000_001;
        assert_eq!(level_for(&stream), high_tier(LEVEL_5_0));
    }

    #[test]
    fn too_much_for_any_level_is_the_highest() {
        assert_eq!(level_for(&needs(16384, 16384, 30)), main_tier(LEVEL_6_2));
    }
}
