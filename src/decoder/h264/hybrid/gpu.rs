//! The reconstruction passes of `shader/h264_hybrid.comp`, one after another for a picture.

use super::{EntropyDecoder, Format, Macroblock, Picture, invalid, tables, unsupported};
use crate::{
    decoder::hybrid::{self, Codec, Layout, Target, gpu::Slot},
    error::Result,
};
use std::num::NonZeroUsize;

/// H.264 at 4:2:0, 4:2:2 and 4:4:4 with 8 or 10 bits.
///
/// Frame pictures of I, P and B slices. Pictures come out by picture order count, and every
/// picture before an IDR picture or memory_management_control_operation 5 first. Those an IDR
/// picture's no_output_of_prior_pics_flag would drop come out as well.
pub type HybridDecoder = hybrid::HybridDecoder<EntropyDecoder>;

const RESIDUAL: usize = 0;
const INTRA: usize = 1;
const OUTPUT: usize = 2;
const FILTER: usize = 3;
const INTER: usize = 4;

impl Codec for EntropyDecoder {
    type Picture = Picture;
    const NAME: &'static str = "H.264";
    const PASSES: &'static [(&'static [u8], Option<u32>)] = &[
        (include_bytes!("../../../../shader/h264_residual.spv"), None),
        (include_bytes!("../../../../shader/h264_intra.spv"), None),
        (include_bytes!("../../../../shader/h264_output.spv"), None),
        (include_bytes!("../../../../shader/h264_filter.spv"), None),
        (include_bytes!("../../../../shader/h264_inter.spv"), None),
    ];

    /// Of the intra pass: the samples of each component and those around them.
    const SHARED_MEMORY: u32 = 4 * 3 * 17 * 25;
    /// A picture is predicted from the ones before it.
    const TOGETHER: usize = 1;

    fn new(threads: NonZeroUsize) -> Result<Self> {
        Self::new(threads, false)
    }
    fn submit(&mut self, access_unit: &[u8]) -> Result<bool> {
        self.submit_if(access_unit, admit).map(|()| true)
    }
    fn ready(&mut self) -> bool {
        self.ready()
    }
    fn receive(&mut self) -> Option<Result<Picture>> {
        self.receive()
    }
    fn recycle(&mut self, picture: Picture) {
        self.recycle(picture);
    }
    fn reset(&mut self) {
        self.reset();
    }

    fn layout(picture: &Picture) -> Layout {
        let format = &picture.format;
        let (width, height) = format.visible;
        let chroma = (
            if format.chroma == 3 { width } else { width / 2 },
            if format.chroma == 1 {
                height / 2
            } else {
                height
            },
        );
        Layout {
            planes: [(width, height), chroma, chroma],
            bit_depth: format.bit_depth,
            region: samples(format, picture.width, picture.height) as usize,
            regions: picture.regions,
            order: picture.order,
            reorder: picture.reorder,
            shown: true,
        }
    }
    fn independent(_: &Picture, _: &Picture) -> bool {
        false
    }

    fn reconstruct(slot: &mut Slot, targets: Vec<Target<Picture>>) -> Result<()> {
        let [target] = <[_; 1]>::try_from(targets).ok().expect("one picture");
        let Target {
            picture,
            pictures,
            planes,
        } = target;
        // The macroblocks point into one list of coefficients for the whole picture.
        let mut coefficients = 0;
        let slices = picture.slices.iter_mut().zip(&picture.filters);
        for (index, (slice, filter)) in slices.enumerate() {
            // There are fewer than 2^18 macroblocks, and so slices. An offset is -6 to 6.
            let [alpha, beta] = filter.offsets.map(|o| (o + 6) as u32);
            let word = index as u32
                | filter.disable << 18
                | alpha << 20
                | beta << 24
                | u32::from(filter.constrained_intra_pred) << 28;
            for macroblock in &mut slice.macroblocks {
                macroblock.first_coefficient += coefficients;
                macroblock.slice = word;
            }
            coefficients += slice.coefficients.len() as u32;
        }
        let (width, height) = (picture.width, picture.height);
        let format = &picture.format;
        let scales = tables::level_scale(&format.scaling);
        let samples = samples(format, width, height);
        let metadata = tables::LEVEL_SCALE as u32 + MACROBLOCK * width * height;
        // After the blocks' words, where each slice's weight table starts, then the tables.
        let mut tables = Vec::new();
        let mut motion = 0;
        if picture.inter {
            motion = MOTION * width * height + picture.slices.len() as u32;
            for slice in &picture.slices {
                tables.push(motion);
                motion += slice.weights.len() as u32;
            }
        }
        // A picture without a coefficient or motion still needs a buffer to bind.
        let words = [metadata, coefficients.max(1), samples, motion.max(1)].map(|n| n as usize);

        let slices = &picture.slices;
        let macroblocks = slices.iter().map(|s| words_of(&s.macroblocks));
        let mut uploads = vec![
            (0, std::iter::once(&scales[..]).chain(macroblocks).collect()),
            (1, slices.iter().map(|s| &s.coefficients[..]).collect()),
        ];
        if picture.inter {
            let blocks = slices.iter().map(|s| &s.motion[..]);
            let weights = slices.iter().map(|s| &s.weights[..]);
            uploads.push((3, blocks.chain([&tables[..]]).chain(weights).collect()));
        }
        let region = pictures.words();
        let groups = [width.max(height), height];
        slot.begin()?;
        slot.add(0, words, groups, uploads, pictures, &planes)?;
        slot.push(
            0,
            &[
                width,
                height,
                format.chroma,
                format.bit_depth[0],
                format.bit_depth[1],
                0,
                format.offset.0,
                format.offset.1,
                u32::from(picture.region),
                region,
            ],
        );
        slot.run(RESIDUAL, [width, height]);
        if picture.inter {
            slot.barrier();
            slot.run(INTER, [width, height]);
        }
        let waves = width + 2 * (height - 1);
        let run_wave = |pipeline, wave: u32| {
            slot.push(WAVE, &[wave]);
            // The rows y of the wave's macroblocks (wave - 2 * y, y).
            let first = (wave + 1).saturating_sub(width).div_ceil(2);
            let last = (wave / 2).min(height - 1);
            slot.run(pipeline, [last + 1 - first, 1]);
        };
        // The filter goes four waves behind. Prediction reads its neighbours before they
        // are filtered, and they are at most three waves back; the filter of a macroblock
        // changes itself and its left and upper neighbours, which are further back.
        const BEHIND: u32 = 4;
        let filtered = picture.filters.iter().any(|f| f.disable != 1);
        for wave in 0..waves + if filtered { BEHIND } else { 0 } {
            slot.barrier();
            if wave < waves {
                run_wave(INTRA, wave);
            }
            if filtered && wave >= BEHIND {
                run_wave(FILTER, wave - BEHIND);
            }
        }
        slot.barrier();
        let extent = planes[0].extent();
        let groups = [extent.width.div_ceil(8), extent.height.div_ceil(8)];
        slot.run(OUTPUT, groups);
        Ok(())
    }
}

fn admit(format: &Format) -> Result<()> {
    if format.chroma == 0 {
        return Err(unsupported("monochrome"));
    }
    if format.bypass {
        return Err(unsupported("lossless transform bypass"));
    }
    if !matches!(format.bit_depth, [8, 8] | [10, 10]) {
        return Err(unsupported("samples of other than 8 or 10 bits"));
    }
    if format.visible.0 == 0 || format.visible.1 == 0 {
        return Err(invalid("H.264 cropping rectangle leaves no picture"));
    }
    Ok(())
}

/// Words of samples of one picture: two to a word, in macroblocks of 384, 512 or 768.
fn samples(format: &Format, width: u32, height: u32) -> u32 {
    [192, 256, 384][format.chroma as usize - 1] * width * height
}

/// The byte offset of `wave` in the push constants.
const WAVE: u32 = 20;
/// Words of a [`Macroblock`], as the shader declares it.
const MACROBLOCK: u32 = 8;
/// Words of motion of a macroblock: those of its 16 blocks.
const MOTION: u32 = 16 * super::motion::WORDS as u32;

fn words_of(macroblocks: &[Macroblock]) -> &[u32] {
    const { assert!(size_of::<Macroblock>() == 4 * MACROBLOCK as usize) };
    // Eight words of integers, an enum and a bool of one byte each, without padding.
    unsafe {
        std::slice::from_raw_parts(
            macroblocks.as_ptr().cast(),
            MACROBLOCK as usize * macroblocks.len(),
        )
    }
}
