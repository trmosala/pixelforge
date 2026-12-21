//! The CPU half of a hybrid H.264 decoder, for the profiles no Vulkan Video device takes:
//! High 10, High 4:2:2 and High 4:4:4 Predictive. The CPU decodes the entropy (CABAC and
//! CAVLC) and the GPU reconstructs the picture from the symbols it writes.
//! [`HybridDecoder`] is the whole of it, for intra pictures so far.
//!
//! [`EntropyDecoder`] reads parameter sets and slice headers on the caller's thread and
//! parses slices on a pool of its own, one task a slice, so the slices of one picture and
//! whole pictures are parsed side by side. Pictures come back in the order they went in.
//!
//! Frame macroblocks only, in I, P and B slices. Fields, macroblock adaptive frames,
//! separate colour planes, slice groups, data partitioning, redundant pictures and SP and
//! SI slices are refused.
//!
//! The module is public for this crate's own tests and tools. Its names and the layout of
//! the symbols change with the decoder built on them.

mod decoder;
mod gpu;
mod pool;
mod slice;
mod spec_tables;
mod tables;

pub use decoder::{HybridDecoder, HybridFrame};
pub use slice::{LEVEL_SHIFT, Macroblock, MacroblockKind, SliceSymbols};

use super::parser::{self, NalType, NalUnit, Pps, SliceType, Sps};
use crate::error::{PixelForgeError, Result};
use pool::Pool;
use slice::{Kind, SliceInfo};
use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
};

fn invalid(message: impl Into<String>) -> PixelForgeError {
    PixelForgeError::InvalidInput(message.into())
}
fn unsupported(message: &str) -> PixelForgeError {
    PixelForgeError::Unsupported(format!("H.264 hybrid decoder: {message}"))
}

/// The coded pictures of an Annex B stream, each with the parameter sets before it.
pub fn access_units(stream: &[u8]) -> Vec<&[u8]> {
    let starts = super::picture_starts(stream);
    let ends = starts.iter().skip(1).copied().chain([stream.len()]);
    starts
        .iter()
        .zip(ends)
        .map(|(&a, b)| &stream[a..b])
        .collect()
}

/// The symbols of one picture.
#[derive(Debug)]
pub struct Picture {
    /// An IDR picture.
    pub key: bool,
    pub cabac: bool,
    /// In macroblocks.
    pub width: u32,
    pub height: u32,
    /// In macroblock order. Between them they hold every macroblock once.
    pub slices: Vec<SliceSymbols>,
    /// Of each slice.
    filters: Vec<Filter>,
    format: Format,
}

/// The deblocking filter of a slice.
#[derive(Debug, Clone, Copy, Default)]
struct Filter {
    /// disable_deblocking_filter_idc: 0 for every edge, 1 for none, 2 for those within the
    /// slice.
    disable: u32,
    /// slice_alpha_c0_offset_div2 and slice_beta_offset_div2.
    offsets: [i32; 2],
}

/// What the reconstruction needs beside the symbols, the same for every slice.
#[derive(Debug, Clone, PartialEq)]
struct Format {
    /// ChromaArrayType.
    chroma: u32,
    bit_depth: [u32; 2],
    /// The cropping rectangle in luma samples.
    offset: (u32, u32),
    visible: (u32, u32),
    /// qpprime_y_zero_transform_bypass_flag.
    bypass: bool,
    scaling: tables::Scaling,
}

impl Picture {
    /// Of a checked decoder: the hash over every slice's, and the symbols of all of them.
    pub fn checksum(&self) -> (u32, u64) {
        self.slices.iter().fold((0, 0), |(hash, symbols), slice| {
            let hash: u32 = hash;
            (
                hash.rotate_left(1) ^ slice.checksum,
                symbols + slice.symbols,
            )
        })
    }
}

/// Parameter sets, kept from one picture to the next.
#[derive(Default)]
struct Headers {
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
}

/// Decodes the entropy of whole pictures on a pool of threads.
pub struct EntropyDecoder {
    headers: Headers,
    pool: Pool,
    pending: VecDeque<(Picture, pool::Ticket)>,
}

impl EntropyDecoder {
    /// `checked` also counts and hashes the syntax elements of every slice, to compare
    /// them with another parser's. It makes parsing slower.
    pub fn new(threads: NonZeroUsize, checked: bool) -> Result<Self> {
        Ok(Self {
            headers: Headers::default(),
            pool: Pool::new(threads, checked)?,
            pending: VecDeque::new(),
        })
    }

    /// Queue one coded picture, an Annex B access unit with any parameter sets before it.
    /// Never waits for a parse. Every picture queued holds memory for its symbols, so the
    /// caller bounds how many are [`pending`](Self::pending). After an error the picture is
    /// not queued and the ones before it are unharmed.
    pub fn submit(&mut self, access_unit: &[u8]) -> Result<()> {
        self.submit_if(access_unit, |_, _| Ok(()))
    }

    /// [`submit`](Self::submit), where `admit` can still refuse the picture by its format
    /// and whether all its slices are I slices.
    fn submit_if(
        &mut self,
        access_unit: &[u8],
        admit: impl FnOnce(&Format, bool) -> Result<()>,
    ) -> Result<()> {
        let mut slices: Vec<(SliceInfo, &[u8])> = Vec::new();
        let mut format: Option<Format> = None;
        let mut key = false;
        for nal in parser::iter_nal_units(access_unit) {
            match nal.nal_type {
                NalType::Sps => {
                    let sps = parser::parse_sps(nal.payload())?;
                    self.headers.sps.insert(sps.sps_id, sps);
                }
                NalType::Pps => {
                    let sps = &self.headers.sps;
                    let chroma = |id| sps.get(&id).map(|sps| sps.chroma_format_idc);
                    let pps = parser::parse_pps(nal.payload(), chroma)?;
                    self.headers.pps.insert(pps.pps_id, pps);
                }
                NalType::Slice | NalType::IdrSlice => {
                    key |= nal.nal_type == NalType::IdrSlice;
                    let (info, own) = self.headers.slice(&nal)?;
                    if let Some((first, _)) = slices.first()
                        && (first.width, first.size, first.cabac)
                            != (info.width, info.size, info.cabac)
                    {
                        return Err(invalid(
                            "H.264 picture: its slices disagree on size or entropy coder",
                        ));
                    }
                    // Two picture parameter sets may give the slices of a picture different
                    // scaling lists. No encoder is known to.
                    if *format.get_or_insert_with(|| own.clone()) != own {
                        return Err(unsupported("slices of different formats or scaling lists"));
                    }
                    slices.push((info, nal.payload()));
                }
                NalType::Other(2..=4) => return Err(unsupported("data partitioning")),
                _ => {}
            }
        }
        // Every slice ends where the next one starts, so that none can write more than its
        // own part of the picture.
        let mut end = match slices.first() {
            Some((first, _)) => first.size,
            None => return Err(invalid("H.264 access unit without a slice")),
        };
        for (slice, _) in slices.iter_mut().rev() {
            if slice.first >= end {
                return Err(invalid(
                    "H.264 picture: its slices are not in the order of their macroblocks",
                ));
            }
            slice.end = end;
            end = slice.first;
        }
        if end != 0 {
            return Err(invalid("H.264 picture: its first slice is missing"));
        }
        let (first, _) = &slices[0];
        let format = format.expect("a slice sets it");
        admit(&format, slices.iter().all(|(s, _)| s.kind == Kind::I))?;
        let picture = Picture {
            key,
            cabac: first.cabac,
            width: first.width as u32,
            height: (first.size / first.width) as u32,
            slices: Vec::new(),
            filters: slices.iter().map(|(info, _)| info.filter).collect(),
            format,
        };
        self.pending.push_back((picture, self.pool.submit(slices)));
        Ok(())
    }

    /// Pictures queued and not received.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// Whether [`receive`](Self::receive) would return the oldest queued picture at once.
    fn ready(&mut self) -> bool {
        let oldest = self.pending.front_mut();
        oldest.is_some_and(|(_, ticket)| ticket.ready())
    }

    /// Wait for the oldest queued picture. None when nothing is queued.
    pub fn receive(&mut self) -> Option<Result<Picture>> {
        let (mut picture, ticket) = self.pending.pop_front()?;
        Some(ticket.wait().map(|slices| {
            picture.slices = slices;
            picture
        }))
    }

    /// Hand a picture's memory back for later ones.
    pub fn recycle(&mut self, picture: Picture) {
        self.pool.recycle(picture.slices);
    }

    /// Drop every queued picture, as for a seek: tasks that have not started are dropped,
    /// and a running one stops at its next macroblock row. Waits for those. Parameter sets
    /// are kept.
    pub fn reset(&mut self) {
        self.pool.cancel();
        for (_, ticket) in self.pending.drain(..) {
            // Whatever it holds was superseded, an error as well.
            let _ = ticket.wait();
        }
    }
}

impl Headers {
    /// The parameter sets a slice names: pic_parameter_set_id is its third element.
    fn parameters(&self, payload: &[u8]) -> Result<(&Pps, &Sps)> {
        let mut r = crate::decoder::bitreader::BitReader::new(payload);
        let (_first_mb, _slice_type, id) = (r.ue()?, r.ue()?, r.ue()?);
        let pps = u8::try_from(id).ok().and_then(|id| self.pps.get(&id));
        let pps = pps.ok_or_else(|| {
            invalid(format!(
                "H.264 slice names picture parameter set {id}, which was not sent"
            ))
        })?;
        let sps = self.sps.get(&pps.sps_id).ok_or_else(|| {
            invalid("H.264 picture parameter set names a sequence parameter set that was not sent")
        })?;
        Ok((pps, sps))
    }

    fn slice(&self, nal: &NalUnit) -> Result<(SliceInfo, Format)> {
        let (pps, sps) = self.parameters(nal.payload())?;
        if !sps.frame_mbs_only_flag {
            return Err(unsupported("field and macroblock adaptive frame coding"));
        }
        if sps.separate_colour_plane_flag {
            return Err(unsupported("separate colour planes"));
        }
        if pps.redundant_pic_cnt_present_flag {
            return Err(unsupported("redundant pictures"));
        }
        let (header, mut r, active) = parser::parse_slice_header_reader(nal, sps, pps)?;
        let used = match header.slice_type {
            SliceType::P => 1,
            SliceType::B => 2,
            _ => 0,
        };
        if active[..used].iter().any(|minus1| *minus1 > 15) {
            return Err(invalid(
                "H.264 slice header: more than 16 active references in a frame",
            ));
        }
        let kind = match header.slice_type {
            SliceType::P => Kind::P,
            SliceType::B => Kind::B,
            SliceType::I => Kind::I,
            SliceType::Sp | SliceType::Si => return Err(unsupported("SP and SI slices")),
        };
        // The rest of slice_header( ), 7.3.3.
        let cabac = pps.entropy_coding_mode_flag;
        let mut context_variant = 0;
        if cabac && kind != Kind::I {
            context_variant = 1 + r.ue()? as usize;
            if context_variant > 3 {
                return Err(invalid("H.264 slice header: cabac_init_idc above 2"));
            }
        }
        let bit_depth =
            [sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8].map(|d| 8 + u32::from(d));
        let qp = i64::from(r.se()?) + 26 + i64::from(pps.pic_init_qp_minus26);
        if qp > 51 || qp < -6 * (i64::from(bit_depth[0]) - 8) {
            return Err(invalid("H.264 slice header: the quantizer is out of range"));
        }
        let chroma_qp_offset = [
            pps.chroma_qp_index_offset,
            pps.second_chroma_qp_index_offset,
        ]
        .map(i32::from);
        if chroma_qp_offset.iter().any(|o| !(-12..=12).contains(o)) {
            return Err(invalid(
                "H.264 picture parameter set: a chroma quantizer offset is out of range",
            ));
        }
        let mut filter = Filter::default();
        if pps.deblocking_filter_control_present_flag {
            filter.disable = r.ue()?;
            if filter.disable != 1 {
                filter.offsets = [r.se()?, r.se()?];
            }
            if filter.disable > 2 || filter.offsets.iter().any(|o| !(-6..=6).contains(o)) {
                return Err(invalid(
                    "H.264 slice header: the deblocking filter is out of range",
                ));
            }
        }
        // cabac_alignment_one_bit
        let start_bit = match cabac {
            true => r.position().next_multiple_of(8),
            false => r.position(),
        };
        // The largest frame of any level is 139,264 macroblocks, and at most 1,055 on a side
        // (Table A-1 and A.3.1, level 6.2). An unchecked size would overflow, or reserve
        // memory for a picture no stream can have.
        let width = sps.pic_width_in_mbs_minus1.saturating_add(1);
        let height = sps.pic_height_in_map_units_minus1.saturating_add(1);
        if width.max(height) > 1055 || width * height > 139_264 {
            return Err(invalid(
                "H.264 sequence parameter set: the picture is larger than any level allows",
            ));
        }
        let size = width * height;
        if header.first_mb_in_slice >= size {
            return Err(invalid(
                "H.264 slice header: first_mb_in_slice is outside the picture",
            ));
        }
        let format = Format {
            chroma: sps.chroma_format_idc.into(),
            bit_depth,
            offset: sps.display_offset(),
            visible: sps.display_dimensions(),
            bypass: sps.qpprime_y_zero_transform_bypass_flag,
            scaling: tables::scaling(sps, pps),
        };
        let info = SliceInfo {
            cabac,
            kind,
            transform_8x8: pps.transform_8x8_mode_flag,
            direct_8x8_inference: sps.direct_8x8_inference_flag,
            constrained_intra_pred: pps.constrained_intra_pred_flag,
            chroma: sps.chroma_format_idc.into(),
            bit_depth,
            first: header.first_mb_in_slice as usize,
            width: width as usize,
            size: size as usize,
            // Of the picture, until the next slice is known.
            end: size as usize,
            reference_count: active.map(|minus1| minus1 + 1),
            qp: qp as i32,
            chroma_qp_offset,
            context_variant,
            start_bit,
            filter,
        };
        Ok((info, format))
    }
}
