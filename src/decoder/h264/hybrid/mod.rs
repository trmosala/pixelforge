//! The CPU half of a hybrid H.264 decoder, for the profiles no Vulkan Video device takes:
//! High 10, High 4:2:2 and High 4:4:4 Predictive. The CPU decodes the entropy (CABAC and
//! CAVLC) and the GPU reconstructs the picture from the symbols it writes.
//! [`HybridDecoder`] is the whole of it.
//!
//! [`EntropyDecoder`] reads parameter sets and slice headers on the caller's thread, keeps
//! the reference pictures and builds each slice's reference lists there, and parses slices
//! on a pool of its own, one task a slice, so the slices of one picture and whole pictures
//! are parsed side by side. A slice's motion is derived as it is parsed; one that predicts
//! directly waits for the motion of the picture it takes it from. Pictures come back in the
//! order they went in.
//!
//! Frame macroblocks only, in I, P and B slices. Fields, macroblock adaptive frames,
//! separate colour planes, slice groups, data partitioning, redundant pictures and SP and
//! SI slices are refused.
//!
//! The module is public for this crate's own tests and tools. Its names and the layout of
//! the symbols change with the decoder built on them.

mod gpu;
mod motion;
mod pool;
mod slice;
mod spec_tables;
mod tables;

pub use crate::decoder::hybrid::HybridFrame;
pub use gpu::HybridDecoder;
pub use slice::{LEVEL_SHIFT, Macroblock, MacroblockKind, SliceSymbols};

use super::dpb::{DecodeDpb, MAX_DPB_SLOTS, PictureState};
use super::parser::{self, InterHeader, Mmco, NalType, NalUnit, Pps, SliceHeader, SliceType, Sps};
use crate::decoder::parse_pool::{Pool, Ticket};
use crate::error::{PixelForgeError, Result};
use motion::{Field, Publish, Reference, SliceInter, Weighting};
use slice::{Kind, SliceInfo};
use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::Arc,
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
    /// Whether a slice is a P or B slice, which gives every slice motion.
    inter: bool,
    /// The picture's region of the GPU's picture buffer, and how many it has.
    region: u8,
    regions: usize,
    /// Output order: pictures go out by it, at most `reorder` of them held back.
    order: (u64, i32),
    reorder: usize,
}

/// The deblocking filter of a slice, and what else the GPU passes need of it.
#[derive(Debug, Clone, Copy, Default)]
struct Filter {
    /// disable_deblocking_filter_idc: 0 for every edge, 1 for none, 2 for those within the
    /// slice.
    disable: u32,
    /// slice_alpha_c0_offset_div2 and slice_beta_offset_div2.
    offsets: [i32; 2],
    /// constrained_intra_pred_flag of its picture parameter set.
    constrained_intra_pred: bool,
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
    dpb: Dpb,
    pool: Pool<pool::Slice>,
    checked: bool,
    pending: VecDeque<(Picture, Ticket<SliceSymbols>)>,
}

impl EntropyDecoder {
    /// `checked` also counts and hashes the syntax elements of every slice, to compare
    /// them with another parser's. It makes parsing slower.
    pub fn new(threads: NonZeroUsize, checked: bool) -> Result<Self> {
        Ok(Self {
            headers: Headers::default(),
            dpb: Dpb::default(),
            pool: Pool::new(threads, "h264-entropy")?,
            checked,
            pending: VecDeque::new(),
        })
    }

    /// Queue one coded picture, an Annex B access unit with any parameter sets before it.
    /// Never waits for a parse. Every picture queued holds memory for its symbols, so the
    /// caller bounds how many are [`pending`](Self::pending). After an error the picture is
    /// not queued and the ones before it are unharmed, but the reference pictures may not
    /// be what later ones expect: [`reset`](Self::reset), and go on from an IDR picture.
    pub fn submit(&mut self, access_unit: &[u8]) -> Result<()> {
        self.submit_if(access_unit, |_| Ok(()))
    }

    /// [`submit`](Self::submit), where `admit` can still refuse the picture by its format.
    fn submit_if(
        &mut self,
        access_unit: &[u8],
        admit: impl FnOnce(&Format) -> Result<()>,
    ) -> Result<()> {
        let mut slices: Vec<(SliceInfo, &[u8])> = Vec::new();
        let mut headers: Vec<Header> = Vec::new();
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
                    let (info, own, header) = self.headers.slice(&nal)?;
                    if let Some(first) = headers.first()
                        && (first.nal_type, first.sps_id) != (header.nal_type, header.sps_id)
                    {
                        return Err(invalid(
                            "H.264 picture: its slices disagree on IDR or sequence parameter set",
                        ));
                    }
                    headers.push(header);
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
        let format = format.expect("a slice sets it");
        admit(&format)?;
        let inter = slices.iter().any(|(s, _)| s.kind != Kind::I);
        let first = &headers[0];
        let sps = self
            .headers
            .sps
            .get(&first.sps_id)
            .expect("a slice found it");
        let place = self.dpb.begin(first, sps, !inter)?;
        let field = Arc::new(Field::new(slices.iter().map(|(s, _)| s.first).collect()));
        if inter {
            for ((info, _), header) in slices.iter_mut().zip(&headers) {
                let lists = match info.kind {
                    Kind::I => Default::default(),
                    kind => self.dpb.lists(&place, header, sps, kind == Kind::B)?,
                };
                info.inter = Some(Arc::new(SliceInter {
                    lists,
                    direct_spatial: header.inter.direct_spatial_mv_pred,
                    poc: place.poc,
                    weighting: header.weighting.clone(),
                }));
            }
        }
        let (first, _) = &slices[0];
        let picture = Picture {
            key,
            cabac: first.cabac,
            width: first.width as u32,
            height: (first.size / first.width) as u32,
            slices: Vec::new(),
            filters: slices.iter().map(|(info, _)| info.filter).collect(),
            format,
            inter,
            region: place.slot,
            regions: self.dpb.regions,
            order: (0, 0),
            // No more than a DPB holds (C.4.5.3), whatever the VUI says.
            reorder: sps.reorder_depth().0.min(MAX_DPB_SLOTS - 1),
        };
        let order = self.dpb.end(place, sps, field.clone());
        let picture = Picture { order, ..picture };
        let jobs = slices
            .into_iter()
            .enumerate()
            .map(|(slice, (info, payload))| {
                let job = pool::Slice {
                    info,
                    checked: self.checked,
                    publish: Some(Publish {
                        field: field.clone(),
                        slice,
                    }),
                };
                (job, [payload])
            });
        self.pending
            .push_back((picture, self.pool.submit(jobs.collect())));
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
        self.dpb = Dpb::default();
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

    fn slice(&self, nal: &NalUnit) -> Result<(SliceInfo, Format, Header)> {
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
        let (header, mut r, inter) = parser::parse_slice_header_reader(nal, sps, pps)?;
        let active = inter.active_minus1;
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
        let mut filter = Filter {
            constrained_intra_pred: pps.constrained_intra_pred_flag,
            ..Filter::default()
        };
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
            inter: None,
        };
        let weighting = match (kind, pps.weighted_pred_flag, pps.weighted_bipred_idc) {
            (Kind::P, true, _) | (Kind::B, _, 1) => {
                Weighting::Explicit(inter.weights.clone().expect("the header has the table"))
            }
            (Kind::B, _, 2) => Weighting::Implicit,
            _ => Weighting::Default,
        };
        let header = Header {
            nal_type: nal.nal_type,
            ref_idc: nal.ref_idc,
            sps_id: pps.sps_id,
            header,
            inter,
            weighting,
        };
        Ok((info, format, header))
    }
}

/// What the reference lists of a slice are built from.
struct Header {
    nal_type: NalType,
    ref_idc: u8,
    sps_id: u8,
    header: SliceHeader,
    inter: InterHeader,
    weighting: Weighting,
}

/// A reference picture's own state beside the one [`DecodeDpb`] keeps.
#[derive(Clone)]
struct Held {
    id: u32,
    /// PicOrderCnt( ) of the frame, 0 after memory_management_control_operation 5.
    poc: i32,
    field: Arc<Field>,
}

/// The decoded picture buffer of the hybrid decoder. Its DPB slots are the regions of the
/// GPU's picture buffer: a picture's GPU work runs after that of every picture before it,
/// so a region can be used again as soon as the picture in it is not a reference.
struct Dpb {
    dpb: DecodeDpb,
    /// One more than max_num_ref_frames, for the picture being decoded.
    regions: usize,
    pictures: [Option<Held>; MAX_DPB_SLOTS],
    next_id: u32,
    /// Grows at each IDR picture and memory_management_control_operation 5: the pictures
    /// before go out first.
    epoch: u64,
    /// PrevRefFrameNum, None before the first IDR picture.
    previous: Option<u32>,
    /// The sequence parameter set of the last IDR picture, which only another may change.
    sps: Option<Sps>,
}

impl Default for Dpb {
    fn default() -> Self {
        Self {
            dpb: DecodeDpb::new(1, Arc::default()),
            regions: 1,
            pictures: Default::default(),
            next_id: 0,
            epoch: 0,
            previous: None,
            sps: None,
        }
    }
}

/// The picture being decoded.
struct Place {
    slot: u8,
    state: PictureState,
    /// PicOrderCnt( CurrPic ) as decoded, the lesser of its fields'.
    poc: i32,
    /// frame_num, which is CurrPicNum.
    frame_num: u32,
}

impl Dpb {
    /// The current picture's POC and region (8.2.1), before its slices' lists are built.
    fn begin(&mut self, first: &Header, sps: &Sps, intra: bool) -> Result<Place> {
        let header = &first.header;
        if first.nal_type == NalType::IdrSlice {
            if usize::from(sps.max_num_ref_frames) >= MAX_DPB_SLOTS {
                return Err(invalid("H.264 sequence: more than 16 reference frames"));
            }
            let regions = usize::from(sps.max_num_ref_frames.max(1)) + 1;
            if regions != self.regions {
                *self = Self {
                    dpb: DecodeDpb::new(regions, Arc::default()),
                    regions,
                    next_id: self.next_id,
                    epoch: self.epoch,
                    ..Self::default()
                };
            }
        } else {
            let previous = self.previous.ok_or_else(|| {
                unsupported("a stream or a reset that goes on without an IDR picture")
            })?;
            // The reference regions are laid out for the IDR picture's sequence.
            if self.sps.as_ref() != Some(sps) {
                return Err(invalid(
                    "H.264 picture: the sequence parameter set changes without an IDR picture",
                ));
            }
            if header.frame_num != previous
                && header.frame_num != (previous + 1) % sps.max_frame_num()
            {
                return Err(unsupported("gaps in frame_num"));
            }
        }
        let state = self
            .dpb
            .begin_picture(first.nal_type, first.ref_idc, header, sps, intra)?;
        let slot = self.dpb.try_allocate_slot().ok_or_else(|| {
            invalid("H.264 picture: more reference pictures than max_num_ref_frames")
        })?;
        let mmco5 = state.marking.ops.contains(&Mmco::ForgetAll) && first.ref_idc != 0;
        if mmco5 && sps.pic_order_cnt_type == 0 {
            self.dpb.rebase_top_field(first.inter.bottom_delta);
        }
        if first.nal_type == NalType::IdrSlice {
            self.sps = Some(sps.clone());
        }
        let poc = state
            .coded_poc
            .saturating_add(first.inter.bottom_delta.min(0));
        Ok(Place {
            slot,
            state,
            poc,
            frame_num: header.frame_num,
        })
    }

    /// RefPicList0 and, for a B slice, RefPicList1 (8.2.4).
    fn lists(
        &self,
        place: &Place,
        header: &Header,
        sps: &Sps,
        b: bool,
    ) -> Result<[Vec<Option<Reference>>; 2]> {
        let max = sps.max_frame_num() as i32;
        let current = place.frame_num as i32;
        // PicNum of a short-term frame (8-28), LongTermPicNum of a long-term one.
        let number = |r: &super::dpb::RefPicture| match r.long_term {
            true => r.long_term_frame_idx as i32,
            false if i32::from(r.frame_num) > current => i32::from(r.frame_num) - max,
            false => i32::from(r.frame_num),
        };
        let mut references = Vec::new();
        for r in self.dpb.references() {
            let held = self.pictures[usize::from(r.slot)]
                .as_ref()
                .ok_or_else(|| invalid("H.264 decode: a reference picture has no state"))?;
            let reference = Reference {
                region: r.slot,
                id: held.id,
                poc: held.poc,
                long_term: r.long_term,
                field: held.field.clone(),
            };
            references.push((reference, number(r)));
        }
        let (mut short, mut long): (Vec<_>, Vec<_>) =
            references.into_iter().partition(|(r, _)| !r.long_term);
        long.sort_by_key(|(_, n)| *n);
        let poc = place.poc;
        let initial: [Vec<_>; 2] = match b {
            // 8.2.4.2.1: by PicNum, the highest first.
            false => {
                short.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                [short.into_iter().chain(long).collect(), Vec::new()]
            }
            // 8.2.4.2.3: before the current picture by POC down, after it by POC up.
            true => {
                short.sort_by_key(|(r, _)| r.poc);
                let before = short.iter().filter(|(r, _)| r.poc < poc).rev();
                let after = short.iter().filter(|(r, _)| r.poc > poc);
                let l0 = before.clone().chain(after.clone()).chain(&long);
                let l0: Vec<_> = l0.cloned().collect();
                let mut l1: Vec<_> = after.chain(before).chain(&long).cloned().collect();
                let same = l0
                    .iter()
                    .map(|(r, _)| r.id)
                    .eq(l1.iter().map(|(r, _)| r.id));
                if l1.len() > 1 && same {
                    l1.swap(0, 1);
                }
                [l0, l1]
            }
        };
        let mut lists: [Vec<Option<Reference>>; 2] = Default::default();
        for (l, initial) in initial.into_iter().enumerate() {
            if l == 1 && !b {
                break;
            }
            let active = header.inter.active_minus1[l] as usize + 1;
            let modifications = &header.inter.modifications[l];
            lists[l] = modify(initial, active, modifications, current, max)?;
        }
        Ok(lists)
    }

    /// Mark the reference pictures after the current one (8.2.5), and return its output
    /// order.
    fn end(&mut self, place: Place, sps: &Sps, field: Arc<Field>) -> (u64, i32) {
        let Place {
            slot, state, poc, ..
        } = place;
        self.dpb.end_picture(slot, &state, sps);
        let reset = state.is_reference && state.marking.ops.contains(&Mmco::ForgetAll);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        // After memory_management_control_operation 5 the picture's POC is 0 (8.2.1).
        let kept = if reset { 0 } else { poc };
        self.pictures[usize::from(slot)] = state.is_reference.then(|| Held {
            id,
            poc: kept,
            field,
        });
        if state.is_reference {
            self.previous = Some(u32::from(state.frame_num));
        }
        if state.is_idr || reset {
            self.epoch += 1;
        }
        (self.epoch, kept)
    }
}

/// The initial list `initial` with ref_pic_list_modification( ) (8.2.4.3), `active`
/// entries long.
fn modify(
    initial: Vec<(Reference, i32)>,
    active: usize,
    modifications: &[(u32, u32)],
    current: i32,
    max: i32,
) -> Result<Vec<Option<Reference>>> {
    let missing = || invalid("H.264 slice header: a list modification names no reference picture");
    let mut list: Vec<Option<(Reference, i32)>> = initial.iter().cloned().map(Some).collect();
    list.resize(active, None);
    let mut predicted = current;
    for (index, &(idc, value)) in modifications.iter().enumerate() {
        let wanted = match idc {
            0 | 1 => {
                if value >= max as u32 {
                    return Err(invalid(
                        "H.264 slice header: abs_diff_pic_num_minus1 is out of range",
                    ));
                }
                let difference = value as i32 + 1;
                let mut no_wrap = match idc {
                    0 => predicted - difference,
                    _ => predicted + difference,
                };
                if no_wrap < 0 {
                    no_wrap += max;
                } else if no_wrap >= max {
                    no_wrap -= max;
                }
                predicted = no_wrap;
                let number = if no_wrap > current {
                    no_wrap - max
                } else {
                    no_wrap
                };
                initial
                    .iter()
                    .find(|(r, n)| !r.long_term && *n == number)
                    .ok_or_else(missing)?
            }
            _ => initial
                .iter()
                .find(|(r, n)| r.long_term && *n == value as i32)
                .ok_or_else(missing)?,
        };
        if index >= active {
            return Err(invalid(
                "H.264 slice header: more list modifications than entries",
            ));
        }
        list.insert(index, Some(wanted.clone()));
        let id = wanted.0.id;
        if let Some(later) = list[index + 1..]
            .iter()
            .position(|e| e.as_ref().is_some_and(|(r, _)| r.id == id))
        {
            list.remove(index + 1 + later);
        }
        list.truncate(active);
    }
    Ok(list.into_iter().map(|e| e.map(|(r, _)| r)).collect())
}
