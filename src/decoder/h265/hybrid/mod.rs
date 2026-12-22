//! The CPU half of a hybrid H.265 decoder, for 4:2:2, which no Vulkan Video device takes. The
//! CPU decodes the entropy and the GPU reconstructs the picture from the symbols it writes.
//!
//! [`EntropyDecoder`] reads parameter sets and slice segment headers on the caller's thread
//! and parses slice data on a pool of its own, one task a substream: a slice, the part of one
//! in a tile, or in a row of coding tree blocks under wavefront parallel processing. The
//! substreams of one picture and whole pictures are parsed side by side. A wavefront row
//! follows the one above it, and gives its thread up while it waits for it. No syntax element
//! depends on another picture. [`HybridDecoder`] also keeps the reference pictures, and derives
//! the motion as it parses, which can follow that of another picture in the same way. Pictures
//! come back in the order they went in.
//!
//! 4:0:0, 4:2:0 and 4:2:2. 4:4:4, the coding tools of the Range Extensions that the 4:2:2
//! profiles of A.3.5 do not have, and later extensions are refused.
//!
//! Samples are those of the specification. FFmpeg's differ from it in a few combinations of slice
//! and filter syntax that no stream at hand has; the code names the places where that was found.
//!
//! The module is public for this crate's own tests and tools. Its names and the layout of the
//! symbols change with the decoder built on them.

mod gpu;
mod motion;
mod plan;
mod slice;
mod spec_tables;
mod tables;
#[cfg(test)]
mod tests;

pub use crate::decoder::hybrid::HybridFrame;
pub use gpu::HybridDecoder;
pub use plan::Plan;
pub use slice::{
    BYPASS, INTRA, LEVEL_SHIFT, PCM, Prediction, Sao, SubstreamSymbols, Transform, TreeBlock,
};

use super::{
    dpb::{DecodeDpb, MAX_DPB_SLOTS, PictureDecision, PictureState},
    parser::{self, NalType, NalUnit, Reader},
    pps::Pps,
    slice::{self as header, SliceHeader, SliceType},
    sps::{Sps, SpsRangeExtension},
};
use crate::{
    decoder::parse_pool::{Pool, Ticket},
    error::{PixelForgeError, Result},
};
use motion::{Field, Lines, Reference, SliceInter};
use slice::{ChromaOffsets, Kind, Pcm, Piece, Row, Setup, SliceFilter, SliceInfo, Substream};
use std::{
    collections::{HashMap, VecDeque},
    fmt,
    num::NonZeroUsize,
    sync::{Arc, atomic::AtomicU32},
};

fn invalid(message: impl fmt::Display) -> PixelForgeError {
    PixelForgeError::InvalidInput(format!("H.265 picture: {message}"))
}
fn unsupported(message: &str) -> PixelForgeError {
    PixelForgeError::Unsupported(format!("H.265 hybrid decoder: {message}"))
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
    /// An intra random access point.
    pub key: bool,
    /// In luma samples, before cropping.
    pub width: u32,
    pub height: u32,
    /// Coding tree blocks.
    pub blocks: u32,
    /// In decoding order. Between them they hold every coding tree block once.
    pub substreams: Vec<SubstreamSymbols>,
    /// Those its slices name. Later pictures may have others by the same number.
    sps: Sps,
    pps: Pps,
    /// Of each slice.
    filters: Vec<SliceFilter>,
    /// Of each slice, [`weights`]. Empty without explicit weights.
    weights: Vec<Vec<u32>>,
    /// Whether a slice is a P or B slice.
    inter: bool,
    /// Where it is among the others, for the GPU.
    place: Place,
}

/// What reconstruction needs to know of the other pictures.
#[derive(Debug, Clone, Default)]
struct Place {
    /// The picture's region of the GPU's picture buffer, None if no picture is predicted from
    /// it, and a bit for each region that it is predicted from.
    region: Option<u8>,
    references: u32,
    /// Output order, and pic_output_flag.
    order: (u64, i32),
    shown: bool,
}

impl Place {
    /// Whether the picture can be reconstructed side by side with `before`, one of those before
    /// it. Both may be of one region: by the time the later one takes it nobody refers to the
    /// earlier one, whose samples then need not be stored.
    fn independent(&self, before: &Self) -> bool {
        let refers = |to: Option<u8>, references: u32| to.is_some_and(|r| references >> r & 1 != 0);
        !refers(before.region, self.references) && !refers(self.region, before.references)
    }
}

impl Picture {
    /// Of a checked decoder: the hash over every substream's, the bins of all of them and the
    /// sum over their coefficients.
    pub fn checksum(&self) -> (u32, u64, u32) {
        self.substreams.iter().fold((0u32, 0, 0u32), |all, s| {
            (
                all.0.rotate_left(1) ^ s.checksum,
                all.1 + s.bins,
                all.2.wrapping_add(s.coefficient_sum),
            )
        })
    }
}

/// Decodes the entropy of whole pictures on a pool of threads.
pub struct EntropyDecoder {
    headers: Headers,
    pool: Pool<Substream>,
    checked: bool,
    /// To reconstruct the pictures. None to parse alone.
    dpb: Option<Dpb>,
    pending: VecDeque<(Picture, Ticket<SubstreamSymbols>)>,
}

impl EntropyDecoder {
    /// `checked` also counts the bins and hashes the syntax elements of every substream, to
    /// compare them with another parser's. It makes parsing slower.
    pub fn new(threads: NonZeroUsize, checked: bool) -> Result<Self> {
        Ok(Self {
            headers: Headers::default(),
            pool: Pool::new(threads, "h265-entropy")?,
            checked,
            dpb: None,
            pending: VecDeque::new(),
        })
    }

    /// Queue one coded picture, an Annex B access unit with any parameter sets before it.
    /// Never waits for a parse. Every picture queued holds memory for its symbols, so the
    /// caller bounds how many are [`pending`](Self::pending). After an error the picture is
    /// not queued and the ones before it are unharmed.
    pub fn submit(&mut self, access_unit: &[u8]) -> Result<()> {
        self.submit_if(access_unit, |_| Ok(())).map(drop)
    }

    /// [`submit`](Self::submit), where `admit` can still refuse the picture by its sequence. To
    /// reconstruct pictures, those that lead a random access point and refer to ones before it
    /// are left out, as are those before the first one: false says so.
    fn submit_if(
        &mut self,
        access_unit: &[u8],
        admit: impl Fn(&Sps) -> Result<()>,
    ) -> Result<bool> {
        let mut layout: Option<Layout> = None;
        let mut skipped = false;
        for nal in parser::iter_nal_units(access_unit) {
            if nal.header.layer_id != 0 {
                continue;
            }
            match nal.nal_type() {
                NalType::Sps => {
                    let sps = super::sps::parse_sps(nal.payload())?;
                    self.headers.sps.insert(sps.sps_seq_parameter_set_id, sps);
                }
                NalType::Pps => {
                    let pps = super::pps::parse_pps(nal.payload())?;
                    self.headers.pps.insert(pps.pps_pic_parameter_set_id, pps);
                }
                NalType::Eos => {
                    if let Some(dpb) = &mut self.dpb {
                        dpb.dpb.end_of_sequence();
                    }
                }
                kind if kind.is_vcl() && !matches!(kind, NalType::Other(_)) && !skipped => {
                    if layout.is_none() {
                        let (pps, sps) = self.headers.parameters(&nal)?;
                        let mut next = Layout::new(kind, sps.clone(), pps.clone())?;
                        if let Some(dpb) = &mut self.dpb {
                            admit(sps)?;
                            let Some(current) = dpb.begin(&nal, sps, pps)? else {
                                skipped = true;
                                continue;
                            };
                            next.reconstruct(dpb, current);
                        }
                        layout = Some(next);
                    }
                    let layout = layout.as_mut().expect("it was just made");
                    layout.segment(&nal, self.dpb.as_ref())?;
                }
                _ => {}
            }
        }
        if skipped {
            return Ok(false);
        }
        let mut layout = layout.ok_or_else(|| invalid("an access unit without a slice"))?;
        let (current, field) = (layout.current.take(), layout.field.clone());
        let (picture, substreams) = layout.finish()?;
        // Not before nothing can refuse it: later pictures wait for the field of this one, which
        // only its tasks fill.
        if let (Some(dpb), Some(current)) = (&mut self.dpb, current) {
            dpb.end(current, field);
        }
        let jobs = substreams.into_iter().map(|(setup, bytes)| {
            let job = Substream::new(setup, self.checked);
            (job, bytes)
        });
        self.pending
            .push_back((picture, self.pool.submit(jobs.collect())));
        Ok(true)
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
        Some(ticket.wait().map(|substreams| {
            picture.substreams = substreams;
            picture
        }))
    }

    /// Hand a picture's memory back for later ones.
    pub fn recycle(&mut self, picture: Picture) {
        self.pool.recycle(picture.substreams);
    }

    /// Drop every queued picture, as for a seek: tasks that have not started are dropped, and
    /// a running one stops at its next coding tree block. Waits for those. Parameter sets are
    /// kept.
    pub fn reset(&mut self) {
        if let Some(dpb) = &mut self.dpb {
            *dpb = Dpb::default();
        }
        self.pool.cancel();
        for (_, ticket) in self.pending.drain(..) {
            // Whatever it holds was superseded, an error as well.
            let _ = ticket.wait();
        }
    }
}

/// Parameter sets, kept from one picture to the next.
#[derive(Default)]
struct Headers {
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
}

impl Headers {
    /// The parameter sets a slice segment names.
    fn parameters(&self, nal: &NalUnit) -> Result<(&Pps, &Sps)> {
        let id = header::slice_pps_id(nal)?;
        let pps = self.pps.get(&id).ok_or_else(|| {
            invalid(format_args!(
                "a slice names picture parameter set {id}, which was not sent"
            ))
        })?;
        let sps = self.sps.get(&pps.pps_seq_parameter_set_id);
        let sps = sps.ok_or_else(|| {
            invalid("its picture parameter set names a sequence parameter set that was not sent")
        })?;
        Ok((pps, sps))
    }
}

/// The decoded picture buffer. Its slots are the regions of the GPU's picture buffer: a picture's
/// GPU work runs after that of every picture before it that it has to do with, so a region can be
/// used again as soon as the picture in it is not a reference.
struct Dpb {
    dpb: DecodeDpb,
    /// The motion of the picture in each slot, unless the sequence has no use for it.
    fields: [Option<Arc<Field>>; MAX_DPB_SLOTS],
    /// Grows where a coded video sequence starts: the pictures before go out first.
    epoch: u64,
    /// The sequence parameter set, which only the start of a sequence may change.
    sps: Option<Sps>,
}

impl Default for Dpb {
    fn default() -> Self {
        Self {
            dpb: DecodeDpb::new(MAX_DPB_SLOTS, Arc::default()),
            fields: Default::default(),
            epoch: 0,
            sps: None,
        }
    }
}

/// The picture being decoded.
struct Current {
    slot: u8,
    state: PictureState,
}

/// How many pictures a sequence keeps, and with that the regions of the GPU's picture buffer.
fn regions(sps: &Sps) -> usize {
    sps.max_dec_pic_buffering()
}

impl Dpb {
    /// The picture that starts with the slice segment `nal`. None if it is to be left out.
    fn begin(&mut self, nal: &NalUnit, sps: &Sps, pps: &Pps) -> Result<Option<Current>> {
        let first = header::parse_slice_header(nal, sps, pps)?;
        let state = match self.dpb.begin_picture(&nal.header, &first, sps)? {
            PictureDecision::Decode(state) => state,
            PictureDecision::Skip(_) => return Ok(None),
        };
        if state.is_keyframe {
            self.epoch += 1;
            self.sps = Some(sps.clone());
        } else if self.sps.as_ref() != Some(sps) {
            return Err(invalid(
                "its sequence parameter set changes within a coded video sequence",
            ));
        }
        // The lowest free one, so that a stream that keeps to its own limit has a region.
        let slot = self.dpb.try_allocate_slot();
        let slot = slot.filter(|&slot| usize::from(slot) < regions(sps));
        let slot =
            slot.ok_or_else(|| invalid("more reference pictures than its sequence allows"))?;
        Ok(Some(Current { slot, state }))
    }

    /// RefPicList0 and, for a B slice, RefPicList1 (8.3.4).
    fn lists(&self, current: &Current, slice: &InterHeader) -> Result<[Vec<Reference>; 2]> {
        let set = &current.state.rps;
        let (before, after) = (&set.st_curr_before, &set.st_curr_after);
        let mut lists: [Vec<Reference>; 2] = Default::default();
        for ((list, entries), short) in lists
            .iter_mut()
            .zip(&slice.entries)
            .zip([[before, after], [after, before]])
        {
            let all: Vec<_> = short.into_iter().flatten().chain(&set.lt_curr).collect();
            if all.is_empty() && !entries.is_empty() {
                return Err(invalid("a P or B slice without a reference picture"));
            }
            for &entry in entries {
                // The list goes round until it is long enough.
                let slot = all[usize::from(entry) % all.len()].slot;
                let found = self.dpb.references().iter().find(|r| Some(r.slot) == slot);
                let found = found.ok_or_else(|| invalid("a reference picture is missing"))?;
                list.push(Reference {
                    region: found.slot,
                    poc: found.poc,
                    long_term: found.long_term,
                });
            }
        }
        Ok(lists)
    }

    fn end(&mut self, current: Current, field: Option<Arc<Field>>) {
        self.dpb.end_picture(current.slot, &current.state);
        self.fields[usize::from(current.slot)] = field;
    }
}

/// A tile, in coding tree blocks: the first and end column and row, and CtbAddrInTs of its
/// first block.
#[derive(Clone, Copy)]
struct Tile {
    columns: (u32, u32),
    rows: (u32, u32),
    first: u32,
}

/// The tiles in decoding order. One without tiles.
fn tiles(sps: &Sps, pps: &Pps) -> Result<Vec<Tile>> {
    let (width, height) = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
    let (columns, rows) = (pps.tile_column_widths(width), pps.tile_row_heights(height));
    let sum = |sizes: &[u32]| sizes.iter().map(|&s| u64::from(s)).sum::<u64>();
    if columns.contains(&0)
        || rows.contains(&0)
        || sum(&columns) != width.into()
        || sum(&rows) != height.into()
    {
        return Err(invalid("its tiles do not divide it"));
    }
    let (mut out, mut y, mut first) = (Vec::new(), 0, 0);
    for h in rows {
        let mut x = 0;
        for &w in &columns {
            out.push(Tile {
                columns: (x, x + w),
                rows: (y, y + h),
                first,
            });
            first += w * h;
            x += w;
        }
        y += h;
    }
    Ok(out)
}

/// A substream and the pieces of its bytes.
type Laid<'a> = (Setup, Vec<&'a [u8]>);

/// The substreams of a picture, laid out as its slice segments come.
struct Layout<'a> {
    nal_type: NalType,
    /// Those of its first slice segment. All of them name the same (7.4.7.1).
    sps: Sps,
    pps: Pps,
    /// PicWidthInCtbsY and PicSizeInCtbsY.
    width: u32,
    blocks: u32,
    wavefront: bool,
    tiles: Vec<Tile>,
    /// The independent slice segment that the dependent ones after it take the rest of their
    /// header from, and SliceAddrRs.
    slice: Option<(Arc<SliceInfo>, u32)>,
    /// Of each slice so far.
    filters: Vec<SliceFilter>,
    inter: bool,
    /// The slice segment before the next one: CtbAddrInTs, and its bytes from each entry point
    /// on.
    segment: Option<Segment<'a>>,
    substreams: Vec<Laid<'a>>,
    edges: Arc<[AtomicU32]>,
    /// To reconstruct the picture: what the DPB has of it, what it keeps of its motion, and
    /// once it has a P or B slice the memory to derive that.
    current: Option<Current>,
    place: Place,
    field: Option<Arc<Field>>,
    lines: Option<Arc<Lines>>,
    weights: Vec<Vec<u32>>,
}

struct Segment<'a> {
    first: u32,
    dependent: bool,
    bytes: Vec<&'a [u8]>,
}

impl<'a> Layout<'a> {
    fn new(nal_type: NalType, sps: Sps, pps: Pps) -> Result<Self> {
        let blocks = sps.pic_size_in_ctbs();
        Ok(Self {
            nal_type,
            width: sps.pic_width_in_ctbs(),
            blocks,
            wavefront: pps.entropy_coding_sync_enabled_flag,
            tiles: tiles(&sps, &pps)?,
            slice: None,
            filters: Vec::new(),
            inter: false,
            segment: None,
            substreams: Vec::new(),
            edges: (0..blocks).map(|_| AtomicU32::new(0)).collect(),
            current: None,
            place: Place::default(),
            field: None,
            lines: None,
            weights: Vec::new(),
            sps,
            pps,
        })
    }

    /// Prepare to reconstruct the picture too.
    fn reconstruct(&mut self, dpb: &Dpb, current: Current) {
        let (sps, state) = (&self.sps, &current.state);
        let kept = state.is_reference && regions(sps) > 1;
        if kept && sps.sps_temporal_mvp_enabled_flag {
            let size = (
                sps.pic_width_in_luma_samples,
                sps.pic_height_in_luma_samples,
            );
            let blocks = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
            self.field = Some(Arc::new(Field::new(size, blocks)));
        }
        self.place = Place {
            region: kept.then_some(current.slot),
            references: 0,
            order: (dpb.epoch, state.poc),
            shown: state.pic_output_flag,
        };
        self.current = Some(current);
    }

    /// The tile holding the block at `address` in raster order, and the block's column, row and
    /// CtbAddrInTs.
    fn find(&self, address: u32) -> (usize, [u32; 3]) {
        let (x, y) = (address % self.width, address / self.width);
        let holds = |t: &Tile| x < t.columns.1 && y < t.rows.1;
        // The tiles cover the picture and are in raster order themselves, so the first one that
        // does not end before the block holds it.
        let index = self.tiles.iter().position(holds).expect("a tile");
        let Tile {
            columns,
            rows,
            first,
        } = self.tiles[index];
        let scan = first + (y - rows.0) * (columns.1 - columns.0) + x - columns.0;
        (index, [x, y, scan])
    }

    /// Read a slice segment's header and find its substreams' bytes.
    fn segment(&mut self, nal: &NalUnit<'a>, dpb: Option<&Dpb>) -> Result<()> {
        if nal.nal_type() != self.nal_type {
            return Err(invalid("its slices disagree on their type"));
        }
        let (header, mut r) = header::parse_slice_header_reader(nal, &self.sps, &self.pps)?;
        let (_, [.., first]) = self.find(header.slice_segment_address);
        self.lay_out(first)?;
        if !header.dependent_slice_segment_flag {
            let (mut info, inter) = slice_info(
                &mut r,
                &header,
                &self.sps,
                &self.pps,
                self.filters.len() as u32,
            )?;
            self.filters.push(info.filter);
            self.weights.push(inter.weights.clone());
            if let (Some(dpb), Some(current)) = (dpb, &self.current)
                && info.kind != Kind::I
            {
                let lists = dpb.lists(current, &inter)?;
                for reference in lists.iter().flatten() {
                    self.place.references |= 1 << reference.region;
                }
                let collocated = inter.collocated.map(|(list, index)| {
                    let of = lists[list][index];
                    let field = dpb.fields[usize::from(of.region)].clone();
                    let field = field.expect("every picture of the sequence that is kept has one");
                    (field, of.poc, usize::from(list == 0))
                });
                info.inter = Some(Arc::new(SliceInter {
                    lists,
                    poc: current.state.poc,
                    collocated,
                    merge_log2: u32::from(self.pps.log2_parallel_merge_level_minus2) + 2,
                }));
                self.lines.get_or_insert_with(|| {
                    let rows = self.sps.pic_height_in_ctbs();
                    Arc::new(Lines::new(self.width, rows, info.ctb_log2))
                });
            }
            self.slice = Some((Arc::new(info), header.slice_segment_address));
            self.inter |= header.slice_type != SliceType::I;
        } else if self.slice.is_none() {
            return Err(invalid("it starts with a dependent slice segment"));
        }
        let mut sizes = Vec::new();
        if self.pps.tiles_enabled_flag || self.wavefront {
            // At most one to a block.
            let count = r.ue_max(self.blocks - 1, "num_entry_point_offsets")?;
            if count > 0 {
                let bits = r.ue_max(31, "offset_len_minus1")? + 1;
                for _ in 0..count {
                    sizes.push(r.bits(bits)? as usize + 1);
                }
            }
        }
        if self.pps.slice_segment_header_extension_present_flag {
            let bytes = r.ue_max(256, "slice_segment_header_extension_length")?;
            r.skip(8 * bytes)?;
        }
        // byte_alignment()
        r.bit()?;
        let start = loop {
            match r.aligned_byte() {
                Some(byte) => break byte,
                None => r.bit()?,
            };
        };
        // The entry points count emulation prevention bytes (7.4.7.1), which a substream has
        // its own of: it ends in a byte that is not zero.
        let mut rest = &nal.payload()[start..];
        let mut bytes = Vec::with_capacity(sizes.len() + 1);
        for size in sizes {
            let Some((own, next)) = rest.split_at_checked(size) else {
                return Err(invalid("an entry point outside its slice segment"));
            };
            bytes.push(own);
            rest = next;
        }
        bytes.push(rest);
        self.segment = Some(Segment {
            first,
            dependent: header.dependent_slice_segment_flag,
            bytes,
        });
        Ok(())
    }

    /// Lay out the substreams of the last slice segment, which ends at CtbAddrInTs `end`, where
    /// the next one starts.
    fn lay_out(&mut self, end: u32) -> Result<()> {
        let Some(segment) = self.segment.take() else {
            return match end {
                0 => Ok(()),
                _ => Err(invalid("its first slice segment is missing")),
            };
        };
        if segment.first >= end {
            return Err(invalid(
                "its slice segments are not in the order of their coding tree blocks",
            ));
        }
        let (info, address) = self.slice.clone().expect("a segment is of a slice");
        let (slice_tile, [slice_x, slice_y, slice_first]) = self.find(address);
        let mut tile = self.tiles.partition_point(|t| t.first <= segment.first) - 1;
        let mut at = segment.first;
        let mut pieces = segment.bytes.into_iter();
        while at < end {
            let Tile {
                columns,
                rows,
                first,
            } = self.tiles[tile];
            let width = columns.1 - columns.0;
            let (x, y) = (
                columns.0 + (at - first) % width,
                rows.0 + (at - first) / width,
            );
            let stop = match self.wavefront {
                true => at + columns.1 - x,
                false => first + width * (rows.1 - rows.0),
            }
            .min(end);
            let bytes = pieces
                .next()
                .ok_or_else(|| invalid("a slice segment has too few entry points"))?;
            let mut piece = Piece {
                bytes: 0..bytes.len(),
                blocks: stop - at,
                last: stop == end,
            };
            // Whether a substream starts here, or goes on with the contexts it has.
            let starts = x == columns.0 && (self.wavefront || y == rows.0);
            if segment.dependent && at == segment.first && !starts {
                let (setup, all) = self.substreams.last_mut().expect("a segment before it");
                let before = setup.pieces.last().expect("at least one").bytes.end;
                piece.bytes = before..before + bytes.len();
                setup.pieces.push(piece);
                all.push(bytes);
            } else {
                // The row above is the substream before this one if the slice reaches it.
                let above = self.wavefront && y > rows.0 && slice_first < at && x == columns.0;
                let above = self.substreams.last().filter(|_| above);
                let setup = Setup {
                    info: info.clone(),
                    place: slice::Place {
                        x,
                        y,
                        columns,
                        top: rows.0,
                        slice: match tile == slice_tile {
                            true => (slice_x, slice_y),
                            false => (columns.0, rows.0),
                        },
                    },
                    pieces: vec![piece],
                    own: self.wavefront.then(Arc::<Row>::default),
                    above: above.and_then(|(setup, _)| setup.own.clone()),
                    edges: self.edges.clone(),
                    lines: self.lines.clone(),
                    field: self.field.clone(),
                };
                self.substreams.push((setup, vec![bytes]));
            }
            at = stop;
            if at == first + width * (rows.1 - rows.0) {
                tile += 1;
            }
        }
        if pieces.next().is_some() {
            return Err(invalid("a slice segment has too many entry points"));
        }
        Ok(())
    }

    /// The picture without its symbols, and what is to be parsed for them.
    fn finish(mut self) -> Result<(Picture, Vec<Laid<'a>>)> {
        self.lay_out(self.blocks)?;
        let picture = Picture {
            key: self.nal_type.is_irap(),
            width: self.sps.pic_width_in_luma_samples,
            height: self.sps.pic_height_in_luma_samples,
            blocks: self.blocks,
            substreams: Vec::new(),
            sps: self.sps,
            pps: self.pps,
            filters: self.filters,
            weights: self.weights,
            inter: self.inter,
            place: self.place,
        };
        Ok((picture, self.substreams))
    }
}

/// What a slice header has for inter prediction alone.
#[derive(Default)]
struct InterHeader {
    /// Of each list, the place of each of its pictures in the initial list: list_entry_lX, or
    /// one after another.
    entries: [Vec<u8>; 2],
    /// The list and the index of the collocated picture.
    collocated: Option<(usize, usize)>,
    weights: Vec<u32>,
}

/// The weights of a list, three words for each of up to 16 pictures.
const LIST_WEIGHTS: usize = 3 * 16;

/// `pred_weight_table()`, 7.3.6.3, as the GPU takes it: the denominators' logarithms, that of
/// chroma from bit 8 on; then for each list, reference index and component the weight in the
/// lower half of a word and the offset in the upper one. Every reference picture is another
/// picture of the same layer, so each has its flags.
fn weights(r: &mut Reader, sps: &Sps, counts: &[u32]) -> Result<Vec<u32>> {
    let chroma = sps.chroma_format_idc != 0;
    let mut denominators = [r.ue_max(7, "luma_log2_weight_denom")? as i32; 2];
    if chroma {
        denominators[1] += r.se_range(-7, 7, "delta_chroma_log2_weight_denom")?;
        if !(0..=7).contains(&denominators[1]) {
            return Err(invalid("a chroma weight's denominator is out of range"));
        }
    }
    // WpOffsetHalfRange and how far offsets are shifted, of luma and chroma.
    let minus8 = [sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8].map(u32::from);
    let precise = sps.range_extension.high_precision_offsets_enabled_flag;
    let range = minus8.map(|more| if precise { 128 << more } else { 128 });
    let shift = minus8.map(|more| if precise { 0 } else { more });
    let mut out = vec![0; 1 + 2 * LIST_WEIGHTS];
    out[0] = (denominators[0] | denominators[1] << 8) as u32;
    let entry = |weight: i32, offset: i32| weight as u16 as u32 | (offset as u32) << 16;
    for (l, &count) in counts.iter().enumerate() {
        let luma = r.bits(count)?;
        let both = if chroma { r.bits(count)? } else { 0 };
        for i in 0..count {
            let has = |flags: u32| flags >> (count - 1 - i) & 1 != 0;
            let own = &mut out[1 + l * LIST_WEIGHTS + 3 * i as usize..][..3];
            let one = denominators.map(|log2| 1 << log2);
            own.copy_from_slice(&[entry(one[0], 0), entry(one[1], 0), entry(one[1], 0)]);
            if has(luma) {
                let weight = one[0] + r.se_range(-128, 127, "delta_luma_weight")?;
                let offset = r.se_range(-range[0], range[0] - 1, "luma_offset")?;
                own[0] = entry(weight, offset << shift[0]);
            }
            if has(both) {
                for word in &mut own[1..] {
                    let weight = one[1] + r.se_range(-128, 127, "delta_chroma_weight")?;
                    let half = range[1];
                    let delta = r.se_range(-4 * half, 4 * half - 1, "delta_chroma_offset")?;
                    // 7-58
                    let offset = half + delta - ((half * weight) >> denominators[1]);
                    *word = entry(weight, offset.clamp(-half, half - 1) << shift[1]);
                }
            }
        }
    }
    Ok(out)
}

/// The rest of an independent slice segment header, from `slice_sao_luma_flag` to
/// `slice_loop_filter_across_slices_enabled_flag` (7.3.6.1).
fn slice_info(
    r: &mut Reader,
    h: &SliceHeader,
    sps: &Sps,
    pps: &Pps,
    index: u32,
) -> Result<(SliceInfo, InterHeader)> {
    let mut info = sequence_info(sps, pps)?;
    let mut inter = InterHeader::default();
    info.index = index;
    let chroma = info.chroma != 0;
    if sps.sample_adaptive_offset_enabled_flag {
        info.sao[0] = r.flag()?;
        info.sao[1] = chroma && r.flag()?;
    }
    info.kind = match h.slice_type {
        SliceType::P => Kind::P,
        SliceType::B => Kind::B,
        SliceType::I => Kind::I,
    };
    if info.kind != Kind::I {
        let b = info.kind == Kind::B;
        let mut active = [
            u32::from(pps.num_ref_idx_l0_default_active_minus1),
            u32::from(pps.num_ref_idx_l1_default_active_minus1),
        ];
        if r.flag()? {
            active[0] = r.ue_max(14, "num_ref_idx_l0_active_minus1")?;
            if b {
                active[1] = r.ue_max(14, "num_ref_idx_l1_active_minus1")?;
            }
        }
        info.last_reference = active;
        let lists = if b { 2 } else { 1 };
        let used = |flags: &[bool]| flags.iter().filter(|&&f| f).count();
        let short = h
            .short_term_ref_pic_set(sps)
            .map_or(0, |set| used(&set.rps.used_s0) + used(&set.rps.used_s1));
        let long = h.long_term_refs.iter().filter(|l| l.used_by_curr_pic_lt);
        let total = (short + long.count()) as u32;
        for (entries, &last) in inter.entries.iter_mut().zip(&active[..lists]) {
            entries.extend(0..=last as u8);
            if pps.lists_modification_present_flag && total > 1 && r.flag()? {
                for entry in entries {
                    *entry = r.bits(parser::ceil_log2(total))? as u8;
                    if u32::from(*entry) >= total {
                        return Err(invalid("a list entry names no reference picture"));
                    }
                }
            }
        }
        info.mvd_l1_zero = b && r.flag()?;
        let init_flag = pps.cabac_init_present_flag && r.flag()?;
        // 9-7
        info.init_type = if b != init_flag { 2 } else { 1 };
        if h.slice_temporal_mvp_enabled_flag {
            let list = usize::from(b && !r.flag()?);
            let index = match active[list] {
                0 => 0,
                last => r.ue_max(last, "collocated_ref_idx")?,
            };
            inter.collocated = Some((list, index as usize));
        }
        if (pps.weighted_pred_flag && !b) || (pps.weighted_bipred_flag && b) {
            inter.weights = weights(r, sps, &active.map(|last| last + 1)[..lists])?;
        }
        info.merge = 5 - r.ue_max(4, "five_minus_max_num_merge_cand")?;
    }
    info.qp = 26 + i32::from(pps.init_qp_minus26) + r.se_range(-128, 128, "slice_qp_delta")?;
    if !(-info.qp_range[0]..=51).contains(&info.qp) {
        return Err(invalid("a slice's quantizer is out of range"));
    }
    info.chroma_qp = [pps.pps_cb_qp_offset, pps.pps_cr_qp_offset].map(i32::from);
    if pps.pps_slice_chroma_qp_offsets_present_flag {
        for offset in &mut info.chroma_qp {
            *offset += r.se_range(-12, 12, "slice_cb_qp_offset or slice_cr_qp_offset")?;
            if !(-12..=12).contains(offset) {
                return Err(invalid("a slice's chroma quantizer offset is out of range"));
            }
        }
    }
    let extension = &pps.range_extension;
    if extension.chroma_qp_offset_list_enabled_flag && r.flag()? {
        info.chroma_offsets = Some(ChromaOffsets {
            group_log2: info.ctb_log2 - u32::from(extension.diff_cu_chroma_qp_offset_depth),
            last: extension.chroma_qp_offset_list_len_minus1.into(),
            lists: [extension.cb_qp_offset_list, extension.cr_qp_offset_list],
        });
    }
    let filter = &mut info.filter;
    *filter = SliceFilter {
        deblock: !pps.pps_deblocking_filter_disabled_flag,
        offsets: [pps.pps_beta_offset_div2, pps.pps_tc_offset_div2].map(i32::from),
        across: pps.pps_loop_filter_across_slices_enabled_flag,
    };
    if pps.deblocking_filter_override_enabled_flag && r.flag()? {
        filter.deblock = !r.flag()?;
        if filter.deblock {
            for offset in &mut filter.offsets {
                *offset = r.se_range(-6, 6, "slice_beta_offset_div2 or slice_tc_offset_div2")?;
            }
        }
    }
    if filter.across && (info.sao != [false; 2] || filter.deblock) {
        filter.across = r.flag()?;
    }
    Ok((info, inter))
}

/// What the parameter sets say of every slice.
fn sequence_info(sps: &Sps, pps: &Pps) -> Result<SliceInfo> {
    if sps.chroma_format_idc == 3 {
        return Err(unsupported("4:4:4"));
    }
    // What may be set changes the reconstruction and not the syntax, or is parsed. Table A.1 has
    // no intra_smoothing_disabled_flag in 4:2:2, but the JCT-VC's Main_422_10_A and B set it.
    let sps_tools = SpsRangeExtension {
        intra_smoothing_disabled_flag: false,
        high_precision_offsets_enabled_flag: false,
        ..sps.range_extension.clone()
    };
    let tools = &pps.range_extension;
    if sps_tools != SpsRangeExtension::default()
        || tools.log2_max_transform_skip_block_size_minus2 != 0
        || tools.cross_component_prediction_enabled_flag
    {
        return Err(unsupported("a coding tool of the Range Extensions"));
    }
    if let Some(extension) = sps.unsupported_extension().or(pps.unsupported_extension()) {
        return Err(unsupported(extension));
    }
    let ctb_log2 = sps.ctb_log2_size();
    let min_cb_log2 = u32::from(sps.log2_min_luma_coding_block_size_minus3) + 3;
    let min_tb_log2 = u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
    let max_tb_log2 = min_tb_log2 + u32::from(sps.log2_diff_max_min_luma_transform_block_size);
    let depth_inter = u32::from(sps.max_transform_hierarchy_depth_inter);
    let depth_intra = u32::from(sps.max_transform_hierarchy_depth_intra);
    // 7.4.3.2.1. The loops over blocks rely on these.
    if !(4..=6).contains(&ctb_log2)
        || min_tb_log2 >= min_cb_log2
        || max_tb_log2 > ctb_log2.min(5)
        || depth_inter.max(depth_intra) > ctb_log2 - min_tb_log2
        || u32::from(pps.diff_cu_qp_delta_depth) > ctb_log2 - min_cb_log2
        || u32::from(tools.diff_cu_chroma_qp_offset_depth) > ctb_log2 - min_cb_log2
    {
        return Err(invalid("block sizes that no picture can have"));
    }
    let depths = [sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8];
    let scales = [
        tools.log2_sao_offset_scale_luma,
        tools.log2_sao_offset_scale_chroma,
    ];
    if (0..2).any(|c| scales[c] > depths[c].saturating_sub(2)) {
        return Err(invalid("sample adaptive offsets that are scaled too far"));
    }
    let mut pcm = None;
    if sps.pcm_enabled_flag {
        let min = u32::from(sps.log2_min_pcm_luma_coding_block_size_minus3) + 3;
        let max = min + u32::from(sps.log2_diff_max_min_pcm_luma_coding_block_size);
        let minus1 = [
            sps.pcm_sample_bit_depth_luma_minus1,
            sps.pcm_sample_bit_depth_chroma_minus1,
        ];
        let bit_depth = minus1.map(|d| u32::from(d) + 1);
        let deeper = |c: usize| bit_depth[c] > 8 + u32::from(depths[c]);
        if max > ctb_log2.min(5) || deeper(0) || (sps.chroma_format_idc != 0 && deeper(1)) {
            return Err(invalid("PCM blocks that no picture can have"));
        }
        pcm = Some(Pcm {
            log2_sizes: (min, max),
            bit_depth,
        });
    }
    Ok(SliceInfo {
        index: 0,
        kind: Kind::I,
        init_type: 0,
        chroma: sps.chroma_format_idc.into(),
        size: (
            sps.pic_width_in_luma_samples,
            sps.pic_height_in_luma_samples,
        ),
        width: sps.pic_width_in_ctbs(),
        ctb_log2,
        min_cb_log2,
        min_tb_log2,
        max_tb_log2,
        depth_inter,
        depth_intra,
        sign_hiding: pps.sign_data_hiding_enabled_flag,
        transform_skip: pps.transform_skip_enabled_flag,
        bypass: pps.transquant_bypass_enabled_flag,
        amp: sps.amp_enabled_flag,
        qp_delta: pps.cu_qp_delta_enabled_flag,
        mvd_l1_zero: false,
        sao: [false; 2],
        // cMax of sao_offset_abs, Table 9-43.
        sao_most: depths.map(|minus8| (1 << (minus8.min(2) + 3)) - 1),
        merge: 0,
        last_reference: [0; 2],
        qp: 0,
        qp_range: depths.map(|minus8| 6 * i32::from(minus8)),
        chroma_qp: [0; 2],
        qp_group_log2: ctb_log2 - u32::from(pps.diff_cu_qp_delta_depth),
        chroma_offsets: None,
        pcm,
        pcm_unfiltered: sps.pcm_loop_filter_disabled_flag,
        constrained: pps.constrained_intra_pred_flag,
        filter: SliceFilter::default(),
        inter: None,
    })
}
