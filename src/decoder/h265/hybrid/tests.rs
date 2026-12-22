//! Tiles and slice segments, dependent ones included, that no encoder at hand writes: a small
//! writer codes I slices of random coding quadtrees without residuals.

use super::{
    tables::{Contexts, STATES, initial_states},
    *,
};
use spec_tables::context as ctx;

/// The arithmetic encoder of 9.3.5.
struct Encoder {
    low: u32,
    range: u32,
    outstanding: u32,
    first: bool,
    bits: Vec<bool>,
}

impl Encoder {
    fn new() -> Self {
        Self {
            low: 0,
            range: 510,
            outstanding: 0,
            first: true,
            bits: Vec::new(),
        }
    }

    fn put(&mut self, bit: bool) {
        if !std::mem::take(&mut self.first) {
            self.bits.push(bit);
        }
        for _ in 0..std::mem::take(&mut self.outstanding) {
            self.bits.push(!bit);
        }
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            match self.low {
                0..256 => self.put(false),
                512.. => {
                    self.low -= 512;
                    self.put(true);
                }
                _ => {
                    self.low -= 256;
                    self.outstanding += 1;
                }
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    fn bin(&mut self, state: &mut u64, bin: bool) {
        let entry = *state;
        let lps = (entry >> (self.range >> 2 & 48)) as u32 & 0x1ff;
        self.range -= lps;
        let least = bin != (entry >> 41 & 1 == 1);
        if least {
            self.low += self.range;
            self.range = lps;
        }
        *state = STATES[(entry >> if least { 25 } else { 9 }) as usize & 127];
        self.renormalize();
    }

    fn bypass(&mut self, bin: bool) {
        self.low = 2 * self.low + if bin { self.range } else { 0 };
        match self.low {
            1024.. => {
                self.low -= 1024;
                self.put(true);
            }
            0..512 => self.put(false),
            _ => {
                self.low -= 512;
                self.outstanding += 1;
            }
        }
    }

    fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if bin {
            self.low += self.range;
            self.range = 2;
        }
        self.renormalize();
    }

    /// After a terminating bin of 1: the last bits with the stop bit, as escaped bytes.
    fn finish(mut self) -> Vec<u8> {
        self.put(self.low >> 9 & 1 == 1);
        self.bits.extend([self.low >> 8 & 1 == 1, true]);
        let mut out: Vec<u8> = Vec::new();
        for byte in self.bits.chunks(8) {
            let bit = |(i, &bit): (usize, &bool)| u8::from(bit) << (7 - i);
            let byte = byte.iter().enumerate().map(bit).sum();
            if out.ends_with(&[0, 0]) && byte <= 3 {
                out.push(3);
            }
            out.push(byte);
        }
        out
    }
}

/// xorshift64
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Coding tree blocks of 16x16 samples in a picture.
const SIZE: (u32, u32) = (7, 5);

/// Code a picture whose slice segments start at `starts`, CtbAddrInTs and whether it is a
/// dependent one, and lay it out as if from its NAL units. Also returns the split_cu_flag of
/// each block by CtbAddrInTs.
fn write(
    pps: &Pps,
    starts: &[(u32, bool)],
    bytes: &mut Vec<Vec<Vec<u8>>>,
    random: &mut Random,
) -> Vec<bool> {
    let sps = sequence();
    let tiles = tiles(&sps, pps).unwrap();
    let wavefront = pps.entropy_coding_sync_enabled_flag;
    let blocks = SIZE.0 * SIZE.1;
    let mut splits = vec![false; blocks as usize];
    let mut states: Contexts = [0; 256];
    let mut synchronized: Contexts = [0; 256];
    let mut slice = 0;
    for (i, &(first, dependent)) in starts.iter().enumerate() {
        let end = starts.get(i + 1).map_or(blocks, |next| next.0);
        if !dependent {
            slice = first;
        }
        let mut encoder = Encoder::new();
        let mut substreams = Vec::new();
        for at in first..end {
            let tile = tiles.iter().rfind(|t| t.first <= at).unwrap();
            let width = tile.columns.1 - tile.columns.0;
            let (x, y) = ((at - tile.first) % width, (at - tile.first) / width);
            // In the slice and the tile, or not available.
            let available = |place: u32| place >= slice.max(tile.first);
            if at == tile.first {
                states = initial_states(0, 26);
            } else if wavefront && x == 0 {
                states = match width > 1 && y > 0 && available(at - width + 1) {
                    true => synchronized,
                    false => initial_states(0, 26),
                };
            } else if at == first && !dependent {
                states = initial_states(0, 26);
            }
            // Coding quadtree: one coding unit of 16x16 or four of 8x8.
            let split = random.below(3) == 0;
            splits[at as usize] = split;
            let deeper = usize::from(x > 0 && available(at - 1) && splits[at as usize - 1])
                + usize::from(y > 0 && available(at - width) && splits[(at - width) as usize]);
            encoder.bin(&mut states[ctx::SPLIT_CU + deeper], split);
            for _ in 0..if split { 4 } else { 1 } {
                if split {
                    // part_mode: 2Nx2N
                    encoder.bin(&mut states[ctx::PART_MODE], true);
                }
                let likely = random.below(4) > 0;
                encoder.bin(&mut states[ctx::PREV_INTRA], likely);
                for i in 0..if likely { 2 } else { 5 } {
                    // mpm_idx is 0, 10 or 11.
                    let bin = random.below(2) == 1;
                    encoder.bypass(bin);
                    if likely && i == 0 && !bin {
                        break;
                    }
                }
                // cbf_luma at the root
                encoder.bin(&mut states[ctx::CBF_LUMA + 1], false);
            }
            if x == 1 {
                synchronized = states;
            }
            let last = at + 1 == end;
            encoder.terminate(last);
            let row = wavefront && x + 1 == width;
            if !last && (row || at + 1 == tile.first + width * (tile.rows.1 - tile.rows.0)) {
                encoder.terminate(true);
            } else if !last {
                continue;
            }
            substreams.push(std::mem::replace(&mut encoder, Encoder::new()).finish());
        }
        bytes.push(substreams);
    }
    splits
}

/// 4:0:0 with coding tree blocks of 16x16 and coding units down to 8x8.
fn sequence() -> Sps {
    Sps {
        pic_width_in_luma_samples: 16 * SIZE.0,
        pic_height_in_luma_samples: 16 * SIZE.1,
        log2_diff_max_min_luma_coding_block_size: 1,
        log2_diff_max_min_luma_transform_block_size: 2,
        ..Sps::default()
    }
}

/// Lay the picture out as [`EntropyDecoder::submit`] does with its NAL units, and parse it.
fn parse(
    pool: &Pool<Substream>,
    pps: &Pps,
    starts: &[(u32, bool)],
    bytes: &[Vec<Vec<u8>>],
) -> Result<Vec<SubstreamSymbols>> {
    let sps = sequence();
    let mut layout = Layout::new(NalType::IdrNLp, sps.clone(), pps.clone())?;
    let raster = |at: u32| {
        let tile = layout.tiles.iter().rfind(|t| t.first <= at).unwrap();
        let width = tile.columns.1 - tile.columns.0;
        let (x, y) = ((at - tile.first) % width, (at - tile.first) / width);
        (tile.rows.0 + y) * SIZE.0 + tile.columns.0 + x
    };
    let addresses: Vec<u32> = starts.iter().map(|&(first, _)| raster(first)).collect();
    for ((&(first, dependent), address), bytes) in starts.iter().zip(addresses).zip(bytes) {
        assert_eq!(layout.find(address).1[2], first);
        layout.lay_out(first)?;
        if !dependent {
            let mut info = sequence_info(&sps, pps)?;
            info.qp = 26;
            info.index = layout.filters.len() as u32;
            layout.filters.push(info.filter);
            layout.slice = Some((Arc::new(info), address));
        }
        layout.segment = Some(Segment {
            first,
            dependent,
            bytes: bytes.iter().map(Vec::as_slice).collect(),
        });
    }
    let jobs = layout.finish()?.1.into_iter();
    let jobs = jobs.map(|(setup, bytes)| (Substream::new(setup, true), bytes));
    pool.submit(jobs.collect()).wait()
}

fn pps(tiles: (&[u16], &[u16]), wavefront: bool) -> Pps {
    Pps {
        entropy_coding_sync_enabled_flag: wavefront,
        tiles_enabled_flag: !tiles.0.is_empty() || !tiles.1.is_empty(),
        num_tile_columns_minus1: tiles.0.len() as u8,
        num_tile_rows_minus1: tiles.1.len() as u8,
        column_width_minus1: tiles.0.to_vec(),
        row_height_minus1: tiles.1.to_vec(),
        ..Pps::default()
    }
}

/// Slice segments that start anywhere the syntax lets them (7.4.7.1): under wavefront parallel
/// processing one that starts inside a row ends in it, and with tiles a slice holds whole
/// tiles or a tile whole slices, which one tile's worth of segments always does.
fn segments(pps: &Pps, random: &mut Random) -> Vec<(u32, bool)> {
    let tiles = tiles(&sequence(), pps).unwrap();
    let mut starts = vec![(0, false)];
    for tile in &tiles {
        let width = tile.columns.1 - tile.columns.0;
        for at in tile.first..tile.first + width * (tile.rows.1 - tile.rows.0) {
            let (inside, before) = ((at - tile.first) % width, starts[starts.len() - 1].0);
            let row = pps.entropy_coding_sync_enabled_flag
                && inside == 0
                && (before < tile.first || (before - tile.first) % width != 0);
            let must = tiles.len() > 1 && at == tile.first || row;
            if at > 0 && (must || random.below(4) == 0) {
                // A slice that starts inside a row ends in it as well.
                starts.push((at, random.below(3) > 0 && !row));
            }
        }
    }
    starts
}

#[test]
fn slice_segments_and_tiles_parse_as_they_were_written() {
    let pool = Pool::new(NonZeroUsize::new(3).unwrap(), "test").unwrap();
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    let shapes: [(&[u16], &[u16]); 4] = [(&[], &[]), (&[2], &[]), (&[0, 1], &[2]), (&[5], &[0])];
    let (mut inside, mut damaged) = (0, 0);
    for round in 0..400 {
        let pps = pps(shapes[round % 4], round / 4 % 2 == 1);
        let starts = segments(&pps, &mut random);
        let mut bytes = Vec::new();
        let splits = write(&pps, &starts, &mut bytes, &mut random);
        let parsed = parse(&pool, &pps, &starts, &bytes);
        let parsed = parsed.unwrap_or_else(|e| panic!("round {round}, {starts:?}: {e}"));
        let substreams: usize = bytes.iter().map(Vec::len).sum();
        inside += substreams - parsed.len();
        let mut at = 0;
        for s in &parsed {
            for (i, block) in s.tree_blocks.iter().enumerate() {
                let next = s.tree_blocks.get(i + 1).map(|b| b.first_transform);
                let end = next.unwrap_or(s.transforms.len() as u32);
                let units = &s.transforms[block.first_transform as usize..end as usize];
                assert_eq!(units.len(), if splits[at] { 4 } else { 1 });
                let (x, y) = (block.address % SIZE.0, block.address / SIZE.0);
                assert!(units.iter().all(|u| u32::from(u.x) / 16 == x));
                assert!(units.iter().all(|u| u32::from(u.y) / 16 == y));
                at += 1;
            }
        }
        assert_eq!(at, splits.len());
        // The same with a bit flipped, a substream missing, and one too many: an error or
        // another picture, in all cases an answer.
        let segment = random.below(bytes.len() as u64) as usize;
        let mut wrong = bytes.clone();
        let own = &mut wrong[segment][0];
        let bit = random.below(8 * own.len() as u64) as usize;
        own[bit / 8] ^= 1 << (bit % 8);
        damaged += usize::from(parse(&pool, &pps, &starts, &wrong).is_err());
        wrong[segment].push(vec![0x80]);
        assert!(parse(&pool, &pps, &starts, &wrong).is_err());
        wrong[segment].truncate(bytes[segment].len() - 1);
        assert!(parse(&pool, &pps, &starts, &wrong).is_err());
    }
    // Dependent slice segments that go on inside a row or tile, and damage that was found.
    assert!(inside > 200, "{inside}");
    assert!(damaged > 300, "{damaged}");
}

#[test]
fn a_dependent_slice_segment_needs_a_slice() {
    let mut pps = pps((&[], &[]), false);
    pps.dependent_slice_segments_enabled_flag = true;
    // The first segment of the picture was lost: first_slice_segment_in_pic_flag 0,
    // no_output_of_prior_pics_flag 0, parameter set 0, dependent_slice_segment_flag 1 and
    // slice_segment_address 0 or 1 in six bits.
    for (address, reason) in [(0, "dependent"), (1, "missing")] {
        let nal = [
            0,
            0,
            1,
            40,
            1,
            0b0011_0000 | address >> 2,
            address << 6 | 0x20,
            0x80,
        ];
        let mut layout = Layout::new(NalType::IdrNLp, sequence(), pps.clone()).unwrap();
        let nal = parser::iter_nal_units(&nal).next().unwrap();
        let error = layout.segment(&nal, None).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

/// Pictures wait for the motion of the one before them. One refused after it began, for the
/// wavefront rows that its last slice segment had, must not be waited for.
#[test]
fn nobody_waits_for_a_refused_picture() {
    let stream = include_bytes!("../../../../tests/data/h265_hybrid/wpp_422_10_ctu16_slices.265");
    let units = access_units(stream);
    let mut decoder = EntropyDecoder::new(NonZeroUsize::new(2).unwrap(), false).unwrap();
    decoder.dpb = Some(Dpb::default());
    let (mut refused, mut whole) = (0, 0);
    for short in 1..units.len() {
        decoder.reset();
        for (i, &unit) in units.iter().enumerate() {
            let last = unit.windows(3).rposition(|three| three == [0, 0, 1]);
            let unit = match i == short {
                true => &unit[..last.unwrap()],
                false => unit,
            };
            let taken = decoder.submit(unit);
            refused += u32::from(i == short && taken.is_err());
        }
        let start = std::time::Instant::now();
        while decoder.pending() > 0 {
            assert!(start.elapsed().as_secs() < 20, "a task waits in vain");
            if decoder.ready() {
                whole += u32::from(decoder.receive().unwrap().is_ok());
            }
            std::thread::yield_now();
        }
    }
    assert!(refused > 0 && whole > 0, "{refused} refused, {whole} whole");
}

#[test]
fn pictures_that_do_not_refer_to_each_other_are_independent() {
    let place = |region, references| Place {
        region,
        references,
        ..Place::default()
    };
    let intra = place(Some(0), 0);
    // One after another in one region, as those of an all-intra stream are.
    assert!(intra.independent(&intra));
    // A picture that refers to one of them, and one that takes the region of a picture that the
    // one before it still reads.
    assert!(!place(Some(1), 0b01).independent(&intra));
    assert!(!place(Some(1), 0b01).independent(&place(Some(0), 0b10)));
    assert!(!intra.independent(&place(Some(1), 0b01)));
    // Two that refer to the same pictures and are not kept.
    assert!(place(None, 0b11).independent(&place(None, 0b11)));
}
