//! The serial part of an H.264 decoder on Vulkan compute, measured alone.
//!
//! [`EntropyParser`] parses the slice data of whole pictures, CABAC and CAVLC, to the end
//! of every slice. The host reads parameter sets and slice headers; one shader invocation
//! per slice does the rest (`shader/h264_entropy.comp`, written from Rec. ITU-T H.264).
//! It reconstructs nothing and keeps no coefficient: a decoder built on it can only be
//! slower. A batch is one dispatch, so its pictures are parsed side by side and are all
//! ready together.
//!
//! Frame macroblocks only, in I, P and B slices at any chroma format. Fields, macroblock
//! adaptive frames, separate colour planes, slice groups, data partitioning and SP and SI
//! slices are refused.

mod spec_tables;
mod tables;

use super::parser::{self, NalType, Pps, SliceType, Sps};
use crate::{
    VideoContext,
    decoder::{
        bitreader::BitReader,
        prores::{
            commands::Commands,
            resources::{Buffer, Upload},
        },
    },
    error::{PixelForgeError, Result},
};
use ash::vk;
use std::collections::HashMap;

/// Words of a slice record, of the header before the records, of a result and of the
/// record a macroblock leaves for the one below it. The shader has the same numbers.
const SLICE_WORDS: usize = 12;
const SLICE_HEADER: usize = 4;
const RESULT_WORDS: usize = 4;
const TOP_WORDS: usize = 6;

fn invalid(message: impl Into<String>) -> PixelForgeError {
    PixelForgeError::InvalidInput(message.into())
}
fn unsupported(message: &str) -> PixelForgeError {
    PixelForgeError::Unsupported(format!("H.264 entropy parser: {message}"))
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

/// What the shader found in one picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedPicture {
    pub slices: u32,
    pub macroblocks: u32,
    /// An IDR picture.
    pub key: bool,
    pub cabac: bool,
    /// Bins decoded (CABAC) or bits read (CAVLC) in all its slices.
    pub symbols: u64,
    /// A hash of what was parsed: macroblock types, modes, references, vectors, patterns
    /// and every coefficient with its position. Two parses that differ, differ in it.
    pub checksum: u32,
}

/// One submission: the slice bytes, a record per slice and what to expect of each.
pub struct Batch {
    bytes: Vec<u8>,
    /// The record header, then `SLICE_WORDS` per slice.
    records: Vec<u32>,
    scratch_words: usize,
    /// Per picture: slices, macroblocks in the picture, IDR, CABAC.
    pictures: Vec<(usize, u32, bool, bool)>,
}

impl Batch {
    /// The buffers as `tools/h264_entropy_host.cpp` reads them: the lengths of the tables,
    /// the records, the slice bytes and the scratch in words, then the first three.
    pub fn host_image(&self) -> Vec<u32> {
        let tables = tables::build();
        let words = self.bytes.chunks(4).map(|c| {
            let mut word = [0; 4];
            word[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(word)
        });
        let lengths = [
            tables.len(),
            self.records.len(),
            self.bytes.len().div_ceil(4),
            self.scratch_words,
        ];
        let mut image: Vec<u32> = lengths.iter().map(|&l| l as u32).collect();
        image.extend(tables);
        image.extend(&self.records);
        image.extend(words);
        image
    }

    fn slices(&self) -> usize {
        self.records[0] as usize
    }

    /// Check every slice's result and add them up per picture.
    fn check(&self, results: &[u32]) -> Result<Vec<ParsedPicture>> {
        let mut slice = 0;
        let mut out = Vec::new();
        for (index, &(slices, size, key, cabac)) in self.pictures.iter().enumerate() {
            let mut picture = ParsedPicture {
                slices: slices as u32,
                macroblocks: 0,
                key,
                cabac,
                symbols: 0,
                checksum: 0,
            };
            for _ in 0..slices {
                let r = &results[RESULT_WORDS * slice..][..RESULT_WORDS];
                let first = self.records[SLICE_HEADER + SLICE_WORDS * slice + 5];
                if r[0] != 0 {
                    let reason = match r[0] & 0xff {
                        1 => "an invalid code, or the data ran out",
                        2 => "more macroblocks than the picture has",
                        3 => "a value out of range",
                        _ => "it does not end at the last bit of the slice",
                    };
                    return Err(invalid(format!(
                        "H.264 slice data: picture {index}, slice at macroblock {first}: {reason}, at macroblock {}",
                        r[0] >> 8
                    )));
                }
                if first != picture.macroblocks {
                    return Err(invalid(format!(
                        "H.264 slice data: picture {index}: a slice starts at macroblock {first} after {} macroblocks",
                        picture.macroblocks
                    )));
                }
                picture.macroblocks += r[1];
                picture.checksum = picture.checksum.rotate_left(1) ^ r[2];
                picture.symbols += u64::from(r[3]);
                slice += 1;
            }
            if picture.macroblocks != size {
                return Err(invalid(format!(
                    "H.264 slice data: picture {index} has {} macroblocks in its slices, not {size}",
                    picture.macroblocks
                )));
            }
            out.push(picture);
        }
        Ok(out)
    }
}

/// The host's share: parameter sets and slice headers.
#[derive(Default)]
pub struct Headers {
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
}

impl Headers {
    /// Read the headers of whole pictures, each an Annex B access unit, and lay out their
    /// slice data for the shader. Parameter sets are kept for later pictures.
    pub fn prepare(&mut self, pictures: &[&[u8]]) -> Result<Batch> {
        let mut batch = Batch {
            bytes: Vec::new(),
            records: vec![0; SLICE_HEADER],
            scratch_words: 0,
            pictures: Vec::new(),
        };
        for unit in pictures {
            let (mut slices, mut size, mut key, mut cabac) = (0, 0, false, false);
            for nal in parser::iter_nal_units(unit) {
                match nal.nal_type {
                    NalType::Sps => {
                        let sps = parser::parse_sps(nal.payload())?;
                        self.sps.insert(sps.sps_id, sps);
                    }
                    NalType::Pps => {
                        let chroma = |id| self.sps.get(&id).map(|sps| sps.chroma_format_idc);
                        let pps = parser::parse_pps(nal.payload(), chroma)?;
                        self.pps.insert(pps.pps_id, pps);
                    }
                    NalType::Slice | NalType::IdrSlice => {
                        let (pps, sps) = self.parameters(nal.payload())?;
                        key |= nal.nal_type == NalType::IdrSlice;
                        cabac = pps.entropy_coding_mode_flag;
                        slices += 1;
                        let record =
                            record(&nal, sps, pps, batch.bytes.len(), batch.scratch_words)?;
                        size = record[7];
                        batch.scratch_words += TOP_WORDS * record[6] as usize;
                        batch.records.extend(record);
                        batch.bytes.extend(nal.payload());
                        // Each slice starts on a word, and the shader may load the word after
                        // the last byte it needs.
                        batch
                            .bytes
                            .resize(batch.bytes.len().next_multiple_of(4) + 4, 0);
                    }
                    NalType::Other(2..=4) => return Err(unsupported("data partitioning")),
                    _ => {}
                }
            }
            if slices == 0 {
                return Err(invalid("H.264 slice data: an access unit without a slice"));
            }
            batch.pictures.push((slices, size, key, cabac));
        }
        batch.records[0] = ((batch.records.len() - SLICE_HEADER) / SLICE_WORDS) as u32;
        Ok(batch)
    }

    /// The parameter sets a slice names: pic_parameter_set_id is its third element.
    fn parameters(&self, payload: &[u8]) -> Result<(&Pps, &Sps)> {
        let mut r = BitReader::new(payload);
        let (_first_mb, _slice_type, id) = (r.ue()?, r.ue()?, r.ue()?);
        let pps = u8::try_from(id).ok().and_then(|id| self.pps.get(&id));
        let pps = pps.ok_or_else(|| {
            invalid(format!(
                "H.264 slice names picture parameter set {id}, which was not sent"
            ))
        })?;
        let sps = self.sps.get(&pps.sps_id);
        let sps = sps.ok_or_else(|| {
            invalid("H.264 picture parameter set names a sequence parameter set that was not sent")
        })?;
        Ok((pps, sps))
    }
}

/// The record of one slice. `base` is where its payload goes in the byte buffer and
/// `scratch` where its row of neighbour records starts.
fn record(
    nal: &parser::NalUnit,
    sps: &Sps,
    pps: &Pps,
    base: usize,
    scratch: usize,
) -> Result<[u32; SLICE_WORDS]> {
    if !sps.frame_mbs_only_flag {
        return Err(unsupported("field and macroblock adaptive frame coding"));
    }
    if sps.separate_colour_plane_flag {
        return Err(unsupported("separate colour planes"));
    }
    let (header, mut r, active) = parser::parse_slice_header_reader(nal, sps, pps)?;
    let kind = match header.slice_type {
        SliceType::P => 0,
        SliceType::B => 1,
        SliceType::I => 2,
        SliceType::Sp | SliceType::Si => return Err(unsupported("SP and SI slices")),
    };
    // The rest of slice_header( ), 7.3.3.
    let cabac = pps.entropy_coding_mode_flag;
    let mut variant = 0;
    if cabac && kind != 2 {
        variant = 1 + r.ue()?;
        if variant > 3 {
            return Err(invalid("H.264 slice header: cabac_init_idc above 2"));
        }
    }
    let qp = 26 + i32::from(pps.pic_init_qp_minus26) + r.se()?;
    if pps.deblocking_filter_control_present_flag && r.ue()? != 1 {
        let (_alpha, _beta) = (r.se()?, r.se()?);
    }
    if cabac {
        // cabac_alignment_one_bit
        while r.position().1 != 0 {
            r.bit()?;
        }
    }
    let payload = nal.payload();
    let (byte, bit, zeros) = r.position();
    // The shader fetches a byte the header ends in again, so it needs the zero run before
    // that byte. A byte that is not zero ends any run, and cannot be an emulation
    // prevention byte, which the reader has already passed.
    let zeros = match bit != 0 && payload[byte] == 0 {
        true => zeros - 1,
        false if bit != 0 => 0,
        false => zeros,
    };
    // trailing_zero_8bits belong to the byte stream, not to the slice.
    let end = payload
        .iter()
        .rposition(|&b| b != 0)
        .map_or(0, |last| last + 1);
    if byte >= end {
        return Err(invalid("H.264 slice without slice data"));
    }
    // The largest frame of any level is 139,264 macroblocks, and at most 1,055 on a side
    // (Table A-1 and A.3.1, level 6.2). An unchecked size would overflow, or bound the
    // shader's loop by a picture no stream can have.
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
    let chroma = sps.chroma_format_idc;
    let flags = u32::from(cabac)
        | kind << 1
        | u32::from(pps.transform_8x8_mode_flag) << 3
        | u32::from(sps.direct_8x8_inference_flag) << 4
        | u32::from(chroma) << 5
        | (8 + u32::from(sps.bit_depth_luma_minus8)) << 8
        | (8 + u32::from(sps.bit_depth_chroma_minus8)) << 12
        | variant << 16;
    Ok([
        (base + byte) as u32,
        (base + end) as u32,
        bit | zeros << 8,
        flags,
        qp.clamp(0, 51) as u32,
        header.first_mb_in_slice,
        width,
        size,
        (active[0] + 1) | (active[1] + 1) << 8,
        scratch as u32,
        0,
        0,
    ])
}

/// Parses batches of pictures on the context's compute queue, one batch at a time.
pub struct EntropyParser {
    headers: Headers,
    gpu: Gpu,
    pending: Option<Batch>,
}

impl EntropyParser {
    pub fn new(context: VideoContext) -> Result<Self> {
        Ok(Self {
            headers: Headers::default(),
            gpu: Gpu::new(context)?,
            pending: None,
        })
    }

    /// Read the headers of `pictures`, each an Annex B access unit, and submit their slice
    /// data as one dispatch. [`receive`](Self::receive) the result before the next batch.
    pub fn submit(&mut self, pictures: &[&[u8]]) -> Result<()> {
        if self.pending.is_some() {
            return Err(invalid(
                "receive the pending H.264 entropy batch before the next",
            ));
        }
        let batch = self.headers.prepare(pictures)?;
        self.gpu.submit(&batch)?;
        self.pending = Some(batch);
        Ok(())
    }

    /// Wait for the batch and check it: every slice parsed to its last bit, and the slices
    /// of each picture hold exactly its macroblocks.
    pub fn receive(&mut self) -> Result<Vec<ParsedPicture>> {
        let Some(batch) = &self.pending else {
            return Err(invalid("no H.264 entropy batch is pending"));
        };
        // Keep the batch on a host wait failure. A later receive can retry.
        self.gpu.commands.wait()?;
        let results = self.gpu.results(batch.slices())?;
        let batch = self.pending.take().expect("checked above");
        batch.check(&results)
    }
}

impl Drop for EntropyParser {
    fn drop(&mut self) {
        // The command buffer and its buffers must outlive the submission.
        if self.pending.is_some()
            && !matches!(
                self.gpu.commands.wait(),
                Ok(()) | Err(PixelForgeError::DeviceLost)
            )
        {
            tracing::error!(
                "an H.264 entropy batch did not complete; the device will wait on destruction"
            );
        }
    }
}

struct Gpu {
    commands: Commands,
    descriptors: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    tables: Vec<u32>,
    upload: Option<Upload>,
    bytes: Option<Buffer>,
    /// The tables, then the slice records.
    metadata: Option<Buffer>,
    scratch: Option<Buffer>,
    /// The shader's results and their host copy, of one size.
    results: Option<(Buffer, Buffer, usize)>,
}

impl Gpu {
    fn new(ctx: VideoContext) -> Result<Self> {
        let mut gpu = Self {
            commands: Commands::new(&ctx, ctx.compute_queue_family(), ctx.compute_queue())?,
            descriptors: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            tables: tables::build(),
            upload: None,
            bytes: None,
            metadata: None,
            scratch: None,
            results: None,
        };
        let d = ctx.device();
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        // Slice bytes, tables, slice records, results and scratch.
        let bindings: Vec<_> = (0..5)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(buffer)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let words: Vec<_> = include_bytes!("../../../../shader/h264_entropy.spv")
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        // A failure below drops `gpu`, which destroys what was created so far.
        unsafe {
            gpu.set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;
            let sizes = [vk::DescriptorPoolSize {
                ty: buffer,
                descriptor_count: 5,
            }];
            gpu.descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorPool"))?;
            let layouts = [gpu.set_layout];
            gpu.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(gpu.descriptors)
                        .set_layouts(&layouts),
                )
                .map_err(PixelForgeError::vk("vkAllocateDescriptorSets"))?[0];
            gpu.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(PixelForgeError::vk("vkCreateShaderModule"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(gpu.layout);
            let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            d.destroy_shader_module(module, None);
            gpu.pipeline = result.map_err(|(partial, e)| {
                for handle in partial {
                    d.destroy_pipeline(handle, None);
                }
                PixelForgeError::vulkan("vkCreateComputePipelines", e)
            })?[0];
        }
        Ok(gpu)
    }

    fn submit(&mut self, batch: &Batch) -> Result<()> {
        let ctx = &self.commands.ctx;
        let limits = ctx.device_properties().limits;
        let slices = batch.slices();
        let byte_words = batch.bytes.len() / 4;
        let metadata: Vec<u32> = self.tables.iter().chain(&batch.records).copied().collect();
        // Never an empty buffer: a picture of skipped macroblocks still has its row.
        let scratch_words = batch.scratch_words.max(1);
        let result_words = RESULT_WORDS * slices;
        if slices as u32 > limits.max_compute_work_group_count[0]
            || 4 * byte_words.max(metadata.len()).max(scratch_words)
                > limits.max_storage_buffer_range as usize
            || !(4 * self.tables.len() as u64)
                .is_multiple_of(limits.min_storage_buffer_offset_alignment)
        {
            return Err(PixelForgeError::NoSuitableDevice(
                "H.264 entropy batch exceeds device limits".into(),
            ));
        }
        let upload = Upload::reserve(&mut self.upload, ctx, byte_words + metadata.len())?;
        let bytes = Buffer::reserve(&mut self.bytes, ctx, byte_words)?;
        let records = Buffer::reserve(&mut self.metadata, ctx, metadata.len())?;
        let scratch = Buffer::reserve(&mut self.scratch, ctx, scratch_words)?;
        if self.results.as_ref().is_none_or(|r| r.2 < result_words) {
            let words = result_words.next_multiple_of(1024);
            let device = Buffer::storage(ctx, words, vk::BufferUsageFlags::TRANSFER_SRC)?;
            self.results = Some((device, Buffer::readback(ctx, words)?, words));
        }
        let (results, host, _) = self.results.as_ref().expect("allocated above");
        self.commands.begin()?;
        let d = ctx.device();
        let cmd = self.commands.cmd;
        upload.stage(cmd, &batch.bytes, &metadata, bytes, records);
        let table_bytes = 4 * self.tables.len() as u64;
        let ranges = [
            (bytes.handle, 0, 4 * byte_words as u64),
            (records.handle, 0, table_bytes),
            (records.handle, table_bytes, 4 * batch.records.len() as u64),
            (results.handle, 0, 4 * result_words as u64),
            (scratch.handle, 0, 4 * scratch_words as u64),
        ]
        .map(|(buffer, offset, range)| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(range)]
        });
        let writes: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let barrier = |from, to, src, dst| {
            let memory = [vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)];
            unsafe {
                d.cmd_pipeline_barrier(
                    cmd,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    &memory,
                    &[],
                    &[],
                )
            }
        };
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let shader = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            barrier(transfer, stage, vk::AccessFlags::TRANSFER_WRITE, shader);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_dispatch(cmd, slices as u32, 1, 1);
            barrier(
                stage,
                transfer,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            results.copy_to(cmd, host);
            barrier(
                transfer,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ,
            );
        }
        self.commands.submit(None)?;
        Ok(())
    }

    /// The caller has completed the fence before reading the results.
    fn results(&self, slices: usize) -> Result<Vec<u32>> {
        let (_, host, _) = self.results.as_ref().expect("a batch was submitted");
        host.mapped(|ptr| {
            unsafe { std::slice::from_raw_parts(ptr, RESULT_WORDS * slices) }.to_vec()
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = self.commands.ctx.device();
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_describe_each_slice() {
        let stream = include_bytes!("../../../../tests/data/multislice.264");
        let units = access_units(stream);
        assert_eq!(units.len(), 30);
        let batch = Headers::default().prepare(&units[..2]).unwrap();
        // Two pictures of four CABAC slices and 300 macroblocks.
        assert_eq!(
            batch.pictures,
            [(4, 300, true, true), (4, 300, false, true)]
        );
        assert_eq!(batch.slices(), 8);
        assert_eq!(batch.scratch_words, 8 * 20 * TOP_WORDS);
        let mut end = 0;
        for slice in 0..8 {
            let r = &batch.records[SLICE_HEADER + SLICE_WORDS * slice..][..SLICE_WORDS];
            // Slice data starts on a byte under CABAC, inside this slice's bytes, which
            // start on a word.
            assert!(r[0] >= end && r[0] < r[1] && r[2] & 0xff == 0, "{r:?}");
            assert_eq!(r[3] & 1, 1);
            assert_eq!((r[6], r[7]), (20, 300));
            assert_eq!(r[9] as usize, slice * 20 * TOP_WORDS);
            assert_ne!(batch.bytes[r[1] as usize - 1], 0);
            end = (r[1] as usize).next_multiple_of(4) as u32;
        }
        // The first slice of each picture starts at macroblock 0, and an I slice uses the
        // first set of context values.
        assert_eq!(batch.records[SLICE_HEADER + 5], 0);
        assert_eq!(batch.records[SLICE_HEADER + 4 * SLICE_WORDS + 5], 0);
        assert_eq!(batch.records[SLICE_HEADER + 3] >> 16 & 3, 0);
        let image = batch.host_image();
        assert_eq!(image.len(), 4 + image[..3].iter().sum::<u32>() as usize);
    }

    #[test]
    fn a_picture_needs_its_parameter_sets() {
        let stream = include_bytes!("../../../../tests/data/bframes.264");
        let units = access_units(stream);
        // The second picture alone names parameter sets that only the first one carries.
        assert!(matches!(
            Headers::default().prepare(&units[1..2]),
            Err(PixelForgeError::InvalidInput(_))
        ));
        let mut headers = Headers::default();
        headers.prepare(&units[..1]).unwrap();
        headers.prepare(&units[1..2]).unwrap();
    }
}
