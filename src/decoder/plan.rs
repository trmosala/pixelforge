//! Planning a decode session: from what a stream needs and what the device
//! offers for its profile to the numbers a session is built from.
//!
//! The codec reads its parameter sets and fills a [`StreamNeeds`]. Everything
//! after that (capabilities, DPB slots, picture format, image flags) is the
//! same for every codec and lives here.

use ash::vk;
use ash::vk::TaggedStructure;
use tracing::debug;

use crate::decoder::common::DecoderCommon;
use crate::encoder::{BitDepth, ChromaFormat};
use crate::error::{PixelForgeError, Result};
use crate::video::{
    VideoFormatSupport, align_up, find_exact_format, get_video_format, profile_is_supported,
    query_supported_video_formats,
};

/// What a stream asks of a decode session, as the codec reads it from the
/// stream's own parameter sets.
pub(crate) struct StreamNeeds {
    /// The codec's name, for messages: "H.264".
    pub codec: &'static str,
    /// Coded dimensions before alignment to the device's picture granularity.
    pub width: u32,
    pub height: u32,
    pub chroma_format: ChromaFormat,
    pub bit_depth: BitDepth,
    /// Reference pictures the stream keeps in its DPB at once.
    pub references: u32,
    /// Reference pictures a single picture may use. Never more than
    /// `references`.
    pub active_references: u32,
    /// The most DPB slots the codec can address.
    pub slot_limit: u32,
    /// Pictures the stream may hold back for display-order reordering.
    pub reorder_depth: usize,
    /// Frames the caller may hold at once (`DecodeConfig::output_depth`).
    pub output_depth: usize,
    /// The stream applies film grain (AV1), which needs an output image apart
    /// from the DPB slot for every slot.
    pub film_grain: bool,
}

/// What a codec decided the session should look like.
///
/// [`DecoderCommon::plan_session`] derives these from the stream's needs and
/// the device caps; [`DecoderCommon::create_session`] turns them into Vulkan
/// objects.
pub(crate) struct SessionPlan {
    /// The codec's name, for messages.
    pub codec: &'static str,
    /// Coded dimensions, already aligned to the device's picture granularity.
    pub coded_width: u32,
    pub coded_height: u32,
    pub picture_format: vk::Format,
    pub bit_depth: BitDepth,
    pub chroma_format: ChromaFormat,
    /// DPB slots: references, the picture being decoded, and `spare_slots`.
    pub slot_count: usize,
    /// How many of `slot_count` are spare capacity for pictures pinned past the
    /// decode that produced them: those held for display-order reordering, and
    /// those handed to the caller. Zero means every emitted picture has to be
    /// copied out instead of pinned in place.
    pub spare_slots: usize,
    /// References the driver may use for a single picture.
    pub max_active_references: u32,
    /// Driver decodes straight into the DPB image (`DPB_AND_OUTPUT_COINCIDE`).
    pub coincide: bool,
    /// A decoded picture may be handed to the caller in place, pinned in its
    /// DPB slot, rather than copied out. See
    /// [`DecodeSession::pinnable`](crate::decoder::common::DecodeSession::pinnable).
    pub pinnable: bool,
    /// `dpb_usage` includes `SAMPLED`, so handed-out frames can be sampled.
    pub sampleable: bool,
    /// Picture images are created with `MUTABLE_FORMAT`, so a consumer can view
    /// their planes separately. See
    /// [`DecodeSession::plane_views`](crate::decoder::common::DecodeSession::plane_views).
    pub plane_views: bool,
    /// Creation flags for picture images, from what the driver reported.
    pub image_flags: vk::ImageCreateFlags,
    /// `image_flags` less what the driver did not report for a distinct
    /// output image's own usage.
    pub output_image_flags: vk::ImageCreateFlags,
    /// Formats views of a picture image may use. Empty unless `plane_views`.
    pub view_formats: Vec<vk::Format>,
    /// One layered DPB image rather than one image per slot.
    pub use_layered_dpb: bool,
    pub dpb_usage: vk::ImageUsageFlags,
    /// Create a film grain output image for every DPB slot.
    pub film_grain: bool,
    /// The Std header version the device reports for this profile.
    pub std_header_version: vk::ExtensionProperties,
    /// Bitstream buffer alignments the device requires, each at least one.
    pub bitstream_offset_alignment: u64,
    pub bitstream_size_alignment: u64,
}

/// The fields of `VkVideoCapabilitiesKHR` a plan uses, copied out of the
/// query's pointer chain.
struct Caps {
    flags: vk::VideoCapabilityFlagsKHR,
    min_bitstream_buffer_offset_alignment: u64,
    min_bitstream_buffer_size_alignment: u64,
    picture_access_granularity: vk::Extent2D,
    min_coded_extent: vk::Extent2D,
    max_coded_extent: vk::Extent2D,
    max_dpb_slots: u32,
    max_active_reference_pictures: u32,
    std_header_version: vk::ExtensionProperties,
}

impl DecoderCommon {
    /// Plan a session for a stream with `needs`, decoded with `profile_info`.
    ///
    /// `codec_caps` is the codec's capability struct (for example
    /// `VkVideoDecodeH264CapabilitiesKHR`), which the query must chain even
    /// when the codec reads nothing from it.
    pub fn plan_session<'a, C>(
        &self,
        profile_info: &vk::VideoProfileInfoKHR,
        codec_caps: &'a mut C,
        needs: &StreamNeeds,
    ) -> Result<SessionPlan>
    where
        C: vk::Extends<vk::VideoCapabilitiesKHR<'a>> + TaggedStructure<'a>,
    {
        let codec = needs.codec;

        // Query capabilities for this exact profile. The chain borrows the
        // caps structs, so scope it and copy the results out.
        let mut decode_caps = vk::VideoDecodeCapabilitiesKHR::default();
        let caps = {
            let mut chain = vk::VideoCapabilitiesKHR::default()
                .push(codec_caps)
                .push(&mut decode_caps);
            query_decode_caps(self, profile_info, &mut chain)?;
            Caps {
                flags: chain.flags,
                min_bitstream_buffer_offset_alignment: chain.min_bitstream_buffer_offset_alignment,
                min_bitstream_buffer_size_alignment: chain.min_bitstream_buffer_size_alignment,
                picture_access_granularity: chain.picture_access_granularity,
                min_coded_extent: chain.min_coded_extent,
                max_coded_extent: chain.max_coded_extent,
                max_dpb_slots: chain.max_dpb_slots,
                max_active_reference_pictures: chain.max_active_reference_pictures,
                std_header_version: chain.std_header_version,
            }
        };
        let decode_flags = decode_caps.flags;

        let granularity = caps.picture_access_granularity;
        let coded_width = align_up(needs.width, granularity.width.max(1));
        let coded_height = align_up(needs.height, granularity.height.max(1));
        let max_extent = caps.max_coded_extent;
        if coded_width > max_extent.width || coded_height > max_extent.height {
            return Err(PixelForgeError::InvalidInput(format!(
                "{codec} decode: stream is {}x{}, device maximum is {}x{}",
                coded_width, coded_height, max_extent.width, max_extent.height
            )));
        }

        // The stream is sound and a processor decodes it, so this is what the
        // device lacks.
        let min_extent = caps.min_coded_extent;
        if coded_width < min_extent.width || coded_height < min_extent.height {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "{codec} decode: stream is {}x{}, device minimum is {}x{}",
                coded_width, coded_height, min_extent.width, min_extent.height
            )));
        }

        let coincide =
            decode_flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
        debug!("{codec} decode capability flags: {:?}", decode_flags);
        let use_layered_dpb = !caps
            .flags
            .contains(vk::VideoCapabilityFlagsKHR::SEPARATE_REFERENCE_IMAGES);

        // The stream needs its references plus the current picture. On top of
        // that come the spare slots, which is what lets a picture stay pinned
        // in place past the decode that produced it instead of being copied
        // out: `reorder_depth` of them for pictures waiting their turn in
        // display order, and `output_depth` for frames the caller is holding.
        // The device caps bound the total.
        let required = (needs.references + 1).max(2);
        let mut slot_limit = caps.max_dpb_slots.min(needs.slot_limit);
        if required > slot_limit {
            return Err(PixelForgeError::InvalidInput(format!(
                "{codec} decode: stream needs {} DPB slots, device supports {}",
                required, caps.max_dpb_slots
            )));
        }
        let vendor_id = self.context.device_properties().vendor_id;
        if codec == "H.264" && nvidia_has_four_h264_slots(vendor_id, coded_width, coded_height) {
            slot_limit = slot_limit.min(4);
            if required > slot_limit {
                return Err(PixelForgeError::NoSuitableDevice(format!(
                    "{codec} decode: a stream of {coded_width}x{coded_height} needs {required} \
                     DPB slots, and the driver fails beyond {slot_limit}"
                )));
            }
        }
        // Spare slots only buy something when pictures can be pinned. Without
        // that they are handed out as copies, which needs no DPB slot at all,
        // so asking for spares would just reserve memory nothing uses.
        let pinnable = coincide && self.context.has_unified_image_layouts();
        let wanted_spare = if pinnable {
            needs.reorder_depth + needs.output_depth
        } else {
            0
        };
        let slot_count = (required + wanted_spare as u32).min(slot_limit) as usize;
        let spare_slots = slot_count - required as usize;
        if spare_slots < wanted_spare {
            debug!(
                "{codec} decode: {} of {} spare DPB slots available \
                 (reorder depth {} plus {} output slots; the stream's references \
                 need {} of the device's {}); pictures beyond that are copied",
                spare_slots,
                wanted_spare,
                needs.reorder_depth,
                needs.output_depth,
                required,
                caps.max_dpb_slots
            );
        }

        // Only the reference pictures are ever active at once: the current
        // picture and the output reservation are not references.
        let active_references = needs.active_references.max(1).min(required - 1);
        if active_references > caps.max_active_reference_pictures {
            return Err(PixelForgeError::InvalidInput(format!(
                "{codec} decode: stream needs {} active reference pictures, device supports {}",
                active_references, caps.max_active_reference_pictures
            )));
        }

        let preferred = get_video_format(needs.chroma_format, needs.bit_depth)?;
        let PictureFormat {
            chosen,
            output_flags,
            dpb_usage,
            sampleable,
        } = choose_picture_format(codec, preferred, coincide, |usage| {
            query_supported_video_formats(&self.context, profile_info, usage)
        })?;
        let picture_format = chosen.format;

        // MUTABLE_FORMAT lets a consumer view the picture's planes separately,
        // which is the only way to read a multi-planar image without a
        // sampler-YCbCr conversion, and the only way at all for a renderer
        // whose shaders come from a toolchain that cannot express one (naga and
        // therefore wgpu, among others). It is opportunistic: the driver
        // enumerates which creation flags it accepts for this profile, format
        // and usage, and DPB-only images on both RADV and ANV accept none.
        //
        // Naming the plane formats keeps a driver from having to assume the
        // image might be reinterpreted as anything, which is what would
        // otherwise cost it compression.
        let plane_views = chosen
            .create_flags
            .contains(vk::ImageCreateFlags::MUTABLE_FORMAT);
        let image_flags = if plane_views {
            vk::ImageCreateFlags::MUTABLE_FORMAT
        } else {
            vk::ImageCreateFlags::empty()
        };
        let view_formats: Vec<vk::Format> = if plane_views {
            let mut list = vec![picture_format];
            list.extend(crate::video::plane_view_formats(picture_format));
            list
        } else {
            Vec::new()
        };

        Ok(SessionPlan {
            codec,
            coded_width,
            coded_height,
            picture_format,
            bit_depth: needs.bit_depth,
            chroma_format: needs.chroma_format,
            slot_count,
            spare_slots,
            max_active_references: active_references,
            coincide,
            pinnable,
            sampleable,
            plane_views,
            image_flags,
            output_image_flags: image_flags & output_flags,
            view_formats,
            use_layered_dpb,
            dpb_usage,
            film_grain: needs.film_grain,
            std_header_version: caps.std_header_version,
            bitstream_offset_alignment: caps.min_bitstream_buffer_offset_alignment.max(1),
            bitstream_size_alignment: caps.min_bitstream_buffer_size_alignment.max(1),
        })
    }
}

/// Whether NVIDIA's driver has only four DPB slots for H.264 pictures of this
/// coded size, though its capabilities say more.
///
/// 620.85.02 fails in `vkEndCommandBuffer`, with `INVALID_VIDEO_STD_PARAMETERS`,
/// on the first picture that goes into a fifth, whoever encoded the stream.
fn nvidia_has_four_h264_slots(vendor_id: u32, width: u32, height: u32) -> bool {
    const NVIDIA: u32 = 0x10de;
    let height = align_up(height, 32);
    vendor_id == NVIDIA
        && width.is_power_of_two()
        && height.is_power_of_two()
        && width * height <= 32_768
}

/// Query decode capabilities for a profile.
///
/// `caps` is supplied by the caller already chained with the codec-specific
/// capability struct, since only the codec knows which one applies.
fn query_decode_caps(
    common: &DecoderCommon,
    profile_info: &vk::VideoProfileInfoKHR,
    caps: &mut vk::VideoCapabilitiesKHR,
) -> Result<()> {
    let context = &common.context;
    let video_queue_instance =
        ash::khr::video_queue::Instance::load(context.entry(), context.instance());
    let result = unsafe {
        (video_queue_instance
            .fp()
            .get_physical_device_video_capabilities_khr)(
            context.physical_device(),
            profile_info,
            caps,
        )
    };
    if profile_is_supported(result)? {
        Ok(())
    } else {
        Err(PixelForgeError::NoSuitableDevice(format!(
            "decode profile not supported: {result:?}"
        )))
    }
}

/// The picture format a session uses, and how its images are created.
#[derive(Debug)]
struct PictureFormat {
    chosen: VideoFormatSupport,
    /// Creation flags the driver reported for a distinct output image, which
    /// is listed under another usage than the DPB and can allow other flags.
    output_flags: vk::ImageCreateFlags,
    dpb_usage: vk::ImageUsageFlags,
    /// `dpb_usage` includes `SAMPLED`.
    sampleable: bool,
}

/// Find exactly `preferred` among what the device offers for this profile.
///
/// A consumer of decoded pictures is built for one format, so the first
/// format of a list is never taken in its place. `offered` asks the device
/// for one usage; its errors are returned as they are.
///
/// With coincident DPB and output, SAMPLED is tried first: the DPB image is
/// what the caller receives, and SAMPLED lets them read it in a shader instead
/// of copying it out. Sampling is optional, so the same format without it is
/// the second choice, which costs the caller a copy and keeps decoding
/// working. With a distinct output image nothing asks for SAMPLED, since
/// those pictures reach the caller as pool copies; the format has to be
/// offered for the DPB and for the output image both.
fn choose_picture_format(
    codec: &str,
    preferred: vk::Format,
    coincide: bool,
    mut offered: impl FnMut(vk::ImageUsageFlags) -> Result<Vec<VideoFormatSupport>>,
) -> Result<PictureFormat> {
    let missing = |usage: vk::ImageUsageFlags| {
        PixelForgeError::NoSuitableDevice(format!(
            "{codec} decode: the device does not offer {preferred:?} with usage {usage:?}              for this profile"
        ))
    };
    if !coincide {
        let dpb_usage = vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR;
        let output_usage =
            vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR | vk::ImageUsageFlags::TRANSFER_SRC;
        let chosen =
            find_exact_format(&offered(dpb_usage)?, preferred).ok_or_else(|| missing(dpb_usage))?;
        let output = find_exact_format(&offered(output_usage)?, preferred)
            .ok_or_else(|| missing(output_usage))?;
        return Ok(PictureFormat {
            chosen,
            output_flags: output.create_flags,
            dpb_usage,
            sampleable: false,
        });
    }
    let plain_usage = vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR
        | vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let sampled_usage = plain_usage | vk::ImageUsageFlags::SAMPLED;
    if let Some(chosen) = find_exact_format(&offered(sampled_usage)?, preferred) {
        return Ok(PictureFormat {
            chosen,
            output_flags: chosen.create_flags,
            dpb_usage: sampled_usage,
            sampleable: true,
        });
    }
    let chosen =
        find_exact_format(&offered(plain_usage)?, preferred).ok_or_else(|| missing(plain_usage))?;
    Ok(PictureFormat {
        chosen,
        output_flags: chosen.create_flags,
        dpb_usage: plain_usage,
        sampleable: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_h264_pictures_have_four_slots_on_nvidia() {
        // Streams by x264 with five and with fifteen slots, on an RTX 4080 SUPER
        // with 620.85.02.
        let failed = [
            (64, 32),
            (64, 48),
            (64, 64),
            (64, 112),
            (64, 128),
            (64, 256),
            (128, 48),
            (128, 64),
            (128, 112),
            (128, 128),
            (256, 16),
            (256, 32),
            (256, 48),
            (256, 64),
            (256, 112),
            (256, 128),
            (512, 64),
        ];
        let played = [
            (64, 80),
            (64, 96),
            (128, 96),
            (128, 160),
            (48, 48),
            (48, 64),
            (48, 128),
            (80, 48),
            (80, 64),
            (96, 48),
            (96, 64),
            (112, 48),
            (320, 64),
            (1280, 64),
            (1024, 64),
            (256, 144),
            (256, 240),
            (256, 256),
            (512, 128),
            (512, 256),
            (1024, 576),
            (2048, 1024),
        ];
        for (width, height) in failed {
            assert!(
                nvidia_has_four_h264_slots(0x10de, width, height),
                "{width}x{height}"
            );
            assert!(!nvidia_has_four_h264_slots(0x1002, width, height));
        }
        for (width, height) in played {
            assert!(
                !nvidia_has_four_h264_slots(0x10de, width, height),
                "{width}x{height}"
            );
        }
    }

    const NV12: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
    const P010: vk::Format = vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
    const SAMPLED: vk::ImageUsageFlags = vk::ImageUsageFlags::SAMPLED;
    const DPB: vk::ImageUsageFlags = vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR;

    const MUTABLE: vk::ImageCreateFlags = vk::ImageCreateFlags::MUTABLE_FORMAT;

    fn entry(format: vk::Format) -> VideoFormatSupport {
        VideoFormatSupport {
            format,
            create_flags: vk::ImageCreateFlags::empty(),
            component_mapping: vk::ComponentMapping::default(),
            image_type: vk::ImageType::TYPE_2D,
            image_tiling: vk::ImageTiling::OPTIMAL,
        }
    }

    fn offer(formats: &[vk::Format]) -> Vec<VideoFormatSupport> {
        formats.iter().copied().map(entry).collect()
    }

    #[test]
    fn an_entry_the_copy_path_cannot_read_is_passed_over() {
        use vk::ComponentSwizzle as Swizzle;
        // The same VkFormat with Cb and Cr trading places, as a 3D image, and
        // with linear tiling.
        let swapped = VideoFormatSupport {
            component_mapping: vk::ComponentMapping {
                r: Swizzle::B,
                b: Swizzle::R,
                ..Default::default()
            },
            ..entry(P010)
        };
        let unreadable = [
            swapped,
            VideoFormatSupport {
                image_type: vk::ImageType::TYPE_3D,
                ..entry(P010)
            },
            VideoFormatSupport {
                image_tiling: vk::ImageTiling::LINEAR,
                ..entry(P010)
            },
        ];
        // Spelling the format's own order out is the identity.
        let readable = VideoFormatSupport {
            create_flags: MUTABLE,
            component_mapping: vk::ComponentMapping {
                r: Swizzle::R,
                g: Swizzle::G,
                b: Swizzle::B,
                a: Swizzle::ONE,
            },
            ..entry(P010)
        };
        for coincide in [true, false] {
            let mut listed = unreadable.to_vec();
            let error = choose_picture_format("H.265", P010, coincide, |_| Ok(listed.clone()))
                .expect_err("no readable entry");
            assert!(
                matches!(error, PixelForgeError::NoSuitableDevice(_)),
                "{error}"
            );
            listed.push(readable);
            let picked = choose_picture_format("H.265", P010, coincide, |_| Ok(listed.clone()))
                .expect("a readable entry after the others");
            assert_eq!(picked.chosen.create_flags, MUTABLE);
        }
    }

    #[test]
    fn a_distinct_output_keeps_the_flags_of_its_own_entry() {
        for (dpb_flags, output_flags) in [
            (MUTABLE, vk::ImageCreateFlags::empty()),
            (vk::ImageCreateFlags::empty(), MUTABLE),
        ] {
            let picked = choose_picture_format("H.265", P010, false, |usage| {
                Ok(vec![VideoFormatSupport {
                    create_flags: if usage == DPB {
                        dpb_flags
                    } else {
                        output_flags
                    },
                    ..entry(P010)
                }])
            })
            .expect("offered for both");
            assert_eq!(picked.chosen.create_flags, dpb_flags);
            assert_eq!(picked.output_flags, output_flags);
        }
    }

    #[test]
    fn the_exact_format_is_chosen_wherever_it_is_in_the_list() {
        let picked = choose_picture_format("H.265", P010, true, |_| Ok(offer(&[NV12, P010])))
            .expect("offered second");
        assert_eq!(picked.chosen.format, P010);
        assert!(picked.sampleable && picked.dpb_usage.contains(SAMPLED));
    }

    #[test]
    fn a_sampled_list_without_the_format_does_not_hide_the_plain_one() {
        let mut asked = Vec::new();
        let picked = choose_picture_format("H.265", P010, true, |usage| {
            asked.push(usage);
            Ok(offer(if usage.contains(SAMPLED) {
                &[NV12]
            } else {
                &[P010]
            }))
        })
        .expect("offered without sampling");
        assert_eq!(picked.chosen.format, P010);
        assert!(!picked.sampleable && !picked.dpb_usage.contains(SAMPLED));
        assert_eq!(asked.len(), 2);
    }

    #[test]
    fn another_format_is_never_taken_instead() {
        for coincide in [true, false] {
            let error = choose_picture_format("H.265", P010, coincide, |_| Ok(offer(&[NV12])))
                .expect_err("only NV12 offered");
            assert!(
                matches!(error, PixelForgeError::NoSuitableDevice(_)),
                "{error}"
            );
        }
    }

    #[test]
    fn a_distinct_output_needs_the_format_for_both_images() {
        let picked = choose_picture_format("H.265", P010, false, |_| Ok(offer(&[P010])))
            .expect("offered for both");
        assert_eq!((picked.dpb_usage, picked.sampleable), (DPB, false));
        let error = choose_picture_format("H.265", P010, false, |usage| {
            Ok(offer(if usage == DPB { &[P010] } else { &[NV12] }))
        })
        .expect_err("output image lacks the format");
        assert!(matches!(error, PixelForgeError::NoSuitableDevice(_)));
    }

    #[test]
    fn a_failed_query_is_returned_and_never_reads_as_unsupported() {
        for coincide in [true, false] {
            let error = choose_picture_format("H.265", P010, coincide, |_| {
                Err(PixelForgeError::vulkan(
                    "vkGetPhysicalDeviceVideoFormatPropertiesKHR",
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                ))
            })
            .expect_err("query failed");
            assert!(matches!(error, PixelForgeError::Vulkan { .. }), "{error}");
        }
    }
}
