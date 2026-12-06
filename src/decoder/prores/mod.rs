//! Progressive Apple ProRes (SMPTE RDD 36:2022), decoded with Vulkan compute.

mod parser;
mod pool;
use std::sync::Arc;

use thiserror::Error;

/// Frame syntax errors detected before submission or during bounded GPU entropy decoding.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProResError {
    #[error("expected an icpf ProRes frame (RAW is unsupported)")]
    Identifier,
    #[error("unsupported ProRes bitstream version {0}")]
    Version(u8),
    #[error("unsupported ProRes interlace mode {0}")]
    Interlace(u8),
    #[error("unsupported ProRes chroma format {0}")]
    Chroma(u8),
    #[error("unsupported ProRes alpha channel type or version combination {0}")]
    Alpha(u8),
    #[error("invalid ProRes dimensions or frame size")]
    Size,
    #[error("invalid ProRes {0}")]
    Syntax(&'static str),
    #[error("invalid ProRes entropy data in slice {slice}, component {plane}")]
    Entropy { slice: u32, plane: u32 },
}

pub(super) mod commands;
mod pipeline;
mod profile;
pub(super) mod readback;
pub(super) mod resources;
mod slot;
use crate::{
    TimelinePoint, VideoContext,
    error::{PixelForgeError, Result},
};
use ash::vk;
use commands::Commands;
pub use parser::MAX_FRAME_BYTES;
use parser::Picture;
use pipeline::Pipeline;
use resources::Buffer;
pub use resources::ProResPlane;

/// One fully decoded, progressive frame. Planes are ordered Y, Cb, Cr, then
/// optional alpha. All have the luma height. For 4:2:2 the chroma
/// width is ceil(width / 2). For 4:4:4 all widths are equal.
///
/// Each frame owns its images and keeps the device alive independently of the
/// decoder. Images are returned in GENERAL on the compute queue after fence
/// completion. Graphics, compute and transfer families share them. A consumer
/// on another queue waits on [`ProResFrame::ready`] before reading. Users of raw
/// Vulkan handles must synchronize their queue use, restore GENERAL before
/// readback, and hold the frame until all GPU reads complete.
pub struct ProResFrame {
    pub(in crate::decoder) planes: Arc<[ProResPlane]>,
    pub(in crate::decoder) ready: TimelinePoint,
}

impl ProResFrame {
    /// Wait on this point at the first consuming stage when using another queue,
    /// submitting under [`VideoContext::lock_submissions`](crate::vulkan::VideoContext::lock_submissions).
    /// Readback updates the point after restoring the plane layouts.
    pub fn ready(&self) -> TimelinePoint {
        self.ready
    }

    pub fn planes(&self) -> &[ProResPlane] {
        &self.planes
    }
    /// Color output depth. The optional alpha plane preserves its coded 8 or 16
    /// bits and reports its own depth via [`ProResPlane::bit_depth`]. The ProRes
    /// bitstream has no color source-depth field. By default we render 4:2:2 to 10 bits and
    /// 4:4:4 to 12, using low-aligned integer codes for all components.
    pub fn bit_depth(&self) -> u32 {
        self.planes[0].bit_depth()
    }
}

/// Frame-aligned compute decoder for progressive ProRes 422/4444. The default
/// [`decode`](Self::decode) call validates and completes exactly one packet.
/// For sequential playback, [`try_submit`](Self::try_submit) and
/// [`receive`](Self::receive) overlap host work with GPU work on adjacent frames.
pub struct ProResDecoder {
    transfer: Commands,
    idle: Vec<slot::Slot>,
    pending: std::collections::VecDeque<(slot::Slot, slot::Submission)>,
}

impl ProResDecoder {
    pub fn new(context: VideoContext) -> Result<Self> {
        Ok(Self {
            transfer: Commands::new(
                &context,
                context.transfer_queue_family(),
                context.transfer_queue(),
            )?,
            idle: vec![slot::Slot::new(context)?],
            pending: Default::default(),
        })
    }

    /// Decode and check one frame synchronously. Drain outstanding pipelined
    /// work before switching back to synchronous decoding.
    pub fn decode(&mut self, packet: &[u8]) -> Result<ProResFrame> {
        self.decode_inner(packet, None)
    }

    /// Use the container decoder's negotiated native output precision. Opaque 4:4:4
    /// can also be rendered at 10 bits. Alpha retains its independent coded depth.
    pub fn decode_at_depth(&mut self, packet: &[u8], depth: u32) -> Result<ProResFrame> {
        self.decode_inner(packet, Some(depth))
    }

    fn decode_inner(&mut self, packet: &[u8], depth: Option<u32>) -> Result<ProResFrame> {
        if !self.pending.is_empty() {
            return Err(PixelForgeError::InvalidInput(
                "receive queued ProRes frames before synchronous decode".into(),
            ));
        }
        self.submit(packet, depth)?;
        Ok(self.receive()?.expect("just submitted one picture"))
    }

    /// Validate the packet structure and submit its GPU work. At most two
    /// frames can be pending. A full queue returns `Ok(false)` without
    /// consuming the packet. Receive the oldest result and retry.
    /// The caller may release the packet immediately on return.
    pub fn try_submit(&mut self, packet: &[u8]) -> Result<bool> {
        self.submit(packet, None)
    }

    /// [`try_submit`](Self::try_submit) at the precision rules of
    /// [`decode_at_depth`](Self::decode_at_depth).
    pub fn try_submit_at_depth(&mut self, packet: &[u8], depth: u32) -> Result<bool> {
        self.submit(packet, Some(depth))
    }

    fn submit(&mut self, packet: &[u8], depth: Option<u32>) -> Result<bool> {
        if self.pending.len() == 2 {
            return Ok(false);
        }
        let mut slot = match self.idle.pop() {
            Some(slot) => slot,
            None => slot::Slot::new(self.transfer.ctx.clone())?,
        };
        match slot.submit(packet, depth) {
            Ok(frame) => {
                self.pending.push_back((slot, frame));
                Ok(true)
            }
            Err(error) => {
                self.idle.push(slot);
                Err(error)
            }
        }
    }

    /// Wait for the oldest submission and check its entropy status. A rejected
    /// frame is consumed. Later queued results remain available in order.
    /// Returns `Ok(None)` if the queue is empty.
    pub fn receive(&mut self) -> Result<Option<ProResFrame>> {
        let Some((slot, _)) = self.pending.front() else {
            return Ok(None);
        };
        // Keep ownership on a host wait failure. A subsequent receive can retry.
        slot.wait()?;
        let (slot, submission) = self.pending.pop_front().expect("front was present");
        let result = slot.result(submission);
        self.idle.push(slot);
        result.map(Some)
    }
}

impl Drop for ProResDecoder {
    fn drop(&mut self) {
        // All pending descriptor sets, command buffers and images must outlive their submissions.
        for job in self.pending.drain(..) {
            match job.0.wait() {
                Ok(()) | Err(PixelForgeError::DeviceLost) => (),
                Err(error) => {
                    // Neither the fence nor queue-idle wait established completion.
                    // Keep all device references alive instead of freeing in-use resources.
                    tracing::error!(%error, "retaining pending ProRes resources after failed GPU waits");
                    std::mem::forget(job);
                }
            }
        }
    }
}
