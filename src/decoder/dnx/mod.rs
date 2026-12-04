//! Progressive Avid DNxHD and DNxHR (SMPTE ST 2019-1), decoded with Vulkan
//! compute: DNxHD at 8 and 10 bits and DNxHR LB, SQ, HQ and HQX, all 4:2:2,
//! and DNxHR 444 as 10-bit YCbCr.
//!
//! A frame carries one independent bit stream per macroblock row. One shader
//! invocation reads each row, and a second pass reconstructs every macroblock
//! in parallel. The integer inverse transforms match FFmpeg's `dnxhd` decoder
//! bit for bit. 12-bit, RGB-coded 4:4:4, DNxHD 444, alpha and interlace are
//! rejected before any GPU work.

mod parser;
mod pipeline;
mod slot;
mod tables;

use super::prores::{ProResFrame, commands::Commands, readback};
use crate::{
    VideoContext,
    error::{PixelForgeError, Result},
};
pub use parser::{MAX_FRAME_BYTES, frame_size};
use thiserror::Error;

/// Frame syntax errors detected before submission or during bounded GPU entropy decoding.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DnxError {
    #[error("expected a DNxHD or DNxHR frame header")]
    Identifier,
    #[error("unsupported DNx compression ID {0}: interlaced, DNxHD 444 or unknown")]
    CompressionId(u32),
    #[error("unsupported DNx bit depth code {0}: the profile has another depth, or it is 12-bit")]
    Depth(u8),
    #[error("unsupported DNx chroma format or colour transform flags {0:#04x}")]
    Chroma(u8),
    #[error("interlaced DNx is unsupported")]
    Interlace,
    #[error("DNx alpha is unsupported")]
    Alpha,
    #[error("invalid DNx dimensions or frame size")]
    Size,
    #[error("invalid DNx {0}")]
    Syntax(&'static str),
    #[error("invalid DNx entropy data in macroblock row {row}")]
    Entropy { row: u32 },
}

/// One decoded frame: Y, Cb and Cr as R32_UINT images holding 8- or 10-bit
/// codes in the low bits, with chroma at half width unless the profile is
/// 4:4:4. Ownership, layouts and queue synchronization are those of
/// [`ProResFrame`].
pub type DnxFrame = ProResFrame;

/// Frame-aligned compute decoder. [`decode`](Self::decode) completes one
/// packet. For sequential playback, [`try_submit`](Self::try_submit) and
/// [`receive`](Self::receive) keep up to two frames on the GPU, in two slots
/// that each own their staging, workspace and fence.
pub struct DnxDecoder {
    transfer: Commands,
    idle: Vec<slot::Slot>,
    pending: std::collections::VecDeque<(slot::Slot, DnxFrame)>,
}

impl DnxDecoder {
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
    pub fn decode(&mut self, packet: &[u8]) -> Result<DnxFrame> {
        if !self.pending.is_empty() {
            return Err(PixelForgeError::InvalidInput(
                "receive queued DNx frames before synchronous decode".into(),
            ));
        }
        self.try_submit(packet)?;
        Ok(self.receive()?.expect("just submitted one picture"))
    }

    /// Validate the packet structure and submit its GPU work. At most two
    /// frames can be pending. A full queue returns `Ok(false)` without
    /// consuming the packet. Receive the oldest result and retry.
    /// The caller may release the packet immediately on return.
    pub fn try_submit(&mut self, packet: &[u8]) -> Result<bool> {
        if self.pending.len() == 2 {
            return Ok(false);
        }
        let mut slot = match self.idle.pop() {
            Some(slot) => slot,
            None => slot::Slot::new(self.transfer.ctx.clone())?,
        };
        match slot.submit(packet) {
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
    pub fn receive(&mut self) -> Result<Option<DnxFrame>> {
        let Some((slot, _)) = self.pending.front() else {
            return Ok(None);
        };
        // Keep ownership on a host wait failure. A subsequent receive can retry.
        slot.wait()?;
        let (slot, frame) = self.pending.pop_front().expect("front was present");
        let result = slot.result(frame);
        self.idle.push(slot);
        result.map(Some)
    }

    /// Download tightly packed, row-major codes per plane, on the context's
    /// transfer queue.
    pub fn download(&mut self, frame: &mut DnxFrame) -> Result<Vec<Vec<u16>>> {
        readback::download(&mut self.transfer, frame)
    }
}

impl Drop for DnxDecoder {
    fn drop(&mut self) {
        // All pending descriptor sets, command buffers and images must outlive their submissions.
        for job in self.pending.drain(..) {
            match job.0.wait() {
                Ok(()) | Err(PixelForgeError::DeviceLost) => (),
                Err(error) => {
                    // Neither the fence nor queue-idle wait established completion.
                    // Keep all device references alive instead of freeing in-use resources.
                    tracing::error!(%error, "retaining pending DNx resources after failed GPU waits");
                    std::mem::forget(job);
                }
            }
        }
    }
}
