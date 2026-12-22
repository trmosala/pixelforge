//! The hybrid decoder: the entropy decoder's pictures, reconstructed on the GPU in decode
//! order.

use super::{
    EntropyDecoder, Format,
    gpu::{Gpu, Slot},
    invalid, unsupported,
};
use crate::{VideoContext, decoder::prores::ProResFrame, error::Result};
use std::{collections::VecDeque, num::NonZeroUsize};

/// One decoded picture: Y, Cb and Cr as R32_UINT images of the visible size, codes in the
/// low bits. Ownership, layouts and queue synchronization are those of [`ProResFrame`].
pub type HybridFrame = ProResFrame;

/// H.264 at 4:2:0, 4:2:2 and 4:4:4 with 8 or 10 bits, entropy on the CPU and reconstruction
/// with Vulkan compute.
///
/// Frame pictures of I, P and B slices. Pictures come out in output order: by picture order
/// count, with at most the stream's reorder depth held back, and every picture before an
/// IDR picture or memory_management_control_operation 5 first. Every decoded picture comes
/// out, those an IDR picture's no_output_of_prior_pics_flag would drop included, so that
/// each [`decode`](Self::decode) has its frame.
pub struct HybridDecoder {
    entropy: EntropyDecoder,
    gpu: Gpu,
    /// The tokens of the pictures the entropy decoder has, and the pictures on the GPU.
    /// They are older than the first ones.
    parsing: VecDeque<u64>,
    running: VecDeque<(Slot, Decoded)>,
    /// Decoded pictures that later ones may go out before.
    waiting: Vec<Decoded>,
    output: VecDeque<(HybridFrame, u64)>,
    in_flight: usize,
}

/// A picture with its token, its output order and the reorder depth of its stream.
struct Decoded {
    frame: HybridFrame,
    token: u64,
    order: (u64, i32),
    reorder: usize,
}

impl HybridDecoder {
    /// At most `in_flight` pictures are between [`decode`](Self::decode) and the end of
    /// their GPU work, and `threads` threads parse them.
    pub fn new(
        context: VideoContext,
        threads: NonZeroUsize,
        in_flight: NonZeroUsize,
    ) -> Result<Self> {
        Ok(Self {
            entropy: EntropyDecoder::new(threads, false)?,
            gpu: Gpu::new(context)?,
            parsing: VecDeque::new(),
            running: VecDeque::new(),
            waiting: Vec::new(),
            output: VecDeque::new(),
            in_flight: in_flight.get(),
        })
    }

    /// Decode one Annex B access unit; its picture comes back with `token`. Waits for the
    /// oldest picture when `in_flight` are outstanding. An error can be that of an earlier
    /// picture, and the decoder should then be [`reset`](Self::reset).
    pub fn decode(&mut self, access_unit: &[u8], token: u64) -> Result<()> {
        self.advance()?;
        while self.parsing.len() + self.running.len() >= self.in_flight {
            self.finish_oldest()?;
        }
        self.entropy.submit_if(access_unit, admit)?;
        self.parsing.push_back(token);
        Ok(())
    }

    /// The next picture that is complete. Never waits.
    pub fn try_next_frame(&mut self) -> Result<Option<(HybridFrame, u64)>> {
        self.advance()?;
        Ok(self.output.pop_front())
    }

    /// Wait until every picture is decoded, and make all of them ready to be taken, as at
    /// the end of a stream or of a seek.
    pub fn flush(&mut self) -> Result<()> {
        while !self.parsing.is_empty() || !self.running.is_empty() {
            self.finish_oldest()?;
        }
        self.bump(0);
        Ok(())
    }

    /// Drop every picture that was not taken, as for a seek. Parameter sets are kept.
    pub fn reset(&mut self) -> Result<()> {
        self.entropy.reset();
        self.parsing.clear();
        while let Some((slot, ..)) = self.running.front() {
            slot.wait()?;
            let (slot, ..) = self.running.pop_front().expect("front was present");
            self.gpu.idle.push(slot);
        }
        self.waiting.clear();
        self.output.clear();
        Ok(())
    }

    /// Download tightly packed, row-major codes per plane.
    pub fn download(&mut self, frame: &mut HybridFrame) -> Result<Vec<Vec<u16>>> {
        self.gpu.download(frame)
    }

    /// Submit what has been parsed and take what the GPU has completed.
    fn advance(&mut self) -> Result<()> {
        while self.entropy.ready() {
            self.submit_oldest()?;
        }
        while let Some((slot, ..)) = self.running.front()
            && slot.completed()?
        {
            self.finish_oldest()?;
        }
        Ok(())
    }

    /// Wait for the oldest picture's parse and submit its GPU work.
    fn submit_oldest(&mut self) -> Result<()> {
        let picture = self.entropy.receive().expect("a picture is being parsed");
        let token = self.parsing.pop_front().expect("one for each picture");
        let mut picture = picture?;
        let mut slot = self.gpu.slot()?;
        let frame = self.gpu.planes(&picture.format)?;
        let pictures = self.gpu.pictures(&picture)?;
        let submitted = slot.submit(&mut picture, pictures, frame);
        let (order, reorder) = (picture.order, picture.reorder);
        self.entropy.recycle(picture);
        match submitted {
            Ok(frame) => {
                let decoded = Decoded {
                    frame,
                    token,
                    order,
                    reorder,
                };
                self.running.push_back((slot, decoded));
            }
            Err(error) => {
                self.gpu.idle.push(slot);
                return Err(error);
            }
        }
        Ok(())
    }

    fn finish_oldest(&mut self) -> Result<()> {
        if self.running.is_empty() {
            self.submit_oldest()?;
        }
        let (slot, ..) = self.running.front().expect("just submitted");
        // Keep ownership on a host wait failure.
        slot.wait()?;
        let (slot, decoded) = self.running.pop_front().expect("front was present");
        self.gpu.idle.push(slot);
        let reorder = decoded.reorder;
        self.waiting.push(decoded);
        self.bump(reorder);
        Ok(())
    }

    /// Output pictures, the first in output order first, until at most `keep` wait and
    /// none of them is before a newer IDR picture.
    fn bump(&mut self, keep: usize) {
        let newest = self.waiting.iter().map(|d| d.order.0).max();
        while let Some((i, first)) = self.waiting.iter().enumerate().min_by_key(|(_, d)| d.order)
            && (self.waiting.len() > keep || Some(first.order.0) < newest)
        {
            let decoded = self.waiting.swap_remove(i);
            self.output.push_back((decoded.frame, decoded.token));
        }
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

impl Drop for HybridDecoder {
    fn drop(&mut self) {
        // The slots and planes must outlive their submissions.
        if let Err(error) = self.reset()
            && !matches!(error, crate::error::PixelForgeError::DeviceLost)
        {
            tracing::error!(%error, "retaining pending H.264 resources after failed GPU waits");
            std::mem::forget(std::mem::take(&mut self.running));
        }
    }
}
