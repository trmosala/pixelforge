//! The hybrid decoders for H.264 and H.265: an entropy decoder's pictures, reconstructed on
//! the GPU in decode order.

pub(super) mod gpu;

use super::prores::ProResFrame;
use crate::{VideoContext, error::Result};
use gpu::{Gpu, Pictures, Planes, Slot};
use std::{collections::VecDeque, num::NonZeroUsize, sync::Arc};

/// One decoded picture: Y, Cb and Cr as R32_UINT images of the visible size, codes in the
/// low bits. Ownership, layouts and queue synchronization are those of [`ProResFrame`].
pub type HybridFrame = ProResFrame;

/// What a codec brings: its entropy decoder, and the passes that reconstruct a picture from
/// the symbols.
pub trait Codec: Sized {
    type Picture;
    /// For messages.
    const NAME: &'static str;
    /// The SPIR-V of each pass, and the value of its specialization constant 0 if it has one.
    const PASSES: &'static [(&'static [u8], Option<u32>)];
    /// Bytes of shared memory that the largest pass uses.
    const SHARED_MEMORY: u32;
    /// The most pictures to reconstruct side by side.
    const TOGETHER: usize;

    fn new(threads: NonZeroUsize) -> Result<Self>;
    /// Queue one access unit, or refuse it if the passes cannot take its picture. False says
    /// that the picture is to be left out.
    fn submit(&mut self, access_unit: &[u8]) -> Result<bool>;
    /// Whether [`receive`](Self::receive) would return at once.
    fn ready(&mut self) -> bool;
    /// Wait for the oldest queued picture.
    fn receive(&mut self) -> Option<Result<Self::Picture>>;
    fn recycle(&mut self, picture: Self::Picture);
    /// Drop every queued picture.
    fn reset(&mut self);

    fn layout(picture: &Self::Picture) -> Layout;
    /// Whether `picture` can be reconstructed side by side with `before`, which is one of those
    /// before it.
    fn independent(picture: &Self::Picture, before: &Self::Picture) -> bool;
    /// Record the reconstruction of one to [`TOGETHER`](Self::TOGETHER) pictures, each into
    /// its region of the picture buffer and into its planes. The slot is idle.
    fn reconstruct(slot: &mut Slot, pictures: Vec<Target<Self::Picture>>) -> Result<()>;
}

/// A picture and where it goes.
pub struct Target<'a, P> {
    pub picture: &'a mut P,
    pub pictures: Arc<Pictures>,
    pub planes: Planes,
}

/// Submissions that keep the GPU busy: one that runs and one that starts when it ends. While
/// there are as many, parsed pictures wait for others to go together.
const SUBMISSIONS: usize = 2;

/// The memory of a picture, and its place in the output.
#[derive(Clone)]
pub struct Layout {
    /// The visible size of Y, Cb and Cr.
    pub planes: [(u32, u32); 3],
    /// Of luma and chroma.
    pub bit_depth: [u32; 2],
    /// The words of the picture's samples in the picture buffer, and how many pictures that
    /// holds.
    pub region: usize,
    pub regions: usize,
    /// Pictures go out by it, at most `reorder` of them held back.
    pub order: (u64, i32),
    pub reorder: usize,
    /// Whether it goes out at all.
    pub shown: bool,
}

/// A hybrid decoder: entropy on the CPU and reconstruction with Vulkan compute.
///
/// Pictures come out in output order, with at most the stream's reorder depth held back.
/// Each [`decode`](Self::decode) has its frame, but for the pictures of H.265 that the stream
/// says not to output, and those that refer to ones before the point where decoding started.
pub struct HybridDecoder<C: Codec> {
    entropy: C,
    gpu: Gpu,
    /// From the newest on: the tokens of the pictures the entropy decoder has, the pictures it
    /// is done with, and those on the GPU by submission.
    parsing: VecDeque<u64>,
    parsed: VecDeque<(C::Picture, u64)>,
    running: VecDeque<(Slot, Vec<Decoded>)>,
    /// Decoded pictures that later ones may go out before.
    waiting: Vec<Decoded>,
    output: VecDeque<(HybridFrame, u64)>,
    in_flight: usize,
}

/// A picture with its token, its output order, the reorder depth of its stream and whether it
/// goes out.
struct Decoded {
    frame: HybridFrame,
    token: u64,
    order: (u64, i32),
    reorder: usize,
    shown: bool,
}

impl<C: Codec> HybridDecoder<C> {
    /// At most `in_flight` pictures are between [`decode`](Self::decode) and the end of
    /// their GPU work, and `threads` threads parse them.
    pub fn new(
        context: VideoContext,
        threads: NonZeroUsize,
        in_flight: NonZeroUsize,
    ) -> Result<Self> {
        Ok(Self {
            entropy: C::new(threads)?,
            gpu: Gpu::new(context, C::NAME, C::PASSES, C::SHARED_MEMORY)?,
            parsing: VecDeque::new(),
            parsed: VecDeque::new(),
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
        while self.outstanding() >= self.in_flight {
            self.finish_oldest()?;
        }
        if self.entropy.submit(access_unit)? {
            self.parsing.push_back(token);
        }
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
        while self.outstanding() > 0 {
            self.finish_oldest()?;
        }
        self.bump(0, 0);
        Ok(())
    }

    /// Drop every picture that was not taken, as for a seek. Parameter sets are kept.
    pub fn reset(&mut self) -> Result<()> {
        self.entropy.reset();
        self.parsing.clear();
        self.parsed.clear();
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

    /// Pictures between [`decode`](Self::decode) and the end of their GPU work.
    fn outstanding(&self) -> usize {
        let running = self.running.iter().map(|(_, pictures)| pictures.len());
        self.parsing.len() + self.parsed.len() + running.sum::<usize>()
    }

    /// Submit what has been parsed and take what the GPU has completed.
    fn advance(&mut self) -> Result<()> {
        while let Some((slot, ..)) = self.running.front()
            && slot.completed()?
        {
            self.finish_oldest()?;
        }
        while self.entropy.ready() {
            self.receive()?;
        }
        // Pictures wait for others to join them only while the GPU has enough to do.
        while !self.parsed.is_empty()
            && (self.running.len() < SUBMISSIONS || self.parsed.len() >= C::TOGETHER)
        {
            self.submit()?;
        }
        Ok(())
    }

    /// Wait for the oldest picture's parse.
    fn receive(&mut self) -> Result<()> {
        let picture = self.entropy.receive().expect("a picture is being parsed");
        let token = self.parsing.pop_front().expect("one for each picture");
        self.parsed.push_back((picture?, token));
        Ok(())
    }

    /// Submit the GPU work of the oldest parsed pictures.
    fn submit(&mut self) -> Result<()> {
        let most = self.parsed.len().min(C::TOGETHER);
        let picture = |i: usize| &self.parsed[i].0;
        let joins = |&i: &usize| (0..i).all(|before| C::independent(picture(i), picture(before)));
        let count = (0..most).take_while(joins).count();
        let mut batch: Vec<_> = self.parsed.drain(..count).collect();
        let mut slot = self.gpu.slot()?;
        let submitted = Self::submit_to(&mut self.gpu, &mut slot, &mut batch);
        for (picture, _) in batch {
            self.entropy.recycle(picture);
        }
        match submitted {
            Ok(decoded) => {
                self.running.push_back((slot, decoded));
                Ok(())
            }
            Err(error) => {
                match slot.stuck {
                    true => std::mem::forget(slot),
                    false => self.gpu.idle.push(slot),
                }
                Err(error)
            }
        }
    }

    fn submit_to(
        gpu: &mut Gpu,
        slot: &mut Slot,
        batch: &mut [(C::Picture, u64)],
    ) -> Result<Vec<Decoded>> {
        let mut decoded = Vec::new();
        let mut targets = Vec::new();
        for (picture, token) in batch {
            let layout = C::layout(picture);
            let planes = gpu.planes(&layout)?;
            decoded.push((planes.clone(), *token, layout.clone()));
            targets.push(Target {
                pictures: gpu.pictures(&layout)?,
                planes,
                picture,
            });
        }
        C::reconstruct(slot, targets)?;
        let ready = match slot.finish() {
            Ok(ready) => ready,
            Err(error) => {
                // The slot is kept, and with it the planes that it writes.
                if slot.stuck {
                    std::mem::forget(decoded);
                }
                return Err(error);
            }
        };
        let decoded = decoded.into_iter();
        Ok(decoded
            .map(|(planes, token, layout)| Decoded {
                frame: HybridFrame { planes, ready },
                token,
                order: layout.order,
                reorder: layout.reorder,
                shown: layout.shown,
            })
            .collect())
    }

    fn finish_oldest(&mut self) -> Result<()> {
        if self.running.is_empty() {
            if self.parsed.is_empty() {
                self.receive()?;
            }
            self.submit()?;
        }
        let (slot, ..) = self.running.front().expect("just submitted");
        // Keep ownership on a host wait failure.
        slot.wait()?;
        let (slot, decoded) = self.running.pop_front().expect("front was present");
        self.gpu.idle.push(slot);
        for picture in decoded {
            let (reorder, epoch) = (picture.reorder, picture.order.0);
            if picture.shown {
                self.waiting.push(picture);
            }
            self.bump(reorder, epoch);
        }
        Ok(())
    }

    /// Output pictures, the first in output order first, until at most `keep` wait and
    /// none of them is before `epoch`, that of the newest picture, which may not be shown.
    fn bump(&mut self, keep: usize, epoch: u64) {
        while let Some((i, first)) = self.waiting.iter().enumerate().min_by_key(|(_, d)| d.order)
            && (self.waiting.len() > keep || first.order.0 < epoch)
        {
            let decoded = self.waiting.swap_remove(i);
            self.output.push_back((decoded.frame, decoded.token));
        }
    }
}

impl<C: Codec> Drop for HybridDecoder<C> {
    fn drop(&mut self) {
        // The slots and planes must outlive their submissions.
        if let Err(error) = self.reset()
            && !self.running.iter().all(|(slot, _)| slot.released())
        {
            tracing::error!(%error, "retaining pending {} resources after failed GPU waits", C::NAME);
            std::mem::forget(std::mem::take(&mut self.running));
        }
    }
}
