//! The threads that parse slices, and the memory they reuse.

use super::{
    SliceSymbols, invalid,
    motion::{Field, Publish},
    slice::{self, SliceInfo},
};
use crate::error::{PixelForgeError, Result};
use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::JoinHandle,
};

type Reply = (usize, Result<SliceSymbols>);

struct Task {
    info: SliceInfo,
    payload: Vec<u8>,
    symbols: SliceSymbols,
    /// Where the slice is in its picture.
    index: usize,
    reply: mpsc::Sender<Reply>,
    cancelled: Arc<AtomicBool>,
    /// Sets the slice's motion, or None if the task is dropped without it.
    publish: Publish,
}

#[derive(Default)]
struct Queue {
    tasks: VecDeque<Task>,
    closed: bool,
    /// Memory to use again, so that a clip is parsed without allocating for each picture.
    payloads: Vec<Vec<u8>>,
    symbols: Vec<SliceSymbols>,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
}

impl Shared {
    /// No thread leaves the queue half changed, so one that panicked elsewhere is no reason
    /// to stop.
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn work(&self, checked: bool) {
        let mut rbsp = Vec::new();
        loop {
            let mut queue = self.lock();
            let task = loop {
                if let Some(task) = queue.tasks.pop_front() {
                    break task;
                }
                if queue.closed {
                    return;
                }
                queue = self
                    .wake
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
            };
            drop(queue);
            let Task {
                info,
                payload,
                mut symbols,
                index,
                reply,
                cancelled,
                publish,
            } = task;
            let parse = match checked {
                true => slice::parse::<true>,
                false => slice::parse::<false>,
            };
            let parsed = parse(
                &info,
                &payload,
                &mut rbsp,
                &mut symbols,
                &cancelled,
                Some(publish),
            );
            self.lock().payloads.push(payload);
            let result = match parsed {
                Ok(true) => Ok(symbols),
                Ok(false) => Err(invalid("H.264 slice data: cancelled")),
                Err(error) => Err(error),
            };
            // Nobody waits for a picture whose ticket was dropped.
            let _ = reply.send((index, result));
        }
    }
}

/// The slices of one picture, being parsed.
pub(super) struct Ticket {
    replies: mpsc::Receiver<Reply>,
    received: Vec<Reply>,
    slices: usize,
}

impl Ticket {
    /// Whether [`wait`](Self::wait) would return at once.
    pub(super) fn ready(&mut self) -> bool {
        self.received.extend(self.replies.try_iter());
        self.received.len() == self.slices
    }

    /// Wait for every slice. The error is that of the first slice, in the picture's order,
    /// that has one.
    pub(super) fn wait(self) -> Result<Vec<SliceSymbols>> {
        let mut replies = self.received;
        // Not until the senders are gone: a worker drops its own some time after it replies.
        let missing = self.slices - replies.len();
        replies.extend(self.replies.iter().take(missing));
        replies.sort_by_key(|(index, _)| *index);
        let received = replies.len();
        let slices = replies.into_iter().map(|(_, slice)| slice);
        let slices = slices.collect::<Result<Vec<_>>>()?;
        if received != self.slices {
            return Err(invalid("H.264 slice data: a slice was dropped"));
        }
        Ok(slices)
    }
}

pub(super) struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
}

impl Pool {
    pub(super) fn new(threads: NonZeroUsize, checked: bool) -> Result<Self> {
        let mut pool = Self {
            shared: Arc::default(),
            threads: Vec::new(),
            cancelled: Arc::default(),
        };
        for i in 0..threads.get() {
            let shared = pool.shared.clone();
            let thread = std::thread::Builder::new()
                .name(format!("h264-entropy-{i}"))
                .spawn(move || shared.work(checked))
                .map_err(|source| PixelForgeError::Io {
                    what: "starting a parse thread",
                    source,
                })?;
            pool.threads.push(thread);
        }
        Ok(pool)
    }

    /// Parse the slices of one picture, whose motion goes to `field`.
    pub(super) fn submit(&self, slices: Vec<(SliceInfo, &[u8])>, field: Arc<Field>) -> Ticket {
        let (reply, replies) = mpsc::channel();
        let count = slices.len();
        for (index, (info, payload)) in slices.into_iter().enumerate() {
            let (bytes, symbols) = {
                let mut queue = self.shared.lock();
                (queue.payloads.pop(), queue.symbols.pop())
            };
            let mut bytes = bytes.unwrap_or_default();
            bytes.clear();
            bytes.extend_from_slice(payload);
            self.shared.lock().tasks.push_back(Task {
                info,
                payload: bytes,
                symbols: symbols.unwrap_or_default(),
                index,
                reply: reply.clone(),
                cancelled: self.cancelled.clone(),
                publish: Publish {
                    field: field.clone(),
                    slice: index,
                },
            });
            self.shared.wake.notify_one();
        }
        Ticket {
            replies,
            received: Vec::with_capacity(count),
            slices: count,
        }
    }

    pub(super) fn recycle(&self, slices: Vec<SliceSymbols>) {
        self.shared.lock().symbols.extend(slices);
    }

    /// Drop the tasks that have not started and tell the running ones to stop.
    pub(super) fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.cancelled = Arc::default();
        self.shared.lock().tasks.clear();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.cancel();
        self.shared.lock().closed = true;
        self.shared.wake.notify_all();
        for thread in self.threads.drain(..) {
            // It has told its picture's ticket already, by dropping its sender.
            let _ = thread.join();
        }
    }
}
