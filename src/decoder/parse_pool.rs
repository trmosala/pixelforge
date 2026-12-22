//! The threads on which the hybrid decoders parse, and the memory they reuse. A codec says
//! what a [`Job`] is: a slice of H.264, a substream of H.265.

use crate::error::{PixelForgeError, Result};
use std::{
    collections::BTreeMap,
    num::NonZeroUsize,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::JoinHandle,
};

/// What one task parses.
pub(crate) trait Job: Send + Sized + 'static {
    /// What it writes. The memory is used again.
    type Symbols: Default + Send + 'static;
    /// Memory a thread keeps from one task to the next.
    type Scratch: Default;

    /// Parse and [`finish`](Task::finish) the task, or keep it somewhere until it can go on
    /// and then [`push`](Shared::push) it. A task that is dropped fails its picture.
    fn run(task: Task<Self>, shared: &Shared<Self>, scratch: &mut Self::Scratch);
}

type Reply<S> = (usize, Result<S>);

pub(crate) struct Task<J: Job> {
    pub job: J,
    pub payload: Vec<u8>,
    pub symbols: J::Symbols,
    pub cancelled: Arc<AtomicBool>,
    /// Its picture, counted from the pool's first, and its place in the picture. The lowest
    /// is taken first.
    order: (u64, usize),
    reply: mpsc::Sender<Reply<J::Symbols>>,
}

impl<J: Job> Task<J> {
    /// `Ok(false)` says that `cancelled` was seen.
    pub fn finish(self, shared: &Shared<J>, parsed: Result<bool>) {
        shared.lock().payloads.push(self.payload);
        let result = match parsed {
            Ok(true) => Ok(self.symbols),
            Ok(false) => Err(PixelForgeError::InvalidInput(
                "slice data: cancelled".into(),
            )),
            Err(error) => Err(error),
        };
        // Nobody waits for a picture whose ticket was dropped.
        let _ = self.reply.send((self.order.1, result));
    }
}

struct Queue<J: Job> {
    tasks: BTreeMap<(u64, usize), Task<J>>,
    /// Pictures submitted.
    pictures: u64,
    closed: bool,
    /// Memory to use again, so that a clip is parsed without allocating for each picture.
    payloads: Vec<Vec<u8>>,
    symbols: Vec<J::Symbols>,
}

pub(crate) struct Shared<J: Job> {
    queue: Mutex<Queue<J>>,
    wake: Condvar,
}

impl<J: Job> Shared<J> {
    /// No thread leaves the queue half changed, so one that panicked elsewhere is no reason
    /// to stop.
    fn lock(&self) -> MutexGuard<'_, Queue<J>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn push(&self, task: Task<J>) {
        self.lock().tasks.insert(task.order, task);
        self.wake.notify_one();
    }

    fn work(&self) {
        let mut scratch = J::Scratch::default();
        loop {
            let mut queue = self.lock();
            let task = loop {
                if let Some((_, task)) = queue.tasks.pop_first() {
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
            J::run(task, self, &mut scratch);
        }
    }
}

/// The tasks of one picture, being parsed.
pub(crate) struct Ticket<S> {
    replies: mpsc::Receiver<Reply<S>>,
    received: Vec<Reply<S>>,
    tasks: usize,
}

impl<S> Ticket<S> {
    /// Whether [`wait`](Self::wait) would return at once.
    pub fn ready(&mut self) -> bool {
        loop {
            match self.replies.try_recv() {
                Ok(reply) => self.received.push(reply),
                Err(mpsc::TryRecvError::Empty) => return self.received.len() == self.tasks,
                // No more will come: every task has replied or was dropped.
                Err(mpsc::TryRecvError::Disconnected) => return true,
            }
        }
    }

    /// Wait for every task. The error is that of the first one, in the picture's order, that
    /// has one.
    pub fn wait(self) -> Result<Vec<S>> {
        let mut replies = self.received;
        // Not until the senders are gone: a worker drops its own some time after it replies.
        let missing = self.tasks - replies.len();
        replies.extend(self.replies.iter().take(missing));
        replies.sort_by_key(|(index, _)| *index);
        let received = replies.len();
        let symbols = replies.into_iter().map(|(_, symbols)| symbols);
        let symbols = symbols.collect::<Result<Vec<_>>>()?;
        if received != self.tasks {
            return Err(PixelForgeError::InvalidInput(
                "slice data: a slice was dropped".into(),
            ));
        }
        Ok(symbols)
    }
}

pub(crate) struct Pool<J: Job> {
    shared: Arc<Shared<J>>,
    threads: Vec<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
}

impl<J: Job> Pool<J> {
    /// The threads are called `name` and a number.
    pub fn new(threads: NonZeroUsize, name: &str) -> Result<Self> {
        let mut pool = Self {
            shared: Arc::new(Shared {
                queue: Mutex::new(Queue {
                    tasks: BTreeMap::new(),
                    pictures: 0,
                    closed: false,
                    payloads: Vec::new(),
                    symbols: Vec::new(),
                }),
                wake: Condvar::new(),
            }),
            threads: Vec::new(),
            cancelled: Arc::default(),
        };
        for i in 0..threads.get() {
            let shared = pool.shared.clone();
            let thread = std::thread::Builder::new()
                .name(format!("{name}-{i}"))
                .spawn(move || shared.work())
                .map_err(|source| PixelForgeError::Io {
                    what: "starting a parse thread",
                    source,
                })?;
            pool.threads.push(thread);
        }
        Ok(pool)
    }

    /// Queue the tasks of one picture, in its order: a job each and the bytes it parses,
    /// which are copied one piece after another.
    pub fn submit<'a, B>(&self, jobs: Vec<(J, B)>) -> Ticket<J::Symbols>
    where
        B: IntoIterator<Item = &'a [u8]>,
    {
        let (reply, replies) = mpsc::channel();
        let count = jobs.len();
        let picture = {
            let mut queue = self.shared.lock();
            queue.pictures += 1;
            queue.pictures
        };
        for (index, (job, bytes)) in jobs.into_iter().enumerate() {
            let (payload, symbols) = {
                let mut queue = self.shared.lock();
                (queue.payloads.pop(), queue.symbols.pop())
            };
            let mut payload = payload.unwrap_or_default();
            payload.clear();
            for piece in bytes {
                payload.extend_from_slice(piece);
            }
            self.shared.push(Task {
                job,
                payload,
                symbols: symbols.unwrap_or_default(),
                cancelled: self.cancelled.clone(),
                order: (picture, index),
                reply: reply.clone(),
            });
        }
        Ticket {
            replies,
            received: Vec::with_capacity(count),
            tasks: count,
        }
    }

    pub fn recycle(&self, symbols: Vec<J::Symbols>) {
        self.shared.lock().symbols.extend(symbols);
    }

    /// Drop the tasks that have not started and tell the running ones to stop.
    pub fn cancel(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        self.cancelled = Arc::default();
        // Dropped after the lock is released: a task can hold others.
        let dropped = std::mem::take(&mut self.shared.lock().tasks);
        drop(dropped);
    }
}

impl<J: Job> Drop for Pool<J> {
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
