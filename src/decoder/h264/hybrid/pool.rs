//! A slice as a task of the parse pool.

use super::{
    SliceSymbols,
    motion::Publish,
    slice::{self, SliceInfo},
};
use crate::decoder::parse_pool::{Job, Shared, Task};

pub(super) struct Slice {
    pub info: SliceInfo,
    pub checked: bool,
    /// Sets the slice's motion, or None if the task is dropped without it.
    pub publish: Option<Publish>,
}

impl Job for Slice {
    type Symbols = SliceSymbols;
    /// The RBSP.
    type Scratch = Vec<u8>;

    fn run(mut task: Task<Self>, shared: &Shared<Self>, rbsp: &mut Vec<u8>) {
        let parse = match task.job.checked {
            true => slice::parse::<true>,
            false => slice::parse::<false>,
        };
        let parsed = parse(
            &task.job.info,
            &task.payload,
            rbsp,
            &mut task.symbols,
            &task.cancelled,
            task.job.publish.take(),
        );
        task.finish(shared, parsed);
    }
}
