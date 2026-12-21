//! Synchronous queue submissions and a timeline for same-device consumers.
use crate::{
    TimelinePoint, VideoContext,
    error::{PixelForgeError, Result},
    video,
};
use ash::vk;

pub(in crate::decoder) struct Commands {
    pub ctx: VideoContext,
    queue: vk::Queue,
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    fence: vk::Fence,
    timeline: video::TimelineChain,
}
impl Commands {
    pub fn new(ctx: &VideoContext, family: u32, queue: vk::Queue) -> Result<Self> {
        let mut c = Self {
            ctx: ctx.clone(),
            queue,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            timeline: video::TimelineChain::new(ctx)?,
        };
        c.pool = video::create_command_pool(ctx, family)?;
        c.cmd = video::allocate_command_buffers(ctx, c.pool, 1)?[0];
        c.fence = video::create_fence(ctx, false)?;
        Ok(c)
    }
    pub fn begin(&self) -> Result<()> {
        let d = self.ctx.device();
        unsafe {
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .map_err(PixelForgeError::vk("vkResetCommandPool"))?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(PixelForgeError::vk("vkBeginCommandBuffer"))
        }
    }

    pub fn finish(&mut self, wait: Option<TimelinePoint>) -> Result<TimelinePoint> {
        let point = self.submit(wait)?;
        self.wait()?;
        Ok(point)
    }

    pub fn submit(&mut self, wait: Option<TimelinePoint>) -> Result<TimelinePoint> {
        let d = self.ctx.device();
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd)];
        let (semaphore, value) = self.timeline.pending_signal();
        let point = TimelinePoint::new(semaphore, value);
        let waits = wait.map(|p| p.wait_info());
        let signals = [point.wait_info()];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmds)
            .wait_semaphore_infos(waits.as_slice())
            .signal_semaphore_infos(&signals);
        unsafe {
            d.end_command_buffer(self.cmd)
                .map_err(PixelForgeError::vk("vkEndCommandBuffer"))?;
            d.reset_fences(&[self.fence])
                .map_err(PixelForgeError::vk("vkResetFences"))?;
            self.ctx
                .submit2(self.queue, &[submit], self.fence)
                .map_err(PixelForgeError::vk("vkQueueSubmit2"))?;
            self.timeline.commit();
        }
        Ok(point)
    }

    /// Whether the last submission has completed.
    pub fn completed(&self) -> Result<bool> {
        match unsafe { self.ctx.device().get_fence_status(self.fence) } {
            Err(vk::Result::ERROR_DEVICE_LOST) => Err(PixelForgeError::DeviceLost),
            status => status.map_err(PixelForgeError::vk("vkGetFenceStatus")),
        }
    }

    pub fn wait(&self) -> Result<()> {
        unsafe {
            match self
                .ctx
                .device()
                .wait_for_fences(&[self.fence], true, u64::MAX)
            {
                Ok(()) => (),
                Err(vk::Result::ERROR_DEVICE_LOST) => return Err(PixelForgeError::DeviceLost),
                // A successful queue-idle wait also establishes completion.
                Err(_) => self
                    .ctx
                    .wait_queue_idle(self.queue)
                    .map_err(PixelForgeError::vk("vkQueueWaitIdle"))?,
            }
        }
        Ok(())
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device().destroy_command_pool(self.pool, None);
            self.ctx.device().destroy_fence(self.fence, None);
        }
        // A frame may still carry this point after its decoder has gone.
        self.ctx.retire_semaphore(self.timeline.semaphore());
    }
}
