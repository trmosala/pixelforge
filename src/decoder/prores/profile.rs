//! Optional same-queue GPU timestamps. All intervals are read after the decode fence.
use super::*;
use std::time::Instant;

pub(super) struct Profile {
    ctx: VideoContext,
    pool: vk::QueryPool,
    mask: u64,
}

impl Profile {
    pub fn new(ctx: &VideoContext) -> Result<Option<Self>> {
        if !tracing::enabled!(target: "prores_timing", tracing::Level::DEBUG) {
            return Ok(None);
        }
        let props = unsafe {
            ctx.instance()
                .get_physical_device_queue_family_properties(ctx.physical_device())
        };
        let bits = props[ctx.compute_queue_family() as usize].timestamp_valid_bits;
        if bits == 0 {
            return Ok(None);
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(10);
        let pool = unsafe { ctx.device().create_query_pool(&info, None) }
            .map_err(PixelForgeError::vk("vkCreateQueryPool"))?;
        Ok(Some(Self {
            ctx: ctx.clone(),
            pool,
            mask: u64::MAX >> (64 - bits),
        }))
    }

    pub fn stamp(&self, cmd: vk::CommandBuffer, index: u32) {
        unsafe {
            if index == 0 {
                self.ctx
                    .device()
                    .cmd_reset_query_pool(cmd, self.pool, 0, 10);
            }
            self.ctx.device().cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                index,
            );
        }
    }

    pub fn log(&self, stages: [Instant; 5], planes: usize, upload_record_us: f64) -> Result<()> {
        let mut ticks = [0u64; 10];
        unsafe {
            self.ctx.device().get_query_pool_results(
                self.pool,
                0,
                &mut ticks[..2 + 2 * planes],
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .map_err(PixelForgeError::vk("vkGetQueryPoolResults"))?;
        let gpu_us = |i: usize| {
            (ticks[i + 1].wrapping_sub(ticks[i]) & self.mask) as f64
                * f64::from(self.ctx.device_properties().limits.timestamp_period)
                / 1000.
        };
        let cpu_us = |i: usize| (stages[i + 1] - stages[i]).as_secs_f64() * 1e6;
        tracing::debug!(target: "prores_timing", parse_us=cpu_us(0), alloc_us=cpu_us(1),
            record_us=cpu_us(2), upload_record_us, submit_wait_us=cpu_us(3), gpu_upload_us=gpu_us(0), gpu_entropy_us=(0..planes).map(|i| gpu_us(1+2*i)).sum::<f64>(), gpu_idct_write_us=(0..planes).map(|i| gpu_us(2+2*i)).sum::<f64>());
        Ok(())
    }
}
impl Drop for Profile {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device().destroy_query_pool(self.pool, None);
        }
    }
}
