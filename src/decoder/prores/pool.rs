//! The synchronous fence makes decoder-private buffers reusable. Image reuse
//! additionally requires the last frame lease to have been released.
use super::*;

#[derive(Default)]
pub(super) struct Images(Vec<Arc<[ProResPlane]>>);

impl Images {
    pub fn acquire(
        &mut self,
        ctx: &VideoContext,
        pic: &Picture,
        depth: u32,
        families: &[u32],
    ) -> Result<Arc<[ProResPlane]>> {
        let count = 3 + usize::from(pic.alpha != 0);
        let extent = vk::Extent2D {
            width: pic.width,
            height: pic.height,
        };
        self.0.retain(|p| {
            p.len() == count
                && p[0].extent() == extent
                && p[0].bit_depth() == depth
                && (count == 3 || p[3].bit_depth() == 8 * u32::from(pic.alpha))
        });
        if let Some(planes) = self.0.iter().find(|p| Arc::strong_count(p) == 1) {
            return Ok(planes.clone());
        }
        let mut planes = Vec::with_capacity(count);
        for i in 0..count {
            let width = if i != 0 && pic.chroma == 2 {
                pic.width.div_ceil(2)
            } else {
                pic.width
            };
            let bits = if i == 3 {
                8 * u32::from(pic.alpha)
            } else {
                depth
            };
            planes.push(ProResPlane::new(ctx, width, pic.height, bits, families)?);
        }
        tracing::debug!(cached = self.0.len(), "allocating a ProRes plane set");
        let planes: Arc<[_]> = planes.into();
        // Each of the two slots sees every other frame. Four cached sets per slot cover
        // a player holding a three-frame queue, the shown pair and both in-flight frames.
        // Extra simultaneously held frames are owned solely by their caller.
        if self.0.len() < 4 {
            self.0.push(planes.clone());
        }
        Ok(planes)
    }
}
