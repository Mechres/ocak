//! Command recording: `Recorder` batches dispatches into one command buffer and submits it.

mod attention;
mod matmul;
mod moe;
mod ops;
pub(crate) mod packed;
use crate::*;
use ash::vk;
pub use attention::inkling_attn_splits;
pub use ops::IdxPick;
pub use packed::{PackedInput, TrellisBuffers};

/// Most tokens per row `Recorder::canvas_sample` lists: those of at least probability `1 / CANVAS_LIST`.
pub const CANVAS_LIST: u32 = 2048;
/// Most tokens of a logged `inkling_conv_batch`.
pub const CONV_LOG: u32 = 8;

pub struct Recorder<'a> {
    pub(crate) ctx: &'a VkContext,
    pub(crate) exec: std::sync::MutexGuard<'a, ExecState>,
    pub(crate) defer_barriers: bool,
    pub(crate) scratch_cursor: u64,
    pub(crate) attn_split: bool,
    /// Tests: keep `attention_parts` out of the way of the kernels other GPUs use.
    pub(crate) no_parts: bool,
    /// Merges of split attention put off by `hold_attn_merges` (`None`: each follows its own split pass).
    pub(crate) held_merges: Option<Vec<AttnMerge>>,
    pub(crate) q8_cursor: u64,
    /// How often `q8_cursor` started over: what was quantized before may be overwritten since.
    pub(crate) q8_wraps: u32,
    /// Recently int8-quantized activation blocks (up to 4 entries), reusable by back-to-back
    /// integer-dot matmuls on the same input: (x buffer, x_off, k, batch, q8 scratch byte offset).
    /// Any dispatch other than such a matmul (or any copy / fill) clears it, since it might rewrite x.
    pub(crate) q8_cache: Vec<(vk::Buffer, u64, u32, u32, u64)>,
    pub(crate) mmq: bool,
    pub(crate) mmq_prefill: bool,
    /// Matvecs for several tokens with 4 rows per subgroup (see `VkContext::row_tiles`).
    pub(crate) row_tiles: bool,
    pub(crate) flash_attn: bool,
    /// Gemma 2 attention-logit soft-cap (`cap * tanh(score / cap)`); 0 disables it. Pushed to the plain and split
    /// attention shaders; the flash-style prefill kernel does not implement it, so prefill falls back to the plain one.
    pub(crate) attn_softcap: f32,
    /// See `set_attn_vis_end` (0 = causal).
    pub(crate) attn_vis_end: u32,
    /// Optional per-query-head attention sink logits `[n_heads]` (`gpt-oss`).
    pub(crate) attn_sinks: Option<vk::Buffer>,
    /// Copy-queue point the next submission of this recording waits for, and main point it signals (0: none).
    pub(crate) sync_wait: u64,
    pub(crate) sync_signal: u64,
    /// Submitted with `submit` and not waited for yet.
    pub(crate) in_flight: bool,
    /// Between `begin_ahead` and `end_ahead`: `exec.cmd_buf` is the next step's command buffer.
    pub(crate) in_ahead: bool,
}

/// A step recorded in advance (`Recorder::end_ahead`), to be submitted with `Recorder::submit`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ahead(u64);

/// A quantized input remembered across other dispatches (`Recorder::q8_keep`).
pub struct Q8Kept {
    entry: (vk::Buffer, u64, u32, u32, u64),
    wraps: u32,
}

/// The second pass of split attention: buffers (partials, output, sinks), push constants and heads.
pub(crate) struct AttnMerge {
    pub(crate) bufs: [vk::Buffer; 3],
    pub(crate) pc: [u32; 5],
    pub(crate) n_heads: u32,
}

#[inline]
pub(crate) fn off_u32(v: u64) -> u32 {
    u32::try_from(v).unwrap_or_else(|_| panic!("vulkan buffer offset {v} exceeds u32::MAX (4 GiB)"))
}

/// Panics when a matmul of `m` rows of `k` weights over `batch` inputs would leave one of its buffers (offsets: `w_off`
/// in bytes, the others in floats). The GPU does not check: a file whose tensors are smaller than its metadata says
/// would read past them, and take the device down. The CPU kernels assert the same.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_matmul(ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32, batch: u32) {
    let (k64, m64, b) = (k as u64, m as u64, batch as u64);
    let need = w_off + ty.row_bytes(k) as u64 * m64;
    assert!(
        need <= w.size,
        "a {k} x {m} {ty:?} weight needs {need} bytes, its tensor has {}: the model file's shapes and metadata disagree",
        w.size
    );
    assert!(
        (x_off + b * k64) * 4 <= x.size && (y_off + b * m64) * 4 <= y.size,
        "matmul {k} x {m} over {batch} rows does not fit its input / output buffer"
    );
}

/// The same for `n` floats of a norm or bias tensor from `off`.
pub(crate) fn check_floats(what: &str, w: &Buffer, off: u64, n: u64) {
    assert!(
        (off + n) * 4 <= w.size,
        "{what} needs {n} values, its tensor has {}: the model file's shapes and metadata disagree",
        (w.size / 4).saturating_sub(off)
    );
}

/// Diagnostic counters of recorded compute dispatches and compute barriers (all recorders).
pub static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BARRIERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for Recorder<'_> {
    fn drop(&mut self) {
        if self.in_ahead {
            self.swap_ahead();
        }
        if self.in_flight {
            unsafe {
                let _ = self.ctx.device.wait_for_fences(&[self.exec.fence], true, u64::MAX);
            }
        }
        // A recording abandoned after `split()` (error / panic) leaves the first part in flight; buffers dropped next
        // must not be freed under it.
        if self.exec.split_pending {
            self.ctx.drain_async(&mut self.exec);
        }
    }
}

impl<'a> Recorder<'a> {
    /// Enable / disable the integer-dot prefill matmul for this recording (default: on unless
    /// OCAK_MMQ=0).
    pub fn set_mmq(&mut self, enable: bool) {
        self.mmq = enable;
        self.mmq_prefill = enable;
    }

    pub fn set_defer_barriers(&mut self, defer: bool) {
        self.defer_barriers = defer;
    }

    /// Allow split-K attention for long contexts (default). Batched prefill turns this off:
    /// it already runs many tokens' attention in parallel, and the split/merge barrier would
    /// serialize them.
    pub fn set_attn_split(&mut self, enable: bool) {
        self.attn_split = enable;
    }

    /// Barrier for a dependency right after a `dispatch_raw`, which already placed one unless
    /// barriers are deferred (or profiling serializes dispatches): avoids back-to-back barriers.
    pub(crate) fn dep_barrier(&mut self) {
        if self.defer_barriers && self.exec.qpool == vk::QueryPool::null() {
            self.barrier();
        }
    }

    pub fn barrier(&mut self) {
        BARRIERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            let bar = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &bar,
                &[],
                &[],
            );
        }
    }

    #[inline]
    pub(crate) fn q8_cache_get(&self, key: (vk::Buffer, u64, u32, u32)) -> Option<u64> {
        self.q8_cache
            .iter()
            .find(|&&(b, o, kk, rr, _)| (b, o, kk, rr) == key)
            .map(|&(_, _, _, _, q_off)| q_off)
    }

    pub(crate) fn q8_restart(&mut self) {
        self.q8_cursor = 0;
        self.q8_wraps += 1;
    }

    /// Remembers the quantized form of `x` (if there is one) over dispatches that do not write to `x`.
    pub fn q8_keep(&self, x: &Buffer, x_off: u64, k: u32, rows: u32) -> Option<Q8Kept> {
        let q_off = self.q8_cache_get((x.buf, x_off, k, rows))?;
        Some(Q8Kept {
            entry: (x.buf, x_off, k, rows, q_off),
            wraps: self.q8_wraps,
        })
    }

    pub fn q8_restore(&mut self, kept: Option<Q8Kept>) {
        if let Some(k) = kept.filter(|k| k.wraps == self.q8_wraps) {
            self.q8_cache_put(k.entry);
        }
    }

    #[inline]
    pub(crate) fn q8_cache_put(&mut self, entry: (vk::Buffer, u64, u32, u32, u64)) {
        let key = (entry.0, entry.1, entry.2, entry.3);
        if let Some(slot) = self.q8_cache.iter_mut().find(|e| (e.0, e.1, e.2, e.3) == key) {
            *slot = entry;
            return;
        }
        if self.q8_cache.len() >= 4 {
            self.q8_cache.remove(0);
        }
        self.q8_cache.push(entry);
    }

    pub(crate) fn dispatch_raw(&mut self, pipe: &PipelineBundle, bufs: &[vk::Buffer], pc: &[u8], gx: u32, gy: u32, gz: u32) {
        self.dispatch_at(pipe, bufs, &[], pc, gx, gy, gz);
    }

    /// `dispatch_raw` with the buffers bound from these byte offsets on (0 past the end of `offs`). They must be multiples of
    /// the device's storage buffer alignment (at most 256).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_at(&mut self, pipe: &PipelineBundle, bufs: &[vk::Buffer], offs: &[u64], pc: &[u8], gx: u32, gy: u32, gz: u32) {
        debug_assert!(bufs.len() <= 16);
        self.q8_cache.clear();
        unsafe {
            let mut infos = [vk::DescriptorBufferInfo::default(); 16];
            for (i, &b) in bufs.iter().enumerate() {
                let off = offs.get(i).copied().unwrap_or(0);
                infos[i] = vk::DescriptorBufferInfo::default().buffer(b).offset(off).range(vk::WHOLE_SIZE);
            }
            self.ctx
                .device
                .cmd_bind_pipeline(self.exec.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            if let Some(ref pd) = self.ctx.push_desc {
                let mut writes = [vk::WriteDescriptorSet::default(); 16];
                for i in 0..bufs.len() {
                    writes[i] = vk::WriteDescriptorSet::default()
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&infos[i]));
                }
                pd.cmd_push_descriptor_set(
                    self.exec.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.layout,
                    0,
                    &writes[..bufs.len()],
                );
            } else {
                let layouts = [pipe.ds_layout];
                let ds = self
                    .ctx
                    .device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(self.exec.desc_pool)
                            .set_layouts(&layouts),
                    )
                    .expect("descriptor set alloc")[0];
                let mut writes = [vk::WriteDescriptorSet::default(); 16];
                for i in 0..bufs.len() {
                    writes[i] = vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&infos[i]));
                }
                self.ctx.device.update_descriptor_sets(&writes[..bufs.len()], &[]);
                self.ctx
                    .device
                    .cmd_bind_descriptor_sets(self.exec.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[ds], &[]);
            }
            self.ctx
                .device
                .cmd_push_constants(self.exec.cmd_buf, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, pc);
            let qpool = self.exec.qpool;
            let qi = 2 * self.exec.q_names.len() as u32;
            let timed = qpool != vk::QueryPool::null() && qi + 2 <= PROF_QUERIES;
            if timed {
                // Profiling serializes dispatches (barrier after each) so a dispatch's
                // timestamps bracket only its own work.
                self.ctx
                    .device
                    .cmd_write_timestamp(self.exec.cmd_buf, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qi);
            }
            DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.ctx.device.cmd_dispatch(self.exec.cmd_buf, gx, gy, gz);
            if timed {
                self.ctx
                    .device
                    .cmd_write_timestamp(self.exec.cmd_buf, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qi + 1);
                self.exec.q_names.push(profile_key(pipe.name, gx, gy, gz));
            }
            if !self.defer_barriers || qpool != vk::QueryPool::null() {
                self.barrier();
            }
        }
    }

    /// Submits what has been recorded so far without waiting and keeps recording into a second command buffer, so the GPU
    /// starts on the first part while the CPU records the rest. The new part begins with a full barrier on everything
    /// submitted before. A no-op when profiling or without push descriptors (the descriptor pool is per command buffer).
    /// Can be called again: the part submitted by the previous split is waited for first (its command buffer is reused),
    /// so a long recording can be cut into several submissions (each one is a separate GPU job for the kernel's hang
    /// timeout, 2 s by default on recent amdgpu).
    /// Every buffer the recording uses must outlive the whole recording (until `finish*` or the recorder's drop): the
    /// first part is already running, and `Buffer::drop` only waits for async uploads, not for a split recording.
    pub fn split(&mut self) -> Result<(), VkError> {
        if !self.can_split() {
            return Ok(());
        }
        unsafe {
            let dev = &self.ctx.device;
            if self.exec.split_pending {
                dev.wait_for_fences(&[self.exec.alt_fence], true, u64::MAX)?;
                dev.reset_fences(&[self.exec.alt_fence])?;
                self.exec.split_pending = false;
            }
            dev.end_command_buffer(self.exec.cmd_buf)?;
            dev.reset_fences(&[self.exec.fence])?;
            let bufs = [self.exec.cmd_buf];
            self.submit_synced(&bufs, self.exec.fence)?;
            let exec = &mut *self.exec;
            std::mem::swap(&mut exec.cmd_buf, &mut exec.alt_cmd);
            std::mem::swap(&mut exec.fence, &mut exec.alt_fence);
            exec.split_pending = true;
            dev.reset_command_buffer(exec.cmd_buf, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(
                exec.cmd_buf,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let bar = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
            dev.cmd_pipeline_barrier(
                exec.cmd_buf,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &bar,
                &[],
                &[],
            );
        }
        self.q8_cache.clear();
        Ok(())
    }

    /// `split`, then waits for the GPU: everything recorded so far has run, and its results can be read.
    pub fn flush(&mut self) -> Result<(), VkError> {
        if !self.can_split() {
            return Err(VkError::Load(
                "the recording cannot be cut here (profiling, or no push descriptors)".into(),
            ));
        }
        self.split()?;
        // The fence stays signaled: the next `split` finds it so and resets it.
        unsafe { self.ctx.device.wait_for_fences(&[self.exec.alt_fence], true, u64::MAX)? };
        Ok(())
    }

    /// Whether the GPU is still busy with what the last `split` submitted.
    pub fn split_running(&self) -> Result<bool, VkError> {
        Ok(self.exec.split_pending && unsafe { !self.ctx.device.get_fence_status(self.exec.alt_fence)? })
    }

    /// Whether `split` really submits (not while profiling, nor without push descriptors).
    pub fn can_split(&self) -> bool {
        self.exec.qpool == vk::QueryPool::null() && self.ctx.push_desc.is_some()
    }

    /// The next submission of this recording (`split` or the final one) waits for copy-queue point `wait_copy` (see
    /// `VkContext::copy_async`) before it starts and signals main point `signal_main` when it is done (0: none).
    pub fn set_submit_sync(&mut self, wait_copy: u64, signal_main: u64) {
        self.sync_wait = wait_copy;
        self.sync_signal = signal_main;
    }

    /// Submits `bufs` on the main queue with the pending `set_submit_sync` waits / signals.
    unsafe fn submit_synced(&mut self, bufs: &[vk::CommandBuffer], fence: vk::Fence) -> Result<(), VkError> {
        let (w, sg) = (std::mem::take(&mut self.sync_wait), std::mem::take(&mut self.sync_signal));
        match (&self.ctx.copyq, w > 0 || sg > 0) {
            (Some(q), true) => {
                let waits = [q.copy_sem];
                let wait_vals = [w];
                let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
                let sigs = [q.main_sem];
                let sig_vals = [sg];
                let (nw, ns) = (usize::from(w > 0), usize::from(sg > 0));
                let mut ts = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_vals[..nw])
                    .signal_semaphore_values(&sig_vals[..ns]);
                let si = vk::SubmitInfo::default()
                    .wait_semaphores(&waits[..nw])
                    .wait_dst_stage_mask(&wait_stages[..nw])
                    .command_buffers(bufs)
                    .signal_semaphores(&sigs[..ns])
                    .push_next(&mut ts);
                self.ctx.device.queue_submit(self.ctx.queue, &[si], fence)?;
                if sg > 0 {
                    q.main_submitted.fetch_max(sg, std::sync::atomic::Ordering::Release);
                }
            }
            _ => self
                .ctx
                .device
                .queue_submit(self.ctx.queue, &[vk::SubmitInfo::default().command_buffers(bufs)], fence)?,
        }
        Ok(())
    }

    /// Small host -> device write recorded in this command buffer (vkCmdUpdateBuffer, 64 KB
    /// chunks) instead of a separate upload submit + fence wait. Offsets / sizes multiple of 4.
    pub fn update(&mut self, dst: &Buffer, dst_off: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        assert!(dst_off.is_multiple_of(4) && data.len().is_multiple_of(4) && dst_off + data.len() as u64 <= dst.size);
        self.q8_cache.clear();
        unsafe {
            let pre = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &pre,
                &[],
                &[],
            );
            for (i, ch) in data.chunks(65536).enumerate() {
                self.ctx
                    .device
                    .cmd_update_buffer(self.exec.cmd_buf, dst.buf, dst_off + (i * 65536) as u64, ch);
            }
            let post = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            self.ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &post,
                &[],
                &[],
            );
        }
    }

    /// finish_and_wait plus device -> host reads recorded at the end of the same command buffer
    /// (one submit instead of one per `download`). Falls back to separate downloads when the
    /// reads do not fit the staging buffer.
    pub fn finish_and_read(mut self, reads: &mut [(&Buffer, u64, &mut [u8])]) -> Result<(), VkError> {
        let total: u64 = reads.iter().map(|r| (r.2.len() as u64).next_multiple_of(16)).sum();
        let ctx = self.ctx;
        if total > self.exec.staging_cap {
            self.finish_and_wait()?;
            for r in reads.iter_mut() {
                ctx.download(r.0, r.1, r.2)?;
            }
            return Ok(());
        }
        let spec: Vec<(&Buffer, u64, u64)> = reads.iter().map(|r| (r.0, r.1, r.2.len() as u64)).collect();
        self.record_reads(&spec);
        self.end_submit()?;
        self.copy_staged(reads.iter_mut().map(|r| &mut *r.2));
        Ok(())
    }

    /// Copies out what `record_reads` put in the staging buffer, once the GPU is done.
    fn copy_staged<'b>(&self, outs: impl Iterator<Item = &'b mut [u8]>) {
        let mut so = 0usize;
        for o in outs {
            assert!((so + o.len()) as u64 <= self.exec.staging_cap);
            unsafe { std::ptr::copy_nonoverlapping(self.exec.staging_ptr.add(so), o.as_mut_ptr(), o.len()) };
            so += o.len().next_multiple_of(16);
        }
    }

    /// Whether `reads` (bytes) fit the staging buffer, as `record_reads` needs.
    pub fn reads_fit(&self, reads: &[(&Buffer, u64, u64)]) -> bool {
        reads.iter().map(|r| r.2.next_multiple_of(16)).sum::<u64>() <= self.exec.staging_cap
    }

    /// Records the copies of `(buffer, offset, bytes)` to the staging buffer, one after another.
    pub fn record_reads(&mut self, reads: &[(&Buffer, u64, u64)]) {
        assert!(self.reads_fit(reads), "reads larger than the staging buffer");
        let ctx = self.ctx;
        unsafe {
            // Covers compute writes and recorded transfers (copies, `update`) before the readback.
            let pre = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &pre,
                &[],
                &[],
            );
            let mut so = 0u64;
            for r in reads.iter() {
                if r.2 > 0 {
                    assert!(r.1 + r.2 <= r.0.size, "vk read out of bounds");
                    let region = [vk::BufferCopy::default().src_offset(r.1).dst_offset(so).size(r.2)];
                    ctx.device
                        .cmd_copy_buffer(self.exec.cmd_buf, r.0.buf, self.exec.staging_buf, &region);
                }
                so += r.2.next_multiple_of(16);
            }
            let host = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            ctx.device.cmd_pipeline_barrier(
                self.exec.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &host,
                &[],
                &[],
            );
        }
    }

    /// Submits the recording without waiting, followed by `ahead` (which must be valid, see `ahead_valid`): that one runs
    /// after a barrier only if this recording ends with one. Afterwards only `begin_ahead` .. `end_ahead` may record.
    pub fn submit(&mut self, ahead: Option<Ahead>) -> Result<(), VkError> {
        assert!(ahead.is_none_or(|a| self.ahead_valid(a)), "stale prepared step");
        unsafe {
            self.ctx.device.end_command_buffer(self.exec.cmd_buf)?;
            self.ctx.device.reset_fences(&[self.exec.fence])?;
            let bufs = [self.exec.cmd_buf, self.exec.ahead_cmds[self.exec.ahead_last]];
            self.exec.ahead_ticket += 1;
            self.submit_synced(&bufs[..1 + usize::from(ahead.is_some())], self.exec.fence)?;
        }
        self.in_flight = true;
        Ok(())
    }

    /// Waits for `submit` and copies the `record_reads` data (of the recording, or of the prepared step) to `outs`.
    pub fn wait_and_read(mut self, outs: &mut [&mut [u8]]) -> Result<(), VkError> {
        assert!(self.in_flight && !self.in_ahead);
        unsafe { self.ctx.device.wait_for_fences(&[self.exec.fence], true, u64::MAX)? };
        self.in_flight = false;
        self.ctx.drain_async(&mut self.exec);
        self.copy_staged(outs.iter_mut().map(|o| &mut **o));
        Ok(())
    }

    /// Whether the prepared step can still be submitted: it is the last one recorded, was not submitted yet, and no
    /// buffer it might use was freed since.
    pub fn ahead_valid(&self, a: Ahead) -> bool {
        a.0 == self.exec.ahead_ticket && self.exec.ahead_frees == self.ctx.frees.load(std::sync::atomic::Ordering::Acquire)
    }

    fn swap_ahead(&mut self) {
        let exec = &mut *self.exec;
        std::mem::swap(&mut exec.cmd_buf, &mut exec.ahead_cmds[exec.ahead_last]);
        self.in_ahead = false;
    }

    /// After `submit`: what follows is recorded for a later submission, while the GPU works.
    pub fn begin_ahead(&mut self) -> Result<(), VkError> {
        assert!(self.in_flight && !self.in_ahead && self.can_split() && self.held_merges.is_none());
        let exec = &mut *self.exec;
        exec.ahead_last ^= 1;
        exec.ahead_frees = self.ctx.frees.load(std::sync::atomic::Ordering::Acquire);
        std::mem::swap(&mut exec.cmd_buf, &mut exec.ahead_cmds[exec.ahead_last]);
        self.in_ahead = true;
        self.scratch_cursor = 0;
        self.q8_restart();
        self.q8_cache.clear();
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(self.exec.cmd_buf, vk::CommandBufferResetFlags::empty())?;
            self.ctx.device.begin_command_buffer(
                self.exec.cmd_buf,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(())
    }

    pub fn end_ahead(&mut self) -> Result<Ahead, VkError> {
        assert!(self.in_ahead);
        unsafe { self.ctx.device.end_command_buffer(self.exec.cmd_buf)? };
        self.swap_ahead();
        self.exec.ahead_ticket += 1;
        Ok(Ahead(self.exec.ahead_ticket))
    }

    pub fn finish_and_wait(mut self) -> Result<(), VkError> {
        self.end_submit()
    }

    pub(crate) fn end_submit(&mut self) -> Result<(), VkError> {
        unsafe {
            self.ctx.device.end_command_buffer(self.exec.cmd_buf)?;
            if self.sync_wait > 0 || self.sync_signal > 0 {
                self.ctx.device.reset_fences(&[self.exec.fence])?;
                let bufs = [self.exec.cmd_buf];
                self.submit_synced(&bufs, self.exec.fence)?;
                self.ctx.device.wait_for_fences(&[self.exec.fence], true, u64::MAX)?;
            } else {
                self.ctx.submit_wait(&self.exec)?;
            }
            self.ctx.drain_async(&mut self.exec);
            let n = self.exec.q_names.len();
            if n > 0 {
                // (time, available): the fence has signalled, so a query that is not available now never will be (waiting
                // for it hangs); its dispatch is left out.
                let mut ts = vec![[0u64; 2]; 2 * n];
                match self.ctx.device.get_query_pool_results(
                    self.exec.qpool,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                ) {
                    Ok(()) | Err(vk::Result::NOT_READY) => {}
                    Err(e) => return Err(e.into()),
                }
                let mut prof = GPU_PROF.lock().unwrap();
                let prof = prof.get_or_insert_with(Default::default);
                for (i, name) in self.exec.q_names.iter().enumerate() {
                    let (t0, t1) = (ts[2 * i], ts[2 * i + 1]);
                    if t0[1] == 0 || t1[1] == 0 {
                        prof.entry("(no timestamp)").or_insert((0, 0.0)).0 += 1;
                        continue;
                    }
                    let e = prof.entry(name).or_insert((0, 0.0));
                    e.0 += 1;
                    e.1 += t1[0].saturating_sub(t0[0]) as f64 * self.ctx.ts_period_ns;
                }
            }
        }
        Ok(())
    }
}
