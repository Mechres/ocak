//! Second (async compute) queue for bulk copies that run alongside the main queue's work, ordered against it with
//! two timeline semaphores: `copy` counts finished copy submissions, `main` counts the points main-queue submissions
//! signal (`Recorder::set_submit_sync`).

use crate::*;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub(crate) struct CopyQueue {
    pub(crate) queue: vk::Queue,
    pub(crate) family: u32,
    pool: vk::CommandPool,
    /// Command buffers with the fence of their last submission.
    ring: Mutex<Vec<(vk::CommandBuffer, vk::Fence)>>,
    pub(crate) copy_sem: vk::Semaphore,
    pub(crate) main_sem: vk::Semaphore,
    copy_val: AtomicU64,
    main_val: AtomicU64,
    /// Highest main point handed to a main-queue submission (what the queue itself will still signal).
    pub(crate) main_submitted: AtomicU64,
}

/// Queue family for the copy queue: a compute-capable family other than the main one, unless
/// `OCAK_VK_COPY_QUEUE=0`.
pub(crate) fn pick_copy_family(qfs: &[vk::QueueFamilyProperties], main: u32) -> Option<u32> {
    if std::env::var("OCAK_VK_COPY_QUEUE").is_ok_and(|v| v == "0") {
        return None;
    }
    qfs.iter()
        .enumerate()
        .find(|&(i, q)| i as u32 != main && q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .map(|(i, _)| i as u32)
}

fn copyq_groups() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("OCAK_COPYQ_GROUPS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(3)
    })
}

impl CopyQueue {
    pub(crate) unsafe fn new(device: &ash::Device, family: u32) -> Result<Self, VkError> {
        let queue = device.get_device_queue(family, 0);
        let pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let mk_sem = || {
            let mut ti = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ti), None)
        };
        let copy_sem = mk_sem()?;
        let main_sem = mk_sem()?;
        Ok(Self {
            queue,
            family,
            pool,
            ring: Mutex::new(Vec::new()),
            copy_sem,
            main_sem,
            copy_val: AtomicU64::new(0),
            main_val: AtomicU64::new(0),
            main_submitted: AtomicU64::new(0),
        })
    }

    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        for &(_, f) in ring.iter() {
            device.destroy_fence(f, None);
        }
        device.destroy_command_pool(self.pool, None);
        device.destroy_semaphore(self.copy_sem, None);
        device.destroy_semaphore(self.main_sem, None);
    }
}

impl VkContext {
    /// Whether `copy_async` runs copies on a queue of their own (else there is none and it must not be used).
    pub fn has_copy_queue(&self) -> bool {
        self.copyq.is_some()
    }

    /// Reserves `n` consecutive main-queue sync points; returns the value before the first (points are `base + 1 ..=
    /// base + n`). Every reserved point must be signaled eventually (`set_submit_sync`, or `signal_main` on error).
    pub fn reserve_main_points(&self, n: u64) -> u64 {
        self.copyq.as_ref().expect("copy queue").main_val.fetch_add(n, Ordering::Relaxed)
    }

    /// Ends an overlapped run: waits for every main point a submission will signal (so the timeline stays
    /// monotonic), signals `value` from the host if the queue did not reach it (points reserved for submissions that
    /// never happened, e.g. after an error or an early exit), then waits for every issued copy so no staging set is
    /// still being written when the caller reuses or frees it.
    pub fn release_main_points(&self, value: u64) {
        if let Some(q) = &self.copyq {
            let dev = &self.device;
            unsafe {
                let sub = q.main_submitted.load(Ordering::Acquire);
                let sems = [q.main_sem];
                let _ = dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&[sub]), u64::MAX);
                let cur = dev.get_semaphore_counter_value(q.main_sem).unwrap_or(0);
                if cur < value {
                    let _ = dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(q.main_sem).value(value));
                }
                let csems = [q.copy_sem];
                let cv = [q.copy_val.load(Ordering::Acquire)];
                let _ = dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&csems).values(&cv), u64::MAX);
            }
        }
    }

    /// Blocks until copy point `value` is reached.
    pub fn wait_copy(&self, value: u64) -> Result<(), VkError> {
        let q = self.copyq.as_ref().expect("copy queue");
        let sems = [q.copy_sem];
        let vals = [value];
        unsafe {
            self.device
                .wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), u64::MAX)?;
        }
        Ok(())
    }

    /// Submits `copies` (src, dst, bytes; offset 0) on the copy queue once main sync point `wait_main` is reached (0:
    /// right away). Returns the copy point a main-queue submission waits for (`set_submit_sync`).
    pub fn copy_async(&self, copies: &[(&Buffer, &Buffer, u64)], wait_main: u64) -> Result<u64, VkError> {
        self.copy_async_groups(copies, wait_main, copyq_groups())
    }

    /// `copy_async` with the shader copy's workgroup count given (0 = driver copy). `ocak hw --measure` uses it to
    /// time host-memory reads at full width, which is the rate kernels reading host-resident weights get.
    pub fn copy_async_groups(&self, copies: &[(&Buffer, &Buffer, u64)], wait_main: u64, groups: u32) -> Result<u64, VkError> {
        let q = self.copyq.as_ref().expect("copy queue");
        let dev = &self.device;
        unsafe {
            let mut ring = q.ring.lock().unwrap_or_else(|e| e.into_inner());
            let free = ring.iter().position(|&(_, f)| dev.get_fence_status(f).unwrap_or(false));
            let (cmd, fence) = match free {
                Some(i) => {
                    let (c, f) = ring[i];
                    dev.reset_fences(&[f])?;
                    dev.reset_command_buffer(c, vk::CommandBufferResetFlags::empty())?;
                    (c, f)
                }
                None => {
                    let c = dev.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(q.pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )?[0];
                    let f = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
                    ring.push((c, f));
                    (c, f)
                }
            };
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // Copies run as a strided shader on a few workgroups (`OCAK_COPYQ_GROUPS`, default 3; 0 = driver copy). At
            // full PCIe speed (driver copy or 8+ workgroups: ~28 GB/s on an RX 6700 XT) the host reads slow the main
            // queue's kernels about as much as the overlap saves; 3 workgroups (~14 GB/s) keep pace with a 1024-token
            // prefill chunk's compute and leave it mostly alone (Qwen4 2K-token prefill 653 -> 841 tok/s).
            for &(s, d, n) in copies {
                if n == 0 {
                    continue;
                }
                match &self.push_desc {
                    Some(pd) if groups > 0 && n % 16 == 0 && n / 16 <= u32::MAX as u64 => {
                        let pipe = &self.pipelines.copy_v4;
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                        let infos = [
                            vk::DescriptorBufferInfo::default().buffer(s.buf).offset(0).range(vk::WHOLE_SIZE),
                            vk::DescriptorBufferInfo::default().buffer(d.buf).offset(0).range(vk::WHOLE_SIZE),
                        ];
                        let writes = [
                            vk::WriteDescriptorSet::default()
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(&infos[0])),
                            vk::WriteDescriptorSet::default()
                                .dst_binding(1)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(&infos[1])),
                        ];
                        pd.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &writes);
                        let pc = [0u32, 0, (n / 16) as u32];
                        dev.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                        dev.cmd_dispatch(cmd, groups, 1, 1);
                    }
                    _ => dev.cmd_copy_buffer(cmd, s.buf, d.buf, &[vk::BufferCopy::default().size(n)]),
                }
            }
            dev.end_command_buffer(cmd)?;
            let val = q.copy_val.fetch_add(1, Ordering::Relaxed) + 1;
            let waits = [q.main_sem];
            let wait_vals = [wait_main];
            let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let sigs = [q.copy_sem];
            let sig_vals = [val];
            let n_wait = usize::from(wait_main > 0);
            let mut ts = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_vals[..n_wait])
                .signal_semaphore_values(&sig_vals);
            let bufs = [cmd];
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&waits[..n_wait])
                .wait_dst_stage_mask(&wait_stages[..n_wait])
                .command_buffers(&bufs)
                .signal_semaphores(&sigs)
                .push_next(&mut ts);
            if let Err(e) = dev.queue_submit(q.queue, &[si], fence) {
                // Nothing will signal `val`: give it back (the ring lock serializes this with other copies).
                q.copy_val.fetch_sub(1, Ordering::Relaxed);
                return Err(e.into());
            }
            Ok(val)
        }
    }
}
